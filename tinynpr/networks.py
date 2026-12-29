"""Trainable modules for TinyNPR 0.1.0. Float tensors only, with a dynamic time axis.

The five forward paths are also the five ONNX boundaries. STFT, oscillator state,
score timing and sample-rate conversion are shared between both backends.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import Tensor, nn

from .constants import CHANNELS, CTRL, HEADS, MODULES, SR, B, K, R, S


def tap_sum(x: Tensor, taps: Tensor, step: int = 1) -> Tensor:
    """Depthwise time convolution with edge replication, using exportable slices."""
    d = 2 * step
    edge = torch.cat((x[:, :1].expand(-1, d, -1), x, x[:, -1:].expand(-1, d, -1)), dim=1)
    return sum(edge[:, i * step : (i - 4) * step or None] * taps[i] for i in range(5))


class Context(nn.Module):
    """Independent temporal and spectral filters on a local STFT patch."""

    def __init__(self):
        super().__init__()
        self.space = nn.Parameter(torch.randn(2, 5, 16) * 0.12)
        self.fc = nn.Linear(16, 16)

    def forward(self, x):
        # Zero padding matches the separator's boundary conditions.
        a = F.pad(x, (0, 0, 0, 0, 2, 2))
        b = F.pad(x, (0, 0, 2, 2))
        v = x
        for i in range(5):
            v = v + a[:, i : i - 4 or None] * self.space[0, i]
        for i in range(5):
            v = v + b[:, :, i : i - 4 or None] * self.space[1, i]
        return x + F.silu(self.fc(v))


class Separator(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(16, 16), nn.SiLU(), Context(), Context(), nn.Linear(16, 2)
        )

    def forward(self, features):
        a, b = self.net(features).unbind(-1)
        return torch.stack((a.sigmoid(), 0.58 * b.tanh()), dim=-1)


def band_at(x, idx):
    i = idx.floor().long().clamp(0, B - 2)
    a = x.gather(-1, i)
    b = x.gather(-1, i + 1)
    return a + (b - a) * (idx - i).clamp(0, 1)


class Aligner(nn.Module):
    """Learned weights over nine neighboring input frames for each output frame."""

    def __init__(self):
        super().__init__()
        self.score = nn.Sequential(nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 1))
        self.bias = nn.Parameter(torch.tensor([-0.5, 0.0]))
        self.register_buffer("step", torch.arange(-R, R + 1, dtype=torch.float32), persistent=False)

    def forward(self, s, c):
        dt = self.step - c[..., :1]
        rel = s[..., :B] - s[:, :, R : R + 1, :B]
        en = s[..., :B].amax(-1)
        p = torch.stack(
            (
                dt * 0.5,
                dt.square() * 0.125,
                dt.abs() * 0.5,
                (en + 3) * 0.4,
                en - s[..., B : 2 * B].amax(-1),
                en - s[..., 2 * B :].amax(-1),
                rel.abs().mean(-1),
                rel.mean(-1),
                s[..., :B].mean(-1) * 0.15 + 1,
                s[..., :32].mean(-1) * 0.15 + 1,
                s[..., 64:B].mean(-1) * 0.15 + 1,
                dt * c[:, :, 9:10],
            ),
            -1,
        )
        cond = c[:, :, None, 2:].expand(-1, -1, 2 * R + 1, -1)
        score = self.score(torch.cat((p, cond), dim=-1)).squeeze(-1)
        w = (score + self.bias[0] * dt.square() + self.bias[1] * dt).softmax(-1)
        return (w.unsqueeze(-2) @ s).squeeze(-2)


class Block(nn.Module):
    def __init__(self, d=144):
        super().__init__()
        self.norm = nn.LayerNorm(d)
        self.context = nn.Parameter(torch.randn(5, d) * 0.07)
        self.fc = nn.Sequential(nn.Linear(d, d), nn.SiLU(), nn.Linear(d, d))

    def forward(self, x):
        v = self.norm(x)
        return x + self.fc(v + tap_sum(v, self.context))


class Synth(nn.Module):
    def __init__(self):
        super().__init__()
        self.align = Aligner()
        self.enc = nn.Linear(S + CTRL + 4, 144)
        self.blocks = nn.Sequential(*[Block() for _ in range(4)])
        self.norm = nn.LayerNorm(144)
        self.out = nn.Linear(144, 2 * B + 32)
        self.harm = nn.Sequential(
            nn.Linear(24, 32), nn.SiLU(), nn.Linear(32, 16), nn.SiLU(), nn.Linear(16, 3)
        )
        self.noise_level = nn.Parameter(torch.tensor([0.20, 0.20, 0.10]))
        self.time = nn.Sequential(nn.Linear(68, 48), nn.SiLU(), nn.Linear(48, 16))
        self.register_buffer("k", torch.arange(1, K + 1, dtype=torch.float32), persistent=False)

    def forward(self, context, control):
        v = self.align(context, control)
        hz = control[:, :, 1:2]
        raw, hr, nr = v.split([B, B, B], -1)
        level = raw.amax(-1, keepdim=True)
        extra = torch.cat(
            (
                (level + 3) * 0.4,
                (hr.amax(-1, keepdim=True) - level) * 0.4,
                (nr.amax(-1, keepdim=True) - level) * 0.4,
                raw.mean(-1, keepdim=True) * 0.15 + 1,
            ),
            -1,
        )
        latent = self.norm(
            self.blocks(self.enc(torch.cat(((v - level + 4) * 0.32, control[:, :, 2:], extra), -1)))
        )
        he, no, code = self.out(latent).split([B, B, 32], -1)
        a, b, e = self.noise_level.unbind()
        noise = -7.5 + no + a * (raw + 7.5) + b * (nr + 8) + e * (level + 3)
        freq = hz * self.k
        address = (torch.log1p(freq / 730) * ((B - 1) / math.log1p((SR / 2) / 730))).clamp_max(
            B - 1
        )
        ks = self.k.log2().expand_as(address)
        cols = [
            address / 32 - 1.5,
            control[:, :, 2:3].expand_as(address),
            ks * 0.5 - 1,
            1 / (ks + 1),
            band_at(he, address),
            band_at(he, address - 2),
            band_at(he, address + 2),
            (band_at(raw, address) + 6) * 0.4,
            (band_at(hr, address) + 6) * 0.4,
            (band_at(nr, address) + 8) * 0.4,
            (band_at(raw, address - 3) + 6) * 0.4,
            (band_at(raw, address + 3) + 6) * 0.4,
        ]
        cond = torch.cat(
            (torch.stack(cols, -1), code[:, :, :12].unsqueeze(2).expand(-1, -1, K, -1)), dim=-1
        )
        out = self.harm(cond)
        amp = out[..., 0] - 6
        angle = math.pi * (self.k - 1) + math.pi * torch.tanh(out[..., 1])
        valid = freq < 0.496 * SR
        amp = torch.where(valid, amp, -80.0)
        phase = torch.where(valid, angle - angle[:, :, :1], 0.0)
        future = torch.cat((code[:, 1:], code[:, -1:]), 1)
        nextlevel = torch.cat((extra[:, 1:], extra[:, -1:]), 1)
        logits = self.time(torch.cat((code, future, nextlevel - extra), -1)).reshape(
            code.shape[0], -1, 2, 8
        )
        dist = logits.clamp(-5, 5).softmax(-1)
        return amp, noise, phase, dist.cumsum(-1) - dist


class Temporal(nn.Module):
    def __init__(self, dilation):
        super().__init__()
        self.skip = dilation
        self.tap = nn.Parameter(torch.randn(5, 64) * 0.14)
        self.linear = nn.Linear(64, 64)

    def forward(self, x):
        return x + F.silu(self.linear(x + tap_sum(x, self.tap, self.skip)))


class Articulation(nn.Module):
    def __init__(self):
        super().__init__()
        self.input = nn.Linear(120, 64)
        self.layers = nn.Sequential(*[Temporal(i) for i in (1, 2, 4, 1)])
        self.output = nn.Linear(64, 16)

    def forward(self, x):
        p = torch.cat((x[:, :1].expand(-1, 3, -1), x, x[:, -1:].expand(-1, 3, -1)), 1)
        u = torch.cat((x, p[:, :-6] - x, p[:, 6:] - x), -1)
        y = self.output(self.layers(F.silu(self.input(u))))
        noise = 0.85 * torch.tanh(y[:, :, 8:9] / 0.85) + 0.82 * torch.tanh(y[:, :, 10:13] / 0.82)
        g = torch.cat((1.9 * torch.tanh(y[:, :, :8] / 1.9), noise), 2)
        return torch.exp(g * torch.sigmoid(y[:, :, 9:10] + 0.45))


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.taps = nn.Parameter(0.08 * torch.randn(5, 64))
        self.linear = nn.Linear(64, 64)

    def forward(self, x):
        return x + F.silu(self.linear(x + tap_sum(x, self.taps)))


class Voice(nn.Module):
    def __init__(self):
        super().__init__()
        self.embed = nn.Linear(24, 64)
        self.layers = nn.Sequential(*[Residual() for _ in range(3)])
        self.head = nn.Linear(64, HEADS * CHANNELS)

    def encode(self, x):
        return self.layers(F.silu(self.embed(x)))

    def forward(self, x):
        z = self.head(self.encode(x)).reshape(x.shape[0], -1, HEADS, CHANNELS)
        return 1.7 * torch.tanh(z / 1.7)


class Pulses(nn.Sequential):
    def __init__(self):
        super().__init__(
            nn.Linear(12, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU(), nn.Linear(64, 64)
        )


class TinyNPR(nn.Module):
    """Original parameter hierarchy. Call each stage through stages(), in signal order."""

    def __init__(self):
        super().__init__()
        self.sep = Separator()
        self.synth = Synth()
        self.synth.articulation = Articulation()
        self.voice = Voice()
        self.voice.pulses = Pulses()

    def stages(self):
        return dict(
            zip(
                MODULES,
                (self.sep, self.synth, self.synth.articulation, self.voice, self.voice.pulses),
                strict=True,
            )
        )
