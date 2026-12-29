"""Fine-tune the two signed tension heads on an unlabeled stream, with fixed priors.

This is the unpaired part of the TinyNPR 0.1.0 objective. It deliberately omits the private
matched-colour data and cross-recording term. The row indices and targets are shared.
"""

from __future__ import annotations

import torch as t
import torch.nn.functional as F
from torch import nn

from tinynpr.constants import SCALES

from .common import expression_data, options, sample_windows, train

DRIVE = 1.45
# dB contrast versus H1 at full positive and negative tension.
ANCHORS = [
    [
        0.0,
        8.892677307128906,
        13.840766906738281,
        18.78858757019043,
        21.473819732666016,
        21.78994369506836,
        21.08994483947754,
        13.585861206054688,
    ],
    [
        0.0,
        -11.744197845458984,
        -16.536767959594727,
        -20.570322036743164,
        -23.367019653320312,
        -24.116409301757812,
        -23.71640968322754,
        -18.346792221069336,
    ],
]


def box(x, n):
    return F.avg_pool1d(
        F.pad(x.transpose(1, 2), (n // 2, n // 2), mode="replicate"), n, 1
    ).transpose(1, 2)


def db(x):
    return 10 * t.log10(x.clamp_min(1.0e-12))


def power(x):
    return t.exp(0.2302585093 * x.clamp(-120.0, 12.0))


def ease(x):
    u = x.clamp(0, 1)
    return u * u * (3 - 2 * u)


def prior_target(x, anchor):
    a = x[:, :, :11]
    p = power(a)
    h = db(p[:, :, :8].sum(-1))
    n = db(p[:, :, 8:].sum(-1))
    total = db(p.sum(-1))
    snr = h - n
    rel = total - total.amax(1, keepdim=True)
    w = ease((snr + 5) / 14) * ease((rel + 33) / 20)
    reliable = box(w.unsqueeze(-1), 3).squeeze(-1)
    # Protect naturally weak fundamentals and expose the upper partials
    # when there is little energy in the original vowel's high bands.
    h1 = a[:, :, 0] - h
    upper = db(p[:, :, 3:7].sum(-1)) - h
    highf = ease((x[:, :, 11] - 390) / 330)
    already_strong = ease((upper + 11) / 12)
    sparse = 1 - ease((upper + 32) / 18)
    active = 0.84 + 0.16 * ease((upper + 44) / 31)
    up = (1.00 + 0.17 * sparse - 0.10 * already_strong) * active
    down = (1.01 + 0.13 * already_strong - 0.045 * highf - 0.10 * sparse) * active
    coeff = t.stack((up, down), -1).unsqueeze(-1)
    shape = anchor * coeff
    # A low fundamental gets less attenuation in the positive direction.
    deficit = 1 - ease((h1 + 19) / 15)
    highpressure = ease((h1 + 3) / 3)
    offset = t.stack((-9.1 + 4.2 * deficit, 9.9 - 2.8 * highpressure), -1).unsqueeze(-1)
    correction = t.tensor([0.0, 0.74, 0.81, 0.80, 0.65, 0.60, 0.52, 0.43], device=x.device)
    protect = t.stack((-5.4 * deficit, 2.4 * highpressure), -1).unsqueeze(-1)
    harm = shape + offset + protect * correction
    # Keep the absolute noise change small after the neutral-energy matching
    # in native code. Mb controls intentional changes to aspiration separately.
    harmonic_energy = db((p[:, :, None, :8] * t.exp(0.2302585093 * harm)).sum(-1)) - h.unsqueeze(-1)
    correction = harmonic_energy.clamp(-6.0, 8.0)
    color = t.tensor([[-2.0, -0.75, 0.05], [0.15, -0.35, -1.4]], device=x.device)
    noise = 0.92 * correction.unsqueeze(-1) + color
    # Learn to preserve the noise-to-harmonic balance under relaxation,
    # including transposed basses and less periodic recordings. This target
    # is separate from the dedicated breath and denoising controls.
    risk = (1 - ease((snr - 4) / 15)) * (1 + 0.52 * (1 - ease((x[:, :, 11] - 108) / 90)))
    noise[:, :, 1] -= 1.2 * risk.unsqueeze(-1)
    level = t.stack((1.52 - 0.34 * highf, -1.67 + 0.27 * highf), -1).unsqueeze(-1)
    return reliable[:, :, None, None] * t.cat((harm, noise, level), -1)


def unpaired_loss(gains, levels, reference, scale):
    error = (gains - reference) / scale
    fit = (error.square() + 0.0025).sqrt().mean()
    smooth = (gains.diff(dim=1) / scale).square().mean()
    direction = gains.new_tensor([1.0, -1.0])
    mid = gains[:, :, :, 2:6].mean(-1) - gains[:, :, :, 0]
    target = reference[:, :, :, 2:6].mean(-1) - reference[:, :, :, 0]
    margin = (((0.85 * target - mid) * direction).relu() / 16).mean()
    # A relaxed vowel should retain its harmonic-to-noise balance.
    p = power(levels[:, :, :11])
    ratio = db(p[:, :, 8:].sum(-1)) - db(p[:, :, :8].sum(-1))
    a = 0.37 + 0.63 * t.rand((len(levels), 1), device=levels.device)
    out = p * t.exp(0.2302585093 * gains[:, :, 1, :11] * a[:, :, None])
    moved = db(out[:, :, 8:].sum(-1)) - db(out[:, :, :8].sum(-1))
    change = moved - ratio
    risk = ease((ratio + 20) / 16) * ease((8 - ratio) / 10)
    noise = (
        (1 + 2.2 * risk) * ((change + 0.5 * a).abs() + 1.8 * (change - 0.25).relu())
    ).mean() / 12
    return fit + 0.4 * smooth + 0.5 * margin + 0.085 * noise


def main():
    args = options(__doc__, 0.0004)
    model, data = expression_data(args)
    model.requires_grad_(False)
    base = model.voice.head
    select = t.cat((t.arange(12), t.arange(16, 28))).to(args.device)
    head = nn.Linear(64, 24).to(args.device)
    with t.no_grad():
        head.weight.copy_(base.weight[select])
        head.bias.copy_(base.bias[select])
    scale = base.weight.new_tensor(SCALES[:12]) * DRIVE
    anchor = base.weight.new_tensor(ANCHORS)

    def objective(split, rng):
        x = sample_windows(data[split], rng, args.batch, 32)
        levels = t.cat((db(x[:, :, 24:35]), x[:, :, 35:36]), dim=2)
        target = prior_target(levels, anchor)
        z = model.voice.encode(x[:, :, :24])
        gains = 1.7 * t.tanh(head(z).reshape(len(x), 32, 2, 12) / 1.7) * scale
        return unpaired_loss(gains, levels, target, scale)

    def apply():
        # Using a separate Linear avoids AdamW decay of unrelated rows.
        base.weight[select] = head.weight
        base.bias[select] = head.bias

    train(args, model, head.parameters(), objective, apply)


if __name__ == "__main__":
    main()
