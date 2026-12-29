"""Source analysis and acoustic conditioning shared by all frontends."""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft, rfft
from scipy.ndimage import uniform_filter1d

from .constants import CENTERS, DRY, FINE_HOP, PARTIALS, SR, B, H, K, N


def hann(n):
    return np.hanning(n + 1)[:-1].astype("f")


def ease(x):
    v = np.clip(x, 0.0, 1.0)
    return v * v * (3 - 2 * v)


def total_bands(x, cuts):
    return np.add.reduceat(x, np.asarray(cuts[:-1]), axis=-1)


def shift(x, n):
    return x[np.clip(np.arange(len(x)) + n, 0, len(x) - 1)]


def interpolate(x, count):
    """Upsample the first axis with linear interpolation, holding the last value."""
    p = np.arange(count, dtype="f") / count
    shape = (1, count) + (1,) * (x.ndim - 1)
    return (x[:, None] + p.reshape(shape) * (shift(x, 1) - x)[:, None]).reshape(
        (len(x) * count, *x.shape[1:])
    )


def moving(x, n, axis=0):
    # Do not divide by the padded region near the first/last frame.
    shape = [1] * x.ndim
    shape[axis] = x.shape[axis]
    scale = uniform_filter1d(np.ones(x.shape[axis], "f"), n, mode="constant")
    return uniform_filter1d(x, n, axis=axis, mode="constant") / scale.reshape(shape)


def stft(x):
    frames = np.lib.stride_tricks.sliding_window_view(np.pad(x, N // 2), N)[::H]
    return rfft(frames * hann(N), axis=-1)


def istft(z, length):
    y = np.zeros(length + N, "f")
    energy = np.zeros_like(y)
    win = hann(N)
    for j, v in enumerate(irfft(z, n=N, axis=-1)):
        k = j * H
        y[k : k + N] += v * win
        energy[k : k + N] += win**2
    region = slice(N // 2, N // 2 + length)
    return y[region] / np.maximum(1e-6, energy[region])


def features(z):
    """16 real features per bin. Used unchanged by separator training."""
    mag = np.abs(z)
    lm = np.log(mag + 1e-5)
    top = lm.max(axis=1, keepdims=True)
    phase = z / (mag + 1e-6)
    delta = phase * shift(phase, -1).conjugate()
    if len(z) > 1:
        delta[0] = delta[1]
    nxt = shift(delta, 1)
    rot = nxt * delta.conjugate()
    x, y = moving(delta.real, 5), moving(delta.imag, 5)
    t = moving(lm, 5)
    hz = (np.log(np.arange(z.shape[-1]) + 5) - 4.5) * 0.6
    return np.stack(
        (
            np.broadcast_to(hz.astype("f"), lm.shape),
            (lm - top + 5) * 0.3,
            (lm + 1.5) * 0.32,
            np.broadcast_to((top - 2) * 0.42, lm.shape),
            lm - moving(lm, 13, 1),
            lm - moving(lm, 5, 1),
            lm - t,
            lm - 0.5 * np.log(moving(mag**2, 7, 1) + 1e-9),
            rot.real,
            rot.imag,
            x * x + y * y,
            (delta.real + nxt.real) * x + (delta.imag + nxt.imag) * y - 1,
            delta.real * y - delta.imag * x,
            nxt.real * y - nxt.imag * x,
            shift(lm, 1) - shift(lm, -1),
            moving(np.abs(lm - t), 5),
        ),
        axis=-1,
    ).astype("f", copy=False)


def masked(run, z):
    # Nine frames of context cover local statistics and both context blocks.
    out = np.empty_like(z)
    for i in range(0, len(z), 64):
        end = min(i + 64, len(z))
        left = max(0, i - 9)
        v = features(z[left : end + 9])
        (pred,) = run("separator", v[None])
        h = pred[0, i - left : end - left]
        out[i:end] = z[i:end] * (h[..., 0] + 1j * h[..., 1])
    return out


def bank():
    pos = np.interp(np.arange(N // 2 + 1) * SR / N, CENTERS, np.arange(B))
    return np.maximum(0.0, 1 - np.abs(pos[:, None] - np.arange(B))).astype("f")


BANDS = bank()
NOISE_BANK = BANDS[::2].copy()
NOISE_BANK[[0, -1]] = 0
NOISE_BANK /= np.maximum(1e-9, NOISE_BANK.sum(0))
NOISE_GROUPS = (0, 39, 73, B)
GRID = np.arange(1, K + 1, dtype="f")


def encode_source(run, x):
    z = stft(x)
    h = masked(run, z)
    e = np.concatenate([np.abs(a) ** 2 @ BANDS for a in (z, h, z - h)], axis=-1)
    return 0.5 * np.log(e * (16.0 / (3 * N * N)) + 1e-13)


def windowed(x, points, n, first=0, last=None):
    right = len(x) if last is None else last
    idx = points[:, None] + np.arange(-n // 2, n // 2)
    return x[np.clip(idx, first, right - 1)] * hann(n)


def smooth(x):
    return 0.2 * shift(x, -1) + 0.6 * x + 0.2 * shift(x, 1)


def profile(tl, x, harm, noise):
    """Match the source's local dips while keeping voiced-noise controls independent."""
    f = tl.f0[:, None] * GRID
    hp = (np.exp(2 * harm.clip(-16, 1)) * (f < 0.49 * SR)).sum(-1)
    npow = np.exp(2 * noise.clip(-16, 1)).sum(-1)
    voice = 10 * np.log10((hp + 1e-13) / (npow + 1e-13))
    est = 10 * np.log10(hp + npow + 1e-13)
    center = tl.first + np.floor((tl.center + tl.ctrl[:, 0]) * H + 0.5).astype(int)
    energy = (windowed(x, center, 1024) ** 2).sum(1) / 384
    original = 10 * np.log10(energy + 1e-13)
    excess = est - est[tl.active].max() - (original - original[tl.active].max())
    active = ease((est[tl.active].max() - est - 2) / 8)
    attenuation = smooth(
        active * (0.45 * np.clip(excess - 1, 0, 7) + 0.8 * ease((voice + 25) / 25))
    )
    w = ease((smooth(voice) - 3) / 12)
    strong = ease((smooth(voice) + 10) / 17)
    lift = (0.95 * ease((f - 1800) / 1150) - 0.5 * ease((f - 6400) / 2800)) * w[:, None]
    amount = 1 - 0.96 * ease((CENTERS.astype("f") - 1650) / 3300)
    h = harm + 0.11512925465 * (lift - attenuation[:, None])
    n = noise - 0.11512925465 * (6 * w[:, None] * amount + attenuation[:, None])
    return h, n, w, strong


def articulation_inputs(tl, x, h, n):
    f = tl.f0[:, None] * GRID
    hp = total_bands(np.exp(2 * h.clip(-16, 1)) * (f < 0.49 * SR), PARTIALS)
    npow = total_bands(np.exp(2 * n.clip(-16, 1)), NOISE_GROUPS)
    levels = np.column_stack((hp, npow, hp.sum(1) + npow.sum(1)))
    cond = np.column_stack(
        ((0.5 * np.log(levels + 1e-13) + 6) * 0.25, tl.ctrl[:, [2, 9, 3]], tl.ctrl[:, 5] * 0.5)
    )
    pts = np.floor(tl.position(np.arange(tl.frames * 4) * FINE_HOP) + 0.5).astype(int)
    long = windowed(x, pts[::4], 1024, tl.first, tl.last)
    peak = max(1e-11, (long[tl.active] ** 2).sum(-1).max() / 384)
    dry = windowed(x, pts, 512, tl.first, tl.last)
    power = total_bands(np.abs(rfft(dry, axis=-1)) ** 2, DRY) * (16.0 / (3 * 512 * 512))
    val = (0.5 * np.clip(np.log((power + 1e-13) / peak), -10, 2) + 3.5) * 0.35
    return np.column_stack((val, interpolate(cond, 4))).astype("f")
