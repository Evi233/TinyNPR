"""Envelope features, bounded expression mixing and the 16-cycle pulse decoder."""

from __future__ import annotations

import numpy as np
from scipy.signal import lfilter

from .analysis import GRID, NOISE_BANK, ease, interpolate, shift, total_bands
from .constants import AIR, FINE_HOP, PARTIALS, SCALES, SR


def db(x):
    return 10 * np.log10(np.maximum(x, 1e-12))


def statistics(hz, h, n, fine):
    roll = np.clip((0.496 * SR - hz[:, None] * GRID) / (0.06 * SR), 0, 1)
    partial = (np.exp(np.clip(h, -16, 1)) * roll) ** 2
    noise = np.exp(2 * np.clip(n, -16, 1)) @ NOISE_BANK.T
    levels = np.column_stack((total_bands(partial, PARTIALS), total_bands(noise, AIR)))
    levels *= fine[::4] ** 2
    first = partial[:, :20] * np.repeat(fine[::4, :8] ** 2, np.diff(PARTIALS), axis=1)[:, :20]
    return levels, first


def encode(hz, power, active=None):
    """Return [frames,24] acoustic features used by the expression encoder."""
    h = db(power[:, :8].sum(1))
    n = db(power[:, 8:].sum(1))
    total = db(power.sum(1))
    rel = total - (total.max() if active is None else total[active].max())
    low = db(power[:, :2].sum(1))
    mid = db(power[:, 2:6].sum(1))
    tilt = db(power[:, 3:7].sum(1)) - low
    high = db(power[:, 5:8].sum(1))
    snr = h - n
    prev = shift(total, -4)
    feats = np.column_stack(
        (
            np.clip(db(power) - total[:, None], -62, 0) * 0.05 + 1,
            np.log2(hz / 250),
            rel / 18,
            snr / 20,
            (mid - low) / 18,
            tilt / 20,
            (high - h) / 20,
            (total - shift(total, -2)) / 12,
            (shift(total, 2) - total) / 12,
            (np.maximum(prev, shift(total, 4)) - total) / 12,
            (tilt - shift(tilt, -2)) / 14,
            (shift(tilt, 2) - tilt) / 14,
            ease((snr + 4) / 17) * ease((rel + 36) / 23),
            ease((total - prev) / 10),
        )
    )
    return feats.clip(-2.6, 2.6).astype("f"), (snr, rel, tilt, db(power[:, 0]) - h)


def protect(q, partial, carrier, tension, grit, ex, voiced):
    """Keep the carrier audible if several controls boost the same overtones."""
    extension = np.maximum(0, tension) * (1 - 0.35 * grit - 0.15 * np.maximum(0, ex))
    edge = (q[:, 2:8] - q[:, :1]).max(1)
    budget = 10 + 10 * extension
    over = edge > budget
    q[over, :8] *= ((budget[over] + 4 * np.tanh((edge[over] - budget[over]) * 0.25)) / edge[over])[
        :, None
    ]
    guard = ease((-carrier - 7) / 13)
    headroom = 9.5 - 6 * guard + (10 - 5 * guard) * extension
    ceiling = q[:, :1] + headroom[:, None]
    diff = q[:, 1:8] - ceiling
    q[:, 1:8] = np.where(diff > 0, ceiling + 3.5 * np.tanh(diff / 3.5), q[:, 1:8])
    p = partial * np.repeat(np.exp(0.2302585093 * q[:, :8]), np.diff(PARTIALS), axis=1)[:, :20]
    total = p.sum(1)
    correction = np.zeros_like(total)
    for h in range(3, 10):
        group = p[:, h - 1 :: h].sum(1)
        excess = db(group) - db(total - group)
        amount = np.clip(db(group) - db(p[:, 0]) - (9.6 if h == 3 else 5.0), 0, 14)
        correction = np.maximum(correction, ease((excess - 4) / 3.5) * amount)
    correction *= ease((np.maximum(grit, tension) - 0.28) / 0.5) * voiced
    q[:, 0] += correction
    q[:, 1] += correction * 0.35


def predict(run, tl, h, n, fine):
    mt, mb, ex, gr = (tl.note.levels(key, len(fine)) * 0.01 for key in ("mt", "mb", "ex", "gr"))
    if not any(np.any(v) for v in (mt, mb, ex, gr)):
        return np.ones_like(fine), None
    power, partial = statistics(tl.f0, h, n, fine)
    feats, (snr, rel, tilt, carrier) = encode(tl.f0, power, tl.active)
    (heads,) = run("expression", feats[None])
    heads = interpolate(heads[0], 4)
    tension = mt * (1 + np.where(mt > 0, 0.58, 0.24).astype("f") * (1 - abs(mt)))
    q = np.zeros((len(fine), 16), "f")
    for k, value in enumerate([1.45 * tension, mb, 1.16 * ex, gr]):
        head = (
            heads[:, 2 * k]
            if k == 3
            else np.where((value < 0)[:, None], heads[:, 2 * k + 1], heads[:, 2 * k])
        )
        m = 16 if k == 3 else 12
        q[:, :m] += abs(value[:, None]) * head[:, :m] * np.asarray(SCALES[:m], "f")
    accent = np.where(ex < 0, heads[:, 5, 11], heads[:, 4, 11]) * 4
    q[:, 11] += abs(ex) * (1.55 * accent - 0.64 * np.sign(ex))
    snr = interpolate(snr, 4)
    voiced = ease((snr + 7) / 12) * ease((interpolate(rel, 4) + 36) / 18)
    q *= voiced[:, None]
    protect(q, interpolate(partial, 4), interpolate(carrier, 4), tension, gr, ex, voiced)
    cap = np.array([3.5, 6.5, 6.5], "f") + 7 * ease((snr[:, None] - 17) / 16)
    diff = q[:, 8:11] - cap
    q[:, 8:11] = np.where(diff > 0, cap + 1.5 * np.tanh(diff / 1.5), q[:, 8:11])
    gains = np.exp(
        0.11512925465 * np.minimum(np.maximum(q[:, :11], -19), np.array([15] * 8 + [17] * 3, "f"))
    )
    p = interpolate(power, 4)
    norm = np.sqrt((1e-12 + p.sum(1)) / (1e-12 + (p * gains**2).sum(1)))
    gains *= (norm.clip(0.3, 2.85) * np.exp(0.11512925465 * q[:, 11].clip(-3.5, 4.2)))[:, None]
    grain = np.minimum(np.maximum(q[:, 12:], 0), gr[:, None])
    tilt = interpolate(tilt, 4)
    tilt[(gr <= 0) | (voiced <= 0)] = 0
    return gains, (grain, tilt) if grain.any() else None


def latent(tone, offset, hz, tilt, push):
    """Reproduce the seeded xorshift stream used by the native excitation."""
    state = (921381 + int(tone) * 193 + int(offset * 37)) & 0xFFFFFFFF
    draws = np.empty((len(hz), 8, 4), "f")
    flat = draws.reshape(-1)
    for i in range(len(flat)):
        state ^= (state << 13) & 0xFFFFFFFF
        state ^= state >> 17
        state ^= (state << 5) & 0xFFFFFFFF
        flat[i] = (state & 0xFFFFFF) / 8388608.0 - 1
    return np.column_stack(
        (
            0.86 * draws.sum(-1) * 0.98,
            np.clip(np.log2(hz / 250), -1, 1.3),
            np.clip(tilt / 20, -1.5, 1.25),
            np.clip((push - 0.57) * 1.9, -1, 1),
            np.clip((push - 0.69) * 2.1, -1, 1),
        )
    ).astype("f")


def excitation(run, tl, sample_hz, profile):
    """Evaluate all active pulse blocks together, then advance the slow oscillator."""
    if profile is None:
        return None
    grain, tilt = profile
    length = tl.keep
    env = interpolate(grain, FINE_HOP)[:length]
    active = env.sum(1) > 0
    if not active.any():
        return None
    amount, irregular, color, push = env[active].T
    hz = sample_hz[active]
    pos = np.cumsum(hz.astype("f8").clip(110, 650) / SR)
    block = (pos / 8).astype(int)
    tick = pos % 8
    first = np.r_[0, 0, np.flatnonzero(np.diff(block)) + 1]
    ids = np.flatnonzero(active)[first] // FINE_HOP
    code = latent(tl.note.tone, tl.note.offset, hz[first], tilt[ids], push[first])
    (y,) = run("pulses", code)
    waves = (2 * np.tanh(0.5 * y)).reshape(-1, 16, 4)
    cross = ease(np.arange(8, dtype="f")[:, None] / 8)
    texture = waves[:-1, 8:] + (waves[1:, :8] - waves[:-1, 8:]) * cross
    texture = np.concatenate((texture, waves[1:, 8:9]), axis=1)
    j = tick.astype(int)
    a = texture[block, j]
    curve = a + (texture[block, j + 1] - a) * ease((tick - j).astype("f"))[:, None]
    gain, upper, timing, hiss = curve.T
    spread = lfilter([0.0037], [1.0, -0.9963], timing + 0.6 * hiss)
    slow = np.clip(29 + 0.069 * 440 * 2 ** ((tl.note.tone - 69) / 12), 42, 80)
    phase = np.cumsum(
        (slow / SR) * np.clip(1 + 0.38 * spread + 0.23 * timing + 0.16 * gain, 0.54, 1.67)
    )
    angle = (2 * np.pi * (phase % 1)).astype("f")
    low = np.sin(angle)
    high = np.sin(2 * angle + 0.65 + 0.55 * timing)
    wave = low * (1 + 0.24 * gain) + 0.27 * high
    strain = ease((amount - 0.28) * 2.6) * (0.56 + 0.44 * ease((hz - 172) * 0.005))
    drive = amount * ((0.78 + 0.27 * strain) * wave + (0.52 + 0.40 * strain) * upper)
    drive /= np.sqrt(1 + 0.92 * drive**2)
    drift = (
        irregular * (0.021 * np.cos(angle) + 0.010 * high + 0.039 * timing) * (1 + 0.55 * strain)
    )
    breath = color * (0.52 * wave + 0.53 * hiss)
    breath /= np.sqrt(1 + 1.10 * breath**2)
    bass = 0.046 * push * low
    pressure = push * ((0.12 + 0.066 * strain) * gain + (0.043 + 0.04 * strain) * low)
    out = np.zeros((5, length), "f")
    out[:, active] = np.stack((drive, drift, breath, bass, pressure))
    return out
