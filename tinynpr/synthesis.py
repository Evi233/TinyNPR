"""Pitch-synchronous Fourier tables and overlap-add of the three noise bands."""

from __future__ import annotations

import numpy as np
from scipy.fft import irfft

from .analysis import GRID, NOISE_BANK, ease, interpolate
from .constants import AIR, CENTERS, FINE_HOP, PARTIALS, SR, H
from .expression import excitation

MASS = (0.06, 0.35, 0.58, 0.85, 0.97, 1.0, 0.99, 0.9)
DRIFT = (0, 0.16, 0.30, 0.47, 0.54, 0.38, 0.22, 0.115)


def noise_phase(frames):
    # MT19937 raw words use the same 24 low bits as std::mt19937 in the native core.
    gen = np.random.RandomState(99173)
    words = gen.randint(0, 2**32, (frames, H + 1), dtype=np.uint32)
    angle = (words & 0xFFFFFF).astype("f") * (2 * np.pi / 16777216)
    return np.exp(1j * angle).astype("complex64")


def noise_spectrum(n, phase):
    energy = np.exp(2 * n.clip(-16, 1)) @ NOISE_BANK.T
    return phase * (np.sqrt(energy.clip(1e-20)) * (2 * H / np.sqrt(2.0))).astype("f")


def denoised(n, delta):
    hz = CENTERS.astype("f")
    restore = 6 * (1 - 0.96 * ease((hz - 1650) / 3300))
    reduce = 10 - 4 * ease((hz - 3000) / 5500)
    return n - 0.11512925465 * delta[:, None] * np.where(delta[:, None] < 0, restore, reduce)


def sample(table, address):
    i = np.floor(address).astype(int)
    u = address - i.astype("f")
    rows = np.arange(len(address)) // H
    a = table[rows, (i - 1) % H]
    b = table[rows, i % H]
    c = table[rows, (i + 1) % H]
    d = table[rows, (i + 2) % H]
    return b + 0.5 * u * (c - a + u * (2 * a - 5 * b + 4 * c - d + u * (3 * (b - c) + d - a)))


def harmonic(table, addr, blend):
    first = sample(table[:-1], addr)
    return first + blend * (sample(table[1:], addr) - first)


def noise_wave(z, i, j, c, s):
    a = np.zeros_like(z)
    a[:, i:j] = z[:, i:j]
    wave = irfft(a, n=2 * H, axis=1)
    return wave[:-1, H:].reshape(-1)[: len(c)] * c + wave[1:, :H].reshape(-1)[: len(s)] * s


def crossfade(windows):
    # Monotone CDF at eight knots, with implicit endpoint 1.
    knots = np.concatenate((windows, np.ones_like(windows[:, :, :1])), axis=2)
    u = np.arange(H // 8, dtype="f") / (H // 8)
    a = knots[:, :, :-1, None]
    v = a + u * (knots[:, :, 1:, None] - a)
    return v.transpose(1, 0, 2, 3).reshape(2, -1)


def quiet_gain(tl, x, predicted, gain):
    peak = float(np.max(abs(x)))
    if peak <= 1e-7:
        return 0.0
    energy = 0.0
    for start in range(0, tl.keep, 65536):
        pos = tl.position(np.arange(start, min(tl.keep, start + 65536)), level_reference=True)
        original = x[pos.astype(int).clip(0, len(x) - 1)].astype("f8")
        energy += float(np.sum(original**2))
    if energy < 1e-15:
        return 0.0
    rel = np.sqrt(energy / tl.keep) / peak
    if rel >= 0.18:
        return gain
    power = float(np.sum(predicted.astype("f8") ** 2))
    if power <= 1e-20:
        return gain
    depth = ease((-20 * np.log10(rel) - 15) / 9)
    reference = (0.5 / peak) ** (tl.note.compression * 0.01) * tl.note.volume * 0.01
    ceiling = reference * np.sqrt(energy / power)
    return gain * (ceiling / gain) ** depth if ceiling < gain else gain


def reconstruct(run, tl, x, fields, fine, style, grain, voiced, strong):
    h, n, phase, win = fields
    hz = interpolate(tl.f0, H)[: tl.keep]
    addr = (np.remainder(np.cumsum(hz.astype("f8") / SR), 1) * H).astype("f")
    pulse = excitation(run, tl, hz, grain)
    dn = tl.note.levels("dn", tl.frames, H)
    change = np.where(dn <= 50, voiced, strong) * (dn - 50) / 50
    roll = np.clip((0.496 * SR - tl.f0[:, None] * GRID) / (0.06 * SR), 0, 1)
    coeff = (np.exp(h.clip(-16, 1)) * roll * (H / np.sqrt(2.0))).astype("f") * np.exp(1j * phase)
    random = noise_phase(tl.frames)
    neutral = np.zeros(tl.keep, "f")
    output = np.zeros_like(neutral)
    # Keep sample-domain buffers bounded for long sustained notes.
    for i in range(0, (tl.keep + H - 1) // H, 64):
        j = min(i + 64, (tl.keep + H - 1) // H)
        block = slice(i * H, min(j * H, tl.keep))
        frame = slice(i, j + 1)
        pos = addr[block]
        count = len(pos)
        g, b = crossfade(win[i:j])[:, :count]
        c, s = np.cos(b * (np.pi / 2)), np.sin(b * (np.pi / 2))
        gain = interpolate(fine[4 * i : 4 * j + 1], FINE_HOP)[:count]
        scale = interpolate(style[4 * i : 4 * j + 1], FINE_HOP)[:count]
        if pulse is not None:
            drive, drift, breath, bass, pressure = pulse[:, block]
        for band, (a, e) in enumerate(zip(PARTIALS, PARTIALS[1:])):
            z = np.zeros((j - i + 1, H // 2 + 1), "complex64")
            z[:, a + 1 : e + 1] = coeff[frame, a:e]
            table = irfft(z, n=H, axis=-1)
            base = harmonic(table, pos, g)
            v = base * gain[:, band]
            neutral[block] += v
            if pulse is not None:
                if band > 0:
                    v = harmonic(table, pos + H * drift * DRIFT[band], g) * gain[:, band]
                else:
                    output[block] += v * bass
                mod = (1 + MASS[band] * drive) * (1 + (1 - MASS[band] * 0.65) * pressure)
                v = v * mod
            output[block] += v * scale[:, band]
        z = noise_spectrum(n[frame], random[frame])
        z2 = (
            noise_spectrum(denoised(n[frame], change[frame]), random[frame])
            if np.any(change[frame])
            else None
        )
        for band, (a, e) in enumerate(zip(AIR, AIR[1:]), 8):
            v = noise_wave(z, a, e, c, s)
            neutral[block] += v * gain[:, band]
            if z2 is not None:
                v = noise_wave(z2, a, e, c, s)
            if pulse is not None:
                v = v * (1 + breath)
            output[block] += v * gain[:, band] * scale[:, band]
    peak = max(1e-5, float(np.max(abs(neutral))))
    gain = (
        float(np.clip((0.5 / peak) ** (tl.note.compression * 0.01), 0.10, 3))
        * tl.note.volume
        * 0.01
    )
    gain = quiet_gain(tl, x, neutral, min(gain, 0.97 / peak))
    output *= min(gain, 0.97 / max(1e-5, float(np.max(abs(output)))))
    if not np.isfinite(output).all():
        raise FloatingPointError("Non-finite synthesized audio")
    return output
