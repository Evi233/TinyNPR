"""WAV I/O. Rate conversion follows the native windowed sinc table."""

from __future__ import annotations

import math
from pathlib import Path

import numpy as np
import soundfile as sf

from .constants import SR
from .engine import check_wave


def convert_rate(x, rate):
    if not 8000 <= rate <= 192000:
        raise ValueError("Expected 8 to 192 kHz audio")
    if rate == SR:
        return x
    divisor = math.gcd(rate, SR)
    step, period = rate // divisor, SR // divisor
    phases = min(period, 4096)
    cutoff = min(1.0, SR / rate)
    radius = math.ceil(14 / cutoff)
    offsets = np.arange(1 - radius, radius + 1)
    a = offsets - np.arange(phases)[:, None] / phases
    table = np.sinc(cutoff * a) * (0.5 + 0.5 * np.cos(np.pi * a / radius))
    table /= table.sum(1, keepdims=True)
    out = np.empty(math.floor(len(x) * SR / rate + 0.5), "f")
    for i in range(0, len(out), 8192):
        t = np.arange(i, min(i + 8192, len(out)), dtype=np.int64) * step
        cell = ((t % period) * phases + period // 2) // period
        centers = t // period + (cell == phases)
        index = (centers[:, None] + offsets) % (2 * len(x) - 2)
        clipped = np.minimum(index, 2 * len(x) - 2 - index)
        out[i : i + len(t)] = (x[clipped] * table[cell % phases]).sum(1)
    return out


def read_wave(path):
    with sf.SoundFile(path) as s:
        if len(s) < 2 or len(s) > 300 * s.samplerate or not 1 <= s.channels <= 64:
            raise ValueError("Expected a non-empty recording of at most 300 seconds")
        # Match the host's first-channel convention even for stereo voicebanks.
        x = np.concatenate(
            [v[:, 0].copy() for v in s.blocks(blocksize=65536, dtype="float32", always_2d=True)]
        )
        return check_wave(convert_rate(x, s.samplerate))


def write_wave(path, x, *, floating=False, force=False):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    x = check_wave(x)
    if floating:
        data = x
    else:
        data = np.copysign(np.floor(np.minimum(np.abs(x), 1.0) * 32767 + 0.5), x).astype("<i2")
    # Python's exclusive-create mode is atomic and raises FileExistsError.
    with path.open("wb" if force else "xb") as stream:
        sf.write(stream, data, SR, format="WAV", subtype="FLOAT" if floating else "PCM_16")
