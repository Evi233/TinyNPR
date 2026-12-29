"""Single-note timing and original UTAU expression grids. Times are in milliseconds."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass, field
from numbers import Integral, Real
from typing import Mapping, Sequence

import numpy as np

from .constants import FINE_HOP, SR, B, H, R

AXES = ("mt", "mb", "ex", "gr", "dn")
NOTES = {"C": 0, "D": 2, "E": 4, "F": 5, "G": 7, "A": 9, "B": 11}


def midi(note):
    text = str(note)
    if re.fullmatch(r"-?\d+", text):
        return int(text)
    match = re.fullmatch(r"([a-gA-G])([#b]?)(-?\d)", text)
    if not match:
        raise ValueError(
            f"Expected a note name such as C4, F#4, Bb3, or a MIDI number, got {note!r}"
        )
    key, accidental, octave = match.groups()
    return 12 * (int(octave) + 1) + NOTES[key.upper()] + {"": 0, "#": 1, "b": -1}[accidental]


@dataclass(frozen=True)
class Note:
    tone: int | str = 60
    length: int = 800
    offset: float = 0.0
    consonant: float = 0.0
    cutoff: float = 0.0
    velocity: int = 100
    volume: int = 100
    tempo: float = 120.0
    compression: int = 86
    loop: bool = False
    mt: int = 0
    mb: int = 0
    ex: int = 0
    gr: int = 0
    dn: int = 50
    pitches: Sequence[int] = ()
    curves: Mapping[str, Sequence[int]] = field(default_factory=dict)

    def __post_init__(self):
        object.__setattr__(self, "tone", midi(self.tone))
        for name, lo, hi in [
            ("tone", 0, 107),
            ("length", 1, 60000),
            ("velocity", 0, 200),
            ("volume", 0, 200),
            ("compression", -100, 200),
            ("mt", -100, 100),
            ("mb", -100, 100),
            ("ex", -100, 100),
            ("gr", 0, 100),
            ("dn", 0, 100),
        ]:
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Integral) or not lo <= v <= hi:
                raise ValueError(f"{name} must be an integer in [{lo}, {hi}]")
        for name in ("offset", "consonant", "cutoff", "tempo"):
            v = getattr(self, name)
            if isinstance(v, bool) or not isinstance(v, Real) or not math.isfinite(v):
                raise ValueError(f"Invalid {name}")
        if (
            not 0 < self.tempo < 600000
            or self.offset < 0
            or not 0 <= self.consonant <= 10000
            or not isinstance(self.loop, bool)
        ):
            raise ValueError("Invalid tempo, offset, consonant or loop")

        def checked(v, lo, hi):
            a = np.asarray(v)
            if (
                a.ndim != 1
                or a.size > 200000
                or (a.size and (a.dtype.kind not in "iu" or np.any(a < lo) or np.any(a > hi)))
            ):
                raise ValueError(f"Expected a one-dimensional integer grid in [{lo}, {hi}]")
            return tuple(map(int, a))

        pitch = checked(self.pitches, -2048, 2047)
        if not isinstance(self.curves, Mapping) or set(self.curves) - set(AXES):
            raise ValueError("Unknown curve. Use mt, mb, ex, gr or dn")
        curves = {k: checked(v, -100, 100) for k, v in self.curves.items()}
        if any(len(v) == 0 for v in curves.values()):
            raise ValueError("Empty expression grid")
        if not pitch and curves:
            pitch = (0,) * len(next(iter(curves.values())))
        if any(len(v) != len(pitch) for v in curves.values()):
            raise ValueError("All expression curves must use the pitch grid")
        object.__setattr__(self, "pitches", pitch)
        object.__setattr__(self, "curves", curves)

    def levels(self, name, n, hop=FINE_HOP):
        base = getattr(self, name)
        if name in self.curves:
            v = self.curves[name]
            t = np.arange(n) * hop * self.tempo * 96 / (60 * SR)
            values = base + np.interp(t, np.arange(len(v)), v)
        else:
            values = np.full(n, base)
        return np.clip(values, 0 if name in ("dn", "gr") else -100, 100).astype("f")


def pitch_hz(note, n):
    # Local cubic Hermite interpolation of the 5-tick pitch offsets.
    q = np.array((*note.pitches, 0.0), dtype="f8")
    u = np.clip(np.arange(n) * H / SR * (note.tempo * 96 / 60), 0, len(q) - 1)
    if len(q) < 3:
        cents = np.interp(u, np.arange(len(q)), q)
    else:
        m = np.zeros(len(q) + 3)
        m[2:-2] = np.diff(q)
        m[1] = 2 * m[2] - m[3]
        m[0] = 2 * m[1] - m[2]
        m[-2] = 2 * m[-3] - m[-4]
        m[-1] = 2 * m[-2] - m[-3]
        a, b = abs(m[3:] - m[2:-1]), abs(m[1:-2] - m[:-3])
        d = np.where(
            a + b > 0,
            (a * m[1:-2] + b * m[2:-1]) / np.maximum(a + b, 1e-9),
            0.5 * (m[1:-2] + m[2:-1]),
        )
        i = np.minimum(u.astype(int), len(q) - 2)
        w = u - i
        diff = q[i + 1] - q[i]
        cents = q[i] + w * (
            d[i] + w * (3 * diff - 2 * d[i] - d[i + 1] + w * (d[i] + d[i + 1] - 2 * diff))
        )
    return np.clip(440 * np.exp2((note.tone - 69 + cents * 0.01) / 12), 35, 1800)


class Timeline:
    def __init__(self, note: Note, size: int):
        self.note = note
        self.size = size
        self.off = note.offset * 0.001 * SR
        self.cons = note.consonant * 0.001 * SR
        self.end = (
            self.off - note.cutoff * 0.001 * SR
            if note.cutoff < 0
            else size // 128 * 128 - note.cutoff * 0.001 * SR
        )
        self.tail = self.end - self.off - self.cons
        self.duration = note.length * 0.001 * SR
        self.keep = int(self.duration)
        self.speed = min(1.0, self.tail / self.duration)
        self.vel = 2 ** (1 - note.velocity * 0.01)
        if self.off >= size or self.tail <= 0 or self.end > size + SR * 0.006:
            raise ValueError("OTO must leave a positive vowel and end inside the recording")
        self.first = max(0, math.floor((self.off - 9 * H) / H) * H)
        self.last = min(
            size,
            math.ceil((min(self.end, self.off + self.cons + self.duration + 5 * H) + 9 * H) / H)
            * H,
        )
        self.frames = self.keep // H + 4
        t = np.arange(self.frames) * H
        age = t - self.cons * self.vel
        pos = (self.position(t) - self.first) / H
        self.center = np.floor(pos + 0.5).astype(int)
        f = pitch_hz(note, self.frames)
        pitch = np.log2(f / 250).astype("f")
        slope = np.clip(np.diff(pitch) * 12, -2, 2)
        speed = 1.0 if note.loop else self.speed
        self.ctrl = np.column_stack(
            (
                pos - self.center,
                f,
                pitch,
                np.r_[0.0, slope],
                np.r_[slope, 0.0],
                np.clip(age / (4 * H), -2, 2),
                np.clip(age / self.duration, -1, 1),
                np.clip(t / (5 * H), 0, 1),
                np.clip((self.duration - t) / (4 * H), -1, 1),
                0.5 * np.log2(np.where(age < 0, 1 / self.vel, speed)).clip(-5, 3),
                np.full_like(f, 0.5 * np.clip(np.log2(max(0.005, speed)), -5, 3)),
                np.full_like(f, np.log2(self.vel)),
                np.full_like(f, float(note.loop)),
                np.full_like(f, 0.5 * np.clip(np.log2(self.duration / SR * 2), -3, 4)),
            )
        ).astype("f")
        self.f0 = self.ctrl[:, 1]
        self.active = t < self.keep

    def position(self, t, level_reference=False):
        age = t - self.cons * self.vel
        start = self.off + self.cons
        if self.note.loop:
            if level_reference:
                span = max(1.0, self.tail)
            else:
                left = np.floor(start / 128 + 0.5)
                start = (left + 0.5) * 128
                span = max(128.0, (np.floor(self.end / 128 + 0.5) - left - 1) * 128)
            z = np.maximum(0, self.off + self.cons + age - start)
            tail = start + span - abs(z % (2 * span) - span)
        else:
            tail = start + age * self.speed
        return np.where(age < 0, self.off + t / self.vel, tail)

    def context(self, tokens):
        ix = np.clip(self.center[:, None] + np.arange(-R, R + 1), 0, len(tokens) - 1)
        center = tokens[ix[: self.keep // H + 1, R], :B]
        peak = 0.5 * np.log(np.exp(2 * center).sum(axis=-1).clip(1e-20)).max()
        gain = np.clip(-1.8 - peak, -3, 7)
        return (tokens[ix] + gain).astype("f")
