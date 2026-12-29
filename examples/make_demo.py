"""Create non-musical synthetic test signals and aligned harmonic targets."""

from __future__ import annotations

import argparse
import json
import wave
from pathlib import Path

import numpy as np

RATE = 44100


def artificial_vowel(note, index):
    t = np.arange(RATE, dtype="f8") / RATE
    rng = np.random.default_rng(1421 + index)
    f0 = 440 * 2 ** ((note - 69) / 12)
    f = f0 * (1 + 0.004 * np.sin(2 * np.pi * 5.3 * t))
    phase = 2 * np.pi * np.cumsum(f) / RATE
    envelope = np.clip((t - 0.07) * 25, 0, 1) * np.clip((0.96 - t) * 10, 0, 1)
    spectrum = [(740, 110, 1.0), (1310, 170, 0.78), (2540, 185, 0.43), (3750, 240, 0.22)]
    h = np.zeros_like(t)
    for k in range(1, min(68, int(19800 / f0))):
        formants = sum(
            a * np.exp(-0.5 * ((k * f0 - peak - index * 22) / width) ** 2)
            for peak, width, a in spectrum
        )
        h += ((0.15 + formants) / k**0.86) * np.sin(k * phase + 0.08 * k * k)
    h *= 0.56 / np.abs(h).max()
    air = rng.normal(size=len(t)) * (
        0.007 * envelope + 0.03 * np.exp(-(((t - 0.052) / 0.028) ** 2))
    )
    return h * envelope + air, h * envelope


def save(path, samples):
    with wave.open(str(path), "wb") as stream:
        stream.setparams((1, 2, RATE, 0, "NONE", "not compressed"))
        stream.writeframes(np.rint(samples.clip(-1, 1) * 32767).astype("<i2").tobytes())


def generate(out):
    out = Path(out)
    out.mkdir(exist_ok=True, parents=True)
    if any(out.iterdir()):
        raise FileExistsError(f"Use an empty demo folder: {out}")
    records = []
    for i, midi in enumerate((57, 61, 65, 60)):
        x, h = artificial_vowel(midi, i)
        stem = "vowel" if i == 0 else f"vowel-{i}"
        save(out / (stem + ".wav"), x)
        save(out / (stem + "-h.wav"), h)
        records.append(
            dict(
                audio=stem + ".wav",
                harmonic=stem + "-h.wav",
                tone=midi,
                split="valid" if i == 3 else "train",
            )
        )
    (out / "manifest.jsonl").write_text(
        "".join(json.dumps(d) + "\n" for d in records), encoding="utf8"
    )

    # Values are offsets from static controls. 192 points span one second at 120 BPM.
    def points(xs, ys):
        return np.rint(np.interp(np.arange(193), xs, ys)).astype(int).tolist()

    data = dict(
        pitches=points([0, 28, 51, 106, 167, 192], [0, 0, -34, 26, 0, 0]),
        curves=dict(
            mt=points([0, 40, 148, 192], [-65, -65, 72, 72]),
            mb=points([0, 64, 182], [36, 20, -12]),
            gr=points([0, 108, 142, 170, 192], [0, 0, 30, 18, 0]),
        ),
    )
    (out / "grid.json").write_text(json.dumps(data, indent=2) + "\n", encoding="utf8")
    print("Ready:", out / "vowel.wav", out / "grid.json", out / "manifest.jsonl")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, default=Path("runs/demo"))
    generate(p.parse_args().out)
