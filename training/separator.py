"""Tune only the 1,170-parameter complex mask using aligned source/harmonic WAVs."""

from __future__ import annotations

import numpy as np
import torch

from tinynpr.analysis import features, stft
from tinynpr.audio import read_wave
from tinynpr.checkpoint import load
from tinynpr.constants import H

from .common import options, records, train


def prepare(x, y):
    z, h = stft(x), stft(y)
    target = h * z.conj() / (np.abs(z) ** 2 + 1e-9)
    weight = np.abs(z) / max(1e-4, float(np.abs(z).max()))
    return np.concatenate(
        (features(z), np.stack((target.real, target.imag, weight), axis=2)), axis=2
    )


def loss(net, data):
    pred = net(data[..., :16])
    diff = (pred - data[..., 16:18]).square().sum(-1)
    w = data[..., 18]
    term = diff.clamp_max(3) * w.pow(1.35) * 12 + (1e-5 + diff.clamp_max(6)).sqrt() * (
        w + 0.20 * w.pow(0.34)
    )
    # Ignore patch borders, where the temporal and spectral context is incomplete.
    return term[:, 2:-2, 6:-6].mean() * 22


def main():
    args = options(__doc__, 0.0002)
    model = load(args.initial, args.device)
    model.requires_grad_(False)
    model.sep.requires_grad_(True)
    sets = {"train": [], "valid": []}
    for split, row, x in records(args.manifest):
        y = read_wave(args.manifest.parent / row["harmonic"])
        if len(x) != len(y):
            raise ValueError("Source and harmonic target must have matching lengths")
        sets[split].append((x, y))

    def objective(split, rng):
        data = sets[split]
        patches = []
        for _ in range(args.batch):
            x, y = data[int(rng.integers(len(data)))]
            start = int(rng.integers(max(1, len(x) - 24 * H + 1)))

            def chunk(v):
                a = v[start : start + 24 * H]
                return np.pad(a, (0, 24 * H - len(a)))

            block = prepare(chunk(x), chunk(y))
            # Favor low bands while still supervising the full bandwidth.
            left = min(1025 - 80, int(rng.random() ** 2 * (1026 - 80)))
            patches.append(block[:, left : left + 80])
        return loss(model.sep, torch.from_numpy(np.stack(patches)).to(args.device))

    train(args, model, model.sep.parameters(), objective)


if __name__ == "__main__":
    main()
