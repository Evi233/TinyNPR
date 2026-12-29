"""Self-supervised masked reconstruction on the expression encoder. No paired stems required."""

from __future__ import annotations

import torch
from torch import nn

from .common import expression_data, options, sample_windows, train


def masked_loss(voice, projection, v):
    mask = torch.rand_like(v) < 0.20
    coarse = torch.rand((len(v), 8, 1), device=v.device) < 0.15
    mask = mask | coarse.repeat_interleave(4, dim=1)
    noisy = torch.where(mask, 0.0, v + 0.025 * torch.randn_like(v))
    pred = projection(voice.encode(noisy))
    return ((pred - v[:, :, :16]).abs() * (mask[:, :, :16] + 0.05)).mean()


def main():
    args = options(__doc__, 0.0001)
    model, data = expression_data(args)
    model.requires_grad_(False)
    encoder = [model.voice.embed, model.voice.layers]
    for layer in encoder:
        layer.requires_grad_(True)
    projection = nn.Linear(64, 16).to(args.device)

    def objective(split, rng):
        features = sample_windows(data[split], rng, args.batch, 32)[:, :, :24]
        return masked_loss(model.voice, projection, features)

    params = [p for layer in [*encoder, projection] for p in layer.parameters()]
    # Only the inference encoder is retained, the auxiliary projection is discarded.
    train(args, model, params, objective)


if __name__ == "__main__":
    main()
