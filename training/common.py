"""Utilities shared by the self-contained training recipes."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path

import numpy as np
import torch

from tinynpr import SR, Engine, Note
from tinynpr.audio import read_wave
from tinynpr.constants import WEIGHTS
from tinynpr.expression import encode, statistics


def options(description, lr):
    p = argparse.ArgumentParser(description=description)
    p.add_argument("manifest", type=Path)
    p.add_argument("--out", type=Path, required=True, help="New directory for checkpoint and log")
    p.add_argument("--initial", type=Path, default=WEIGHTS / "tinynpr.pt")
    p.add_argument("--steps", type=int, default=200)
    p.add_argument("--batch", type=int, default=4)
    p.add_argument("--lr", type=float, default=lr)
    p.add_argument("--device", default="cpu")
    p.add_argument("--threads", type=int, default=2)
    p.add_argument("--seed", type=int, default=2209)
    args = p.parse_args()
    if min(args.steps, args.batch, args.threads) < 1 or not math.isfinite(args.lr) or args.lr <= 0:
        p.error("steps, batch, threads and learning rate must be positive")
    if args.out.exists() and any(args.out.iterdir()):
        p.error("--out must be empty")
    torch.manual_seed(args.seed)
    torch.set_num_threads(args.threads)
    return args


def records(path):
    seen = {}
    count = {"train": 0, "valid": 0}
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        row = json.loads(line)
        split = row["split"]
        if split not in count:
            raise ValueError(f"Line {lineno}: split must be train or valid")
        x = read_wave(path.parent / row["audio"])
        if len(x) < 4096 or len(x) > 30 * SR or np.max(abs(x)) < 1e-6:
            raise ValueError(
                f"Line {lineno}: use non-silent clips between 4096 samples and 30 seconds"
            )
        key = hashlib.sha256(x.tobytes()).digest()
        if seen.setdefault(key, split) != split:
            raise ValueError(f"Line {lineno}: the same PCM occurs in training and validation")
        count[split] += 1
        yield split, row, x
    if not all(count.values()):
        raise ValueError("Provide at least one recording per split")


def expression_data(args):
    """Cache 24-D encoder inputs and unnormalized powers on neutral, fixed-pitch runs."""
    ref = Engine("torch", device=args.device, threads=args.threads, checkpoint=args.initial)
    sets = {"train": [], "valid": []}
    for split, row, x in records(args.manifest):
        note = Note(tone=row["tone"], length=max(1, round(len(x) * 1000 / SR)))
        tl, (h, n, _, _), fine, _, _ = ref.acoustic(x, note)
        power, _ = statistics(tl.f0, h, n, fine)
        features, _ = encode(tl.f0, power, tl.active)
        data = np.column_stack((features, power, tl.f0))[tl.active]
        if len(data) < 32:
            raise ValueError("Use at least 32 frames (~0.38 seconds) per expression clip")
        sets[split].append(torch.tensor(data, device=args.device, dtype=torch.float32))
    return ref.run.net, sets


def sample_windows(data, rng, batch, size):
    chunks = []
    for _ in range(batch):
        item = data[int(rng.integers(len(data)))]
        i = int(rng.integers(len(item) - size + 1))
        chunks.append(item[i : i + size])
    return torch.stack(chunks)


def train(args, model, params, objective, apply=lambda: None):
    """Use a reproducible validation subset and save only the best complete state_dict."""
    params = list(params)
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.008)
    args.out.mkdir(parents=True, exist_ok=True)
    print(f"Trainable parameters: {sum(v.numel() for v in params):,}")
    best = math.inf
    interval = max(1, args.steps // 10)
    rng = np.random.default_rng(args.seed)
    dest = args.out / "best.pt"
    with (args.out / "metrics.jsonl").open("x", encoding="utf8") as log:
        for i in range(1, args.steps + 1):
            opt.zero_grad(set_to_none=True)
            loss = objective("train", rng)
            if not torch.isfinite(loss):
                raise FloatingPointError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 0.75, error_if_nonfinite=True)
            opt.step()
            if i not in (1, args.steps) and i % interval:
                continue
            with (
                torch.no_grad(),
                torch.random.fork_rng(devices=[] if args.device == "cpu" else None),
            ):
                torch.manual_seed(371)
                dev = objective("valid", np.random.default_rng(371)).item()
                if not math.isfinite(dev):
                    raise FloatingPointError("Non-finite validation loss")
                if dev < best:
                    apply()
                    temp = dest.with_suffix(".tmp")
                    torch.save(model.state_dict(), temp)
                    os.replace(temp, dest)
                    best = dev
            row = dict(step=i, training=loss.item(), validation=dev, best=best)
            print(json.dumps(row), file=log, flush=True)
            print(f"step {i:>5}  train {loss.item():.5f}  valid {dev:.5f}", flush=True)
    print("Checkpoint", dest)
