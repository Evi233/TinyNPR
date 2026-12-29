"""Lossless TinyNPR 0.1.0 FP32 parameter I/O. No training data or optimizer state."""

from __future__ import annotations

import json
import struct
from pathlib import Path

import numpy as np
import torch

from .constants import WEIGHTS
from .networks import TinyNPR

HEADER = struct.pack("<8sII", b"TNPR0501", 144, 4)
COUNT = 324_971


def layout():
    return json.loads((WEIGHTS / "layout.json").read_text(encoding="utf8"))


def read_raw(path: Path):
    blob = Path(path).read_bytes()
    if not blob.startswith(HEADER) or len(blob) != len(HEADER) + COUNT * 4:
        raise ValueError("Expected TinyNPR 0.1.0 FP32 data")
    pos = len(HEADER)
    state = {}
    for row in layout():
        arr = np.frombuffer(blob, dtype="<f4", count=row["size"], offset=pos)
        state[row["name"]] = torch.from_numpy(
            arr.astype(np.float32, copy=True).reshape(row["shape"])
        )
        pos += arr.nbytes
    if pos != len(blob):
        raise ValueError("Model layout mismatch")
    return state


def pack(state):
    data = bytearray(HEADER)
    spec = layout()
    if list(state) != [row["name"] for row in spec]:
        raise ValueError("Parameter name or order mismatch")
    for row in spec:
        name = row["name"]
        x = state[name]
        if x.dtype != torch.float32 or list(x.shape) != row["shape"] or not torch.isfinite(x).all():
            raise ValueError(f"Invalid FP32 tensor: {name}")
        data.extend(x.detach().cpu().contiguous().numpy().astype("<f4", copy=False).tobytes())
    return bytes(data)


def load(path: Path | str = WEIGHTS / "tinynpr.pt", device="cpu"):
    path = Path(path)
    if path.suffix == ".fp32":
        state = read_raw(path)
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
    pack(state)
    net = TinyNPR()
    net.load_state_dict(state, strict=True)
    return net.eval().to(device)
