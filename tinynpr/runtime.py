"""Lazy selection of a model runtime. ONNX execution never imports PyTorch."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np

from .constants import MODULES, WEIGHTS


def verify(folder=WEIGHTS):
    root = Path(folder)
    manifest = json.loads((root / "sha256.json").read_text(encoding="utf8"))
    expected = {
        "tinynpr.pt",
        "tinynpr.fp32",
        "layout.json",
        *(f"onnx/{name}.onnx" for name in MODULES),
    }
    if set(manifest) != expected:
        raise ValueError("Expected a manifest for all five stages and both weight files")
    for name, digest in manifest.items():
        if hashlib.sha256((root / name).read_bytes()).hexdigest() != digest:
            raise ValueError(f"Checksum mismatch: {name}")
    return manifest


class OnnxRuntime:
    def __init__(self, folder=WEIGHTS, threads=1):
        import onnxruntime as ort

        options = ort.SessionOptions()
        options.intra_op_num_threads = threads
        options.inter_op_num_threads = 1
        options.add_session_config_entry("session.intra_op.allow_spinning", "0")
        self.sessions = {
            name: ort.InferenceSession(
                str(Path(folder) / "onnx" / (name + ".onnx")),
                options,
                providers=["CPUExecutionProvider"],
            )
            for name in MODULES
        }

    def __call__(self, name, *args):
        session = self.sessions[name]
        inputs = {
            entry.name: np.ascontiguousarray(x, dtype=np.float32)
            for entry, x in zip(session.get_inputs(), args, strict=True)
        }
        return tuple(session.run(None, inputs))


class TorchRuntime:
    def __init__(self, folder=WEIGHTS, device="cpu", threads=None, checkpoint=None):
        import torch

        from .checkpoint import load

        if threads:
            torch.set_num_threads(threads)
        self.device = torch.device(device)
        self.net = load(checkpoint or Path(folder) / "tinynpr.pt", self.device)
        self.stages = self.net.stages()

    def __call__(self, name, *args):
        import torch

        with torch.inference_mode():
            tensors = [
                torch.from_numpy(np.ascontiguousarray(x, dtype=np.float32)).to(self.device)
                for x in args
            ]
            out = self.stages[name](*tensors)
            if not isinstance(out, tuple):
                out = (out,)
            return tuple(x.detach().cpu().numpy() for x in out)
