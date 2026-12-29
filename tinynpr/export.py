"""Export the original trained tensors to PyTorch and portable ONNX graphs."""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
from pathlib import Path

import numpy as np
import onnx
import torch
from onnx import numpy_helper

from .checkpoint import COUNT, load, pack
from .constants import MODULES, PREFIXES, WEIGHTS

# First two axes are batch and time, except pulses (blocks, 12).
PORTS = {
    "separator": ({"features": (1, 9, 1025, 16)}, ["mask"]),
    "decoder": (
        {"context": (1, 8, 9, 336), "control": (1, 8, 14)},
        ["harmonics", "noise", "phase", "windows"],
    ),
    "articulation": ({"features": (1, 32, 40)}, ["gains"]),
    "expression": ({"features": (1, 8, 24)}, ["heads"]),
    "pulses": ({"latent": (3, 12)}, ["texture"]),
}


def graph_state(path, prefix):
    graph = onnx.load(path)
    onnx.checker.check_model(graph, full_check=True)
    return {prefix + "." + x.name: numpy_helper.to_array(x) for x in graph.graph.initializer}


def validate(folder: Path):
    """Compare every parameter, including its name, dimensions and original bytes."""
    state = load(folder / "tinynpr.pt").state_dict()
    raw = pack(state)
    if raw != (folder / "tinynpr.fp32").read_bytes():
        raise ValueError("Inconsistent .pt and .fp32 weights")
    reads = {}
    for name, prefix in zip(MODULES, PREFIXES, strict=True):
        tensors = graph_state(folder / "onnx" / (name + ".onnx"), prefix)
        if reads.keys() & tensors.keys():
            raise ValueError(f"Duplicate parameter in {name}")
        reads.update(tensors)
    if set(reads) != set(state):
        raise ValueError(f"Unexpected ONNX tensor set: {set(reads) ^ set(state)}")
    for k, v in state.items():
        z = reads[k]
        if z.dtype != np.float32 or z.shape != tuple(v.shape) or z.tobytes() != v.numpy().tobytes():
            raise ValueError(f"Parameter changed during ONNX export: {k}")
    print(f"Verified {len(state)} tensors / {COUNT:,} FP32 parameters")
    print("Raw SHA-256", hashlib.sha256(raw).hexdigest())


def export(source, folder):
    net = load(source)
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "onnx").mkdir(exist_ok=True)
    if folder.resolve() != WEIGHTS.resolve():
        shutil.copyfile(WEIGHTS / "layout.json", folder / "layout.json")
    state = net.state_dict()
    (folder / "tinynpr.fp32").write_bytes(pack(state))
    torch.save(state, folder / "tinynpr.pt")
    for name, stage in net.stages().items():
        inputs, outputs = PORTS[name]
        sample = [torch.zeros(size) for size in inputs.values()]
        if name == "decoder":
            sample[-1][:, :, 1] = 220
        axes = {0: "blocks"} if name == "pulses" else {0: "batch", 1: "time"}
        if name == "separator":
            axes[2] = "bins"
        dynamic = {port: dict(axes) for port in [*inputs, *outputs]}
        target = folder / "onnx" / (name + ".onnx")
        print("Exporting", target.name, flush=True)
        torch.onnx.export(
            stage,
            tuple(sample),
            str(target),
            opset_version=17,
            input_names=list(inputs),
            output_names=outputs,
            dynamic_axes=dynamic,
            do_constant_folding=False,
            dynamo=False,
            external_data=False,
        )
    validate(folder)
    files = [
        folder / "tinynpr.fp32",
        folder / "tinynpr.pt",
        folder / "layout.json",
        *sorted((folder / "onnx").glob("*.onnx")),
    ]
    manifest = {
        p.relative_to(folder).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest() for p in files
    }
    (folder / "sha256.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", type=Path, default=WEIGHTS / "tinynpr.fp32")
    p.add_argument("--out", type=Path, default=Path("runs/export"))
    p.add_argument(
        "--verify", action="store_true", help="check all tensors in --out without exporting"
    )
    args = p.parse_args()
    if args.verify:
        validate(args.out)
    else:
        if args.out.exists() and any(args.out.iterdir()):
            p.error("--out must be an empty or new directory")
        export(args.source, args.out)


if __name__ == "__main__":
    main()
