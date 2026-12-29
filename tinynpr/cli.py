"""Small command line frontend, with no host or voicebank installation required."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from time import perf_counter

from .audio import read_wave, write_wave
from .constants import SR, WEIGHTS
from .engine import Engine
from .runtime import verify
from .score import Note


def _io_options(cmd):
    cmd.add_argument("input", type=Path)
    cmd.add_argument("--backend", choices=["onnx", "torch"], default="onnx")
    cmd.add_argument(
        "--weights", type=Path, default=WEIGHTS, help="directory containing an exported model"
    )
    cmd.add_argument("--checkpoint", type=Path, help="custom .pt or .fp32 file for --backend torch")
    cmd.add_argument("--device", default="cpu", help="PyTorch device, e.g. cpu or cuda")
    cmd.add_argument("--threads", type=int, default=1)
    cmd.add_argument("--force", action="store_true", help="allow replacing existing WAV outputs")


def parser():
    p = argparse.ArgumentParser(prog="tinynpr", description="TinyNPR Expressive 0.1.0, 44.1 kHz")
    commands = p.add_subparsers(dest="task", required=True)
    render = commands.add_parser("render", help="synthesize one phoneme")
    _io_options(render)
    render.add_argument("output", type=Path)
    render.add_argument("--tone", default="C4", help="target note name or MIDI number")
    render.add_argument("--length", type=int, default=800, help="output duration in ms")
    render.add_argument("--offset", type=float, default=0.0, help="source start in ms")
    render.add_argument(
        "--consonant", type=float, default=0.0, help="fixed region after offset in ms"
    )
    render.add_argument(
        "--cutoff",
        type=float,
        default=0.0,
        help="trim from end, or negative duration from offset in ms",
    )
    render.add_argument("--velocity", type=int, default=100)
    render.add_argument("--volume", type=int, default=100)
    render.add_argument("--compression", type=int, default=86, help="UTAU P flag")
    render.add_argument("--loop", action="store_true", help="UTAU e flag")
    render.add_argument("--tempo", type=float, default=120.0, help="BPM for a 5-tick control grid")
    for name, desc, default in [
        ("mt", "tension", 0),
        ("mb", "breath", 0),
        ("ex", "excitement", 0),
        ("gr", "growl", 0),
        ("dn", "denoise", 50),
    ]:
        render.add_argument("--" + name, type=int, default=default, help=desc)
    render.add_argument(
        "--grid",
        type=Path,
        help="JSON object with pitches and optional curves at 5 ticks per point",
    )
    render.add_argument(
        "--float", dest="floating", action="store_true", help="write a 32-bit float WAV"
    )
    sep = commands.add_parser("separate", help="split original signal into two float WAV files")
    _io_options(sep)
    sep.add_argument("harmonic", type=Path)
    sep.add_argument("residual", type=Path)
    check = commands.add_parser(
        "verify", help="check hashes without importing either model runtime"
    )
    check.add_argument("--weights", type=Path, default=WEIGHTS)
    return p


def ensure_distinct(inputs, outputs, force):
    known = list(inputs)
    for p in outputs:
        if p.suffix.lower() != ".wav":
            raise ValueError("Output paths must end with .wav")
        for other in known:
            if p.resolve() == other.resolve() or (
                p.exists() and other.exists() and p.samefile(other)
            ):
                raise ValueError("Input and output paths must all be distinct")
        if p.exists() and not force:
            raise FileExistsError(f"{p} already exists; pass --force to replace it")
        known.append(p)


def main(argv=None):
    p = parser()
    args = p.parse_args(argv)
    try:
        if args.task == "verify":
            print(f"Verified {len(verify(args.weights))} files in {args.weights}")
            return
        inputs = [args.input]
        if args.checkpoint is not None:
            inputs.append(args.checkpoint)
        if args.task == "render":
            spec = {}
            if args.grid is not None:
                spec = json.loads(args.grid.read_text(encoding="utf-8-sig"))
                if not isinstance(spec, dict) or set(spec) - {"pitches", "curves"}:
                    raise ValueError("Only pitches and curves are valid grid keys")
                inputs.append(args.grid)
            opts = {k: v for k, v in vars(args).items() if k in Note.__dataclass_fields__}
            note = Note(**opts, **spec)
            paths = [args.output]
        else:
            paths = [args.harmonic, args.residual]
        ensure_distinct(inputs, paths, args.force)
        x = read_wave(args.input)
        model = Engine(
            args.backend,
            weights=args.weights,
            threads=args.threads,
            device=args.device,
            checkpoint=args.checkpoint,
        )
        t0 = perf_counter()
        if args.task == "render":
            waves = [model.render(x, note)]
        else:
            waves = model.separate(x)
        elapsed = perf_counter() - t0
        for path, y in zip(paths, waves, strict=True):
            write_wave(path, y, floating=args.task == "separate" or args.floating, force=args.force)
        print(
            f"{args.backend} | {len(waves[0]) / SR:.3f} s of audio | compute {elapsed:.3f} s | 44,100 Hz"
        )
    except (OSError, ValueError, TypeError, RuntimeError, ImportError, FloatingPointError) as e:
        p.error(str(e))
