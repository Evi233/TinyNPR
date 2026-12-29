"""High-level single-note inference for both backends."""

from __future__ import annotations

from pathlib import Path

import numpy as np

from .analysis import articulation_inputs, encode_source, istft, masked, profile, stft
from .constants import SR, WEIGHTS
from .expression import predict
from .runtime import OnnxRuntime, TorchRuntime
from .score import Note, Timeline
from .synthesis import reconstruct


def check_wave(wave):
    x = np.asarray(wave, dtype="f")
    if x.ndim != 1 or not 2 <= len(x) <= 300 * SR or not np.isfinite(x).all():
        raise ValueError("Expected finite mono samples at 44.1 kHz, maximum 300 s")
    return x


class Engine:
    """Reuse an instance across notes. Input and output are mono sample arrays."""

    def __init__(
        self,
        backend="onnx",
        *,
        weights: Path | str = WEIGHTS,
        device="cpu",
        threads=1,
        checkpoint=None,
    ):
        if threads < 1:
            raise ValueError("threads must be positive")
        if backend == "onnx":
            if device != "cpu" or checkpoint is not None:
                raise ValueError("Use CPU and --weights for ONNX, or select the torch backend")
            self.run = OnnxRuntime(weights, threads)
        elif backend == "torch":
            self.run = TorchRuntime(weights, device, threads, checkpoint)
        else:
            raise ValueError("backend must be torch or onnx")

    def separate(self, wave):
        """Return complementary harmonic and residual signals of the source recording."""
        x = check_wave(wave)
        h = istft(masked(self.run, stft(x)), len(x))
        return h, x - h

    def acoustic(self, wave, note: Note):
        """Return timeline, adjusted fields, articulation gains and denoise confidences."""
        x = check_wave(wave)
        tl = Timeline(note, len(x))
        tokens = encode_source(self.run, x[tl.first : tl.last])
        y = self.run("decoder", tl.context(tokens)[None], tl.ctrl[None])
        h, n, phase, win = (z[0] for z in y)
        h, n, voiced, strong = profile(tl, x, h, n)
        (fine,) = self.run("articulation", articulation_inputs(tl, x, h, n)[None])
        return tl, (h, n, phase, win), fine[0], voiced, strong

    def render(self, wave, note: Note):
        x = check_wave(wave)
        if note.volume == 0 or np.max(abs(x)) < 1e-6:
            return np.zeros(Timeline(note, len(x)).keep, "f")
        tl, fields, fine, voiced, strong = self.acoustic(x, note)
        style, grain = predict(self.run, tl, *fields[:2], fine)
        return reconstruct(self.run, tl, x, fields, fine, style, grain, voiced, strong)
