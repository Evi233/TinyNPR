"""Fixed dimensions and frequency scales of version 0.1.0."""

from pathlib import Path

import numpy as np

SR = 44_100
N = 2048
H = 512
FINE_HOP = 128
B = 112
K = 96
R = 4
S = 3 * B
CTRL = 12
WEIGHTS = Path(__file__).resolve().parent / "weights"
PARTIALS = (0, 1, 2, 3, 5, 9, 17, 32, K)
AIR = (0, 39, 133, H + 1)
DRY = (
    0,
    2,
    3,
    4,
    5,
    6,
    7,
    8,
    9,
    11,
    13,
    15,
    18,
    21,
    25,
    30,
    36,
    44,
    55,
    69,
    86,
    110,
    144,
    184,
    257,
)
SCALES = (6, 7, 8, 9, 10, 11, 12, 12, 13, 12, 13, 4, 1, 1, 1, 1)
CENTERS = 730 * np.expm1(np.linspace(0, np.log1p(SR / 2 / 730), B))
HEADS = 7
CHANNELS = 16
MODULES = ("separator", "decoder", "articulation", "expression", "pulses")
PREFIXES = ("sep", "synth", "synth.articulation", "voice", "voice.pulses")
