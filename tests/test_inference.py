"""End-to-end audio tests using the repository's own synthetic signal."""

import tempfile
import unittest
from pathlib import Path

import numpy as np
import soundfile as sf

from examples.make_demo import artificial_vowel
from tinynpr import SR, Engine, Note
from tinynpr.audio import read_wave, write_wave
from tinynpr.cli import ensure_distinct
from tinynpr.score import Timeline, midi, pitch_hz


class NoteTests(unittest.TestCase):
    def test_pitch(self):
        self.assertEqual(midi("C4"), 60)
        self.assertEqual(midi("F#4"), midi("Gb4"))
        self.assertEqual(midi("C-1"), 0)
        note = Note(tone="A4", pitches=[0, 100, 0], tempo=60 * SR / (96 * 512))
        np.testing.assert_allclose(pitch_hz(note, 4), [440, 440 * 2 ** (1 / 12), 440, 440])

    def test_bad_requests(self):
        for params in [
            dict(tone="H2"),
            dict(tone="A9"),
            dict(length=0),
            dict(offset=-3),
            dict(cutoff=np.inf),
            dict(velocity=201),
            dict(pitches=[1.2]),
            dict(pitches=[2048]),
            dict(gr=-1),
            dict(curves={"mt": [101]}),
            dict(curves={"foo": [1]}),
            dict(curves={"gr": []}),
            dict(pitches=[0], curves={"mt": [1, 2]}),
        ]:
            with self.subTest(data=params), self.assertRaises(ValueError):
                Note(**params)
        with self.assertRaises(ValueError):
            Timeline(Note(consonant=100, cutoff=-100), SR)

    def test_sampling_and_output_protection(self):
        with tempfile.TemporaryDirectory() as tmp:
            path = Path(tmp) / "测试 input.wav"
            a = np.sin(2 * np.pi * 300 * np.arange(4800) / 48000) * 0.2
            sf.write(path, np.column_stack((a, -a)), 48000, subtype="FLOAT")
            x = read_wave(path)
            self.assertEqual(len(x), 4410)
            expected = np.sin(2 * np.pi * 300 * np.arange(len(x)) / SR) * 0.2
            np.testing.assert_allclose(x[20:-20], expected[20:-20], atol=1e-4)
            with self.assertRaises(ValueError):
                ensure_distinct([path], [path], True)
            with self.assertRaises(FileExistsError):
                write_wave(path, x)
            with self.assertRaises(ValueError):
                ensure_distinct([], [path, path], True)


class RenderTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.source = artificial_vowel(57, 0)[0].astype("f")
        cls.engine = Engine("onnx")
        cls.torch = Engine("torch", threads=1)

    def test_separation(self):
        src = self.source
        a, b = self.engine.separate(src)
        c, d = self.torch.separate(src)
        self.assertTrue(np.isfinite(a).all() and np.isfinite(b).all())
        self.assertGreater(np.std(a), 0.01)
        self.assertGreater(np.std(b), 0.001)
        np.testing.assert_allclose(a + b, src, atol=6e-8)
        np.testing.assert_allclose(a, c, atol=3e-6)
        np.testing.assert_allclose(b, d, atol=3e-6)

    def test_silence_and_invalid_samples(self):
        for note, x in [
            (Note(length=250), np.zeros(SR)),
            (Note(length=250, volume=0), self.source),
        ]:
            np.testing.assert_array_equal(self.engine.render(x, note), np.zeros(SR // 4))
        for x in ([0.0, np.nan], [np.inf, 0.0], [], np.zeros((2, 2))):
            with self.assertRaises(ValueError):
                self.engine.render(x, Note())

    def test_duration_pitch_and_determinism(self):
        note = Note(tone="A4", length=1400, offset=20, cutoff=-900, consonant=65)
        x = self.engine.render(self.source, note)
        self.assertEqual(len(x), 61740)
        self.assertLessEqual(np.max(np.abs(x)), 0.97001)
        segment = x[SR // 3 : SR]
        spectrum = np.abs(np.fft.rfft(segment * np.hanning(len(segment)), n=65536))
        freq = np.arange(len(spectrum)) * SR / 65536
        score = np.array(
            [
                sum(np.interp(f * k, freq, spectrum) / np.sqrt(k) for k in range(1, 14))
                for f in range(405, 476)
            ]
        )
        self.assertLessEqual(abs(int(np.argmax(score)) + 405 - 440), 1)
        np.testing.assert_array_equal(x, self.engine.render(self.source, note))

    def test_curves_match_constants_and_cancel(self):
        flags = dict(mt=42, mb=18, ex=-20, gr=66, dn=34)
        curves = {k: [v - (50 if k == "dn" else 0)] * 80 for k, v in flags.items()}
        rendered = self.engine.render(self.source, Note(length=360, **flags))
        via_grid = self.engine.render(self.source, Note(length=360, curves=curves))
        np.testing.assert_array_equal(rendered, via_grid)
        dry = self.engine.render(self.source, Note(length=360))
        cancelled = self.engine.render(
            self.source,
            Note(length=360, **flags, curves={k: [-v[0]] * 80 for k, v in curves.items()}),
        )
        np.testing.assert_array_equal(dry, cancelled)
        self.assertGreater(np.std(dry - rendered), 0.005)

    def test_torch_onnx_octave_and_expression(self):
        data = np.arange(240) / 240

        def grid(a):
            return np.rint(a).astype(int).tolist()

        note = Note(
            tone=57,
            length=1200,
            tempo=118,
            loop=True,
            velocity=125,
            offset=10,
            consonant=125,
            cutoff=-580,
            pitches=grid(48 * np.sin(data * 7)),
            curves={
                "mt": grid(-80 + 160 * data),
                "ex": grid(45 * np.cos(data * 6)),
                "gr": grid(70 * data),
                "mb": grid(25 * np.sin(data * 12)),
                "dn": grid(45 - 80 * data),
            },
        )
        for case in (note, Note(tone=45, length=475, mt=-85), Note(tone=69, length=475, mt=85)):
            with self.subTest(tone=case.tone):
                a = self.engine.render(self.source, case)
                b = self.torch.render(self.source, case)
                self.assertGreater(np.std(a), 0.003)
                self.assertLessEqual(np.max(np.abs(a)), 0.97001)
                np.testing.assert_allclose(a, b, atol=3e-5, rtol=1e-4)
