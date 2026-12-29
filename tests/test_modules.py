"""Model structure, graph fidelity, and dynamic input sizes."""

import unittest

import numpy as np


class ModuleTests(unittest.TestCase):
    def test_weights(self):
        from tinynpr.constants import WEIGHTS
        from tinynpr.export import validate
        from tinynpr.runtime import verify

        self.assertEqual(
            verify()["tinynpr.fp32"],
            "dbe328e90b7a7a5dc53128e89e2954a491bc2ced4ef0660c99493f58c61d3c23",
        )
        validate(WEIGHTS)

    def test_backends(self):
        from tinynpr.export import PORTS
        from tinynpr.runtime import OnnxRuntime, TorchRuntime

        a, b = OnnxRuntime(), TorchRuntime(threads=2)
        rng = np.random.default_rng(71)
        for k, (dims, outputs) in PORTS.items():
            for t in [1, 7, 31]:
                with self.subTest(module=k, frames=t):
                    args = [
                        rng.normal(size=(2, t, *s[2:]) if k != "pulses" else (t, 12)).astype("f")
                        for s in dims.values()
                    ]
                    if k == "decoder":
                        args[1][..., 1] = 250
                    left, right = a(k, *args), b(k, *args)
                    for x, y in zip(left, right, strict=True):
                        self.assertTrue(np.isfinite(x).all())
                        np.testing.assert_allclose(x, y, rtol=2e-4, atol=2e-4)
                    self.assertEqual(len(left), len(outputs))
                    self.assertEqual(left[0].shape[:2], (2, t) if k != "pulses" else (t, 64))
