"""Exercise the public recipes with generated signals. No voicebank download."""

import json
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from examples.make_demo import generate
from tinynpr.checkpoint import load
from training import pretrain, separator, tension
from training.common import records


class TrainingTests(unittest.TestCase):
    def test_isolated_updates(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            generate(root)
            initial = load().state_dict()
            for task, prefixes in [
                (separator, ("sep.",)),
                (pretrain, ("voice.layers.", "voice.embed.")),
                (tension, ("voice.head.",)),
            ]:
                name = task.__name__
                out = root / name
                args = [
                    name,
                    str(root / "manifest.jsonl"),
                    "--out",
                    str(out),
                    "--steps",
                    "2",
                    "--batch",
                    "2",
                ]
                with self.subTest(script=name), patch.object(sys, "argv", args):
                    task.main()
                    state = load(out / "best.pt").state_dict()
                    changed = [k for k in state if not torch.equal(state[k], initial[k])]
                    self.assertTrue(changed and all(k.startswith(prefixes) for k in changed))
                    if task is tension:
                        allowed = set(range(12)) | set(range(16, 28))
                        for k in changed:
                            rows = torch.nonzero(state[k] != initial[k])[:, 0].tolist()
                            self.assertTrue(set(rows) <= allowed)
                    self.assertEqual(len((out / "metrics.jsonl").read_text().splitlines()), 2)

    def test_duplicate_audio_across_splits(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            generate(d)
            p = d / "manifest.jsonl"
            s = p.read_text(encoding="utf8")
            example = json.loads(s.splitlines()[0])
            p.write_text(s + json.dumps(dict(example, split="valid")) + "\n", encoding="utf8")
            with self.assertRaisesRegex(ValueError, "same PCM"):
                list(records(p))
