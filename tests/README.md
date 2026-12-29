# tests: automated acceptance

[Back to project home](../README.md)

The test suite runs locally and offline. Tests construct requests using the repository's own mathematically synthesized vowels, then cross-check the two backends, exported parameters and the three training scripts.

## Test groups

| File | Checks |
| --- | --- |
| `test_modules.py` | Validates the weight files and SHA-256 digests; compares the raw FP32 values of `.pt`, `.fp32` and five ONNX graphs tensor by tensor; checks ONNX / PyTorch module outputs across several time lengths |
| `test_inference.py` | Note-name and invalid-request validation; 44.1 kHz reading, resampling and existing-file protection; the two harmonic paths can be added back to the input; volume 0 and silence; fixed duration, pitch and determinism; curve cancellation and valid boundaries; dual-backend consistency across octaves and expressions |
| `test_training.py` | The three training scripts change only their own permitted parameter subsets; tension changes only the two selected direction rows; training outputs `metrics.jsonl`; identical PCM cannot appear in both the training and validation splits |

All tests run locally and use fixed synthetic signals.

## Running

First download the model package from [GitHub Releases](https://github.com/Evi233/TinyNPR/releases) and place it in `tinynpr/weights/` as described in [model files](../README.md#model-files). The tests require PyTorch, ONNX, ONNX Runtime and the export dependencies. From the repository root:

```bash
python -m pip install -e ".[dev]"
python -m unittest discover -s tests -v
```

A single file or method can also be run, for example:

```bash
python -m unittest tests.test_modules -v
python -m unittest tests.test_training.TrainingTests.test_isolated_updates -v
```

Tests use synthetic WAV files and `tempfile` temporary directories directly; temporary files are cleaned up at the end.

## Test design

- The weight test in `test_modules` independently verifies 95 raw FP32 tensors, 324,971 parameters and the digest `dbe328e9...`.
- The dynamic-size test runs each ONNX graph and PyTorch module at time lengths 1, 7 and 31, checking that outputs are finite, the output count and the tensor shapes.
- Inference tests use a 1-second synthetic vowel. One render exercises the full `Engine.render` path, checking finite values, the peak limit, length and determinism, and covering pitch downshift, upshift, looping and five curves.
- The curve cancellation test adds a constant expression value to a negative curve of the same magnitude and confirms a return to the default sound; an all-zero or nonexistent expression leaves the main path unchanged.
- Training tests use fixed random seeds and run only 2 steps with a small batch, verifying parameter isolation and format; they are not responsible for proving convergence or audio quality.

## When modifying code

1. When changing the weight format, structure or export, also check `test_modules.py` and the weight digest.
2. When changing OTO, pitch, duration or curve coordinates, add the corresponding inference boundary tests.
3. When changing the training manifest format, training parameters or save behavior, check `test_training.py` and confirm the export flow.
4. Run `python -m unittest discover -s tests -v`; if example or test behavior changes, update the related documentation accordingly.
5. Automated tests cover offline, repeatable pipeline checks; listening-based acceptance is performed separately.
