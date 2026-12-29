# examples: demo generator without external assets

[Back to project home](../README.md), [Inference package](../tinynpr/README.md), [Training guide](../docs/TRAINING.md)

`examples/make_demo.py` uses only NumPy math functions to generate short audio for local trial runs and training. The generated results are written to the specified output directory.

## What it generates

By default it writes to `runs/demo`:

| File | Content |
| --- | --- |
| `vowel.wav` | 1-second, 44.1 kHz, 16-bit mono synthetic vowel, target pitch MIDI 57 |
| `vowel-1.wav`, `vowel-2.wav`, `vowel-3.wav` | The same kind of vowel at different pitches and resonance positions, for training smoke tests |
| `*-h.wav` | Pure harmonic component generated together with each `vowel*.wav` and time-aligned with it |
| `manifest.jsonl` | Four-line training manifest with three `train` entries and one `valid` entry |
| `grid.json` | A five-tick grid with pitch offset, tension and growl transitions, for the rendering example |

The audio is synthesized from periodic vibration, four formant groups and an envelope with controllable noise. The harmonic component is returned separately, so the source audio equals exactly `h + air`. Noise and harmonics use fixed random seeds, so the same NumPy version and parameters reproduce the same content.

## Running

From the repository root:

```bash
python examples/make_demo.py
```

Or specify an output location:

```bash
python examples/make_demo.py --out runs/custom-demo
```

`--out` must be an empty directory or not exist, to avoid overwriting existing files. The script depends only on NumPy; before inference and training, the corresponding dependencies should still be installed as described on the project home page.

The generated files can then be used to run inference:

```bash
python -m tinynpr render runs/demo/vowel.wav runs/demo/out-onnx.wav \
  --tone C4 --length 1000 --grid runs/demo/grid.json

python -m tinynpr render runs/demo/vowel.wav runs/demo/out-torch.wav \
  --backend torch --tone C4 --length 1000 --grid runs/demo/grid.json
```

They can also be used to check the training pipeline:

```bash
python -m training.separator runs/demo/manifest.jsonl --out runs/separator
python -m training.pretrain runs/demo/manifest.jsonl --out runs/pretrain
python -m training.tension runs/demo/manifest.jsonl --out runs/tension
```

## Grid description

The curves in `grid.json` are spaced at 5-tick intervals and cover about 1 second at the default 120 BPM. Pitch and expression values are offsets or absolute values; for their meaning, see the [parameters table on the project home page](../README.md#common-parameters). `grid.json` contains only `pitches` and `curves`, matching the format of `tinynpr render --grid`; it cannot be opened directly as an OpenUtau project.

## Limitations

- These are synthetic vowels, not real source audio, and are not suitable for evaluating timbre, consonant retention or voicebank cross-singer generalization.
- Generated results are only for validating the pipeline, installation and training API. Real training uses the same manifest format, but music data must be prepared separately and its authorization confirmed.
- The generator is implemented entirely with NumPy math functions; for the sources of the related methods, see the [acknowledgements on the project home page](../README.md#acknowledgements).
