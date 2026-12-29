# TinyNPR

English | [Chinese (Simplified)](README-zh.md)

**A lightweight neural resampler for UTAU voicebanks**

TinyNPR Expressive, 44.1 kHz mono, 324,971 parameters, PyTorch / ONNX Runtime / C++

TinyNPR converts a segment of voicebank source audio to a specified pitch and duration, and allows per-frame adjustment of tension, breathiness, excitement, growl, and denoising. The input requires only audio, OTO timing parameters, and target notes; a singer ID, lyrics, a dictionary, or an external FRQ file is not required.

[Quick start](#quick-start), [Model files](#model-files), [Releases](https://github.com/Evi233/TinyNPR/releases), [How it works](#how-it-works), [Documentation index](docs/README.md), [Training guide](docs/TRAINING.md), [Model interface](docs/MODEL.md), [Windows build](native/README.md), [Use and licensing](#use-and-licensing)

Submodule documentation: [Python inference package](tinynpr/README.md), [Training scripts](training/README.md), [Demo generator](examples/README.md), [Automated tests](tests/README.md), [Native implementation](native/README.md)

## Quick start

Use Python 3.10 or later, and open a terminal at the repository root. Creating a virtual environment first is recommended. CPU and ONNX Runtime are used by default.

Download the model package from [GitHub Releases](https://github.com/Evi233/TinyNPR/releases) and place it in `tinynpr/weights/` following the directory structure in [Model files](#model-files). Then run:

```bash
python -m pip install -e ".[onnx]"
python -m tinynpr verify
python examples/make_demo.py
python -m tinynpr render runs/demo/vowel.wav runs/onnx.wav --tone C4 --length 1000 --grid runs/demo/grid.json
```

Open `runs/onnx.wav` to listen. The example generates a breathy vowel using mathematical functions locally. The curve transitions the timbre from relaxed to tight. The generator writes to the empty directory `runs/demo` by default; when an example already exists, the third step can be skipped.

The same curve can also be run with PyTorch.

```bash
python -m pip install -e ".[torch]"
python -m tinynpr render runs/demo/vowel.wav runs/torch.wav --backend torch --tone C4 --length 1000 --grid runs/demo/grid.json
```

In a PyTorch environment with CUDA, add `--device cuda`. The network runs on the selected device, while FFT, control curves, and waveform synthesis still run on the CPU. PyTorch does not need to be installed when using ONNX only.

### Working with local source audio

```bash
python -m tinynpr render input.wav output.wav --tone "F#4" --length 900 --offset 30 --consonant 110 --cutoff -650 --mt 45 --mb 15
python -m tinynpr separate input.wav harmonic.wav residual.wav
```

The first command starts at 30 ms, uses 650 ms of source audio, specifies a 110 ms fixed segment, and renders the note to 900 ms. Adjust the values for the actual recording. The second command splits the source audio into harmonic and residual floating-point WAV files. The resampled input should be recoverable by adding the two paths together. Existing files are protected by default; add `--force` when the output genuinely needs to be overwritten.

### Batch use in Python

```python
from tinynpr import Engine, Note
from tinynpr.audio import read_wave, write_wave

engine = Engine("onnx")  # Engine("torch") can also be used
source = read_wave("runs/demo/vowel.wav")
for tension in (-45, 0, 45):
    note = Note(tone="C4", length=1000, mt=tension, dn=50)
    output = engine.render(source, note)
    write_wave(f"runs/tension-{tension}.wav", output)
```

The same `Engine` can be reused. When passing arrays directly, use 44,100 Hz mono floating-point samples. When reading a file, the first channel is used by default, and other sample rates are converted to 44.1 kHz.

## Model files

The original FP32 parameters are released through [GitHub Releases](https://github.com/Evi233/TinyNPR/releases). The model package contains the following files. The three weight formats represent the same set of 95 tensors. The original parameter file totals 1,299,900 bytes.

```text
tinynpr/weights/
    tinynpr.pt
    tinynpr.fp32
    layout.json
    sha256.json
    LICENSE-MODEL
    onnx/
        articulation.onnx
        decoder.onnx
        expression.onnx
        pulses.onnx
        separator.onnx
```

| File | Purpose |
| --- | --- |
| `tinynpr.fp32` | Original parameter file with a 16-byte header, for native inference or re-export |
| `tinynpr.pt` | PyTorch `state_dict`, loadable, inspectable, and fine-tunable |
| `onnx/` | Five ONNX graphs, opset 17, with dynamic length support |
| `layout.json` and `sha256.json` | Tensor names, shapes, order, and file digests |
| `LICENSE-MODEL` | Separate license for model weights |

The five ONNX graphs handle separation, acoustic decoding, articulation transitions, expression, and pulses respectively. The complete WAV input and output are chained together by [Engine](tinynpr/engine.py), and the tensor interface of each graph is described in the [model documentation](docs/MODEL.md). [Re-export and verification](docs/MODEL.md) checks all FP32 values in their original order.

## How it works

```mermaid
flowchart LR
    A[Voicebank source audio] --> B[Harmonic / noise separation]
    B --> C[Local alignment and acoustic decoding]
    P[Target pitch, duration, OTO] --> C
    C --> D[Articulation transitions]
    D --> E[Expression and pulses]
    F[Numeric values and curves] --> E
    E --> G[Waveform reconstruction]
    G --> H[44.1 kHz WAV]
```

1. **Separation**. A complex-mask network separates harmonics and noise from the short-time spectrum, retaining breath and consonant cues in the source audio.
2. **Pitch shifting and stretching**. OTO constrains the source time positions, and the network learns alignment across nine neighboring frames before predicting harmonic magnitudes, relative phase, noise spectrum, and inter-frame mixing weights for the target pitch.
3. **Articulation and expression**. Grouped gains are updated every 128 samples to adjust the transition between consonants and vowels. The expression network predicts control values from the current timbre. Growl also uses per-cycle pulse variation.
4. **Reconstruction**. DSP handles phase advancement, periodic wavetable interpolation, noise overlap-add, denoising, and peak protection. The acoustic backbone still runs when expression is disabled. Concatenation between adjacent phonemes is left to the host wavtool.

## Common parameters

| Parameter | Meaning | Range or unit | Default |
| --- | --- | --- | --- |
| `--tone` | Target pitch | Note name or MIDI 0 to 107 | C4 |
| `--length` | Output length | 1 to 60,000 ms | 800 |
| `--offset` / `--consonant` | Start point / fixed segment length | ms | 0 / 0 |
| `--cutoff` | Positive values are subtracted from the end; the absolute value of a negative value is the length retained from the start | ms | 0 |
| `--velocity` / `--volume` | Consonant velocity / volume | 0 to 200 | 100 / 100 |
| `--mt` | Tension; negative values relax, positive values tighten | -100 to 100 | 0 |
| `--mb` | Breathiness | -100 to 100 | 0 |
| `--ex` | Excitement | -100 to 100 | 0 |
| `--gr` | Growl | 0 to 100 | 0 |
| `--dn` | Denoising; lower values retain more breath | 0 to 100 | 50 |
| `--tempo` / `--grid` | Curve speed / pitch and expression offsets | BPM / JSON | 120 / none |

Start by comparing vowels with tension at ±45, then adjust breathiness gradually. Growl is learned from strong voice and irregular cycles, without independent supervision from real growl dry recordings. Pitch identification difficulties may occur when a large downward pitch shift is combined with strong growl.

## Training and validation

The repository provides three independently runnable training pipelines. The separator uses paired harmonic targets, the expression encoder uses masked self-supervision, and tension fine-tuning freezes the other parameters. Data generated by the example is used to verify the training and export process.

```bash
python -m pip install -e ".[dev]"
python -m training.tension runs/demo/manifest.jsonl --out runs/tension --steps 20
python -m tinynpr.export --source runs/tension/best.pt --out runs/export
python -m unittest discover -s tests -v
```

[Training manifests and more commands](docs/TRAINING.md)

## In OpenUtau

The [native directory](native/) contains the source code of the Windows x64 resampler and the in-process inference library. Run `native\build-win-x64.cmd` with the Visual Studio C++ toolchain. Place the entire output `TinyNPR` folder into the host's `Resamplers` folder, and select that EXE in CLASSIC. The standalone EXE uses AVX2 and FMA. Numeric flags are supported; continuous expression curves require the host to pass the corresponding control sequence.

## Acknowledgements

- [OpenUtau](https://github.com/stakira/OpenUtau) and the UTAU community provided the host, voicebank format, and resampler interface.
- The full rendering chain of [HiFiSampler](https://github.com/openhachimi/hifisampler) was used to generate teacher references. Thanks to [yxlllc's HN-SEP](https://github.com/yxlllc/vocal-remover) for providing the harmonic and noise separation reference.
- The [DiffSinger](https://github.com/openvpi/DiffSinger) community provided a reference for expression control experiments. Thanks to the creators and testers who supplied voicebanks, projects, and listening feedback.
- Gu et al.'s [Neurodyne](https://www.isca-archive.org/interspeech_2025/gu25_interspeech.html) inspired early exploration of self-supervised pitch shifting. The self-supervised task provided here uses masked reconstruction.
- [PyTorch](https://pytorch.org/), [ONNX](https://onnx.ai/), [ONNX Runtime](https://onnxruntime.ai/), NumPy, SciPy, and SoundFile support training, export, and inference.

## Use and licensing

This project uses separate licenses:

| Material | License |
| --- | --- |
| Source code, training scripts, tests, examples, build files, and documentation | [TinyNPR Source License 1.0](LICENSE) |
| Model weights, including FP32, PyTorch, and ONNX files and derivative models | [TinyNPR Model License 1.0](tinynpr/weights/LICENSE-MODEL) |

Both licenses prohibit commercial distribution, paid hosting, paid APIs, and integration of the code or model itself into commercial products. Closed-source modification and redistribution are permitted, provided the license, restriction notices, and modification notices are retained. Generated audio is not subject to the commercial restrictions on the code or model itself and may be used in commercial works; input voicebanks, recordings, and other third-party materials remain subject to their own rights conditions.

When releasing binaries, model weights, or modified versions, include the corresponding license text.
