# tinynpr: Python inference package

[Project home](../README.md), [Models and export](../docs/MODEL.md)

`tinynpr` is the Python implementation of TinyNPR Expressive. It takes a segment of UTAU voicebank source audio, OTO timing parameters, and a target note, and outputs a 44.1 kHz mono waveform. The package covers source audio analysis, resampling, expression control, and waveform output.

## Features

- **Single-note rendering**: pitch shifting, lengthening or shortening, and looping, while preserving consonants, fricatives, plosives, and breath.
- **Expression control**: tension, breathiness, excitement, growl, and denoise, supporting both static values and curves that vary along the pitch timeline.
- **Harmonic separation**: splits the source audio into harmonic and residual mono floating-point WAV files; the two paths can be directly verified to sum back to the input.
- **Dual backends**: ONNX Runtime (CPU) and PyTorch (CPU / CUDA), sharing the same timeline, phase, and waveform logic.
- **Weight verification and export**: loads `.fp32` or `.pt`, and re-exports the PyTorch file and the five ONNX graphs.

## Installation

Python 3.10 or newer is recommended. After creating a virtual environment at the repository root:

```bash
# Inference only
python -m pip install -e ".[onnx]"

# PyTorch backend required
python -m pip install -e ".[torch]"

# ONNX export or the full test suite required
python -m pip install -e ".[dev]"
```

The base dependencies are NumPy, SciPy, and SoundFile. The ONNX path loads only ONNX Runtime; install the PyTorch backend as needed.

## Command line

Download the model package from [GitHub Releases](https://github.com/Evi233/TinyNPR/releases), place it in `tinynpr/weights/` as described in [Model files](../README.md#model-files), and run:

```bash
python -m tinynpr verify

python examples/make_demo.py --out runs/demo
python -m tinynpr render runs/demo/vowel.wav runs/onnx.wav \
  --tone C4 --length 1000 --grid runs/demo/grid.json

python -m tinynpr render runs/demo/vowel.wav runs/torch.wav \
  --backend torch --device cuda --threads 4 \
  --tone C4 --length 1000 --grid runs/demo/grid.json

python -m tinynpr separate input.wav harmonic.wav residual.wav
```

Common parameters for `render`:

| Parameter | Description |
| --- | --- |
| `--tone` / `--length` | Target note name or MIDI number, and output length (milliseconds) |
| `--offset` / `--consonant` | Source audio start point, and the fixed consonant segment length at the start point (milliseconds) |
| `--cutoff` | A positive value crops from the end; a negative value indicates the length kept from the start (milliseconds) |
| `--velocity` / `--loop` | Consonant velocity, and the UTAU `e` loop |
| `--volume` / `--compression` | Output volume and `P` peak compression |
| `--mt` / `--mb` / `--ex` / `--gr` / `--dn` | Static expression values; ranges are listed under [Common parameters](../README.md#common-parameters) on the project home page |
| `--tempo` / `--grid` | Curve tempo and the five-tick grid |
| `--float` | Output single-precision floating-point WAV; otherwise, 16-bit PCM |
| `--force` | Allow replacing an existing output; overwriting is refused by default |

`--grid` is a JSON object that accepts only `pitches` and `curves`. Pitch offsets are in cents; the only curve keys are `mt`, `mb`, `ex`, `gr`, and `dn`. Their lengths must match the pitch grid. Values are linearly interpolated between points, and time positions are controlled by `--tempo`.

## Python API

```python
from tinynpr import Engine, Note
from tinynpr.audio import read_wave, write_wave

engine = Engine("onnx", threads=2)
source = read_wave("input.wav")  # 44.1 kHz mono numpy float32
wave = engine.render(source, Note(tone="C4", length=1000, mt=35, mb=20))
write_wave("note.wav", wave)

harmonic, residual = engine.separate(source)
```

- `Engine("onnx", weights=..., threads=2)`: uses ONNX Runtime on the CPU; `device` must be `cpu` in this case.
- `Engine("torch", device="cpu"|"cuda", weights=..., threads=..., checkpoint=None)`: uses PyTorch; `checkpoint` can point to a `.pt` or raw `.fp32` file.
- `engine.render(source, note)`: outputs a one-dimensional waveform array. The same `Engine` can be reused.
- `engine.separate(source)`: outputs harmonic and residual components that sum to the source audio.
- The timing parameters, target pitch, and expression curves of `Note` are defined by `tinynpr/score.py`; the five-tick grid is supported, and invalid ranges raise an error.

### Input conventions

`render` and `separate` accept only one-dimensional, finite, 44.1 kHz arrays with a length of 2 to 300 seconds. `read_wave` takes the first channel and converts 8 to 192 kHz input to 44.1 kHz using a polyphase windowed sinc. Silent input or `volume=0` returns a zero array. With expression disabled, the acoustic backbone still generates sound.

## Package layout

| File | Responsibility |
| --- | --- |
| `constants.py` | Sample rate, frame length, band count, group boundaries, and control dimensions |
| `networks.py` | Five PyTorch modules and the `TinyNPR` hierarchy |
| `runtime.py` | Lazy imports of ONNX Runtime / PyTorch, and file digest verification |
| `checkpoint.py` | Reading, loading, and saving `.fp32` and `.pt` |
| `analysis.py` | STFT, separation features, source band energy, acoustic balance, and articulation features |
| `expression.py` | Expression features, group gains, protection, and periodic pulse synthesis |
| `synthesis.py` | Target phase, harmonic wave tables, noise overlap-add, and peak protection |
| `score.py` | MIDI, OTO time mapping, target F0, and curve control grid |
| `engine.py` | Chains the steps above into `render` and `separate` |
| `audio.py` | WAV reading and writing, sample-rate conversion, and exclusive-create protection |
| `export.py` | Writes `.pt`, `.fp32`, and the five ONNX files, and verifies every parameter |

Model weights are released through [GitHub Releases](https://github.com/Evi233/TinyNPR/releases). After download, place them in [`tinynpr/weights`](weights/README.md); the directory contains `tinynpr.pt`, the raw `tinynpr.fp32`, five ONNX files, and the model manifest. Tensor order and export interfaces are described in [Models and export](../docs/MODEL.md).

## Runtime notes

On an Intel Xeon E5-2680 v3, the repository's bundled 1-second synthetic vowel takes about 0.42 seconds single-threaded with ONNX and about 0.34 seconds with PyTorch CPU. In practical use:

- CPU inference recommends x86-64 processors with 4 or more cores; PyTorch or ONNX Runtime can configure threads through `threads`.
- PyTorch can put network computation on CUDA, but FFT, curve processing, and wave table reconstruction remain on the CPU.
- For batch rendering, reuse the same `Engine` to avoid repeatedly creating ONNX sessions.
- Existing files are not overwritten by default; use `--force` explicitly when overwriting is required.

## Boundaries and caveats

- This package handles only **one note or phoneme**; crossfading between adjacent phonemes and whole-sentence concatenation are performed by the host wavtool.
- This package provides inference, expression control, and weight export; training entry points are in the [training scripts README](../training/README.md).
- Code and documentation use the [TinyNPR Source License 1.0](../LICENSE); model weights use the [TinyNPR Model License 1.0](weights/LICENSE-MODEL). Generated audio may be used in commercial works; third-party materials such as input voicebanks remain subject to their respective terms.
