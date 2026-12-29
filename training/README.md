# training: module-level training scripts

[Project home](../README.md), [Full training workflow](../docs/TRAINING.md)

This directory provides three independently runnable training entry points for fine-tuning parts of TinyNPR. With the acoustic backbone frozen, each entry point updates only the specified part and starts from `tinynpr/weights/tinynpr.pt` by default.

## Script overview

| Script | Function | Input | Trainable parameters | Default learning rate |
| --- | --- | --- | ---: | ---: |
| [`separator.py`](separator.py) | Trains a complex mask with aligned harmonic targets | Source audio + equal-length harmonic WAV | `sep.*`, 1,170 | 0.0002 |
| [`pretrain.py`](pretrain.py) | Masked self-supervised reconstruction on the expression encoder | Single-note audio + pitch | `voice.embed`, `voice.layers`, and a temporary auxiliary projection, 16,080 | 0.0001 |
| [`tension.py`](tension.py) | Fine-tunes the positive and negative tension output directions | Single-note audio + pitch | Rows 0 to 11 and 16 to 27 of `voice.head`, 1,560 | 0.0004 |

`common.py` handles argument parsing, recording manifest validation, feature caching, and best checkpoint saving. The training scripts do not modify Python code in the library.

### 1. `separator.py`

Runs an STFT (2048/512) on the raw recording and predicts a complex mask from 16-dimensional time-frequency features. The target is not a direct waveform prediction but the complex mask ratio computed from the harmonic target and the source spectrum. The loss weights small-band energy and downweights signals at time-frequency boundaries. Only separator parameters produce gradients; the selected best full model state is saved as `best.pt` only when validation loss decreases.

### 2. `pretrain.py`

First, the frozen acoustic backbone and the current expression encoder compute 24-dimensional statistical features for each valid frame; during training, part of the input is masked and weak noise is added, and an auxiliary linear layer reconstructs the first 16 dimensions from the encoder representation. It does not require dry harmonic data or manual expression labels. Saving keeps the whole model, but the auxiliary projection `Linear(64, 16)` does not appear in the inference graph.

### 3. `tension.py`

Uses only single-note audio without expression. First, the fixed acoustic backbone extracts analysis features, then two direction heads are trained according to the supplied tension prior targets. It creates a temporary linear layer that copies the selected rows, preventing AdamW weight decay from changing other rows; the best validation result is written back to the corresponding rows of the original `voice.head`; the remaining 88 output rows stay unchanged. The target is an unpaired approximation derived mainly from the prior and is not equivalent to the original full paired timbre training.

## Data manifest

`manifest.jsonl` contains one sample per line; relative paths are resolved from the directory containing the manifest:

```json
{"audio":"vowel.wav","harmonic":"vowel-h.wav","tone":57,"split":"train"}
{"audio":"vowel-3.wav","harmonic":"vowel-3-h.wav","tone":60,"split":"valid"}
```

- `audio`, `tone`, and `split` are required; `tone` may be a MIDI number or a note name such as `C4`.
- `harmonic` is read only by `separator.py` and must have the same length as `audio` and be aligned on the same timeline.
- `split` has only `train` and `valid`, and both must contain at least 1 entry.
- A single WAV must be between 4096 samples and 30 seconds long and must not be silent. Identical PCM appearing across splits is explicitly rejected.
- The two expression scripts need at least 32 valid analysis frames, about 0.38 seconds.
- The repository's `examples/make_demo.py` can generate four synthetic vowels and a manifest that meet the requirements above. Real data should be prepared independently and its authorization confirmed.

## Running

First, download the model package from [GitHub Releases](https://github.com/Evi233/TinyNPR/releases) according to [Model files](../README.md#model-files) and place it in `tinynpr/weights/`. Complete the installation at the repository root:

```bash
python -m pip install -e ".[torch]"
python examples/make_demo.py --out runs/demo
```

All three entry points are called in the same way:

```bash
python -m training.separator runs/demo/manifest.jsonl \
  --out runs/separator --steps 200 --batch 4 --device cpu --threads 2

python -m training.pretrain runs/demo/manifest.jsonl \
  --out runs/pretrain --steps 200 --batch 4 --device cpu --threads 2

python -m training.tension runs/demo/manifest.jsonl \
  --out runs/tension --steps 200 --batch 4 --device cpu --threads 2
```

Common parameters:

| Parameter | Default | Description |
| --- | --- | --- |
| `--initial` | `tinynpr.pt` | Initial full weights; either `.pt` or `.fp32` is accepted |
| `--out` | Required | New or empty directory; checkpoints and logs are written to it |
| `--steps` | 200 | Number of optimization steps |
| `--batch` | 4 | Number of sample windows per step |
| `--threads` | 2 | Number of PyTorch threads; may be set to 1 on GPU |
| `--device` | `cpu` | For example `cpu` or `cuda`; GPU requires the CUDA build of PyTorch |
| `--lr` | Varies by script | See the script table above |
| `--seed` | 2209 | Training random seed |

To change the initial weights or training parameters, put the command and options such as `--initial` on the same line. For example, to continue fine-tuning from a previously saved full checkpoint:

```bash
python -m training.tension runs/real/manifest.jsonl --out runs/ten2 \
  --initial runs/separator/best.pt --steps 500 --batch 8 --device cuda
```

`--initial` serves only as a new starting point; **optimizer state and step count are not restored**. For repeatable comparisons starting from the same state, use a new output directory and a fixed `--seed`.

### Output and best checkpoint

The output directory contains:

- `best.pt`: the full model `state_dict`, including other untrained modules; it can be used directly as `--initial` or passed to `tinynpr.export`.
- `metrics.jsonl`: each line contains `step`, `training`, `validation`, and `best`. Validation runs about every `max(1, steps // 10)` steps.
- The terminal also prints a brief loss for each validation.

If validation loss does not decrease, the script still runs to `--steps`, and the final `best.pt` may be an earlier intermediate checkpoint. Loss decrease and strict parameter isolation for the demo scripts are checked by the [automated tests](../tests/test_training.py) and do not represent final quality on real data.

After training, export and run inference:

```bash
python -m pip install -e ".[dev]"   # export requires onnx and onnxscript
python -m tinynpr.export --source runs/tension/best.pt --out runs/tuned
python -m tinynpr verify --weights runs/tuned
python -m tinynpr render runs/demo/vowel.wav runs/tuned.wav --weights runs/tuned
```

## Recommended hardware and performance

The scripts use the CPU by default; the network size and single-segment length limits are both small. Measured full elapsed times on a local Intel Xeon E5-2680 v3, with 2 threads, batch 4, and 20-step synthetic demos (including process startup and validation):

| Script | Elapsed time |
| --- | ---: |
| `separator.py` | 10.71 seconds |
| `pretrain.py` | 9.48 seconds |
| `tension.py` | 9.50 seconds |

These numbers only show that the default CPU path is usable; they are not a guarantee of throughput or convergence speed. Hardware selection suggestions:

- **Running examples, debugging scripts, smaller batches**: 4-core x64 CPU and 8 GB of memory are sufficient; use the default `--device cpu --threads 2`. `--threads` controls the number of PyTorch CPU threads.
- **Real data, longer runs, or larger batches**: an NVIDIA GPU with CUDA support is recommended; 8 GB or more of VRAM is safer, and 16 GB or more can hold larger batches; use `--device cuda`. The scripts are pure FP32 and do not support FP16/BF16 automatic mixed precision.
- **Insufficient VRAM**: reduce `--batch` to 2 or 1, or reduce the single-segment length and regenerate the manifest; validation and inference can continue on the CPU.
- **Disk and memory**: the model and a single checkpoint are about 1.3 MB; the main usage is determined by the number of input WAV files, their lengths, and the intermediate features saved during training. The manifest's single-segment length limit is 30 seconds, which can be used to control memory.
- **GPU validation scope**: the repository's automated tests and timings were completed in a CPU environment. The GPU suggestions above are for capacity planning; throughput on a specific graphics card must be tested separately.

Start with 20-50 steps to verify the workflow and prepare the export, then adjust steps, batch, and dataset based on validation curves and actual listening. Do not treat loss decrease on synthetic examples as evidence that audio quality has improved.

## Data and privacy

`examples/make_demo.py` provides mathematically synthesized vowels for local workflow checks. When using real recordings, organize the data in the manifest format and confirm that the corresponding authorization is held.
