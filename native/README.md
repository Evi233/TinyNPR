# native: Windows x64 native inference implementation

[Back to project home](../README.md), [Model and export](../docs/MODEL.md)

This directory contains a C++17 inference implementation from the same source as the Python version, plus a standalone resampler that reads `tinynpr.fp32` from the model release package. It does not require Python, PyTorch or ONNX Runtime. The platform explicitly supported at present is Windows x64.

## Components

| File | Role |
| --- | --- |
| `main.cpp` | Builds `TinyNPR.exe` and parses UTAU parameters, `--separate` and `--self-test` |
| `api.cpp`, `api.hpp` | DLL export interface and call input structures |
| `backend.cpp` | Constructs the model execution object for the AVX2/FMA path or the generic x64 path |
| `src/` | Math, STFT, separation, acoustic decoding, articulation, expression, pulse, waveform and protection logic |
| `TinyNPR.yaml` | Expression declarations and curve switch configuration read by the host |
| `build-win-x64.cmd` | Invokes the MSVC toolchain to build the DLL and executable, and copies the weights and YAML |

Module and parameter distribution are described in [Model and export](../docs/MODEL.md): 95 tensors and 324,971 FP32 parameters. The native code reads `tinynpr.fp32` directly from the model package.

## Build requirements

- Windows x64
- Visual Studio 2022 or a Build Tools environment with the MSVC x64 C++ toolchain and Windows SDK
- `cl` and `link` must be runnable; the script locates the installation directory through `vswhere`
- The output EXE uses `/arch:AVX2`, so the machine running it must support AVX2 and FMA; the DLL contains both the AVX2 and generic implementations and selects between them at run time based on the CPU

Before building, download the model package from [GitHub Releases](https://github.com/Evi233/TinyNPR/releases) and place it in `tinynpr/weights/` as described in [model files](../README.md#model-files). The build script copies `tinynpr.fp32` from there.

Run from the repository root:

```bat
native\build-win-x64.cmd
```

On success it generates:

- `native\win-x64\TinyNpr.Native.dll`: in-process inference library
- `native\win-x64\TinyNPR\TinyNPR.exe`
- `tinynpr.fp32`, `TinyNPR.yaml`, `LICENSE` and `LICENSE-MODEL` in the same directory

`native/win-x64/` is the local build output directory. The program, weights, configuration and license texts in the `TinyNPR` directory must be distributed together; the EXE looks for `tinynpr.fp32` in its own directory.

## DLL interface

`TinyNpr.Native.dll` exports three C interfaces:

- `tn051_create(const uint8_t* model, int bytes, int use_avx2)`: creates a model instance from a loaded raw FP32 weight buffer.
- `tn051_render(const TnModel*, const TnNote*, int size, const float* source, int count, float* out, int capacity)`: writes to the output buffer based on one note and its OTO parameters.
- `tn051_destroy(TnModel*)`: releases the instance.

`TnNote` is defined in `api.hpp`. The host must pass 44.1 kHz mono floating-point source audio and the target note parameters; error codes, lengths and structure sizes are all checked. The Windows native DLL can be called through a host wrapper.

## Standalone command line

In `native\win-x64\TinyNPR`:

```bat
TinyNPR.exe --self-test
TinyNPR.exe source.wav out.wav C4 100 g0B0H0P86 50 900 110 -650
TinyNPR.exe --separate source.wav harmonic.wav noise.wav
```

The `render` argument order follows UTAU:

```text
input.wav output.wav note velocity flags offset duration consonant cutoff
[volume modulation !tempo [pitch-grid ...]]
```

In the example, rendering starts at 50 ms into the source audio, fixes the consonant section at 110 ms, uses a negative cutoff to keep source audio up to 650 ms after the start point, and renders the note to 900 ms. `TinyNPR.exe --help` lists all flags: `Dn` denoise, `Mt` tension, `Mb` breathiness, `Ex` excitement, `Gr` growl, `P` peak compression, `e` loop. `--separate` outputs two single-precision floating-point WAV files whose sum reconstructs the source audio.

Rendering results are written by default as 44.1 kHz mono 16-bit PCM and do not overwrite the input or model files. `source.wav` supports common PCM or floating-point WAV, 8 to 192 kHz, and first-channel extraction; internally it is unified to 44.1 kHz.

## Using in OpenUtau

Copy the entire `TinyNPR` directory into the host's `Resamplers` directory (it may also be placed in the corresponding external tools directory), then on a CLASSIC track select:

- Resampler: `TinyNPR\TinyNPR.exe`
- Wavtool: choose `convergence` or `simple`

If synthesized phoneme curves are used, the host must support the curve switches and passing method declared in `TinyNPR.yaml`; adaptation for upstream OpenUtau may require a corresponding plugin, while SynthUTAU already has built-in integration. Do not mix in plugin DLLs from other hosts.

## Verification and limitations

- After construction, `--self-test` can be used to check whether the adjacent `tinynpr.fp32` can complete layout and model construction.
- Cross-format consistency comparisons against Python ONNX and PyTorch outputs have been performed to validate format consistency; perceptual quality must be evaluated separately.
- Project code, documentation and released programs use [TinyNPR Source License 1.0](../LICENSE); model weights use [TinyNPR Model License 1.0](../tinynpr/weights/LICENSE-MODEL). Build tool dependencies follow their own licenses.
