# tinynpr/weights

[Python inference package](../README.md), [Model documentation](../../docs/MODEL.md)

The model files for TinyNPR are released through [GitHub Releases](https://github.com/Evi233/TinyNPR/releases). After downloading the corresponding model package, place its contents in this directory and arrange the files in the following structure:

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

`tinynpr.pt` is the PyTorch weights, and `tinynpr.fp32` is the raw FP32 file used by native inference; the five ONNX graphs correspond to the separation, acoustic decoding, articulation transition, expression, and pulse modules. `layout.json` defines the tensor order, and `sha256.json` records the checksums of the release files.

Model weights are subject to the [TinyNPR Model License 1.0](LICENSE-MODEL). The license permits closed-source modification and redistribution and prohibits selling the models, paid hosting, and commercial services centered on the models themselves; audio generated using the models is not bound by that commercial restriction and may be used in commercial works. Modified versions must include the license and the same usage restrictions.

After preparing the models, run the check at the repository root:

```bash
python -m tinynpr verify
```

The native Windows build copies `tinynpr.fp32` and `LICENSE-MODEL` from this directory to `native/win-x64/TinyNPR/` and also attaches the project's `LICENSE`. For the origin, size, and checksums of the model files, see [Parameter file details](../../docs/MODEL.md).
