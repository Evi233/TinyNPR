# Documentation index

This directory contains the topic-specific documentation of the TinyNPR repository. For first-time users, reading the [project home page](../README.md) first is recommended, then consulting the documents below as needed.

| Document | Content |
| --- | --- |
| [Model and export](MODEL.md) | The five network modules, parameter distribution, tensor interfaces, weight format and the relationships among PyTorch / ONNX / C++ |
| [Training guide](TRAINING.md) | The three module-level training paths provided by the repository, objectives, limits, hardware recommendations and experimental workflow |

License files: [TinyNPR Source License 1.0](../LICENSE) applies to code and documentation, and [TinyNPR Model License 1.0](../tinynpr/weights/LICENSE-MODEL) applies to model weights.

Model files are distributed through [GitHub Releases](https://github.com/Evi233/TinyNPR/releases); for download and directory layout, see [Model and export](MODEL.md).

Daily usage of each component is documented in the README of its corresponding directory:

- [Python inference package](../tinynpr/README.md)
- [Training scripts](../training/README.md)
- [Native inference implementation](../native/README.md)
- [Example generator](../examples/README.md)
- [Automated tests](../tests/README.md)

The documentation records the repository's current implementation; after modifying code, the affected documentation and tests should be updated in sync. Command examples follow the actual parameters in the source code.
