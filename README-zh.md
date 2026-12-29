# TinyNPR

**面向 UTAU 声库的轻量神经重采样器**

TinyNPR Expressive，44.1 kHz 单声道，324,971 个参数，PyTorch / ONNX Runtime / C++

TinyNPR 将一段声库原音转换到指定音高和时长，并允许逐帧调整张力、气声、兴奋值、咆哮和去噪。输入只需要音频、OTO 时间参数和目标音符，不需要歌手 ID、歌词、字典或外部 FRQ 文件。

[快速开始](#快速开始)、[模型文件](#模型文件)、[Releases](https://github.com/Evi233/TinyNPR/releases)、[原理](#原理)、[文档索引](docs/README.md)、[训练说明](docs/TRAINING.md)、[模型接口](docs/MODEL.md)、[Windows 构建](native/README.md)、[使用与授权](#使用与授权)

子模块说明：[Python 推理包](tinynpr/README.md)、[训练脚本](training/README.md)、[演示生成器](examples/README.md)、[自动化测试](tests/README.md)、[原生实现](native/README.md)

## 快速开始

使用 Python 3.10 或更新版本，在仓库根目录打开终端。建议先创建虚拟环境。默认使用 CPU 和 ONNX Runtime。

从 [GitHub Releases](https://github.com/Evi233/TinyNPR/releases) 下载模型包，按[模型文件](#模型文件)中的目录结构放入 `tinynpr/weights/`。随后运行：

```bash
python -m pip install -e ".[onnx]"
python -m tinynpr verify
python examples/make_demo.py
python -m tinynpr render runs/demo/vowel.wav runs/onnx.wav --tone C4 --length 1000 --grid runs/demo/grid.json
```

打开 `runs/onnx.wav` 即可试听。示例在本机用数学函数生成一段带气息的元音。曲线让音色从放松过渡到收紧。生成器默认写入空目录 `runs/demo`，已有示例时可跳过第三步。

也可以用 PyTorch 运行同一条曲线。

```bash
python -m pip install -e ".[torch]"
python -m tinynpr render runs/demo/vowel.wav runs/torch.wav --backend torch --tone C4 --length 1000 --grid runs/demo/grid.json
```

带 CUDA 的 PyTorch 环境可加 `--device cuda`。网络会在所选设备执行，FFT、控制曲线和波形合成仍在 CPU 上运行。只用 ONNX 时无须安装 PyTorch。

### 处理本地原音

```bash
python -m tinynpr render input.wav output.wav --tone "F#4" --length 900 --offset 30 --consonant 110 --cutoff -650 --mt 45 --mb 15
python -m tinynpr separate input.wav harmonic.wav residual.wav
```

第一条命令从 30 毫秒处开始，使用 650 毫秒原音，指定 110 毫秒固定段，将音符渲染为 900 毫秒。请按实际录音修改数值。第二条命令把原音分为谐波和残差两路浮点 WAV。重采样后的输入应能由两路相加恢复。默认保护已有文件，确需覆盖输出时加 `--force`。

### 在 Python 中批量使用

```python
from tinynpr import Engine, Note
from tinynpr.audio import read_wave, write_wave

engine = Engine("onnx")  # 也可使用 Engine("torch")
source = read_wave("runs/demo/vowel.wav")
for tension in (-45, 0, 45):
    note = Note(tone="C4", length=1000, mt=tension, dn=50)
    output = engine.render(source, note)
    write_wave(f"runs/tension-{tension}.wav", output)
```

同一个 `Engine` 可以重复使用。直接传数组时，请使用 44,100 Hz 单声道浮点采样。读文件时默认取第一声道，并把其他采样率转换到 44.1 kHz。

## 模型文件

原始 FP32 参数通过 [GitHub Releases](https://github.com/Evi233/TinyNPR/releases) 发布。模型包包含以下文件，三种权重格式表示同一组 95 个张量。原始参数文件共 1,299,900 字节。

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

| 文件 | 用途 |
| --- | --- |
| `tinynpr.fp32` | 原始参数文件，含 16 字节版本头，供原生推理或重新导出 |
| `tinynpr.pt` | PyTorch `state_dict`，可加载、检查和微调 |
| `onnx/` | 五个 ONNX 图，opset 17，支持动态长度 |
| `layout.json` 和 `sha256.json` | 张量名、形状、顺序及文件摘要 |
| `LICENSE-MODEL` | 模型权重的独立许可证 |

ONNX 的五个图分别处理分离、声学解码、发音过渡、表情和脉冲。完整的 WAV 输入输出由 [Engine](tinynpr/engine.py) 串联，每个图的张量接口见 [模型文档](docs/MODEL.md)。[重新导出和校验](docs/MODEL.md#重新导出和校验) 会按原顺序核对所有 FP32 数值。

## 原理

```mermaid
flowchart LR
    A[声库原音] --> B[谐波 / 噪声分离]
    B --> C[局部对齐与声学解码]
    P[目标音高、时长、OTO] --> C
    C --> D[发音过渡]
    D --> E[表情与脉冲]
    F[数值和曲线] --> E
    E --> G[波形重建]
    G --> H[44.1 kHz WAV]
```

1. **分离**。复数掩码网络从短时频谱中分出谐波和噪声，保留原音里的气息与辅音线索。
2. **变调和拉长**。OTO 约束源时间位置，网络在附近九帧之间学习对齐，再按目标音高预测谐波强度、相对相位、噪声频谱和帧间混合权重。
3. **发音与表情**。每 128 个采样点更新分组增益，调整辅音与元音的衔接。表情网络根据当前音色预测控制量。咆哮还使用逐周期的脉冲变化。
4. **重建**。DSP 负责相位推进、周期波表插值、噪声重叠相加、去噪与峰值保护。关闭表情时仍会运行声学主干。相邻音素间的拼接交给宿主 wavtool。

## 常用参数

| 参数 | 含义 | 范围或单位 | 默认 |
| --- | --- | --- | --- |
| `--tone` | 目标音高 | 音名或 MIDI 0～107 | C4 |
| `--length` | 输出长度 | 1～60,000 ms | 800 |
| `--offset` / `--consonant` | 起点 / 固定段长度 | ms | 0 / 0 |
| `--cutoff` | 正值从末尾扣除，负值的绝对值表示从起点保留的长度 | ms | 0 |
| `--velocity` / `--volume` | 辅音速度 / 音量 | 0～200 | 100 / 100 |
| `--mt` | 张力，负值放松，正值收紧 | −100～100 | 0 |
| `--mb` | 气声 | −100～100 | 0 |
| `--ex` | 兴奋值 | −100～100 | 0 |
| `--gr` | 咆哮 | 0～100 | 0 |
| `--dn` | 去噪，低值保留更多气息 | 0～100 | 50 |
| `--tempo` / `--grid` | 曲线速度 / 音高与表情偏移 | BPM / JSON | 120 / 无 |

建议先用张力 ±45 比较元音，再逐步调整气声。咆哮由强声和不规则周期学习，缺少独立真实咆哮干声监督。大幅降调叠加强咆哮时可能出现音高辨识困难。

## 训练与验证

仓库提供三段可独立运行的训练流程。分离器使用配对谐波目标，表情编码器使用掩码自监督，张力微调冻结其他参数。示例生成的数据用于验证训练和导出流程。

```bash
python -m pip install -e ".[dev]"
python -m training.tension runs/demo/manifest.jsonl --out runs/tension --steps 20
python -m tinynpr.export --source runs/tension/best.pt --out runs/export
python -m unittest discover -s tests -v
```

[训练清单和更多命令](docs/TRAINING.md)

## 在 OpenUtau 中使用

[原生目录](native/) 包含 Windows x64 重采样器和进程内推理库源码。使用 Visual Studio 的 C++ 工具链运行 `native\build-win-x64.cmd`。将输出的 `TinyNPR` 整个文件夹放进宿主的 `Resamplers`，在 CLASSIC 中选择该 EXE。独立 EXE 使用 AVX2 和 FMA。支持数值 flag，连续表情曲线需要宿主传入相应控制序列。

## 鸣谢

- [OpenUtau](https://github.com/stakira/OpenUtau) 及 UTAU 社区提供了宿主、声库格式和重采样器接口。
- [HiFiSampler](https://github.com/openhachimi/hifisampler) 的完整渲染链路用于生成教师参考。感谢 [yxlllc 的 HN-SEP](https://github.com/yxlllc/vocal-remover) 提供谐波与噪声分离参考。
- [DiffSinger](https://github.com/openvpi/DiffSinger) 社区为表情控制实验提供了参考。感谢提供声库、工程和听感反馈的制作者与测试者。
- Gu 等人的 [Neurodyne](https://www.isca-archive.org/interspeech_2025/gu25_interspeech.html) 启发了早期对自监督变调的探索。这里提供的自监督任务采用掩码重建。
- [PyTorch](https://pytorch.org/)、[ONNX](https://onnx.ai/)、[ONNX Runtime](https://onnxruntime.ai/)、NumPy、SciPy 和 SoundFile 支撑训练、导出和推理。

## 使用与授权

本项目采用分开的许可证：

| 材料 | 许可证 |
| --- | --- |
| 源代码、训练脚本、测试、示例、构建文件和文档 | [TinyNPR Source License 1.0](LICENSE) |
| 模型权重，包括 FP32、PyTorch 和 ONNX 文件及衍生模型 | [TinyNPR Model License 1.0](tinynpr/weights/LICENSE-MODEL) |

两份许可证都禁止对代码或模型本身进行商业发行、付费托管、付费 API 和商业产品集成。闭源修改和再分发被允许，但必须保留许可证、限制说明和修改标记。生成音频不受代码或模型本身的商业限制，可用于商业作品；输入声库、录音和其他第三方素材仍须遵守各自的权利条件。

发布二进制、模型权重或修改版时，应同时附上对应的许可证文本。
