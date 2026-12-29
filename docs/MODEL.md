# 模型与导出

[返回文档索引](README.md)、[项目首页](../README.md)

TinyNPR 是一个混合式神经重采样器。神经网络预测谐波、噪声、发音过渡和表情控制量，固定代码负责时间轴、相位、波表重建与保护逻辑。完整参数共 **324,971 个 FP32 浮点数**，分布在五个模块边界中。

## 参数分布

| 模块 | 可训练结构 | 参数 |
| --- | --- | ---: |
| 分离器 `separator` | 逐频点复数掩码网络，上下文块处理时间和频率邻域 | 1,170 |
| 声学解码器 `decoder` | 九帧对齐器、四层时域残差块、谐波与噪声输出头、帧间窗口头 | 265,625 |
| 发音过渡 `articulation` | 高步频时域残差网络，更新 8 组谐波和 3 组噪声增益 | 26,704 |
| 表情编码器 `voice.embed` / `voice.layers` | 24 维输入编码器及三层残差网络 | 15,040 |
| 表情输出头 `voice.head` | 7 组 × 16 维正负方向输出 | 7,280 |
| 周期脉冲网络 `pulses` | 以 12 维条件生成 16 周期的局部起伏 | 9,152 |

其中声学主干为 293,499 个参数，表情与脉冲部分为 31,472 个参数。参数数量由模型清单 `layout.json` 中的 95 个张量逐项相加得到，导出时会重新核对每个张量。

## 推理流程

```text
原始声库录音
    │ STFT（N=2048，H=512）
    ▼
声学时频特征 ── separator ──> 复数掩码 → 谐波 / 残差两路带能量
    │
    │ 音符时间轴：OTO、目标音高、速度、时长、循环
    ▼
九帧局部上下文 + 14 维控制
    │ ── decoder ──> 谐波强度、噪声频谱、相对相位、帧间混合窗口
    ▼
能量平衡、32 帧短窗分析
    │ ── articulation ──> 每 128 采样点的分组增益
    ▼
表情控制（张力、气声、兴奋值、咆哮、去噪）
    │ ── expression ──> 7 组有符号音色增益；咆哮启用时再运行 pulses
    ▼
固定 DSP：目标相位积分、周期波表插值、噪声重建、重叠相加、峰值保护
    ▼
44.1 kHz 单声道波形
```

推理不读取歌词、歌手名或音素标签，也不要求外部 F0 文件。歌词和音素选择在进入本重采样器之前由宿主的音素化器和 oto 参数决定。相邻音素之间的连接仍由宿主 wavtool 完成，本仓库处理单个音符的结果。

## 五个 ONNX 图的接口

模型导出为五个独立 ONNX 图，opset 17，使用 FP32 张量。除脉冲图外，前两个轴为 `batch` 和 `time`，以便直接处理不同时长的原音或音符。确切的输入名、输出名和动态轴定义在 [`tinynpr/export.py`](../tinynpr/export.py) 的 `PORTS` 中。

| 文件 | 输入 | 输出 |
| --- | --- | --- |
| `separator.onnx` | `features [B,T,1025,16]` | `mask [B,T,1025,2]`，实部与虚部 |
| `decoder.onnx` | `context [B,T,9,336]`、`control [B,T,14]` | `harmonics [B,T,96]`、`noise [B,T,112]`、`phase [B,T,96]`、`windows [B,T,2,8]` |
| `articulation.onnx` | `features [B,T,40]` | `gains [B,T,16]` |
| `expression.onnx` | `features [B,T,24]` | `heads [B,T,7,16]` |
| `pulses.onnx` | `latent [B,12]` | `texture [B,64]` |

STFT、特征构造、能量平衡、目标相位、曲线插值、噪声随机相位和波形重建在三个后端之间由各自的固定实现完成。Python 与原生实现保持相同的数学顺序和随机种子，以减小格式转换带来的数值差异。

## 参数文件

权重通过 [GitHub Releases](https://github.com/Evi233/TinyNPR/releases) 发布。下载后放入 `tinynpr/weights/`，目录结构与[项目首页](../README.md#model-files)一致。三种形式描述同一组 95 个张量：

| 文件 | 大小 | 说明 |
| --- | ---: | --- |
| `tinynpr.fp32` | 1,299,900 字节 | 16 字节文件头、宽度 144、深度 4，随后为按布局顺序排列的小端 FP32 数值 |
| `tinynpr.pt` | 1,331,270 字节 | 标准 PyTorch `state_dict`，保留原参数名与层次，可直接检查和微调 |
| `onnx/*.onnx` | 五个文件 | 本机执行图，参数内嵌，无外部权重文件 |
| `layout.json` | 10,310 字节 | 张量名、形状、元素数与总顺序 |
| `sha256.json` | 732 字节 | 上述八个文件的 SHA-256 摘要 |

原始 `tinynpr.fp32` 的 SHA-256 为 `dbe328e90b7a7a5dc53128e89e2954a491bc2ced4f0660c99493f58c61d3c23`。这个值与模型文件的原始浮点载荷对应。

## 重新导出和校验

安装导出依赖后，可以把 PyTorch 检查点或原始 `.fp32` 转成完整的 PyTorch + ONNX 目录：

```bash
python -m pip install -e ".[dev]"
python -m tinynpr.export --source runs/tension/best.pt --out runs/export
python -m tinynpr.export --verify --out runs/export
python -m tinynpr verify --weights runs/export
```

`--source` 默认指向 `tinynpr/weights/tinynpr.fp32`。`--out` 必须是空目录或尚不存在的目录。导出过程写出 `.pt`、`.fp32`、五个 ONNX 图和新的摘要，再逐个读取 ONNX 常量，比较张量名、形状和字节内容。只要任意参数在转换中发生变化，导出就会报错。

## 使用边界

- 模型固定以 44.1 kHz 处理；读取 WAV 时会转换其他采样率，直接传数组时必须提供 44.1 kHz 单声道数据。
- 推理固定使用 FP32 精度。`tinynpr.pt` 使用 `weights_only=True` 加载，输入张量须有限。
- 网络只负责声音参数，最终相位积分、波表插值和限幅等由固定代码完成。关闭表情时，声学主干仍会生成音色。
- 代码与文档采用 [TinyNPR Source License 1.0](../LICENSE)；模型权重采用 [TinyNPR Model License 1.0](../tinynpr/weights/LICENSE-MODEL)。
