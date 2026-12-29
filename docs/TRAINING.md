# 训练说明

[返回文档索引](README.md)、[项目首页](../README.md)、[训练脚本 README](../training/README.md)

本仓库提供三条可独立运行的训练路径：谐波分离器微调、表情编码器掩码预训练、正负张力输出头微调。每条路径只更新对应模块，可与仓库中的固定声学主干配合完成训练、导出和推理验证。

## 训练脉络

```text
原始录音 + 对齐的谐波目标
        └── separator ──> 仅更新复数掩码网络

原始录音 + 单音目标音高
        └── 固定声学主干生成分析结果
                 └── 24 维特征序列
                          ├── pretrain ──> 仅更新表情编码器和辅助投影
                          └── tension ───> 冻结编码器，仅更新正负张力输出行
```

[`training/separator.py`](../training/separator.py) 训练原音 STFT 上的复数掩码。输入是 16 个逐频点特征，标签来自 `harmonic / source` 的复数比。训练只开放 `sep.*` 的 1,170 个参数，属于有配对目标的监督学习。

[`training/pretrain.py`](../training/pretrain.py) 不需要干声标签。它从波形和冻结声学主干中取得 24 维特征，遮住部分时间位置的输入，让网络从带噪上下文重建前 16 维原始特征。训练开放表情编码器的 15,040 个参数，并新建一个 1,040 参数的辅助投影；`best.pt` 保存完整模型，辅助投影不会进入推理模型。

[`training/tension.py`](../training/tension.py) 只调整表情网络中正、负张力方向的 24 行，即 `voice.head` 的第 0～11 行和第 16～27 行，共 1,560 个参数。其他 88 行权重保持初始值。它使用未配对连续音频，不依赖同音素人工标签。目标由固定的先验表生成，损失同时约束曲线拟合、时间平滑、方向性、过强泛音和噪声变化。该目标是面向无配对音频的张力方向微调。

## 输入清单

三条训练入口都读取 JSON Lines 清单。每一行是一段录音，音频相对路径相对于清单文件所在的目录：

```json
{"audio":"vowel.wav","harmonic":"vowel-h.wav","tone":57,"split":"train"}
{"audio":"vowel-3.wav","harmonic":"vowel-3-h.wav","tone":60,"split":"valid"}
```

- `audio`、`tone`、`split` 是共用字段。`tone` 支持音名或 MIDI 编号；表情相关脚本按无表情单音区间提取特征。
- `harmonic` 供 `separator.py` 使用，必须与 `audio` 等长并按同一时间轴对齐；其他脚本不读取该列。
- 录音须为 44.1 kHz 单声道或可转换为 44.1 kHz 的常规 WAV。`training/common.py` 要求每段至少 4096 个采样点、不超过 30 秒、非静音。
- 至少各提供一条 `train` 和 `valid` 录音。相同 PCM 同时出现在训练和验证分片会被拒绝。表情脚本额外要求至少 32 帧，约 0.38 秒的有效片段。
- 清单中的录音须自行合法取得。演示音频由合成元音生成，用于流程测试；真实录音可按同一清单格式组织。

## 运行

先按[模型文件](../README.md#model-files)从 [GitHub Releases](https://github.com/Evi233/TinyNPR/releases) 下载模型包并放入 `tinynpr/weights/`。在仓库根目录、已创建虚拟环境中执行：

```bash
python -m pip install -e ".[torch]"
python examples/make_demo.py --out runs/demo
python -m training.separator runs/demo/manifest.jsonl --out runs/separator --steps 20 --batch 4
python -m training.pretrain runs/demo/manifest.jsonl --out runs/pretrain --steps 20 --batch 4
python -m training.tension runs/demo/manifest.jsonl --out runs/tension --steps 20 --batch 4
```

每个 `--out` 必须是空目录或尚不存在。每次训练写出 `best.pt`（完整模型 `state_dict`，不含优化器状态）和 `metrics.jsonl`（训练/验证损失）。验证使用固定子集，间隔为 `max(1, steps // 10)`，只有验证损失下降时才覆盖最佳检查点。`--initial` 可作为新训练的初始权重，但它不恢复优化器，因此不等同于从中断日志继续训练。

训练完成并试听后，可以导出和校验：

```bash
python -m tinynpr.export --source runs/tension/best.pt --out runs/export
python -m tinynpr verify --weights runs/export
python -m tinynpr render runs/demo/vowel.wav runs/tuned.wav --weights runs/export
```

参数与默认学习率见[训练脚本 README](../training/README.md)。`separator` 默认学习率为 0.0002，`pretrain` 为 0.0001，`tension` 为 0.0004；三者使用 AdamW、梯度范数裁剪和验证集最佳检查点。默认训练步数为 200，真实数据上的步数应根据验证损失、硬件和试听决定，不能仅凭 20 步演示判断已经收敛。

## 设备建议

下列计时在 Intel Xeon E5-2680 v3 上完成，2 个 PyTorch 线程、batch 4、20 步，时间为整个进程从启动到保存检查点的耗时（含启动和验证日志）。模型只有 324,971 个参数，适合 CPU 小规模实验。

| 任务 | 20 步耗时 | 可训练参数 |
| --- | ---: | ---: |
| `separator.py` | 10.71 秒 | 1,170 |
| `pretrain.py` | 9.48 秒 | 16,080 |
| `tension.py` | 9.50 秒 | 1,560 |

实践中可按以下配置选择：

| 场景 | 建议 |
| --- | --- |
| 跑演示或单个实验 | 现代 4 核 x64 CPU、8 GB 内存；默认 `--device cpu --threads 2` 即可 |
| 数据量较大或步数较长 | 建议使用支持 CUDA 的 NVIDIA GPU 和 8 GB 以上显存，8 到 16 GB 显存可设更大的 batch；脚本使用纯 FP32 |
| 显存紧张 | 先减小 `--batch`，再用 `--device cpu` 验证流程；清单单段上限为 30 秒 |
| 推理验收 | ONNX 路径只使用 CPU；PyTorch 可用 `--device cuda`（网络在 GPU，FFT 和波形组装仍在 CPU） |

本仓库的自动验收在 CPU 环境完成。上述 GPU 显存建议面向更大的 batch，不代表已验证特定显卡的吞吐量。磁盘需求主要由实际使用的 WAV 数据规模决定；保存的检查点约为 1.3 MB。

## 结果解读与限制

- 演示集只有四段合成元音，适合检查损失是否有限、参数是否被正确更新、检查点能否重新导出，不能用来证明泛化或听感提升。
- 完整声学主干和已训练好的表情编码器被冻结。`pretrain.py` 生成的编码器要和冻结主干一起验证，不只比较损失。
- 训练数据中的歌手、语言和录音条件应单独记录，避免同一来源同时进入训练和验证。
- 数据质量和对齐通常比延长局部微调步数更关键；如要明显改变音质，需要恢复其他模块的完整训练流程。
