# ANC Transformer：无监督控制滤波器生成

给定一秒参考噪声和一条独立校准的环境先验，Transformer 为这帧生成 1,024 个 FIR 系数。训练时把预测滤波器接入可微 ANC 仿真，直接最小化误差位置的加权残差能量。每个环境只需校准一条 Wiener 先验。

## 波形主实验

在项目根目录激活装有 PyTorch 和 [项目依赖](requirements.txt) 的 Python 环境。先在 YAML 中确认 `data_root`、主路径和次级路径文件的位置。每个 WAV 须为单声道、16 kHz、16,000 点。

```bash
# 1. 扫描 WAV 并生成数据清单
python -m data.sfanc --config config.sfanc.waveconv128.yaml
# 2. 校准环境先验
python -m wiener.build_priors --config config.sfanc.waveconv128.yaml
# 3. 训练，并按验证集加权残差 MSE 选择 checkpoint
python -m experiments.train --config config.sfanc.waveconv128.yaml
# 4. 在验证集比较零滤波器、环境先验和 Transformer
python -m experiments.compare --config config.sfanc.waveconv128.yaml --split validation
```

确定模型和超参数后，用同一 checkpoint 在测试集上做最终比较：

```bash
python -m experiments.compare --config config.sfanc.waveconv128.yaml --split test
```

## 配置与结果

| 配置 | 用途 | Batch size | Epochs |
|---|---|---:|---:|
| [波形 Conv1D](config.sfanc.waveconv128.yaml) | 主实验，128 维 Transformer | 128 | 40 |
| [对数频谱](config.sfanc.yaml) | 默认配置，64 维 Transformer | 16 | 40 |
| [小规模验证](config.sfanc.smoke.yaml) | 检查清单、校准、训练及指标导出 | 8 | 1 |

在配置的 `output_dir` 中，`training_history.json` 记录各轮加权与未加权残差 MSE；`comparison_validation_summary.csv` 可按方法查看宽带 NR、整帧残差 MSE 和最大控制峰值。当前三个划分均使用 `path_1`，结果衡量该声学环境下对未见噪声的适配效果。

小规模运行命令、损失公式、选模规则和部署时的帧边界见 [声学残差训练工作流](SFANC_ACOUSTIC_WORKFLOW.md)。
