# FxNLMS 教师系数监督训练

## 训练定义

网络输入仍是一秒噪声和独立校准的 Wiener 环境先验，输出最终 1024 点滤波器。
FxNLMS 的 `final_filters` 仅作为教师目标，不输入 prior 分支。

损失为 `mean_batch(sum_taps((w_hat - w_teacher) ** 2))`。
对系数维求和，对样本维求平均；与默认 `MSELoss` 相比大 1024 倍。
监督分支不通过 ANC 仿真反向传播，`forgetting_factor` 仅影响声学评估指标。

## 服务器运行

使用已有的完整数据 manifest、Wiener 先验库及教师标签，无需重新生成它们。
新配置 `config.sfanc.supervised.yaml` 基于 `config.sfanc.waveconv128.yaml`，保留该网络结构。
请核对以下配置与服务器实际文件一致：

- `manifest_file`：必须是生成当前标签时使用的原始 manifest，内容 SHA-256 要一致。
- `bank_file`、`data_root`、`environments`：仍指向该实验的数据和声学路径。
- `teacher_labels.directory`：默认 `labels/path1_fx_nlms_full_v1`。

标签目录需包含 `train_labels.npz`、`validation_labels.npz` 和 `label_manifest.json`。
训练不读取测试标签。各 split 标签须处理完成，允许失败行，不能有待处理行。
如果服务器尚未生成 validation 标签，请先完成该 split 的标签生成。

```bash
python -m experiments.train --config config.sfanc.supervised.yaml
```

训练启动时打印有效/总计/排除数量；按此前服务器结果，应显示训练有效
`79381/80000`、排除 `619`。数量从文件自动统计，代码中不硬编码。
失败样本只从监督加载器中排除，不删除 WAV、NPZ 或 manifest，原始数据计数仍为 80000。

新实验输出：

- `results/sfanc_path1_supervised_waveconv128/training_history.json`
- `checkpoints/sfanc_path1_supervised_waveconv128_best.pt`
- `results/sfanc_path1_supervised_waveconv128/selected_validation_*.csv/json`

训练日志中的 `train_filter_l2` 和 `validation_filter_l2` 是系数损失。
包含 epoch 0，按 `validation_filter_l2` 最小选择 checkpoint，相等时保留较早轮次。
最终 `selected_validation_*` 文件是完整验证集上的声学评估，与系数验证损失的样本范围不同。
有效监督数量与标签哈希会保存在 checkpoint 和评估 JSON 中。

完成训练后评估完整测试集：

```bash
python -m experiments.test --config config.sfanc.supervised.yaml
```

声学测试保留所有测试样本，不按教师收敛状态过滤；测试标签不参与选模。
推理和声学评估不需要教师文件存在。谱输入模型恢复 checkpoint 的训练归一化统计量。
当前声学测试不额外输出测试集系数误差。

## 参数与兼容性

新增监督配置暂沿用 waveconv128 的 AdamW 参数：学习率 `0.0005`、batch 128、
40 轮、梯度裁剪 1.0。这些是起始设置，尚未经过服务器全量监督训练验证；
不能将教师 FxNLMS 的 `mu=0.01` 当成网络学习率。
建议复制新配置进行一轮试跑，检查训练/验证损失是否有限及变化趋势，再进行正式训练。

旧配置不填写 `training.objective` 时仍使用加权声学残差，checkpoint 为 format 6。
新系数监督 checkpoint 为 format 7；普通测试、对比和真噪声入口支持两者。
跨路径评估监督模型时，使用与训练相同的网络和训练设置，并将
`cross_path.required_checkpoint_format` 设为 7。

标签加载会校验来源 manifest、声学路径签名、NPZ 哈希、完整记录集合、split、
样本/环境标识、系数长度、掩码与状态一致性，以及有效系数的有限性。
NPZ 行顺序可以不同，实际按 `record_id` 关联，避免错配监督目标。

## 检查代码

`tests/test_supervised.py` 包括 L2 尺度及梯度、乱序标签对齐、失败行过滤、
错误来源拒绝、无有效标签拒绝，以及两种输入模式的训练选模和无标签推理检查。

```bash
python -m pytest tests/test_supervised.py tests/test_fx_nlms_labels.py tests/test_sfanc.py -q
```
