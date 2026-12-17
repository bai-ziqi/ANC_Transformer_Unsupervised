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

## 训练期 10 dB 观测增强

`config.sfanc.supervised1024.awgn10.yaml` 使用 1024 通道网络，在每个训练 batch 中，
为每条网络观测重新生成高斯噪声，按该条波形的实测功率缩放到 10 dB SNR。
教师系数、FIR 控制参考和主路径扰动使用原始信号。验证与标准测试按原始观测评分。
该实验衡量训练期观测增强对滤波器预测的影响。
训练曲线记录增强观测下的系数损失，验证曲线记录原始观测下的系数损失。

此配置对齐服务器已完成基线的 45 轮、batch 32、学习率 0.0001 和 dropout 0.1。
先验库、manifest 和现有教师标签可直接复用。训练从初始化权重开始，输出保存到
`results/sfanc_path1_supervised_waveconv1024_awgn10/`，checkpoint 保存到
`checkpoints/sfanc_path1_supervised_waveconv1024_awgn10_best.pt`。

```bash
python -m experiments.train --config config.sfanc.supervised1024.awgn10.yaml
python -m experiments.compare --config config.sfanc.supervised1024.awgn10.yaml --split test
```

增强使用独立的随机数生成器，并在 checkpoint 与评估 JSON 中记录
`training_observation_augmentation`。`training.observation_noise_snr_db` 留空或省略时关闭增强。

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

## 独立复核教师标签是否有效降噪

先检查测试集中的有效教师，使用实际保存的 `final_filters`，从零状态处理原始一秒，
不重新运行 FxNLMS、不重复拼接、不改变标签接受规则，也不需要网络 checkpoint 或先验库。
声学路径仍需可读取且与生成标签时一致。脚本读取监督配置中的 `teacher_labels.directory`。

```bash
python -m experiments.evaluate_fx_nlms_labels --config config.sfanc.supervised.yaml --splits test
```

若要检查全部划分：

```bash
python -m experiments.evaluate_fx_nlms_labels --config config.sfanc.supervised.yaml --splits train validation test
```

默认评估所选划分的全部有效标签，`--limit 100` 可用于等间距抽样检查。
评估在 CPU 上执行，不需要指定 CUDA。每 100 条打印进度。
默认输出至 `output_dir/teacher_evaluation_时间戳/`，包含各划分的 `*_episodes.csv`
及一个 `summary.json`。可以使用 `--output-dir` 指定尚不存在的目录，已有目录拒绝覆盖。

原始一秒全段计算：`d=P*x`、`u=w*x`、`e=d-S*u`；NR 使用与模型离线测试相同的
整段能量比和数值稳定项。NR 大于零表示总能量降低，小于零表示总能量放大。
报告包含平均、中位数、P10、最差 NR、NR 大于零和至少 10/20 dB 的样本数量及比例，
并保留最差 20 条可评分样本。10/20 dB 只是统计阈值，不是新增的标签有效性要求。

教师未收敛行不参与复核，但报告其排除数量。可评分样本均值/分位数以 `scored_records`
为分母；达标比例以 `evaluated_records` 为分母，包含已选择但数值异常或扰动能量极低的行。
这类异常记录在 `status_counts` 中单列，不计为降噪成功，CSV 中保留记录标识。
缺失文件、来源变化等错误会中止评估，不能把来源错误当作降噪失败。

若对比网络与教师，需按 sample_id 和 environment_id 匹配相同的有效标签子集，
不能直接把教师子集均值与此前完整测试集的网络均值视为严格配对比较。
这项结果检查教师在离线原始一秒上的可用性，不能证明真实噪声流式回放同样有效。
