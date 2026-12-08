# 1024 通道配套扩宽实验

## 改动与实验边界

新配置：`config.sfanc.supervised1024.yaml`。现有模型实现已按配置构建各层，
无需另写一个网络类。原 128 通道配置、模型权重与结果目录保留。

| 部分 | 128 通道基线 | 新实验 |
|---|---|---|
| Conv1D | 1 -> 128，kernel 80，stride 4 | 1 -> 1024，kernel 80，stride 4 |
| Encoder 输出 | [B, 1000, 128] | [B, 1000, 1024] |
| prior Linear | 1024 -> 4096 | 1024 -> 32768 |
| prior token | [B, 32, 128] | [B, 32, 1024] |
| Encoder/Decoder 层数 | 各 2 层 | 各 2 层 |
| 注意力头 | 4，每头 32 | 16，每头 64 |
| 前馈层 | 128 -> 512 -> 128 | 1024 -> 4096 -> 1024 |
| Decoder 输出 | [B, 1000, 128] | [B, 1000, 1024] |
| 四查询池化后展平 | [B, 512] | [B, 4096] |
| 输出头 | 512 -> 512 -> 1024 | 4096 -> 1024 -> 1024 |
| 参数量 | 5,994,752 | 101,949,440 |

Conv1D 使用 1024 组独立可学习的 80 点卷积核，不是复制输入。
`prior_hidden_dim` 在当前 `linear` 模式下不生效；真正的通道控制项是 `d_model`。
教师仍为原 1024 点 FxNLMS 标签，损失仍是系数平方 L2 的样本平均，
并按有效验证标签上的 `validation_filter_l2` 选择模型。此次不改变声学仿真和标签筛选。

## 数据与输出位置

新配置保留原 manifest、先验库、P/S 路径，教师目录采用用户服务器上的
`labels/path1_fx_nlms_v1`。运行前确认这些路径与服务器已有文件一致，勿重新生成 manifest。

正式结果目录：`results/sfanc_path1_supervised_waveconv1024`

正式模型：`checkpoints/sfanc_path1_supervised_waveconv1024_best.pt`

旧的 128 通道 checkpoint 不能直接加载进 1024 通道网络；本实验从头训练。

## 先测 GPU 显存和两步训练

```bash
cd /home/zqbai/Project/ANC_Transformer_Unsupervised
source /home/zqbai/.venvs/anc-transformer/bin/activate

CUDA_VISIBLE_DEVICES=1 python -u -m experiments.check_wide_model \
  --config config.sfanc.supervised1024.yaml --device cuda --batch-size 4
```

这一步无需真实音频、先验文件、教师标签或旧模型，会用完整 16000 点合成输入执行
两步前向、反向和 AdamW 更新，检查所有梯度与更新后参数是否有限，并打印参数量、
形状、耗时和 CUDA 峰值 allocated/reserved 显存。不写入训练 checkpoint。
随机输入的损失只是数值检查，不能解释为降噪效果或模型收敛表现。

若 OOM，可依次改用 `--batch-size 2` 或 `1`，再将实际可用值填写到新 YAML
中的 `training.batch_size`。命令行的 `--batch-size` 只作用于这次试跑，不改写 YAML。
即使试跑成功，也应为真实训练保留显存余量，特别是与其他进程共享 GPU 时。

## 一轮真实数据检查

复制成独立配置，避免试跑覆盖正式结果。以下命令通过 YAML 解析修改，其他设置原样保留。

```bash
python - <<'PY'
from pathlib import Path
import yaml

source = Path('config.sfanc.supervised1024.yaml')
cfg = yaml.safe_load(source.read_text(encoding='utf-8'))
cfg['training']['epochs'] = 1
cfg['output_dir'] = 'results/sfanc_path1_supervised_waveconv1024_check'
cfg['checkpoint_file'] = 'checkpoints/sfanc_path1_supervised_waveconv1024_check_best.pt'
Path('config.sfanc.supervised1024.check.yaml').write_text(
    yaml.safe_dump(cfg, allow_unicode=True, sort_keys=False), encoding='utf-8')
PY

mkdir -p logs
CUDA_VISIBLE_DEVICES=1 nohup /home/zqbai/.venvs/anc-transformer/bin/python -u \
  -m experiments.train --config config.sfanc.supervised1024.check.yaml \
  > logs/supervised1024_check.log 2>&1 < /dev/null &
echo $! > logs/supervised1024_check.pid
tail -f logs/supervised1024_check.log
```

应显示参数量 101949440、有效标签计数、有限的训练/验证损失，并最终打印
`Selected epoch ...`。Ctrl+C 只退出 tail，不终止后台训练。

## 正式训练与耗时

确认一轮检查结束，再使用正式配置。下面的 `/usr/bin/time` 需在服务器上可用，
其 `real` 是整个命令的秒数，包含数据加载、训练、验证和最后声学评估。

```bash
CUDA_VISIBLE_DEVICES=1 nohup /usr/bin/time -p -o logs/supervised1024_40epochs.time.txt \
  /home/zqbai/.venvs/anc-transformer/bin/python -u -m experiments.train \
  --config config.sfanc.supervised1024.yaml \
  > logs/supervised1024_40epochs.log 2>&1 < /dev/null &
echo $! > logs/supervised1024_40epochs.pid
tail -f logs/supervised1024_40epochs.log
```

新配置默认仍训练 40 轮、学习率 0.0005、dropout 0.1、梯度裁剪 1.0，
batch 从基线的 128 降为 4 作为显存试跑起点。学习率尚未针对扩宽模型标定。
小 batch 会增加每轮更新次数并改变 BatchNorm 统计，因此本实验并非只有宽度一个变量；
报告结果时需注明实际 batch。若要严格比较，可用相同 batch 重跑 128 通道基线。

nohup 不支持跨服务器重启自动续训，当前训练入口也没有完整断点恢复。

## 比较降噪效果

```bash
CUDA_VISIBLE_DEVICES=1 python -u -m experiments.compare \
  --config config.sfanc.supervised1024.yaml --split test
```

在新目录中读取 `comparison_test_episodes.csv`、`comparison_test_summary.json`，
与旧目录里同一测试集的结果比较。重点看平均/中位 NR、NR 为正的比例及最差样本，
不要只看系数损失。原有教师失败样本仍参与全量声学评估。
若与教师做配对比较，按 sample_id 和 environment_id 对齐有效教师子集。

真实噪声沿用同一条录音、同一 P/S 和相同流式协议，只更换 checkpoint：

```bash
CUDA_VISIBLE_DEVICES=1 python waveform_plot/plot_streaming_waveform.py \
  --wav /实际路径/真实噪声.wav \
  --checkpoint checkpoints/sfanc_path1_supervised_waveconv1024_best.pt \
  --bank wiener/sfanc_path1_residual_priors.pt --environment-id path_1 --device cuda
```

## 本地实现验证

```bash
python -m pytest tests/test_wide_model.py tests/test_model_entry.py -q
```

自动测试通过 meta 张量验证完整网络的连接形状、参数量及配置输出路径隔离；
真实数值与显存试跑使用上面的 `experiments.check_wide_model`。
