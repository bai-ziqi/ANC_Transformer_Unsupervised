# SFANC 声学残差训练工作流

## 1. 扫描 WAV，生成 manifest

`data.sfanc` 递归扫描 `Training_data`、`Validate_data`、`Testing_data`，保留原始划分，并记录采样率、长度、文件大小、修改时间及对应环境。正式配置预期各有 80,000、2,000、2,000 条单声道 WAV，每条恰好一秒（16 kHz，16,000 点）。

在 `environments` 中指定测量得到的主路径 $P$（512 点）和次级路径 $S$（256 点）。确认两条路径的原始采样率均为 16 kHz；若 MAT 中有多个候选向量，可用 `primary_key` 和 `secondary_key` 指定变量。数据加载保留路径的增益和传播延迟。

## 2. 构建环境先验

`wiener.build_priors` 为每个环境生成独立的宽带校准信号，用一段信号拟合 Wiener 候选滤波器，再用另一段信号的因果残差 MSE 选出 $W_{\mathrm{prior}}$。这里的 `wiener.ridge_ratios` 是环境校准使用的正则化网格。先验库 `bank_file` 包含每个环境的先验、两条声学路径和校准设置；同名 JSON 保存诊断信息。波形和频谱正式配置共享这份先验，小规模配置使用单独的先验库。

## 3. 同帧训练与选模

每条样本的网络输入为参考帧 $x$（16,000 点）和该环境的 $W_{\mathrm{prior}}$（1,024 点）。网络输出 $W=F_\theta(x,W_{\mathrm{prior}})$。在整帧内固定 $W$，按因果卷积计算原始扰动 $d$、控制信号 $u$、抗噪信号 $a$ 与残差 $e$：

$$
d=P*x,\qquad u=W*x,\qquad a=S*u,\qquad e=d-a.
$$

离线仿真以零滤波状态开始，将卷积输出截取到帧长，从第一个采样点起评分。设 $T=16000$，$B$ 为实际 batch 帧数，每帧的最后一个采样点权重为 1：

$$
\alpha_n=\lambda^{T-1-n},\qquad
\mathcal L=\frac{1}{B}\sum_{b=1}^{B}
\frac{\sum_{n=0}^{T-1}\alpha_n e_b[n]^2}{\sum_{n=0}^{T-1}\alpha_n}.
$$

三个配置均使用 `training.forgetting_factor: 0.999`。设为 1 时得到普通整帧 MSE。每个训练 batch 反向传播一次，裁剪梯度后由 AdamW 更新网络参数。epoch 0 先对初始模型做验证。之后仅在验证集加权残差 MSE 严格降低时保存新权重，持平时保留较早的轮次。checkpoint 同时记录损失定义、帧长、遗忘因子和先验来源。

## 4. 验证与测试

小规模流程可在已配置好语料和路径的环境中运行：

```bash
python -m data.sfanc --config config.sfanc.smoke.yaml --limit 8
python -m wiener.build_priors --config config.sfanc.smoke.yaml
python -m experiments.train --config config.sfanc.smoke.yaml
python -m experiments.compare --config config.sfanc.smoke.yaml --split validation
```

`--limit 8` 在各划分中分别选 8 条源音频，扫描时仍检查原始目录的预期总数。正式运行使用 [README 中的主实验命令](README.md#波形主实验)。最终只评估 Transformer 可运行 `python -m experiments.test --config config.sfanc.waveconv128.yaml`；需要三个方法的同帧对照时使用 `experiments.compare --split test` 并传入同一配置。

- **宽带 NR** 由原始扰动与残差的整帧能量比计算，以 dB 表示，越大越好。零滤波器对应 0 dB。比较 Transformer 和环境先验的 NR 可以衡量按噪声帧生成滤波器带来的收益。
- **残差 MSE** 同时报告逐点等权和遗忘因子加权两项，越小越好。**控制峰值**是每帧 $\max_n |u[n]|$，汇总表记录各帧中的最大值。
- **频带指标**使用 `metrics.n_fft: 2048` 和 `hop_length: 512`，分别对应 128 ms 分析窗和 32 ms 帧移，用于计算三分之一倍频程降噪量及频带回升。

## 离线评分与部署时序

| 场景 | 用于生成 $W_t$ 的观测 | 使用 $W_t$ 的时段 |
|---|---|---|
| 当前代码的训练、验证和测试 | 完整第 $t$ 帧 | 在同一帧上仿真并计算损失或 NR |
| 流式控制器 | 已缓存完成的第 $t$ 帧 | 系数就绪后处理后续采样点，直至下次切换 |

[流式控制器](anc/streaming_controller.py) 启动时使用环境先验。每收满 16,000 点，后台线程执行一次模型前向；音频线程在小块边界领取已就绪的系数。若计算持续落后，保留最新的待算帧，覆盖次数记在 `skipped_frames`。切换系数时保留最近 1,023 个参考样本；开启声学仿真后，次级路径还保留最近 255 个实际控制输出。

对同一段 16 kHz 单声道连续录音按顺序多次调用 `controller.process_block(x)`，复用同一个控制器实例。使用 `StreamingController.from_checkpoint(checkpoint_file, bank_file, "path_1", simulate_paths=True, realtime=False)` 可做可重复的离线流式回放：模型每帧末完成推理，新系数从下一采样点生效。结果中的 `control` 为控制信号，`anti_noise`、`disturbance` 和 `residual` 为连续声学仿真结果。接入实时音频回调时使用默认的 `realtime=True`，并用调用方提供的音频块节拍驱动处理。
