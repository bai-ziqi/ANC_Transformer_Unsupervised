# ANC Transformer 流式时域绘图

本文件夹集中保存绘图脚本、说明、验证脚本以及所有绘图输出。项目的模型和流式控制模块仅被导入复用，不修改训练流程。输入 checkpoint、先验库和 WAV 保留在原位置。

## 手动填写逐秒 NR 对比图

使用独立脚本 `plot_per_second_nr.py`，不需要检查点或先验库，仅依赖 NumPy 和 Matplotlib。

1. 在脚本顶部的 `GFANC_NR_DB`、`ANC_TRANSFORMER_NR_DB` 方括号中分别填写已算好的逐秒降噪量，单位 dB，两组长度必须相同。
2. 第一项代表 0–1 s，第二项代表 1–2 s；若已省略首秒、从 1–2 s 开始填写，设置 `START_TIME_S = 1.0`。
3. 运行 `python waveform_plot/plot_per_second_nr.py`。

图中 GFANC 为红色，ANC-Transformer 为蓝色，采用与参考图一致的阶梯线，每段持续一秒。末尾不自动落回零。负 NR 原样保留，表示该秒残差能量高于原扰动。数值重合时两条线也会重合，不人为错开。`TITLE`、颜色、`FIGSIZE`、`DPI` 和 `Y_LIMITS` 都可在顶部调整；固定纵轴不得隐藏数据。

输出集中保存在 `waveform_plot/outputs/per_second_nr_<时间戳>/`，包含 PNG、PDF、SVG、原始逐秒 CSV 及设置 JSON。默认物理尺寸 6.4 × 4.8 英寸，PNG 为 300 dpi；将 `DPI` 改成 100 即可得到 640 × 480 像素。

脚本不会计算、平滑或平均降噪量。两组应使用同一录音、环境和秒区间，采用 `NR = 10*log10(sum(d²)/sum(e²))` 的相同口径；若原数据是 NMSE dB，须先取负得到 NR。首秒若采用零启动且初始路径历史为零，该项通常为 0 dB；仍以实际计算值为准，脚本不强制覆盖。只有输入确为多次实验的平均值时，才将标题改为 `Averaged Noise Reduction Level`。

## 服务器运行

将 `waveform_plot` 文件夹中的脚本、测试、说明和 requirements 同步到服务器项目根目录下；本机的 `.validation`、`.matplotlib` 和 `outputs` 不需要同步。激活原来的训练环境，补充 Matplotlib 后运行：

```bash
cd /home/zqbai/Project/ANC_Transformer_Unsupervised
python -m pip install -r waveform_plot/requirements.txt
python waveform_plot/plot_streaming_waveform.py --wav /实际路径/Aircraft.wav
```

`--wav` 必须替换成服务器上的单声道录音路径。支持从任意工作目录用脚本绝对路径执行；输出始终归入脚本所在文件夹。

默认 checkpoint 为用户指定的 `/home/zqbai/Project/ANC_Transformer_Unsupervised/checkpoints/sfanc_path1_residual_waveconv128_best.pt`。默认先验库采用主实验配置中的项目相对位置 `wiener/sfanc_path1_residual_priors.pt`，该服务器文件尚未在本机验证。位置不同时显式指定：

```bash
python waveform_plot/plot_streaming_waveform.py \
  --wav /实际路径/Aircraft.wav \
  --bank /实际路径/sfanc_path1_residual_priors.pt \
  --environment-id path_1 --device cuda
```

可以通过 `--checkpoint` 覆盖默认检查点。加载使用项目现有的严格格式、环境、模型权重和 SHA-256 检查；不自动重新生成先验库。

## path2 跨路径回放

使用原 waveconv128 checkpoint 和已冻结的 path2 先验库，显式开启跨路径入口：

```bash
python waveform_plot/plot_streaming_waveform.py \
  --wav /实际路径/Aircraft.wav \
  --checkpoint checkpoints/sfanc_path1_residual_waveconv128_best.pt \
  --bank wiener/sfanc_path2_priors.pt \
  --environment-id path_2 \
  --cross-path --device cuda
```

网络条件输入为 bank 中 path_2 的 W2；主路径和次级路径也从同一条目读取 P2/S2，计算 `d=P2*x`、`u=FIR*x`、`e=d-S2*u`。模型架构与权重从原 checkpoint 严格恢复，不训练。只有 `--cross-path` 才允许更换 bank，同时检查所选环境未出现在 checkpoint 的原环境协议中；普通模式仍要求 bank 哈希一致。

使用的是 W2 bank 中冻结保存的路径系数，不重新读取 MAT 文件。`run.json` 和 `signals.npz` 的来源记录包含跨路径标志、环境索引、原/新 bank 哈希及 bank 保存的路径来源。已有正确的 W2 无需重算。必须使用 `--wav` 重新推理；`--from-npz` 只保留原结果的环境，不能通过更换参数把旧 path1 波形变成 path2。

## 流式口径与曲线含义

- `ANC off`（蓝色）是误差位置扰动 `d = P*x`，不是参考麦克风原始 WAV。
- `ANC on`（橙色）是残差 `e = d - S*u`，其中 `u` 是实际控制输出。
- 整段音频只用一个控制器；控制 FIR、主路径、次级路径状态跨秒保留。
- 首秒使用全零控制 FIR，与 GFANC 一致，此时 `u = 0`、`e = d`；第一秒结束后产生的滤波器从第 16000 个采样点（零基，即 1 s）开始使用，以此类推。
- 模型推理的条件输入为选定环境的 Wiener 先验（path2 时为 W2）；置零的仅是启动时实际执行的控制 FIR。先验库仍然必需，无需重新训练。
- 默认 `realtime=False`，表示可重复的连续流式回放：包含一秒观测等待，不计硬件计算耗时。它是声学路径仿真结果，不是实测误差麦克风录音。
- 尾部不足一秒仍使用当前滤波器处理，不丢弃、不补零预测；短于一秒的录音全部使用零滤波器。
- 不额外归一化 WAV，不对两条输出波形分别缩放，不平滑，不抽点。
- 保留现有音频读取器的重采样行为，运行记录注明实际使用 TorchAudio 还是 SciPy。严格对比 GFANC 时需使用相同录音、P/S 路径、采样率、幅度和重采样设置。

首秒两条曲线逐点相同，后画的橙线可能覆盖蓝线；该时段 NR 为 0 dB。首秒参考历史仍被积累，第二秒开始时不重置任何状态。训练选出的最佳 checkpoint 不保证所有录音上流式 NR 都为正，脚本保留真实结果。此修改只作用于本文件夹的绘图回放，项目其他评测入口仍保留其原有启动设置。

## 与 GFANC 对齐画布和坐标轴

默认使用 GFANC 原脚本的 Matplotlib 默认几何：6.4 × 4.8 英寸、100 dpi，即 PNG 640 × 480 像素。图内标题 12 pt，坐标轴、刻度和图例 10 pt，线宽 1.5 pt；保留四边框和网格，图例在右上角。

横轴为 `Time (seconds)`，纵轴为 `Magnitude`，对应录音及路径仿真的幅度单位，没有声压标定时不标为 Pa。仅标题改为 `The ANC Transformer Algorithm`。不使用 `bbox_inches='tight'` 或自动布局改变画布尺寸。截图在聊天界面中的缩放不等于原始画布尺寸。

GFANC 原代码没有固定坐标范围，所以本脚本默认也由数据自动确定。要将两张图放在一起做相同尺度比较，请在两边显式使用相同坐标范围。下面是 10 秒录音的示例（不是从截图精确反推的范围）：

```bash
python waveform_plot/plot_streaming_waveform.py \
  --wav /实际路径/Aircraft.wav \
  --xlim 0 10 --ylim -0.4 0.4 --xtick-step 2 --ytick-step 0.1
```

`--xlim` 只裁剪显示窗口，仿真仍从原始起点连续处理全部录音。固定纵轴如果遮住峰值，会在终端和 `run.json` 中明确记录越界采样数；此时应扩大两边共同的纵轴范围。不同方法分别自动缩放纵轴不适合直接比较视觉幅度。

使用 `--dpi 600` 可导出同样物理尺寸的 3840 × 2880 高清 PNG；PDF 和 SVG 保持 6.4 × 4.8 英寸，文字可编辑。

## 输出与重新绘图

每次运行创建唯一目录，不覆盖旧结果：

```text
waveform_plot/
  plot_streaming_waveform.py
  test_plot_streaming_waveform.py
  requirements.txt
  README.md
  outputs/<本地时间戳>/
    waveform.png
    waveform.pdf
    waveform.svg
    signals.npz
    run.json
```

`signals.npz` 包含整段 `reference`、`disturbance`、`control`、`anti_noise`、`residual`、采样率和来源信息。时间轴可由 `np.arange(len(disturbance))/16000` 重建。

`run.json` 记录输入文件摘要、epoch、环境、推理口径、重采样信息、画布/坐标范围，以及全段、首秒、首秒后和显示窗口各自的 NR。NR 为 `10*log10(sum(d²)/sum(e²))`，不是逐秒 dB 的算术平均。全段指标包含启动期和尾段；能量下限为 `1e-30`，触发时有标记。只有一条录音的原始波形，不添加误差带或显著性结论。

已有波形可直接修改坐标重绘，不需要 PyTorch、检查点或 GPU（仅 NumPy 和 Matplotlib）：

```bash
python waveform_plot/plot_streaming_waveform.py \
  --from-npz waveform_plot/outputs/已有时间戳/signals.npz \
  --xlim 0 10 --ylim -0.4 0.4 --xtick-step 2 --ytick-step 0.1 --dpi 600
```

重绘同样生成新输出目录，完整波形及最初推理来源随结果保留。**旧版 Wiener 启动的 NPZ 仅重绘时仍是原结果；要得到零启动结果，必须用 `--wav` 重新推理。** 不能仅把旧结果的首秒替换成 `d`，因为控制输出的变化还会影响跨秒次级路径历史。Matplotlib 缓存位于 `waveform_plot/.matplotlib`。

## 验证

```bash
python -B waveform_plot/test_plot_streaming_waveform.py
```

验证使用独立的数值卷积参考，检查零启动、首秒逐点重合及 0 dB NR、跨秒切换、环境路径连续性、不同分块、尾段保留、显示窗口不改变历史及新旧 NPZ 重绘。测试不加载真实 checkpoint，测试信号不用于模型性能报告。验证产物仅保存在本文件夹的 `.validation` 下。
