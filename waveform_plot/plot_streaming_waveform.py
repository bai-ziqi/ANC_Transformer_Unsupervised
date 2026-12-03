"""用最佳检查点进行连续 ANC 流式回放，绘制 GFANC 风格的时域对比图。

输入文件只读；图片、波形、运行记录和 Matplotlib 缓存均保存在本文件夹中。
默认采用 realtime=False：保留因果观测等待，但不模拟硬件推理耗时。
首秒以全零控制 FIR 启动；模型生成滤波器时以选定环境的 Wiener 先验为条件。
"""
from __future__ import annotations

import argparse
from datetime import datetime
import hashlib
import json
import math
import os
from pathlib import Path
import sys

# 从任意工作目录执行时，仍能导入项目模块；避免在其他源码目录写入字节码。
sys.dont_write_bytecode = True
SCRIPT_DIR = Path(__file__).resolve().parent
PROJECT_ROOT = SCRIPT_DIR.parent
sys.path.insert(0, str(PROJECT_ROOT))

import numpy as np

SAMPLE_RATE = 16_000
DEFAULT_CHECKPOINT = (
    "/home/zqbai/Project/ANC_Transformer_Unsupervised/"
    "checkpoints/sfanc_path1_residual_waveconv128_best.pt"
)
# 默认保留同路径主实验；跨路径时显式指定新 bank、环境及 --cross-path。
DEFAULT_BANK = PROJECT_ROOT / "wiener" / "sfanc_path1_residual_priors.pt"
SIGNAL_KEYS = ("reference", "disturbance", "control", "anti_noise", "residual")


# 解析输入和绘图参数；输出位置固定在本文件夹内，避免混入其他实验目录。
def parse_args(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    source = parser.add_mutually_exclusive_group(required=True)
    source.add_argument("--wav", type=Path, help="单声道真实噪声 WAV，默认自动重采样至 16 kHz。")
    source.add_argument("--from-npz", type=Path, help="读取本脚本保存的 signals.npz，仅重新绘图。")
    parser.add_argument("--checkpoint", type=Path, default=Path(DEFAULT_CHECKPOINT))
    parser.add_argument("--bank", type=Path, default=DEFAULT_BANK, help="提供所选环境 P、S 和 Wiener 先验的库。")
    parser.add_argument("--environment-id", default="path_1")
    parser.add_argument("--cross-path", action="store_true",
                        help="使用新环境的 P/S/Wiener 先验，冻结原 checkpoint 权重；须通过 --wav 重新推理。")
    parser.add_argument("--device", default="auto", help="auto、cpu 或 cuda。")
    parser.add_argument("--no-resample", action="store_true")
    parser.add_argument("--block-samples", type=int, default=128, help="连续输入块长度，默认 128 点。")
    parser.add_argument("--xlim", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="显示的时间范围（秒）；仿真仍从录音起点连续完成。")
    parser.add_argument("--ylim", type=float, nargs=2, metavar=("MIN", "MAX"),
                        help="固定纵轴范围；不改变原始幅度，越界时打印警告。")
    parser.add_argument("--xtick-step", type=float, help="固定横轴刻度间隔，例如 2 秒。")
    parser.add_argument("--ytick-step", type=float, help="固定纵轴刻度间隔，例如 0.1。")
    parser.add_argument("--dpi", type=int, default=100,
                        help="PNG 分辨率；100 对应 640×480，600 对应 3840×2880。")
    parser.add_argument("--title", default="The ANC Transformer Algorithm")
    args = parser.parse_args(argv)
    if args.cross_path and args.from_npz is not None:
        parser.error("--cross-path 必须与 --wav 一起使用；--from-npz 只重绘原环境的已有结果。")
    if args.block_samples <= 0 or args.dpi <= 0:
        parser.error("--block-samples 和 --dpi 必须是正整数。")
    for name in ("xlim", "ylim"):
        limits = getattr(args, name)
        if limits is not None and (not all(math.isfinite(v) for v in limits) or limits[0] >= limits[1]):
            parser.error(f"--{name} 必须为有限且递增的两个数。")
    for name in ("xtick_step", "ytick_step"):
        step = getattr(args, name)
        if step is not None and (not math.isfinite(step) or step <= 0):
            parser.error(f"--{name.replace('_', '-')} 必须为有限正数。")
    return args


# 检查信号长度、有限性及残差恒等式，防止错误数据进入绘图和指标计算。
def validate_signals(signals):
    expected = None
    for key in SIGNAL_KEYS:
        value = signals[key]
        if value.ndim != 1 or not value.size or value.dtype.kind not in "fiu":
            raise ValueError(f"{key} 必须是非空一维实数波形。")
        if not np.isfinite(value).all():
            raise ValueError(f"{key} 包含 NaN 或 Inf。")
        if expected is not None and value.shape != expected:
            raise ValueError("五条波形长度不一致。")
        expected = value.shape
    if not np.allclose(signals["residual"], signals["disturbance"] - signals["anti_noise"],
                       rtol=1e-12, atol=1e-12):
        raise ValueError("残差不满足 e = d - anti_noise。")


# 用全零 FIR 启动并连续回放；prior_filter 仅提供启动 FIR 的形状，预测器另行保留模型先验。
def replay_stream(waveform, predict_filter, prior_filter, primary_path, secondary_path,
                  block_samples=128):
    from anc.streaming_controller import StreamingController

    if block_samples <= 0:
        raise ValueError("block_samples 必须为正整数。")
    waveform = np.asarray(waveform, dtype=np.float64)
    if waveform.ndim != 1 or not waveform.size or not np.isfinite(waveform).all():
        raise ValueError("输入必须为非空、有限的一维波形。")
    signals = {key: np.empty_like(waveform) for key in SIGNAL_KEYS}
    signals["reference"][:] = waveform
    # 与 GFANC 一致：首秒不输出控制声，但照常积累参考及环境路径历史。
    startup_filter = np.zeros_like(prior_filter, dtype=np.float64)
    with StreamingController(predict_filter, startup_filter, primary_path=primary_path,
                             secondary_path=secondary_path, realtime=False) as controller:
        for start in range(0, waveform.size, block_samples):
            stop = min(start + block_samples, waveform.size)
            outcome = controller.process_block(waveform[start:stop])
            for key in SIGNAL_KEYS[1:]:
                signals[key][start:stop] = outcome[key]
        if controller.samples_processed != waveform.size or controller.skipped_frames:
            raise RuntimeError("流式回放采样数或预测帧数异常。")
    validate_signals(signals)
    return signals


# 校验模型与先验库并读取 WAV，复用项目现有推理入口，不引入新的输入归一化。
def infer_from_wav(args):
    from experiments.evaluate_real_noise import load_model_bundle, load_real_noise, make_filter_predictor
    from utils import sha256

    checkpoint_path = args.checkpoint.expanduser().resolve()
    bank_path = args.bank.expanduser().resolve()
    wav_path = args.wav.expanduser().resolve()
    model, bank, checkpoint, index, device = load_model_bundle(
        checkpoint_path, bank_path, args.environment_id, args.device,
        allow_bank_change=args.cross_path,
    )
    waveform, audio_info = load_real_noise(wav_path, allow_resample=not args.no_resample)
    # P、S 和先验始终取自当前 bank 的同一个环境条目，不从 checkpoint 配置恢复旧路径。
    prior = bank["prior_filters"][index]
    primary_path = bank["primary_paths"][index].double().numpy()
    secondary_path = bank["secondary_paths"][index].double().numpy()
    # 仅将实际启动控制 FIR 置零；网络条件输入使用所选环境的 Wiener 先验（path2 时为 W2）。
    predictor = make_filter_predictor(model, prior)
    print(f"连续回放：{waveform.size / SAMPLE_RATE:.6f} s；device={device}；"
          f"environment={args.environment_id}；首秒使用全零 FIR，模型条件仍为 Wiener 先验。", flush=True)
    signals = replay_stream(
        waveform, predictor, prior.double().numpy(),
        primary_path, secondary_path, args.block_samples,
    )
    provenance = {
        "checkpoint": str(checkpoint_path), "checkpoint_sha256": sha256(checkpoint_path),
        "checkpoint_epoch": int(checkpoint["epoch"]),
        "checkpoint_bank_sha256": checkpoint.get("bank_sha256"),
        "bank": str(bank_path), "bank_sha256": sha256(bank_path),
        "cross_path": args.cross_path, "weights_frozen": True,
        "bank_environment_ids": list(bank["environment_ids"]), "environment_index": index,
        "path_provenance": bank.get("diagnostics", {}).get(args.environment_id, {}).get("path_provenance", {}),
        "wav": str(wav_path), "wav_sha256": sha256(wav_path),
        "environment_id": args.environment_id, "device": str(device), "audio": audio_info,
        "filter_length": int(prior.numel()), "input_block_samples": args.block_samples,
        "primary_length": int(primary_path.size), "secondary_length": int(secondary_path.size),
        "protocol": "streaming_previous_frame", "realtime": False,
        "hardware_inference_latency_included": False,
        "startup_filter": "zero FIR", "states_reset_at_second_boundaries": False,
        "sample_rate": SAMPLE_RATE, "frame_samples": SAMPLE_RATE,
        "complete_frames": int(waveform.size // SAMPLE_RATE),
        "retained_tail_samples": int(waveform.size % SAMPLE_RATE), "dropped_samples": 0,
        "switch_rule": "完成第 k 秒的推理后，从第 k*16000 个采样点（零基）起使用新 FIR。",
        "switch_samples_with_following_audio": list(range(SAMPLE_RATE, waveform.size, SAMPLE_RATE)),
        "model_condition": "每次预测均以固定环境 Wiener 先验为条件。",
    }
    return signals, provenance


# 从此前保存的安全 NPZ 中恢复全部波形和来源记录，重新绘图时无需模型或 GPU。
def load_saved_signals(path):
    with np.load(path.expanduser().resolve(), allow_pickle=False) as archive:
        if int(archive["format_version"].item()) != 1:
            raise ValueError("不支持的波形存档版本。")
        if int(archive["sample_rate"].item()) != SAMPLE_RATE:
            raise ValueError("波形存档必须为 16 kHz。")
        signals = {key: np.array(archive[key], dtype=np.float64) for key in SIGNAL_KEYS}
        provenance = json.loads(str(archive["provenance_json"].item()))
    validate_signals(signals)
    if not isinstance(provenance, dict):
        raise ValueError("波形来源记录必须是 JSON 对象。")
    return signals, provenance


# 根据选定时间窗口确定显示样本；只影响图片和窗口指标，不截断仿真历史。
def display_slice(sample_count, xlim):
    if xlim is None:
        return slice(0, sample_count)
    start = max(0, math.ceil(xlim[0] * SAMPLE_RATE))
    stop = min(sample_count, math.floor(xlim[1] * SAMPLE_RATE) + 1)
    if start >= stop:
        raise ValueError("--xlim 与实际录音没有采样点交集。")
    return slice(start, stop)


# 以原始能量比计算 NR；首秒、完整录音和显示窗口分别统计，防止混淆评分范围。
def energy_metrics(signals, window):
    d = signals["disturbance"][window]
    e = signals["residual"][window]
    if not d.size:
        return None
    d_energy = float(np.dot(d, d))
    e_energy = float(np.dot(e, e))
    if not math.isfinite(d_energy) or not math.isfinite(e_energy):
        raise ValueError("波形能量溢出，不能计算可信的 NR。")
    floor = 1e-30
    nr = 10.0 * (math.log10(max(d_energy, floor)) - math.log10(max(e_energy, floor)))
    return {"samples": int(d.size), "disturbance_energy": d_energy, "residual_energy": e_energy,
            "nr_db": nr, "nmse_db": -nr, "energy_floor": floor,
            "energy_floor_applied": d_energy <= floor or e_energy <= floor}


# 创建本文件夹下唯一的运行目录；时间戳避免重复绘图时覆盖已有图片和原始数据。
def create_run_dir():
    run_dir = SCRIPT_DIR / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    if not run_dir.resolve().is_relative_to(SCRIPT_DIR):
        raise ValueError("输出目录必须位于 waveform_plot 文件夹内。")
    run_dir.mkdir(parents=True, exist_ok=False)
    return run_dir


# 配置无界面的 Matplotlib；缓存也留在本文件夹中，适用于没有显示器的服务器。
def load_plot_backend():
    cache_dir = SCRIPT_DIR / ".matplotlib"
    if not cache_dir.resolve().is_relative_to(SCRIPT_DIR):
        raise ValueError("Matplotlib 缓存目录必须位于 waveform_plot 文件夹内。")
    os.environ["MPLCONFIGDIR"] = str(cache_dir)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return matplotlib, plt


# 生成从零的整数倍开始的固定刻度，拒绝过密刻度以避免图形无法阅读。
def fixed_ticks(limits, step):
    first = math.ceil(limits[0] / step - 1e-10)
    last = math.floor(limits[1] / step + 1e-10)
    if last - first + 1 > 100:
        raise ValueError("刻度超过 100 个，请增大刻度间隔。")
    return np.arange(first, last + 1, dtype=np.float64) * step


# 按 GFANC 默认画布、边距、字体和线条绘图；保留全部窗口样本，不做独立归一化。
def draw_waveform(signals, args, run_dir):
    mpl, plt = load_plot_backend()
    n = signals["reference"].size
    window = display_slice(n, args.xlim)
    time = np.arange(window.start, window.stop, dtype=np.float64) / SAMPLE_RATE
    d = signals["disturbance"][window]
    e = signals["residual"][window]
    warnings = []
    # 使用局部默认风格隔离服务器自定义 rcParams；不使用 tight 裁边，保持固定尺寸。
    with plt.style.context("default"), mpl.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"], "font.size": 10,
        "axes.titlesize": 12, "axes.labelsize": 10,
        "xtick.labelsize": 10, "ytick.labelsize": 10, "legend.fontsize": 10,
        "figure.figsize": (6.4, 4.8), "figure.dpi": 100,
        "figure.autolayout": False, "figure.constrained_layout.use": False,
        "pdf.fonttype": 42, "svg.fonttype": "none", "text.usetex": False,
        "savefig.bbox": None, "path.simplify": False,
    }):
        fig, ax = plt.subplots(figsize=(6.4, 4.8), dpi=100)
        try:
            fig.subplots_adjust(left=0.125, right=0.9, bottom=0.11, top=0.88)
            ax.plot(time, d, color="blue", linewidth=1.5, label="ANC off")
            ax.plot(time, e, color="orange", linewidth=1.5, label="ANC on")
            ax.set_title(args.title)
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Magnitude")
            ax.grid(True)
            ax.legend(loc="upper right")
            if args.xlim is not None:
                ax.set_xlim(args.xlim)
            if args.ylim is not None:
                ax.set_ylim(args.ylim)
            xlimits, ylimits = ax.get_xlim(), ax.get_ylim()
            if args.xtick_step is not None:
                ax.set_xticks(fixed_ticks(xlimits, args.xtick_step))
                ax.set_xlim(xlimits)
            if args.ytick_step is not None:
                ax.set_yticks(fixed_ticks(ylimits, args.ytick_step))
                ax.set_ylim(ylimits)
            clipped = {key: int(np.count_nonzero((value < ylimits[0]) | (value > ylimits[1])))
                       for key, value in (("disturbance", d), ("residual", e))}
            if any(clipped.values()):
                warnings.append(f"固定纵轴范围遮住了波形采样点：{clipped}；完整幅度已保存在 signals.npz。")
            if window.start != 0 or window.stop != n:
                warnings.append(f"图片仅显示 {window.stop - window.start}/{n} 个样本；仿真和波形存档仍包含整段录音。")
            fig.savefig(run_dir / "waveform.png", dpi=args.dpi, bbox_inches=None)
            fig.savefig(run_dir / "waveform.pdf", bbox_inches=None)
            fig.savefig(run_dir / "waveform.svg", bbox_inches=None)
            result = {
                "title": args.title, "xlabel": "Time (seconds)", "ylabel": "Magnitude",
                "figure_inches": [6.4, 4.8], "png_dpi": args.dpi,
                "png_pixels": [int(6.4 * args.dpi), int(4.8 * args.dpi)],
                "xlim": list(ax.get_xlim()), "ylim": list(ax.get_ylim()),
                "xticks": ax.get_xticks().tolist(), "yticks": ax.get_yticks().tolist(),
                "display_start_sample": window.start, "display_stop_sample_exclusive": window.stop,
                "display_samples": int(d.size), "hidden_by_ylim": clipped,
                "independent_amplitude_normalization": False, "downsampled": False,
                "warnings": warnings, "matplotlib_version": mpl.__version__,
            }
        finally:
            plt.close(fig)
    for message in warnings:
        print(f"提示：{message}", flush=True)
    return result


# 统一运行推理或波形重绘，保存图片、完整波形、参数和可追溯的评价结果。
def main(argv=None):
    args = parse_args(argv)
    # 提前检查绘图库，避免完成耗时推理后才发现缺少 Matplotlib。
    load_plot_backend()
    if args.from_npz is None:
        signals, provenance = infer_from_wav(args)
    else:
        signals, provenance = load_saved_signals(args.from_npz)
        print(f"重绘保留原仿真启动方式：{provenance.get('startup_filter', '未记录')}。"
              "修改启动方式需通过 --wav 重新运行推理。", flush=True)
    n = signals["reference"].size
    window = display_slice(n, args.xlim)
    metrics = {
        "formula": "NR = 10*log10(sum(d^2)/sum(e^2)); NMSE = -NR",
        "full_recording": energy_metrics(signals, slice(0, n)),
        "startup_first_second": energy_metrics(signals, slice(0, min(SAMPLE_RATE, n))),
        "after_first_second": energy_metrics(signals, slice(SAMPLE_RATE, n)),
        "display_window": energy_metrics(signals, window),
    }
    run_dir = create_run_dir()
    # 先保存数值数据；即使渲染失败，也能使用 --from-npz 再次出图。
    np.savez_compressed(run_dir / "signals.npz", format_version=np.array(1),
                        sample_rate=np.array(SAMPLE_RATE),
                        provenance_json=np.array(json.dumps(provenance, ensure_ascii=False, allow_nan=False)),
                        **signals)
    report = {
        "status": "signals_saved", "created_at": datetime.now().astimezone().isoformat(),
        "provenance": provenance, "samples": int(n), "duration_seconds": n / SAMPLE_RATE,
        "metrics": metrics, "numpy_version": np.__version__, "python_version": sys.version,
        "script_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
        "arguments": {key: str(value) if isinstance(value, Path) else value
                      for key, value in vars(args).items()},
    }
    report_path = run_dir / "run.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    report["figure"] = draw_waveform(signals, args, run_dir)
    report["status"] = "complete"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"全段 NR：{metrics['full_recording']['nr_db']:.6f} dB", flush=True)
    if metrics["after_first_second"] is not None:
        print(f"首秒之后 NR：{metrics['after_first_second']['nr_db']:.6f} dB", flush=True)
    print(f"图片、完整波形和运行记录：{run_dir}", flush=True)


if __name__ == "__main__":
    main()
