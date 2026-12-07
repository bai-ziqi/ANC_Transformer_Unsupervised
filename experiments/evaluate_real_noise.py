"""用真实噪声 WAV 和训练环境仿真逐秒 ANC 降噪性能。

本脚本同时执行两种口径：
1. offline_same_frame：当前一秒生成滤波器并处理当前一秒，每帧状态清零。
2. streaming_previous_frame：连续处理整段音频，当前一秒生成的新滤波器从下一秒生效。

逐秒 NMSE 严格采用 10*log10(sum(e^2)/sum(d^2))；
逐秒 NR 定义为 -NMSE，即 10*log10(sum(d^2)/sum(e^2))。

真实录音不是 16 kHz 时，默认仿照项目参考脚本使用 torchaudio 重采样。
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path
from typing import Callable, Sequence

import numpy as np
import soundfile as sf
import torch
from scipy.signal import resample_poly

TORCHAUDIO_IMPORT_ERROR = None
try:
    import torchaudio
    import torchaudio.transforms as T
except (ImportError, OSError) as exc:
    torchaudio = None
    T = None
    TORCHAUDIO_IMPORT_ERROR = str(exc)

from anc.anc_simulator import causal_numpy, simulate_numpy
from anc.streaming_controller import StreamingController
from models.anc_transformer import ANCTransformer
from utils import device_for, dump_json, load_torch, sha256


FRAME_SAMPLES = 16_000
SAMPLE_RATE = 16_000
# 解析 checkpoint、先验库、真实录音、环境编号、输出目录及运行设备。
def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, help="训练得到的最佳 format-6/7 checkpoint。")
    parser.add_argument("--bank", required=True, help="与该 checkpoint 匹配的 format-3 环境先验库。")
    parser.add_argument(
        "--wav",
        required=True,
        help="用于评测的单声道真实噪声 WAV；非 16 kHz 时默认用 torchaudio 重采样。",
    )
    parser.add_argument("--environment-id", default="path_1", help="先验库中的声学环境编号。")
    parser.add_argument(
        "--cross-path",
        action="store_true",
        help="允许使用与 checkpoint 不同 bank 的未见环境，模型权重保持冻结。",
    )
    parser.add_argument(
        "--output-dir",
        default="results/real_noise_evaluation",
        help="逐秒 CSV、汇总 CSV 和汇总 JSON 的输出目录。",
    )
    parser.add_argument("--device", default="auto", help="PyTorch 设备，例如 auto、cpu 或 cuda。")
    parser.add_argument(
        "--no-resample",
        action="store_true",
        help="禁止自动重采样；录音不是 16 kHz 时直接报错。",
    )
    parser.add_argument(
        "--power-floor",
        type=float,
        default=1e-30,
        help="能量比为 0 时使用的数值下限；默认 1e-30。",
    )
    args = parser.parse_args()
    if not math.isfinite(args.power_floor) or args.power_floor <= 0:
        parser.error("--power-floor 必须是有限正数。")
    return args


# 加载并严格核对 checkpoint、环境先验库和模型权重，返回可直接推理的模型。
def load_model_bundle(
    checkpoint_file: str | Path,
    bank_file: str | Path,
    environment_id: str,
    device_name: str,
    *,
    allow_bank_change: bool = False,
) -> tuple[ANCTransformer, dict, dict, int, torch.device]:
    checkpoint_path = Path(checkpoint_file).expanduser().resolve()
    bank_path = Path(bank_file).expanduser().resolve()
    if not checkpoint_path.is_file():
        raise FileNotFoundError(f"checkpoint 不存在：{checkpoint_path}")
    if not bank_path.is_file():
        raise FileNotFoundError(f"环境先验库不存在：{bank_path}")

    checkpoint = load_torch(checkpoint_path)
    bank = load_torch(bank_path)
    # 声学训练与系数监督使用相同推理网络，真噪声评估均不需要教师标签。
    if checkpoint.get("format_version") not in (6, 7):
        raise ValueError("本脚本要求 format-6 声学训练或 format-7 系数监督 checkpoint。")
    if checkpoint.get("frame_samples") != FRAME_SAMPLES:
        raise ValueError(
            f"checkpoint 必须在 {FRAME_SAMPLES} 点帧上训练；"
            f"实际记录为 {checkpoint.get('frame_samples')!r}。"
        )
    checkpoint_bank_sha256 = checkpoint.get("bank_sha256")
    evaluation_bank_sha256 = sha256(bank_path)
    if not allow_bank_change and checkpoint_bank_sha256 != evaluation_bank_sha256:
        raise ValueError("环境先验库的 SHA-256 与 checkpoint 不一致，不能混用。")
    if bank.get("format_version") != 3:
        raise ValueError("本脚本要求 format-3 环境先验库。")
    if bank.get("sample_rate") != SAMPLE_RATE:
        raise ValueError(f"环境先验库采样率必须为 {SAMPLE_RATE} Hz。")

    environment_ids = list(bank.get("environment_ids", []))
    if environment_id not in environment_ids:
        raise ValueError(
            f"环境 {environment_id!r} 不在先验库中；可选值：{environment_ids}"
        )
    environment_index = environment_ids.index(environment_id)
    cfg = checkpoint["config"]
    if cfg.get("sample_rate") != SAMPLE_RATE:
        raise ValueError("checkpoint 配置不是 16 kHz SFANC 模型。")
    for key in ("filter_length", "primary_length", "secondary_length"):
        if bank.get(key) != cfg.get(key):
            raise ValueError(f"环境先验库与 checkpoint 的 {key} 不一致。")

    if allow_bank_change:
        protocol = cfg.get("protocol", {})
        checkpoint_environments = set(protocol.get("train_environments", []))
        checkpoint_environments.update(protocol.get("validation_environments", []))
        checkpoint_environments.update(protocol.get("test_environments", []))
        if not checkpoint_environments:
            raise ValueError("跨路径真噪声评估要求 checkpoint 记录训练或验证环境。")
        if environment_id in checkpoint_environments:
            raise ValueError(
                f"环境 {environment_id!r} 已出现在 checkpoint 训练、验证或测试协议中，"
                "不能作为跨路径真噪声环境。"
            )

    state = checkpoint["model_state"]
    input_mode = cfg["features"].get("input_mode", "log_spectrum")
    if input_mode == "log_spectrum":
        required = ("encoder.feature_mean", "encoder.feature_std")
        if any(name not in state for name in required):
            raise ValueError("对数频谱 checkpoint 缺少编码器归一化统计量。")
        bank["normalizer"] = {
            "mean": state["encoder.feature_mean"],
            "std": state["encoder.feature_std"],
        }
    else:
        bank["normalizer"] = None

    device = device_for(device_name)
    model = ANCTransformer(cfg, bank)
    model.load_state_dict(state, strict=True)
    model.to(device).eval()
    return model, bank, checkpoint, environment_index, device


# 按参考脚本的 TorchAudio 逻辑，将 [声道,采样点] 波形重采样到指定采样率。
def resample_wav_torchaudio(
    waveform: torch.Tensor,
    sample_rate: int,
    resample_rate: int,
) -> torch.Tensor:
    resampler = T.Resample(sample_rate, resample_rate, dtype=waveform.dtype)
    return resampler(waveform)


# 使用 SciPy 多相 FIR 抗混叠重采样，作为未安装 TorchAudio 时的等价后备逻辑。
def resample_wav_scipy(
    waveform: np.ndarray,
    sample_rate: int,
    resample_rate: int,
) -> np.ndarray:
    divisor = math.gcd(sample_rate, resample_rate)
    up = resample_rate // divisor
    down = sample_rate // divisor
    return resample_poly(
        waveform,
        up=up,
        down=down,
        window=("kaiser", 5.0),
        padtype="constant",
    ).astype(np.float64, copy=False)


# 读取单声道真实录音；非 16 kHz 时自动抗混叠重采样并保留转换元数据。
def load_real_noise(
    wav_file: str | Path,
    *,
    allow_resample: bool = True,
) -> tuple[np.ndarray, dict[str, object]]:
    wav_path = Path(wav_file).expanduser().resolve()
    if not wav_path.is_file():
        raise FileNotFoundError(f"真实噪声 WAV 不存在：{wav_path}")
    value, sample_rate = sf.read(wav_path, dtype="float64", always_2d=True)
    if value.shape[1] != 1:
        raise ValueError(f"需要单声道 WAV；实际为 {value.shape[1]} 声道。")
    original_rate = int(sample_rate)
    if original_rate != SAMPLE_RATE and not allow_resample:
        raise ValueError(
            f"需要 {SAMPLE_RATE} Hz WAV；实际为 {sample_rate} Hz。"
            "已使用 --no-resample，因此不会自动转换。"
        )
    waveform = np.ascontiguousarray(value[:, 0])
    if not waveform.size:
        raise ValueError("真实噪声 WAV 不包含采样点。")
    if not np.isfinite(waveform).all():
        raise ValueError("真实噪声 WAV 包含 NaN 或 Inf。")
    original_samples = int(waveform.size)
    resampled = original_rate != SAMPLE_RATE
    resampling_backend = "none"
    if resampled:
        if torchaudio is not None:
            waveform_tensor = torch.from_numpy(waveform).to(dtype=torch.float32).unsqueeze(0)
            waveform_tensor = resample_wav_torchaudio(waveform_tensor, original_rate, SAMPLE_RATE)
            waveform = waveform_tensor.squeeze(0).cpu().numpy().astype(np.float64, copy=False)
            resampling_backend = "torchaudio"
        else:
            waveform = resample_wav_scipy(waveform, original_rate, SAMPLE_RATE)
            resampling_backend = "scipy"
            print(
                "TorchAudio 不可用，降采样使用 scipy.signal.resample_poly 多相抗混叠实现。",
                flush=True,
            )
        waveform = np.ascontiguousarray(waveform, dtype=np.float64)
        if not waveform.size or not np.isfinite(waveform).all():
            raise ValueError("重采样后的真实噪声无效。")
    audio_info: dict[str, object] = {
        "original_sample_rate": original_rate,
        "processed_sample_rate": SAMPLE_RATE,
        "original_samples": original_samples,
        "processed_samples": int(waveform.size),
        "original_duration_s": original_samples / original_rate,
        "processed_duration_s": waveform.size / SAMPLE_RATE,
        "resampled": resampled,
        "resampling_backend": resampling_backend,
        "resampling_method": (
            "torchaudio.transforms.Resample"
            if resampling_backend == "torchaudio"
            else "scipy.signal.resample_poly" if resampled else "none"
        ),
        "resampling_dtype": "torch.float32" if resampling_backend == "torchaudio" else "numpy.float64",
        "torch_version": str(torch.__version__),
        "torchaudio_version": str(torchaudio.__version__) if torchaudio is not None else "not_installed",
        "torchaudio_import_error": TORCHAUDIO_IMPORT_ERROR,
    }
    return waveform, audio_info


# 将录音切分成互不重叠的完整一秒帧，并返回丢弃的尾部采样点数。
def split_complete_seconds(waveform: np.ndarray) -> tuple[list[np.ndarray], int]:
    if waveform.ndim != 1 or waveform.size < FRAME_SAMPLES:
        raise ValueError(f"录音至少需要 {FRAME_SAMPLES} 个采样点才能评测完整一秒。")
    frame_count = waveform.size // FRAME_SAMPLES
    usable_samples = frame_count * FRAME_SAMPLES
    frames = [waveform[index * FRAME_SAMPLES:(index + 1) * FRAME_SAMPLES] for index in range(frame_count)]
    return frames, int(waveform.size - usable_samples)


# 构造单帧滤波器预测函数，复用已加载模型并避免保存梯度。
def make_filter_predictor(
    model: ANCTransformer,
    prior_filter: torch.Tensor,
) -> Callable[[np.ndarray], np.ndarray]:
    parameter = next(model.parameters())
    model_prior = prior_filter.to(device=parameter.device, dtype=parameter.dtype)

    # 将 NumPy 单帧波形送入模型，并返回 CPU 上的 float64 一维 FIR 系数。
    def predict_filter(frame: np.ndarray) -> np.ndarray:
        if frame.shape != (FRAME_SAMPLES,):
            raise ValueError(f"模型输入帧必须为 [{FRAME_SAMPLES}]，实际为 {frame.shape}。")
        observation = torch.from_numpy(np.ascontiguousarray(frame)).to(
            device=parameter.device, dtype=parameter.dtype
        ).unsqueeze(0)
        with torch.inference_mode():
            predicted = model(observation, prior_filter=model_prior)["filter"]
        return predicted[0].detach().cpu().double().numpy()

    return predict_filter


# 按图片公式计算一帧的 NMSE、NR、残余 MSE 和控制峰值等数值。
def calculate_window_metrics(
    disturbance: np.ndarray,
    residual: np.ndarray,
    control: np.ndarray,
    power_floor: float,
) -> dict[str, float | int | bool]:
    vectors = (disturbance, residual, control)
    if any(value.ndim != 1 for value in vectors):
        raise ValueError("disturbance、residual 和 control 必须是一维数组。")
    if not disturbance.size or not (disturbance.shape == residual.shape == control.shape):
        raise ValueError("原始扰动、残余和控制信号必须等长且非空。")
    if any(not np.isfinite(value).all() for value in vectors):
        raise ValueError("评测信号包含 NaN 或 Inf。")

    original_energy = float(np.sum(np.square(disturbance, dtype=np.float64)))
    residual_energy = float(np.sum(np.square(residual, dtype=np.float64)))
    safe_original = max(original_energy, power_floor)
    safe_residual = max(residual_energy, power_floor)
    nmse_db = 10.0 * math.log10(safe_residual / safe_original)
    nr_db = -nmse_db
    samples = int(disturbance.size)
    return {
        "scored_samples": samples,
        "original_energy": original_energy,
        "residual_energy": residual_energy,
        "original_mean_power": original_energy / samples,
        "residual_mean_power": residual_energy / samples,
        "nmse_db": float(nmse_db),
        "nr_db": float(nr_db),
        "residual_mse": residual_energy / samples,
        "control_peak_abs": float(np.max(np.abs(control))),
        "power_floor_applied": bool(original_energy <= power_floor or residual_energy <= power_floor),
    }


# 组织一条逐秒 CSV 记录，统一离线与流式两种口径的字段名称。
def make_result_row(
    protocol: str,
    second_index: int,
    filter_frame_index: int | None,
    filter_source: str,
    disturbance: np.ndarray,
    residual: np.ndarray,
    control: np.ndarray,
    prior_filter: np.ndarray,
    predicted_filter: np.ndarray | None,
    power_floor: float,
) -> dict[str, object]:
    metrics = calculate_window_metrics(disturbance, residual, control, power_floor)
    relative_change = None
    if predicted_filter is not None:
        prior_norm = max(float(np.linalg.norm(prior_filter)), 1e-12)
        relative_change = float(np.linalg.norm(predicted_filter - prior_filter) / prior_norm)
    return {
        "protocol": protocol,
        "second_index": int(second_index),
        "start_time_s": float(second_index),
        "end_time_s": float(second_index + 1),
        "filter_frame_index": "" if filter_frame_index is None else int(filter_frame_index),
        "filter_source": filter_source,
        "relative_prior_change_l2": "" if relative_change is None else relative_change,
        **metrics,
    }


# 逐秒打印结果，便于在服务器终端直接观察降噪变化。
def print_result_row(row: dict[str, object]) -> None:
    print(
        f"{row['protocol']} second={int(row['second_index']):04d} "
        f"time={float(row['start_time_s']):.3f}-{float(row['end_time_s']):.3f}s "
        f"NMSE={float(row['nmse_db']):.6f} dB "
        f"NR={float(row['nr_db']):.6f} dB "
        f"filter={row['filter_source']}",
        flush=True,
    )


# 执行离线同帧口径：当前秒生成滤波器并处理当前秒，每帧从零状态开始。
def evaluate_offline_same_frame(
    frames: Sequence[np.ndarray],
    predict_filter: Callable[[np.ndarray], np.ndarray],
    prior_filter: np.ndarray,
    primary_path: np.ndarray,
    secondary_path: np.ndarray,
    power_floor: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    for second_index, frame in enumerate(frames):
        coefficients = predict_filter(frame)
        disturbance = causal_numpy(frame, primary_path)
        outcome = simulate_numpy(frame, disturbance, coefficients, secondary_path, context=0)
        row = make_result_row(
            protocol="offline_same_frame",
            second_index=second_index,
            filter_frame_index=second_index,
            filter_source="same_frame",
            disturbance=disturbance,
            residual=outcome["residual"],
            control=outcome["control"],
            prior_filter=prior_filter,
            predicted_filter=coefficients,
            power_floor=power_floor,
        )
        rows.append(row)
        print_result_row(row)
    return rows


# 执行连续流式口径：保留路径和滤波器历史，新滤波器从下一帧开始生效。
def evaluate_streaming_previous_frame(
    frames: Sequence[np.ndarray],
    predict_filter: Callable[[np.ndarray], np.ndarray],
    prior_filter: np.ndarray,
    primary_path: np.ndarray,
    secondary_path: np.ndarray,
    power_floor: float,
) -> list[dict[str, object]]:
    rows: list[dict[str, object]] = []
    controller = StreamingController(
        predict_filter,
        prior_filter,
        secondary_path=secondary_path,
        primary_path=primary_path,
        realtime=False,
    )
    try:
        for second_index, frame in enumerate(frames):
            outcome = controller.process_block(frame)
            row = make_result_row(
                protocol="streaming_previous_frame",
                second_index=second_index,
                filter_frame_index=None if second_index == 0 else second_index - 1,
                filter_source="initial_prior" if second_index == 0 else "previous_frame",
                disturbance=outcome["disturbance"],
                residual=outcome["residual"],
                control=outcome["control"],
                prior_filter=prior_filter,
                predicted_filter=None,
                power_floor=power_floor,
            )
            rows.append(row)
            print_result_row(row)
    finally:
        controller.close()
    return rows


# 将一个协议的全部逐秒记录汇总为平均值、全局能量比和边界诊断。
def summarize_protocol(
    rows: Sequence[dict[str, object]],
    power_floor: float,
) -> dict[str, object]:
    if not rows:
        raise ValueError("没有可分组的评测记录。")
    nr_values = np.asarray([float(row["nr_db"]) for row in rows], dtype=np.float64)
    nmse_values = np.asarray([float(row["nmse_db"]) for row in rows], dtype=np.float64)
    original_energy = sum(float(row["original_energy"]) for row in rows)
    residual_energy = sum(float(row["residual_energy"]) for row in rows)
    global_nmse_db = 10.0 * math.log10(
        max(residual_energy, power_floor) / max(original_energy, power_floor)
    )
    summary: dict[str, object] = {
        "protocol": str(rows[0]["protocol"]),
        "seconds": len(rows),
        "mean_nr_db": float(np.mean(nr_values)),
        "std_nr_db": float(np.std(nr_values)),
        "minimum_nr_db": float(np.min(nr_values)),
        "maximum_nr_db": float(np.max(nr_values)),
        "mean_nmse_db": float(np.mean(nmse_values)),
        "global_nmse_db": float(global_nmse_db),
        "global_nr_db": float(-global_nmse_db),
        "total_original_energy": original_energy,
        "total_residual_energy": residual_energy,
        "power_floor_frames": int(sum(bool(row["power_floor_applied"]) for row in rows)),
    }
    if len(rows) > 1:
        summary["mean_nr_db_after_first_second"] = float(np.mean(nr_values[1:]))
    else:
        summary["mean_nr_db_after_first_second"] = None
    return summary


# 将逐秒记录写入带 UTF-8 BOM 的 CSV，便于直接用表格软件打开。
def write_rows_csv(path: str | Path, rows: Sequence[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("没有可写出的逐秒记录。")
    destination = Path(path)
    destination.parent.mkdir(parents=True, exist_ok=True)
    fields = list(rows[0].keys())
    with destination.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# 写出两种协议的可比较汇总 CSV。
def write_summary_csv(path: str | Path, summaries: Sequence[dict[str, object]]) -> None:
    write_rows_csv(path, summaries)


# 组织命令行入口：验证输入、运行两种口径、写出逐秒和汇总结果。
def main() -> None:
    args = parse_args()
    checkpoint_path = Path(args.checkpoint).expanduser().resolve()
    bank_path = Path(args.bank).expanduser().resolve()
    wav_path = Path(args.wav).expanduser().resolve()
    output_dir = Path(args.output_dir).expanduser().resolve()

    model, bank, checkpoint, environment_index, device = load_model_bundle(
        checkpoint_path, bank_path, args.environment_id, args.device,
        allow_bank_change=args.cross_path,
    )
    waveform, audio_info = load_real_noise(wav_path, allow_resample=not args.no_resample)
    frames, dropped_tail_samples = split_complete_seconds(waveform)
    prior_filter = bank["prior_filters"][environment_index].double().numpy()
    primary_path = bank["primary_paths"][environment_index].double().numpy()
    secondary_path = bank["secondary_paths"][environment_index].double().numpy()
    predict_filter = make_filter_predictor(model, bank["prior_filters"][environment_index])

    print(
        f"Loaded checkpoint epoch={checkpoint['epoch']} device={device} "
        f"environment={args.environment_id} "
        f"sample_rate={audio_info['original_sample_rate']}->{audio_info['processed_sample_rate']} "
        f"frames={len(frames)} "
        f"dropped_tail_samples={dropped_tail_samples}",
        flush=True,
    )

    offline_rows = evaluate_offline_same_frame(
        frames, predict_filter, prior_filter, primary_path, secondary_path, args.power_floor
    )
    streaming_rows = evaluate_streaming_previous_frame(
        frames, predict_filter, prior_filter, primary_path, secondary_path, args.power_floor
    )
    summaries = [
        summarize_protocol(offline_rows, args.power_floor),
        summarize_protocol(streaming_rows, args.power_floor),
    ]

    output_dir.mkdir(parents=True, exist_ok=True)
    offline_csv = output_dir / "offline_same_frame_per_second.csv"
    streaming_csv = output_dir / "streaming_previous_frame_per_second.csv"
    summary_csv = output_dir / "real_noise_summary.csv"
    summary_json = output_dir / "real_noise_summary.json"
    write_rows_csv(offline_csv, offline_rows)
    write_rows_csv(streaming_csv, streaming_rows)
    write_summary_csv(summary_csv, summaries)
    dump_json(
        summary_json,
        {
            "formula": {
                "nmse_db": "10*log10(sum(e^2)/sum(d^2))",
                "nr_db": "-nmse_db = 10*log10(sum(d^2)/sum(e^2))",
            },
            "checkpoint": str(checkpoint_path),
            "checkpoint_sha256": sha256(checkpoint_path),
            "checkpoint_epoch": int(checkpoint["epoch"]),
            "bank": str(bank_path),
            "bank_sha256": sha256(bank_path),
            "checkpoint_bank_sha256": checkpoint.get("bank_sha256"),
            "cross_path": bool(args.cross_path),
            "bank_environment_ids": list(bank.get("environment_ids", [])),
            "environment_id": str(args.environment_id),
            "wav": str(wav_path),
            "wav_sha256": sha256(wav_path),
            "audio": audio_info,
            "total_samples": int(waveform.size),
            "usable_samples": int(len(frames) * FRAME_SAMPLES),
            "dropped_tail_samples": dropped_tail_samples,
            "frame_samples": FRAME_SAMPLES,
            "power_floor": args.power_floor,
            "offline_protocol": (
                "当前一秒生成滤波器并处理当前一秒；每帧控制与声学路径状态清零。"
            ),
            "streaming_protocol": (
                "整段录音连续处理；首秒使用环境先验，当前秒生成的新滤波器从下一秒生效；"
                "路径与滤波器历史跨秒保留。"
            ),
            "summaries": summaries,
        },
    )

    print("\nSummary", flush=True)
    for summary in summaries:
        print(
            f"{summary['protocol']}: mean_NR={summary['mean_nr_db']:.6f} dB; "
            f"global_NR={summary['global_nr_db']:.6f} dB; "
            f"mean_NR_after_first={summary['mean_nr_db_after_first_second']}",
            flush=True,
        )
    print(f"Outputs: {output_dir}", flush=True)


if __name__ == "__main__":
    main()
