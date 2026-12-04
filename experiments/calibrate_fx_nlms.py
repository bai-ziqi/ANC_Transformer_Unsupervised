"""在训练集子集上标定 FxNLMS 的步长、正则项和最大重复次数。"""
from __future__ import annotations

import argparse
import csv
import itertools
import math
import multiprocessing as mp
import traceback
from datetime import datetime
from pathlib import Path

import numpy as np

from anc.fx_nlms import NUMBA_AVAILABLE, run_fx_nlms
from data.fx_nlms_config import (
    DEFAULT_FX_NLMS_CONFIG,
    load_fx_nlms_configuration,
    make_fx_nlms_parameters,
)
from data.fx_nlms_labels import load_labeling_bundle, records_for_split
from data.sfanc import load_noise
from utils import dump_json


_CALIBRATION_CFG = None
_CALIBRATION_ENVIRONMENTS = None
_CALIBRATION_PARAMETERS = None


# 初始化标定工作进程，使每条噪声只读取一次后即可运行全部候选参数。
def _initialize_calibration_worker(cfg, environments, parameters) -> None:
    global _CALIBRATION_CFG, _CALIBRATION_ENVIRONMENTS, _CALIBRATION_PARAMETERS
    _CALIBRATION_CFG = cfg
    _CALIBRATION_ENVIRONMENTS = environments
    _CALIBRATION_PARAMETERS = parameters


# 在单条噪声上运行全部候选参数，并返回逐候选结果。
def _calibration_task(task: tuple[int, dict]) -> list[dict[str, object]]:
    index, record = task
    rows = []
    try:
        reference = load_noise(record, _CALIBRATION_CFG)
        environment = _CALIBRATION_ENVIRONMENTS[record["environment_id"]]
        for candidate_index, (candidate, parameters) in enumerate(_CALIBRATION_PARAMETERS):
            try:
                result = run_fx_nlms(
                    reference,
                    environment["primary"],
                    environment["secondary"],
                    parameters,
                    initial_filter=np.zeros(parameters.filter_length, dtype=np.float64),
                )
                rows.append({
                    "record_index": index,
                    "record_id": record["record_id"],
                    "sample_id": record["sample_id"],
                    "environment_id": record["environment_id"],
                    "candidate_index": candidate_index,
                    **candidate,
                    **result.scalar_metadata(),
                })
            except Exception as exc:
                rows.append({
                    "record_index": index,
                    "record_id": record["record_id"],
                    "sample_id": record["sample_id"],
                    "environment_id": record["environment_id"],
                    "candidate_index": candidate_index,
                    **candidate,
                    "converged": False,
                    "failure_reason": f"{type(exc).__name__}: {exc}",
                    "actual_repeats": 0,
                    "coefficient_delta": math.nan,
                    "final_period_mse": math.nan,
                    "initial_period_mse": math.nan,
                    "control_peak_abs": math.nan,
                    "original_clip_residual_mse": math.nan,
                    "original_clip_disturbance_mse": math.nan,
                    "relative_residual_mse": math.nan,
                })
    except Exception as exc:
        message = f"{type(exc).__name__}: {exc}\n{traceback.format_exc(limit=3)}"
        for candidate_index, (candidate, _) in enumerate(_CALIBRATION_PARAMETERS):
            rows.append({
                "record_index": index,
                "record_id": record.get("record_id", ""),
                "sample_id": record.get("sample_id", ""),
                "environment_id": record.get("environment_id", ""),
                "candidate_index": candidate_index,
                **candidate,
                "converged": False,
                "failure_reason": message,
                "actual_repeats": 0,
                "coefficient_delta": math.nan,
                "final_period_mse": math.nan,
                "initial_period_mse": math.nan,
                "control_peak_abs": math.nan,
                "original_clip_residual_mse": math.nan,
                "original_clip_disturbance_mse": math.nan,
                "relative_residual_mse": math.nan,
            })
    return rows


# 按候选参数聚合收敛成功率、重复次数和归一化残差。
def _summarize_candidates(rows: list[dict[str, object]]) -> list[dict[str, object]]:
    groups: dict[int, list[dict[str, object]]] = {}
    for row in rows:
        groups.setdefault(int(row["candidate_index"]), []).append(row)
    summaries = []
    for candidate_index, values in sorted(groups.items()):
        converged = np.asarray([bool(value["converged"]) for value in values])
        repeats = np.asarray(
            [float(value["actual_repeats"]) for value in values if bool(value["converged"])],
            dtype=np.float64,
        )
        residuals = np.asarray(
            [float(value["relative_residual_mse"]) for value in values if bool(value["converged"])],
            dtype=np.float64,
        )
        first = values[0]
        summaries.append({
            "candidate_index": candidate_index,
            "mu": float(first["mu"]),
            "delta_value": float(first["delta_value"]),
            "max_repeats": int(first["max_repeats"]),
            "samples": len(values),
            "converged": int(np.count_nonzero(converged)),
            "convergence_rate": float(np.mean(converged)),
            "mean_actual_repeats": float(np.mean(repeats)) if repeats.size else None,
            "median_actual_repeats": float(np.median(repeats)) if repeats.size else None,
            "maximum_actual_repeats": int(np.max(repeats)) if repeats.size else None,
            "mean_relative_residual_mse": float(np.mean(residuals)) if residuals.size else None,
        })
    summaries.sort(
        key=lambda row: (
            -row["convergence_rate"],
            row["mean_relative_residual_mse"]
            if row["mean_relative_residual_mse"] is not None else math.inf,
            row["mean_actual_repeats"]
            if row["mean_actual_repeats"] is not None else math.inf,
            row["mu"],
            row["delta_value"],
            row["max_repeats"],
        )
    )
    return summaries


# 将逐样本候选结果和候选汇总写成可以在表格软件中检查的 CSV。
def _write_csv(path: Path, rows: list[dict[str, object]]) -> None:
    if not rows:
        raise ValueError("No FxNLMS calibration rows to write.")
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


# 从训练集均匀抽取标定样本，避免只使用文件排序最前面的少数记录。
def _select_calibration_records(cfg: dict, sample_count: int) -> list[dict]:
    records = records_for_split(cfg["manifest"], "train")
    count = min(sample_count, len(records))
    indices = np.linspace(0, len(records) - 1, count, dtype=np.int64)
    return [records[int(index)] for index in indices]


# 命令行入口：构造候选网格、并行运行标定并导出排序后的参数报告。
def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_FX_NLMS_CONFIG))
    parser.add_argument("--samples", type=int, help="覆盖配置中的标定样本数量。")
    parser.add_argument("--workers", type=int, help="覆盖配置中的工作进程数；0 表示自动。")
    parser.add_argument(
        "--allow-python-fallback",
        action="store_true",
        help="未安装 Numba 时仍允许使用纯 Python 内核，适合小规模调试。",
    )
    args = parser.parse_args()

    if not NUMBA_AVAILABLE and not args.allow_python_fallback:
        parser.error(
            "Numba is not installed. Install numba or pass --allow-python-fallback "
            "for a deliberately small calibration run."
        )
    cfg = load_fx_nlms_configuration(args.config)
    calibration = cfg["calibration"]
    if not calibration:
        parser.error("Configuration has no calibration section.")
    sample_count = args.samples or int(calibration["sample_count"])
    if sample_count <= 0:
        parser.error("--samples must be positive.")

    bundle = load_labeling_bundle(cfg)
    manifest_for_selection = bundle.manifest
    records = _select_calibration_records({"manifest": manifest_for_selection}, sample_count)
    workers = args.workers if args.workers is not None else int(cfg["labeling"]["workers"])
    if workers < 0:
        parser.error("--workers must be nonnegative.")
    workers = workers or min(mp.cpu_count(), len(records))
    workers = min(workers, len(records))

    parameters = []
    for candidate_index, (mu, delta_value, max_repeats) in enumerate(itertools.product(
        calibration["mu_candidates"],
        calibration["delta_value_candidates"],
        calibration["max_repeat_candidates"],
    )):
        candidate = {
            "candidate_index": candidate_index,
            "mu": float(mu),
            "delta_value": float(delta_value),
            "max_repeats": int(max_repeats),
        }
        parameters.append((
            candidate,
            make_fx_nlms_parameters(cfg, overrides={
                "mu": float(mu),
                "delta_value": float(delta_value),
                "max_repeats": int(max_repeats),
            }),
        ))

    tasks = list(enumerate(records))
    all_rows = []
    context = mp.get_context("spawn")
    with context.Pool(
        processes=workers,
        initializer=_initialize_calibration_worker,
        initargs=(cfg, bundle.environments, parameters),
    ) as pool:
        for completed, rows in enumerate(pool.imap_unordered(_calibration_task, tasks, chunksize=1), 1):
            all_rows.extend(rows)
            if completed == 1 or completed % max(1, min(10, len(tasks) // 10 or 1)) == 0 or completed == len(tasks):
                print(f"Calibration records {completed}/{len(tasks)}", flush=True)

    all_rows.sort(key=lambda row: (row["record_index"], row["candidate_index"]))
    summaries = _summarize_candidates(all_rows)
    run_dir = Path(cfg["labeling"]["output_dir"]) / "calibration" / datetime.now().strftime("%Y%m%d_%H%M%S")
    run_dir.mkdir(parents=True, exist_ok=False)
    per_sample_path = run_dir / "per_sample.csv"
    summary_path = run_dir / "candidate_summary.csv"
    _write_csv(per_sample_path, all_rows)
    _write_csv(summary_path, summaries)
    dump_json(run_dir / "calibration.json", {
        "fx_nlms_config_file": cfg["fx_nlms_config_file"],
        "fx_nlms_config_sha256": cfg["fx_nlms_config_sha256"],
        "manifest_file": bundle.manifest_file,
        "manifest_sha256": bundle.manifest_sha256,
        "sample_count": len(records),
        "workers": workers,
        "numba_available": NUMBA_AVAILABLE,
        "formula": "relative_residual_mse = mean((P*x-S*(W*x))^2) / mean((P*x)^2) on the original one-second clip",
        "selection_note": "Rank by convergence rate, then normalized residual, then actual repeats. Do not use the test split.",
        "candidates": summaries,
        "outputs": {
            "per_sample_csv": str(per_sample_path.resolve()),
            "candidate_summary_csv": str(summary_path.resolve()),
        },
    })
    best = summaries[0]
    print(
        "Best candidate: "
        f"mu={best['mu']:.6g}, delta_value={best['delta_value']:.6g}, "
        f"max_repeats={best['max_repeats']}, convergence={best['convergence_rate']:.4f}",
        flush=True,
    )
    print(f"Calibration outputs: {run_dir}", flush=True)


if __name__ == "__main__":
    main()
