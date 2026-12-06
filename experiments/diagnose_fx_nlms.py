"""小规模 FxNLMS 收敛诊断：逐周期记录、首次收敛快照和连续复核。"""
from __future__ import annotations

import argparse
import itertools
import json
import multiprocessing as mp
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import numpy as np

from anc.anc_simulator import causal_numpy
from anc.fx_nlms import (
    NUMBA_AVAILABLE, fixed_filter_residual_mse, run_fx_nlms, validate_fx_nlms_config,
)
from data.fx_nlms_config import (
    DEFAULT_FX_NLMS_CONFIG, load_fx_nlms_configuration, make_fx_nlms_parameters,
)
from data.fx_nlms_labels import load_labeling_bundle, records_for_split
from data.sfanc import load_noise
from experiments.calibrate_fx_nlms import _write_csv
from utils import dump_json, sha256


def select_diagnostic_records(manifest: dict, sample_ids: list[str]) -> list[dict]:
    """按显式 sample_id 顺序选择训练样本；缺失、重复或多环境歧义直接报错。"""
    if not sample_ids or any(not isinstance(s, str) or not s for s in sample_ids):
        raise ValueError("Sample list must contain nonempty sample_id strings.")
    if len(set(sample_ids)) != len(sample_ids):
        raise ValueError("Duplicate sample_id in diagnostic selection.")
    records = records_for_split(manifest, "train")
    selected = []
    for sample_id in sample_ids:
        matches = [r for r in records if r["sample_id"] == sample_id]
        if len(matches) != 1:
            raise ValueError(f"Expected exactly one train record for {sample_id!r}; got {len(matches)}.")
        selected.append(matches[0])
    return selected


def relative_filter_change(first, final) -> float:
    """计算复核前后的系数相对距离；缩放避免大系数的平方溢出。"""
    if not np.isfinite(first).all() or not np.isfinite(final).all():
        return float("inf")
    scale = max(float(np.max(np.abs(first))), float(np.max(np.abs(final))), 1e-12)
    return float(np.linalg.norm(final / scale - first / scale)
                 / max(np.linalg.norm(first / scale), 1e-12 / scale))


def diagnostic_tables(result, parameters, reference, primary, secondary, verification_repeats):
    """生成逐周期表与复核摘要；首周期 ΔM 未定义，不推测不存在的历史。"""
    first_period = result.first_convergence_repeat
    periods = []
    stable_count = 0
    for i, (mse, dw, dm, passed) in enumerate(zip(
        result.period_mses, result.period_coefficient_deltas,
        result.period_mse_deltas, result.period_condition_passes,
    )):
        stable_count = stable_count + 1 if passed else 0
        periods.append({
            "period": i + 1,
            "phase": "verification" if first_period and i + 1 > first_period else "search",
            "period_mse": float(mse), "coefficient_delta": float(dw),
            "mse_delta": float(dm),
            "coefficient_pass": bool(np.isfinite(dw) and dw < parameters.coefficient_tolerance),
            "mse_pass": bool(np.isfinite(dm) and dm < parameters.mse_tolerance),
            "condition_pass": bool(passed), "stable_count": stable_count,
            "first_convergence": bool(first_period and i + 1 == first_period),
        })

    first_mse = None
    change = None
    improvement = None
    improvement_db = None
    if first_period:
        # 两份固定 W 使用完全相同的原始一秒信号、P/S 和零状态，保证公平比较。
        first_mse = fixed_filter_residual_mse(
            reference, causal_numpy(reference, primary), result.first_convergence_filter, secondary,
        )
        change = relative_filter_change(result.first_convergence_filter, result.final_filter)
        final_mse = result.original_clip_residual_mse
        if np.isfinite(first_mse) and first_mse > 0 and np.isfinite(final_mse):
            improvement = float(1.0 - final_mse / first_mse)
            if final_mse > 0:
                improvement_db = float(10 * (np.log10(first_mse) - np.log10(final_mse)))

    summary = {
        **result.scalar_metadata(),
        "first_convergence_repeat": first_period,
        "verification_repeats_requested": verification_repeats,
        "verification_repeats_completed": result.verification_repeats_completed,
        "verification_complete": result.verification_complete,
        "verification_violations": result.verification_violations,
        "first_original_clip_mse": first_mse,
        "final_original_clip_mse": result.original_clip_residual_mse,
        "verification_filter_change": change,
        "verification_mse_improvement_fraction": improvement,
        "verification_mse_improvement_db": improvement_db,
        "last_mse_delta": float(result.period_mse_deltas[-1]),
    }
    return periods, summary


def diagnostic_task(task):
    """执行一条样本的一组参数；异常按记录返回，不中断其他诊断任务。"""
    cfg, environment, record, parameters, candidate_index, record_index, followup = task
    identity = {
        "record_index": record_index, "record_id": record["record_id"],
        "sample_id": record["sample_id"], "environment_id": record["environment_id"],
        "candidate_index": candidate_index, **asdict(parameters),
    }
    try:
        reference = load_noise(record, cfg)
        result = run_fx_nlms(
            reference, environment["primary"], environment["secondary"], parameters,
            verification_repeats=followup,
        )
        periods, summary = diagnostic_tables(
            result, parameters, reference, environment["primary"], environment["secondary"], followup,
        )
        return identity, periods, {**identity, **summary, "error": ""}, result
    except Exception as exc:
        return identity, [], {
            **identity, "converged": False, "failure_reason": "exception",
            "error": f"{type(exc).__name__}: {exc}",
        }, None


def save_diagnostic_result(root: Path, payload) -> dict:
    """主进程逐任务落盘，只保存首次收敛和结束两份 W，不保存逐点系数轨迹。"""
    identity, periods, summary, result = payload
    stem = f"record_{identity['record_index']:03d}_candidate_{identity['candidate_index']:03d}"
    if result is not None:
        trace_path = root / f"{stem}_periods.csv"
        filters_path = root / f"{stem}_filters.npz"
        _write_csv(trace_path, [{**identity, **row} for row in periods])
        np.savez(
            filters_path, first_filter=result.first_convergence_filter,
            final_filter=result.final_filter, record_id=identity["record_id"],
            sample_id=identity["sample_id"],
            first_convergence_repeat=result.first_convergence_repeat,
            actual_repeats=result.actual_repeats,
            parameters_json=json.dumps({k: identity[k] for k in asdict_fields()}, sort_keys=True),
        )
        summary.update(trace_file=trace_path.name, filters_file=filters_path.name)
    return summary


def asdict_fields():
    """返回算法配置字段，保证快照中的参数与实际运行参数完全对应。"""
    from dataclasses import fields
    from anc.fx_nlms import FxNLMSConfig
    return [field.name for field in fields(FxNLMSConfig)]


def main() -> None:
    """独立诊断命令；参数由命令行明确指定，不使用 calibration 的搜索网格。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(DEFAULT_FX_NLMS_CONFIG))
    selection = parser.add_mutually_exclusive_group(required=True)
    selection.add_argument("--sample-list", help="JSON 字符串数组文件，内容为完整 sample_id。")
    selection.add_argument("--sample-ids", nargs="+", help="直接指定完整的训练集 sample_id。")
    parser.add_argument("--mu", nargs="+", type=float, default=[0.005, 0.01])
    parser.add_argument("--delta-value", type=float, default=1e-6)
    parser.add_argument("--max-repeats", type=int, default=300, help="首次收敛搜索预算。")
    parser.add_argument("--verification-repeats", type=int, default=50, help="首次收敛后额外复核周期数。")
    parser.add_argument("--tolerances", nargs="+", type=float, default=[1e-4, 1e-3],
                        help="每个候选同时设置系数和 MSE 阈值，比较严格/放宽标准。")
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--output-dir", help="诊断输出父目录，每次创建独立时间戳子目录。")
    parser.add_argument("--dry-run", action="store_true", help="只检查参数和样本选择，不运行算法。")
    parser.add_argument("--allow-python-fallback", action="store_true")
    args = parser.parse_args()
    if args.workers < 1 or args.verification_repeats < 1:
        parser.error("workers and verification-repeats must be positive.")
    if not args.dry_run and not NUMBA_AVAILABLE and not args.allow_python_fallback:
        parser.error("Numba unavailable; install it or explicitly allow Python fallback.")

    cfg = load_fx_nlms_configuration(args.config)
    bundle = load_labeling_bundle(cfg)
    sample_ids = args.sample_ids
    if args.sample_list:
        sample_ids = json.loads(Path(args.sample_list).read_text(encoding="utf-8-sig"))
        if not isinstance(sample_ids, list):
            parser.error("sample-list must contain a JSON array.")
    records = select_diagnostic_records(bundle.manifest, sample_ids)
    parameters = []
    for mu, tolerance in itertools.product(dict.fromkeys(args.mu), dict.fromkeys(args.tolerances)):
        parameter = make_fx_nlms_parameters(cfg, overrides={
            "mu": mu, "delta_value": args.delta_value, "max_repeats": args.max_repeats,
            "coefficient_tolerance": tolerance, "mse_tolerance": tolerance,
        })
        validate_fx_nlms_config(parameter)
        parameters.append(parameter)
    print(f"Selected {len(records)} samples, {len(parameters)} candidates; "
          f"search <= {args.max_repeats}, additional verification = {args.verification_repeats}.")
    for record in records:
        print(record["sample_id"])
    if args.dry_run:
        return

    root = (Path(args.output_dir) if args.output_dir else
            Path(cfg["labeling"]["output_dir"]) / "diagnostics")
    root = root / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
    root.mkdir(parents=True, exist_ok=False)
    dump_json(root / "diagnostic_config.json", {
        "source_config": cfg, "manifest_sha256": bundle.manifest_sha256,
        "environment_signature_sha256": bundle.environment_signature_sha256,
        "records": records, "parameters": [asdict(p) for p in parameters],
        "verification_repeats": args.verification_repeats,
        "source_code_sha256": {
            name: sha256(Path(__file__).resolve().parents[1] / name)
            for name in ("anc/fx_nlms.py", "experiments/diagnose_fx_nlms.py")
        },
        "note": "Diagnostic snapshots only; not production labels. First convergence is not proof of optimality.",
    })
    tasks = [
        (cfg, bundle.environments[r["environment_id"]], r, p, ci, ri, args.verification_repeats)
        for ri, r in enumerate(records) for ci, p in enumerate(parameters)
    ]
    summaries = []
    # 每个完成的任务立即保存轨迹和汇总，长任务中断时仍可检查已完成的部分。
    with mp.get_context("spawn").Pool(min(args.workers, len(tasks))) as pool:
        for payload in pool.imap_unordered(diagnostic_task, tasks, chunksize=1):
            summaries.append(save_diagnostic_result(root, payload))
            summaries.sort(key=lambda r: (r["record_index"], r["candidate_index"]))
            _write_csv(root / "diagnostic_summary.csv", summaries)
            print(f"Diagnostic tasks {len(summaries)}/{len(tasks)}", flush=True)
    errors = sum(bool(row.get("error")) for row in summaries)
    first_hits = sum(bool(row.get("first_convergence_repeat")) for row in summaries)
    verified = sum(bool(row.get("converged")) for row in summaries)
    print(f"First convergence: {first_hits}/{len(tasks)}; "
          f"no violations through verification: {verified}/{len(tasks)}; task errors: {errors}.")
    print(f"Diagnostic outputs: {root}", flush=True)


if __name__ == "__main__":
    main()
