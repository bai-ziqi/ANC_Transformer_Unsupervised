"""在原始一秒上复核已保存教师 FIR 的降噪效果，不重算标签，不加载网络。"""
from __future__ import annotations

import argparse
import csv
from datetime import datetime
from pathlib import Path

import numpy as np

from anc.anc_simulator import causal_numpy, simulate_numpy
from data.fx_nlms_labels import load_labeling_bundle
from data.sfanc import load_noise
from data.supervised import aligned_teacher_labels
from utils import dump_json, load_config


def score_teacher(reference, coefficients, primary, secondary):
    """零状态、固定 FIR 处理整条原始音频；保留启动段，不循环拼接、不归一化。"""
    x, w, p, s = [np.asarray(value, dtype=np.float64)
                  for value in (reference, coefficients, primary, secondary)]
    if any(a.ndim != 1 or not a.size or not np.isfinite(a).all() for a in (x, w, p, s)):
        raise ValueError("Teacher scoring requires nonempty finite one-dimensional arrays.")
    result = {"status": "ok", "disturbance_mse": None, "residual_mse": None,
              "broadband_nr_db": None, "control_peak_abs": None}
    try:
        # 与离线测试相同：d=P*x，u=w*x，e=d-S*u；实际保存的 float32 标签以 float64 仿真。
        with np.errstate(over="raise", invalid="raise", divide="raise"):
            disturbance = causal_numpy(x, p)
            outcome = simulate_numpy(x, disturbance, w, s)
            residual, control = outcome["residual"], outcome["control"]
            if not all(np.isfinite(a).all() for a in (disturbance, residual, control)):
                raise FloatingPointError("Nonfinite simulated signals.")
            d_mse, e_mse = float(np.mean(disturbance ** 2)), float(np.mean(residual ** 2))
            result.update(disturbance_mse=d_mse, residual_mse=e_mse,
                          control_peak_abs=float(np.abs(control).max()))
            # 与模型测试的整段能量口径一致；零/极低能量样本单列，不能算成降噪成功。
            d_energy, e_energy = float(np.sum(disturbance ** 2)), float(np.sum(residual ** 2))
            if d_energy <= 1e-20:
                result["status"] = "negligible_disturbance"
            else:
                result["broadband_nr_db"] = float(10 * (
                    np.log10(d_energy + 1e-20) - np.log10(e_energy + 1e-20)))
    except FloatingPointError:
        result["status"] = "nonfinite_simulation"
    return result


def summarize_teachers(rows):
    """同时报告可评分样本分布和全部已选样本的达标比例，防止异常被静默忽略。"""
    scored = [r for r in rows if r["status"] == "ok"]
    nr = np.asarray([r["broadband_nr_db"] for r in scored])
    statuses = {status: sum(r["status"] == status for r in rows)
                for status in sorted({r["status"] for r in rows})}
    summary = {"evaluated_records": len(rows), "status_counts": statuses,
               "scored_records": len(scored), "nr_statistics_denominator": len(scored),
               "rate_denominator": len(rows)}
    for key, mask in (("positive_nr", nr > 0), ("at_least_10_db", nr >= 10),
                      ("at_least_20_db", nr >= 20), ("negative_nr", nr < 0)):
        summary[key + "_count"] = int(mask.sum())
        summary[key + "_fraction_all_evaluated"] = float(mask.sum() / len(rows)) if rows else None
    summary.update({
        "mean_nr_db": float(nr.mean()) if nr.size else None,
        "median_nr_db": float(np.median(nr)) if nr.size else None,
        "p10_nr_db": float(np.percentile(nr, 10)) if nr.size else None,
        "minimum_nr_db": float(nr.min()) if nr.size else None,
        "worst_scored_records": sorted(scored, key=lambda r: r["broadband_nr_db"])[:20],
    })
    return summary


def evaluate_labels(cfg, splits, output_dir, limit=None):
    """读取每个划分全部标签校验来源，再复核有效行；输出新目录，绝不修改标签。"""
    if limit is not None and limit <= 0:
        raise ValueError("limit must be positive.")
    # 复用生成标签时的路径校验，不依赖 checkpoint 或 Wiener 先验库。
    bundle = load_labeling_bundle({**cfg, "labeling": {
        "allow_partial_manifest": cfg["training"].get("allow_partial", False)}})
    destination = Path(output_dir)
    destination.mkdir(parents=True, exist_ok=False)
    report = {
        "protocol": "original full clip, zero state, fixed saved teacher FIR, no repetition",
        "formula": "NR=10*log10((sum(d^2)+1e-20)/(sum(e^2)+1e-20)); e=P*x-S*(w*x)",
        "label_policy": "converged labels only; no new acceptance gate and no label changes",
        "config_file": cfg.get("config_file"), "splits": {},
    }
    for split in splits:
        records, filters, provenance = aligned_teacher_labels(cfg, bundle.manifest, split)
        # 小规模检查使用确定性的等间距抽取，并记录抽样数量；默认评估全部有效标签。
        indices = np.arange(len(records)) if limit is None else np.linspace(
            0, len(records) - 1, min(limit, len(records)), dtype=np.int64)
        print(f"{split}: valid={len(records)}/{provenance['total_records']}; "
              f"evaluating={len(indices)}", flush=True)
        rows = []
        path = destination / f"{split}_episodes.csv"
        with path.open("w", encoding="utf-8-sig", newline="") as handle:
            writer = None
            for completed, index in enumerate(indices, 1):
                record = records[index]
                environment = bundle.environments[record["environment_id"]]
                # 文件变更、缺失等来源错误直接中止；不把这类问题伪装成模型降噪失败。
                x = load_noise(record, cfg)
                row = {"record_id": record["record_id"], "sample_id": record["sample_id"],
                       "environment_id": record["environment_id"],
                       **score_teacher(x, filters[index], environment["primary"], environment["secondary"])}
                if writer is None:
                    writer = csv.DictWriter(handle, fieldnames=list(row))
                    writer.writeheader()
                writer.writerow(row)
                rows.append(row)
                if completed % 100 == 0 or completed == len(indices):
                    handle.flush()
                    print(f"{split}: {completed}/{len(indices)}", flush=True)
        summary = summarize_teachers(rows)
        summary["teacher_provenance"] = provenance
        summary["sampled"] = len(indices) < len(records)
        report["splits"][split] = summary
        dump_json(destination / "summary.json", report)
        print(f"{split}: mean NR={summary['mean_nr_db']}; median={summary['median_nr_db']}; "
              f"minimum={summary['minimum_nr_db']}; positive NR="
              f"{summary['positive_nr_fraction_all_evaluated']:.2%}; "
              f"status={summary['status_counts']}", flush=True)
    print(f"Teacher evaluation: {destination.resolve()}", flush=True)
    return report


def main():
    """命令行默认复核测试标签，可用 --splits train validation test 评估全部划分。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.sfanc.supervised.yaml")
    parser.add_argument("--splits", nargs="+", choices=("train", "validation", "test"), default=["test"])
    parser.add_argument("--limit", type=int, help="每个划分最多抽取多少条有效标签；默认全部。")
    parser.add_argument("--output-dir", type=Path, help="新的输出目录，已有目录拒绝覆盖。")
    args = parser.parse_args()
    if args.limit is not None and args.limit <= 0:
        parser.error("--limit must be positive")
    cfg = load_config(args.config)
    output = args.output_dir or Path(cfg["output_dir"]) / (
        "teacher_evaluation_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    evaluate_labels(cfg, list(dict.fromkeys(args.splits)), output, args.limit)


if __name__ == "__main__":
    main()
