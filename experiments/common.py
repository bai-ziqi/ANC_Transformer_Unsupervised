"""可微 ANC 的逐帧残差损失，以及相同离线帧上的降噪评估。"""
from __future__ import annotations

import csv
from collections import defaultdict
from numbers import Real
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import DataLoader

from anc.anc_simulator import simulate
from anc.metrics import score_signals
from data.sfanc import SfancDataset, load_training_bundle
from models.anc_transformer import ANCTransformer
from utils import device_for, dump_json, load_torch, sha256


# 加载并校验数据清单、声学路径和环境先验，供训练与离线评估共用。
def verified_bundle(cfg):
    return load_training_bundle(cfg)


# 将物理仿真的输入放到同一设备，读取该批次共同的评分起点（整帧训练时为 0）。
def _acoustic_inputs(batch, device, secondary=None):
    reference = batch["reference"].to(device, dtype=torch.float64)
    disturbance = batch["disturbance"].to(device, dtype=torch.float64)
    context_value = batch["context"]
    context = int(context_value if isinstance(context_value, int) else context_value[0])
    if secondary is None:
        secondary = batch.get("secondary_path")
        if secondary is None:
            raise ValueError("secondary path is required for acoustic loss.")
    return reference, disturbance, secondary.to(device, dtype=torch.float64), context


# 让每条参考波形通过其预测 FIR 和次级路径，得到保留梯度的残差 e=d-S*(W*x)。
def _predicted_residual(result, batch, secondary):
    coefficients = result["filter"].to(torch.float64)
    reference, disturbance, secondary, context = _acoustic_inputs(batch, coefficients.device, secondary)
    return simulate(reference, disturbance, coefficients, secondary, context)["residual"]


# 提供普通声学 MSE 的独立接口，供信号处理测试或单独检查未加权误差使用。
def acoustic_mse(result, batch, secondary=None):
    return _predicted_residual(result, batch, secondary).square().mean()


# 读取逐采样点的遗忘因子；取 1 时整帧各点等权。
def _forgetting_factor(cfg):
    factor = cfg["training"].get("forgetting_factor", 0.999)
    if isinstance(factor, bool) or not isinstance(factor, Real) or not 0 < factor <= 1:
        raise ValueError("training.forgetting_factor must be a number in (0, 1].")
    return float(factor)


# 对同一份残差平方分别求算术平均和指数加权平均，两个返回值均为每帧一个数。
def _frame_residual_mses(residual, factor):
    squared = residual.square()
    unweighted = squared.mean(dim=-1)
    if factor == 1.0:
        return unweighted, unweighted
    # 帧尾的指数为 0、权重为 1；帧首的指数为 T-1。除以权重和保持 MSE 的量纲和尺度。
    age = torch.arange(squared.shape[-1] - 1, -1, -1, device=squared.device, dtype=squared.dtype)
    weights = factor ** age
    weighted = (squared * (weights / weights.sum())).sum(dim=-1)
    return unweighted, weighted


# 每个 batch 只仿真一次；反向传播使用加权 MSE，训练日志同时记录整帧普通 MSE。
def losses(result, cfg, batch, secondary=None):
    factor = _forgetting_factor(cfg)
    residual = _predicted_residual(result, batch, secondary)
    unweighted, weighted = _frame_residual_mses(residual, factor)
    loss = weighted.mean()
    return {"loss": loss, "weighted_residual_mse": loss, "residual_mse": unweighted.mean()}


# 取出每个样本所属环境独立校准的先验 FIR，作为网络的条件输入。
def prior_for(batch):
    return batch["prior_filter"]


# 为指定划分创建数据加载器，并用固定种子复现打乱后的样本顺序。
def loader_for(cfg, bundle, split, shuffle=False):
    dataset = SfancDataset(cfg, bundle, split)
    generator = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=shuffle,
                      num_workers=cfg["training"]["num_workers"], generator=generator)


# 恢复残差训练的模型，核对环境先验、模型结构和评分参数后切换至推理模式。
def load_model(cfg, checkpoint_file=None):
    bundle = verified_bundle(cfg)
    checkpoint = load_torch(checkpoint_file or cfg["checkpoint_file"])
    if checkpoint.get("format_version") != 6:
        raise ValueError("Expected a format-6 checkpoint trained with the weighted ANC residual objective.")
    if checkpoint["bank_sha256"] != sha256(cfg["bank_file"]):
        raise ValueError("Checkpoint belongs to a different bank. Retrain using this bank.")
    saved = checkpoint["config"]
    keys = ("model", "features", "dataset", "protocol", "sample_rate", "filter_length")
    if any(saved.get(key) != cfg.get(key) for key in keys):
        raise ValueError("SFANC model, features, lengths or clip protocol differs from training checkpoint.")
    if _forgetting_factor(saved) != _forgetting_factor(cfg):
        raise ValueError("Configured forgetting factor differs from the training checkpoint.")
    model = ANCTransformer(cfg, bundle)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    return model.to(device_for(cfg["training"]["device"])).eval(), bundle, checkpoint


# 在同一批帧上比较指定滤波器；每种方法仿真一次，并从同一输出计算损失和降噪指标。
@torch.no_grad()
def evaluate(cfg, model, bundle, split, methods=("transformer",)):
    allowed = {"transformer", "zero_filter", "environment_prior"}
    if not methods or not set(methods).issubset(allowed):
        raise ValueError("Unknown/empty SFANC baseline list.")
    model.eval()
    device = next(model.parameters()).device
    factor = _forgetting_factor(cfg)
    rows = []
    for batch in loader_for(cfg, bundle, split):
        reference, disturbance, secondary, context = _acoustic_inputs(batch, device)
        prior = batch["prior_filter"].to(device, dtype=torch.float64)
        candidates = {
            "zero_filter": torch.zeros_like(prior),
            "environment_prior": prior,
        }
        if "transformer" in methods:
            prediction = model(batch["observation"].to(device), prior_filter=prior)
            candidates["transformer"] = prediction["filter"].double()
        initial = disturbance[:, context:].cpu().numpy()
        for method in methods:
            coefficients = candidates[method]
            outcome = simulate(reference, disturbance, coefficients, secondary, context)
            unweighted, weighted = _frame_residual_mses(outcome["residual"], factor)
            unweighted, weighted = unweighted.cpu().tolist(), weighted.cpu().tolist()
            residual = outcome["residual"].cpu().numpy()
            control = outcome["control"].cpu().numpy()
            for i in range(len(initial)):
                metrics = score_signals(initial[i], residual[i], control[i],
                                        bundle["sample_rate"], **cfg["metrics"])
                change = torch.linalg.vector_norm(coefficients[i] - prior[i])
                change = change / torch.linalg.vector_norm(prior[i]).clamp_min(1e-12)
                rows.append({
                    "method": method,
                    "sample_id": str(batch["sample_id"][i]),
                    "environment_id": str(batch["environment_id"][i]),
                    "scored_samples": len(initial[i]),
                    "residual_mse": unweighted[i],
                    "weighted_residual_mse": weighted[i],
                    "disturbance_mse": float(np.mean(initial[i] ** 2)),
                    "relative_prior_change_l2": float(change.cpu()),
                    **metrics,
                })
    return rows


# 按方法和环境汇总帧级指标；ALL 汇总该方法在整个划分上的表现。
def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        for environment in (row["environment_id"], "ALL"):
            groups[(row["method"], environment)].append(row)
    summaries = []
    for (method, environment), values in sorted(groups.items()):
        summaries.append({
            "method": method, "environment_id": environment, "episodes": len(values),
            "mean_primary_nr_db": float(np.mean([v["primary_nr_db"] for v in values])),
            "minimum_primary_nr_db": float(min(v["primary_nr_db"] for v in values)),
            "mean_broadband_nr_db": float(np.mean([v["broadband_nr_db"] for v in values])),
            "mean_residual_mse": float(np.mean([v["residual_mse"] for v in values])),
            "mean_weighted_residual_mse": float(np.mean([v["weighted_residual_mse"] for v in values])),
            "mean_relative_prior_change_l2": float(np.mean([v["relative_prior_change_l2"] for v in values])),
            "maximum_rebound_db": float(max(v["maximum_rebound_db"] for v in values)),
            "mean_episode_maximum_rebound_db": float(np.mean([v["maximum_rebound_db"] for v in values])),
            "mean_positive_band_rebound_db": float(np.mean([v["mean_positive_band_rebound_db"] for v in values])),
            "maximum_control_peak_abs": float(max(v["control_peak_abs"] for v in values)),
        })
    return summaries


# 把逐帧明细或分组汇总写为 UTF-8 BOM 编码的 CSV，便于用表格软件检查。
def write_csv(path, rows):
    if not rows:
        raise ValueError("No results to write.")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with path.open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)


# 导出明细、汇总及离线同帧评分协议，并打印各方法的整体声学指标。
def save_evaluation(cfg, rows, split, prefix, checkpoint):
    root = Path(cfg["output_dir"])
    summary = summarize(rows)
    write_csv(root / f"{prefix}_{split}_episodes.csv", rows)
    write_csv(root / f"{prefix}_{split}_summary.csv", summary)
    dump_json(root / f"{prefix}_{split}_summary.json", {
        "summary": summary, "split": split,
        "filter_output_mode": cfg.get("model", {}).get("filter_output_mode"),
        "split_protocol": cfg["protocol"],
        "checkpoint_epoch": checkpoint["epoch"], "bank_sha256": checkpoint["bank_sha256"],
        "forgetting_factor": _forgetting_factor(cfg),
        "training_objective": "frame residual MSE with normalized exponential weights, newest sample weight 1 before normalization",
        "evaluation_protocol": "Offline same-frame observation and scoring with zero initial state and a fixed FIR per frame.",
        "reference_note": "The environment prior is independently calibrated. Broadband NR uses full-frame signal energies.",
    })
    for row in summary:
        if row["environment_id"] == "ALL":
            print(f"{row['method']}: residual MSE={row['mean_residual_mse']:.6e}; "
                  f"broadband NR={row['mean_broadband_nr_db']:.3f} dB; "
                  f"max control peak={row['maximum_control_peak_abs']:.6e}")
    return summary
