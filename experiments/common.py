"""声学残差/教师系数监督损失，以及完整离线帧上的降噪评估。"""
from __future__ import annotations

import csv
import json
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


def _load_bundle_for_checkpoint(cfg, checkpoint):
    """Load a path-disjoint bundle with the exact training normalizer from the checkpoint."""
    from data import sfanc

    input_mode = cfg["features"].get("input_mode", "log_spectrum")
    if input_mode == "waveform_conv":
        # Waveform-convolution frontends operate on raw audio and therefore
        # have no train-split spectrum mean/std to restore.
        bundle = sfanc.load_training_bundle(cfg, normalizer_override=None)
        if bundle.get("normalizer") is not None:
            raise ValueError("waveform_conv cross-path evaluation must not use feature normalization.")
        bundle["normalizer_source"] = "not required for waveform_conv"
        return bundle
    if input_mode != "log_spectrum":
        raise ValueError(f"Unsupported cross-path feature input mode: {input_mode!r}.")

    normalizer_source = "checkpoint training split"
    normalizer = checkpoint.get("feature_normalizer")
    if normalizer is None:
        normalizer = checkpoint.get("normalizer")
    if normalizer is None:
        saved_manifest = checkpoint.get("config", {}).get("manifest_file")
        if saved_manifest and Path(saved_manifest).is_file():
            with Path(saved_manifest).open(encoding="utf-8") as handle:
                manifest = json.load(handle)
            saved_manifest_protocol = manifest.get("protocol", {})
            normalizer = sfanc.fit_sfanc_normalizer(
                cfg, manifest, ignore_missing_splits=bool(saved_manifest_protocol.get("evaluation_only"))
            )
            normalizer_source = f"recomputed from checkpoint manifest {saved_manifest}"
        else:
            raise ValueError(
                "Cross-path evaluation requires the checkpoint's training feature normalizer "
                "or its original training manifest; this checkpoint cannot safely evaluate "
                "a path-disjoint manifest."
            )
    if not isinstance(normalizer, dict) or normalizer.get("source_split") != "train":
        raise ValueError("Cross-path evaluation requires the checkpoint's training feature normalizer.")
    bundle = sfanc.load_training_bundle(cfg, normalizer_override=normalizer)
    bundle["normalizer_source"] = normalizer_source
    return bundle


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


# 按配置选择系数 L2 或声学损失；声学分支每批只仿真一次，同时记录普通和加权 MSE。
def losses(result, cfg, batch, secondary=None):
    # 系数监督直接作用于最终 FIR；沿系数维求和、沿 batch 求平均，不经过声学仿真。
    if cfg["training"].get("objective", "weighted_residual_mse") == "filter_l2":
        prediction = result["filter"]
        target = batch["teacher_filter"].to(device=prediction.device, dtype=prediction.dtype)
        if prediction.ndim != 2 or prediction.shape != target.shape or prediction.shape[-1] != cfg["filter_length"]:
            raise ValueError("Predicted and teacher filters must have identical [B, filter_length] shapes.")
        if not torch.isfinite(target).all():
            raise ValueError("Teacher filters must be finite before computing loss.")
        loss = (prediction - target).square().sum(dim=-1).mean()
        return {"loss": loss, "filter_l2": loss}
    factor = _forgetting_factor(cfg)
    residual = _predicted_residual(result, batch, secondary)
    unweighted, weighted = _frame_residual_mses(residual, factor)
    loss = weighted.mean()
    return {"loss": loss, "weighted_residual_mse": loss, "residual_mse": unweighted.mean()}


# 取出每个样本所属环境独立校准的先验 FIR，作为网络的条件输入。
def prior_for(batch):
    return batch["prior_filter"]


# 为指定划分创建数据加载器，并用固定种子复现打乱后的样本顺序。
def loader_for(cfg, bundle, split, shuffle=False, *, supervised=False):
    # 由调用者显式选择监督视图；默认声学评估始终保留完整划分。
    dataset = SfancDataset(cfg, bundle, split, supervised=supervised)
    generator = torch.Generator().manual_seed(cfg["seed"])
    return DataLoader(dataset, batch_size=cfg["training"]["batch_size"], shuffle=shuffle,
                      num_workers=cfg["training"]["num_workers"], generator=generator)


# 恢复残差训练的模型，核对环境先验、模型结构和评分参数后切换至推理模式。
def _cross_path_metadata(cfg, bundle, checkpoint) -> dict:
    saved_protocol = checkpoint["config"].get("protocol", {})
    if not isinstance(saved_protocol, dict):
        raise ValueError("Checkpoint does not contain a readable training protocol.")
    train_environments = set(saved_protocol.get("train_environments", []))
    validation_environments = set(saved_protocol.get("validation_environments", []))
    test_environments = set(cfg["protocol"].get("test_environments", []))
    bank_environments = set(bundle["environment_ids"])
    if not train_environments:
        raise ValueError("Checkpoint training protocol has no training environments.")
    if not test_environments:
        raise ValueError("Cross-path evaluation requires test environments.")
    if not cfg["protocol"].get("evaluation_only"):
        raise ValueError("Cross-path evaluation requires protocol.evaluation_only=true.")
    checkpoint_environments = train_environments | validation_environments
    overlap = checkpoint_environments & test_environments
    if overlap:
        raise ValueError(
            "Cross-path test environments overlap checkpoint train/validation environments: "
            f"{sorted(overlap)}."
        )
    missing = test_environments - bank_environments
    if missing:
        raise ValueError(f"Prior bank does not contain cross-path test environments: {sorted(missing)}.")
    return {
        "mode": "frozen_cross_path",
        "checkpoint_training_environments": sorted(train_environments),
        "checkpoint_validation_environments": sorted(validation_environments),
        "evaluation_environments": sorted(test_environments),
        "checkpoint_bank_sha256": checkpoint["bank_sha256"],
        "evaluation_bank_sha256": sha256(cfg["bank_file"]),
        "weights_frozen": True,
        "normalizer_source": "checkpoint training split",
    }


def load_model(cfg, checkpoint_file=None, *, allow_cross_path=False):
    cross_path_cfg = cfg.get("cross_path", {})
    if allow_cross_path and cross_path_cfg and cross_path_cfg.get("allow_bank_change") is not True:
        raise ValueError("Cross-path configuration must explicitly allow a bank change.")
    cross_checkpoint = cfg.get("cross_path_checkpoint") if allow_cross_path else None
    checkpoint = load_torch(checkpoint_file or cross_checkpoint or cfg["checkpoint_file"])
    version = checkpoint.get("format_version")
    if version not in (6, 7):
        raise ValueError("Expected a format-6 acoustic or format-7 supervised checkpoint.")
    required_version = cross_path_cfg.get("required_checkpoint_format")
    if allow_cross_path and required_version is not None and required_version != version:
        raise ValueError("Checkpoint format differs from cross_path.required_checkpoint_format.")
    saved = checkpoint["config"]
    expected_objective = "filter_l2" if version == 7 else "weighted_residual_mse"
    if (saved["training"].get("objective", "weighted_residual_mse") != expected_objective
            or cfg["training"].get("objective", "weighted_residual_mse") != expected_objective):
        raise ValueError("Configured training objective differs from checkpoint format/objective.")
    normalizer = checkpoint.get("feature_normalizer")
    if (version == 7 and saved["features"].get("input_mode", "log_spectrum") == "log_spectrum"
            and normalizer is None):
        raise ValueError("Supervised spectrum checkpoint requires its training normalizer.")
    # 监督模型推理只恢复网络、先验和训练归一化统计，不访问教师标签。
    if allow_cross_path:
        bundle = _load_bundle_for_checkpoint(cfg, checkpoint)
    elif version == 7:
        bundle = load_training_bundle(cfg, normalizer_override=normalizer)
    else:
        bundle = verified_bundle(cfg)
    keys = ("model", "features", "dataset", "sample_rate", "filter_length")
    if any(saved.get(key) != cfg.get(key) for key in keys):
        raise ValueError("SFANC model, features, sample rate or filter length differs from training checkpoint.")
    if _forgetting_factor(saved) != _forgetting_factor(cfg):
        raise ValueError("Configured forgetting factor differs from the training checkpoint.")
    metadata = {"mode": "same_environment", "weights_frozen": True}
    if allow_cross_path:
        metadata = _cross_path_metadata(cfg, bundle, checkpoint)
        metadata["normalizer_source"] = bundle.get("normalizer_source", "checkpoint training split")
        for key in (
            "model", "features", "dataset", "sample_rate", "filter_length",
            "primary_length", "secondary_length", "wiener", "prior", "metrics",
            "seed", "training",
        ):
            if saved.get(key) != cfg.get(key):
                raise ValueError(
                    f"Frozen cross-path evaluation cannot change checkpoint setting {key!r}."
                )
        # Expected counts describe manifest generation, not model behaviour. The
        # evaluation-only manifest intentionally omits train/validation counts.
        saved_sfanc = {key: value for key, value in saved.get("sfanc", {}).items()
                       if key != "expected_counts"}
        current_sfanc = {key: value for key, value in cfg["sfanc"].items()
                         if key != "expected_counts"}
        if saved_sfanc != current_sfanc:
            raise ValueError("Frozen cross-path evaluation cannot change checkpoint setting 'sfanc'.")
        ignored_protocol = {
            "evaluation_only", "train_environments", "validation_environments",
            "test_environments",
        }
        for key, value in cfg["protocol"].items():
            if key in ignored_protocol:
                continue
            if saved.get("protocol", {}).get(key) != value:
                raise ValueError(
                    f"Frozen cross-path evaluation cannot change checkpoint protocol field {key!r}."
                )
    else:
        if checkpoint["bank_sha256"] != sha256(cfg["bank_file"]):
            raise ValueError(
                "Checkpoint belongs to a different bank. Retrain using this bank, "
                "or use the explicit frozen cross-path evaluation entry."
            )
        if saved.get("protocol") != cfg.get("protocol"):
            raise ValueError("SFANC clip protocol differs from the training checkpoint.")
    model = ANCTransformer(cfg, bundle)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    bundle["evaluation_metadata"] = metadata
    selected_checkpoint = checkpoint_file or cross_checkpoint or cfg["checkpoint_file"]
    bundle["checkpoint_sha256"] = sha256(selected_checkpoint)
    bundle["checkpoint_path"] = str(Path(selected_checkpoint).resolve())
    metadata["checkpoint_sha256"] = bundle["checkpoint_sha256"]
    metadata["checkpoint_path"] = bundle["checkpoint_path"]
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
def save_evaluation(cfg, rows, split, prefix, checkpoint, evaluation_metadata=None):
    root = Path(cfg["output_dir"])
    summary = summarize(rows)
    write_csv(root / f"{prefix}_{split}_episodes.csv", rows)
    write_csv(root / f"{prefix}_{split}_summary.csv", summary)
    payload = {
        "summary": summary, "split": split,
        "filter_output_mode": cfg.get("model", {}).get("filter_output_mode"),
        "split_protocol": cfg["protocol"],
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_path": (evaluation_metadata or {}).get(
            "checkpoint_path", str(Path(cfg["checkpoint_file"]).resolve())
        ),
        "checkpoint_sha256": (evaluation_metadata or {}).get(
            "checkpoint_sha256", sha256(cfg["checkpoint_file"])
        ),
        "checkpoint_bank_sha256": checkpoint["bank_sha256"],
        "evaluation_bank_sha256": sha256(cfg["bank_file"]),
        "forgetting_factor": _forgetting_factor(cfg),
        "training_objective": checkpoint.get("training_objective", "weighted ANC residual MSE"),
        "selection_metric": checkpoint.get("selection_metric"),
        "teacher_labels": checkpoint.get("teacher_labels"),
        "training_observation_augmentation": checkpoint.get("training_observation_augmentation"),
        "sample_scope": "all records in the requested split; no teacher convergence filtering",
        "evaluation_protocol": "Offline same-frame observation and scoring with zero initial state and a fixed FIR per frame.",
        "reference_note": "The environment prior is independently calibrated. Broadband NR uses full-frame signal energies.",
    }
    if evaluation_metadata is not None:
        payload["evaluation_metadata"] = evaluation_metadata
    if evaluation_metadata is not None and evaluation_metadata.get("mode") == "frozen_cross_path":
        if payload["evaluation_bank_sha256"] != evaluation_metadata["evaluation_bank_sha256"]:
            raise ValueError("Evaluation bank changed during cross-path scoring.")
    dump_json(root / f"{prefix}_{split}_summary.json", payload)
    for row in summary:
        if row["environment_id"] == "ALL":
            print(f"{row['method']}: residual MSE={row['mean_residual_mse']:.6e}; "
                  f"broadband NR={row['mean_broadband_nr_db']:.3f} dB; "
                  f"max control peak={row['maximum_control_peak_abs']:.6e}")
    return summary
