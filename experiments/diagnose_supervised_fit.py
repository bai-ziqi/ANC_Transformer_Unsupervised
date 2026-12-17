"""从已有监督 checkpoint 测量拟合误差，并在固定训练样本上进行小规模拟合诊断。"""
from __future__ import annotations

import argparse
from datetime import datetime
from pathlib import Path

import numpy as np
import torch
from torch.utils.data import default_collate

from anc.anc_simulator import simulate
from anc.metrics import power_spectrum
from data.sfanc import SfancDataset
from experiments.common import _acoustic_inputs, load_model, losses, write_csv
from models.decoder import PriorCrossAttention
from models.rope import RoPESelfAttention
from utils import dump_json, load_config, seed_everything


def _sample_batch(cfg, bundle, split, count):
    """用固定种子抽取有效教师样本，各次诊断使用相同的样本集合。"""
    dataset = SfancDataset(cfg, bundle, split, supervised=True)
    indices = np.random.default_rng(cfg["seed"]).permutation(len(dataset))[:min(count, len(dataset))]
    batch = default_collate([dataset[int(index)] for index in sorted(indices)])
    return batch, dataset.teacher_provenance


@torch.no_grad()
def _teacher_neighbors(batches):
    """在同一环境中寻找幅度谱形相近的样本，交叉评分它们的教师 FIR。"""
    samples, features = [], []
    for split, batch in batches.items():
        for index, sample_id in enumerate(batch["sample_id"]):
            reference = batch["reference"][index].double()
            spectrum = power_spectrum(reference.numpy(), 2048, 512)
            feature = np.sqrt(spectrum)
            features.append(feature / max(float(np.linalg.norm(feature)), 1e-20))
            samples.append({
                "split": split, "sample_id": sample_id,
                "environment_id": batch["environment_id"][index],
                "reference": reference, "disturbance": batch["disturbance"][index].double(),
                "teacher": batch["teacher_filter"][index].double(),
                "secondary": batch["secondary_path"][index].double(),
            })
    similarities = np.asarray(features) @ np.asarray(features).T
    rows = []
    for index, sample in enumerate(samples):
        candidates = [j for j, other in enumerate(samples)
                      if j != index and other["environment_id"] == sample["environment_id"]]
        if not candidates:
            continue
        neighbor_index = max(candidates, key=lambda j: similarities[index, j])
        neighbor = samples[neighbor_index]
        coefficients = torch.stack((sample["teacher"], neighbor["teacher"]))
        disturbance = sample["disturbance"]
        residual = simulate(sample["reference"][None].expand(2, -1),
                            disturbance[None].expand(2, -1), coefficients, sample["secondary"])["residual"]
        energy = float(disturbance.square().sum())
        nr = 10 * torch.log10((energy + 1e-20) / (residual.square().sum(-1) + 1e-20))
        norm = float((sample["teacher"].norm() + neighbor["teacher"].norm()) / 2)
        rows.append({
            "split": sample["split"], "sample_id": sample["sample_id"],
            "environment_id": sample["environment_id"],
            "neighbor_split": neighbor["split"], "neighbor_sample_id": neighbor["sample_id"],
            "spectrum_cosine_similarity": float(similarities[index, neighbor_index]),
            "teacher_relative_distance": (
                float((sample["teacher"] - neighbor["teacher"]).norm()) / norm if norm > 1e-20 else None),
            "own_teacher_nr_db": float(nr[0]) if energy > 1e-20 else None,
            "neighbor_teacher_nr_db_on_query": float(nr[1]) if energy > 1e-20 else None,
            "nr_change_using_neighbor_db": float(nr[1] - nr[0]) if energy > 1e-20 else None,
        })
    return rows


@torch.no_grad()
def _measure(model, batch, split, step):
    """在评估状态下同时测量系数误差和完整原始片段上的声学效果。"""
    model.eval()
    device = next(model.parameters()).device
    prediction = model(batch["observation"].to(device), batch["prior_filter"])["filter"].double()
    if not torch.isfinite(prediction).all():
        raise ValueError(f"Nonfinite predicted coefficients while measuring {split} at step {step}.")
    teacher = batch["teacher_filter"].to(device, dtype=torch.float64)
    prior = batch["prior_filter"].to(device, dtype=torch.float64)
    reference, disturbance, secondary, context = _acoustic_inputs(batch, device)
    disturbance_energy = disturbance[:, context:].square().sum(-1)
    teacher_norm_squared = teacher.square().sum(-1)
    candidates = {"transformer": prediction, "teacher": teacher, "environment_prior": prior}
    residuals = {
        name: simulate(reference, disturbance, coefficients, secondary, context)["residual"]
        for name, coefficients in candidates.items()
    }
    rows = []
    for name, coefficients in candidates.items():
        coefficient_error = (coefficients - teacher).square().sum(-1)
        residual = residuals[name]
        residual_energy = residual.square().sum(-1)
        response_error = (residual - residuals["teacher"]).square().sum(-1)
        # 极低扰动和零教师的比值单列为空，避免把稳定项主导的比值解释为有效精度。
        for index, sample_id in enumerate(batch["sample_id"]):
            acoustic_valid = float(disturbance_energy[index]) > 1e-20
            coefficient_valid = float(teacher_norm_squared[index]) > 1e-20
            nr = 10 * torch.log10((disturbance_energy[index] + 1e-20)
                                 / (residual_energy[index] + 1e-20))
            rows.append({
                "split": split, "step": step, "method": name,
                "sample_id": sample_id, "environment_id": batch["environment_id"][index],
                "filter_l2": float(coefficient_error[index]),
                "relative_coefficient_error": (
                    float((coefficient_error[index] / teacher_norm_squared[index]).sqrt())
                    if coefficient_valid else None),
                "tap_rmse": float((coefficient_error[index] / teacher.shape[-1]).sqrt()),
                "teacher_coefficient_norm": float(teacher_norm_squared[index].sqrt()),
                "disturbance_mse": float(disturbance[index, context:].square().mean()),
                "residual_mse": float(residual[index].square().mean()),
                "broadband_nr_db": float(nr) if acoustic_valid else None,
                "relative_response_error": (
                    float((response_error[index] / disturbance_energy[index]).sqrt())
                    if acoustic_valid else None),
            })
    return rows


def _summaries(rows):
    """每个时点分别报告系数与声学误差，空值保留在计数中。"""
    result = []
    groups = sorted({(r["split"], r["step"], r["method"]) for r in rows})
    for split, step, method in groups:
        selected = [r for r in rows
                    if (r["split"], r["step"], r["method"]) == (split, step, method)]
        relative = [r["relative_coefficient_error"] for r in selected
                    if r["relative_coefficient_error"] is not None]
        nr = [r["broadband_nr_db"] for r in selected if r["broadband_nr_db"] is not None]
        response = [r["relative_response_error"] for r in selected
                    if r["relative_response_error"] is not None]
        result.append({
            "split": split, "step": step, "method": method, "samples": len(selected),
            "mean_filter_l2": float(np.mean([r["filter_l2"] for r in selected])),
            "mean_relative_coefficient_error": float(np.mean(relative)) if relative else None,
            "coefficient_ratio_samples": len(relative), "acoustic_samples": len(nr),
            "mean_broadband_nr_db": float(np.mean(nr)) if nr else None,
            "median_broadband_nr_db": float(np.median(nr)) if nr else None,
            "mean_residual_mse": float(np.mean([r["residual_mse"] for r in selected])),
            "mean_relative_response_error": float(np.mean(response)) if response else None,
        })
    return result


def diagnose(cfg, *, checkpoint_file=None, train_samples=8, validation_samples=8,
             steps=0, learning_rate=1e-5, mode="deterministic", scope="all",
             report_every=25, output_dir=None):
    """从 checkpoint 开始诊断，每次优化使用整个固定训练批次。"""
    if train_samples < 1 or validation_samples < 0 or steps < 0 or report_every < 1:
        raise ValueError("Require train_samples > 0, validation_samples/steps >= 0 and report_every > 0.")
    if not np.isfinite(learning_rate) or learning_rate <= 0:
        raise ValueError("learning_rate must be finite and positive.")
    if mode not in ("deterministic", "original", "no_dropout", "frozen_bn") or scope not in ("all", "head"):
        raise ValueError("Unknown diagnostic mode or parameter scope.")
    if cfg["training"].get("objective") != "filter_l2":
        raise ValueError("This diagnostic requires a filter_l2 supervised configuration.")
    seed_everything(cfg["seed"])
    model, bundle, checkpoint = load_model(cfg, checkpoint_file)
    if mode == "no_dropout":
        # 同时覆盖普通 Dropout、池化注意力以及两类自定义注意力的随机权重。
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                module.p = 0.0
            elif isinstance(module, torch.nn.MultiheadAttention):
                module.dropout = 0.0
            elif isinstance(module, (RoPESelfAttention, PriorCrossAttention)):
                module.attention_dropout = 0.0
    batches = {}
    teacher_sources = {}
    for split, count in (("train", train_samples), ("validation", validation_samples)):
        if count:
            batches[split], teacher_sources[split] = _sample_batch(cfg, bundle, split, count)
            saved_source = checkpoint.get("teacher_labels", {}).get(split)
            if saved_source is None or any(
                saved_source.get(key) != teacher_sources[split].get(key)
                for key in ("sha256", "manifest_sha256", "fx_nlms_config_signature")
            ):
                raise ValueError(f"Current {split} labels differ from the checkpoint's teacher source.")
    destination = Path(output_dir) if output_dir is not None else Path(cfg["output_dir"]) / (
        "fit_diagnostic_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    destination.mkdir(parents=True, exist_ok=False)
    neighbors = _teacher_neighbors(batches)
    if neighbors:
        write_csv(destination / "teacher_neighbors.csv", neighbors)
    if scope == "head":
        model.requires_grad_(False)
        model.filter_head.requires_grad_(True)
    parameters = [p for p in model.parameters() if p.requires_grad]
    weight_decay = 0.0 if mode == "deterministic" else cfg["training"]["weight_decay"]
    optimizer = (torch.optim.AdamW(parameters, lr=learning_rate, weight_decay=weight_decay)
                 if steps else None)
    rows, updates = [], []
    metadata = {
        "protocol": "Fixed training subset fitting. Measurements use eval mode and full original clips with zero ANC state.",
        "checkpoint_epoch": checkpoint["epoch"],
        "checkpoint_path": bundle["checkpoint_path"],
        "checkpoint_sha256": bundle["checkpoint_sha256"],
        "checkpoint_training_settings": checkpoint["config"]["training"],
        "evaluation_config": cfg,
        "settings": {"steps": steps, "learning_rate": learning_rate, "mode": mode,
                     "scope": scope, "weight_decay": weight_decay, "report_every": report_every,
                     "dropout_disabled_by_diagnostic": mode in ("deterministic", "no_dropout"),
                     "batchnorm_statistics_frozen": mode in ("deterministic", "frozen_bn"),
                     "gradient_clip": cfg["training"]["gradient_clip"],
                     "optimizer": "new AdamW state", "fit_batch": "all selected training samples"},
        "sample_ids": {split: batch["sample_id"] for split, batch in batches.items()},
        "teacher_sources": teacher_sources,
        "metric_definitions": {
            "relative_coefficient_error": "norm(w_prediction-w_teacher)/norm(w_teacher)",
            "relative_response_error": "norm(e_prediction-e_teacher)/norm(disturbance)",
            "teacher_relative_distance": "norm(w_i-w_j)/((norm(w_i)+norm(w_j))/2)",
            "spectrum_cosine_similarity": "Cosine similarity of square-root PSD vectors using n_fft=2048 and hop=512.",
        },
        "teacher_neighbor_pairs": len(neighbors),
        "deterministic_mode": "Dropout disabled and BatchNorm statistics frozen. Gradients remain enabled during fitting.",
        "selection_scope": "Diagnostic fitting uses training samples only. Validation measurements are observational.",
    }

    def record(step):
        for split, batch in batches.items():
            rows.extend(_measure(model, batch, split, step))
        summaries = _summaries(rows)
        training = next(r for r in summaries
                        if (r["split"], r["step"], r["method"]) == ("train", step, "transformer"))
        report = {**metadata, "completed_steps": step, "measurements": summaries}
        training_measurements = [r for r in summaries if r["split"] == "train" and r["method"] == "transformer"]
        best = min(training_measurements, key=lambda r: r["mean_filter_l2"])
        initial = training_measurements[0]["mean_filter_l2"]
        report["best_measured_training_step"] = best["step"]
        report["best_training_l2_fraction_of_initial"] = best["mean_filter_l2"] / initial if initial > 0 else None
        write_csv(destination / "episodes.csv", rows)
        if updates:
            write_csv(destination / "updates.csv", updates)
        dump_json(destination / "summary.json", report)
        nr = training["mean_broadband_nr_db"]
        print(f"step={step:04d} eval_train_l2={training['mean_filter_l2']:.6e} "
              f"eval_train_nr_db={nr} output={destination}", flush=True)
        return report

    report = record(0)
    batch = batches["train"]
    device = next(model.parameters()).device
    for step in range(1, steps + 1):
        # eval() 控制随机层及 BN 状态；此处仍保留完整自动求导。
        model.train(mode != "deterministic")
        if mode == "frozen_bn":
            for module in model.modules():
                if isinstance(module, torch.nn.BatchNorm1d):
                    module.eval()
        optimizer.zero_grad(set_to_none=True)
        prediction = model(batch["observation"].to(device), batch["prior_filter"])
        loss = losses(prediction, cfg, batch)["loss"]
        if not torch.isfinite(loss):
            raise ValueError(f"Nonfinite diagnostic loss at step {step}.")
        loss.backward()
        norms = {}
        for name, module in (("encoder", model.encoder), ("decoder", model.decoder),
                             ("filter_head", model.filter_head)):
            gradients = [p.grad.detach().square().sum() for p in module.parameters() if p.grad is not None]
            norms[name + "_gradient_norm"] = float(torch.stack(gradients).sum().sqrt()) if gradients else 0.0
        grad_norm = torch.nn.utils.clip_grad_norm_(
            parameters, cfg["training"]["gradient_clip"], error_if_nonfinite=True)
        optimizer.step()
        updates.append({"step": step, "loss_before_update": float(loss.detach()),
                        "gradient_norm_before_clip": float(grad_norm), **norms})
        if step % report_every == 0 or step == steps:
            report = record(step)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.sfanc.supervised1024.yaml")
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--device")
    parser.add_argument("--train-samples", type=int, default=8)
    parser.add_argument("--validation-samples", type=int, default=8)
    parser.add_argument("--steps", type=int, default=0, help="0 measures the existing checkpoint. Positive values fit a fixed training batch.")
    parser.add_argument("--learning-rate", type=float, default=1e-5)
    parser.add_argument("--mode", choices=("deterministic", "original", "no_dropout", "frozen_bn"),
                        default="deterministic",
                        help="original uses configured training behavior. deterministic disables dropout, BN updates and decay. "
                             "no_dropout disables dropout. frozen_bn freezes BN statistics.")
    parser.add_argument("--scope", choices=("all", "head"), default="all",
                        help="Choose all network parameters or only the existing filter head.")
    parser.add_argument("--report-every", type=int, default=25)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    cfg = load_config(args.config)
    if args.device:
        cfg["training"]["device"] = args.device
    diagnose(cfg, checkpoint_file=args.checkpoint, train_samples=args.train_samples,
             validation_samples=args.validation_samples, steps=args.steps,
             learning_rate=args.learning_rate, mode=args.mode, scope=args.scope,
             report_every=args.report_every, output_dir=args.output_dir)


if __name__ == "__main__":
    main()
