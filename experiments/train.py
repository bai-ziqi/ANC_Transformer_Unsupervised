"""用可微 ANC 残差训练滤波器生成网络，按验证集加权残差 MSE 选模。"""
from __future__ import annotations

from pathlib import Path

import torch

from experiments.common import (
    _forgetting_factor, evaluate, loader_for, losses, prior_for, save_evaluation, verified_bundle,
)
from models.anc_transformer import ANCTransformer
from utils import common_parser, device_for, dump_json, load_config, load_torch, seed_everything, sha256


def _same_normalizer(left, right):
    if left is None or right is None:
        return left is right
    if not isinstance(left, dict) or not isinstance(right, dict) or left.keys() != right.keys():
        return False
    for key in left:
        if torch.is_tensor(left[key]) or torch.is_tensor(right[key]):
            if not (torch.is_tensor(left[key]) and torch.is_tensor(right[key])):
                return False
            if not torch.equal(left[key], right[key]):
                return False
        elif left[key] != right[key]:
            return False
    return True


# 遍历一次数据集：每个训练 batch 更新一次网络参数，验证时仅前向，并按实际帧数汇总指标。
def _run_pass(cfg, model, loader, device, optimizer=None):
    training = optimizer is not None
    model.train(training)
    totals = {}
    seen = 0
    with torch.set_grad_enabled(training):
        for batch in loader:
            prior_filter = prior_for(batch)
            prediction = model(batch["observation"].to(device), prior_filter=prior_filter)
            objective = losses(prediction, cfg, batch)
            if not torch.isfinite(objective["loss"]):
                raise ValueError("Nonfinite training/validation loss.")
            if training:
                optimizer.zero_grad(set_to_none=True)
                objective["loss"].backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["training"]["gradient_clip"])
                optimizer.step()
            size = len(batch["observation"])
            seen += size
            for key, value in objective.items():
                totals[key] = totals.get(key, 0.0) + float(value.detach()) * size
    if not seen:
        raise ValueError("Training/validation loader contains no samples.")
    return {key: value / seen for key, value in totals.items()}


# 建立数据加载器与 AdamW，先评估初始模型，再逐轮训练并保存验证集加权残差最小的模型。
def train(cfg):
    seed_everything(cfg["seed"])
    device = device_for(cfg["training"]["device"])
    bundle = verified_bundle(cfg)
    model = ANCTransformer(cfg, bundle).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"],
                                  weight_decay=cfg["training"]["weight_decay"])
    train_loader = loader_for(cfg, bundle, "train", shuffle=True)
    validation_loader = loader_for(cfg, bundle, "validation")
    history = []
    destination = Path(cfg["checkpoint_file"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    bank_digest = sha256(cfg["bank_file"])
    factor = _forgetting_factor(cfg)
    frame_samples = bundle["manifest"]["frames"]
    feature_normalizer = bundle.get("normalizer")
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device={device}; trainable parameters={parameters}; train episodes={len(train_loader.dataset)}", flush=True)

    # 保存当前入选权重，以及复核加权损失、帧长和环境先验来源所需的信息。
    def save_checkpoint(epoch, validation_weighted_mse):
        payload = {
            "format_version": 6,
            "epoch": epoch,
            "validation_loss": validation_weighted_mse,
            "selection_metric": "validation_weighted_residual_mse",
            "selection_policy": "minimum across epochs including epoch 0; earliest epoch wins ties",
            "training_objective": "mean over frames of sum(alpha[n] * e[n]^2) / sum(alpha[n]), "
                                  "alpha[n] = lambda^(T-1-n), e = d - S*(W*x)",
            "forgetting_factor": factor,
            "frame_samples": frame_samples,
            "config": cfg,
            "bank_sha256": bank_digest,
            "prior_source": {
                "bank_file": str(cfg["bank_file"]),
                "environment_ids": bundle["environment_ids"],
                "calibration": "independent broadband Wiener prior per environment",
            },
            "feature_normalizer": feature_normalizer,
            "model_state": model.state_dict(),
            "trainable_parameters": parameters,
        }
        torch.save(payload, destination)

    # epoch 0 使用初始化权重跑完整验证集，作为后续各轮必须超过的基准。
    baseline = _run_pass(cfg, model, validation_loader, device)
    baseline_row = {
        "epoch": 0,
        "baseline": True,
        "optimizer_steps": 0,
        **{f"validation_{key}": value for key, value in baseline.items()},
    }
    history.append(baseline_row)
    best = baseline_row["validation_weighted_residual_mse"]
    best_epoch = 0
    save_checkpoint(0, best)
    dump_json(Path(cfg["output_dir"]) / "training_history.json", history)
    print(f"epoch=000 baseline val_weighted_mse={best:.6e}", flush=True)

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        row = {"epoch": epoch, "baseline": False, "optimizer_steps": len(train_loader)}
        train_values = _run_pass(cfg, model, train_loader, device, optimizer)
        validation_values = _run_pass(cfg, model, validation_loader, device)
        row.update({f"train_{key}": value for key, value in train_values.items()})
        row.update({f"validation_{key}": value for key, value in validation_values.items()})
        history.append(row)
        validation_weighted_mse = row["validation_weighted_residual_mse"]
        if validation_weighted_mse < best:
            best = validation_weighted_mse
            best_epoch = epoch
            save_checkpoint(epoch, best)
        dump_json(Path(cfg["output_dir"]) / "training_history.json", history)
        print(f"epoch={epoch:03d} train_weighted_mse={row['train_weighted_residual_mse']:.6e} "
              f"val_weighted_mse={validation_weighted_mse:.6e} "
              f"val_residual_mse={row['validation_residual_mse']:.6e}", flush=True)
    # 重新加载入选轮次的权重，在验证集上导出降噪量、残差和控制峰值。
    selected = load_torch(destination)
    if selected["epoch"] != best_epoch:
        raise RuntimeError("Selected checkpoint does not match the validation-selection state.")
    if not _same_normalizer(selected.get("feature_normalizer"), feature_normalizer):
        raise RuntimeError("Selected checkpoint normalizer does not match the training bundle.")
    model.load_state_dict(selected["model_state"])
    validation_rows = evaluate(cfg, model, bundle, "validation")
    save_evaluation(cfg, validation_rows, "validation", "selected", selected)
    print(f"Selected epoch {selected['epoch']}; checkpoint: {destination}", flush=True)
    return selected


# 命令行入口：读取指定的实验配置并开始训练。
def main():
    args = common_parser(__doc__).parse_args()
    train(load_config(args.config))


if __name__ == "__main__":
    main()
