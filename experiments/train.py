"""按配置使用声学残差或教师系数 L2 训练，按对应验证损失选模。"""
from __future__ import annotations

from pathlib import Path

import torch

from experiments.common import (
    _forgetting_factor, evaluate, loader_for, losses, prior_for, save_evaluation, verified_bundle,
)
from models.anc_transformer import ANCTransformer
from data.sfanc import fit_sfanc_normalizer
from data.preprocess import add_gaussian_observation_noise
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
def _run_pass(cfg, model, loader, device, optimizer=None, *, observation_generator=None):
    training = optimizer is not None
    model.train(training)
    totals = {}
    seen = 0
    snr_db = cfg["training"].get("observation_noise_snr_db")
    with torch.set_grad_enabled(training):
        for batch in loader:
            prior_filter = prior_for(batch)
            observation = batch["observation"].to(device)
            if training and snr_db is not None:
                observation = add_gaussian_observation_noise(
                    observation, snr_db, generator=observation_generator)
            prediction = model(observation, prior_filter=prior_filter)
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


# 建立数据加载器与 AdamW，按配置目标评估初始模型并选择验证损失最小的轮次。
def train(cfg):
    seed_everything(cfg["seed"])
    device = device_for(cfg["training"]["device"])
    bundle = verified_bundle(cfg)
    supervised = cfg["training"].get("objective", "weighted_residual_mse") == "filter_l2"
    train_loader = loader_for(cfg, bundle, "train", shuffle=True, supervised=supervised)
    validation_loader = loader_for(cfg, bundle, "validation", supervised=supervised)
    teacher_metadata = None
    if supervised:
        # 谱输入只用实际参与训练的有效样本拟合统计量，完整 manifest 保持不变。
        training_view = {**bundle["manifest"], "records": train_loader.dataset.records}
        bundle["normalizer"] = fit_sfanc_normalizer(cfg, training_view)
        teacher_metadata = {
            "train": train_loader.dataset.teacher_provenance,
            "validation": validation_loader.dataset.teacher_provenance,
        }
        for split, metadata in teacher_metadata.items():
            print(f"{split}: teacher valid={metadata['valid_records']}/{metadata['total_records']}; "
                  f"excluded={metadata['excluded_records']}", flush=True)
    model = ANCTransformer(cfg, bundle).to(device)
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"],
                                  weight_decay=cfg["training"]["weight_decay"])
    observation_generator = None
    observation_augmentation = None
    observation_snr = cfg["training"].get("observation_noise_snr_db")
    if observation_snr is not None:
        # 独立随机流跨 epoch 持续推进，避免加噪消耗模型 Dropout 的随机流。
        observation_generator = torch.Generator(device=device).manual_seed(cfg["seed"])
        observation_augmentation = {
            "distribution": "Gaussian",
            "snr_db": float(observation_snr),
            "apply_to": "network observation during optimizer passes",
            "power_scaling": "measured independently for each waveform",
            "resampling": "every training batch",
            "seed": cfg["seed"],
        }
        print(f"Training observation augmentation=Gaussian SNR {observation_snr:g} dB", flush=True)
    metric = "filter_l2" if supervised else "weighted_residual_mse"
    selection_metric = f"validation_{metric}"
    history = []
    destination = Path(cfg["checkpoint_file"])
    destination.parent.mkdir(parents=True, exist_ok=True)
    bank_digest = sha256(cfg["bank_file"])
    factor = _forgetting_factor(cfg)
    frame_samples = bundle["manifest"]["frames"]
    feature_normalizer = bundle.get("normalizer")
    parameters = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print(f"Device={device}; trainable parameters={parameters}; train episodes={len(train_loader.dataset)}", flush=True)

    # 新的监督 checkpoint 使用版本 7，记录标签来源，避免与旧声学目标混淆。
    def save_checkpoint(epoch, validation_loss):
        payload = {
            "format_version": 7 if supervised else 6,
            "epoch": epoch,
            "validation_loss": validation_loss,
            "selection_metric": selection_metric,
            "selection_policy": "minimum across epochs including epoch 0; earliest epoch wins ties",
            "training_objective": ("mean over samples of sum over taps (w_hat - w_teacher)^2"
                                   if supervised else
                                   "mean over frames of sum(alpha[n] * e[n]^2) / sum(alpha[n]), "
                                   "alpha[n] = lambda^(T-1-n), e = d - S*(W*x)"),
            "teacher_labels": teacher_metadata,
            "training_observation_augmentation": observation_augmentation,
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

    # epoch 0 跑同一个验证加载器；监督模式只包含有效标签，声学模式包含全部记录。
    baseline = _run_pass(cfg, model, validation_loader, device)
    baseline_row = {
        "epoch": 0,
        "baseline": True,
        "optimizer_steps": 0,
        **{f"validation_{key}": value for key, value in baseline.items()},
    }
    history.append(baseline_row)
    best = baseline_row[selection_metric]
    best_epoch = 0
    save_checkpoint(0, best)
    dump_json(Path(cfg["output_dir"]) / "training_history.json", history)
    print(f"epoch=000 baseline val_{metric}={best:.6e}", flush=True)

    for epoch in range(1, cfg["training"]["epochs"] + 1):
        row = {"epoch": epoch, "baseline": False, "optimizer_steps": len(train_loader)}
        train_values = _run_pass(cfg, model, train_loader, device, optimizer,
                                 observation_generator=observation_generator)
        validation_values = _run_pass(cfg, model, validation_loader, device)
        row.update({f"train_{key}": value for key, value in train_values.items()})
        row.update({f"validation_{key}": value for key, value in validation_values.items()})
        history.append(row)
        validation_loss = row[selection_metric]
        if validation_loss < best:
            best = validation_loss
            best_epoch = epoch
            save_checkpoint(epoch, best)
        dump_json(Path(cfg["output_dir"]) / "training_history.json", history)
        print(f"epoch={epoch:03d} train_{metric}={row[f'train_{metric}']:.6e} "
              f"val_{metric}={validation_loss:.6e}", flush=True)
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
