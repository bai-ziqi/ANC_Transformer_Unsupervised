"""用合成一秒输入检查扩宽网络的形状、梯度、AdamW 更新及峰值显存。"""
from __future__ import annotations

import argparse
import json
import time

import torch

from experiments.common import losses
from models.anc_transformer import ANCTransformer
from utils import device_for, load_config, seed_everything


def check_model(cfg, batch_size, device_name, steps=2):
    """执行真实前后向和优化器更新；随机输入仅验证实现，不代表降噪效果。"""
    if batch_size < 1 or steps < 1:
        raise ValueError("batch_size and steps must be positive.")
    if cfg["features"].get("input_mode") != "waveform_conv":
        raise ValueError("This smoke check requires waveform_conv input.")
    seed_everything(cfg["seed"])
    device = device_for(device_name)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise ValueError("CUDA is unavailable; use --device cpu for a CPU check.")
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.reset_peak_memory_stats(device)
    started = time.perf_counter()
    # 无需加载真实标签、声学路径或 checkpoint；保持实际模型结构和完整一秒长度。
    model = ANCTransformer(cfg, {"normalizer": None}).to(device).train()
    optimizer = torch.optim.AdamW(model.parameters(), lr=cfg["training"]["learning_rate"],
                                  weight_decay=cfg["training"]["weight_decay"])
    length = round(cfg["sample_rate"] * cfg["features"]["observation_seconds"])
    observation = 0.1 * torch.randn(batch_size, length, device=device)
    prior = 0.01 * torch.randn(batch_size, cfg["filter_length"], device=device)
    teacher = 0.01 * torch.randn_like(prior)
    shapes = {}

    def capture(name):
        """只记录形状，不保留中间张量，避免显存测量受到诊断代码干扰。"""
        def hook(module, inputs, output):
            shapes[name] = list(output.shape)
        return hook

    hooks = [module.register_forward_hook(capture(name)) for name, module in (
        ("conv", model.encoder.waveform_frontend.conv),
        ("encoder", model.encoder), ("prior_tokens", model.decoder.prior_tokenizer),
        ("decoder", model.decoder), ("head_hidden", model.filter_head.output[1]),
    )]
    values = []
    try:
        for step in range(steps):
            # 两步覆盖 AdamW 状态分配后的常规步骤；清梯度时机与正式训练入口一致。
            output = model(observation, prior_filter=prior)
            shapes["pooled_context"] = list(output["pooled_context"].shape)
            shapes["filter"] = list(output["filter"].shape)
            loss = losses(output, cfg, {"teacher_filter": teacher})["loss"]
            if not torch.isfinite(loss):
                raise ValueError("Nonfinite synthetic loss.")
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            for name, parameter in model.named_parameters():
                if parameter.requires_grad and (parameter.grad is None or not torch.isfinite(parameter.grad).all()):
                    raise ValueError(f"Missing/nonfinite gradient: {name}")
            grad_norm = torch.nn.utils.clip_grad_norm_(
                model.parameters(), cfg["training"]["gradient_clip"], error_if_nonfinite=True)
            optimizer.step()
            for name, parameter in model.named_parameters():
                if not torch.isfinite(parameter).all():
                    raise ValueError(f"Nonfinite parameter after optimizer step: {name}")
            values.append({"step": step + 1, "synthetic_loss": loss.item(),
                           "gradient_norm_before_clip": grad_norm.item()})
            print(f"Synthetic training step {step + 1}/{steps} passed", flush=True)
    finally:
        for hook in hooks:
            hook.remove()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    count = lambda module: sum(p.numel() for p in module.parameters() if p.requires_grad)
    return {
        "note": "Synthetic implementation/memory check only; not a denoising evaluation.",
        "device": str(device), "batch_size": batch_size,
        "trainable_parameters": count(model),
        "parameters_by_module": {
            "encoder": count(model.encoder), "prior_tokenizer": count(model.decoder.prior_tokenizer),
            "decoder_without_prior": count(model.decoder) - count(model.decoder.prior_tokenizer),
            "filter_head": count(model.filter_head),
        },
        "shapes": shapes, "steps": values, "elapsed_seconds": time.perf_counter() - started,
        "peak_cuda_allocated_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "peak_cuda_reserved_mib": torch.cuda.max_memory_reserved(device) / 2**20 if device.type == "cuda" else None,
    }


def main():
    """默认使用正式扩宽配置；命令行调整试跑 batch 不会改写配置文件。"""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config.sfanc.supervised1024.yaml")
    parser.add_argument("--batch-size", type=int, default=None)
    parser.add_argument("--device", default=None)
    parser.add_argument("--steps", type=int, default=2)
    args = parser.parse_args()
    cfg = load_config(args.config)
    report = check_model(cfg, cfg["training"]["batch_size"] if args.batch_size is None else args.batch_size,
                         args.device or cfg["training"]["device"], args.steps)
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False), flush=True)


if __name__ == "__main__":
    main()
