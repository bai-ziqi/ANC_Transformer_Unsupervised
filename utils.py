"""各实验入口共用的配置读取、先验来源校验和可复现性工具。"""
from __future__ import annotations

import argparse
import hashlib
import json
import random
from pathlib import Path

import numpy as np
import torch
import yaml


DEFAULT_CONFIG = Path(__file__).resolve().with_name("config.sfanc.yaml")


# 读取 YAML，以配置文件所在目录为基准解析路径，再校验 SFANC 实验参数。
def load_config(path=DEFAULT_CONFIG):
    from data.sfanc_config import validate_sfanc_config

    source = Path(path).resolve()
    cfg = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(cfg, dict) or cfg.get("protocol", {}).get("mode") != "sfanc":
        raise ValueError("Use an SFANC configuration with protocol.mode=sfanc.")
    for key in ("data_root", "output_dir", "bank_file", "checkpoint_file"):
        cfg[key] = str((source.parent / cfg[key]).resolve())
    cross_path = cfg.get("cross_path", {})
    if cross_path.get("checkpoint_file"):
        cfg["cross_path_checkpoint"] = str((source.parent / cross_path["checkpoint_file"]).resolve())
    if cross_path:
        unknown = set(cross_path) - {"checkpoint_file", "required_checkpoint_format",
                                    "model_weight_policy", "allow_bank_change"}
        if unknown:
            raise ValueError(f"Unknown cross_path settings: {sorted(unknown)}.")
        if cross_path.get("required_checkpoint_format") not in (None, 6, 7):
            raise ValueError("cross_path.required_checkpoint_format must be 6 or 7.")
        if cross_path.get("model_weight_policy") not in (None, "strict_state_dict"):
            raise ValueError("cross_path.model_weight_policy must be strict_state_dict.")
        if cross_path.get("allow_bank_change") not in (None, True):
            raise ValueError("cross_path.allow_bank_change must be true when provided.")
    cfg["config_file"] = str(source)
    return validate_sfanc_config(cfg, source.parent)


# 为训练、验证等命令提供统一的 --config 参数和默认配置路径。
def common_parser(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--config", default=str(DEFAULT_CONFIG))
    return parser


# 同步设置 Python、NumPy 和 PyTorch 的随机种子，覆盖可用的 CUDA 设备。
def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


# 将设备配置转换为 PyTorch 设备；auto 优先选择可用的 CUDA 设备。
def device_for(name):
    return torch.device("cuda" if torch.cuda.is_available() else "cpu") if name == "auto" else torch.device(name)


# 创建输出目录，并将可读的 UTF-8 JSON 写入指定文件。
def dump_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


# 分块计算文件的 SHA-256 摘要，用于核对声学路径或环境先验文件的内容。
def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


# 将先验库或 checkpoint 加载到 CPU，使用 PyTorch 的受限反序列化模式。
def load_torch(path):
    return torch.load(Path(path), map_location="cpu", weights_only=True)


# 提取生成环境先验所用的配置，作为构建与加载先验库时比较的签名。
def bank_signature_cfg(cfg):
    # 先验张量按环境顺序存放。路径文件和 MAT 变量名决定采用哪组声学系数。
    environments = []
    for env in cfg["environments"]:
        environments.append({
            "id": env["id"],
            "primary_file": env["primary_file"],
            "secondary_file": env["secondary_file"],
            "primary_key": env.get("primary_key"),
            "secondary_key": env.get("secondary_key"),
            "sample_rate": cfg["sample_rate"] if env.get("sample_rate") is None else env["sample_rate"],
            "primary_length": env.get("primary_length", cfg["primary_length"]),
            "secondary_length": env.get("secondary_length", cfg["secondary_length"]),
        })

    # 默认值与 build_priors 的宽带校准信号生成器一致；显式填写同一默认值会得到相同签名。
    prior = cfg["prior"]
    return {
        "sample_rate": cfg["sample_rate"],
        "filter_length": cfg["filter_length"],
        "primary_length": cfg["primary_length"],
        "secondary_length": cfg["secondary_length"],
        "environments": environments,
        "wiener": {"ridge_ratios": sorted(cfg["wiener"]["ridge_ratios"])},
        "prior": {
            "low_hz": prior["low_hz"],
            "high_hz": prior["high_hz"],
            "fit_seconds": prior["fit_seconds"],
            "validation_seconds": prior["validation_seconds"],
            "warmup_seconds": prior.get("warmup_seconds", 0.25),
            "filter_order": prior.get("filter_order", 6),
            "seed": prior.get("seed", 2026),
            "rms": prior.get("rms", 0.1),
        },
    }
