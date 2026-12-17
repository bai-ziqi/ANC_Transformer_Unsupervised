"""校验声学/系数监督训练配置与独立环境先验的校准参数。"""
from __future__ import annotations

from numbers import Real
from pathlib import Path

import numpy as np


# 解析清单和声学路径，校验数据划分、模型、环境先验及训练超参数，并补齐默认值。
def validate_sfanc_config(cfg, base):
    cfg["manifest_file"] = str((Path(base) / cfg["manifest_file"]).resolve())
    for key in ("sample_rate", "filter_length", "primary_length", "secondary_length"):
        if not isinstance(cfg.get(key), int) or cfg[key] <= 0:
            raise ValueError(f"{key} must be an explicit positive integer for SFANC.")
    environments = cfg.get("environments", [])
    ids = [item.get("id") for item in environments]
    if not ids or any(not isinstance(value, str) or not value for value in ids) or len(set(ids)) != len(ids):
        raise ValueError("environments must have unique, nonempty string ids.")
    for item in environments:
        for key in ("primary_file", "secondary_file"):
            raw_path = Path(item[key])
            item[key] = str(raw_path.resolve()) if raw_path.is_absolute() else str((Path(base) / raw_path).resolve())
        declared = item.get("sample_rate", cfg["sample_rate"])
        if declared is not None and declared != cfg["sample_rate"]:
            raise ValueError(f"Environment {item['id']} sample rate differs from the noise rate.")
    for split in ("train", "validation", "test"):
        values = cfg["protocol"].get(f"{split}_environments", [])
        if not isinstance(values, list) or len(set(values)) != len(values) or not set(values).issubset(ids):
            raise ValueError(f"protocol.{split}_environments must reference known environment ids.")
        if split not in cfg["sfanc"]["split_dirs"]:
            raise ValueError(f"sfanc.split_dirs is missing {split}.")
    evaluation_only = cfg["protocol"].get("evaluation_only", False)
    if not isinstance(evaluation_only, bool):
        raise ValueError("protocol.evaluation_only must be boolean.")
    if evaluation_only:
        if cfg["protocol"]["train_environments"] or cfg["protocol"]["validation_environments"]:
            raise ValueError("Evaluation-only protocol cannot assign train/validation environments.")
        if not cfg["protocol"]["test_environments"]:
            raise ValueError("Evaluation-only protocol requires test environments.")
    cfg["sfanc"].setdefault("pairing", "round_robin")
    cfg["sfanc"].setdefault("waveform_key", None)
    cfg["sfanc"].setdefault("extensions", [".wav"])
    if cfg["sfanc"]["pairing"] not in ("round_robin", "all"):
        raise ValueError("sfanc.pairing must be round_robin or all.")
    if cfg["dataset"].get("score_mode") != "full_clip":
        raise ValueError("SFANC currently supports only the explicit offline full_clip protocol.")
    features = cfg["features"]
    obs = features.get("observation_seconds")
    if obs is not None and (not np.isfinite(obs) or obs <= 0):
        raise ValueError("observation_seconds must be positive or null (whole clip).")
    input_mode = features.get("input_mode", "log_spectrum")
    if input_mode not in ("log_spectrum", "waveform_conv"):
        raise ValueError("features.input_mode must be log_spectrum or waveform_conv.")
    if input_mode == "waveform_conv":
        waveform_defaults = {
            "conv_causal": True,
            "conv_kernel_size": 80,
            "conv_stride": 4,
            "conv_padding": 38,
            "conv_pool_kernel_size": 4,
            "conv_pool_stride": 4,
        }
        for key, value in waveform_defaults.items():
            features.setdefault(key, value)
        for key in ("conv_kernel_size", "conv_stride", "conv_padding",
                    "conv_pool_kernel_size", "conv_pool_stride"):
            if not isinstance(features[key], int) or features[key] <= 0:
                raise ValueError(f"features.{key} must be a positive integer.")
        if not isinstance(features["conv_causal"], bool):
            raise ValueError("features.conv_causal must be boolean.")
    for key in ("n_fft", "hop_length", "frequency_bins", "normalization_max_clips"):
        if not isinstance(features.get(key), int) or features[key] <= 0:
            raise ValueError(f"features.{key} must be a positive integer.")
    if features["hop_length"] > features["n_fft"] or features["frequency_bins"] > features["n_fft"] // 2 + 1:
        raise ValueError("Feature hop/bins exceed the feature FFT dimensions.")
    model = cfg["model"]
    if model.get("architecture") != "prior_adaptive" or model.get("prior_mode") != "sample":
        raise ValueError("SFANC requires prior_adaptive with explicit per-record prior_filter.")
    defaults = {"prior_tokenizer": "linear", "prior_normalize": False, "prior_hidden_dim": 256,
                "prior_frequency_embedding": True, "filter_output_mode": "direct", "filter_scale_mode": "unit"}
    for key, value in defaults.items():
        model.setdefault(key, value)
    for key in ("d_model", "nhead", "encoder_layers", "decoder_layers", "dim_feedforward",
                "prior_tokens", "prior_hidden_dim"):
        if not isinstance(model.get(key), int) or model[key] <= 0:
            raise ValueError(f"model.{key} must be a positive integer.")
    pooling_mode = model.get("pooling_mode", "single_linear")
    pool_queries = model.get("pool_queries", 1)
    filter_head_hidden = model.get("filter_head_hidden", model["d_model"])
    return_pool_weights = model.get("return_pool_weights", False)
    for key, value in (("pool_queries", pool_queries),
                       ("filter_head_hidden", filter_head_hidden)):
        if not isinstance(value, int) or value <= 0:
            raise ValueError(f"model.{key} must be a positive integer.")
    if model["d_model"] % model["nhead"] or (model["d_model"] // model["nhead"]) % 2:
        raise ValueError("RoPE requires d_model divisible by nhead and an even head width.")
    if model["prior_tokenizer"] not in ("linear", "mlp", "fft_pool"):
        raise ValueError("Unknown prior_tokenizer.")
    if pooling_mode not in ("single_linear", "multi_query_attention"):
        raise ValueError("Unknown model.pooling_mode.")
    if model["filter_output_mode"] not in ("direct", "residual") or model["filter_scale_mode"] not in ("unit", "prior_rms"):
        raise ValueError("Unknown filter output or scale mode.")
    if (not isinstance(model["prior_normalize"], bool)
            or not isinstance(model["prior_frequency_embedding"], bool)
            or not isinstance(return_pool_weights, bool)):
        raise ValueError("Boolean model options must be boolean.")
    if not 0 <= model["dropout"] < 1 or model.get("rope_base", 0) <= 1:
        raise ValueError("Invalid dropout or RoPE base.")
    # 环境先验仍通过带正则化的 Wiener 候选解校准，因此需要保留候选系数网格。
    ridges = cfg["wiener"].get("ridge_ratios", [])
    if not ridges or any(not np.isfinite(value) or value < 0 for value in ridges):
        raise ValueError("ridge_ratios must be finite and nonnegative.")
    prior = cfg["prior"]
    if not 0 < prior["low_hz"] < prior["high_hz"] < cfg["sample_rate"] / 2:
        raise ValueError("Prior band must lie strictly below the Nyquist frequency.")
    for key in ("fit_seconds", "validation_seconds", "warmup_seconds"):
        if not np.isfinite(prior[key]) or prior[key] <= 0:
            raise ValueError(f"prior.{key} must be positive.")
    if min(round(prior[key] * cfg["sample_rate"]) for key in ("fit_seconds", "validation_seconds")) <= cfg["filter_length"]:
        raise ValueError("Prior fit/validation signals must exceed the control FIR length.")
    training = cfg["training"]
    observation_snr = training.get("observation_noise_snr_db")
    if observation_snr is not None:
        if (isinstance(observation_snr, bool) or not isinstance(observation_snr, Real)
                or not np.isfinite(observation_snr)):
            raise ValueError("training.observation_noise_snr_db must be a finite number or null.")
        training["observation_noise_snr_db"] = float(observation_snr)
    # 未配置目标时保留原声学训练行为，避免改变已有实验配置与 checkpoint。
    objective = training.get("objective", "weighted_residual_mse")
    if objective not in ("weighted_residual_mse", "filter_l2"):
        raise ValueError("training.objective must be weighted_residual_mse or filter_l2.")
    if objective == "filter_l2":
        labels = cfg.get("teacher_labels", {})
        if not isinstance(labels, dict) or not isinstance(labels.get("directory"), str) or not labels["directory"]:
            raise ValueError("filter_l2 requires teacher_labels.directory.")
        # 这里只解析路径；推理不要求教师文件存在，监督加载器才检查标签完整性。
        labels["directory"] = str((Path(base) / labels["directory"]).resolve())
    for key in ("epochs", "batch_size"):
        if not isinstance(training.get(key), int) or training[key] <= 0:
            raise ValueError(f"training.{key} must be a positive integer.")
    for key in ("learning_rate", "gradient_clip"):
        if not np.isfinite(training[key]) or training[key] <= 0:
            raise ValueError(f"training.{key} must be positive.")
    if not np.isfinite(training["weight_decay"]) or training["weight_decay"] < 0:
        raise ValueError("training.weight_decay must be finite and nonnegative.")
    # 与残差损失使用相同的取值约定；λ=1 对应整帧等权的普通均方误差。
    factor = training.get("forgetting_factor", 0.999)
    if isinstance(factor, bool) or not isinstance(factor, Real) or not 0 < factor <= 1:
        raise ValueError("training.forgetting_factor must be a number in (0, 1].")
    training["forgetting_factor"] = float(factor)
    if not isinstance(training.get("num_workers"), int) or training["num_workers"] < 0:
        raise ValueError("training.num_workers must be a nonnegative integer.")
    return cfg
