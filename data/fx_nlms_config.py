"""加载并校验 FxNLMS 标签生成配置。"""
from __future__ import annotations

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import yaml

from utils import dump_json, load_config, sha256


DEFAULT_FX_NLMS_CONFIG = Path(__file__).resolve().parents[1] / "config.fx_nlms_labeling.yaml"
_SUPPORTED_SPLITS = ("train", "validation", "test")
_ALGORITHM_KEYS = {
    "initial_filter",
    "mu",
    "delta_mode",
    "delta_value",
    "delta_floor",
    "max_repeats",
    "min_repeats",
    "coefficient_tolerance",
    "mse_tolerance",
    "stable_periods",
    "input_extension",
    "reset_filter_between_periods",
    "reset_secondary_state_between_periods",
    "save_trajectory",
    "save_final_filter_only",
}
_LABELING_KEYS = {
    "output_dir",
    "splits",
    "workers",
    "progress_interval",
    "resume",
    "overwrite",
    "retry_failed",
    "allow_partial_manifest",
    "label_format_version",
}
_CALIBRATION_KEYS = {
    "sample_count",
    "seed",
    "mu_candidates",
    "delta_value_candidates",
    "max_repeat_candidates",
}


# 对任意 JSON 可序列化对象生成稳定 SHA-256，用于断点续跑和来源追踪。
def stable_json_sha256(value) -> str:
    payload = json.dumps(
        value,
        ensure_ascii=False,
        sort_keys=True,
        separators=(",", ":"),
        allow_nan=False,
    ).encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


# 检查浮点标量，避免 YAML 中的布尔值或字符串被误当成数字。
def _finite_number(value, name: str, *, positive: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{name} must be a numeric scalar.")
    number = float(value)
    if not np.isfinite(number) or (positive and number <= 0):
        raise ValueError(f"{name} must be finite{' and positive' if positive else ''}.")
    return number


# 检查正整数，同时拒绝 bool 和浮点近似值。
def _positive_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) <= 0:
        raise ValueError(f"{name} must be a positive integer.")
    return int(value)


# 检查非负整数，供随机种子等允许为 0 的字段使用。
def _nonnegative_int(value, name: str) -> int:
    if isinstance(value, bool) or not isinstance(value, (int, np.integer)) or int(value) < 0:
        raise ValueError(f"{name} must be a nonnegative integer.")
    return int(value)


# 校验集合字段，保证候选值唯一、有限并且顺序可复现。
def _number_list(value, name: str, *, positive: bool = False) -> list[float]:
    if not isinstance(value, list) or not value:
        raise ValueError(f"{name} must be a nonempty list.")
    result = [_finite_number(item, f"{name} item", positive=positive) for item in value]
    if len(set(result)) != len(result):
        raise ValueError(f"{name} must not contain duplicates.")
    return result


# 加载标签配置所引用的基础 SFANC 配置，并解析其中的所有项目路径。
def _load_base_configuration(source: Path, raw: dict) -> tuple[dict, Path, str]:
    base_value = raw.get("base_config")
    if not isinstance(base_value, str) or not base_value:
        raise ValueError("base_config must be a nonempty relative or absolute path.")
    base_path = (source.parent / base_value).resolve()
    if not base_path.is_file():
        raise FileNotFoundError(f"Base SFANC configuration does not exist: {base_path}")
    base_cfg = load_config(base_path)
    return base_cfg, base_path, sha256(base_path)


# 将 FxNLMS 配置合并到基础 SFANC 配置，并补齐输出目录和来源指纹。
def load_fx_nlms_configuration(path=DEFAULT_FX_NLMS_CONFIG) -> dict:
    source = Path(path).resolve()
    if not source.is_file():
        raise FileNotFoundError(f"FxNLMS labeling configuration does not exist: {source}")
    raw = yaml.safe_load(source.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ValueError("FxNLMS labeling configuration must be a YAML mapping.")
    allowed_top = {"base_config", "labeling", "fx_nlms", "calibration"}
    unknown = set(raw) - allowed_top
    if unknown:
        raise ValueError(f"Unknown FxNLMS configuration sections: {sorted(unknown)}.")

    base_cfg, base_path, base_digest = _load_base_configuration(source, raw)
    label_section = raw.get("labeling")
    algorithm = raw.get("fx_nlms")
    calibration = raw.get("calibration", {})
    if not isinstance(label_section, dict) or not isinstance(algorithm, dict):
        raise ValueError("labeling and fx_nlms sections must be YAML mappings.")
    if not isinstance(calibration, dict):
        raise ValueError("calibration must be a YAML mapping.")

    unknown_algorithm = set(algorithm) - _ALGORITHM_KEYS
    unknown_labeling = set(label_section) - _LABELING_KEYS
    unknown_calibration = set(calibration) - _CALIBRATION_KEYS
    if unknown_algorithm:
        raise ValueError(f"Unknown fx_nlms settings: {sorted(unknown_algorithm)}.")
    if unknown_labeling:
        raise ValueError(f"Unknown labeling settings: {sorted(unknown_labeling)}.")
    if unknown_calibration:
        raise ValueError(f"Unknown calibration settings: {sorted(unknown_calibration)}.")

    if algorithm.get("initial_filter") != "zero":
        raise ValueError("fx_nlms.initial_filter must be zero for this labeling protocol.")
    expected_constants = {
        "input_extension": "repeat_original_clip",
        "reset_filter_between_periods": False,
        "reset_secondary_state_between_periods": False,
        "save_trajectory": False,
        "save_final_filter_only": True,
    }
    for key, value in expected_constants.items():
        if algorithm.get(key) != value:
            raise ValueError(f"fx_nlms.{key} must be {value!r} for this protocol.")

    mu = _finite_number(algorithm.get("mu"), "fx_nlms.mu", positive=True)
    if not 0 < mu < 2:
        raise ValueError("fx_nlms.mu must lie strictly between 0 and 2.")
    delta_mode = algorithm.get("delta_mode")
    if delta_mode not in ("relative", "absolute"):
        raise ValueError("fx_nlms.delta_mode must be relative or absolute.")
    delta_value = _finite_number(algorithm.get("delta_value"), "fx_nlms.delta_value")
    if delta_value < 0:
        raise ValueError("fx_nlms.delta_value must be nonnegative.")
    delta_floor = _finite_number(algorithm.get("delta_floor"), "fx_nlms.delta_floor", positive=True)
    max_repeats = _positive_int(algorithm.get("max_repeats"), "fx_nlms.max_repeats")
    min_repeats = _positive_int(algorithm.get("min_repeats"), "fx_nlms.min_repeats")
    stable_periods = _positive_int(algorithm.get("stable_periods"), "fx_nlms.stable_periods")
    coefficient_tolerance = _finite_number(
        algorithm.get("coefficient_tolerance"),
        "fx_nlms.coefficient_tolerance",
        positive=True,
    )
    mse_tolerance = _finite_number(
        algorithm.get("mse_tolerance"),
        "fx_nlms.mse_tolerance",
        positive=True,
    )
    if min_repeats > max_repeats:
        raise ValueError("fx_nlms.min_repeats cannot exceed max_repeats.")
    if stable_periods > max_repeats:
        raise ValueError("fx_nlms.stable_periods cannot exceed max_repeats.")

    output_value = label_section.get("output_dir")
    if not isinstance(output_value, str) or not output_value:
        raise ValueError("labeling.output_dir must be a nonempty path.")
    output_dir = (source.parent / output_value).resolve()
    splits = label_section.get("splits")
    if not isinstance(splits, list) or not splits or len(set(splits)) != len(splits):
        raise ValueError("labeling.splits must be a nonempty unique list.")
    if any(split not in _SUPPORTED_SPLITS for split in splits):
        raise ValueError(f"labeling.splits must use values from {_SUPPORTED_SPLITS}.")
    workers = label_section.get("workers")
    if isinstance(workers, bool) or not isinstance(workers, (int, np.integer)) or int(workers) < 0:
        raise ValueError("labeling.workers must be a nonnegative integer.")
    progress_interval = _positive_int(
        label_section.get("progress_interval"),
        "labeling.progress_interval",
    )
    for key in ("resume", "overwrite", "retry_failed", "allow_partial_manifest"):
        if not isinstance(label_section.get(key), bool):
            raise ValueError(f"labeling.{key} must be boolean.")
    label_format_version = _positive_int(
        label_section.get("label_format_version"),
        "labeling.label_format_version",
    )

    calibration_result = {}
    if calibration:
        if not isinstance(calibration.get("max_repeat_candidates"), list):
            raise ValueError("calibration.max_repeat_candidates must be a nonempty list.")
        calibration_result = {
            "sample_count": _positive_int(
                calibration.get("sample_count"),
                "calibration.sample_count",
            ),
            "seed": _nonnegative_int(calibration.get("seed"), "calibration.seed"),
            "mu_candidates": _number_list(
                calibration.get("mu_candidates"),
                "calibration.mu_candidates",
                positive=True,
            ),
            "delta_value_candidates": _number_list(
                calibration.get("delta_value_candidates"),
                "calibration.delta_value_candidates",
            ),
            "max_repeat_candidates": [
                _positive_int(value, "calibration.max_repeat_candidates item")
                for value in calibration.get("max_repeat_candidates", [])
            ],
        }
        if not calibration_result["max_repeat_candidates"]:
            raise ValueError("calibration.max_repeat_candidates must be a nonempty list.")
        if any(value < 0 for value in calibration_result["delta_value_candidates"]):
            raise ValueError("calibration.delta_value_candidates must be nonnegative.")
        if any(value < stable_periods for value in calibration_result["max_repeat_candidates"]):
            raise ValueError("Every calibration max_repeat candidate must be at least stable_periods.")

    normalized_algorithm = {
        "initial_filter": "zero",
        "input_extension": "repeat_original_clip",
        "reset_filter_between_periods": False,
        "reset_secondary_state_between_periods": False,
        "save_trajectory": False,
        "save_final_filter_only": True,
        "mu": mu,
        "delta_mode": str(delta_mode),
        "delta_value": delta_value,
        "delta_floor": delta_floor,
        "max_repeats": max_repeats,
        "min_repeats": min_repeats,
        "stable_periods": stable_periods,
        "coefficient_tolerance": coefficient_tolerance,
        "mse_tolerance": mse_tolerance,
    }
    normalized_labeling = {
        "output_dir": str(output_dir),
        "splits": [str(split) for split in splits],
        "workers": int(workers),
        "progress_interval": progress_interval,
        "resume": bool(label_section["resume"]),
        "overwrite": bool(label_section["overwrite"]),
        "retry_failed": bool(label_section["retry_failed"]),
        "allow_partial_manifest": bool(label_section["allow_partial_manifest"]),
        "label_format_version": label_format_version,
    }

    cfg = copy.deepcopy(base_cfg)
    cfg["fx_nlms"] = normalized_algorithm
    cfg["labeling"] = normalized_labeling
    cfg["calibration"] = calibration_result
    cfg["base_config_file"] = str(base_path)
    cfg["base_config_sha256"] = base_digest
    cfg["fx_nlms_config_file"] = str(source)
    cfg["fx_nlms_config_sha256"] = sha256(source)
    cfg["fx_nlms_config_signature"] = stable_json_sha256({
        "base_config_sha256": base_digest,
        "fx_nlms_config_sha256": sha256(source),
        "fx_nlms": normalized_algorithm,
        "label_format_version": label_format_version,
    })
    return cfg


# 从合并配置构造算法层参数对象，避免实验脚本重复解释 YAML 字段。
def make_fx_nlms_parameters(cfg: dict, *, overrides=None):
    from anc.fx_nlms import FxNLMSConfig

    settings = dict(cfg["fx_nlms"])
    if overrides:
        settings.update(overrides)
    return FxNLMSConfig(
        filter_length=int(cfg["filter_length"]),
        block_samples=int(cfg["sample_rate"] * cfg["features"]["observation_seconds"]),
        mu=float(settings["mu"]),
        delta_mode=str(settings["delta_mode"]),
        delta_value=float(settings["delta_value"]),
        delta_floor=float(settings["delta_floor"]),
        max_repeats=int(settings["max_repeats"]),
        min_repeats=int(settings["min_repeats"]),
        coefficient_tolerance=float(settings["coefficient_tolerance"]),
        mse_tolerance=float(settings["mse_tolerance"]),
        stable_periods=int(settings["stable_periods"]),
    )


# 将标签配置的关键信息写入 JSON，便于外部脚本检查最终采用值。
def export_fx_nlms_configuration(cfg: dict, destination) -> None:
    dump_json(destination, {
        "base_config_file": cfg["base_config_file"],
        "base_config_sha256": cfg["base_config_sha256"],
        "fx_nlms_config_file": cfg["fx_nlms_config_file"],
        "fx_nlms_config_sha256": cfg["fx_nlms_config_sha256"],
        "fx_nlms_config_signature": cfg["fx_nlms_config_signature"],
        "fx_nlms": cfg["fx_nlms"],
        "labeling": cfg["labeling"],
        "calibration": cfg["calibration"],
    })
