"""为可微 ANC 残差训练准备一秒参考帧、主路径扰动和独立的环境先验。"""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
import torch
from torch.utils.data import Dataset

from anc.anc_simulator import causal_numpy
from data.environments import load_environments, read_vector, resolve_sample_rate
from data.preprocess import LogSpectrum
from utils import bank_signature_cfg, dump_json, load_config, load_torch


_SPLITS = ("train", "validation", "test")
_SAMPLE_RATE = 16_000
_FRAME_SAMPLES = 16_000


# 检查帧的时间尺度：网络观测和声学残差都使用同一秒的完整波形。
def _validate_frame(sample_rate, frames, source):
    if sample_rate != _SAMPLE_RATE or frames != _FRAME_SAMPLES:
        raise ValueError(
            f"{source}: expected {_FRAME_SAMPLES} samples at {_SAMPLE_RATE} Hz, "
            f"got {frames} samples at {sample_rate} Hz."
        )


# 扫描和加载已有清单时共用此检查，防止配置截短观测或前端窗口超出帧长。
def _validate_frame_config(cfg):
    features = cfg["features"]
    if cfg["sample_rate"] != _SAMPLE_RATE or features.get("observation_seconds") not in (None, 1.0):
        raise ValueError("SFANC requires a full one-second observation at 16000 Hz.")
    window = (features["conv_kernel_size"] if features.get("input_mode") == "waveform_conv"
              else features["n_fft"])
    if window > _FRAME_SAMPLES or cfg["filter_length"] >= _FRAME_SAMPLES:
        raise ValueError("Frontend window must fit the frame and control FIR must be shorter than the frame.")


# 按已有的数据集划分扫描音频、核对帧长，并为每个“音频—环境”配对生成清单记录。
def inspect_sfanc(cfg, limit=None, *, save=True):
    _validate_frame_config(cfg)
    evaluation_only = bool(cfg["protocol"].get("evaluation_only", False))
    if limit is not None and (isinstance(limit, bool) or not isinstance(limit, int) or limit <= 0):
        raise ValueError("limit must be a positive number of source clips per split.")
    if evaluation_only and limit is not None:
        raise ValueError("evaluation_only manifests require every test clip; omit --limit.")
    root = Path(cfg["data_root"])
    settings = cfg["sfanc"]
    environments = load_environments(cfg)
    environment_ids = list(environments)
    extensions = {str(value).lower() for value in settings.get("extensions", [".wav"])}
    pairing = settings.get("pairing", "round_robin")
    if pairing not in ("round_robin", "all"):
        raise ValueError("sfanc.pairing must be round_robin or all.")
    records, source_counts, seen_paths = [], {}, {}
    split_roots = []
    for split in _SPLITS:
        directory = (root / settings["split_dirs"][split]).resolve()
        if any(directory == other or directory in other.parents or other in directory.parents
               for other in split_roots):
            raise ValueError("SFANC split directories must be distinct and must not contain each other.")
        split_roots.append(directory)
        active_ids = [str(value) for value in cfg["protocol"][f"{split}_environments"]]
        if len(set(active_ids)) != len(active_ids) or not set(active_ids) <= set(environment_ids):
            raise ValueError(f"Invalid {split} environment ids: {active_ids}.")
        if evaluation_only:
            if split != "test" and active_ids:
                raise ValueError("evaluation_only manifests must leave train/validation environments empty.")
            if split == "test" and not active_ids:
                raise ValueError("evaluation_only manifests require a test environment.")
        if evaluation_only and split != "test":
            source_counts[split] = 0
            continue
        if not directory.is_dir():
            raise FileNotFoundError(f"Missing {split} directory: {directory}.")
        paths = sorted((path for path in directory.rglob("*") if path.is_file()
                        and path.suffix.lower() in extensions), key=lambda path: path.as_posix())
        source_counts[split] = len(paths)
        expected = settings.get("expected_counts", {}).get(split)
        if expected is not None and len(paths) != expected:
            raise ValueError(f"{split}: expected {expected} source clips, found {len(paths)} in {directory}.")
        if not paths:
            if evaluation_only and split != "test":
                continue
            raise ValueError(f"No supported noise clips in {directory}.")
        if not active_ids:
            continue
        for index, path in enumerate(paths):
            resolved = path.resolve()
            if resolved in seen_paths:
                raise ValueError(f"A source file is shared between splits: {resolved}.")
            seen_paths[resolved] = split
            if limit is not None and index >= limit:
                continue
            if path.suffix.lower() in (".wav", ".flac"):
                info = sf.info(path)
                if info.channels != 1:
                    raise ValueError(f"Expected mono clip, got {info.channels} channels: {path}.")
                frames, rate = info.frames, info.samplerate
            else:
                value, metadata = read_vector(path, settings.get("waveform_key"))
                frames, rate = len(value), metadata["sample_rate"]
            rate = resolve_sample_rate(cfg.get("sample_rate"), rate, str(path))
            _validate_frame(rate, frames, path)
            stat = path.stat()
            sample_id = f"{split}/{path.relative_to(directory).as_posix()}"
            selected = active_ids if pairing == "all" else [active_ids[index % len(active_ids)]]
            for environment_id in selected:
                record_id = hashlib.sha256(f"{sample_id}\0{environment_id}".encode("utf-8")).hexdigest()
                records.append({
                    "record_id": record_id, "sample_id": sample_id, "split": split,
                    "environment_id": environment_id, "path": str(resolved),
                    "frames": frames, "sample_rate": rate,
                    "size": stat.st_size, "mtime_ns": stat.st_mtime_ns,
                })
    manifest = {
        "format_version": 3, "protocol_mode": "sfanc", "sample_rate": cfg["sample_rate"],
        "filter_length": cfg["filter_length"], "primary_length": cfg["primary_length"],
        "secondary_length": cfg["secondary_length"], "environment_ids": environment_ids,
        "environments": {key: {"sample_rate": value["sample_rate"], **value["provenance"]}
                         for key, value in environments.items()},
        "protocol": cfg["protocol"], "pairing": pairing, "records": records,
        "source_counts": source_counts, "expected_counts": settings.get("expected_counts", {}),
        "frames": _FRAME_SAMPLES, "partial": limit is not None,
        "evaluation_only": evaluation_only,
        "limit_per_split": limit,
        "evaluation_protocol": "offline same-frame observation and residual scoring; causal zero-state filtering",
        "identity_note": "Split membership is preserved. Resolved source-path duplicates are rejected; copied content and overlapping source recordings are not inferred from filenames.",
    }
    if save:
        dump_json(cfg["manifest_file"], manifest)
    return manifest


# 读取原始单声道波形，核对文件指纹、采样率和实际点数，以保留声学仿真所需的幅值。
def load_noise(record, cfg):
    path = Path(record["path"])
    stat = path.stat()
    if stat.st_size != record["size"] or stat.st_mtime_ns != record["mtime_ns"]:
        raise ValueError(f"Source clip changed since inspection: {path}.")
    value, metadata = read_vector(path, cfg["sfanc"].get("waveform_key"))
    rate = resolve_sample_rate(cfg["sample_rate"], metadata["sample_rate"], str(path))
    _validate_frame(rate, len(value), path)
    if rate != record["sample_rate"] or len(value) != record["frames"]:
        raise ValueError(f"Clip dimensions changed since inspection: {path}.")
    return value


# 用去重后的训练帧估计对数频谱均值与标准差；波形卷积前端直接使用原始观测。
def fit_sfanc_normalizer(cfg, manifest, normalizer_override=None, ignore_missing_splits=False):
    if cfg["features"].get("input_mode", "log_spectrum") == "waveform_conv":
        return None
    unique = {record["sample_id"]: record for record in manifest["records"] if record["split"] == "train"}
    if not unique and (manifest.get("evaluation_only") or ignore_missing_splits):
        if normalizer_override is None:
            raise ValueError("Evaluation-only loading requires the checkpoint feature normalizer.")
        return normalizer_override
    records = list(unique.values())
    maximum = int(cfg["features"].get("normalization_max_clips", 256))
    if maximum <= 0 or not records:
        raise ValueError("Feature normalization requires training clips and a positive normalization_max_clips.")
    indices = np.linspace(0, len(records) - 1, min(maximum, len(records)), dtype=np.int64)
    transform = LogSpectrum(cfg["features"])
    total, squared, frame_count, sample_ids = None, None, 0, []
    with torch.no_grad():
        for index in indices:
            record = records[int(index)]
            value = load_noise(record, cfg)
            features = transform(torch.tensor(value[None], dtype=torch.float32)).squeeze(0).double()
            first, second = features.sum(0), features.square().sum(0)
            total = first if total is None else total + first
            squared = second if squared is None else squared + second
            frame_count += len(features)
            sample_ids.append(record["sample_id"])
    mean = total / frame_count
    std = (squared / frame_count - mean.square()).clamp_min(1e-4).sqrt()
    return {"mean": mean.float(), "std": std.float(), "frames": frame_count,
            "source_split": "train", "sample_ids": sample_ids}


# 校验已有清单的帧信息及各划分的源文件集合、大小和修改时间。
def _validate_manifest_sources(cfg, manifest):
    _validate_frame(manifest["sample_rate"], manifest.get("frames"), "manifest")
    for record in manifest["records"]:
        _validate_frame(record["sample_rate"], record["frames"], record["path"])
    settings = cfg["sfanc"]
    extensions = {str(value).lower() for value in settings.get("extensions", [".wav"])}
    evaluation_only = bool(manifest.get("evaluation_only", False))
    if evaluation_only:
        test_root = (Path(cfg["data_root"]) / settings["split_dirs"]["test"]).resolve()
        records = {record["path"]: record for record in manifest["records"]
                   if record["split"] == "test"}
        paths = sorted((path for path in test_root.rglob("*")
                        if path.is_file() and path.suffix.lower() in extensions),
                       key=lambda path: path.as_posix())
        if len(paths) != manifest["source_counts"]["test"]:
            raise ValueError("SFANC test source count changed; rebuild the manifest.")
        if {str(path.resolve()) for path in paths} != set(records):
            raise ValueError("SFANC test source membership changed; rebuild the manifest.")
        for path, record in records.items():
            stat = Path(path).stat()
            if stat.st_size != record["size"] or stat.st_mtime_ns != record["mtime_ns"]:
                raise ValueError(f"Source clip changed since inspection: {path}.")
        return
    for split in _SPLITS:
        directory = (Path(cfg["data_root"]) / settings["split_dirs"][split]).resolve()
        paths = sorted((path for path in directory.rglob("*") if path.is_file()
                        and path.suffix.lower() in extensions), key=lambda path: path.as_posix())
        if len(paths) != manifest["source_counts"][split]:
            raise ValueError(f"SFANC {split} source count changed; rebuild the manifest.")
        limit = manifest.get("limit_per_split")
        if limit is not None:
            paths = paths[:limit]
        records = {record["path"]: record for record in manifest["records"] if record["split"] == split}
        if {str(path.resolve()) for path in paths} != set(records):
            raise ValueError(f"SFANC {split} source membership changed; rebuild the manifest.")
        for path, record in records.items():
            stat = Path(path).stat()
            if stat.st_size != record["size"] or stat.st_mtime_ns != record["mtime_ns"]:
                raise ValueError(f"Source clip changed since inspection: {path}.")


# 加载清单与独立校准的环境先验，核对主、次级路径，再准备前端归一化信息。
def load_training_bundle(cfg, normalizer_override=None):
    _validate_frame_config(cfg)
    manifest_path = Path(cfg["manifest_file"])
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    if manifest.get("format_version") != 3 or manifest.get("protocol_mode") != "sfanc":
        raise ValueError("Expected an SFANC format-3 manifest; rebuild the data manifest.")
    cross_path_evaluation = bool(cfg.get("protocol", {}).get("evaluation_only", False))
    if (manifest.get("partial") and not cfg.get("training", {}).get("allow_partial", False)
            and not cross_path_evaluation):
        raise ValueError("Manifest is partial. Build a full manifest or set training.allow_partial=true for a smoke run.")
    for name in ("sample_rate", "filter_length", "primary_length", "secondary_length"):
        if manifest.get(name) != cfg[name]:
            raise ValueError(f"SFANC manifest differs from config at {name}; rebuild the manifest.")
    if manifest.get("protocol") != cfg["protocol"] or manifest.get("pairing") != cfg["sfanc"].get("pairing", "round_robin"):
        raise ValueError("SFANC split/pairing protocol changed; rebuild the manifest.")
    _validate_manifest_sources(cfg, manifest)
    bundle = load_torch(cfg["bank_file"])
    if bundle.get("format_version") != 3 or bundle.get("config_signature") != bank_signature_cfg(cfg):
        raise ValueError("Environment prior configuration changed; rebuild priors.")
    if bundle.get("sample_rate") != cfg["sample_rate"] or bundle.get("filter_length") != cfg["filter_length"]:
        raise ValueError("Environment prior sample rate or control FIR length differs from config.")
    environment_ids = list(bundle.get("environment_ids", []))
    if environment_ids != manifest.get("environment_ids"):
        raise ValueError("Prior bank and sample manifest environment ids differ.")
    environments = load_environments(cfg)
    current_provenance = {key: {"sample_rate": value["sample_rate"], **value["provenance"]}
                          for key, value in environments.items()}
    if manifest.get("environments") != current_provenance:
        raise ValueError("Acoustic paths changed since inspection; rebuild the manifest and priors.")
    shapes = {"prior_filters": (len(environment_ids), cfg["filter_length"]),
              "primary_paths": (len(environment_ids), cfg["primary_length"]),
              "secondary_paths": (len(environment_ids), cfg["secondary_length"])}
    for key, shape in shapes.items():
        value = bundle.get(key)
        if not isinstance(value, torch.Tensor) or tuple(value.shape) != shape or not torch.isfinite(value).all():
            raise ValueError(f"Invalid environment bank {key}; expected finite {shape}.")
    for index, environment_id in enumerate(environment_ids):
        environment = environments[environment_id]
        for key, source in (("primary_paths", "primary"), ("secondary_paths", "secondary")):
            actual = bundle[key][index].double().numpy()
            if not np.array_equal(actual, environment[source]):
                raise ValueError(f"Prior bank has different {source} coefficients for {environment_id}.")
    bundle["manifest"] = manifest
    # 恢复模型时必须使用 checkpoint 的训练统计量，不能重新拟合评估数据。
    bundle["normalizer"] = (normalizer_override if normalizer_override is not None
                            else fit_sfanc_normalizer(cfg, manifest))
    return bundle


# 每条记录对应一个参考帧和一个声学环境，供网络前向及残差计算共同使用。
class SfancDataset(Dataset):
    """一秒参考波形及其对应环境的 ANC 训练数据。"""

    # 选出指定划分的记录，并建立从环境标识到路径及先验张量行号的映射。
    def __init__(self, cfg, bundle, split, *, supervised=False):
        if split not in _SPLITS:
            raise ValueError(f"Unknown SFANC split: {split}.")
        self.cfg, self.bundle = cfg, bundle
        self.records = [record for record in bundle["manifest"]["records"] if record["split"] == split]
        if not self.records:
            raise ValueError(f"No {split} records in the manifest.")
        self.teacher_filters = None
        self.teacher_provenance = None
        if supervised:
            # 局部导入避免标签生成模块与数据模块相互导入；声学评估不读取教师文件。
            from data.supervised import aligned_teacher_labels

            self.records, filters, self.teacher_provenance = aligned_teacher_labels(cfg, bundle["manifest"], split)
            self.teacher_filters = torch.from_numpy(filters)
        self.environment_indices = {value: index for index, value in enumerate(bundle["environment_ids"])}

    # 当前划分的样本数按“参考帧—环境”配对计数。
    def __len__(self):
        return len(self.records)

    # 读取一帧 x，用该环境的主路径生成 d=P*x，提供次级路径 S 和环境先验供后续计算。
    def __getitem__(self, index):
        record = self.records[index]
        reference = load_noise(record, self.cfg)
        environment_index = self.environment_indices[record["environment_id"]]
        primary = self.bundle["primary_paths"][environment_index].double().numpy()
        disturbance = causal_numpy(reference, primary)
        item = {
            # 网络与 ANC 仿真使用同一帧；前者使用 float32，后者保留 float64。
            "observation": torch.tensor(reference, dtype=torch.float32),
            "reference": torch.tensor(reference, dtype=torch.float64),
            "disturbance": torch.tensor(disturbance, dtype=torch.float64),
            "secondary_path": self.bundle["secondary_paths"][environment_index].double(),
            "prior_filter": self.bundle["prior_filters"][environment_index].float(),
            "sample_id": record["sample_id"],
            "record_id": record["record_id"],
            "environment_id": record["environment_id"],
            "context": 0,  # 从帧首开始计算整帧的声学残差。
        }
        if self.teacher_filters is not None:
            # 教师仅作为监督目标；prior_filter 仍是独立校准的 Wiener 先验。
            item["teacher_filter"] = self.teacher_filters[index]
        return item


# 命令行入口：按配置生成数据清单；可限制各划分样本数以便先做小规模检查。
def main():
    parser = argparse.ArgumentParser(__doc__)
    parser.add_argument("--config", required=True)
    parser.add_argument("--limit", type=int, help="Inspect only this many clips per split; mark manifest partial.")
    args = parser.parse_args()
    cfg = load_config(args.config)
    manifest = inspect_sfanc(cfg, args.limit)
    print(f"Source counts: {manifest['source_counts']}; paired records={len(manifest['records'])}; partial={manifest['partial']}")
    print(f"Manifest: {cfg['manifest_file']}")


if __name__ == "__main__":
    main()
