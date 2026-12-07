"""将 FxNLMS 教师标签按记录标识对齐到 SFANC 数据，保留可追溯信息。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from data.fx_nlms_config import stable_json_sha256
from data.fx_nlms_labels import load_fx_nlms_labels
from utils import sha256


def aligned_teacher_labels(cfg, manifest, split):
    """只在监督加载器初始化时读取标签；先验证来源，再按 record_id 对齐。"""
    root = Path(cfg["teacher_labels"]["directory"])
    metadata_path = root / "label_manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    if metadata.get("format_version") != 1:
        raise ValueError("Unsupported teacher label manifest format.")
    if metadata.get("manifest_sha256") != sha256(cfg["manifest_file"]):
        raise ValueError("Teacher labels belong to a different SFANC manifest.")
    if metadata.get("environment_signature_sha256") != stable_json_sha256(manifest["environments"]):
        raise ValueError("Teacher labels belong to different acoustic paths.")
    artifact = metadata.get("artifacts", {}).get(split)
    if artifact is None:
        raise ValueError(f"No {split} teacher artifact; generate this split's labels first.")
    # 使用当前目录中的文件名，允许整体搬运标签目录，不依赖生成时的绝对路径。
    path = root / f"{split}_labels.npz"
    digest = sha256(path)
    if artifact.get("sha256") != digest:
        raise ValueError(f"Teacher artifact checksum mismatch: {split}.")
    labels = load_fx_nlms_labels(path)
    records = [r for r in manifest["records"] if r["split"] == split]
    ids = labels["record_ids"].tolist()
    if (str(labels.get("split", "")) != split
            or set(ids) != {r["record_id"] for r in records}
            or len(ids) != len(records) or artifact.get("records") != len(records)):
        raise ValueError(f"Teacher records/split do not match the full {split} manifest.")
    if labels["final_filters"].shape[1] != cfg["filter_length"]:
        raise ValueError("Teacher filter length differs from model output length.")
    if np.any(labels["status_codes"] == 0):
        raise ValueError("Teacher labeling is incomplete; pending rows remain.")
    positions = {record_id: index for index, record_id in enumerate(ids)}
    order = np.asarray([positions[r["record_id"]] for r in records], dtype=np.int64)
    for key, field in (("sample_ids", "sample_id"), ("environment_ids", "environment_id")):
        if key not in labels or labels[key].shape != (len(records),):
            raise ValueError(f"Teacher labels require one {key} entry per record.")
        if labels[key][order].tolist() != [r[field] for r in records]:
            raise ValueError(f"Teacher {key} mismatch after record_id alignment.")
    mask = labels["converged_mask"][order]
    if not mask.any():
        raise ValueError(f"No valid teacher labels in {split}.")
    # 无效行含 NaN，必须在计算损失前剔除，不能先计算再乘零掩码。
    filters = labels["final_filters"][order[mask]].astype(np.float32)
    if not np.isfinite(filters).all():
        raise ValueError("Teacher filters are not finite after float32 conversion.")
    provenance = {
        "path": str(path), "sha256": digest,
        "label_manifest_sha256": sha256(metadata_path),
        "manifest_sha256": metadata["manifest_sha256"],
        "fx_nlms_config_signature": metadata["fx_nlms_config_signature"],
        "total_records": len(records), "valid_records": int(mask.sum()),
        "excluded_records": int((~mask).sum()),
    }
    return [r for r, valid in zip(records, mask) if valid], filters, provenance
