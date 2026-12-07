"""教师系数监督的对齐、失效保护、梯度及端到端训练测试。"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from test_sfanc import sfanc_config  # 复用合成 WAV/MAT 的测试夹具。
from data.fx_nlms_config import stable_json_sha256
from data.sfanc import SfancDataset, inspect_sfanc, load_training_bundle
from data.supervised import aligned_teacher_labels
from experiments.common import evaluate, load_model, losses
from experiments.evaluate_real_noise import load_model_bundle
from experiments.train import train
from utils import dump_json, load_config, sha256
from wiener.build_priors import build_priors


def write_teachers(cfg, manifest, root):
    """生成乱序标签：训练集首条有效、第二条失败；不生成测试标签。"""
    root.mkdir()
    artifacts = {}
    for split in ("train", "validation"):
        records = [r for r in manifest["records"] if r["split"] == split][::-1]
        count = len(records)
        mask = np.ones(count, dtype=bool)
        if split == "train":
            mask[0] = False
        filters = np.full((count, cfg["filter_length"]), 0.125, dtype=np.float32)
        filters[~mask] = np.nan
        path = root / f"{split}_labels.npz"
        np.savez(path, format_version=1, split=split,
                 record_ids=[r["record_id"] for r in records],
                 sample_ids=[r["sample_id"] for r in records],
                 environment_ids=[r["environment_id"] for r in records],
                 final_filters=filters, converged_mask=mask,
                 status_codes=np.where(mask, 1, 2), actual_repeats=np.ones(count))
        artifacts[split] = {"sha256": sha256(path), "records": count}
    dump_json(root / "label_manifest.json", {
        "format_version": 1, "manifest_sha256": sha256(cfg["manifest_file"]),
        "environment_signature_sha256": stable_json_sha256(manifest["environments"]),
        "fx_nlms_config_signature": "synthetic-test-teacher", "artifacts": artifacts,
    })
    cfg["teacher_labels"] = {"directory": str(root)}
    cfg["training"]["objective"] = "filter_l2"


def test_exact_l2_reduction_and_gradient():
    """验证系数求和的尺度和梯度，防止误用默认 MSE 的系数平均。"""
    prediction = torch.ones(2, 1024, requires_grad=True)
    target = torch.zeros_like(prediction)
    cfg = {"filter_length": 1024, "training": {"objective": "filter_l2"}}
    loss = losses({"filter": prediction}, cfg, {"teacher_filter": target})["loss"]
    assert loss.item() == 1024
    loss.backward()
    torch.testing.assert_close(prediction.grad, torch.ones_like(prediction))
    with pytest.raises(ValueError, match="finite"):
        losses({"filter": prediction}, cfg, {"teacher_filter": target + float("nan")})
    with pytest.raises(ValueError, match="identical"):
        losses({"filter": prediction}, cfg, {"teacher_filter": target[:1]})


def test_alignment_and_full_acoustic_view(sfanc_config, tmp_path):
    """乱序 NPZ 仍正确匹配音频；失败标签只从监督视图排除。"""
    manifest = inspect_sfanc(sfanc_config)
    build_priors(sfanc_config)
    write_teachers(sfanc_config, manifest, tmp_path / "labels")
    bundle = load_training_bundle(sfanc_config)
    supervised = SfancDataset(sfanc_config, bundle, "train", supervised=True)
    full = SfancDataset(sfanc_config, bundle, "train")
    assert len(supervised) == 1 and len(full) == 2
    assert supervised[0]["record_id"] == full[0]["record_id"]
    torch.testing.assert_close(supervised[0]["teacher_filter"], torch.full((1024,), 0.125))
    torch.testing.assert_close(supervised[0]["prior_filter"], full[0]["prior_filter"])
    assert "teacher_filter" not in full[0]
    assert supervised.teacher_provenance["excluded_records"] == 1


@pytest.mark.parametrize("corruption", ["mask", "nan", "length", "record", "environment", "pending", "all_failed", "hash", "manifest", "paths"])
def test_reject_invalid_teachers(sfanc_config, tmp_path, corruption):
    """标签错配、被修改、未完成或没有有效样本时必须提前报错。"""
    manifest = inspect_sfanc(sfanc_config)
    root = tmp_path / "labels"
    write_teachers(sfanc_config, manifest, root)
    path = root / "train_labels.npz"
    metadata_path = root / "label_manifest.json"
    metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
    with np.load(path) as archive:
        arrays = {k: archive[k] for k in archive.files}
    if corruption == "mask":
        arrays["converged_mask"][:] = True
    elif corruption == "nan":
        arrays["final_filters"][1, 0] = np.nan
    elif corruption == "length":
        arrays["final_filters"] = arrays["final_filters"][:, :-1]
    elif corruption == "record":
        arrays["record_ids"][1] = "unknown"
    elif corruption == "environment":
        arrays["environment_ids"][1] = "other"
    elif corruption == "pending":
        arrays["status_codes"][0] = 0
    elif corruption == "all_failed":
        arrays["status_codes"][:] = 2
        arrays["converged_mask"][:] = False
    np.savez(path, **arrays)
    metadata["artifacts"]["train"]["sha256"] = "wrong" if corruption == "hash" else sha256(path)
    if corruption == "manifest":
        metadata["manifest_sha256"] = "wrong"
    if corruption == "paths":
        metadata["environment_signature_sha256"] = "wrong"
    dump_json(metadata_path, metadata)
    with pytest.raises(ValueError):
        aligned_teacher_labels(sfanc_config, manifest, "train")


@pytest.mark.parametrize("input_mode", ["log_spectrum", "waveform_conv"])
def test_supervised_train_selection_and_label_free_evaluation(sfanc_config, tmp_path, input_mode):
    """训练、验证选模、恢复和全样本评估贯通，推理时无需教师目录。"""
    sfanc_config["features"]["input_mode"] = input_mode
    if input_mode == "waveform_conv":
        sfanc_config["features"].update(conv_kernel_size=80, conv_stride=4, conv_causal=True,
                                        conv_padding=38, conv_pool_kernel_size=4, conv_pool_stride=4)
    manifest = inspect_sfanc(sfanc_config)
    build_priors(sfanc_config)
    root = tmp_path / "labels"
    write_teachers(sfanc_config, manifest, root)
    selected = train(sfanc_config)
    assert selected["format_version"] == 7
    assert selected["selection_metric"] == "validation_filter_l2"
    assert selected["teacher_labels"]["train"]["valid_records"] == 1
    history = json.loads((Path(sfanc_config["output_dir"]) / "training_history.json").read_text())
    best = min(history, key=lambda row: row["validation_filter_l2"])
    assert selected["epoch"] == best["epoch"]
    assert selected["validation_loss"] == best["validation_filter_l2"]
    assert np.isfinite(history[-1]["train_filter_l2"])
    if input_mode == "log_spectrum":
        valid_id = next(r["sample_id"] for r in manifest["records"] if r["split"] == "train")
        assert selected["feature_normalizer"]["sample_ids"] == [valid_id]
    # 目录搬离后仍可恢复与评估；训练集中被教师剔除的样本也参与声学评估。
    root.rename(tmp_path / "unavailable_labels")
    model, bundle, loaded = load_model(sfanc_config)
    assert len(evaluate(sfanc_config, model, bundle, "train")) == 2
    assert len(evaluate(sfanc_config, model, bundle, "test")) == 1
    load_model_bundle(sfanc_config["checkpoint_file"], sfanc_config["bank_file"], "path_1", "cpu")
    summary = json.loads((Path(sfanc_config["output_dir"]) / "selected_validation_summary.json").read_text())
    assert summary["selection_metric"] == "validation_filter_l2"
    assert summary["training_objective"] == loaded["training_objective"]


def test_supervised_configuration_loads_without_label_files():
    """配置读取与标签文件访问分离，保证服务器配置也能先检查或用于推理。"""
    cfg = load_config(Path(__file__).resolve().parents[1] / "config.sfanc.supervised.yaml")
    assert cfg["training"]["objective"] == "filter_l2"
    assert Path(cfg["teacher_labels"]["directory"]).is_absolute()
    assert cfg["features"]["input_mode"] == "waveform_conv"
