"""固定样本诊断的来源保护、评估口径和参数优化检查。"""
import copy
import csv
import json
from pathlib import Path

import numpy as np
import pytest
import torch
import yaml

from test_sfanc import sfanc_config
from test_supervised import write_teachers
from data.sfanc import inspect_sfanc
from experiments import diagnose_supervised_fit
from experiments.diagnose_supervised_fit import _teacher_neighbors, diagnose, main
from experiments.train import train
from utils import sha256
from wiener.build_priors import build_priors


@pytest.fixture
def fitted_config(sfanc_config, tmp_path):
    sfanc_config["features"].update(input_mode="waveform_conv", conv_kernel_size=80, conv_stride=4,
                                    conv_causal=True, conv_padding=38, conv_pool_kernel_size=4,
                                    conv_pool_stride=4)
    sfanc_config["model"].update(dropout=0.1, pooling_mode="multi_query_attention",
                                 pool_queries=4, filter_head_hidden=16)
    manifest = inspect_sfanc(sfanc_config)
    build_priors(sfanc_config)
    write_teachers(sfanc_config, manifest, tmp_path / "labels")
    train(sfanc_config)
    return sfanc_config


def test_measurement_preserves_checkpoint_labels_and_configuration(fitted_config, tmp_path):
    cfg = fitted_config
    original_cfg = copy.deepcopy(cfg)
    sources = [Path(cfg["checkpoint_file"]), Path(cfg["teacher_labels"]["directory"]) / "train_labels.npz",
               Path(cfg["teacher_labels"]["directory"]) / "validation_labels.npz"]
    digests = [sha256(path) for path in sources]
    output = tmp_path / "measurement"
    report = diagnose(cfg, train_samples=8, validation_samples=8, output_dir=output)
    assert cfg == original_cfg
    assert [sha256(path) for path in sources] == digests
    assert report["completed_steps"] == 0
    assert {r["split"] for r in report["measurements"]} == {"train", "validation"}
    assert all(r["samples"] == 1 for r in report["measurements"])
    teachers = [r for r in report["measurements"] if r["method"] == "teacher"]
    assert all(r["mean_filter_l2"] == 0 and r["mean_relative_response_error"] == 0 for r in teachers)
    assert not (output / "updates.csv").exists()
    assert json.loads((output / "summary.json").read_text())["checkpoint_sha256"] == digests[0]
    with pytest.raises(FileExistsError):
        diagnose(cfg, output_dir=output)


@pytest.mark.parametrize("scope,mode", [
    ("all", "deterministic"), ("head", "deterministic"), ("all", "original"),
    ("all", "no_dropout"), ("all", "frozen_bn"),
])
def test_fixed_sample_fitting_reduces_error_and_reports_gradients(fitted_config, tmp_path, monkeypatch, scope, mode):
    original_digest = sha256(fitted_config["checkpoint_file"])
    output = tmp_path / scope
    original_loader = diagnose_supervised_fit.load_model
    captured = []

    def capture_model(*args, **kwargs):
        loaded = original_loader(*args, **kwargs)
        buffers = {name: value.clone() for name, value in loaded[0].named_buffers()
                   if "running_" in name or "num_batches_tracked" in name}
        captured.append((loaded[0], buffers))
        return loaded

    monkeypatch.setattr(diagnose_supervised_fit, "load_model", capture_model)
    report = diagnose(fitted_config, train_samples=1, validation_samples=0, steps=8,
                      learning_rate=0.001, scope=scope, mode=mode, report_every=4, output_dir=output)
    assert report["completed_steps"] == 8
    assert report["best_training_l2_fraction_of_initial"] < 1
    assert set(report["sample_ids"]) == {"train"}
    assert report["settings"]["weight_decay"] == (0 if mode == "deterministic" else fitted_config["training"]["weight_decay"])
    assert sha256(fitted_config["checkpoint_file"]) == original_digest
    model, initial_buffers = captured[0]
    assert initial_buffers
    final_buffers = dict(model.named_buffers())
    if mode in ("deterministic", "frozen_bn"):
        assert all(torch.equal(initial, final_buffers[name]) for name, initial in initial_buffers.items())
    else:
        name = "encoder.waveform_frontend.norm.num_batches_tracked"
        assert int(final_buffers[name] - initial_buffers[name]) == 8
    if mode == "no_dropout":
        for module in model.modules():
            if isinstance(module, torch.nn.Dropout):
                assert module.p == 0
            if isinstance(module, torch.nn.MultiheadAttention):
                assert module.dropout == 0
            if hasattr(module, "attention_dropout"):
                assert module.attention_dropout == 0
    else:
        assert model.filter_head.pool_attention.dropout == 0.1
        assert model.encoder.encoder[0].attention.attention_dropout == 0.1
    with (output / "updates.csv").open(encoding="utf-8-sig", newline="") as handle:
        updates = list(csv.DictReader(handle))
    assert len(updates) == 8
    assert float(updates[0]["filter_head_gradient_norm"]) > 0
    if scope == "head":
        assert float(updates[0]["encoder_gradient_norm"]) == 0
        assert float(updates[0]["decoder_gradient_norm"]) == 0
    else:
        assert float(updates[0]["encoder_gradient_norm"]) > 0
        assert float(updates[0]["decoder_gradient_norm"]) > 0


def test_neighbors_match_spectra_and_cross_apply_the_selected_teacher():
    waveform = torch.sin(2 * torch.pi * 200 * torch.arange(16000, dtype=torch.float64) / 16000)
    batch = {
        "sample_id": ["train/a.wav", "train/b.wav", "train/other.wav"],
        "environment_id": ["path_1", "path_1", "path_2"],
        "reference": waveform[None].repeat(3, 1), "disturbance": waveform[None].repeat(3, 1),
        "teacher_filter": torch.tensor([[0.4, -0.6], [0.1, 0.9], [1.0, 0.0]], dtype=torch.float64),
        "secondary_path": torch.ones(3, 1, dtype=torch.float64),
    }
    rows = _teacher_neighbors({"train": batch})
    assert len(rows) == 2
    first = next(r for r in rows if r["sample_id"] == "train/a.wav")
    assert first["neighbor_sample_id"] == "train/b.wav"
    assert first["spectrum_cosine_similarity"] == pytest.approx(1)
    assert first["own_teacher_nr_db"] == pytest.approx(-1.576925, abs=1e-6)
    assert first["neighbor_teacher_nr_db_on_query"] == pytest.approx(23.016127, abs=1e-6)


def test_changed_teacher_source_is_rejected(fitted_config, tmp_path):
    root = Path(fitted_config["teacher_labels"]["directory"])
    labels = root / "train_labels.npz"
    with np.load(labels) as archive:
        arrays = {key: archive[key] for key in archive.files}
    arrays["final_filters"][arrays["converged_mask"]] += 0.1
    np.savez(labels, **arrays)
    metadata_path = root / "label_manifest.json"
    metadata = json.loads(metadata_path.read_text())
    metadata["artifacts"]["train"]["sha256"] = sha256(labels)
    metadata_path.write_text(json.dumps(metadata), encoding="utf-8")
    with pytest.raises(ValueError, match="checkpoint's teacher source"):
        diagnose(fitted_config, validation_samples=0, output_dir=tmp_path / "changed")


def test_command_line_fits_the_requested_subset(fitted_config, tmp_path, monkeypatch):
    config_file = tmp_path / "diagnostic_config.yaml"
    config_file.write_text(yaml.safe_dump(fitted_config), encoding="utf-8")
    output = tmp_path / "cli"
    monkeypatch.setattr("sys.argv", ["diagnose_supervised_fit", "--config", str(config_file),
                                    "--train-samples", "1", "--validation-samples", "0",
                                    "--steps", "1", "--learning-rate", "0.001", "--scope", "head",
                                    "--device", "cpu", "--output-dir", str(output)])
    main()
    report = json.loads((output / "summary.json").read_text())
    assert report["completed_steps"] == 1
    assert report["settings"]["scope"] == "head"
    assert len(report["sample_ids"]["train"]) == 1
    assert "validation" not in report["sample_ids"]


def test_diagnostic_rejects_invalid_options_before_loading():
    with pytest.raises(ValueError, match="train_samples"):
        diagnose({}, train_samples=0)
    with pytest.raises(ValueError, match="learning_rate"):
        diagnose({}, learning_rate=float("nan"))
    with pytest.raises(ValueError, match="supervised"):
        diagnose({"training": {"objective": "weighted_residual_mse"}})
