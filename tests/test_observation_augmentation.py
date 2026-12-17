"""观测加噪的逐帧 SNR、随机流、训练边界及监督训练入口检查。"""
from __future__ import annotations

import copy
import json
from pathlib import Path

import pytest
import torch

from test_sfanc import sfanc_config
from test_supervised import write_teachers
from data.preprocess import add_gaussian_observation_noise
from data.sfanc import inspect_sfanc
from data.sfanc_config import validate_sfanc_config
from experiments import train as training_module
from experiments.common import evaluate, load_model
from utils import load_config, sha256
from wiener.build_priors import build_priors


@pytest.mark.parametrize("dtype", [torch.float32, torch.float64])
@pytest.mark.parametrize("snr_db", [-5.0, 10.0, 25.0])
def test_noise_has_requested_snr_independently_for_each_waveform(dtype, snr_db):
    clean = torch.randn(3, 16000, generator=torch.Generator().manual_seed(17), dtype=dtype)
    clean = clean * torch.tensor([1.0, 0.01, 1e-12], dtype=dtype)[:, None]
    original = clean.clone()
    noisy = add_gaussian_observation_noise(clean, snr_db, generator=torch.Generator().manual_seed(31))
    noise = noisy.double() - clean.double()
    measured = 10 * torch.log10(clean.double().square().sum(-1) / noise.square().sum(-1))
    torch.testing.assert_close(measured, torch.full((3,), snr_db, dtype=torch.float64), atol=1e-4, rtol=0)
    assert noisy.shape == clean.shape and noisy.dtype == dtype
    assert torch.equal(clean, original)


def test_noise_stream_is_reproducible_fresh_and_independent_of_global_rng():
    clean = torch.ones(2, 512)
    generator = torch.Generator().manual_seed(2026)
    global_state = torch.get_rng_state().clone()
    first = add_gaussian_observation_noise(clean, 10, generator=generator)
    second = add_gaussian_observation_noise(clean, 10, generator=generator)
    repeated = add_gaussian_observation_noise(clean, 10, generator=torch.Generator().manual_seed(2026))
    assert torch.equal(first, repeated)
    assert not torch.equal(first, second)
    assert torch.equal(torch.get_rng_state(), global_state)
    assert torch.equal(add_gaussian_observation_noise(torch.zeros_like(clean), 10, generator=generator),
                       torch.zeros_like(clean))


@pytest.mark.parametrize("value", [True, "10", float("nan"), float("inf")])
def test_invalid_snr_is_rejected_by_configuration_and_augmentation(sfanc_config, value):
    cfg = copy.deepcopy(sfanc_config)
    cfg["training"]["observation_noise_snr_db"] = value
    with pytest.raises(ValueError, match="observation_noise_snr_db"):
        validate_sfanc_config(cfg, Path(cfg["config_file"]).parent)
    with pytest.raises(ValueError, match="observation_noise_snr_db"):
        add_gaussian_observation_noise(torch.ones(1, 20), value)


@pytest.mark.parametrize("input_mode", ["log_spectrum", "waveform_conv"])
def test_supervised_training_augments_only_optimizer_observations(sfanc_config, tmp_path, monkeypatch, input_mode):
    cfg = sfanc_config
    cfg["features"].update(input_mode=input_mode, conv_kernel_size=80, conv_stride=4, conv_causal=True,
                            conv_padding=38, conv_pool_kernel_size=4, conv_pool_stride=4)
    cfg["training"].update(epochs=2, observation_noise_snr_db=10.0)
    manifest = inspect_sfanc(cfg)
    build_priors(cfg)
    labels = tmp_path / "labels"
    write_teachers(cfg, manifest, labels)
    label_paths = [labels / "train_labels.npz", labels / "validation_labels.npz"]
    original_hashes = [sha256(path) for path in label_paths]
    added_noise = []
    original_augment = training_module.add_gaussian_observation_noise
    original_losses = training_module.losses

    def capture_augmentation(observation, snr_db, *, generator=None):
        noisy = original_augment(observation, snr_db, generator=generator)
        added_noise.append((noisy - observation).clone())
        assert generator is not None
        assert not torch.equal(noisy, observation)
        return noisy

    def check_original_batch(result, current_cfg, batch):
        torch.testing.assert_close(batch["observation"], batch["reference"].float(), rtol=0, atol=0)
        torch.testing.assert_close(batch["teacher_filter"], torch.full_like(batch["teacher_filter"], 0.125))
        return original_losses(result, current_cfg, batch)

    monkeypatch.setattr(training_module, "add_gaussian_observation_noise", capture_augmentation)
    monkeypatch.setattr(training_module, "losses", check_original_batch)
    checkpoint = training_module.train(cfg)
    # 两个 epoch 各一个有效训练 batch，epoch 0 和所有验证阶段都使用原始观测。
    assert len(added_noise) == 2
    assert not torch.equal(added_noise[0], added_noise[1])
    assert [sha256(path) for path in label_paths] == original_hashes
    metadata = checkpoint["training_observation_augmentation"]
    assert metadata["snr_db"] == 10.0 and metadata["seed"] == cfg["seed"]
    model, bundle, loaded = load_model(cfg)
    assert len(evaluate(cfg, model, bundle, "train")) == 2
    assert len(evaluate(cfg, model, bundle, "validation")) == 1
    assert len(evaluate(cfg, model, bundle, "test")) == 1
    assert len(added_noise) == 2
    summary = json.loads((Path(cfg["output_dir"]) / "selected_validation_summary.json").read_text())
    assert summary["training_observation_augmentation"] == loaded["training_observation_augmentation"]


def test_awgn_configuration_matches_recorded_server_baseline_and_has_separate_outputs():
    root = Path(__file__).resolve().parents[1]
    cfg = load_config(root / "config.sfanc.supervised1024.awgn10.yaml")
    baseline = load_config(root / "config.sfanc.supervised1024.yaml")
    assert cfg["model"] == baseline["model"]
    assert cfg["features"] == baseline["features"]
    assert cfg["training"]["observation_noise_snr_db"] == 10.0
    assert cfg["training"]["epochs"] == 45 and cfg["training"]["batch_size"] == 32
    assert cfg["training"]["learning_rate"] == 0.0001
    assert cfg["model"]["dropout"] == 0.1
    for field in ("output_dir", "checkpoint_file"):
        assert cfg[field] != baseline[field]
    for field in ("bank_file", "manifest_file", "teacher_labels"):
        assert cfg[field] == baseline[field]
