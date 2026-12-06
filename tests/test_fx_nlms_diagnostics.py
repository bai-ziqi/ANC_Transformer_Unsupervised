"""验证首次收敛、连续复核、状态连续性和诊断文件的语义。"""
from dataclasses import replace
import csv
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import pytest

import anc.fx_nlms as fx
from experiments.diagnose_fx_nlms import (
    diagnostic_tables, save_diagnostic_result, select_diagnostic_records,
)


def short_config(**overrides):
    """用小尺寸但非平凡的次级路径验证时序，避免单测依赖服务器数据。"""
    base = fx.FxNLMSConfig(4, 16, 0.05, "relative", 1e-6, 1e-12,
                          3, 1, 10.0, 10.0, 2)
    return replace(base, **overrides)


@pytest.mark.parametrize("python_backend", [False, True])
def test_verification_preserves_state_and_extends_search_budget(monkeypatch, python_backend):
    """与不提前停止的连续运行对照，确认复核没有重置 W 或路径状态。"""
    if python_backend:
        monkeypatch.setattr(fx, "_COMPILED_FX_NLMS_KERNEL", None)
    x = np.random.default_rng(7).normal(size=16)
    p, s = np.array([0.0, 0.7, -0.1]), np.array([0.9, 0.08, -0.02])
    cfg = short_config()
    early = fx.run_fx_nlms(x, p, s, cfg)
    checked = fx.run_fx_nlms(x, p, s, cfg, verification_repeats=5)
    uninterrupted = fx.run_fx_nlms(x, p, s, replace(cfg, max_repeats=8, min_repeats=8))
    assert early.first_convergence_repeat == 3
    assert checked.first_convergence_repeat == 3
    assert checked.actual_repeats == 8
    assert checked.verification_complete
    assert checked.verification_repeats_completed == 5
    np.testing.assert_allclose(checked.first_convergence_filter, early.final_filter, atol=1e-12)
    np.testing.assert_allclose(checked.final_filter, uninterrupted.final_filter, atol=1e-12)
    np.testing.assert_allclose(checked.period_mses, uninterrupted.period_mses, atol=1e-12)
    assert np.isnan(checked.period_mse_deltas[0])
    expected = np.abs(np.diff(checked.period_mses)) / np.maximum(np.abs(checked.period_mses[:-1]), 1e-12)
    np.testing.assert_allclose(checked.period_mse_deltas[1:], expected)


def test_never_converged_does_not_spend_verification_budget():
    """未达到首次收敛时只使用搜索预算，首次快照必须保持 NaN。"""
    result = fx.run_fx_nlms(np.ones(16), np.array([.8]), np.ones(1),
                           short_config(coefficient_tolerance=1e-15, mse_tolerance=1e-15),
                           verification_repeats=5)
    assert result.actual_repeats == 3
    assert result.first_convergence_repeat == 0
    assert not result.verification_complete
    assert result.verification_repeats_completed == 0
    assert np.isnan(result.first_convergence_filter).all()
    assert result.failure_reason == "max_repeats_reached"


@pytest.mark.parametrize("last_disturbance, expected_status", [(100.0, 3), (1e200, 2)])
def test_verification_detects_relapse_and_nonfinite(last_disturbance, expected_status):
    """人为在首次收敛后改变扰动，确保复核失稳不会被首次成功掩盖。"""
    with np.errstate(over="ignore", invalid="ignore"):
        values = fx._run_kernel(
            np.ones(4), np.array([1., 1., 1., last_disturbance]), np.ones(4),
            np.ones(1), np.zeros(1), .1, 0, 0., 1e-12,
            1, 3, 1, .9, 1., 2, 1,
        )
    assert values[1] == expected_status
    assert values[2] == 4
    assert values[11] == 3  # 首次连续两个周期通过判据发生在第三周期。
    assert np.isfinite(values[12]).all()  # 首次快照仍然保留。
    if expected_status == 3:
        assert values[13] == 1


def test_mse_scaling_and_verification_argument_validation():
    """避免中间求和溢出，同时对真正超出 float64 的结果明确返回 inf。"""
    assert fx.finite_mse(np.full(100, 1e154)) == pytest.approx(1e308)
    assert np.isinf(fx.finite_mse(np.array([1e200])))
    for invalid in (-1, 1.5, True):
        with pytest.raises(ValueError, match="verification_repeats"):
            fx.run_fx_nlms(np.ones(16), np.ones(1), np.ones(1), short_config(),
                           verification_repeats=invalid)


def test_diagnostic_tables_and_snapshot_round_trip(tmp_path):
    """复核两份固定 W 的公平评分、首周期空定义以及 NPZ 快照可读性。"""
    x = np.random.default_rng(4).normal(size=16)
    p, s, cfg = np.array([.8]), np.array([1., .05]), short_config()
    result = fx.run_fx_nlms(x, p, s, cfg, verification_repeats=5)
    periods, summary = diagnostic_tables(result, cfg, x, p, s, 5)
    first_mse = np.mean((np.convolve(x, p)[:16] -
                        np.convolve(np.convolve(x, result.first_convergence_filter)[:16], s)[:16]) ** 2)
    assert summary["first_original_clip_mse"] == pytest.approx(first_mse)
    assert summary["verification_mse_improvement_fraction"] == pytest.approx(
        1 - result.original_clip_residual_mse / first_mse)
    assert [r["phase"] for r in periods] == ["search"] * 3 + ["verification"] * 5
    assert not periods[0]["mse_pass"]
    from dataclasses import asdict
    identity = {"record_index": 0, "candidate_index": 0, "record_id": "a",
                "sample_id": "train/a.wav", **asdict(cfg)}
    saved = save_diagnostic_result(tmp_path, (identity, periods, summary, result))
    with np.load(tmp_path / saved["filters_file"], allow_pickle=False) as data:
        np.testing.assert_array_equal(data["first_filter"], result.first_convergence_filter)
        np.testing.assert_array_equal(data["final_filter"], result.final_filter)
        assert json.loads(str(data["parameters_json"]))["mu"] == cfg.mu
    with (tmp_path / saved["trace_file"]).open(encoding="utf-8-sig") as handle:
        assert len(list(csv.DictReader(handle))) == 8


def test_sample_selection_rejects_missing_duplicates_and_ambiguity():
    """显式选择保持用户顺序，避免选到验证集或静默漏掉困难样本。"""
    records = [{"sample_id": name, "split": "train"} for name in ["a", "b"]]
    manifest = {"records": records + [{"sample_id": "c", "split": "test"}]}
    assert select_diagnostic_records(manifest, ["b", "a"]) == records[::-1]
    for names in (["a", "a"], ["c"], ["missing"]):
        with pytest.raises(ValueError):
            select_diagnostic_records(manifest, names)
    with pytest.raises(ValueError, match="exactly one"):
        select_diagnostic_records({"records": records + [records[0]]}, ["a"])


def test_cli_spawn_with_real_synthetic_files(tmp_path):
    """用临时 WAV、MAT 和 manifest 跑真实命令行及 spawn 进程，验证服务器工作流。"""
    import soundfile as sf
    import yaml
    from scipy.io import savemat
    from data.sfanc import inspect_sfanc
    from utils import load_config

    root = Path(__file__).resolve().parents[1]
    base = yaml.safe_load((root / "config.sfanc.waveconv128.yaml").read_text(encoding="utf-8"))
    for key, name in [("data_root", "noise"), ("manifest_file", "manifest.json"),
                      ("bank_file", "unused.pt"), ("output_dir", "results"),
                      ("checkpoint_file", "unused_model.pt")]:
        base[key] = str(tmp_path / name)
    for name, length, gain in [("primary", 512, .8), ("secondary", 256, 1.)]:
        path = tmp_path / f"{name}.mat"
        signal = np.zeros(length)
        signal[0] = gain
        savemat(path, {"path": signal, "fs": 16000})
        base["environments"][0][f"{name}_file"] = str(path)
    base["sfanc"]["expected_counts"] = {"train": 1, "validation": 1, "test": 1}
    for split in ("train", "validation", "test"):
        folder = tmp_path / "noise" / base["sfanc"]["split_dirs"][split]
        folder.mkdir(parents=True)
        sf.write(folder / "a.wav", np.random.default_rng(3).normal(0, .05, 16000),
                 16000, subtype="FLOAT")
    base_path = tmp_path / "base.yaml"
    base_path.write_text(yaml.safe_dump(base), encoding="utf-8")
    inspect_sfanc(load_config(base_path))
    cfg = yaml.safe_load((root / "config.fx_nlms_labeling.yaml").read_text(encoding="utf-8"))
    cfg["base_config"] = str(base_path)
    cfg["labeling"]["output_dir"] = str(tmp_path / "labels")
    cfg["fx_nlms"].update(min_repeats=1, stable_periods=1)
    cfg_path = tmp_path / "label.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg), encoding="utf-8")
    cmd = [sys.executable, "-m", "experiments.diagnose_fx_nlms", "--config", str(cfg_path),
           "--sample-ids", "train/a.wav", "--mu", ".01", "--tolerances", "10",
           "--max-repeats", "2", "--verification-repeats", "1", "--workers", "2"]
    dry = subprocess.run(cmd + ["--dry-run"], cwd=root, capture_output=True, text=True, timeout=60)
    assert dry.returncode == 0, dry.stdout + dry.stderr
    assert not (tmp_path / "labels").exists()
    completed = subprocess.run(cmd, cwd=root, capture_output=True, text=True, timeout=120)
    assert completed.returncode == 0, completed.stdout + completed.stderr
    reports = list((tmp_path / "labels" / "diagnostics").glob("*/diagnostic_summary.csv"))
    assert len(reports) == 1
    with reports[0].open(encoding="utf-8-sig") as handle:
        row = next(csv.DictReader(handle))
    assert row["error"] == ""
    assert row["first_convergence_repeat"] == "2"
    assert row["actual_repeats"] == "3"
    assert row["verification_complete"] == "True"
