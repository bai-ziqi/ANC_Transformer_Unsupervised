"""教师声学复核测试：使用独立时域卷积验证指标和标签过滤。"""
import json

import numpy as np
import pytest
from scipy.signal import lfilter

from test_sfanc import sfanc_config
from test_supervised import write_teachers
from data.sfanc import inspect_sfanc
from experiments.evaluate_fx_nlms_labels import evaluate_labels, score_teacher, summarize_teachers


def test_teacher_scoring_against_independent_filtering():
    """比较独立 lfilter 结果，确保符号、启动状态和整帧评分一致。"""
    x = np.random.default_rng(73).normal(size=16000)
    w = np.array([0.0, 0.8, -0.2])
    s = np.array([0.7, 0.1])
    p = np.convolve(s, w)
    prediction = w * 0.75
    d = lfilter(p, [1], x)
    e = d - lfilter(s, [1], lfilter(prediction, [1], x))
    metrics = score_teacher(x, prediction, p, s)
    assert metrics["status"] == "ok"
    assert metrics["residual_mse"] == pytest.approx(np.mean(e ** 2))
    assert metrics["broadband_nr_db"] == pytest.approx(10 * np.log10(16))
    assert score_teacher(x, np.zeros_like(w), p, s)["broadband_nr_db"] == pytest.approx(0)
    assert score_teacher(x, -w, p, s)["broadband_nr_db"] == pytest.approx(-10 * np.log10(4))
    assert score_teacher(x, w, p, s)["broadband_nr_db"] > 100


def test_degenerate_samples_are_not_counted_as_success():
    """静音和数值异常单列，统计分母不偷偷缩小；JSON 不写入 NaN/Inf。"""
    silent = score_teacher(np.zeros(20), [1], [1], [1])
    broken = score_teacher(np.full(20, 1e200), [1], [1], [1])
    assert silent["status"] == "negligible_disturbance"
    assert broken["status"] == "nonfinite_simulation"
    good = score_teacher(np.ones(20), [0.5], [1], [1])
    summary = summarize_teachers([silent, broken, good])
    assert summary["scored_records"] == 1
    assert summary["positive_nr_fraction_all_evaluated"] == pytest.approx(1 / 3)
    json.dumps(summary, allow_nan=False)


def test_teacher_evaluation_without_network_or_prior_bank(sfanc_config, tmp_path):
    """复用真实 manifest/NPZ 格式；不构建网络或先验库，也能验证标签。"""
    manifest = inspect_sfanc(sfanc_config)
    write_teachers(sfanc_config, manifest, tmp_path / "labels")
    output = tmp_path / "evaluation"
    report = evaluate_labels(sfanc_config, ["train", "validation"], output)
    train = report["splits"]["train"]
    assert train["evaluated_records"] == 1
    assert train["teacher_provenance"]["excluded_records"] == 1
    assert train["worst_scored_records"][0]["record_id"] == manifest["records"][0]["record_id"]
    assert (output / "train_episodes.csv").is_file()
    assert json.loads((output / "summary.json").read_text())["splits"]["validation"]["scored_records"] == 1
    with pytest.raises(FileExistsError):
        evaluate_labels(sfanc_config, ["train"], output)
