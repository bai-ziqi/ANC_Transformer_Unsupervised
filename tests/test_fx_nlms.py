"""FxNLMS 标签算法的数值和接口约定。"""
from __future__ import annotations

import numpy as np
import pytest

from anc.fx_nlms import FxNLMSConfig, run_fx_nlms


# 构造短小测试参数，避免单元测试依赖 16,000 点真实数据。
def _config(**overrides):
    values = {
        "filter_length": 8,
        "block_samples": 64,
        "mu": 0.1,
        "delta_mode": "relative",
        "delta_value": 1e-8,
        "delta_floor": 1e-12,
        "max_repeats": 100,
        "min_repeats": 3,
        "coefficient_tolerance": 1e-7,
        "mse_tolerance": 1e-7,
        "stable_periods": 3,
    }
    values.update(overrides)
    return FxNLMSConfig(**values)


def test_fx_nlms_converges_and_returns_expected_shape():
    rng = np.random.default_rng(9)
    reference = rng.normal(size=64)
    result = run_fx_nlms(
        reference,
        np.array([0.8, -0.1]),
        np.array([1.0, 0.05]),
        _config(),
    )
    assert result.converged
    assert result.failure_reason == ""
    assert result.final_filter.shape == (8,)
    assert np.isfinite(result.final_filter).all()
    assert result.actual_repeats <= 100
    assert result.period_mses.size == result.actual_repeats


def test_fx_nlms_is_deterministic():
    rng = np.random.default_rng(13)
    reference = rng.normal(size=64)
    primary = np.array([0.7, -0.05])
    secondary = np.array([0.9, 0.03])
    first = run_fx_nlms(reference, primary, secondary, _config())
    second = run_fx_nlms(reference, primary, secondary, _config())
    np.testing.assert_array_equal(first.final_filter, second.final_filter)
    np.testing.assert_array_equal(first.period_mses, second.period_mses)


# 用可手算的两采样点案例验证次级路径包含当前控制输出，而不是延迟一个采样点。
def test_fx_nlms_uses_current_control_sample_in_secondary_path():
    config = FxNLMSConfig(
        filter_length=1,
        block_samples=2,
        mu=0.1,
        delta_mode="relative",
        delta_value=0.0,
        delta_floor=1e-12,
        max_repeats=1,
        min_repeats=1,
        coefficient_tolerance=1e-12,
        mse_tolerance=1e-12,
        stable_periods=1,
    )
    result = run_fx_nlms(
        np.ones(2),
        np.array([0.8]),
        np.array([1.0]),
        config,
    )

    # 第一点更新到 0.08；第二点的次级路径立即使用本次 0.08 控制量，
    # 因此误差为 0.8 - 0.08，滤波器再更新到 0.08 + 0.1 * 0.72 = 0.152。
    np.testing.assert_allclose(result.final_filter, np.array([0.152]))
    # 最终滤波器重新作用到原始两采样点时，每个点的残差均为 0.8 - 0.152。
    np.testing.assert_allclose(result.original_clip_residual_mse, (0.8 - 0.152) ** 2)


def test_fx_nlms_reports_unconverged_when_iterations_are_exhausted():
    rng = np.random.default_rng(21)
    reference = rng.normal(size=64)
    result = run_fx_nlms(
        reference,
        np.array([0.8]),
        np.array([1.0]),
        _config(mu=1e-6, max_repeats=1, min_repeats=1, stable_periods=1),
    )
    assert not result.converged
    assert result.failure_reason == "max_repeats_reached"


def test_fx_nlms_rejects_wrong_reference_length():
    with pytest.raises(ValueError, match="exactly 64"):
        run_fx_nlms(np.zeros(63), np.ones(1), np.ones(1), _config())


def test_fx_nlms_rejects_nonfinite_inputs():
    reference = np.zeros(64)
    reference[0] = np.nan
    with pytest.raises(ValueError, match="nonfinite"):
        run_fx_nlms(reference, np.ones(1), np.ones(1), _config())
