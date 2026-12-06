"""周期性 FxNLMS 教师标签算法。

本模块只负责信号处理和滤波系数求解，不处理配置文件、数据清单或标签文件。
输入的一秒参考噪声会被连续重复，直到滤波系数满足收敛条件。
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from anc.anc_simulator import causal_numpy, simulate_numpy


try:  # Numba 是批量标签生成的推荐加速后端。
    from numba import njit

    NUMBA_AVAILABLE = True
    NUMBA_IMPORT_ERROR = ""
except Exception as exc:  # 小规模单元测试仍可使用纯 Python 回退实现。
    njit = None
    NUMBA_AVAILABLE = False
    NUMBA_IMPORT_ERROR = f"{type(exc).__name__}: {exc}"


@dataclass(frozen=True)
class FxNLMSConfig:
    """描述一次 FxNLMS 标签求解所需的全部算法参数。"""

    filter_length: int
    block_samples: int
    mu: float
    delta_mode: str
    delta_value: float
    delta_floor: float
    max_repeats: int
    min_repeats: int = 1
    coefficient_tolerance: float = 1e-4
    mse_tolerance: float = 1e-4
    stable_periods: int = 3


@dataclass(frozen=True)
class FxNLMSResult:
    """保存 FxNLMS 的最终标签和用于审计的收敛诊断信息。"""

    final_filter: np.ndarray
    converged: bool
    failure_reason: str
    actual_repeats: int
    coefficient_delta: float
    final_period_mse: float
    initial_period_mse: float
    control_peak_abs: float
    period_mses: np.ndarray
    period_coefficient_deltas: np.ndarray
    original_clip_residual_mse: float
    original_clip_disturbance_mse: float
    # 每周期的 ΔM、完整条件是否通过；首周期的 ΔM 为 NaN。
    period_mse_deltas: np.ndarray
    period_condition_passes: np.ndarray
    # 0 表示从未达到首次收敛，相应的快照全为 NaN。
    first_convergence_repeat: int
    first_convergence_filter: np.ndarray
    # 完成复核不等于最优；还需检查违例次数、累计系数变化和残差改善。
    verification_repeats_completed: int
    verification_complete: bool
    verification_violations: int

    @property
    def relative_residual_mse(self) -> float:
        """返回原始一秒数据上相对于扰动能量的归一化残差。"""
        denominator = max(float(self.original_clip_disturbance_mse), 1e-30)
        return float(self.original_clip_residual_mse) / denominator

    def scalar_metadata(self) -> dict[str, object]:
        """输出适合写入标签元数据的标量字段。"""
        return {
            "converged": bool(self.converged),
            "failure_reason": str(self.failure_reason),
            "actual_repeats": int(self.actual_repeats),
            "coefficient_delta": float(self.coefficient_delta),
            "final_period_mse": float(self.final_period_mse),
            "initial_period_mse": float(self.initial_period_mse),
            "control_peak_abs": float(self.control_peak_abs),
            "original_clip_residual_mse": float(self.original_clip_residual_mse),
            "original_clip_disturbance_mse": float(self.original_clip_disturbance_mse),
            "relative_residual_mse": float(self.relative_residual_mse),
        }


# 检查 FxNLMS 参数是否满足基本物理和数值约束。
def validate_fx_nlms_config(config: FxNLMSConfig) -> None:
    if isinstance(config.filter_length, bool) or config.filter_length <= 0:
        raise ValueError("filter_length must be a positive integer.")
    if isinstance(config.block_samples, bool) or config.block_samples <= 0:
        raise ValueError("block_samples must be a positive integer.")
    if not np.isfinite(config.mu) or not 0 < config.mu < 2:
        raise ValueError("mu must be finite and in (0, 2).")
    if config.delta_mode not in ("relative", "absolute"):
        raise ValueError("delta_mode must be relative or absolute.")
    if not np.isfinite(config.delta_value) or config.delta_value < 0:
        raise ValueError("delta_value must be finite and nonnegative.")
    if not np.isfinite(config.delta_floor) or config.delta_floor <= 0:
        raise ValueError("delta_floor must be finite and positive.")
    if isinstance(config.max_repeats, bool) or config.max_repeats <= 0:
        raise ValueError("max_repeats must be a positive integer.")
    if isinstance(config.min_repeats, bool) or config.min_repeats <= 0:
        raise ValueError("min_repeats must be a positive integer.")
    if config.min_repeats > config.max_repeats:
        raise ValueError("min_repeats cannot exceed max_repeats.")
    if not np.isfinite(config.coefficient_tolerance) or config.coefficient_tolerance <= 0:
        raise ValueError("coefficient_tolerance must be finite and positive.")
    if not np.isfinite(config.mse_tolerance) or config.mse_tolerance <= 0:
        raise ValueError("mse_tolerance must be finite and positive.")
    if isinstance(config.stable_periods, bool) or config.stable_periods <= 0:
        raise ValueError("stable_periods must be a positive integer.")
    if config.stable_periods > config.max_repeats:
        raise ValueError("stable_periods cannot exceed max_repeats.")


# 构造一维、有限、实数数组；所有声学运算统一使用 float64。
def _real_vector(value, name: str) -> np.ndarray:
    array = np.asarray(value)
    if array.ndim != 1 or array.size == 0:
        raise ValueError(f"{name} must be a nonempty one-dimensional array.")
    if np.iscomplexobj(array) or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must contain real numeric values.")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values.")
    return array


# 纯 Python/Numba 共用的逐采样点 FxNLMS 内核。
def _fx_nlms_kernel(
    x_pad,
    d_ext,
    r_pad,
    secondary,
    initial_filter,
    mu,
    delta_mode_code,
    delta_value,
    delta_floor,
    block_samples,
    max_repeats,
    min_repeats,
    coefficient_tolerance,
    mse_tolerance,
    stable_periods,
    verification_repeats,
):
    """执行逐点 FxNLMS，并在每个完整周期结束后判断收敛。"""
    width = initial_filter.shape[0]
    path_length = secondary.shape[0]
    coefficient = initial_filter.copy()
    control_history = np.zeros(path_length, dtype=np.float64)
    control_history_index = 0
    # max_repeats 是首次收敛的搜索预算；复核预算额外预留，边界处收敛也能完整复核。
    total_repeats = max_repeats + verification_repeats
    period_mses = np.full(total_repeats, np.nan, dtype=np.float64)
    period_deltas = np.full(total_repeats, np.nan, dtype=np.float64)
    period_mse_deltas = np.full(total_repeats, np.nan, dtype=np.float64)
    period_passes = np.zeros(total_repeats, dtype=np.bool_)
    first_convergence_repeat = 0
    first_convergence_filter = np.full(width, np.nan, dtype=np.float64)
    verification_violations = 0
    previous_mse = np.inf
    stable_count = 0
    control_peak = 0.0
    status = 0
    actual_repeats = 0
    last_delta = np.inf
    last_mse = np.inf
    first_mse = np.nan

    for period_index in range(total_repeats):
        period_start = period_index * block_samples
        period_stop = period_start + block_samples
        before = coefficient.copy()
        squared_error_sum = 0.0

        for sample_index in range(period_start, period_stop):
            padded_index = sample_index + width - 1
            control_sample = 0.0
            reference_power = 0.0

            # 计算 u[n]=W^T*x[n]，同时累积 filtered-x 窗口能量。
            for tap_index in range(width):
                sample = x_pad[padded_index - tap_index]
                control_sample += coefficient[tap_index] * sample
                filtered_sample = r_pad[padded_index - tap_index]
                reference_power += filtered_sample * filtered_sample

            # 计算 a[n]=S*u[n]；control_history 只保存最近 S 长度个控制样本。
            anti_sample = 0.0
            history_index = control_history_index
            control_history[history_index] = control_sample
            for path_index in range(path_length):
                anti_sample += secondary[path_index] * control_history[history_index]
                history_index -= 1
                if history_index < 0:
                    history_index += path_length

            error_sample = d_ext[sample_index] - anti_sample
            squared_error_sum += error_sample * error_sample
            absolute_control = abs(control_sample)
            if absolute_control > control_peak:
                control_peak = absolute_control

            if delta_mode_code == 0:
                regularization = delta_value
            else:
                regularization = delta_value * reference_power
            if regularization < delta_floor:
                regularization = delta_floor
            denominator = reference_power + regularization
            update_scale = mu * error_sample / denominator if denominator > 0.0 else 0.0

            # 因果 FxNLMS 更新：W[n+1]=W[n]+mu*e[n]*r[n]/(r[n]^T*r[n]+delta)。
            for tap_index in range(width):
                coefficient[tap_index] += (
                    update_scale * r_pad[padded_index - tap_index]
                )

            control_history_index += 1
            if control_history_index == path_length:
                control_history_index = 0

        actual_repeats = period_index + 1
        period_mse = squared_error_sum / block_samples
        delta_energy = 0.0
        coefficient_energy = 0.0
        for tap_index in range(width):
            difference = coefficient[tap_index] - before[tap_index]
            delta_energy += difference * difference
            coefficient_energy += coefficient[tap_index] * coefficient[tap_index]
        coefficient_delta = np.sqrt(delta_energy) / max(np.sqrt(coefficient_energy), 1e-12)
        # 第一周期没有前一周期可比较，明确记为 NaN，不能通过稳定条件。
        mse_delta = np.nan
        if period_index > 0:
            mse_delta = abs(period_mse - previous_mse) / max(abs(previous_mse), 1e-12)
        period_mses[period_index] = period_mse
        period_deltas[period_index] = coefficient_delta
        period_mse_deltas[period_index] = mse_delta
        last_delta = coefficient_delta
        last_mse = period_mse
        if period_index == 0:
            first_mse = period_mse

        finite = True
        for tap_index in range(width):
            if not np.isfinite(coefficient[tap_index]):
                finite = False
                break
        if not finite or not np.isfinite(period_mse):
            status = 2
            break

        condition_pass = (
            actual_repeats >= min_repeats
            and np.isfinite(coefficient_delta) and np.isfinite(mse_delta)
            and coefficient_delta < coefficient_tolerance and mse_delta < mse_tolerance
        )
        period_passes[period_index] = condition_pass
        if condition_pass:
            stable_count += 1
        else:
            stable_count = 0
        if first_convergence_repeat == 0 and stable_count >= stable_periods:
            first_convergence_repeat = actual_repeats
            first_convergence_filter = coefficient.copy()

        # 复核阶段继续逐点更新，所有路径状态保持连续；失败后也不重新计时。
        if first_convergence_repeat > 0:
            if actual_repeats > first_convergence_repeat and not condition_pass:
                verification_violations += 1
            if actual_repeats >= first_convergence_repeat + verification_repeats:
                status = 1 if verification_violations == 0 else 3
                break
        elif actual_repeats >= max_repeats:
            break
        previous_mse = period_mse

    return (
        coefficient,
        status,
        actual_repeats,
        last_delta,
        last_mse,
        first_mse,
        control_peak,
        period_mses,
        period_deltas,
        period_mse_deltas,
        period_passes,
        first_convergence_repeat,
        first_convergence_filter,
        verification_violations,
    )


# 在 Numba 可用时编译逐点内核；导入阶段不触发 JIT 编译。
if NUMBA_AVAILABLE:
    _COMPILED_FX_NLMS_KERNEL = njit(cache=False, fastmath=False, nogil=True)(_fx_nlms_kernel)
else:
    _COMPILED_FX_NLMS_KERNEL = None


# 选择编译内核或纯 Python 回退内核。
def _run_kernel(*args):
    if _COMPILED_FX_NLMS_KERNEL is None:
        return _fx_nlms_kernel(*args)
    return _COMPILED_FX_NLMS_KERNEL(*args)


def finite_mse(signal) -> float:
    """通过缩放计算 MSE，避免平方/求和的中间溢出；不可表示的结果明确返回 inf。"""
    signal = np.asarray(signal, dtype=np.float64)
    if not np.isfinite(signal).all():
        return float("inf")
    peak = float(np.max(np.abs(signal)))
    if peak == 0.0:
        return 0.0
    rms = peak * np.sqrt(np.mean((signal / peak) ** 2))
    if rms > np.sqrt(np.finfo(np.float64).max):
        return float("inf")
    return float(rms * rms)


def fixed_filter_residual_mse(reference, disturbance, coefficient, secondary) -> float:
    """固定一份滤波器，从零路径状态评估同一原始片段；非有限结果不会伪装成零。"""
    if not np.isfinite(coefficient).all():
        return float("inf")
    with np.errstate(over="ignore", invalid="ignore"):
        outcome = simulate_numpy(reference, disturbance, coefficient, secondary, context=0)
    return finite_mse(outcome["residual"])


# 对一条一秒噪声重复运行 FxNLMS，并返回最终 1024 点教师标签。
def run_fx_nlms(
    reference,
    primary,
    secondary,
    config: FxNLMSConfig,
    initial_filter=None,
    *,
    verification_repeats: int = 0,
) -> FxNLMSResult:
    """执行周期性 FxNLMS；默认首次收敛即停止，诊断模式可额外连续复核若干周期。"""
    validate_fx_nlms_config(config)
    if (isinstance(verification_repeats, bool)
            or not isinstance(verification_repeats, (int, np.integer))
            or verification_repeats < 0):
        raise ValueError("verification_repeats must be a nonnegative integer.")
    reference = _real_vector(reference, "reference")
    primary = _real_vector(primary, "primary")
    secondary = _real_vector(secondary, "secondary")
    if reference.size != config.block_samples:
        raise ValueError(
            f"reference must contain exactly {config.block_samples} samples; got {reference.size}."
        )
    if initial_filter is None:
        coefficient = np.zeros(config.filter_length, dtype=np.float64)
    else:
        coefficient = _real_vector(initial_filter, "initial_filter")
        if coefficient.size != config.filter_length:
            raise ValueError(
                f"initial_filter must contain {config.filter_length} taps; got {coefficient.size}."
            )

    extended_reference = np.tile(reference, config.max_repeats + verification_repeats)
    disturbance = causal_numpy(extended_reference, primary)
    filtered_reference = causal_numpy(extended_reference, secondary)
    x_pad = np.pad(extended_reference, (config.filter_length - 1, 0))
    r_pad = np.pad(filtered_reference, (config.filter_length - 1, 0))
    delta_mode_code = 0 if config.delta_mode == "absolute" else 1

    (
        final_filter,
        status,
        actual_repeats,
        coefficient_delta,
        final_period_mse,
        initial_period_mse,
        control_peak_abs,
        period_mses,
        period_deltas,
        period_mse_deltas,
        period_passes,
        first_convergence_repeat,
        first_convergence_filter,
        verification_violations,
    ) = _run_kernel(
        x_pad,
        disturbance,
        r_pad,
        secondary,
        coefficient,
        float(config.mu),
        int(delta_mode_code),
        float(config.delta_value),
        float(config.delta_floor),
        int(config.block_samples),
        int(config.max_repeats),
        int(config.min_repeats),
        float(config.coefficient_tolerance),
        float(config.mse_tolerance),
        int(config.stable_periods),
        int(verification_repeats),
    )

    # 最终标签仍要在原始未拼接的一秒信号上做一次声学仿真，供标签审计使用。
    original_disturbance = causal_numpy(reference, primary)
    original_residual_mse = fixed_filter_residual_mse(
        reference, original_disturbance, final_filter, secondary,
    )
    original_disturbance_mse = finite_mse(original_disturbance)
    # 诊断指标非有限时，不把该结果当成可用的收敛标签。
    if not np.isfinite(original_residual_mse) or not np.isfinite(original_disturbance_mse):
        status = 2
    failure_reason = {
        0: "max_repeats_reached", 1: "", 2: "nonfinite_solution",
        3: "verification_condition_violated",
    }[int(status)]

    useful_periods = period_mses[:actual_repeats].copy()
    useful_deltas = period_deltas[:actual_repeats].copy()
    return FxNLMSResult(
        final_filter=np.asarray(final_filter, dtype=np.float64),
        converged=bool(status == 1),
        failure_reason=failure_reason,
        actual_repeats=int(actual_repeats),
        coefficient_delta=float(coefficient_delta),
        final_period_mse=float(final_period_mse),
        initial_period_mse=float(initial_period_mse),
        control_peak_abs=float(control_peak_abs),
        period_mses=useful_periods,
        period_coefficient_deltas=useful_deltas,
        original_clip_residual_mse=original_residual_mse,
        original_clip_disturbance_mse=original_disturbance_mse,
        period_mse_deltas=period_mse_deltas[:actual_repeats].copy(),
        period_condition_passes=period_passes[:actual_repeats].copy(),
        first_convergence_repeat=int(first_convergence_repeat),
        first_convergence_filter=first_convergence_filter.copy(),
        verification_repeats_completed=(
            int(actual_repeats - first_convergence_repeat) if first_convergence_repeat else 0
        ),
        verification_complete=bool(
            verification_repeats > 0 and first_convergence_repeat > 0
            and actual_repeats == first_convergence_repeat + verification_repeats
            and status in (1, 3)
        ),
        verification_violations=int(verification_violations),
    )
