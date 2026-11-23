"""16 kHz 单声道 ANC 流式推理。每条连续音频使用一个控制器，按时间顺序调用 process_block。"""
from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from typing import Callable

import numpy as np


# 校验单声道波形或 FIR 系数，统一以 float64 执行声学卷积。
def _vector(value, name):
    array = np.asarray(value)
    if array.ndim != 1 or not array.size or array.dtype.kind not in "fiu":
        raise ValueError(f"{name} must be a nonempty, real, one-dimensional array.")
    array = np.asarray(array, dtype=np.float64)
    if not np.isfinite(array).all():
        raise ValueError(f"{name} contains nonfinite values.")
    return array


# 用最近 K-1 个真实输入补足块首，再以当前系数计算本块；换系数后仍可复用这段输入历史。
class _StreamingFIR:
    # 每条独立信号流从零历史起步，保存系数副本以免调用方修改。
    def __init__(self, coefficients):
        self.coefficients = _vector(coefficients, "FIR coefficients").copy()
        self.history = np.zeros(len(self.coefficients) - 1)

    # valid 卷积恰好返回与新输入等长的输出，历史按时间从早到晚排列。
    def process(self, samples):
        extended = np.concatenate((self.history, samples))
        output = np.convolve(extended, self.coefficients, mode="valid")
        if self.history.size:
            self.history[:] = extended[-self.history.size:]
        return output


class StreamingController:
    """单音频线程调用。实时模式后台预测；realtime=False 用于无计算延迟的离线逐帧回放。"""

    FRAME_SAMPLES = 16_000
    # 即使调用方一次传入多秒波形，也在小块边界检查是否已有新的 FIR。
    MAX_BLOCK_SAMPLES = 128

    # 先验直接充当启动 FIR。可选 S 模拟抗噪声，再提供 P 即可计算连续扰动和残差。
    def __init__(self, predict_filter: Callable[[np.ndarray], np.ndarray], prior_filter, *,
                 secondary_path=None, primary_path=None, realtime=True):
        if primary_path is not None and secondary_path is None:
            raise ValueError("Residual simulation requires both primary_path and secondary_path.")
        self._predict = predict_filter
        self._control = _StreamingFIR(prior_filter)
        self._secondary = _StreamingFIR(secondary_path) if secondary_path is not None else None
        self._primary = _StreamingFIR(primary_path) if primary_path is not None else None
        self._frame = np.empty(self.FRAME_SAMPLES, dtype=np.float32)
        self._filled = 0
        self._frame_index = 0
        self._executor = ThreadPoolExecutor(max_workers=1) if realtime else None
        self._future = None
        self._pending = None
        self._closed = False
        self.active_frame = None  # None 表示环境先验；第一个观测帧的编号为 0。
        self.samples_processed = 0
        self.last_switch_sample = None  # 新系数生效的第一个采样点，从 0 起算。
        self.skipped_frames = 0

    # 从 v6 权重和匹配的环境先验库恢复模型。部署机只需这两份文件，无需加载训练 WAV。
    @classmethod
    def from_checkpoint(cls, checkpoint_file, bank_file, environment_id, *,
                        device="auto", simulate_paths=False, realtime=True):
        import torch
        from models.anc_transformer import ANCTransformer
        from utils import device_for, load_torch, sha256

        checkpoint = load_torch(checkpoint_file)
        if checkpoint.get("format_version") != 6 or checkpoint.get("frame_samples") != cls.FRAME_SAMPLES:
            raise ValueError("Expected a format-6 checkpoint trained on 16000-sample frames.")
        if checkpoint["bank_sha256"] != sha256(bank_file):
            raise ValueError("Prior bank does not match the checkpoint.")
        cfg = checkpoint["config"]
        bank = load_torch(bank_file)
        if cfg["sample_rate"] != 16000 or bank.get("format_version") != 3:
            raise ValueError("Expected a 16 kHz model and a format-3 prior bank.")
        if environment_id not in bank["environment_ids"]:
            raise ValueError(f"Unknown environment {environment_id!r}; available: {bank['environment_ids']}")
        index = bank["environment_ids"].index(environment_id)
        state = checkpoint["model_state"]
        bank["normalizer"] = None
        if cfg["features"].get("input_mode", "log_spectrum") == "log_spectrum":
            bank["normalizer"] = {"mean": state["encoder.feature_mean"], "std": state["encoder.feature_std"]}
        inference_device = device_for(device)
        model = ANCTransformer(cfg, bank)
        model.load_state_dict(state, strict=True)
        model.to(inference_device).eval()
        prior = bank["prior_filters"][index]
        model_prior = prior.to(inference_device, dtype=torch.float32)

        # 推理模式在实际执行前向的线程内开启；每次都使用训练时定义的固定环境先验作条件。
        @torch.inference_mode()
        def predict_filter(frame):
            observation = torch.from_numpy(frame).unsqueeze(0).to(inference_device)
            return model(observation, prior_filter=model_prior)["filter"][0].cpu().numpy()

        return cls(predict_filter, prior.numpy(), realtime=realtime,
                   secondary_path=bank["secondary_paths"][index].numpy() if simulate_paths else None,
                   primary_path=bank["primary_paths"][index].numpy() if simulate_paths else None)

    # 预测完成后检查输出，再把新 FIR 交给控制通道。仅在音频线程切换系数。
    def _activate(self, frame_index, coefficients):
        coefficients = _vector(coefficients, "predicted FIR")
        if coefficients.shape != self._control.coefficients.shape:
            raise ValueError("Predicted FIR and prior must have the same number of taps.")
        self._control.coefficients = coefficients.copy()
        self.active_frame = frame_index
        self.last_switch_sample = self.samples_processed

    # 在块边界领取已完成的结果；后台最多一帧正在计算、一帧排队，避免旧帧无限积压。
    def _poll_prediction(self):
        if self._future is not None and self._future.done():
            self._activate(self._running_frame, self._future.result())
            self._future = None
        if self._future is None and self._pending is not None:
            self._running_frame, frame = self._pending
            self._pending = None
            self._future = self._executor.submit(self._predict, frame)

    # 完整帧用独立副本交给网络，随后即可重新使用帧缓冲区。过载时优先保留最新待算帧。
    def _finish_frame(self):
        frame = self._frame.copy()
        if self._executor is None:
            self._activate(self._frame_index, self._predict(frame))
        else:
            if self._pending is not None:
                self.skipped_frames += 1
            self._pending = (self._frame_index, frame)
            self._poll_prediction()
        self._frame_index += 1
        self._filled = 0

    # 输入任意长度的连续单声道块，输出等长 control；配置声学路径后还返回相应仿真信号。
    def process_block(self, reference):
        if self._closed:
            raise RuntimeError("This controller is closed.")
        x = _vector(reference, "reference")
        control = np.empty_like(x)
        start = 0
        while start < x.size:
            self._poll_prediction()
            count = min(x.size - start, self.FRAME_SAMPLES - self._filled, self.MAX_BLOCK_SAMPLES)
            stop = start + count
            piece = x[start:stop]
            control[start:stop] = self._control.process(piece)
            self._frame[self._filled:self._filled + count] = piece
            self._filled += count
            self.samples_processed += count
            if self._filled == self.FRAME_SAMPLES:
                self._finish_frame()
            start = stop

        result = {"control": control}
        if self._secondary is not None:
            result["anti_noise"] = self._secondary.process(control)
        if self._primary is not None:
            result["disturbance"] = self._primary.process(x)
            result["residual"] = result["disturbance"] - result["anti_noise"]
        return result

    # 音频流结束后释放后台线程；不足一秒的尾段已用当前 FIR 处理，无需补零预测。
    def close(self):
        self._closed = True
        self._pending = None
        if self._executor is not None:
            self._executor.shutdown(wait=True)

    # 支持 with 语句，在多块连续处理中复用同一个实例。
    def __enter__(self):
        return self

    # 离开 with 块后关闭工作线程。
    def __exit__(self, exc_type, exc_value, traceback):
        self.close()
