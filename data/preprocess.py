"""Reference-only log-PSD features; statistics are estimated on TRAIN alone."""
from __future__ import annotations

import math
from numbers import Real

import torch
from torch import nn
from torch.nn import functional as F


def add_gaussian_observation_noise(observation, snr_db, *, generator=None):
    """为 [B,N] 网络观测独立生成高斯噪声，按每帧实测功率缩放到指定 SNR。"""
    if (not isinstance(observation, torch.Tensor) or observation.ndim != 2
            or min(observation.shape) <= 0 or not torch.is_floating_point(observation)):
        raise ValueError("Observation noise requires a nonempty floating-point [B,N] tensor.")
    if isinstance(snr_db, bool) or not isinstance(snr_db, Real) or not math.isfinite(snr_db):
        raise ValueError("observation_noise_snr_db must be a finite number or null.")
    if not torch.isfinite(observation).all():
        raise ValueError("Observation must be finite before adding noise.")
    # float64 保留低幅值波形的功率精度。返回值采用网络观测原有的数据类型。
    clean = observation.double()
    noise = torch.randn(clean.shape, dtype=clean.dtype, device=clean.device, generator=generator)
    signal_rms = clean.square().mean(-1, keepdim=True).sqrt()
    noise_rms = noise.square().mean(-1, keepdim=True).sqrt().clamp_min(torch.finfo(clean.dtype).tiny)
    amplitude_ratio = torch.pow(clean.new_tensor(10.0), -float(snr_db) / 20)
    augmented = (clean + noise * (signal_rms / noise_rms) * amplitude_ratio).to(observation.dtype)
    if not torch.isfinite(augmented).all():
        raise ValueError("Requested observation noise exceeds the supported numeric range.")
    return augmented


class LogSpectrum(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.n_fft = cfg["n_fft"]
        self.hop = cfg["hop_length"]
        self.bins = cfg["frequency_bins"]
        self.register_buffer("window", torch.hann_window(self.n_fft))

    def forward(self, waveform):
        if waveform.ndim != 2 or waveform.shape[-1] < self.n_fft:
            raise ValueError("Expected waveform [B,N] with N >= n_fft.")
        # center=False: no reflected future samples are created.
        value = torch.stft(waveform, self.n_fft, self.hop, window=self.window,
                           center=False, return_complex=True).abs().square()
        value = value / self.window.square().sum()
        value = F.adaptive_avg_pool1d(value.transpose(1, 2), self.bins)
        return torch.log(value.clamp_min(1e-12))  # [B, time_frames, feature_bins]
