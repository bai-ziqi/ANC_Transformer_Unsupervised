"""数值验证与绘图检查；所有测试数据仅用于验证，不代表模型实际性能。"""
from __future__ import annotations

import importlib.util
import json
from pathlib import Path
import struct
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.dont_write_bytecode = True

import numpy as np

import plot_streaming_waveform as plotting


# 生成明确标记的解析测试信号、短 FIR 和两次预测结果，用于独立核对时序。
def fixture_data():
    n = 2 * plotting.SAMPLE_RATE + 51
    t = np.arange(n, dtype=np.float64)
    x = 0.2 * np.sin(t / 13.0) + 0.07 * np.cos(t / 31.0) + 0.03
    prior = np.array([0.3, -0.1, 0.05])
    predicted = [np.array([0.1, 0.2, -0.05]), np.array([-0.2, 0.04, 0.08])]
    primary = np.array([0.2, -0.1, 0.4, 0.03, 0.01])
    secondary = np.array([0.6, 0.1, -0.04, 0.02])
    return x, prior, predicted, primary, secondary


# 构建记录输入帧的测试预测器，验证模型确实只看到已经完整收集的一秒波形。
def fixture_predictor(predicted):
    calls = []

    # 每收到一个完整帧就返回预先定义的系数，并保留该帧副本供断言使用。
    def predict(frame):
        calls.append(frame.copy())
        return predicted[len(calls) - 1]

    return predict, calls


# 独立参考以全零 FIR 启动，再按生效区间选取完整输入的卷积结果，完全不复用流式 FIR。
def reference_signals(x, prior, predicted, primary, secondary):
    n = x.size
    control = np.empty_like(x)
    for frame_index, coefficients in enumerate([np.zeros_like(prior), *predicted]):
        start = frame_index * plotting.SAMPLE_RATE
        stop = min(start + plotting.SAMPLE_RATE, n)
        control[start:stop] = np.convolve(x, coefficients)[:n][start:stop]
    d = np.convolve(x, primary)[:n]
    anti = np.convolve(control, secondary)[:n]
    return {"reference": x, "disturbance": d, "control": control,
            "anti_noise": anti, "residual": d - anti}


class StreamingWaveformTests(unittest.TestCase):
    # 逐项比较独立卷积、不同块长、跨秒状态、完整观测帧以及 51 点尾段。
    def test_continuity_switches_and_partition_invariance(self):
        x, prior, predicted, primary, secondary = fixture_data()
        expected = reference_signals(x, prior, predicted, primary, secondary)
        for block_samples in (73, 128, plotting.SAMPLE_RATE, x.size):
            with self.subTest(block_samples=block_samples):
                predict, calls = fixture_predictor(predicted)
                actual = plotting.replay_stream(x, predict, prior, primary, secondary, block_samples)
                self.assertEqual(len(calls), 2)
                first_second = slice(0, plotting.SAMPLE_RATE)
                np.testing.assert_array_equal(actual["control"][first_second], np.zeros(plotting.SAMPLE_RATE))
                np.testing.assert_array_equal(actual["anti_noise"][first_second], np.zeros(plotting.SAMPLE_RATE))
                np.testing.assert_array_equal(actual["residual"][first_second], actual["disturbance"][first_second])
                self.assertEqual(plotting.energy_metrics(actual, first_second)["nr_db"], 0.0)
                self.assertNotEqual(actual["control"][plotting.SAMPLE_RATE], 0.0)
                for i, frame in enumerate(calls):
                    np.testing.assert_array_equal(
                        frame, x[i * plotting.SAMPLE_RATE:(i + 1) * plotting.SAMPLE_RATE].astype(np.float32)
                    )
                for key in plotting.SIGNAL_KEYS:
                    self.assertEqual(actual[key].size, x.size)
                    np.testing.assert_allclose(actual[key], expected[key], rtol=1e-12, atol=1e-12)

    # 短于一秒时始终没有控制输出，且不能通过补零触发一次模型预测。
    def test_short_audio_uses_zero_filter(self):
        x, prior, predicted, primary, secondary = fixture_data()
        x = x[:711]
        predict, calls = fixture_predictor(predicted)
        signals = plotting.replay_stream(x, predict, prior, primary, secondary, 128)
        self.assertEqual(calls, [])
        np.testing.assert_array_equal(signals["control"], np.zeros(x.size))
        np.testing.assert_array_equal(signals["residual"], signals["disturbance"])

    # 恰好一秒时虽然产生首个预测，但该预测不得回头影响已完成的首秒输出。
    def test_exact_second_does_not_use_future_filter(self):
        x, prior, predicted, primary, secondary = fixture_data()
        x = x[:plotting.SAMPLE_RATE]
        predict, calls = fixture_predictor(predicted)
        signals = plotting.replay_stream(x, predict, prior, primary, secondary, 333)
        self.assertEqual(len(calls), 1)
        np.testing.assert_array_equal(signals["control"], np.zeros(x.size))
        np.testing.assert_array_equal(signals["residual"], signals["disturbance"])

    # 检查残差恒等式及能量比方向；完美抵消与静音触发数值下限时必须有标记。
    def test_validation_and_nr(self):
        x, prior, predicted, primary, secondary = fixture_data()
        signals = reference_signals(x, prior, predicted, primary, secondary)
        plotting.validate_signals(signals)
        simple = {"disturbance": np.ones(16), "residual": np.full(16, 0.5)}
        metrics = plotting.energy_metrics(simple, slice(None))
        self.assertAlmostEqual(metrics["nr_db"], 10 * np.log10(4), places=12)
        self.assertFalse(metrics["energy_floor_applied"])
        simple["residual"][:] = 0
        self.assertTrue(plotting.energy_metrics(simple, slice(None))["energy_floor_applied"])
        self.assertIsNone(plotting.energy_metrics(simple, slice(16, 16)))
        signals["residual"][0] += 1
        with self.assertRaises(ValueError):
            plotting.validate_signals(signals)

    # 时间窗口只映射采样点索引；越界空窗口被拒绝，左侧负边距不丢失起始点。
    def test_display_window(self):
        window = plotting.display_slice(32_051, [1.0, 2.0])
        self.assertEqual((window.start, window.stop), (16_000, 32_001))
        window = plotting.display_slice(32_051, [-0.5, 2.5])
        self.assertEqual((window.start, window.stop), (0, 32_051))
        with self.assertRaises(ValueError):
            plotting.display_slice(32_051, [3, 4])

    # 检查固定刻度与参数默认值，确保画图用的检查点及路径没有误接其他实验。
    def test_defaults_and_ticks(self):
        args = plotting.parse_args(["--wav", "test.wav"])
        self.assertEqual(str(args.checkpoint).replace("\\", "/"), plotting.DEFAULT_CHECKPOINT)
        self.assertEqual(args.block_samples, 128)
        self.assertEqual(args.dpi, 100)
        np.testing.assert_allclose(plotting.fixed_ticks((-0.5, 10.5), 2), [0, 2, 4, 6, 8, 10])
        with self.assertRaises(ValueError):
            plotting.fixed_ticks((0, 10), 0.001)

    # 旧先验启动存档往返后逐点一致，重绘不得偷偷改成零启动或篡改来源记录。
    def test_npz_round_trip(self):
        x, prior, predicted, primary, secondary = fixture_data()
        signals = reference_signals(x, prior, predicted, primary, secondary)
        # 独立构造旧版先验启动结果，含其在次级路径中留下的跨秒影响。
        signals["control"][:plotting.SAMPLE_RATE] = np.convolve(x, prior)[:plotting.SAMPLE_RATE]
        signals["anti_noise"] = np.convolve(signals["control"], secondary)[:x.size]
        signals["residual"] = signals["disturbance"] - signals["anti_noise"]
        root = plotting.SCRIPT_DIR / ".validation"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as work:
            path = Path(work) / "signals.npz"
            np.savez_compressed(path, format_version=1, sample_rate=16_000,
                                provenance_json=json.dumps({"test_fixture_only": True,
                                                            "startup_filter": "Wiener prior"}), **signals)
            restored, provenance = plotting.load_saved_signals(path)
            self.assertTrue(provenance["test_fixture_only"])
            self.assertEqual(provenance["startup_filter"], "Wiener prior")
            for key in plotting.SIGNAL_KEYS:
                np.testing.assert_array_equal(restored[key], signals[key])

    # 有 Matplotlib 时执行完整重绘入口，核对图片像素、PDF、窗口记录和输出位置。
    @unittest.skipUnless(importlib.util.find_spec("matplotlib"), "本机未安装 Matplotlib")
    def test_render_and_replot_entry(self):
        x, prior, predicted, primary, secondary = fixture_data()
        signals = reference_signals(x, prior, predicted, primary, secondary)
        root = plotting.SCRIPT_DIR / ".validation"
        root.mkdir(exist_ok=True)
        with tempfile.TemporaryDirectory(dir=root) as work:
            work = Path(work)
            source = work / "test_signals.npz"
            np.savez_compressed(source, format_version=1, sample_rate=16_000,
                                provenance_json=json.dumps({"test_fixture_only": True,
                                                            "startup_filter": "zero FIR"}), **signals)
            with patch.object(plotting, "SCRIPT_DIR", work):
                plotting.main(["--from-npz", str(source), "--xlim", "0", "2",
                               "--ylim", "-0.001", "0.001", "--xtick-step", "1",
                               "--title", "Validation fixture only"])
            runs = list((work / "outputs").iterdir())
            self.assertEqual(len(runs), 1)
            run = runs[0]
            png = (run / "waveform.png").read_bytes()
            self.assertEqual(struct.unpack(">II", png[16:24]), (640, 480))
            self.assertTrue((run / "waveform.pdf").read_bytes().startswith(b"%PDF"))
            report = json.loads((run / "run.json").read_text(encoding="utf-8"))
            self.assertEqual(report["status"], "complete")
            self.assertEqual(report["figure"]["display_samples"], 32_001)
            self.assertGreater(report["figure"]["hidden_by_ylim"]["disturbance"], 0)
            self.assertEqual(report["metrics"]["full_recording"]["samples"], x.size)
            self.assertTrue(report["provenance"]["test_fixture_only"])
            self.assertEqual(report["provenance"]["startup_filter"], "zero FIR")
            self.assertEqual(report["metrics"]["startup_first_second"]["nr_db"], 0.0)
            restored, _ = plotting.load_saved_signals(run / "signals.npz")
            np.testing.assert_array_equal(restored["reference"], x)


if __name__ == "__main__":
    unittest.main(verbosity=2)
