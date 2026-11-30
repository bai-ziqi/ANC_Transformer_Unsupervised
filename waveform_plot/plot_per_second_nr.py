"""手动填写 GFANC 和 ANC-Transformer 的逐秒 NR，绘制两条阶梯线。

每个数值对应一个完整的一秒区间；仅绘制已有结果，不加载模型，不重新计算 NR。
"""
from __future__ import annotations

import csv
from datetime import datetime
import json
import os
from pathlib import Path
import sys

sys.dont_write_bytecode = True

import numpy as np


# ====================== 在这里填写自己的结果 ======================
# 单位：dB。第 1 个数对应 [0, 1) s，第 2 个数对应 [1, 2) s，依此类推。
# 将数值以英文逗号分隔填入方括号，两组必须等长；保留真实的负值和 0。
# 不在模板中放置虚构性能数据；未填数据时脚本会明确提示。
GFANC_NR_DB = [
]

ANC_TRANSFORMER_NR_DB = [
]

# 若填写的第一项是 1–2 s（省略了启动秒），将 START_TIME_S 改为 1.0。
START_TIME_S = 0.0

# 默认图形设置：红色 GFANC、蓝色 ANC-Transformer，逐秒阶梯与参考图一致。
TITLE = "Noise Reduction Level"
GFANC_COLOR = "red"
TRANSFORMER_COLOR = "blue"
FIGSIZE = (6.4, 4.8)  # 英寸；与已有时域图的默认画布一致。
DPI = 300
Y_LIMITS = None  # 默认完整显示数据；如需统一纵轴，可填写 (-5, 20)。
# ==================================================================

SCRIPT_DIR = Path(__file__).resolve().parent


# 检查两组逐秒 NR 的数值与长度，拒绝空值和无穷值，但允许真实的负降噪量。
def validate_data(gfanc, transformer, start_time):
    arrays = []
    for label, values in (("GFANC_NR_DB", gfanc), ("ANC_TRANSFORMER_NR_DB", transformer)):
        array = np.asarray(values, dtype=np.float64)
        if array.ndim != 1 or not array.size:
            raise ValueError(f"请先在脚本顶部的 {label} 中填写一维逐秒 NR 数据（dB）。")
        if not np.isfinite(array).all():
            raise ValueError(f"{label} 包含 NaN 或 Inf，请填写完整的有限数值。")
        arrays.append(array)
    if arrays[0].size != arrays[1].size:
        raise ValueError("两种算法的逐秒 NR 数量必须一致，并且对应同一组时间区间。")
    if not np.isfinite(start_time) or start_time < 0:
        raise ValueError("START_TIME_S 必须为有限非负数。")
    edges = start_time + np.arange(arrays[0].size + 1, dtype=np.float64)
    return arrays[0], arrays[1], edges


# 检查绘图设置；固定纵轴若隐藏任何数据则报错，避免无提示地截掉负值或峰值。
def validate_plot_settings(gfanc, transformer):
    if not isinstance(DPI, int) or DPI <= 0:
        raise ValueError("DPI 必须为正整数。")
    size = np.asarray(FIGSIZE, dtype=np.float64)
    if size.shape != (2,) or not np.isfinite(size).all() or np.any(size <= 0):
        raise ValueError("FIGSIZE 必须为两个有限正数，单位为英寸。")
    if Y_LIMITS is not None:
        limits = np.asarray(Y_LIMITS, dtype=np.float64)
        if limits.shape != (2,) or not np.isfinite(limits).all() or limits[0] >= limits[1]:
            raise ValueError("Y_LIMITS 必须是递增的两个有限数值，或设为 None。")
        if min(gfanc.min(), transformer.min()) < limits[0] or max(gfanc.max(), transformer.max()) > limits[1]:
            raise ValueError("Y_LIMITS 会隐藏部分 NR 数据，请扩大范围或设为 None。")


# 配置服务器无界面绘图，并将 Matplotlib 缓存保存在脚本文件夹内部。
def load_plot_backend():
    cache_dir = SCRIPT_DIR / ".matplotlib"
    if not cache_dir.resolve().is_relative_to(SCRIPT_DIR.resolve()):
        raise ValueError("绘图缓存必须位于 waveform_plot 文件夹内。")
    os.environ["MPLCONFIGDIR"] = str(cache_dir)
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    return matplotlib, plt


# 在脚本所在文件夹内创建独立结果目录，重复运行时保留之前的图和数据。
def create_output_dir():
    output_dir = SCRIPT_DIR / "outputs" / ("per_second_nr_" + datetime.now().strftime("%Y%m%d_%H%M%S_%f"))
    if not output_dir.resolve().is_relative_to(SCRIPT_DIR.resolve()):
        raise ValueError("输出目录必须位于 waveform_plot 文件夹内。")
    output_dir.mkdir(parents=True, exist_ok=False)
    return output_dir


# 将一秒区间和原始 NR 一起存档，后续能核对每条阶梯对应的数值。
def save_data(output_dir, gfanc, transformer, edges):
    with (output_dir / "per_second_nr.csv").open("w", encoding="utf-8-sig", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(["start_time_s", "end_time_s", "GFANC_NR_dB", "ANC_Transformer_NR_dB"])
        writer.writerows(zip(edges[:-1], edges[1:], gfanc, transformer))


# 使用 N 个值和 N+1 个边界绘制阶梯；最后一秒完整延伸，端点不额外落回零。
def draw_figure(gfanc, transformer, edges, output_dir):
    mpl, plt = load_plot_backend()
    with plt.style.context("default"), mpl.rc_context({
        "font.family": "sans-serif", "font.sans-serif": ["DejaVu Sans"],
        "font.size": 12, "axes.titlesize": 13, "axes.labelsize": 12,
        "xtick.labelsize": 11, "ytick.labelsize": 11, "legend.fontsize": 11,
        "pdf.fonttype": 42, "svg.fonttype": "none", "text.usetex": False,
        "savefig.bbox": None, "figure.autolayout": False,
        "figure.constrained_layout.use": False,
    }):
        fig, ax = plt.subplots(figsize=FIGSIZE)
        try:
            fig.subplots_adjust(left=0.16, right=0.95, bottom=0.15, top=0.90)
            ax.stairs(gfanc, edges, baseline=None, color=GFANC_COLOR,
                      linewidth=1.5, label="GFANC")
            ax.stairs(transformer, edges, baseline=None, color=TRANSFORMER_COLOR,
                      linewidth=1.5, label="ANC-Transformer")
            ax.set_title(TITLE)
            ax.set_xlabel("Time (seconds)")
            ax.set_ylabel("Noise Reduction Level (dB)")
            ax.set_xlim(float(edges[0]), float(edges[-1]))
            # 10 秒图逐秒标记；长录音仅减少刻度标签，所有数据阶梯仍完整保留。
            tick_stride = max(1, int(np.ceil(gfanc.size / 10)))
            ticks = edges[::tick_stride]
            if ticks[-1] != edges[-1]:
                ticks = np.append(ticks, edges[-1])
            ax.set_xticks(ticks)
            if Y_LIMITS is not None:
                ax.set_ylim(Y_LIMITS)
            ax.grid(True, color="0.8", linewidth=0.8)
            ax.set_axisbelow(True)
            ax.legend(loc="best", frameon=True)
            for suffix in ("png", "pdf", "svg"):
                fig.savefig(output_dir / f"per_second_nr.{suffix}", dpi=DPI, bbox_inches=None)
            return {"xlim": list(ax.get_xlim()), "ylim": list(ax.get_ylim()),
                    "xticks": ax.get_xticks().tolist(), "matplotlib_version": mpl.__version__}
        finally:
            plt.close(fig)


# 读取顶部手填数组，校验后输出阶梯图、CSV 和绘图设置；不更改用户填写的 NR。
def main():
    gfanc, transformer, edges = validate_data(GFANC_NR_DB, ANC_TRANSFORMER_NR_DB, START_TIME_S)
    validate_plot_settings(gfanc, transformer)
    load_plot_backend()
    output_dir = create_output_dir()
    save_data(output_dir, gfanc, transformer, edges)
    figure_info = draw_figure(gfanc, transformer, edges, output_dir)
    metadata = {
        "data_source": "user-entered per-second NR values; no model inference",
        "interval_seconds": 1.0, "start_time_s": START_TIME_S,
        "interval_count": int(gfanc.size), "title": TITLE,
        "GFANC_NR_dB": gfanc.tolist(), "ANC_Transformer_NR_dB": transformer.tolist(),
        "colors": {"GFANC": GFANC_COLOR, "ANC-Transformer": TRANSFORMER_COLOR},
        "figure_inches": list(FIGSIZE), "png_dpi": DPI,
        "plot_type": "stairs", "averaging_applied": False, "smoothing_applied": False,
        "figure": figure_info,
    }
    (output_dir / "plot_settings.json").write_text(
        json.dumps(metadata, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    print(f"已绘制 {gfanc.size} 个一秒区间，结果保存在：{output_dir}")


if __name__ == "__main__":
    try:
        main()
    except ValueError as exc:
        raise SystemExit(str(exc)) from exc
