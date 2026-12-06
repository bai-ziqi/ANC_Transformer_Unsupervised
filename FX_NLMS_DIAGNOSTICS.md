# FxNLMS 收敛诊断实验

这个入口用于判断停止条件是否合理，不生成正式训练标签，也不自动选出“最优参数”。
普通 `calibrate_fx_nlms` 和 `build_fx_nlms_labels` 默认仍在首次收敛时停止。

## 1. 运行方式

在服务器项目根目录、原 Python 环境中运行。基础配置中的 WAV、P/S 和 manifest 路径需要有效。

```bash
# 只核对样本和参数，不计算、不创建输出目录
python -m experiments.diagnose_fx_nlms \
  --config config.fx_nlms_labeling.yaml \
  --sample-list fx_nlms_diagnostic_samples.json \
  --dry-run

# 正式进行小规模诊断
python -m experiments.diagnose_fx_nlms \
  --config config.fx_nlms_labeling.yaml \
  --sample-list fx_nlms_diagnostic_samples.json \
  --mu 0.005 0.01 \
  --delta-value 0.000001 \
  --tolerances 0.0001 0.001 \
  --max-repeats 300 \
  --verification-repeats 50 \
  --workers 8
```

默认清单包含上一轮的 10 条样本，以及 4 条此前系数变化较慢或容易失稳的窄带样本。
共 14 条样本 × 2 个步长 × 2 档阈值 = **56 个任务**。
清单中的值必须与 manifest 的完整 `sample_id` 一致；找不到就报错，不会静默替换样本。
也可以编辑 JSON 数组，或者用 `--sample-ids train/某条.wav train/另一条.wav` 指定小批量样本。

这里的 `--tolerances 0.0001 0.001` 会形成两组候选：

| 候选 | 系数阈值 | MSE 相对变化阈值 |
|---|---:|---:|
| 严格 | 0.0001 | 0.0001 |
| 放宽 | 0.001 | 0.001 |

本入口的步长、delta_value、重复上限和两项阈值以命令行参数为准，**不使用 YAML 的 calibration 网格**。
`delta_mode`、`delta_floor`、`min_repeats`、`stable_periods`、FIR 长度与路径设置继承 YAML。
建议继续保留 `relative` 模式、最少 3 周期、连续 3 周期通过判据。

## 2. 搜索和复核的执行顺序

每条样本、每组参数都从零 W 和零历史启动；原始一秒信号完整重复。
每个采样点更新 W，每个一秒周期记录 M_q、ΔW_q、ΔM_q。

```text
在 300 周期内寻找首次连续满足判据的时刻 q*
  找到：保存 W_first，继续原来的状态运行 50 周期，保存 W_final
  未找到：第 300 周期停止，first_convergence_repeat=0
```

复核预算额外计算：q*=300 时仍运行到第 350 周期；q*=120 时运行到第 170 周期。
复核中即使再次不满足条件，也继续观察到 q*+50，不重新开始计时。
如果发现系数或残差非有限则提前终止，并记录失败。

首周期没有上一个周期，ΔM 记录为 NaN，`mse_pass=False`；这一个 NaN 是预期的。
未发生首次收敛时，`first_filter` 全为 NaN，复核比较字段为空；不能把它当作有效滤波器。

## 3. 输出文件

每次新建 `labels/path1_fx_nlms/diagnostics/<时间戳>/`，也可用 `--output-dir` 更换父目录。

- `diagnostic_config.json`：完整来源配置、实际候选参数、选中的记录和路径/manifest 指纹。
- `diagnostic_summary.csv`：每条样本、每组参数一行，共 56 行。
- `record_XXX_candidate_XXX_periods.csv`：该任务的逐周期指标。
- `record_XXX_candidate_XXX_filters.npz`：首次收敛和结束两份 W，以及样本标识和算法参数。

每个任务完成后立即落盘，可在运行期间检查已完成结果；本入口不支持中断续跑。
这些 NPZ 是少量诊断快照，不改变正式训练标签集中保存为一个 NPZ 的组织方式。

## 4. 如何验收指标

逐周期表字段：

| 字段 | 含义 |
|---|---|
| `period_mse` | M_q，当前周期自适应残差 MSE |
| `coefficient_delta` | ΔW_q，周期首尾系数差的范数 / 周期末系数范数，分母下限 1e-12 |
| `mse_delta` | ΔM_q，abs(M_q-M_(q-1)) / max(abs(M_(q-1)), 1e-12) |
| `coefficient_pass` / `mse_pass` | 分别是否满足两项阈值 |
| `condition_pass` | 同时满足两项阈值、最小周期数和有限值要求 |
| `stable_count` | 当前连续通过的周期数 |
| `first_convergence` | 只有首次满足完整连续周期要求的那一行是 True |
| `phase` | search 或 verification |

汇总表新增字段：

| 字段 | 含义 |
|---|---|
| `first_convergence_repeat` | 首次满足完整停止条件的 q*，未达到为 0 |
| `actual_repeats` | 实际运行周期总数，包含复核 |
| `verification_complete` | 是否完整执行额外复核，且结束诊断值有限；不等同于质量验收 |
| `verification_violations` | 完整有限的复核周期中，再次违反停止条件的次数 |
| `first_original_clip_mse` | 固定 W_first，在原始一秒、零路径状态下的残差 MSE |
| `final_original_clip_mse` | 固定 W_final，采用完全相同评估协议的残差 MSE |
| `verification_filter_change` | norm(W_final-W_first) / max(norm(W_first), 1e-12) |
| `verification_mse_improvement_fraction` | 1 - final_MSE / first_MSE；0.1 表示继续运行后又降低了 10% |
| `verification_mse_improvement_db` | 10 log10(first_MSE/final_MSE)；正值表示复核后更好 |
| `last_mse_delta` | 结束周期的 ΔM |

两份固定 W 的原始一秒评分只用于诊断，不能与自适应状态下的 `period_mse` 混作同一种指标。
没有 Wiener 先验比较，也不会根据原始一秒降噪量自动接纳标签。

诊断模式中 `converged=True` 仅表示首次满足判据、随后复核未再次违反条件且结果有限。
复核违反条件时 `failure_reason=verification_condition_violated`；数值失稳为 `nonfinite_solution`；
没有首次收敛为 `max_repeats_reached`。仍需结合累计系数变化和残差改善判断阈值是否过松，
不能把 `converged=True` 当成全局最优的证明。

建议比较同一条样本、同一阈值下两个步长的轨迹，再比较同一步长下两档阈值的复核结果。
不要仅因更小步长让 ΔW 更小就认定收敛更好。确定候选后还需要更多样本复核。

## 5. 本地回归测试

```bash
python -m pytest tests/test_fx_nlms.py tests/test_fx_nlms_labels.py tests/test_fx_nlms_diagnostics.py -q
```

测试覆盖：首次收敛快照、复核跨边界预算、连续状态、复核失稳、无首次收敛、
缩放 MSE、显式样本选择、CSV/NPZ 回读，以及使用临时 WAV/MAT 的真实命令行进程测试。
