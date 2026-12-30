# 本地统计与可视化

Phase 4 读取已有 episode，生成配对统计、科研图和真实 RGB 回放。该流程在本地 CPU 运行，消耗 0 Colab CU。

```sh
python -m pip install -e '.[dev,viz]'
liverua-phase4 "$A100_ARCHIVE" --gate gate2 --source measured --out phase4-final-local
```

`A100_ARCHIVE` 指向只读运行归档，包含 `manifest.json`、两道 Gate 的评分、`episodes/`、`demo_frames/`、`demos.json`、`memory_peaks.csv` 和 `run-receipt.json`。输出目录必须尚未存在。运行时会核对成绩的分组身份并用原始轨迹复算。报告也可单独用 `liverua-report` 读取 score JSON。选项 `--gate` 控制 Gate 1 烟雾、Gate 2 配对或全部记录的范围。 [实测总报告](FINAL_RESULTS_REPORT.md)

| 产物 | 内容 |
| --- | --- |
| `summary.json` | 逐指标分母、配对区间与精确检验、成本和轨迹诊断 |
| `comparison.csv`、`comparison.md`、`comparison.tex` | 分臂与配对结果。LaTeX 片段使用 `array`、`longtable` 和 `pdflscape` |
| `highlights.md` | 流水线生成的两档漂移配对结果摘要 |
| 四张 PNG/PDF | 成功率、检测与误报、A100 显存、实际介入与闭爪诊断 |
| 两条按速度命名的 GIF | 从归档的两对 LIBERO RGB 帧按仿真步对齐 |

## 统计定义

- 匹配键为场景、速度、cohort、感知后端、任务和 seed。配对差使用 10,000 次等概率 task–seed 整块 Bootstrap，给出 percentile 95% CI。用于比例估计的分子和分母在每次抽样后重汇总。零分母记为 N/A。
- Exact McNemar 为双侧精确二项尾检验。任务成功使用完整配对；Recall 与 clean-episode FPR 分别要求两侧同属有正例真值或干净 episode。Holm 校正覆盖同一报告可检验的各条件。总体比较包含重复 task–seed，精确 p 值按单独条件报告。
- 介入时间区分事件 onset 后的迟延与 onset 前的提前量。闭爪前误差取近 100 ms 的 TCP/目标真值。显存采样峰值按进程和设备独立统计。成本收据使用余额差，lease 分段估算保留在独立列。

## 自定义 RGB 回放

```sh
liverua-demo-gif "$BASELINE_EPISODE" "$CANDIDATE_EPISODE" \
  --source measured --fps 8 --max-bytes 6000000 --out demo_pair.gif
```

标准 episode 内含 `demo-rgb/<sim_step>.png`、`rt_trace.jsonl` 和 `result.json`。自包含格式使用 `frames/<sim_step>.png` 和 `telemetry.json`，元数据包含 schema version 1、数据来源、布尔成功状态和轨迹数组。两侧须共享任务、seed、场景、速度和控制周期，较早结束一侧保持末帧。显示目标 ROI、位移、抢占和伺服状态时，仅使用来自遥测的有效数据。

## 合成实验与单独绘图

```sh
liverua-plots latency --tabletop --source synthetic --out phase4-synthetic
```

合成测试床用已知 Planner 等待时间生成闭爪误差诊断，图上标明合成来源。历史 L4 显存与延迟的兼容入口为 `liverua-plots hardware <profile-dir> --source measured --out <new-dir>`，读取采样 CSV 与 `phase1b_measurements.json`。附加命令选项见 `liverua-phase4 --help`。实测图像与发布结果见 [结果说明](FINAL_RESULTS_REPORT.md) 和 [配对表](results/comparison.md)。
