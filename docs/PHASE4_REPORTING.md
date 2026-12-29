# Phase 4 离线统计与可视化

Phase 4 从已归档的 episode 生成配对统计、论文图和 Demo GIF。安装绘图依赖后，流水线在本地 CPU 运行，消耗 **0 Colab CU**。

```sh
python -m pip install -e '.[dev,viz]'
```

`viz` 提供 Matplotlib。报告和 Pillow GIF 命令可独立使用，基础依赖已包含 NumPy 和 Pillow。

## 从 Drive 一次生成整套产物

将 `LIVE_RUA_DRIVE` 指向挂载的 Drive 项目目录，将 `RUN_ID` 设置为 Gate 1–2 在 `results/` 下的实验目录名。以下命令会创建新的、可直接同步的输出目录。

```sh
liverua-phase4 "$LIVE_RUA_DRIVE/results/$RUN_ID" \
  --source measured \
  --synthetic-latency \
  --phase1b "$LIVE_RUA_DRIVE/results/phase1-b-l4-20261229T083841Z" \
  --out "$LIVE_RUA_DRIVE/results/phase4-$RUN_ID"
```

默认选用 Gate 2 已完成的 seen 和 heldout episode。只有 Gate 1 完成时会报告 smoke。可用 `--gate gate1`、`--gate gate2` 或 `--gate all` 指定范围。报告只读取 manifest 标为 complete 的记录。若原始记录和 scorer JSON 同时可用，报告核对 episode 身份后按原始遥测重评分。仅有 scorer 导出时使用其 `episodes` 数组，可通过 `--score` 单独指定文件。报告保留现有七个变体的总体行，缺席变体显示零分母和 N/A。

| 产物 | 内容 |
| --- | --- |
| `summary.json` | 结构化分母、量化指标、成对差值与区间、精确检验、账单和图表数据源 |
| `comparison.csv` | 总体和分条件结果，每个对照组合的区间和原始／校正 p 值，以及单列的 run/gate CU 行 |
| `comparison.md`、`comparison.tex` | 便于审阅和投稿的对比表，LaTeX 片段可嵌入现有文档 |
| `highlights.md` | 两个移动速度下 full 对 clean_fixed 和 phase2_detect 的配对 SR/Recall、样本量和绝对百分点差 |
| `fig_slow_drift_overview` | 0.045 和 0.08 m/s 下匹配样本的 Recall、SR 和负例 FPR 护栏 |
| `fig_latency_ablation` | 1、2、3 秒档位下四个快环变体的闭爪前 TCP XY 误差 p90 |
| `fig_vram_latency_profile` | Phase 1-B L4 各次服务配置的峰值显存与已记录请求延迟，显存列出含失败尝试在内的采样峰值 |
| `demo_pair.gif` | 录制到 `demo-rgb/` 的 clean_fixed / phase3_full 配对帧，按仿真时间对齐 |

三张图分别输出 300 DPI PNG 和带嵌入字体的矢量 PDF。三图各自标注数据源。若目录中有多对 Demo，则按序编号。尚无配对录制时，报告中的 `demo.status` 会说明原因。单侧缺失时命令会报错，便于发现归档缺口。

## 统计口径

- 对照按 scenario、speed、cohort、perception backend 和 `(task, seed)` 取交集。总体配对仍使用这些筛选条件，Bootstrap 重采样时同一 `(task, seed)` 下的速度和场景始终一起抽入。总体汇总行展示各臂的全部有效 episode，配对列则展示共同样本量及两侧缺行。
- 使用固定 seed 0 和默认 10,000 次等概率有放回抽样，区间为百分位 95% CI。比率在每次重采样后以总分子除以总分母。连续指标以观测样本分位数为估计量，重复抽中的块带入该块的所有样本。实际分母或有效抽样次数为零时保留 N/A。
- Exact McNemar 使用双侧精确二项尾概率。SR 使用完整配对，Recall 只检验两侧均有真值 onset 的 episode，误停只检验两侧均为 clean 的 episode。全平局的 p 值为 1。Holm-Bonferroni 对同一报告内全部可检验的分条件 p 值一起校正。主对照为 clean_fixed，另检验 full 对 phase2_detect 和两个快环消融。总体跨条件会重复 task/seed，因此精确检验按条件报告。
- Recall 是 scorer 的首事件 Recall。介入延迟 p50/p90 基于真值 onset 后匹配的实际抢占，提前抢占的 lead 单独保存在 JSON/CSV。闭爪前 XY 误差采用开始闭爪之前 100 ms 可与真值对齐的 TCP 采样，保留兼容旧 Phase 3 servo trace 的字段。控制附加耗时使用 `added_ms`。表格给出每个端点的可用样本数。
- Fig 1 在每个速度按可用核心变体的共同 episode 绘图，柱上标记该指标分母。负例栏报告配对样本的 clean-tick 与 clean-episode FPR，并标注预设 0.5% 和 2.5% 上限。
- 每个变体报告已记录的设备峰值显存和覆盖 episode 数。Gate CU 来自 `cu-ledger.json` 的租约估算和仍开放的预留量。若 `cu.json` 有前后余额，将另列余额差。租约覆盖服务启动、空闲和运行，不按变体平摊。

## 延迟图与真实 L4 图

当前 Gate 2 方案未预设受控重规划延迟。默认 Fig 2 以第一次 host preemption 后第一条成功且完整的 Planner 请求耗时分档，三个档位分别是 [0.5, 1.5)、[1.5, 2.5)、[2.5, 3.5) 秒。点使用同一 episode 可用的闭爪前误差，按档汇总，适合描述性对比。有明确延迟设置的后续实验可用 `--latency-input` 加载 JSON 数据，根字段为 `data_source` 和 `episodes`。每行使用 `planner_delay_s`（1、2 或 3）、`fast_loop_mode` 和以米为单位的 `pregrasp_tcp_xy_m` 数组。没有符合分档要求的样本时，实测图保留空档。

上方整套命令用 `--synthetic-latency` 生成受控扫描图。该段运行现有 Phase 3 tabletop plant、速度估计器和快环控制器，标注 **Synthetic benchmark**。如需用 Gate 归档生成 Fig 2 实测图，可移除此选项。也可单独绘制两张图。

```sh
liverua-plots latency --tabletop --source synthetic --out phase4-local
liverua-plots hardware "$LIVE_RUA_DRIVE/results/phase1-b-l4-20261229T083841Z" \
  --source measured --out phase4-local
```

Fig 3 使用 `memory_peaks.csv` 和 `phase1b_measurements.json`。显存以 GiB 显示，设备与进程的峰值各自取样。延迟显示已有的 p50–p90 或单次探测。缺失计时的尝试只出现在显存栏。

## Demo 输入与预览

```sh
liverua-demo-gif "$BASELINE_EPISODE" "$FULL_EPISODE" \
  --source measured --fps 8 --max-bytes 6000000 --out demo_pair.gif
```

原生 episode 使用 `demo-rgb/<sim_step>.png`、`rt_trace.jsonl` 和 `result.json`。也可使用 `frames/<sim_step>.png` 和自包含的 `telemetry.json`。后者包含 `schema_version: 1`、`data_source`、布尔 `success` 和 `trace` 数组，沿用 version-1 trace 头尾和 `sim_step` 字段。两侧须为同任务、seed、场景、速度和控制周期。每侧显示已有的目标 ROI、估计速度方向、净位移、抢占/快环状态和结案。速度箭头使用逐帧相机标定投影，旧记录缺失相应字段时仅显示已有的轨迹状态。较早结束的一侧保持末帧，末尾定格 1.4 秒。导出达到帧数或大小上限时自动降采样，保留整个仿真时间轴。

Drive 上的阶段预览位于 `results/phase4-preview/fig_vram_latency_profile.png` 和同名 PDF，另有 `demos/synthetic_preview_pair.gif`。GIF 标注 **Synthetic Preview**，采用 Phase 2 合成 RGB-D 桌面场景及 Phase 3 速度估计和控制器。复现测试会在没有 Drive 的环境下使用独立的合成 profile fixture。提供实际 L4 目录后，同一测试会读取并校验 Phase 1-B 图。

```sh
LIVERUA_PHASE1B_PROFILE="$LIVE_RUA_DRIVE/results/phase1-b-l4-20261229T083841Z" \
  pytest tests/test_phase4_report_and_viz.py
```
