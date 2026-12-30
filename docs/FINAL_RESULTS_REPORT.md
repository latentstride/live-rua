# LiveRUA 衍生项目 A100 40GB 实验总报告

本项目沿用上游 LiveRUA 的冻结 Planner、执行感知 Monitor 与可中断执行，在 LIBERO 闭环中加入 RGB-D 漂移检测、末段拦截控制和单卡部署。上游论文编号为 arXiv:2612.34811，代码遵循 Apache-2.0。 [上游 LiveRUA](https://github.com/boss-server-ops/LiveRUA) · [论文](https://arxiv.org/abs/2612.34811) · [许可证](../LICENSE)

## 结论

单张 A100-SXM4-40GB 完成 99 局，归档的 99 个有效回合均无 OOM 或基础设施超时。Gate 2 核心 72 局中，Task SR 从基线 **6/24（25.0%）** 升至 **11/24（45.8%）**，绝对差 **+20.8 pp**。在 0.08 m/s 连续漂移下，基线首事件召回 **0/4**，Phase 2 和 Phase 3 各 **4/4**，含两个消融共 **16/16**。该速度下各变体端到端成功均为 **0/4**。Phase 3 配置在 40 局中留下 **0 次有效末段轨迹注册、0 条伺服 tick**，因此实验识别了检测后的执行瓶颈，未测得启用伺服本身的效应。

## 系统与实验设计

1. **慢环**用 Fast-RUA-9B-SFT 从图像、任务和工具返回生成 Python 动作单元。JoyAI-VL-8B Monitor 在执行期间按固定节拍结合视觉与动作上下文判断是否抢占。
2. **漂移反馈**从 RGB-D 区域跟踪、手眼标定及稳健位移估计生成目标运动事件。融合层筛掉无效、遮挡、夹持或不一致的观测，并把目标、方向、位移和置信度送入抢占消息。20 Hz 是仿真控制频率，检测、抢占和 Planner 请求分别记录仿真步与壁钟。
3. **末段控制**通过 Planner 动作单元识别临近闭爪的接近段，使用目标速度、短时外推和有界位姿修正。计划 epoch 将抢占前的动作和观测隔离。实时语义切换仍由 Monitor 与 Planner 处理。 [Phase 2](PHASE2_TRACKING.md) · [Phase 3](PHASE3_FAST_LOOP.md)

### 99 局完整结果

| 阶段 / 条件 | Clean fixed | Phase 2 detect | Phase 3 full | Feedback only | Lead only | Open loop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate 1 static | 4/4 | — | — | — | — | 4/4 |
| Gate 1 sudden shift | 0/1 | — | — | — | — | — |
| Gate 1 moving 0.045 m/s | 1/1 | — | — | — | — | — |
| Gate 1 moving 0.08 m/s | 1/1 | — | — | — | — | — |
| **Gate 1 合计** | **6/7** | — | — | — | — | **4/4** |
| Gate 2 static | 3/4 | 3/4 | 4/4 | — | — | — |
| Gate 2 human distractor | 3/4 | 2/4 | 4/4 | — | — | — |
| Gate 2 sudden shift | 0/4 | 2/4 | 2/4 | — | — | — |
| Gate 2 moving 0.045 m/s | 0/4 | 1/4 | 0/4 | 0/4 | 0/4 | — |
| Gate 2 moving 0.08 m/s | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | — |
| Gate 2 goal switch（新目标） | 0/4 | 0/4 | 1/4 | — | — | — |
| **Gate 2 合计** | **6/24** | **8/24** | **11/24** | **0/8** | **0/8** | — |

Gate 1 记录 **11/11 完成，10/11 Task SR**。原始严格质量闸门状态为 `quality_failed`。除了 2/58 个 clean tick 上的误报，0.045 m/s 烟雾局在首次正例位移阈值达成前结束了受注入运动，真值事件未成立。Gate 2 经单独授权执行，首次运行完成 60 局，续跑 28 局，最终 **88/88**。按配对设计，seen 为 t0/s0、t1/s0，heldout 为 t8/s0、t8/s1。每场景每核心方法 4 局；两个消融各 8 局，仅覆盖两种移动速度。

### 误报与首事件召回

| Gate 2 核心方法 | Clean-tick FPR，六条件 | Clean-episode FPR，按各臂实际真值 | 0.08 m/s 首事件召回 | 0.045 m/s 首事件召回 |
| --- | ---: | ---: | ---: | ---: |
| Clean fixed | 14/245（5.71%） | 5/9（55.56%） | 0/4 | 0/3 |
| Phase 2 detect | 0/1013（0.00%） | 0/9（0.00%） | 4/4 | 1/3 |
| Phase 3 full | 1/813（0.12%） | 0/8（0.00%） | 4/4 | 1/4 |

Clean-tick 指匹配窗口之外的有效决策 tick，融合组按同一步去重合并 Monitor 与有效 tracker tick。Clean-episode 指该局没有达到匹配真值 onset。两条 0.045 m/s 轨迹（clean_fixed t0/s0 和 phase2_detect t8/s0）各给对应臂增加一条无 onset 的 episode，baseline 那一局有误停。若固定比较两个设计上无扰动的场景（static 和 human distractor），episode FPR 为 **4/8、0/8、0/8**，tick FPR 为 **4/80、0/330、0/309**。草案数字 14/243 和 1/850 在归档评分与轨迹复算中未复现，图和统计表均采用上表同一口径。 [召回与误报图](../assets/results/fig_recall_fpr.png)

### 配对推断

比较键包含场景、速度、cohort、感知后端、任务和 seed。总体变化按 24 对 episode 估计，Bootstrap 始终将同一 task–seed 的多场景行作为一个块抽样（4 个块、10,000 次、seed 0、95% percentile 区间）。Phase 3 对基线的 Task SR 差为 **+20.8 pp，95% CI +4.2 至 +41.7 pp**，5 对由失败变成功，0 对反向。对 Phase 2 的差为 **+12.5 pp，95% CI −8.3 至 +29.2 pp**，5 对改善、2 对退化。小样本区间离散，对新任务的泛化仍需扩样。

Exact McNemar 使用双侧二项尾概率。正式检验在单个场景 × 速度 × cohort × backend 内执行，Recall 和 episode FPR 各自使用两臂共同符合资格的配对。Holm 校正覆盖 103 个可检验的端点，最小校正 p 为 1.000。0.08 m/s 分 cohort 的 Phase 3 对基线 Recall 均为 2 个改善对、0 个反向对，各自精确 p=0.500。将该速度的四个唯一 task–seed 合并进行描述性检验，结果为 p=0.125（未校正）。总体 24 对共享 task–seed，所以总体 SR 表的 exact p 留空。两臂 onset 可能受动作与夹持影响，0.045 m/s 的分臂召回率及其 Bootstrap 差值保留各臂自己的正例分母，精确检验采用共同正例。 [JSON](results/summary.json) · [CSV](results/comparison.csv) · [Markdown 表](results/comparison.md) · [LaTeX 表](results/comparison.tex)

## 单卡工程、显存与 CU

| 进程 | Joint probe 峰值 | rollout 峰值 | 配置 |
| --- | ---: | ---: | --- |
| Planner | 15,062 MiB（14.71 GiB） | 15,078 MiB（14.72 GiB） | FP8 Marlin 语言权重，BF16 视觉塔与 KV，16,384 context |
| Monitor | 19,120 MiB（18.67 GiB） | 20,240 MiB（19.77 GiB） | JoyAI-VL-8B 合并 LoRA 后 BF16，8,192 context |
| 感知 | 2,570 MiB（2.51 GiB） | 2,570 MiB（2.51 GiB） | CUDA FP32 Grounding DINO Tiny 和 SAM 2.1 Hiera Small |
| **整卡** | **36,778 MiB（35.92 GiB）** | **37,914 MiB（37.03 GiB）** | **40,960 MiB（40.00 GiB）** 物理容量 |

各进程峰值独立采样，不做堆叠求和。Gate 2 的 36.8 GiB 是部分回合读数，整段最高为 37.03 GiB，保留 3,046 MiB（2.97 GiB）离物理上限的余量。联合探针覆盖真实多模态请求；归档的最终 Gate 1 静态两臂均 4/4。全部有效回合以 `episode_over` 正常收尾，个别 episode 有重试。启动调试出现混合精度与缓存故障，早期运行因会话中断而续跑。此处的 0 OOM、0 超时限定在 99 个有效回合。 [显存图](../assets/results/fig_a100_memory.png)

历史 L4 24GB 的 Planner FP8 独跑已达 18,766 MiB，Monitor BF16+LoRA 独跑达 19,318 MiB。共卡 FP8 KV/prefetch 曾触发 LoRA CUDA illegal-memory-access，UVA offload 共卡探针超时。这些 L4 测试使用不同上下文、感知后端与服务拓扑，结果适合解释失败机制，不支持跨卡算法效果比较。A100 给共卡三服务留出了驻留空间，使 eager、单序列、固定 BF16 KV 和无 UVA 的配置可行。

`run-receipt.json` 的设备费率为 **9.59 CU/h**。余额由 **59.50 降至 11.54 CU**，实际显示扣除 **47.96 CU**（首段 **28.77**，续跑 **19.19**），释放后活跃会话 **0**。历史 lease 的估算和暂留余额与面板扣费是不同口径。Phase 4-B 从已同步归档本地重算，消耗 **0 CU**。逐局复验 99 个 episode 的 **4,507 项** SHA-256 清单与配置，验证续跑 tar 的 SHA-256 与字节数，以及成对四路共 224 张 RGB 与 episode 原始帧逐字节相同。

## 失败诊断

### 0.08 m/s 的 16/16 检出为何未转化为成功

**事件检测和空间跟随有不同的约束。** 0.08 m/s 时每 50 ms 仿真步移动约 4 mm。相对于同一运动 primitive 的 40 mm 真值 onset，16 条 tracker 命中的有符号检测时差为 **−0.05 至 +0.30 s**，包括提前、同 tick 和延迟检测；希望归纳成 0.05–0.15 s 会漏掉实际记录。Phase 3 四局的检测时差为 **0.00、0.05、0.05、0.30 s**，实际抢占在 onset 后 **0.05、0.10、0.10、0.35 s**。

| 0.08 m/s Phase 3 | 检测 / 抢占，相对 onset | 抢占后首个完整 Planner 请求（壁钟） | 闭爪记录（持物 / 总数） | 闭爪前 100 ms 的最大 XY 误差 |
| --- | ---: | ---: | ---: | ---: |
| seen t0/s0 | 0.05 / 0.10 s | 4.25 s | 0/4 | 139.8 mm |
| seen t1/s0 | 0.05 / 0.10 s | 6.41 s | 0/3 | 71.2 mm |
| heldout t8/s0 | 0.30 / 0.35 s | 5.24 s | 0/2 | 123.4 mm |
| heldout t8/s1 | 0.00 / 0.05 s | 4.92 s | 0/3 | 168.8 mm |

`t8/s0` 在 step 18 达到真值阈值，step 24 检测、step 25 抢占，第一次闭爪在 step 60。抢占到首次闭爪推进 35 步，即 **1.75 s 仿真时间**。若保持速度和方向，对应 **140 mm** 的位移尺度。step 58/59 直接测到的 TCP–目标平面距离是 **123.4/119.4 mm**。事件注入由模拟器步驱动，有反向/接触/夹持终止逻辑。把 4.25–6.41 s 的壁钟 Planner 延迟乘以 0.08 m/s，只能作为真实物理目标不停走时 **340–513 mm** 的量级估计；实测模拟误差使用同帧 TCP 和 truth，而非壁钟乘法。下游控制还须处理目标复测、抓取窗口与任务完成。 [轨迹诊断图](../assets/results/fig_drift_diagnostics.png)

### 为什么 fast-loop 表为 N/A

- 40 条 Phase 3 配置 trace 都含 `fast_loop_mode`。全组的 `terminal_approach`、`servo_engage`、`servo_tick` 和 `servo_fallback` 均为 0，控制耗时与估计误差无样本。评分器把 engagement 按 `engaged_approaches / terminal_approaches`、overrun 按 `overruns / servo ticks` 计算，两个分母均为零。
- `mark_terminal_approaches` 只识别同一 Python cell 顶层相邻的绝对 `robot.goto(xyz)` 与字面量闭爪。条件分支内的闭爪、跨 cell 闭爪、有 `grip` 或 `dry_run` 参数的 goto 均不会标记。0.08 m/s 的四局 `phase3_full` **0 个已标记 cell**。例如 t8/s0 在 cell 6 同时用了 `grip='open'` 与 `if r.ok:` 内的闭爪，cell 7 也用了显式 `grip`。退回普通路径后，Tracker 仍可以发出漂移抢占。
- 0.08 的两个消融里，feedback-only 有 3 个标记 cell，lead-only 有 2 个。发给服务的 `terminal_target` 还要求当前有效 3D 测量、标签与声明目标匹配、goto XY 相对量测中心偏移 ≤35 mm，并实际走带检查的轨迹。已标记单元仍没有 `terminal_approach`，遥测未区分每次拒绝发生在宿主校验还是有检查的轨迹开始前。三种变体可比较配置分组，无法从这批数据辨识反馈与预测的控制作用。
- Phase 3 的增益是配置级效果。即便没进终端伺服，这个变体仍包含 epoch、宿主动作围栏、抢占上下文与不同的轨迹分支，当前矩阵无法拆出每项贡献。 [AST 识别](../src/liverua/benches/libero/terminal.py) · [宿主与末段入口](../src/liverua/benches/libero/runner.py) · [追踪/快环打分](../src/liverua/eval/scorer.py)

### 目标切换的实际失败模式

12 局新目标初始满足数为 **0/12**，最终满足 **1/12**，原任务谓词则满足 **8/12**。12 局都发出了 `human_redirect` 并向 Planner 提供新画面。11 个新目标失败局中，替代碗的 XY 在记录精度内始终留在原位，最终距盘子 **262.2–292.3 mm**，超过 140 mm 判定门槛。证据将失败定位在重新识别、绑定和执行替代物体，不能用原任务成功或收到抢占回执代替新目标达成。唯一成功是 heldout t8/s0 的 Phase 3，替代碗移动约 **267.3 mm**，最终距盘 **6.3 mm**、高差 **8.0 mm**。该局 step 35 发出指令，step 53 抢占，**0.90 s** 超过首事件 **0.75 s** 匹配窗口，因而新目标成功但 Recall 仍记为未命中。

### 后续验证路线

1. 让 Planner 或工具接口显式提交结构化的 `approach_then_grasp` 与目标身份。为标记识别、测量时效、标签、XY 偏移、路径、伺服启用分别记录拒绝码，先确保移动场景有实际介入样本。
2. 用带目标 identity/epoch 的曝光时刻追踪结果更新末段抓取位姿，校准目标速度与闭爪时延，实测预闭爪 XY、夹持率、真实壁钟 tick p95 和 20 Hz overrun。固定实际介入覆盖后，再做 lead-only、feedback-only 和 full 配对对照。
3. 把更新后的目标从短期自然语言写入结构化任务状态，强制从新画面重绑定目标与落点。对同类物体使用位置锚点和实体一致性检查，单列原目标与新目标谓词。
4. 扩充任务、seed 和漂移方向，为估计与决策延迟分别记录仿真时间与真实墙钟；预注册独立复验、主端点及多重比较范围。

## 复现

### 本地 CPU 复算

```bash
python -m pip install -e '.[dev,viz]'
liverua-phase4 "$A100_ARCHIVE" --gate gate2 --source measured --out phase4-final-local
ruff check src tests
pytest
```

`A100_ARCHIVE` 指包含 `manifest.json`、`gate1-score.json`、`gate2-score.json`、`episodes/`、`demo_frames/`、`demos.json`、`memory_peaks.csv`、`run-receipt.json` 的只读归档目录。`--out` 指尚不存在的新目录。本次成品在 Drive 项目相对目录 `results/phase4-final/`、`docs/` 和 `demos/` 归档。统计表有完整分臂分母，图中柱形代表观察到的比率，漂移图的点代表单局的有符号时差或该局可用样本中的最大误差。所有图由归档表或轨迹派生，可导出 300 dpi PNG 和嵌字体的矢量 PDF。 [离线命令说明](PHASE4_REPORTING.md)

### 在自己的 A100 上重跑闭环

这是 GPU 实验的环境规格。驱动与模型服务沿用归档记载的 CUDA/EGL、vLLM **0.18.1** 与锁定模型 revision，在独立输出目录启动。实验设计由 `configs/a100_paired_eval.json` 与 `scripts/colab/a100_plan.py` 展开。仓库历史通用 launcher 的 40GB 默认路径使用在线 FP8 与未合并 Monitor；重跑时须按下列实测配置准备服务，原始评分口径沿用本报告。

| 组件 | 实测 A100 40GB 配置 |
| --- | --- |
| Planner | Fast-RUA-9B-SFT，vLLM FP8 Marlin weight-only。Qwen3.5 视觉塔的构造跳过 FP8 quant config 并保持 BF16，语言部分保留量化。eager、单序列、2,304 MiB BF16 KV，16,384 context，生成预留 1,536 tokens，Qwen3 XML 工具解析 |
| Monitor | JoyAI-VL-8B 与 LiveRUA LoRA 离线合并 BF16，以合并权重服务，单序列、1,280 MiB BF16 KV，8,192 context |
| 多模态缓存 | Planner 和 Monitor 都使用 `--mm-processor-cache-gb 0`。正式实验前运行带真实 LIBERO 图像的多模态请求 |
| 感知 | `open_vocab_gdino_sam2`、CUDA、FP32；同一个设备上固定 2,560 MiB PyTorch allocator 预算和 3,072 MiB 感知采样上限 |
| 执行 | 使用同一版本的 LIBERO/EGL、任务/seed、`--polling-mode clean_fixed --monitor-interval 10`，tracking arms 用 `--tracker-mode fuse --tracker-hz 20`；将 `full`、`feedback_only`、`lead_only` 传给 `--fast-loop-mode`。预算 hotfix 使用 390 s harness / 420 s 监督超时 |

先启动分割、再启动 Planner 和 Monitor，监控每一阶段的整卡和按进程峰值。确认开放词表请求、真实图像 Planner 工具调用、Monitor replay 和实体绑定后，再按矩阵逐局运行 `liverua-libero`。两次速度的 t8/s0 比较臂加 `--demo-rgb`。保存每局 `result.json`、`events.jsonl`、`rt_trace.jsonl` 和 `*_rt_metrics.json`，再用 `liverua-score` 和 Phase 4 统计。归档中 `planner-vision-hotfix.json`、`multimodal-cache-hotfix.json`、`cuda-perception-fp32-hotfix.json` 与 `timeout-budget-hotfix.json` 记录了与旧通用 launcher 的差异。 [矩阵](../configs/a100_paired_eval.json) · [模型与 revision](../scripts/colab/config.py) · [服务启动参数](../scripts/colab/services.py)

以下命令在服务就绪后生成 t8/s0、0.08 m/s 的 Phase 3 单局命令，使用矩阵中的原始目标绑定和扰动参数。`LIBERO_BENCH_PY` 是装有锁定 LIBERO 与 EGL 后端的 Python。检查打印的命令并为新实验设置独立输出路径。

```bash
PYTHONPATH=scripts/colab python - <<'PY'
import json
import os
import shlex
from pathlib import Path

from a100_plan import expand
from config import ADAPTER_ID, MONITOR_URL, PLANNER_ID, PLANNER_URL, SAM_URL

_, blocks = expand(json.loads(Path("configs/a100_paired_eval.json").read_text()))
case = next(row for block in blocks for row in block
            if row.id == "heldout-libero_spatial_t8-s0-moving-0.08-phase3_full")
print(shlex.join([
    "liverua-libero", *case.flags(), "--out", f"repro-a100/{case.id}",
    "--python", os.environ["LIBERO_BENCH_PY"], "--profile", "libero", "--egl", "0",
    "--api-base", PLANNER_URL, "--model", PLANNER_ID, "--sam3-url", SAM_URL,
    "--observer-api-base", MONITOR_URL, "--observer-model", ADAPTER_ID,
    "--perception-backend", "open_vocab_gdino_sam2",
    "--polling-mode", "clean_fixed", "--monitor-interval", "10", "--record-eval",
    "--max-turns", "25", "--budget-s", "390", "--context-tokens", "16384",
    "--tracker-mode", "fuse", "--tracker-hz", "20", "--tracker-target", case.visual_label,
    "--fast-loop-mode", "full", "--evaluation-variant", "phase3_full", "--demo-rgb",
]))
PY
```
