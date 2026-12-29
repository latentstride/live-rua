# Phase 2-A · RGB-D 慢漂移检测

本阶段完成纯 CPU 检测器、LIBERO 闭环接入和合成验证，Colab 用量为 **0 CU**。Held-out GPU 验收沿用 [Phase 0 §6](PHASE0_PLAN.md#6-phase-2--检测层) 的门槛。

## 输入与几何

`tracking/` 接收 `RGBDFrame`。帧包含 episode 和 primitive 序号、单调传感器时间、对齐的 uint8 RGB 与 float32 米制光轴深度、相机标定、TCP 与夹爪遥测，以及带目标视觉身份的可选 ROI。动态事件真值在独立的注入与评估记录中使用。测试检查追踪包的依赖和字段访问，并在固定 RGB-D、遥测与语音文本的条件下改写场景和 GT 事件标签，逐项比较采样与融合决策。

LIBERO 适配器使用固定 `agentview`。Harness 返回相机到机器人基座的 GL 位姿，右乘 `diag(1, −1, −1, 1)` 转为 +X 向右、+Y 向下、+Z 向前的光学坐标。以像素中心为坐标，反投影为

```text
p_camera = [(u − cx) z / fx, (v − cy) z / fy, z]
p_world  = R_world_camera p_camera + t_world_camera
```

`p_world` 在 LIBERO 中使用机器人基座坐标，桌面平行于基座 XY。对于 wrist 相机，`wrist_calibration` 将同一曝光时刻的 TCP FK 位姿与固定手眼外参相乘，输出相同契约。标定路径依据每帧外参重投影目标的三维特征，支持相机位姿随时间变化。

初始 ROI 可来自 `--tracker-target` 对应的 SAM3 文本分割、`--tracker-bbox X0 Y0 X1 Y1` 指定的半开像素框，或 Planner 在 `agentview` 上首次返回的单个新鲜 `find` 框。SAM3 使用当前彩色画面，按分数选取有效候选。Planner 框带帧步号，服务端检查与当前步一致。配置的 SAM3 文本可用于长遮挡后重定位。人工改令更新目标后，旧绑定被清除，后续视觉定位能重新绑定。CPU fallback 的文本查询以颜色和连通域为主，实例身份需要在 seen 场景核查。

## 追踪与门控

1. 投影 TCP 和指宽围成的保守排除体积。从 ROI 剔除该像素区域，以及无效深度和相对中位数的 MAD 离群点。按网格选取稀疏梯度角点，保存参考亮度块和特征相对目标中心的三维偏移。
2. 在当前帧重投影并搜索特征块，检查前后向一致性。每个匹配点聚合邻域有效深度，再从反投影点减去参考偏移。以这些独立中心估计的中位数和几何内点更新位置，置信度取决于内点数和残差。NumPy 提供完整路径，OpenCV 可选加速灰度、下采样和块匹配。
3. 短遮挡输出上次位置、递增的观测年龄及衰减置信度，检测器只使用当帧有效位置。长遮挡请求视觉重定位，清除位置窗口，新轨迹建立新的位置参考。无外参实验臂从 ROI 以外的背景特征估计二维相似变换，两点 RANSAC 剔除前景外点，输出稳定像素坐标和内点数。全局拟合失败则降置信并暂停。无标定时的输出用于像素运动消融，米制桌面漂移检测使用已标定位置。
4. 每条 primitive 的首个有效观测建立 XY 参考。每次计算当前点与参考点的净位移，三次连续有效观测确认进入滞回区，且发布时位移须达到进入阈值。回落至离开阈值、方向跨过参考点反转或观测无效会打断确认。同一 primitive 至多发布一次 `object_moved`。
5. 持物或夹爪过渡在每个控制步锁住漂移检测，能覆盖 2 Hz 帧间发生的短过渡。释放后以两次连续、可信的可见观测重新建立参考。语音与既有安全决策独立路由。

| 参数 | 开发默认值 |
| --- | ---: |
| RGB-D 采样 | 2 Hz 或 20 Hz |
| 进入 / 离开净位移 | 30 / 15 mm |
| 确认 / 释放后有效样本 | 3 / 2 |
| 每 primitive 同类事件 | 1 次 |
| 匹配特征最少 / 最多 | 4 / 18 |
| 触发最低置信度 | 0.55 |
| TCP 排除半径 | 45 mm + 指宽 / 2 |
| 前后向像素误差上限 | 1 px |
| 匹配块 | 7 × 7 px，最多三级金字塔 |
| 搜索速度 / 像素半径上限 | 0.16 m/s / 64 px |
| 几何中心内点残差 | 12 mm |
| 旧位置最长保留时间 | 1.05 s |
| Phase 3 位置窗口 | 最近 0.50 s，最多 128 条 |

## 闭环与评分

- `off` 为默认值，沿用现有八种 observer 与两种轮询模式。
- `shadow` 保持原控制，由 `rt_trace.jsonl` 记录 `tracker_tick` 与 `detect`。序列包含目标、可用像素与特征数、遮挡、置信度、年龄、门控、位移和分项计时。
- `fuse` 以追踪器确认作为视觉漂移抢占信号。VLM 的语音重定向、人工停止、危险和滑脱决策优先，视觉漂移提议保留作诊断。若确认时已有待处理的语音文本，先运行该次语音判断。追踪确认走既有软制动及陈旧 cell 中止路径，经 `[PREEMPT:object_moved]` 和带基座 XY 位移、单位方向、置信度的 guidance 通知同一冻结 Planner。Oracle 可用于单独对照或 shadow，融合配置使用传感器 observer。
- 追踪在每条非空 `Arm.follow` 起点采基准帧，随后按控制步采样。默认 `clean_fixed` 对照在全局 2 Hz 网格共享定期取帧，20 Hz 每控制步取帧。`upstream_exact` 使用 primitive 内的步频网格，fuse 的线上采样与决策以传感器和语音文本为依据。检测后软制动期间保留独立的扰动时钟，因此真实越过 40 mm 的时刻仍可入离线轨迹。

评分器保持 40 mm 首次有效 GT onset、持续的 30–40 mm 提前窗口和 onset 后 0.75 s 匹配窗。未实际达到 40 mm 的提前停止保留在 `unconfirmed_early_stops`。系统 clean-tick FPR 在 fuse 使用有效追踪与 Monitor 决策机会的并集，同步采样计一个 tick，实际抢占计误停。Shadow 的系统误停率沿用 Monitor，独立的 tracker FPR、覆盖率与 Recall 衡量视觉检测。提前量、检测延迟和实际介入延迟分别报告，参照时钟是仿真步和记录的单调墙钟。

## 本地 CPU 验证

```bash
python -m pip install -e '.[dev]'
python -m pytest tests/
PYTHONPATH=src:tests python -m phase2_scene
```

物理回放用针孔射线与桌面、目标和横穿机械臂三个表面求交，叠加图像亮度噪声、毫米级深度噪声、深度缺失与远端异常点。每个速度和频率使用五个固定噪声 seeds。计时在 Apple M1、macOS arm64、Python 3.12 上使用 NumPy 路径，512 × 512 RGB-D、660 次追踪加漂移更新。详细的中位数、p95 和误报分母见下表。

| 采样率 | 速度 | 从漂移开始到首检 | 相对 40 mm onset | 确认次数 |
| --- | ---: | ---: | ---: | ---: |
| 2 Hz | 0.045 m/s | 2.00 s | 晚 1.10 s | 5/5 |
| 2 Hz | 0.08 m/s | 1.50 s | 晚 1.00 s | 5/5 |
| 20 Hz | 0.045 m/s | 0.80 s | 提前 0.10 s | 5/5 |
| 20 Hz | 0.08 m/s | 0.50 s | 0.00 s | 5/5 |

40 mm onset 按 50 ms 仿真步确定。两种采样率的静态场景各回放五个 episode、1,200 个传感器 tick。2 Hz 的有效 clean tick 误报为 **0/1,020**，20 Hz 为 **0/1,026**，两组 episode 误报均为 **0/5**。512 × 512 单帧 CPU 更新时间为 **p50 3.63 ms、p95 7.35 ms**。全量 CPU 单测 **139/139** 通过，含原有 98 项。

CPU 计时从已取得的 RGB-D 帧开始。在线 `rt_trace.jsonl` 分列 `render_ms`、`adapter_ms`（含按需 SAM3）和 `tracker_ms`。512 × 512 的参考和当前 uint8 灰度金字塔合计约 0.66 MiB，进程另持有传感器缓冲区与临时匹配数组。追踪器计算与状态驻留 CPU。在线总体显存峰值与墙钟成本由 Colab supervisor 在渲染、Planner、Monitor 和已有 SAM3 服务联合运行时测量。

## Colab 验收

后续 GPU 验收使用已通过 Phase 1 资格检查的运行环境。将该提交的源码归档解包到 Colab，按 [Phase 0 §5](PHASE0_PLAN.md#5-phase-1--最小闭环) 完成 bootstrap、EGL、模型和视觉服务预检。先在 seen task 调参并冻结，再编制 held-out 清单。清单的 `cohort` 取 `seen` 或 `heldout`，`seeds` 为冻结的 seed 列表，`tasks` 把实际 task ID 映射到 `injection_target` 和 `visual_label`。前者供事件注入与离线身份核对，后者是依据相机画面预登记的文本。四个 suite 的 t8、t9 各配五个种子时，矩阵产生 80 个 moving、40 个 static 和 40 个 distractor episode。

```bash
POLICY="$W/envs/policy/bin/python"
PHASE2_CASES="$DRIVE_ROOT/results/phase2-heldout-cases.json"
for arm in off:2 shadow:2 shadow:20 fuse:2 fuse:20; do
  tracker_mode=${arm%:*}
  tracker_hz=${arm#*:}
  "$POLICY" scripts/colab/phase1.py \
    --source-id "$SOURCE_ID" --run-id "phase2-heldout-${tracker_mode}-${tracker_hz}hz" \
    --tracker-cases "$PHASE2_CASES" --polling-mode clean_fixed \
    --tracker-mode "$tracker_mode" --tracker-hz "$tracker_hz" --max-wall-minutes 90
done
"$POLICY" -m liverua.eval.scorer "$DRIVE_ROOT/results/phase2-heldout-fuse-20hz" \
  --baseline "$DRIVE_ROOT/results/phase2-heldout-off-2hz" \
  --out "$DRIVE_ROOT/results/phase2-heldout-comparison"
```

同一运行 ID 可继续未完成的批次，恢复时清单、模式、采样率与模型配置需一致。以相同清单和 `--polling-mode upstream_exact --tracker-mode off` 另存原版对照。每个速度与负例场景按预登记方案报告 Recall、任务成功率、clean FPR、有效采样数、onset 后 p90、提前量和配对区间。合成环境中的 2 Hz 三次确认超过 0.75 s 匹配窗，20 Hz 路径仍须在真实 held-out 场景检验可见覆盖率和完整验收门槛。

## Phase 3 接口

`RGBDTracker.position_window` 给出不可变的 `PositionSample(sim_time_s, p_world, confidence)` 序列，使用同一基座坐标。窗口在 primitive 或目标切换、长遮挡及持物和夹爪过渡时清空。Phase 3 可据此筛选新鲜样本，对最近 0.25–0.50 s 做加权拟合，另用 `TrackObservation.age_s` 和 `needs_reacquire` 判断估计时效。速度拟合、末段伺服和 waypoint 修正属于 Phase 3。
