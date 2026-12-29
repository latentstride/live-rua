# Phase 3-A 20 Hz 拦截与局部视觉伺服

Phase 3-A 在 LIBERO Harness 的 `Arm.follow` 适配器增加桌面 XY 纠偏。默认沿用原执行与评分路径。显式传入 `--fast-loop-mode off` 可在配对实验中记录快环基线，并启用命令 epoch 和末段标注。活跃模式使用 `--tracker-mode fuse --tracker-hz 20`，单独传活跃模式时自动选择这组参数。每个控制步对应 50 ms 仿真时间。

| `--fast-loop-mode` | 末段行为 |
| --- | --- |
| `off` | 执行原 waypoint，沿用检测后重规划 |
| `feedback_only` | 用当前视觉位置对准，速度项为零 |
| `lead_only` | 锁定首个可信的预测拦截点，持续检查观测和安全条件 |
| `full` | 以预测拦截点启动，到达及闭爪预计时间进入 400 ms 后用新观测刷新 |

快环只接收视觉绑定的目标、标定后的 RGB-D 位置窗口和 TCP/夹爪遥测。Planner 单元中相邻的绝对 `robot.goto(...)` 和显式闭爪语句形成候选末段。发送 RPC 前还要求最近一次成功的视觉测量与评估目标身份一致，且候选 XY 距测量中心在 35 mm 内。路径校验和服务器再次限定标注的生命周期。没有这些证据的路径沿用上层动作。通过局部校验的修正只改变基座坐标系的 XY 平移，保留 Planner 的高度曲线、旋转和夹爪动作。

最新观测由独立线程发布。该线程消费最近 500 ms 的有效观测，至少五个样本和 200 ms 的时间跨度，使用置信度、时间和稳健残差权重拟合桌面速度。估计同时保留有效样本数、拟合残差、年龄和速度不确定度。持续两个采样间隔的反向证据或较大的预测残差触发降置信及重新预热。跟踪身份、episode、primitive 和 epoch 共同约束快照使用。Planner 在客户端进程请求模型，末段常规 Monitor 请求使用后台线程。收到语音时，当前控制路径暂停发送新 waypoint 等待语义判断，人工硬停可独立于慢请求进入执行器。

拦截公式为 `p_latest + v_hat * clamp(age_s + t_reach + t_close, 0, 0.40)`。到达估计参考剩余 waypoint 和 TCP 滞后。首个闭爪估计为 150 ms，之后可从同次 episode 已观测的闭爪耗时更新。单步横向增量最多 4 mm，同时经原轨迹平移速度和加速度约束。偏移上限为距对应原路径 35 mm。每个待执行的修正通过 Harness 的 workspace、关节限位、IK 和肘部判定，执行时保留原来的滞后、strain 和软停止检查。

观测超过 100 ms、连续三步失配、路径超界、速度不确定度超过 0.025 m/s、估计失稳或姿态校验失败时，当前末段退出并交还上层重定位。夹爪闭合、过渡和持物期间冻结视觉修正。服务器以 `epoch`、Planner 序号及执行步序号拒绝旧写入，退回时使用当前 TCP 生成安全 hold。语音 `PREEMPT:human_redirect` 使当前计划失效，并允许新 epoch 重规划。显式 `fast_stop` RPC 或模拟器进程的 `SIGUSR1` 硬停当前 episode，已经进入执行器的物理步完成后只能发出安全 hold。下一次 episode 重新初始化执行器。

## 日志与离线评分

`rt_trace.jsonl` 区分 `detect`、`terminal_approach`、`servo_engage`、`servo_fallback`、`preempt` 和 `grasp`。`servo_tick.added_ms` 计入局部校正和姿态校验。`control_ms` 包含所在控制步的执行和传感器开销，超过 50 ms 计超步。轨迹还保存相机、适配器、跟踪与观察器耗时，整体墙钟时间见 episode 结果。评分器按已标注末段计介入率，分原因统计退回，汇总附加耗时 p95、20 Hz 超步率、闭爪前 100 ms 的 TCP 与位置估计误差，以及相对闭爪完成位置的拦截误差。位置估计用观测时刻的基座真值配对，速度真值由相邻评分样本差分。仿真参考位置只在注入和离线记录一侧使用。

## 本地 CPU 结果

执行 `pytest tests/` 验证原有 CPU 回归与 Phase 3 新增测试。使用 `pytest -s tests/test_phase3_velocity.py tests/test_phase3_fast_loop.py` 可复查速度、抓取和计时数据。测试床以独立 50 ms 时钟推进桌面目标和相机观测，覆盖 0.045 和 0.080 m/s。每个延迟与模式配对 16 场，两种速度各 8 场。每个速度保留 2 个等待前旧目标，另外 6 个使用等待结束时的视觉测量。闭爪接触使用 18 mm XY 容差，偏移检查触发 hold 的试验计入成功率分母。表中 XY p90 仅统计进入闭爪的试验，取接触前 100 ms 的两个样本。

| Planner 延迟 | `off` XY p90 / 成功 | `feedback_only` XY p90 / 成功 | `lead_only` XY p90 / 成功 | `full` XY p90 / 成功 |
| --- | --- | --- | --- | --- |
| 1 s | 99.26 mm / 3/16 | 23.53 mm / 6/16 | 18.16 mm / 6/16 | 18.15 mm / 6/16 |
| 2 s | 175.76 mm / 3/16 | 23.25 mm / 6/16 | 17.48 mm / 6/16 | 17.47 mm / 6/16 |
| 3 s | 252.26 mm / 3/16 | 23.46 mm / 6/16 | 17.51 mm / 6/16 | 17.51 mm / 6/16 |

各活跃变体在每档延迟有 4 次 35 mm 退回，留下 24 个误差样本。`off` 有 32 个误差样本。提前量降低了闭爪前对准误差，三个活跃变体的合成成功率均为 37.5%。该测试床中 0.080 m/s 组在所有变体均未达到 18 mm 接触容差。两速度各有 912 个可见有效拟合，速度误差 p90 均为 0.00718 m/s。一轮 255 步的局部回调微基准测得附加耗时 p95 为 0.185 ms，超过 50 ms 的回调为 0 次。测试覆盖掉帧、低置信与目标失配、路径偏移、速度不确定、拟合突变、连续反转、workspace/IK 拦截、持物与闭爪冻结、旧 Planner 结果、迟到 Monitor 结果和停机后的陈旧写入。

本阶段使用 0 Colab CU。合成闭环与 CPU 回调微基准用于开发验证。Phase 0 §7 的 held-out LIBERO 成功率、静态退化、真实渲染和端到端 20 Hz 调度门槛需要使用固定模型和配对 manifest 单独验收。

## Colab 配对入口

将 `notebooks/live_rua_colab_eval.ipynb` 和同提交的 `phase3-source.tar.gz` 放在 Drive 的 `MyDrive/live-rua/notebooks/`。默认使用 `configs/phase3_colab_cases.json` 的 seen 矩阵，覆盖静态、非指令聊天和两种漂移速度，共 16 个场景组合 × 6 个变体。`VARIANTS` 选择分组，`CASE_MATRIX` 指向冻结后的清单，`RUN_ID` 标识可恢复跑批。`phase1_colab_smoke.ipynb` 仍使用原版入口与 `phase1-source.tar.gz`。

保持 run ID、源码提交、矩阵、GPU 档位、分割后端和变体配置一致可以继续未完成的 episode。驱动在每个 episode 完成后提交日志与 SHA-256 清单到 Drive，并在恢复时验证工件。报告 `score.json` 包含分组统计和同 task/seed 的配对差异，`score.md` 提供摘要。此交付的 Notebook 仅在本地验证 JSON 和代码语法。
