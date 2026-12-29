# LiveRUA Phase 0 审计与 Phase 1–4 执行计划

核查日期 2026-12-28。项目目标是在 LIBERO-Live 上复现最小闭环，并改善 `moving_target` 在 0.045–0.08 m/s 下的检测 Recall 和抓放成功率（SR）。本阶段只在本地 CPU 执行，Colab 用量为 **0 CU**。

## 1. 代码底座与 CPU 基线

- 代码底座来自 [LiveRUA 上游 `76f9467`](https://github.com/boss-server-ops/LiveRUA/tree/76f9467f95338a60a7f0949259410b0d5373cf0b) 的 62 文件快照。公开版本保留 Apache-2.0 `LICENSE`、`CITATION.cff` 中的作者归属与原始文档，并省略个人联系邮箱。论文为 [arXiv:2612.34811](https://arxiv.org/abs/2612.34811)。
- macOS arm64、CPython 3.12.8、独立 `.venv`。`pytest tests/` 收集并通过 **46/46** 项，0 失败、0 跳过，8.67 s，逐项日志归档于项目 Drive `results/phase0-cpu/pytest.log`。环境只有 LiveRUA、NumPy、Pillow、pytest 及其轻量依赖。另用 Python 3.11.16 和 Fast-RUA 自带的 `harness/requirements.txt` 验证了 `LiberoHost`、`LiberoSession`、`Episode`、`InterruptibleLiberoServer` 导入及 runner `--help`。两项检查均未安装 Torch、CUDA 或 MuJoCo。
- 后续把纯视觉跟踪、数据契约与速度估计放进 `src/liverua/tracking/`，将仿真注入和打分保留在 bench 边界，控制集成留在 `interruptible.py` 与 LIBERO 适配层。Phase 0 保持上游运行行为。

```bash
uv venv .venv --python 3.12
uv pip install --python .venv/bin/python -e . numpy==2.6.0 Pillow==13.0.0 \
  pytest==9.2.0 iniconfig==2.3.1 packaging==26.4 pluggy==1.7.0 Pygments==2.21.1
.venv/bin/python -m pytest tests/
```

| 上游单测文件 | 通过 |
| --- | ---: |
| `test_arm_adapter.py` | 3 |
| `test_collector.py` | 8 |
| `test_interruptible.py` | 2 |
| `test_metrics_and_events.py` | 4 |
| `test_observer.py` | 16 |
| `test_planner_proxy.py` | 3 |
| `test_robodojo.py` | 3 |
| `test_runner.py` | 3 |
| `test_stats.py` | 4 |

## 2. 代码审计与实验边界

### 动态场景实际怎样运行

1. `runner.py` 将任务、种子、事件参数与 observer 配置通过 `RT_*` 环境变量交给独立 `liverua.benches.libero.server`。`server.open()` 先让 Harness 加载任务和初态，再绑定 `DynamicEventManager` 并包装 `arm.follow`。`--profile libero` 在核查的 Harness 固定 Panda、原生相机及 512 px。任务名沿用 `libero_spatial_t0` 等四套标准任务，后端安装包走 LIBERO-PRO。首轮须检查任务顺序、BDDL 与 init-state 索引，避免跨版本样本漂移。 [runner](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/benches/libero/runner.py#L164) · [server](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/benches/libero/server.py#L34) · [Harness profiles](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/src/rua_harness/benches/libero/profiles.py)
2. `events.py` 通过 `sim.rs.objects_dict` 绑定目标自由关节。传 `--target-obj` 时用精确键或唯一的大小写无关键，省略时取第一个七维自由关节物体，可能选中干扰物。初始轴向由种子确定，默认沿 world Y、振幅 0.10 m。步号达到 `start_step` 后，命令位置每次推进 `speed × 0.05`，即 2.25–4.00 mm/步。超过振幅时反向，区间内每步以 `0.05 / mean_reversal_s` 概率翻向。注入器直接写单轴 `qpos`，将自由关节 `qvel` 清零后设置该轴速度，再 `forward()`。物体离初始 Z 超过 25 mm 或 `_check_grasp` 为真时，永久停止驱动。runner 默认 `speed=0.08, start_step=0, mean_reversal_s=12`，复现实验显式传 `start_step=10`。`DynamicEventSpec` 自身默认速度 0.045、反转均值 10 s。 [events](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/events.py#L73) · [runner 参数](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/benches/libero/runner.py#L22)
3. 实际回调在 `arm.step(arm.arm_command(...))` 之后，同一个 `follow` 线程内运行。`DT=0.05` 表示 20 Hz 仿真时间。`grip`、`wait`、轨迹后的常规 settle 和 preempt soft-settle 没有这段回调，请分别记录实际注入步数、全局 `sim.steps` 与墙钟时间。重规划时仿真没有持续推进的保证。Phase 1 保留原注入时钟复现，另在 Phase 3 做固定步长、外部时钟推进的仿真压力测试，报告两种结果。 [控制包装](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/interruptible.py#L78)
4. 达到相对 `_last_obj_pos` 的 40 mm XY 位移时，`moving_target_drift` 入账，日志至少间隔 20 仿真步。运行时 `_last_obj_pos` 在绑定和实际 `PREEMPT` 后更新，跨 primitive 保留。collector 用随机 0.055–0.095 m/s、XY 随机轴、0.15 m 振幅和延后起点，并在 ≥38 mm 且已有至少三帧时标注 `PREEMPT`，还使用真实抓取状态做训练标注。训练分布、运行配置和评测标签应分别归档。 [事件标记](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/events.py#L180) · [collector](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/benches/libero/collector.py#L420)

### 观测、抢占与容易误读的指标

| 接口 | 运行时用途与约束 |
| --- | --- |
| `sim.observe(["agentview"], robot_mask=False)` | 上游视觉 monitor 取 `images.agentview`，缩到最长边 384 px，JPEG quality 80。Harness 同包还提供对齐的 `depth`（光轴方向米制，float32）、`cameras`、`proprio` 和步号。Phase 2 使用 RGB-D 与校准的投影/反投影，默认取固定 `agentview`，可用标定外参或手眼 FK 支持 wrist。Harness `robot_mask=True` 返回的 MuJoCo geom mask 仍是特权通道。 |
| `[EXEC_STATE]` | `op=goto`、本 primitive 的 `sent/planned` 与进度、arm-frame TCP XYZ、`holding=(grip_goal>0 and finger_width>0.004)`。这组量可用控制命令、编码器和夹爪遥测实现。`holding` 为代理量，须标记过渡态，不能使用仿真接触来修正。`site_xpos` 在现代码里作为 world TCP 传给注入器做触发判断，算法使用同坐标系下的标定/FK TCP。 |
| `objects_dict`、物体 `qpos/qvel`、`body_xpos`、`_check_grasp`、geom ID、语音 `actionable/new_goal` 字段 | 仿真注入器用真值构造场景。评测端用真值独立打分、计算 Oracle 上界。允许的语音输入是用户原话。目标选择来自任务文本、规划器的视觉绑定或事前登记的人工画框。tracker/controller 的接口不接收环境对象、事件模式、目标仿真实例名、注入步号或 GT 事件。机器人自身的关节和夹爪读数可经传感器适配器提供。 |
| 固定轮询与事件轮询 | 当前 `steps % monitor_interval == 0 or fired`，且 `steps < planned`。默认 10 步一轮，短 primitive 的尾步不会轮询。`fired` 由 GT 到达触发，会暗中改变非 Oracle monitor 的采样时刻。保留 `upstream_exact` 作为复现记录。论文式对比使用 `clean_fixed`，所有非 Oracle 模式去掉 GT 唤醒，用同一固定时间栅格，包括带语音的场景。用相同传感器流改变 GT 标签时验证请求帧序列、观测和决策不变。 |
| `LiveObserver` 到 planner | `server.py` 实例化同步 `LiveObserver`，每轮最多 8 帧，走非流式 `/chat/completions`（96 token、temperature 0、无 thinking，15 s timeout），阻塞该仿真控制线程。`none` 永远沉默，`naive_joyai` 去遥测，`exec_aware` 三态，两个 `binary_stop` 模式裁掉语义或只转发原话，`decoupled_vcd` 为全图灰度 MAD + 关键词。SSE `StreamingEarlyPreemptObserver` 与可选 `planner_proxy` 不是该 LIBERO 路径。 |
| `PREEMPT` | 跳出旧路径，最多执行 5 个 grip 保持的 hold 步（最多 0.25 s 仿真时间，可提前退出）。`runner._goto()` 只对 `goto` 捕获 `preempted`，减去 hold 步计算进度、尝试附新 `agentview`，并抛 `CallFailed("Preempted", …)` 跳过同一 cell 的余下语句。宿主保留 kernel 变量，所以旧目标变量仍需重定位。其他调用即使经过 `follow` 也不能默认获得相同的宿主语义。 |

- **Oracle 与 goal switch 的闭环缺口**。虽然 `LiveObserver` 和 CLI 暴露 `oracle_sem`，`interruptible.py` 只在 `mode == "oracle"` 传 `oracle_signal`。goal switch 在 runner 以 `--event-mode human_bargein` 配 `--utterance --alt-obj --alt-dst` 执行。没有独立 `goal_switch` CLI 值，也不会从名称自动生成指令。Oracle+Sem 比较前，只在 Oracle 路径补齐信号并做契约测试。`check_goal_switch()` 用 XY ≤14 cm、Z 差 ∈[−4, 16] cm 做 3D 真值评分。另报旧任务是否仍成功及原本已满足新目标的比例。 [observer](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/observer.py#L307) · [事件与计数](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/interruptible.py#L126) · [Goal Switch](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/events.py#L353)
- **现有计数容易高估 Recall、低估 FPR**。`unhandled_actionable_step` 为跨 primitive 的 FIFO，未规定匹配期限或 preempt reason，且 `moving_target` 有 ≥30 mm 的额外真阳性分支。`false_preemption_rate` 除以总 monitor calls（含正例），`none` 的 0/0 不作有效 FPR。新评分离线读取单调时间、事件真值和不可变动作记录。一对一匹配原因和时窗，且分别统计 clean tick 与 clean episode FPR。保留原 JSON 便于溯源。 [原计数](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/src/liverua/interruptible.py#L21)
- **慢漂移与追赶**。原论文附录 A.2 的单触发 Recall 在 0.045 m/s 为 12.5%（1/8），在 0.08 m/s 为 0.0%（0/7）。单轮间移动 22.5–40 mm，宽 8 帧的 2 Hz 窗口首末约 3.5 s，中间还可发生遮挡或反转。通用 VLM/全图差分易被机械臂和夹爪自身运动干扰。若目标在现实中持续移动，1–3 s 重规划带来 45–240 mm 开环位移，叠加制动与最后下探。需要分别测检测和最后一段截获。 [论文附录 A.2](https://arxiv.org/html/2612.34811v1#A1.SS2) · [复现限制](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/docs/REPRODUCIBILITY.md#4-known-limitations) · [训练配方](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/docs/TRAINING.md) · [架构](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/docs/ARCHITECTURE.md) · [Benchmark](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/docs/BENCHMARK.md) · [真机输入](https://github.com/boss-server-ops/LiveRUA/blob/76f9467f95338a60a7f0949259410b0d5373cf0b/docs/REAL_ROBOT_GUIDE.md)

## 3. 外部依赖、来源与锁定版本

### Harness 与仿真

`rua_harness` 的源码在 [Fast-RUA `5c2f02c` 的 `harness/src/rua_harness`](https://github.com/roboterax/Fast-RUA/tree/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/src/rua_harness)。该提交是核查日可访问的兼容候选，上游 LiveRUA 没有公布实验锁定的 Harness SHA。Fast-RUA 根 wheel 只含 `fast_rua*`，`harness/` 无独立打包配置。保留 checkout 的 prompts/config/skills，policy 进程用 `PYTHONPATH=$FASTRUA/harness/src`。子进程由 Harness 自带 `server_env` 重设其源码路径，再由 LiveRUA 添加自己的 `src`。

Fast-RUA 的 [standalone `setup_libero.sh`](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/scripts/setup/setup_libero.sh) 正好对应 `LiberoSim` 的 `from liberopro.liberopro …`，在 CPython 3.11 中构建 `bench-libero`。它固定 [RLinf/LIBERO-PRO `d1e11fb`](https://github.com/RLinf/LIBERO-PRO/tree/d1e11fb181b8544487d27742c0caa3a4d46452ad)、[RLinf/LIBERO `a832307`](https://github.com/RLinf/LIBERO/tree/a8323074d93a09e32bd898630a70531b1f51bc77)、[assets `e4b10c9`](https://huggingface.co/datasets/RLinf/LIBERO-PRO-assets/tree/e4b10c9adc5735c9c8776917527178e693ef10b3)、robosuite 1.5.2、MuJoCo 3.3.0、NumPy 1.26.4、gym 0.26.2、CPU Torch 2.7.1。标准 [Lifelong-Robot-Learning/LIBERO `8f1084e`](https://github.com/Lifelong-Robot-Learning/LIBERO/tree/8f1084e3132a39270c3a13ebe37270a43ece2a01) 是 Fast-RUA 另一套训练安装器的锁定依赖。单装它无法满足此处的 `liberopro.liberopro` 导入。仿真进程使用 CPU Torch，渲染走 EGL。

### 模型与分割

以下为 Hugging Face API 与固定 revision 的配置元数据。本阶段读取了元数据，SAM3 另做匿名 `HEAD` 验证，大权重留到后续阶段。

| 用途与权重地址 | HF revision | 文件体积与实现 |
| --- | --- | --- |
| 9B Planner [Haodong082399/Fast-RUA-9B-SFT](https://huggingface.co/Haodong082399/Fast-RUA-9B-SFT) | `fe3303b771c8ffac285607e38e993d57e4840f80` | 公开，Qwen3.5-9B，9.410B BF16 参数，18.82 GB / 17.53 GiB。 |
| 27B Planner [Haodong082399/Fast-RUA-27B-RL](https://huggingface.co/Haodong082399/Fast-RUA-27B-RL) | `5b1079a212feeb20c649c516d46acc64227d5a44` | 公开，基于 Qwen3.8-27B，配置架构仍为 `Qwen3_5ForConditionalGeneration`，BF16+FP32 合计 55.64 GB / 51.81 GiB。发布的是未量化权重。 |
| Monitor base [jdopensource/JoyAI-VL-Interaction](https://huggingface.co/jdopensource/JoyAI-VL-Interaction) | `86124c620faddd7be7b7f2722f29cd5192f21c38` | 公开，`Qwen3VLForConditionalGeneration`，8.767B BF16，17.53 GB / 16.33 GiB。 |
| Monitor adapter [heart666888/LiveRUA-JoyAI-VL-8B-LoRA](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA) | `b0bf632d9b7244da94b4df60189ebf8d27e86a8d` | 公开，PEFT `r=32`，`base_model_name_or_path` 对应上述 base，adapter 349.25 MB / 0.325 GiB。用 `rtrua_lora_v25` 请求，单独确认基础 tokenizer 能输出所需控制标签。 |
| Planner 定位 [facebook/sam3](https://huggingface.co/facebook/sam3) | `3c879f39826c281e95690f02c7821c4de09afae7` | `sam3.pt` 3.45 GB，manual gate，匿名请求实测 HTTP 401 `GatedRepo`。使用获批 HF 账号预取。Meta [SAM3 源码](https://github.com/facebookresearch/sam3/tree/8a0d491a3db545df8ef4a72893a01dbb5de8a33d) 固定 `8a0d491a3db545df8ef4a72893a01dbb5de8a33d`，通过 Fast-RUA 的 `harness/services/sam3_server.py` 提供 `/health`、`/image`、`/segment`。 |

`--sam3-url` 空值时，Harness 照常提供 `look`/`to_world`，但 `find`、`measure` 会拒绝执行，不能作为原版闭环通过。先做真实 RGB 图像的文本及 box prompt，随后验证 `find` → `measure` 的米制深度反投影。SAM3 缺授权时，可用从任务描述与首帧人工框选的像素 ROI 加深度、KLT/模板做诊断。需要 planner 调用 `find`/`measure` 的降级闭环，Phase 1 另提供实现相同 `/health`、`/image`、`/segment` 协议的 CPU 视觉适配器，或对诊断执行明确的 `look` → 人工 bbox → `to_world` 脚本；结果标记感知后端，分别统计。Phase 2 可在规划器首次视觉定位后复用 ROI，快环无需每帧跑 SAM3。 [SAM3 客户端](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/src/rua_harness/vision/sam3_client.py) · [DepthScene](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/src/rua_harness/vision/rgbd.py)

## 4. Colab 内存与运行预算

权重体积用 GiB，并按 `nvidia-smi` 的实际 MiB 计算卡容量。按单请求序列，BF16 KV 下限 `2 × full_attention 层数 × KV heads × head_dim × 2 B × tokens`。9B 的 8 个 full-attention 层在 16K 时约 0.50 GiB，27B 的 16 层约 1.00 GiB。两者另有 GDN/卷积状态、混合缓存对齐与 padding。JoyAI 的 36 层在 8K 时约 1.13 GiB。首轮每服务分配 1.5 GiB cache，并为各自的 CUDA 上下文、视觉 encoder 临时张量、prefill 激活与碎片另计 2–5 GiB。SAM3 纯 BF16 权重理论约 1.60 GiB，服务仍保留部分 FP32 参数与工作区，按 **3–5 GiB 峰值**、EGL/附加开销 **0.5–1 GiB** 做预算。论文报告 5090 实测 monitor 23.6 GB、FP8 27B planner 31.1 GB。双服务共卡使用下节的显式 cache 与上下文上限。 [论文表 6](https://arxiv.org/html/2612.34811v1#A1.T6) · [vLLM CacheConfig](https://docs.vllm.ai/en/v0.18.1/cli/serve/#cacheconfig)

| 单卡 | 建议拓扑、估算峰值及准入 | 一次 Phase 1（含启动、拨测、短跑）的规划预算 |
| --- | --- | --- |
| **A100 80GB** | **首选 9B BF16 + JoyAI BF16/LoRA + SAM3 + EGL 共卡**，分进程，预计 44–54 GiB。27B BF16 + 同样 monitor/SAM3 约 78–89 GiB，缺足够余量。27B 优先预量化 W4A16（约 50–63 GiB 合计），或使用验证过的 Ampere FP8 weight-only Marlin；如必须全 BF16，可单独运行 27B+SAM3 做 open-loop，或在获批的两张 Colab 卡上拆 planner/monitor 并重新测跨进程时延。 | 0.75–1.5 h × 10–16 CU/h ≈ **8–24 CU** |
| **A100 40GB** | 同时放入两套 BF16 权重和 adapter 已约 34.2 GiB。优先 9B W4A16（约 6–8 GiB 权重）+ BF16 monitor + SAM3，预计 33–44 GiB，需实测落在 ≤36 GiB。也可先用下节 9B BF16 + 8 GiB CPU offload 试启，单列延迟。超限时用 CPU bbox 诊断或 monitor 独卡回放。27B BF16 权重本身超容量，27B W4 单跑可试。 | 1–2 h × 6–13 CU/h ≈ **6–26 CU** |
| **L4 24GB** | 默认分别跑 9B W4 + SAM3/EGL 的 planner-only smoke，以及 8B monitor 的独立固定帧回放。全闭环候选为两个 W4 VLM + CPU 视觉适配器，预计 19–25 GiB，须过显存与语义同等性门槛。额外常驻 SAM3 容易超限。JoyAI 可合并 LoRA 至 BF16 后离线量化并验证特殊标签，运行时 LoRA+W4 兼容性也需单独通过。两模型分时回放只提供各自的测量。同步拆卡部署需独立 Colab 资源与授权的私有连接。 | 1.5–3 h × 2.5–6 CU/h ≈ **4–18 CU**，第二张卡另计 |

上表 CU/h 是预算假设。Colab 卡型、当期费率与 80GB 配额以会话显示为准。启动后登记实际扣减和 10 个 warm episode 的墙钟 p50/p95，再按 `总 CU = 各 VM 已连接小时 × 对应实测 CU/h` 估算。9B 双模型和 SAM3 需约 41 GB 下载，27B 双模型和 SAM3 约 77 GB。按有效 40–150 MB/s，纯传输约 5–18 / 9–33 分钟，另计 Drive I/O、安装和启动。用 CPU-only 准备环境与缓存的计费也要单列。A100 的 SM 8.0 无原生 FP8 W8A8，27B 上游脚本针对 Blackwell；L4 SM 8.9 具备原生 FP8，仍须通过版本和模型兼容性验证。低显存测试使用预量化文件，避免加载时先物化完整 BF16。 [Colab FAQ](https://research.google.com/colaboratory/faq.html) · [Colab 发行说明](https://colab.research.google.com/notebooks/relnotes.ipynb) · [NVIDIA L4](https://www.nvidia.com/en-us/data-center/l4/) · [vLLM 量化](https://docs.vllm.ai/en/v0.30.0/features/quantization/fp8/)

三档分别以 GPU 峰值 ≤ 所见总量减 8 / 4 / 2 GiB 为准入。逐进程记录启动峰值、空闲、典型请求及双服务最长实际 prompt（16K/8K 总上下文上限）同时运行的峰值。量化版本先用固定回放对照 BF16，10 个带图 planner 请求均能解析工具调用，20 个标注 monitor 片段的三态决定至少 19 个与 BF16 一致且无新增 clean preempt。版本、上下文、图像上限、量化或 offload 变动另立 run ID。首个 10 分钟 warm 子集如出现 OOM 或两次服务重启，收集日志后停止并降级，Phase 1 单次暂按 27 CU 封顶。

## 5. Phase 1 · 最小闭环

### Linux 安装与预检

在后续获授权会话执行。先用 Colab Drive 挂载，把本地分支用 `git archive HEAD` 导出到项目 Drive 的 `notebooks/`，在 Colab 解包到 `/content/LiveRUA`，保持本地 commit 来源可追踪。下面在 Colab 的同一持久 shell 执行，或在 Notebook 中写作一个脚本并在每次调用时加载环境。Colab 不继承 Mac 的 `127.0.0.1:12451` 代理。本地后续访问 GitHub/HF 时使用题设代理。

```bash
set -euo pipefail
export LIVE=/content/LiveRUA FASTRUA=/content/Fast-RUA
export DRIVE_ROOT=/content/drive/MyDrive/live-rua
export W=/content/liverua-work
mkdir -p "$W"/{envs,models,logs,results}
export NO_PROXY=localhost,127.0.0.1 no_proxy=localhost,127.0.0.1
test "$(uname -m)" = x86_64
nvidia-smi --query-gpu=name,driver_version,memory.total --format=csv
df -h /content
free -h

apt-get update -qq
apt-get install -y -qq libegl1 libgl1 libglvnd0 libgles2 libglfw3 libgl1-mesa-dri
ldconfig -p | grep -E 'libEGL[.]so[.]1|libGL[.]so[.]1'
ls /usr/share/glvnd/egl_vendor.d
python3 -m pip install uv
uv python install 3.11 3.12

git init "$FASTRUA"
git -C "$FASTRUA" fetch --depth 1 https://github.com/roboterax/Fast-RUA.git \
  5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc
git -C "$FASTRUA" checkout --detach FETCH_HEAD
export PYTHONPATH="$FASTRUA/harness/src"
uv venv "$W/envs/policy" --python 3.11 --seed
POLICY="$W/envs/policy/bin/python"
"$POLICY" -m pip install -r "$FASTRUA/harness/requirements.txt" -e "$LIVE" huggingface_hub==0.36.2
BASE_PY="$(uv python find --managed-python 3.11)" \
  bash "$FASTRUA/harness/scripts/setup/setup_libero.sh"
source "$FASTRUA/harness/.bench-data/libero-pro/env.sh"
"$LIBERO_BENCH_PY" -m pip install -e "$LIVE"
"$POLICY" -m liverua.benches.libero.runner --help
"$LIBERO_BENCH_PY" -c 'from liverua.benches.libero.server import InterruptibleLiberoServer'
```

在下载大模型前，先验证四个标准 suite 都能加载 10 个任务和选定 init state。通过 `rua_harness.benches.egl.pin("0")`（在 MuJoCo 渲染导入前）与 `LiberoSim(..., **resolve_profile("libero", task, seed))`，执行 reset、一个安全空动作 step、`observe`、close。检查两路 512×512 RGB/depth、有效光轴深度、非黑图及 step 增量。EGL 问题先核查 libEGL/glvnd、NVIDIA vendor 与 `server.log` 的 EGL 映射。可用软件渲染分支定位问题，其吞吐单列。若原版 `LiberoSim` 与 pinned assets 无法拉起，先归档缺失文件/报错并修复版本匹配。 [Fast-RUA 安装说明](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/docs/getting_started/installation.md)

```bash
"$LIBERO_BENCH_PY" -c '
import numpy as np
from rua_harness.benches.egl import pin
pin("0")
from rua_harness.benches.libero.profiles import resolve_profile
from rua_harness.benches.libero.sim import LiberoSim
from liberopro.liberopro import benchmark

for key in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
    suite = benchmark.get_benchmark_dict()[key]()
    assert suite.n_tasks == 10, (key, suite.n_tasks)
    assert all(len(suite.get_task_init_states(i)) for i in range(10)), key
task = "libero_spatial_t0"
sim = LiberoSim(task, **resolve_profile("libero", task, 0))
try:
    print(sim.reset(0)["instruction"])
    sim.step(np.zeros(7))
    obs = sim.observe(["agentview", "wrist"], robot_mask=False)
    assert obs["step"] == 1
    for cam, rgb in obs["images"].items():
        depth = obs["depth"][cam]
        assert rgb.shape == (512, 512, 3) and np.ptp(rgb) > 0, cam
        assert depth.shape == (512, 512) and np.mean(np.isfinite(depth) & (depth > 0)) > 0.95, cam
finally:
    sim.close()
'
```

首轮选择 vLLM 0.18.1 CUDA 12.9 PyPI 轮子（Torch 2.10.0），支持上述两个 architecture 和 `qwen3_xml`。选择支持该 CUDA 版本的 Colab 运行时，先打印 `torch.version.cuda` 与 capability。若 wheel/driver ABI 不合，换兼容 Colab runtime 版本，再记录环境。SAM3 单独使用 CPython 3.12 + PyTorch 2.10.0/torchvision 0.25.0 cu128，并保留 `pkg_resources` 所需的 setuptools 版本。仿真使用单独的 CPU Torch 环境。 [vLLM 安装](https://docs.vllm.ai/en/v0.18.1/getting_started/installation/gpu/) · [支持架构](https://docs.vllm.ai/en/v0.18.1/models/supported_models/) · [SAM3 安装](https://github.com/facebookresearch/sam3/tree/8a0d491a3db545df8ef4a72893a01dbb5de8a33d)

```bash
uv venv "$W/envs/vllm" --python 3.12 --seed
uv venv "$W/envs/sam" --python 3.12 --seed
SERVE="$W/envs/vllm/bin/python"
export SAM3_PYTHON="$W/envs/sam/bin/python"
"$SERVE" -m pip install 'vllm==0.18.1' --extra-index-url https://download.pytorch.org/whl/cu129
"$SAM3_PYTHON" -m pip install torch==2.10.0 torchvision==0.25.0 \
  --index-url https://download.pytorch.org/whl/cu128
"$SAM3_PYTHON" -m pip install setuptools==80.9.0 einops 'opencv-python-headless==4.11.0.86' \
  'sam3 @ git+https://github.com/facebookresearch/sam3.git@8a0d491a3db545df8ef4a72893a01dbb5de8a33d'
for runtime_python in "$SERVE" "$SAM3_PYTHON"; do
  "$runtime_python" -m pip check
  "$runtime_python" -c 'import torch; assert torch.cuda.is_available(); print(torch.__version__, torch.version.cuda, torch.cuda.get_device_capability())'
done
"$SAM3_PYTHON" -c 'from sam3.model_builder import build_sam3_image_model'
```

从表中按需按 revision 下载至 Drive `checkpoints/hf/`，然后复制已完成的权重快照到本地 `$W/models/`（以仓库名的最后一段为子目录）。HF token 用 Colab Secrets 注入，只在下载阶段可用。用 `hf download <repo> --revision <sha> --local-dir <path>`，SAM3 只下载 `sam3.pt`，两档 planner 无需同时下载。先检查 Drive 配额与 `/content` 空余。以上一律保存 revision、文件大小与环境 freeze 供断线续跑。

### 服务与 smoke 顺序

在 A100 80GB 用下列基准配置。脚本启动 runner 时用绝对 `--out`，避免 Harness 子进程变更工作目录后把 metrics 写入错误位置。vLLM 两服务 Eager、batch 1、固定 KV 上限；监控启用八帧，planner 先限制在 8 个历史图像。A100 40GB 的无量化尝试可给 planner 附加 `--cpu-offload-gb 8`；L4 换成在 Colab 生成/验证过的预量化目录和相应 vLLM backend 后按拓扑表运行。 [vLLM serve flags](https://docs.vllm.ai/en/v0.18.1/cli/serve/)

```bash
export SAM3_CHECKPOINT_PATH="$W/models/sam3/sam3.pt"
export SAM3_SERVER_ARGS="--cache-images 16"
bash "$FASTRUA/harness/scripts/sam3_service.sh" start 0 18300
curl -fsS http://127.0.0.1:18300/health

export VLLM="$W/envs/vllm/bin/vllm"
export CUDA_VISIBLE_DEVICES=0
wait_api() {
  local port="$1" pid="$2" attempt
  for attempt in {1..240}; do
    curl -fsS --max-time 2 "http://127.0.0.1:$port/v1/models" && return 0
    kill -0 "$pid" 2>/dev/null || return 1
    sleep 2
  done
  return 1
}
serve_options=(--host 127.0.0.1 --dtype bfloat16 --enforce-eager --max-num-seqs 1
  --max-num-batched-tokens 2048 --enable-prefix-caching --enable-chunked-prefill
  --limit-mm-per-prompt '{"image":8,"video":0}'
  --default-chat-template-kwargs '{"enable_thinking":false}')
"$VLLM" serve "$W/models/Fast-RUA-9B-SFT" "${serve_options[@]}" --port 18080 \
  --served-model-name fast-rua-9b --max-model-len 16384 --kv-cache-memory-bytes 1610612736 \
  --enable-auto-tool-choice --tool-call-parser qwen3_xml >"$W/logs/planner.log" 2>&1 &
PLANNER_PID=$!
wait_api 18080 "$PLANNER_PID"
"$VLLM" serve "$W/models/JoyAI-VL-Interaction" "${serve_options[@]}" --port 7060 \
  --max-model-len 8192 --kv-cache-memory-bytes 1610612736 --enable-lora --max-lora-rank 32 \
  --lora-modules "rtrua_lora_v25=$W/models/LiveRUA-JoyAI-VL-8B-LoRA" >"$W/logs/observer.log" 2>&1 &
MONITOR_PID=$!
wait_api 7060 "$MONITOR_PID"
```

拨测 `GET /v1/models`、planner 带图返回可解析 `tool_calls`（`python` cell 可由 AST 解析）、monitor 带图含 `[EXEC_STATE]` 可返回 `</silence>`/回复/委派标记；核对模型实际 ID、耗时、处理八帧的 token 上限与显存。测试 RT 交互前，至少用 1 张清晰图片和 1 条已知可行动的口令验证 LoRA 标签和无 thinking。例子里的 `akita_black_bowl_1` 必须先用对应任务 BDDL／注入日志确认自由关节绑定成功，作为**场景注入配置**。

```bash
export RT_IMAGES_MAX=8 RT_IMAGES_LOW=6 RUA_HARNESS_MAX_TOKENS=2048
common=(--task libero_spatial_t0 --seed 0 --profile libero --egl 0
  --python "$LIBERO_BENCH_PY" --api-base http://127.0.0.1:18080/v1 --model fast-rua-9b
  --sam3-url http://127.0.0.1:18300 --max-turns 25 --budget-s 240)
monitor=(--observer-mode exec_aware --observer-api-base http://127.0.0.1:7060/v1
  --observer-model rtrua_lora_v25 --monitor-interval 10)
"$POLICY" -m liverua.benches.libero.runner "${common[@]}" --event-mode static \
  --observer-mode none --out "$W/results/smoke-static-open"
"$POLICY" -m liverua.benches.libero.runner "${common[@]}" "${monitor[@]}" \
  --event-mode static --out "$W/results/smoke-static-rt"
"$POLICY" -m liverua.benches.libero.runner "${common[@]}" "${monitor[@]}" \
  --event-mode sudden_shift --trigger-step 35 --target-obj akita_black_bowl_1 --out "$W/results/smoke-shift"
for speed in 0.045 0.08; do
  "$POLICY" -m liverua.benches.libero.runner "${common[@]}" "${monitor[@]}" \
    --event-mode moving_target --target-obj akita_black_bowl_1 --start-step 10 \
    --speed "$speed" --mean-reversal-s 12 --out "$W/results/smoke-moving-$speed"
done
```

**通过条件**：先让上述 5 个单元完成，再在 2 个已见 task × 2 seeds 复跑 static、moving（两速度）、sudden shift 与 human distractor。每个 episode 都需有 `result.json`、`events.jsonl`、`server.log` 与 `_rt_metrics.json`，无 OOM、协议错误或未分类进程退出。至少 1 次 static 完整成功，1 次 sudden shift 或 actionable barge-in 触发安全 settle、旧 cell 停止及新图重规划，两个速度各至少 1 次实际注入并达到可打分的 GT 阈值。slow-drift Recall/SR 可以是 0，确保其分母非空并保留失败样本；`human_distractor` 短跑 0 次错误停止。原版跑通后另建 `clean_fixed` 参考，用临界项扩成 Phase 2 需要的配对基线。用 Drive 按 run ID 存原始日志/清单，停止 SAM3/vLLM 进程并断开 Colab 会话。SAM3 授权、EGL 和 GPU 模型拨测是进入完整 Phase 1 的实际门槛；Phase 0 已验证 CPU 接口与依赖来源。

## 6. Phase 2 · 检测层

1. 建立 `tracking/` 的纯输入契约，包含 `episode_id/primitive_id`、带单调时间戳的对齐 RGB-D、校准与安全获取的 TCP/夹爪遥测、经过视觉绑定的目标 ROI。tracker 返回估计三维点、质量、有效样本数与年龄，使用模拟相机输出作传感器等价输入。`agentview` 先做固定外参的 world/base 对齐和机器人干扰遮蔽（FK 投影或视觉 mask）。wrist 采用手眼外参与关节 FK；缺标定时用背景特征和 RANSAC 的相机运动补偿作为单独实验臂，若全局拟合失败则降置信，并检查机器人遮挡时的背景外点。
2. 从 SAM3 或首个视觉 bbox 取稀疏 ROI 特征，按前后向 KLT 检查、深度有效率和稳健深度反投影统计目标中心。由最近几帧估计 $p(t)$，保留该 primitive 第一个稳定可见位置为参考，以桌面 XY 分量的净位移 $\|p_{xy}(t)-p_{xy}(\mathrm{ref})\|_2$ 累计漂移。用平滑和有效位置差处理反转与噪声，避免把静态抖动积成位移。每次任务/目标/primitive 切换清状态，以新的有效 ROI 重建参考。短遮挡保留状态并拒绝低置信触发，长期遮挡走视觉重定位。用 2 Hz 同频回放和 20 Hz 传感器回放各报告一次，区分改进来自目标跟踪还是采样率。
3. 起始参数仅用于开发集：净漂移进入 30 mm、离开 15 mm，连续 3 个有效观测确认，单 primitive 最多一次同类上报；`holding` 或夹爪开合过渡态暂停漂移检测，释放并重新确认 ROI 后解锁。暂停规则仅施于视觉漂移，人工停止/改令及原有安全通道继续生效。先 shadow 记录，到门槛后把目标漂移作为单独 `object_moved` 信号交给同一上层冻结 planner。对 `upstream_exact`、`clean_fixed` 和新检测均保存相同输入/事件日志。

**验收**：在 seen `t0..t7` 调参，随后在预先确定的 8 个 held-out task × 5 seeds × 2 速度（80 个 moving episode，静态和聊天各 40）用冻结参数验收。以独立评分器统计每速度 Recall ≥75%、总体 ≥80%、较 `clean_fixed` 提升 ≥50 pp。静态和聊天的 clean tick FPR 都 ≤0.5%，各场景误停 episode 率 ≤2.5%，每场景至少 1,000 个 clean 有效采样，按 episode 聚类给区间；static SR 下降 ≤5 pp。独立评分 onset 后首检延迟 p90 ≤0.5 s（另报 onset 前的有效提前量）。遮挡进出、重复帧/乱序、相机自运动、反转、短 primitive、持物阶段均需有可回放用例。未达标先检查 ROI 可见覆盖率、标定和时间对齐，再在 seen 集修复。

## 7. Phase 3 · 快环截获与局部视觉伺服

1. 在带唯一 `primitive_id` 的 `Arm.follow` 轨迹适配器接入，算法只为明确标注的末段抓取提供修正。相机/跟踪在独立 worker 写 latest-only 快照，20 Hz Harness 消费最近估计。仿真保持 `DT=0.05`，30 Hz 只用于独立硬件等价回放验证或后续真机接口。长时间推理与规划在慢线程，用 epoch 和序号拒绝过期结果，保持唯一命令输出端。保留原 IK、滞后、strain、elbow、soft-settle 和人工停止优先级。
2. 用同一基坐标系的时间戳位置做稳健加权直线拟合或 α-β 二态滤波，输出 $\hat v$、拟合残差、有效样本数与年龄。首版用最近 0.25–0.50 s 的至少 5 个样本，方向反转降置信并重置估计。记录当前 TCP、末段实际速度及闭爪延迟，用 `p_intercept = p_latest + v_hat × clamp(观测年龄 + 预计到达/闭爪时间, 0, 0.4 s)` 形成桌面 XY 提前量。按实际路径进度小步修正旧 waypoint，再经现有 IK/限位校验。近抓点阶段用新 RGB-D 误差局部对准，保持由上层确定的高度、朝向与夹爪动作，避免局部控制误改搬运、放置或另一目标。
3. 预登记仿真初值：观测年龄 >100 ms、失配连续 3 个控制步、修正距原路径 >35 mm、推算不确定度过阈或 workspace/碰撞检查失败时，退出追踪并走安全 hold/上层重规划。每步横向修正 ≤4 mm，并受原控制器速度与加速度限制。`holding` 后冻结目标追踪修正。模拟 1/2/3 s planner 延迟时用独立扰动时钟继续作用，runner 固定仿真步与 wall time 分别入账。对照包括仅检测后重规划、仅视觉反馈 `v_hat=0`、仅提前量和完整版本。

**验收**：在 Phase 2 的 paired held-out 样本中，完整快环总体 moving SR ≥60%，较检测层 `+20 pp`、较 `clean_fixed +30 pp`，两速度分组均提升，静态 SR 损失 ≤5 pp 且负例 FPR 守住 Phase 2 红线。已跟踪可见区间速度误差 p90 ≤0.025 m/s（离线对真值），抓取前 100 ms 的 XY 误差 p90 ≤25 mm；控制回调附加计算 p95 ≤10 ms，20 Hz 调度超时率 <1%，单列包含相机渲染、观察器及 planner 的端到端墙钟。机械臂越界/碰撞、持物时视觉修正或收到人工停机后提交过期 waypoint 均为零容忍；锁死注入模组后做掉帧、低置信与连续反转回放。

## 8. Phase 4 · 配对全量复核与交付

- Phase 2/3 验收后，锁定配置和对外评估 seeds（建议 20/21/22；开发/验收用过的初态另行登记）。四套 `spatial/object/goal/10` 各 10 项，按 32 seen / 8 unseen 列独立结果。五个 runner 事件加一套明确 `human_bargein` 参数化的 goal switch，共 6 场景。每个场景每个主系统 120 个 episodes。主线 `clean_fixed` / detector-only / detector+fast loop 共 2,160 episodes；moving 需另跑第二速度 360 个，共 2,520。额外在 8 unseen × 5 个预登记 seeds 上跑 open-loop、VCD、Oracle、补齐后的 Oracle+Sem、去 ROI/自运动补偿/累计位移/holding/滞回、`v_hat=0`、仅提前量和仅末段纠偏等对应场景。Oracle 使用独立结果目录。所有匹配的对照使用相同硬件档、模型精度、任务/seed、外力参数和计时实现。
- 评分器预先锁定规则。moving 的 episode 首事件定义为目标在可测追踪区首次达到同 primitive 起点净位移 40 mm 的时刻（注入真值独立计算），正常 grasp 或短 episode 在此之前结束的记未触发，并另报覆盖率。位移持续阶段中发生的 30–40 mm 早检作为命中并报提前量，40 mm 后允许 0.75 s 匹配窗，要求目标及原因一致。多个事件原始记录可供诊断，首事件 Recall 仅一次。快环另外记录 `detect`、`servo_engage`、`preempt`、`grasp` 的区别，以实际 detection 事件计 Recall，以 simulator goal verdict 计 SR；Oracle 标签不会在线影响采样和动作。报告 clean-tick/episode FPR、Recall、SR、介入延迟、感知可用率、夹爪闭合时误差、控制超时率、planner turns、CU，并给分母、95% 配对 bootstrap（按 task/seed 块）、SR 的 exact McNemar 及必要时多重比较校正。`none` 若没有 monitor 调用，RUA monitor FPR 记 N/A，仍统计 episode 误停。
- 主线按 30–90 s/episode 举例，2,520 runs 需要约 21–63 GPU 小时、按 6–13 CU/h 约 126–819 CU；此数还未含分块启动、附加消融和 80GB 档可能的更高费率。用 Phase 1 实测更新并确定额度后按 `suite × seed × variant` 分块，manifest 记录完成与失败。每个 episode 在本地临时输出，核对结果文件后复制到 Drive，重启只续未完成的条目。超限分块按原因归档，保持配对覆盖。
- 交付 `docs/` 审计与报告，`notebooks/` 预检和跑批笔记本，`results/<run-id>/` 元数据/锁定版本/日志/CSV/置信区间/图表，`checkpoints/` 各来源与版本、合并/量化衍生文件，`demos/` 同一 task/seed 的原版与新方案成对 GIF（叠加视觉 ROI、速度、触发点和抓取结果）。分析同时给典型失败和测试覆盖范围。项目文件存放在 Google Drive 的 `live-rua` 目录，Colab 挂载路径为 `/content/drive/MyDrive/live-rua`。
