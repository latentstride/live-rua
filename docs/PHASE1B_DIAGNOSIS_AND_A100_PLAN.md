# Phase 1-B 复盘与 A100 配对评测

## Static 0/1 的根因

最终计入离线评分的 `smoke-static-open` 首次定位错了物体。原始 agentview 图像显示两只黑碗位于右侧，目标碗的中心约为 `(383, 296)` px。叠加图 `pictures/003_look.jpg` 显示，返回的第一张 “black bowl” mask 实际覆盖左侧黑色柜体和炉台边缘，共 30,748 px，质心 `(70, 290)`，置信度 0.60。第二轮用这张 mask 得到的 3D “碗”尺寸为 239 × 160 × 198 mm。CPU 适配器以亮度和颜色连通域选 mask，按面积排序，并固定返回分数 0.60。对 plate 和 ramekin 使用同一白色阈值，第二轮两者被测量为同一个位置 `(0.714, 0.205, −0.004)` m，尺寸也完全相同。图像与输出共同把首次误导定位到分割和排序环节。

| 轮次 | 证据 | 对执行的影响 |
| --- | --- | --- |
| 1–2 | 第一个 mask 是柜体与炉台。对右侧图像点的测量给出正 Y，而错误 mask 给出 Y = −0.261 m | 碗和落点的空间信息互相矛盾 |
| 3–5 | 规划器先去 `(0.570, −0.266, 0.230)`，用了 36 步。第 4 轮重新测得碗在 `(0.619, 0.218, 0.020)`，第 5 轮仍向负 Y 接近并触发 BLOCKED | 视觉误导持续，并叠加了规划器没有用新测量修正动作的问题 |
| 6–12 | 多次 BLOCKED 或 short of target。第 11 轮仅在 `goto` 成功时夹紧，条件未满足，第 12 轮耗尽 220 步 | 实际执行从未发出夹紧动作，最终无抓取或摆放 |

最终回合耗时 110.29 s，12 次 planner 请求均 HTTP 200，结束原因均为 `tool_calls`，输出为 70–201 token，低于实际 1,536 token 上限。请求输入峰值 17,872 token，当次上下文为 49,152，使用 BF16 KV。结果是仿真 `episode_over`、220/220 步、错误列表为空、离线 SR 0/1。没有观察器调用或外界扰动。早先的 8,192 和 16,384 token 尝试确实分别因输入加预留输出超限和 16,584 token 输入被拒，属于独立的基础设施失败。单条轨迹可以定位可见的失效链，FP8 对策略质量的影响仍缺少同一场景、同一感知后端的对照。

证据位于 Drive 相对目录 `results/phase1-b-l4-20261229T083841Z/`，主要文件为 `episodes/smoke-static-open/{cells.jsonl,events.jsonl,result.json,states.jsonl,rt_trace.jsonl}`、`pictures/003_look.jpg`（同一 episode 目录内）、`offline-score/{score.json,score.md}`、`phase1b_measurements.json`、`serving_attempts.json` 和 `memory_peaks.csv`。

| L4 运行 | 设备显存峰值 | 结果 |
| --- | ---: | --- |
| Planner FP8 独跑，BF16 KV 48K | 18,766 MiB | 完成实际 static 回合 |
| Monitor BF16 + LoRA 独跑 | 19,318 MiB | 7 次 SILENT、1 次 PREEMPT 的 replay 通过 |
| FP8 KV 16K + prefetch monitor | 20,784 MiB | LoRA 推理 CUDA illegal memory access |
| planner BF16 KV 24K + monitor UVA offload | 20,706 MiB | 共卡探针读取超时 |
| 其他双模型尝试 | 21,098 / 21,158 MiB | 超过 20,986 MiB 安全阈值 |

Phase 1-B 消耗 3.38 CU，释放后余额 70.75 CU，活跃会话为 0。A100 复现实验采用 BF16 KV，不在监控模型上使用 prefetch 或 UVA。LIBERO 预检固定 `MPLBACKEND=Agg`，沿用 Phase 1-B 的 EGL 修复。

## 开放权重感知

| 模型 | 固定 revision | 匿名访问与权重 |
| --- | --- | --- |
| Grounding DINO Tiny | `a2bb814dd30d776dcf7e30523b00659f4f141c71` | Revision API HTTP 200，`gated=false`、`private=false`，safetensors 跟随重定向 HTTP 200，689,359,096 B |
| SAM 2.1 Hiera Small | `ee5bba1d82bb8749febdf90f45e84b687142ba03` | Revision API HTTP 200，`gated=false`、`private=false`，safetensors 跟随重定向 HTTP 200，184,305,280 B |

按系统代理的当前 HTTPS 端口执行匿名探测，并在本地用同一 revision 的 safetensors 完成 CPU 推理。模型与协议来源见 [Grounding DINO revision](https://huggingface.co/IDEA-Research/grounding-dino-tiny/tree/a2bb814dd30d776dcf7e30523b00659f4f141c71)、[SAM 2.1 revision](https://huggingface.co/facebook/sam2.1-hiera-small/tree/ee5bba1d82bb8749febdf90f45e84b687142ba03)、[Fast-RUA SAM3 服务](https://github.com/roboterax/Fast-RUA/blob/5c2f02c3d39a2fb89b7c31e9df61e7ded58ababc/harness/services/sam3_server.py)。

新评测优先探测原生 `facebook/sam3` 的 `sam3.pt`。只在授权探测返回 401 或 403 时切到 `open_vocab_gdino_sam2`。Phase 1-B 的真实返回值为 403。网络或服务故障触发诊断。首次选择后将实际后端写入 manifest、预检和 episode 记录，同一个 run ID 续跑时保持一致。`cpu_fallback` 保留供本地诊断，旧 Phase 1 工件中的 `fallback` 是历史标签。

开放服务提供 `/health`、`/image`、`/segment`。支持原始 RGB、PNG、JPEG、文本、框选、正负点击及框和点击组合。输出为原图尺寸 PNG mask、inclusive XYXY `box`、像素面积和排序分数。文本先用 DINO 对请求名词及常见易混类别联合检测，再以 SAM 2.1 根据候选框出 mask。常见空间关系使用图像中的锚点排序。GPU 推理串行，每批最多 8 框，缓存只保留 CPU RGB。

真实首帧 CPU 回放中，查询 “black bowl between the plate and the ramekin” 在 0.35 阈值下只返回目标碗，框为 `[348, 271, 418, 326]`，分数 0.449。盘子和 ramekin 分别返回 `[349, 332, 443, 401]`（0.836）和 `[338, 232, 388, 276]`（0.692）。同一帧的框选、点击、框加正负点击均返回有效 mask。公开模型 CPU 回放证实了首帧定位修复，完整控制闭环由 Gate 1 验收。

模型实际参数量约 211M，FP16 参数约 0.39 GiB。按 16 张 CPU 图片缓存、FP16 单帧推理及 CUDA 上下文，A100 上预估峰值 1.7–2.9 GiB。服务将 PyTorch CUDA allocator 限制在 2,560 MiB，驱动每约 0.5 s 采样 nvidia-smi 进程显存，公开后端实测超过 3,072 MiB 即停止。CUDA 峰值和延迟由 A100 Gate 1 采集。

## A100 执行设计

- **80GB 首选。** Fast-RUA-9B-SFT BF16、16,384 context，JoyAI-VL-8B + LoRA BF16、8,192 context。两个服务使用 eager、BF16 KV、单序列和固定 KV 内存。当前方案的 planner KV 为 2,560 MiB，monitor KV 为 1,280 MiB。设备保留 8 GiB 给彼此启动峰值、分割及 EGL。
- **40GB 自动档。** planner 在线 FP8 权重、BF16 KV 2,304 MiB、16,384 context，monitor 保持 BF16 LoRA、1,280 MiB KV、8,192 context，设备保留 2 GiB。Ampere 用 Marlin 的 FP8 weight-only 路径。这个档的显存余量更小，必须通过同样的首轮多模态同卡探针和显存闸门。 [vLLM FP8 硬件支持](https://docs.vllm.ai/en/stable/features/quantization/fp8/)
- **16K 上下文保护。** 每次请求使用 vLLM 的 chat tokenize 接口计入图片与工具定义，保留 system、初始任务和最近的完整工具交换，并为生成预留 1,536 token。按完整交换移除较旧消息，保留 CUDA 分析日志和 episode 中的原始交互记录。 [vLLM 0.18.1 tokenization 源码](https://github.com/vllm-project/vllm/blob/v0.18.1/vllm/entrypoints/serve/tokenize/serving.py)

| 闸门 | 回合数 | 预算上限 | 通过条件或配对结构 |
| --- | ---: | ---: | --- |
| Gate 1 | 11 | 6 CU | t0、t1 × seed 0、1 各跑 open-loop 和 clean_fixed RT，共 8 static。两组独立达标，每组 ≥2/4。另在 t0/0 验证 sudden_shift 和 moving 0.045、0.08，共 3 条。探针和每条回合都须无 OOM、无超时，三条扰动须记录有效真值事件 |
| Gate 2 | 88 | 28 CU | seen t0/0、t1/0，held-out t8/0、t8/1。四个 task/seed 对在六种场景上交叉测试三种主配置，共 72 条。两种移动速度均加入 feedback-only、lead-only，各 8 条，共 16 条 |
| 释放缓冲 | — | 1 CU | 为收尾、Drive 刷盘和释放运行时保留 |

Gate 2 的三种主配置是 `clean_fixed`（原版监控路径）、`phase2_detect`（Phase 2 RGB-D 融合，末段快环关闭）、`phase3_full`（20 Hz RGB-D、速度提前与末段视觉伺服）。所有对照共享任务、种子、视觉语句、扰动方式和实际后端。六场景为 static、sudden_shift、moving 0.045、moving 0.08、human_distractor、goal_switch。Goal switch 通过 human_bargein 注入新目标，固定另一只黑碗和盘子，用离线 3D 检查核验完成。扰动物体和 goal switch 绑定按 Phase 1-B 的同一 LIBERO-PRO revision BDDL 登记，首轮 EGL 预检会对所选初态核实实体绑定和新目标初始状态。两种主配置在 held-out t8/0、moving 0.08 另外保存每 4 个模拟步的原始 agentview RGB（5 Hz）和末帧，帧目录为各 episode 下的 `demo-rgb/`。

### 用量与续跑

在 Colab 资源面板填写实际每小时费率的上界和当前余额。以规划费率 12 CU/h 举例，Gate 1 工作上限 30 分钟，Gate 2 为 140 分钟，总额度 35 CU 对应 175 分钟。按 Gate 1 安装、快照与探针共 12 分钟、每条 85 秒，估计 5.52 CU。Gate 2 以 8 分钟的服务重启及预检、每条 85 秒估计 26.53 CU。两道闸门按假设的计划消耗约 32.05 CU，可用余额按 35 CU 红线仍有 35.75 CU。85 秒是排期输入，Phase 1-B 实测的 110.29 秒是不同设备和服务拓扑下的参照。Gate 2 实际吞吐以 Gate 1 观测和本阶段实时完成时间估算。若新速率或执行耗时超出计划，驱动按剩余额度准入配对块并在超时时中止当前回合。 [Colab 用量与运行限制](https://research.google.com/colaboratory/faq.html)

`cu-ledger.json` 从 Notebook 首单元开始计壁钟，安装、快照、探针、episode 和落盘计入闸门。配额记录跨已正常终止的会话累计，费率变化仅应用于新会话。若内核异常失联且无法确认释放，账本保留该次租约上限。Notebook 完成、失败或收到中断时刷新 Drive 并调用 `runtime.unassign()`。该账本基于面板费率估算，账单和会话释放状态以 Colab 资源面板为准。

每条回合经评分、配置匹配和文件 SHA-256 验证后才更新 Drive manifest，续跑会重新核验完整目录并跳过完成项。Gate 1 质量或计算故障停止评测并留下诊断。Gate 2 预算暂停保留已完成的严格配对项和未完成清单。各条件样本量为每 cohort 两对，配对统计用于观察信号和后续扩样决策。

## 交付及复现

本地验证通过 184 项 pytest，其中包括用锁定 Fast-RUA `Sam3Client` 连接 mock 推理服务的 HTTP 契约测试。Ruff、Notebook 格式与代码格编译、Bash 语法及个人邮箱、路径和密钥扫描均通过。

Drive 相对路径如下。

- `docs/PHASE1B_DIAGNOSIS_AND_A100_PLAN.md`
- `notebooks/live_rua_colab_eval.ipynb`
- `notebooks/live_rua_eval_source.tar.gz` 及同目录 `.sha256` 校验单

源码包用当前提交的 `git archive` 生成，Notebook 校验 SHA-256，并从 tar PAX header 读取提交 ID。运行结果包括 `gate1.json`、`gate2.json`、分阶段评分、配对 JSON、按 session 分组的模型日志和显存峰值。此次交付仅进行本地 CPU 验证，消耗 0 Colab CU。
