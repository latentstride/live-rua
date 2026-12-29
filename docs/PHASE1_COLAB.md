# Phase 1 Colab 最小闭环

[phase1_colab_smoke.ipynb](../notebooks/phase1_colab_smoke.ipynb) 从提交归档安装依赖、做预检、准备权重、启动服务并按 episode 保存结果。首次从 `upstream_exact` 开始。用新 run ID 切换到 `clean_fixed` 后，可复跑同一矩阵。

## 在 Colab 启动

1. 把 Notebook 和同一提交的 `phase1-source.tar.gz` 放到 Drive 项目下的 `notebooks/`。从仓库导出源码时使用 `git archive --format=tar.gz --output=phase1-source.tar.gz HEAD`。
2. 从 Drive 在 Colab 打开 Notebook，选择 **更改运行时类型 → GPU**。优先 A100 80GB，自动检测单卡的实际型号和总显存。为已获准的 Hugging Face 账号添加 `HF_TOKEN`，并在 Colab Secrets 授权当前 Notebook 读取。
3. 在配置单元填写 `RUN_ID`。初次可保留 `STAGE="all"` 和 `POLLING_MODE="upstream_exact"`。需要诊断 SAM3 拒绝访问时设置 `ALLOW_FALLBACK_ON_DENIED=True`，或直接选 `PERCEPTION_BACKEND="fallback"`。默认墙钟上限为 90 分钟，包含安装和下载。按当前 Colab 显示的每小时 CU 费率调整上限。
4. 运行全部单元。断线后，同一配置使用原 run ID 再运行。完整性校验通过的 episode 会跳过。中断和损坏的产物会保留在 run 的 `attempts/` 中。每个 run ID 在同一时间只用于一个 Colab 会话。
5. 查看 `results/<run-id>/manifest.json` 和最新的 `sessions/<session-id>/gate_checks.json`、`score.md`、`runtime.json`。脚本退出时会关闭自己启动的进程。最后在 Colab 菜单中选择**断开并删除运行时**。

A100 先跑 5 个 smoke。两条速度为 0.045 和 0.08 m/s。短跑在 `libero_spatial_t0`、`libero_spatial_t1` 的 seeds 0、1 上跑 static、两档 moving target、sudden shift 和 human distractor，共 20 个 episode。进入短跑前，脚本检查 static 成功、sudden shift 的匹配抢占和重新规划，以及两个 moving 速度均达到至少一次离线可评分位移。合法的任务失败会保存并计入 SR。短跑结束后检查四个 distractor episode 中语音确实送达且没有误停。

A100 40GB 默认启用 8 GiB Planner CPU offload。GPU 总峰值按 `nvidia-smi` 采样，三档分别保留 8、4、2 GiB。每条采样包含 GPU 总量、PID 及可读取的进程显存。报告分别保存服务启动、空闲、八图并发拨测和每个 episode 的采样峰值。vLLM 初始空闲显存校验使用分档比例，KV cache 使用 1.5 GiB 的显式设置。 [vLLM 0.18.1 启动检查](https://github.com/vllm-project/vllm/blob/v0.18.1/vllm/v1/worker/utils.py#L371) · [vLLM 0.18.1 Serve 参数](https://docs.vllm.ai/en/v0.18.1/cli/serve/#cacheconfig)

### L4 量化输入

默认 L4 在独立服务阶段运行 W4 Planner/SAM3 open-loop 和 BF16 Monitor/LoRA 固定帧回放。固定帧回放的结果写到 `monitor_replay.json`。将 `PLANNER_QUANT_DIR` 设为用户已验证的 W4 模型目录，并将 `QUANT_QUALIFICATION` 指向该模型的 JSON 凭据。共卡诊断还须设置 `L4_FULL=True`、`MONITOR_QUANT_DIR` 和 `PERCEPTION_BACKEND="fallback"`。A100 40GB 可通过同样的 Planner 两个字段使用已验证的 W4 权重。

凭据的 `planner` 字段含 `base_revision`、`image_tools_parsed`（至少 10）和 `sha256` 文件名到散列的映射。共卡时另加 `monitor`，含 `base_revision`、`merged_lora_revision`、`clips`（20）、`decisions_match`（至少 19）、`added_clean_preempts`（0）和 `sha256`。两个映射列出目录内全部模型文件，至少含 `config.json` 和 `.safetensors` 权重。`config.json` 须声明 4-bit 量化。基础和 LoRA revisions 见 Phase 0 计划。CPU fallback 的分割采用颜色、像素点与框选。未知文本提示可以返回空掩码。所有 fallback run 使用独立目录和独立评分分组。 [Phase 0 锁定版本及三档拓扑](PHASE0_PLAN.md)

## 评分与产物

独立使用 runner 时，`clean_fixed` 自动生成评测日志。`upstream_exact` 使用 `--record-eval` 时也会生成。Fast-RUA 的 `events.jsonl`、`result.json` 和 `server.log` 与只追加的 `rt_trace.jsonl` 位于同一个 episode 目录。后者记录采样、决策、实际抢占、独立 GT、全局仿真步、单调时间、轮询方式与感知后端。原版 `_rt_metrics.json` 保留原始统计和序列化。离线评分读取事件和 simulator verdict。

```bash
liverua-score /content/drive/MyDrive/live-rua/results/phase1-upstream-exact --out /content/phase1-scores
```

对照运行可用 `--baseline` 加入基线目录。评分按场景、速度、轮询方式、observer、感知后端和 cohort 分组。配对比较使用同一 task/seed 和同一感知后端，对 SR 给出 exact McNemar 与 Holm 校正，对比率差给出按 task/seed 重采样的 95% 区间。

- `clean_fixed` 的非 Oracle observer 在全局仿真步能被轮询间隔整除时采样，同时保留原有运动窗口和尾步限制。语音给观察器的字段只有文本。同一帧流改变 GT 标签时，发给观察器的帧、状态和决策保持一致。
- Moving target 的第一事件从有定位记录且仍在注入的每个 primitive 起点独立计算。首次达到 40 mm 作为起点。仅持续进入 30–40 mm 区间且随后在同一 primitive 达到 40 mm 的同目标、同原因检测会计入提前量。先停而无法确认 40 mm 的样本另列为未确认早停。ROI 的真实图像可见率留待跟踪器评测。
- 匹配针对正确原因。默认正向时窗为 0.75 s，也用于 sudden shift、human barge-in 和 goal switch。Moving target 还要求身份一致。用 `--eval-target-label` 指定仿真实例的评测映射，用 `--observer-target` 预登记专注的单个视觉目标。二者只进入日志。`binary_stop`、普通 `delegation` 等未提供原因的停止会报告为未匹配。
- Clean-tick FPR 的分母是 GT 匹配窗外的实际 monitor ticks。Clean-episode FPR 的分母是没有可评分事件的 episode。空分母显示 N/A。正常 grasp 或短轨迹结束前未达到阈值的 episode 记为未触发，纳入 GT 覆盖率的分母。介入与检测分别记录 p50/p90，提前量单列。Goal switch 单列原目标成功、新目标成功和初态已满足新目标的比例。新目标 SR 对实际下发了新指令的成功赋分。
