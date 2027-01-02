<div align="center">

# LiveRUA · RGB-D 漂移追踪

单卡 A100 上的具身闭环评测、漂移检测与执行诊断

[**English**](README.md) · **简体中文**

[![arXiv](https://img.shields.io/badge/arXiv-2612.34811-b31b1b.svg)](https://arxiv.org/abs/2612.34811)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project%20Page-LiveRUA--Page-0f766e.svg)](https://boss-server-ops.github.io/LiveRUA-Page/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/latentstride/live-rua/ci.yml?label=CI&logo=github)](.github/workflows/ci.yml)
[![Hugging Face Weights](https://img.shields.io/badge/HF-LoRA%20Checkpoint-ffcc00.svg?logo=huggingface)](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)
[![Demo Videos](https://img.shields.io/badge/Demos-Full%20HD%20MP4s%20%28v1.0--demos%29-2ea44f.svg)](https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-d7ff64.svg)](pyproject.toml)

[**论文 (arXiv)**](https://arxiv.org/abs/2612.34811) · [**项目主页**](https://boss-server-ops.github.io/LiveRUA-Page/) · [**真机实拍演示**](#demos) · [**系统架构 (EN)**](docs/ARCHITECTURE.md) · [**上游评测**](docs/BENCHMARK.md) · [**实测报告**](docs/FINAL_RESULTS_REPORT.md)

</div>

---

## A100 40GB 实验发布

本仓库衍生自 **LiveRUA**（arXiv:2612.34811，Apache-2.0）。感谢上游作者提供规划、监控与可中断执行框架。以下 A100 结果来自本分支的 LIBERO 闭环和部署实测。 [上游仓库](https://github.com/boss-server-ops/LiveRUA) · [论文](https://arxiv.org/abs/2612.34811) · [许可证](LICENSE)

### 系统

```mermaid
flowchart LR
    S["LIBERO RGB-D 与机器人状态"] --> M["BF16 监控器"]
    S --> T["RGB-D 漂移追踪（仿真 20 Hz）"]
    M --> G["事件融合与抢占"]
    T --> G
    G --> P["FP8 Marlin 规划器 / BF16 视觉"]
    P --> A["按 epoch 校验的机器人动作"]
    T --> V["满足入口条件时启用末段伺服"]
    A --> V
    A --> S
    V --> S
```

单张 A100 40GB 同时运行 9B Planner、合并 BF16 8B Monitor 和 CUDA FP32 Grounding DINO Tiny + SAM 2.1，整卡采样峰值 **37.03 / 40.00 GiB**。**99 局**有效回合均无 OOM 或基础设施超时。历史运行消耗 47.96 CU，离线统计和渲染消耗 0 CU。

### 99 局实测总表

| 阶段 / 条件 | Clean fixed | Phase 2 detect | Phase 3 full | Feedback only | Lead only | Open loop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate 1 静态 | 4/4 | — | — | — | — | 4/4 |
| Gate 1 突然位移 | 0/1 | — | — | — | — | — |
| Gate 1 漂移 0.045 m/s | 1/1 | — | — | — | — | — |
| Gate 1 漂移 0.08 m/s | 1/1 | — | — | — | — | — |
| **Gate 1 合计** | **6/7** | — | — | — | — | **4/4** |
| Gate 2 静态 | 3/4 | 3/4 | 4/4 | — | — | — |
| Gate 2 人类干扰 | 3/4 | 2/4 | 4/4 | — | — | — |
| Gate 2 突然位移 | 0/4 | 2/4 | 2/4 | — | — | — |
| Gate 2 漂移 0.045 m/s | 0/4 | 1/4 | 0/4 | 0/4 | 0/4 | — |
| Gate 2 漂移 0.08 m/s | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | — |
| Gate 2 目标切换（新目标） | 0/4 | 0/4 | 1/4 | — | — | — |
| **Gate 2 合计** | **6/24** | **8/24** | **11/24** | **0/8** | **0/8** | — |

各单元格为任务成功数 / 该条件完成数。Gate 1 完成 11/11 局，严格质量闸门记录两次误停及一次漂移真值未达阈值。Gate 2 完成 88/88 局，含 72 核心局和 16 消融局。Phase 3 相对基线成功率提升 **+20.8 pp**（95% 配对 Bootstrap CI **+4.2 至 +41.7 pp**，4 个 task–seed 块）。0.08 m/s 首事件召回由 **0/4 升至 4/4**，含消融的追踪方法检出 **16/16**。该速度下 Phase 3 仍为 **0/4**，轨迹未产生末段伺服采样。 [配对统计表](docs/results/comparison.md) · [实验总报告](docs/FINAL_RESULTS_REPORT.md)

![Gate 2 核心成功率](assets/results/fig_task_success.png)
![误报与连续漂移召回](assets/results/fig_recall_fpr.png)
![A100 按进程和整卡采样显存](assets/results/fig_a100_memory.png)
![0.08 m/s 仿真延迟与闭爪前误差](assets/results/fig_drift_diagnostics.png)

### 真实 LIBERO 成对 RGB 回放

两对回放均取 heldout t8/s0。左侧为 clean fixed，右侧为 Phase 3 full，每侧使用 56 张 A100 RGB，按仿真时间对齐。0.08 m/s 右侧完成检测与抢占，最终未完成抓取。

| 0.045 m/s | 0.08 m/s |
| --- | --- |
| ![0.045 m/s 基线和 Phase 3 完整版](assets/demos/moving_0.045_mps.gif) | ![0.08 m/s 基线和 Phase 3 完整版](assets/demos/moving_0.08_mps.gif) |

### Route B-2 移动目标末段纠偏

后续在单张 A100 40GB 上完成 **14/16 局**，共 **7 对**完整配对（0.045 m/s 3 对，0.08 m/s 4 对）。关闭臂记录 **0** 个伺服 tick，开启臂记录 **469** 个。两臂各自的 Task SR 为 **2/7 → 0/7**。 [逐局结果与配对分析](docs/FINAL_RESULTS_REPORT.md#route-b2)

![0.045 m/s 纠偏开关分屏](assets/demos/route_b2_moving_0.045_mps.gif)

![0.08 m/s 纠偏开关分屏](assets/demos/route_b2_moving_0.08_mps.gif)

### 本地复算与单卡重跑

```bash
python -m pip install -e '.[dev,viz]'
liverua-phase4 "$A100_ARCHIVE" --gate gate2 --source measured --out phase4-final-local
```

`A100_ARCHIVE` 指向有读取授权的原始归档，包含 manifest、评分、轨迹、RGB 回放、显存采样和释放回执。总报告给出单卡服务配置、视觉量化与缓存修复、试验矩阵和真实失败诊断。 [A100 闭环复现](docs/FINAL_RESULTS_REPORT.md#在自己的-a100-上重跑闭环) · [离线报告命令](docs/PHASE4_REPORTING.md)

---

<a id="demos"></a>
## 上游 LiveRUA 真机演示（1× 实拍）

以下全部 6-DoF 实体真机演示均为 **1× 原速实时运行**，使用**零真实机械臂训练帧**，在双卡 32 GB RTX 5090 上运行纯仿真 LIBERO 训练的 `0.99%` Frozen-ViT LoRA 监控器（`23.6 GB` BF16）+ 原生未微调 `Fast-RUA-27B-RL`（`31.1 GB` FP8）。

<p align="center">
  <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/LiveRUA_overview_with_cover.mp4">
    <img src="assets/demos/overview_cover.jpg" alt="LiveRUA 三任务实体真机总览演示视频（1× 原速）" width="82%"/>
  </a><br/>
  <strong><a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/LiveRUA_overview_with_cover.mp4">▶ 观看 / 下载三任务完整总览视频（1280×720 高清 MP4，含实时音频，30 MB）</a></strong><br/>
  <sub><em>1× 原速完整呈现咖啡豆舀取防洒改道、桌面棋类语音回滚与积木规则实时切换（<a href="https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos">前往 Release v1.0-demos 获取全部高清 MP4</a>）。</em></sub>
</p>

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/demos/demo1_coffee_scoop.gif" alt="演示 1：咖啡豆舀取倒豆途中实时改道" width="100%"/><br/>
      <strong>1. 咖啡豆舀取改道</strong><br/>
      <sub>倒豆途中 <code>229 ms</code> 触发 0.2 s 软保持，<strong>零洒豆</strong>且 <code>0/34</code> 误停（<code>30/30</code> 成功）。</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo1_coffee_scoop.mp4">▶ 高清 MP4 (8.1 MB)</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/demos/demo2_xiangqi_rollback.gif" alt="演示 2：桌面棋类搬运中语音叫停与安全回滚" width="100%"/><br/>
      <strong>2. 桌面棋类语音回滚</strong><br/>
      <sub>持子叫停触发软保持、安全归还并改走吃子（<code>30/30</code> 零掉落）。</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo2_xiangqi_rollback.mp4">▶ 有声高清 MP4 (14.2 MB)</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/demos/demo3_sort_rule_switch.gif" alt="演示 3：积木分类执行中规则实时切换" width="100%"/><br/>
      <strong>3. 积木分类规则切换</strong><br/>
      <sub>形状→颜色实时切换并回收错放积木，<code>6/6</code> 抓取（<code>30/30</code> 成功）。</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo3_sort_rule_switch.mp4">▶ 高清 MP4 (11.3 MB)</a>
    </td>
  </tr>
</table>

---

## 安装和开发

```bash
git clone https://github.com/latentstride/live-rua.git
cd live-rua
python -m pip install -e '.[dev,viz]'
ruff check src tests scripts
pytest
```

闭环运行依赖上游 Fast-RUA 的 `rua_harness`、LIBERO 环境和模型服务。先用 [单卡复现指南](docs/FINAL_RESULTS_REPORT.md#在自己的-a100-上重跑闭环) 准备服务，再按 [评测矩阵](configs/a100_paired_eval.json) 执行。离线报告和单测在 CPU 上可运行。

## 仓库结构

```text
live-rua/
├── src/liverua/
│   ├── benches/       # LIBERO 与 RoboDojo 评测
│   ├── eval/          # 评分、配对统计、出版图表与 RGB 回放
│   ├── tracking/      # RGB-D 追踪、漂移检测与末段伺服
│   └── real_robot/    # 硬件适配接口
├── configs/           # 配对矩阵、训练和推理配置
├── scripts/colab/     # 实验启动、服务预检和回合归档工具
├── notebooks/         # A100 配对评测入口
├── docs/              # 复现、实测报告和统计表
├── assets/
│   ├── upstream/     # 上游科研图与可编辑原图
│   ├── results/      # 单卡 A100 实测图
│   └── demos/        # LIBERO 分屏和上游真机回放
└── tests/             # CPU 回归测试
```

- [RGB-D 漂移检测](docs/PHASE2_TRACKING.md) · [末段视觉伺服](docs/PHASE3_FAST_LOOP.md) · [离线统计与出图](docs/PHASE4_REPORTING.md)
- [上游系统架构](docs/ARCHITECTURE.md) · [评测基准](docs/BENCHMARK.md) · [训练配方](docs/TRAINING.md) · [复现说明](docs/REPRODUCIBILITY.md) · [真机适配](docs/REAL_ROBOT_GUIDE.md)
- [贡献指南](CONTRIBUTING.md) · [安全策略](SECURITY.md) · [变更日志](CHANGELOG.md)

## 引用方式

如果 **LiveRUA** 对您的研究有所帮助，欢迎引用：

```bibtex
@misc{zhu2026liverua,
  title         = {LiveRUA: Towards Real-Time, Physically Interactive Robot-Use Agents},
  author        = {Zhu, Yixiang and Xu, Chenxi and Xu, Jiangtao and Hu, Yusong and Chen, Xinyu},
  year          = {2026},
  eprint        = {2612.34811},
  archivePrefix = {arXiv},
  primaryClass  = {cs.RO},
  url           = {https://arxiv.org/abs/2612.34811}
}
```

## 开源协议

本项目基于 [Apache 2.0 协议](LICENSE) 发布。
