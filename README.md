<div align="center">

# LiveRUA · RGB-D Drift Tracking

Closed-loop LIBERO evaluation, drift detection, and execution diagnostics on one A100

**English** · [**简体中文**](README_zh.md)

[![arXiv](https://img.shields.io/badge/arXiv-2612.34811-b31b1b.svg)](https://arxiv.org/abs/2612.34811)
[![License: Apache-2.0](https://img.shields.io/badge/License-Apache_2.0-blue.svg)](LICENSE)
[![Project Page](https://img.shields.io/badge/Project%20Page-LiveRUA--Page-0f766e.svg)](https://boss-server-ops.github.io/LiveRUA-Page/)
[![Python 3.10+](https://img.shields.io/badge/Python-3.10%2B-3776ab.svg)](pyproject.toml)
[![CI](https://img.shields.io/github/actions/workflow/status/latentstride/live-rua/ci.yml?label=CI&logo=github)](.github/workflows/ci.yml)
[![Hugging Face Weights](https://img.shields.io/badge/HF-LoRA%20Checkpoint-ffcc00.svg?logo=huggingface)](https://huggingface.co/heart666888/LiveRUA-JoyAI-VL-8B-LoRA)
[![Demo Videos](https://img.shields.io/badge/Demos-Full%20HD%20MP4s%20%28v1.0--demos%29-2ea44f.svg)](https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos)
[![Code Style: Ruff](https://img.shields.io/badge/Code%20Style-Ruff-d7ff64.svg)](pyproject.toml)

[**Paper (arXiv)**](https://arxiv.org/abs/2612.34811) · [**Project Page**](https://boss-server-ops.github.io/LiveRUA-Page/) · [**Real-Robot Demos**](#demos) · [**Architecture**](docs/ARCHITECTURE.md) · [**Upstream Benchmarks**](docs/BENCHMARK.md) · [**A100 Report**](docs/FINAL_RESULTS_REPORT.md)

</div>

---

## A100 40GB release results

This repository derives from **LiveRUA** (arXiv:2612.34811, Apache-2.0). We thank the upstream authors for the planner/monitor architecture and interruptible execution framework. The A100 results below measure this fork's LIBERO evaluation and deployment. [Upstream repository](https://github.com/boss-server-ops/LiveRUA) · [Paper](https://arxiv.org/abs/2612.34811) · [License](LICENSE)

### System

```mermaid
flowchart LR
    S["LIBERO RGB-D and robot state"] --> M["BF16 Monitor"]
    S --> T["RGB-D drift tracker (20 Hz sim)"]
    M --> G["Event fusion and preemption"]
    T --> G
    G --> P["FP8 Marlin Planner / BF16 vision"]
    P --> A["Epoch-fenced robot actions"]
    T --> V["Terminal servo when eligible"]
    A --> V
    A --> S
    V --> S
```

A single A100 40GB ran the 9B Planner, merged BF16 8B Monitor and CUDA FP32 Grounding DINO Tiny + SAM 2.1 pipeline. Sampled whole-device peak was **37.03 / 40.00 GiB**. All **99** scored rollouts finished without an OOM or infrastructure timeout. The historical run used 47.96 CU; offline scoring and visualization used 0 CU.

### All 99 measured episodes

| Scope / condition | Clean fixed | Phase 2 detect | Phase 3 full | Feedback only | Lead only | Open loop |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Gate 1 static | 4/4 | — | — | — | — | 4/4 |
| Gate 1 sudden shift | 0/1 | — | — | — | — | — |
| Gate 1 moving 0.045 m/s | 1/1 | — | — | — | — | — |
| Gate 1 moving 0.08 m/s | 1/1 | — | — | — | — | — |
| **Gate 1 totals** | **6/7** | — | — | — | — | **4/4** |
| Gate 2 static | 3/4 | 3/4 | 4/4 | — | — | — |
| Gate 2 human distractor | 3/4 | 2/4 | 4/4 | — | — | — |
| Gate 2 sudden shift | 0/4 | 2/4 | 2/4 | — | — | — |
| Gate 2 moving 0.045 m/s | 0/4 | 1/4 | 0/4 | 0/4 | 0/4 | — |
| Gate 2 moving 0.08 m/s | 0/4 | 0/4 | 0/4 | 0/4 | 0/4 | — |
| Gate 2 goal switch (new goal) | 0/4 | 0/4 | 1/4 | — | — | — |
| **Gate 2 totals** | **6/24** | **8/24** | **11/24** | **0/8** | **0/8** | — |

Values are task successes over completed episodes. Gate 1 is smoke coverage (11/11) and its strict quality check flagged two false stops and a drift probe without a qualifying onset. Gate 2 includes 72 core episodes and 16 moving-target ablations (88/88). Phase 3 improved core task success by **+20.8 pp** over clean fixed (95% paired task–seed bootstrap CI **+4.2 to +41.7 pp**, four blocks). At 0.08 m/s, first-event recall moved from **0/4 to 4/4**, with **16/16** detections across tracker-enabled variants. Phase 3 still scored **0/4** at that speed, with zero terminal-servo samples in the trace. [Exact tests and paired estimates](docs/results/comparison.md) · [Final report](docs/FINAL_RESULTS_REPORT.md)

![Core task success in the six Gate 2 conditions](assets/results/fig_task_success.png)
![Clean-tick and clean-episode false stops alongside drift recall](assets/results/fig_recall_fpr.png)
![A100 per-process and whole-device memory](assets/results/fig_a100_memory.png)
![Measured onset delay and pre-close position error at 0.08 m/s](assets/results/fig_drift_diagnostics.png)

### Paired LIBERO RGB rollouts

Both pairs use held-out t8/s0, clean fixed on the left and Phase 3 full on the right. Each arm supplies 56 A100 RGB frames with simulator-time alignment. At 0.08 m/s the Phase 3 arm detects and preempts, then fails to complete the grasp.

| 0.045 m/s | 0.08 m/s |
| --- | --- |
| ![Baseline and Phase 3 full at 0.045 m/s](assets/demos/moving_0.045_mps.gif) | ![Baseline and Phase 3 full at 0.08 m/s](assets/demos/moving_0.08_mps.gif) |

### Reproduce the analysis or rerun on A100

```bash
python -m pip install -e '.[dev,viz]'
liverua-phase4 "$A100_ARCHIVE" --gate gate2 --source measured --out phase4-final-local
```

Point `A100_ARCHIVE` to the authorized raw export with the manifest, scores, episodes, RGB demos, memory samples and run receipt. The final report documents the A100 service layout, vision and cache fixes, paired matrix, and traced failure cases. [A100 rollout recipe](docs/FINAL_RESULTS_REPORT.md#在自己的-a100-上重跑闭环) · [Offline reporting](docs/PHASE4_REPORTING.md)

---

<a id="demos"></a>
## Upstream LiveRUA Real-Robot Demos (1× Real-Time)

All physical 6-DoF tabletop demonstrations below run **1× real-time** with **zero real-robot training frames**, using the exact LIBERO-trained `0.99%` Frozen-ViT LoRA monitor (`23.6 GB` BF16) + unmodified `Fast-RUA-27B-RL` (`31.1 GB` FP8) on dual 32 GB RTX 5090 GPUs.

<p align="center">
  <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/LiveRUA_overview_with_cover.mp4">
    <img src="assets/demos/overview_cover.jpg" alt="LiveRUA Full 3-Task Real-Robot Overview Reel (1x Real-Time)" width="82%"/>
  </a><br/>
  <strong><a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/LiveRUA_overview_with_cover.mp4">▶ Watch / Download Full 3-Task Overview Reel (1280×720 HD MP4, Audio, 30 MB)</a></strong><br/>
  <sub><em>Complete 1× real-time showcase covering Coffee Scooping, Tabletop Chess Rollback, and Block Sorting Rule Switch (<a href="https://github.com/boss-server-ops/LiveRUA/releases/tag/v1.0-demos">All HD MP4 Assets on Release v1.0-demos</a>).</em></sub>
</p>

<table>
  <tr>
    <td align="center" width="33%">
      <img src="assets/demos/demo1_coffee_scoop.gif" alt="Demo 1: Coffee Scooping Mid-Pour Redirect" width="100%"/><br/>
      <strong>1. Coffee Scooping</strong><br/>
      <sub>Triggers 0.2 s soft-settle in <code>229 ms</code> mid-pour with <strong>zero spilled beans</strong> &amp; <code>0/34</code> FPR (<code>30/30</code> trials).</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo1_coffee_scoop.mp4">▶ Full HD MP4 (8.1 MB)</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/demos/demo2_xiangqi_rollback.gif" alt="Demo 2: Tabletop Chess Live Voice Stop & Rollback" width="100%"/><br/>
      <strong>2. Tabletop Chess Rollback</strong><br/>
      <sub>Mid-carry voice stop triggers soft-settle hold, safe return &amp; capture (<code>30/30</code> no drop).</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo2_xiangqi_rollback.mp4">▶ Full HD MP4 + Audio (14.2 MB)</a>
    </td>
    <td align="center" width="33%">
      <img src="assets/demos/demo3_sort_rule_switch.gif" alt="Demo 3: Block Sorting Mid-Execution Rule Switch" width="100%"/><br/>
      <strong>3. Block Sorting Rule Switch</strong><br/>
      <sub>Live shape→color rule switch &amp; basket recovery, <code>6/6</code> grasps (<code>30/30</code> trials, <code>0/30</code> FP).</sub><br/>
      <a href="https://github.com/boss-server-ops/LiveRUA/releases/download/v1.0-demos/demo3_sort_rule_switch.mp4">▶ Full HD MP4 (11.3 MB)</a>
    </td>
  </tr>
</table>

---

## Install and test

```bash
git clone https://github.com/latentstride/live-rua.git
cd live-rua
python -m pip install -e '.[dev,viz]'
ruff check src tests scripts
pytest
```

Closed-loop runs use Fast-RUA’s upstream `rua_harness`, a LIBERO environment, and model services. Use the [single-A100 setup](docs/FINAL_RESULTS_REPORT.md#在自己的-a100-上重跑闭环) with the [paired evaluation plan](configs/a100_paired_eval.json). Offline reporting and the test suite run on CPU.

## Repository layout

```text
live-rua/
├── src/liverua/
│   ├── benches/       # LIBERO and RoboDojo evaluations
│   ├── eval/          # Scoring, paired statistics, figures, and RGB playback
│   ├── tracking/      # RGB-D tracking, drift detection, and terminal servo
│   └── real_robot/    # Hardware adaptation interfaces
├── configs/           # Evaluation plans, training, and inference
├── scripts/colab/     # Experiment launch, preflight, and episode archival
├── notebooks/         # A100 paired evaluation entry point
├── docs/              # Reproduction, measured results, and tables
├── assets/
│   ├── upstream/     # Upstream figures and editable diagrams
│   ├── results/      # Measured A100 figures
│   └── demos/        # Paired LIBERO clips and upstream hardware demonstrations
└── tests/             # CPU regression suite
```

- [RGB-D drift detection](docs/PHASE2_TRACKING.md) · [Terminal visual servo](docs/PHASE3_FAST_LOOP.md) · [Offline reporting and figures](docs/PHASE4_REPORTING.md)
- [Upstream architecture](docs/ARCHITECTURE.md) · [Benchmarks](docs/BENCHMARK.md) · [Training](docs/TRAINING.md) · [Reproducibility](docs/REPRODUCIBILITY.md) · [Real-robot adapters](docs/REAL_ROBOT_GUIDE.md)
- [Contributing](CONTRIBUTING.md) · [Security](SECURITY.md) · [Changelog](CHANGELOG.md)

## Citation

If you find **LiveRUA** useful in your research, please cite:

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

## License

Released under the [Apache 2.0 License](LICENSE).
