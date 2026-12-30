"""Publication figures for the measured A100 Gate 2 and its deployment audit."""

from __future__ import annotations

import numpy as np

from liverua.eval import plots
from liverua.eval.report import variant_of

INK = "#243D52"
PALETTE = ("#65798A", "#237C83", "#663F8E", "#C4773D")
LABELS = ("Clean fixed", "Phase 2 detect", "Phase 3 full", "Feedback only", "Lead only")
VARIANTS = (*plots.CORE, "phase3_feedback_only", "phase3_lead_only")
SCENARIOS = (
    ("Static", "static", None), ("Distractor", "human_distractor", None), ("Sudden shift", "sudden_shift", None),
    ("Drift\n0.045 m/s", "moving_target", 0.045), ("Drift\n0.08 m/s", "moving_target", 0.08),
    ("Goal switch", "goal_switch", None),
)


def _rate_text(item):
    return f"{item['numerator']}/{item['denominator']}"


def success(episodes, out):
    mpl, fig = plots._canvas(3.1)
    with mpl.rc_context(plots.STYLE):
        ax = fig.subplots()
        labels = ["Overall", *(label for label, _, _ in SCENARIOS)]
        x = np.arange(len(labels))
        for i, (variant, color) in enumerate(zip(plots.CORE, PALETTE)):
            arm = [ep for ep in episodes if variant_of(ep) == variant]
            cells = [arm, *[[ep for ep in arm if (ep["scenario"], ep["speed_m_s"]) == (scenario, speed)]
                            for _, scenario, speed in SCENARIOS]]
            counts = [sum(ep["task_success"] for ep in cell) for cell in cells]
            bars = ax.bar(x + .24 * (i - 1), [n / len(cell) * 100 for n, cell in zip(counts, cells)],
                          width=.21, color=color, label=LABELS[i])
            ax.bar_label(bars, [f"{n}/{len(cell)}" for n, cell in zip(counts, cells)], padding=3, fontsize=7)
        ax.set(xticks=x, xticklabels=labels, ylabel="Task success (%)", ylim=(0, 116), yticks=range(0, 101, 25))
        ax.yaxis.grid(True, lw=.4, alpha=.3)
        ax.set_axisbelow(True)
        ax.legend(loc="upper center", bbox_to_anchor=(.5, 1.13), ncol=3)
        plots._heading(fig, "Task success by scenario", "A100 Gate 2 · 72 core episodes · 24 per method")
        return plots._save(fig, out, "fig_task_success")


def detection(evidence, out):
    mpl, fig = plots._canvas(2.9)
    with mpl.rc_context(plots.STYLE):
        tick, ep, recall = fig.subplots(ncols=3)
        specs = ((tick, "Clean-tick FPR", "clean_tick_fpr", 7),
                 (ep, "Clean-episode FPR", "clean_episode_fpr", 68),
                 (recall, "First-event recall at 0.08 m/s", None, 124))
        for ax, title, metric, limit in specs:
            for i, variant in enumerate(plots.CORE):
                if metric:
                    value = evidence["core_arms"][variant][metric]
                else:
                    rows = [row for row in evidence["moving_target"]
                            if row["variant"] == variant and row["speed_m_s"] == 0.08 and row["has_onset"]]
                    hits = sum(row["first_event_hit"] for row in rows)
                    value = {"numerator": hits, "denominator": len(rows),
                             "value": hits / len(rows) if rows else None}
                if value["value"] is not None:
                    percent = value["value"] * 100
                    ax.barh(i, percent, color=PALETTE[i], height=.44)
                    ax.text(percent + limit * .025, i, _rate_text(value), color=INK, va="center", fontsize=7.5)
            ax.set(title=title, xlabel="Percent", xlim=(0, limit),
                   yticks=range(3), yticklabels=LABELS[:3] if ax is tick else [""] * 3, ylim=(2.65, -.65))
            ax.xaxis.grid(True, lw=.4, alpha=.3)
            ax.set_axisbelow(True)
        plots._heading(fig, "Drift detection and false stops", "A100 Gate 2 · FPR uses all six core conditions")
        return plots._save(fig, out, "fig_recall_fpr")


def memory(evidence, out):
    mpl, fig = plots._canvas(3.3)
    with mpl.rc_context(plots.STYLE):
        roles, device = fig.subplots(ncols=2, gridspec_kw={"width_ratios": (1.05, 1.1)})
        gpu = evidence["gpu"]
        order = ("planner", "monitor", "perception", "device")
        for i, (field, label, color) in enumerate((("joint_probe_mib", "Joint probe", PALETTE[1]),
                                                   ("rollout_peak_mib", "Rollout peak", PALETTE[2]))):
            y = np.arange(len(order)) + .29 * (i - .5)
            bars = roles.barh(y, [gpu[field][role] / 1024 for role in order], height=.26, label=label, color=color)
            roles.bar_label(bars, fmt="%.2f", fontsize=7, padding=2)
        capacity = gpu["capacity_mib"] / 1024
        roles.set(yticks=range(4), yticklabels=["Planner", "Monitor", "Perception", "Device"],
                  ylim=(3.7, -.8), xlim=(0, 46), xlabel="Sampled peak (GiB)", title="Per-process and device maxima")
        roles.axvline(capacity, lw=.8, ls=":", color=INK)
        roles.legend(loc="upper left", bbox_to_anchor=(0, 0.99), ncol=2)
        colors = (PALETTE[0], PALETTE[2])
        bins = np.arange(35, 40.25, .25)
        for (gate, samples), color in zip(evidence["episode_device_mib"].items(), colors):
            device.hist(np.asarray(samples) / 1024, bins=bins, histtype="step", linewidth=1.6,
                        label=f"{gate.title()} ({len(samples)})", color=color)
        device.axvline(capacity, lw=.8, ls=":", color=INK, label="40 GiB capacity")
        device.set(xlim=(35, 40.5), xlabel="Device peak per episode (GiB)", ylabel="Episode count",
                   title="Manifest device memory")
        device.legend(loc="upper right")
        plots._heading(fig, "Three services on one A100 40GB", "Independent maxima from memory_peaks.csv; manifest covers all 99 episodes")
        return plots._save(fig, out, "fig_a100_memory")


def timing(evidence, out):
    mpl, fig = plots._canvas(3.4)
    with mpl.rc_context(plots.STYLE):
        delay, error = fig.subplots(ncols=2, gridspec_kw={"width_ratios": (1.05, 1.1)})
        speed = .08
        for i, variant in enumerate(VARIANTS[1:]):
            rows = [row for row in evidence["moving_target"] if row["variant"] == variant and row["speed_m_s"] == speed]
            offsets = np.linspace(-.07, .07, len(rows))
            for row, jitter in zip(rows, offsets):
                for field, marker, color, shift in (("tracker_lead_signed_s", "o", PALETTE[1], -.14),
                                                     ("intervention_signed_s", "^", PALETTE[2], .14)):
                    if row[field] is not None:
                        delay.scatter(row[field] * 1000, i + shift + jitter, s=16, marker=marker, color=color)
            samples = [max(row["preclose_tcp_xy_m"]) * 1000 for row in rows if row["preclose_tcp_xy_m"]]
            error.scatter(samples, i + np.linspace(-.11, .11, len(samples)), s=19, color=PALETTE[3], alpha=.85)
            error.text(224, i, f"{len(samples)}/{len(rows)}", va="center", fontsize=7)
        delay.scatter([], [], marker="o", color=PALETTE[1], s=16, label="Tracker detect")
        delay.scatter([], [], marker="^", color=PALETTE[2], s=16, label="Host intervention")
        delay.axvline(0, lw=.8, ls=":", color=INK)
        delay.set(xlim=(-100, 380), xlabel="Time relative to 40 mm onset (ms)", title="Signed simulator delay",
                  yticks=range(4), yticklabels=LABELS[1:], ylim=(3.5, -.5))
        delay.legend(loc="upper center", bbox_to_anchor=(.5, -.2), ncol=2)
        error.set(title="Largest pre-close TCP error per episode", xlabel="XY error within 100 ms of close (mm)",
                  xlim=(0, 259), yticks=range(4), yticklabels=[""] * 4, ylim=(3.5, -.5))
        error.text(224, -.36, "n/4", fontsize=7, color=INK)
        plots._heading(fig, "Performance at 0.08 m/s", "16 tracker episodes · 16 detections · 0 task successes")
        return plots._save(fig, out, "fig_drift_diagnostics")
