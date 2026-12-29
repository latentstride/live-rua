"""Render headless, publication-sized Phase 4 PNG and vector PDF figures."""

from __future__ import annotations

import argparse
import csv
from collections import defaultdict
from pathlib import Path
from textwrap import wrap

import numpy as np

from liverua.eval.report import (
    BOOTSTRAP_DRAWS,
    SOURCE_LABELS,
    bootstrap_rates,
    load_report_inputs,
    number,
    paired_arms,
    pregrasp_samples,
    read_json,
    variant_of,
)

COLORS = ("#2166AC", "#F1A340", "#1B7837", "#762A83")
CORE = ("clean_fixed", "phase2_detect", "phase3_full")
CORE_LABELS = ("Clean fixed", "Phase 2 detect", "Phase 3 full")
SPEEDS = (0.045, 0.08)
MODES = ("off", "feedback_only", "lead_only", "full")
MODE_LABELS = ("Off", "Feedback only", "Lead only", "Full")
WIDTH = 183 / 25.4
STYLE = {
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "Liberation Sans", "DejaVu Sans"],
    "axes.unicode_minus": False, "font.size": 8, "axes.titlesize": 8, "axes.labelsize": 8,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "legend.fontsize": 8, "figure.titlesize": 12,
    "axes.spines.top": False, "axes.spines.right": False, "axes.linewidth": 0.6,
    "xtick.direction": "out", "ytick.direction": "out", "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "legend.frameon": False, "pdf.fonttype": 42, "savefig.dpi": 300,
}


def _canvas(height):
    try:
        import matplotlib as mpl
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        from matplotlib.figure import Figure
    except ImportError as exc:
        raise ValueError("Install the viz extra with pip install 'liverua[viz]'") from exc
    # FigureCanvasAgg keeps rendering headless without altering the caller's backend.
    figure = Figure(figsize=(WIDTH, height), layout="constrained")
    FigureCanvasAgg(figure)
    return mpl, figure


def _save(figure, out: Path, name: str) -> tuple[Path, Path]:
    out.mkdir(parents=True, exist_ok=True)
    png, pdf = (out / f"{name}.{extension}" for extension in ("png", "pdf"))
    figure.savefig(png, dpi=300)
    figure.savefig(pdf, metadata={"CreationDate": None})
    return png, pdf


def _heading(figure, name, subtitle):
    figure.suptitle(f"{name}\n{subtitle}", fontweight="bold", linespacing=1.6)


def _style_table(table):
    table.auto_set_font_size(False)
    table.set_fontsize(7.5)
    for (row, _), cell in table.get_celld().items():
        cell.set_edgecolor("white")
        cell.set_facecolor("#E8EDF3" if row == 0 else "#F4F6F8")


def _paired(episodes, scenario, speed, draws):
    rows = [ep for ep in episodes if ep["scenario"] == scenario and ep.get("speed_m_s") == speed]
    available = tuple(variant for variant in CORE if any(variant_of(ep) == variant for ep in rows))
    arms = paired_arms(rows, available) if "clean_fixed" in available and len(available) > 1 else []
    if not arms or not arms[0]:
        return {}
    return dict(zip(available, bootstrap_rates(arms, draws=draws)["arms"]))


def fig_slow_drift_overview(episodes: list[dict], out: Path, *, source: str,
                            draws: int = BOOTSTRAP_DRAWS) -> tuple[Path, Path]:
    mpl, figure = _canvas(4.8)
    from matplotlib.patches import Patch
    from matplotlib.ticker import PercentFormatter

    moving = [_paired(episodes, "moving_target", speed, draws) for speed in SPEEDS]
    negative = [_paired(episodes, scenario, None, draws) for scenario in ("static", "human_distractor")]
    with mpl.rc_context(STYLE):
        grid = figure.add_gridspec(3, 2, height_ratios=(0.18, 2.1, 1.05))
        legend_ax = figure.add_subplot(grid[0, :])
        legend_ax.axis("off")
        legend_ax.legend(handles=[Patch(fc=c, label=label) for c, label in zip(COLORS, CORE_LABELS)],
                         ncol=3, loc="center")
        for j, (metric, title) in enumerate((("first_event_recall", "a   First-event recall"), ("task_sr", "b   Task success"))):
            ax = figure.add_subplot(grid[1, j])
            ax.set_title(title, loc="left", fontweight="bold")
            ax.set_ylim(0, 1.14)
            ax.set_yticks(np.linspace(0, 1, 5), labels=[f"{p}%" for p in (0, 25, 50, 75, 100)])
            ax.yaxis.set_major_formatter(PercentFormatter(1, decimals=0))
            ax.set_xticks(range(len(SPEEDS)), [f"{speed:g}" for speed in SPEEDS])
            ax.set_xlim(-0.55, 1.55)
            ax.set_xlabel("Target speed (m/s)")
            ax.grid(axis="y", color="#E9EBEE", linewidth=.55)
            ax.set_axisbelow(True)
            for i, rates in enumerate(moving):
                for k, (variant, color) in enumerate(zip(CORE, COLORS)):
                    x = i + (k - 1) * .22
                    item = rates.get(variant, {}).get(metric)
                    if not item or item["value"] is None:
                        ax.text(x, .045, "NA", va="bottom", ha="center", color="#6A7280", fontsize=6)
                        continue
                    value = item["value"]
                    ax.bar(x, value, width=.188, color=color)
                    low, high = item["ci95"] or (value, value)
                    ax.vlines(x, low, high, colors="#20252B", linewidth=.85)
                    ax.hlines([low, high], x - .034, x + .034, colors="#20252B", linewidth=.85)
                    ax.text(x, max(high, value) + .026, f'n={item["denominator"]}', ha="center", fontsize=6)
        ax = figure.add_subplot(grid[2, :])
        ax.axis("off")
        ax.set_title("c   False-stop guardrails on matched negative cases", loc="left", fontweight="bold")
        ax.text(0, .81, "Acceptance limits: clean ticks ≤0.5% · clean episodes ≤2.5%",
                transform=ax.transAxes, color="#435263")
        cells = []
        for label, rates in zip(("Static", "Human distractor"), negative):
            row = [label]
            for variant in CORE:
                entries = rates.get(variant)
                if entries:
                    row.append(" / ".join(f'{entries[key]["value"]:.2%}' if entries[key]["value"] is not None else "NA"
                                          for key in ("clean_tick_fpr", "clean_episode_fpr")))
                else:
                    row.append("NA")
            cells.append(row)
        table = ax.table(cellText=cells, colLabels=["Scenario (tick / episode)", *CORE_LABELS],
                         bbox=(0, .03, 1, .67), cellLoc="center", colWidths=[.31, .23, .23, .23])
        _style_table(table)
        _heading(figure, "Slow target drift", f"{SOURCE_LABELS[source]}  |  95% paired task–seed bootstrap")
        return _save(figure, out, "fig_slow_drift_overview")


def _latency_mode(row):
    mode = row.get("fast_loop_mode")
    if mode in MODES:
        return mode
    return {
        "phase2_detect": "off", "phase3_feedback_only": "feedback_only",
        "phase3_lead_only": "lead_only", "phase3_full": "full",
    }.get(variant_of(row))


def fig_latency_ablation(rows: list[dict], out: Path, *, source: str) -> tuple[Path, Path]:
    samples = defaultdict(list)
    observed = False
    controlled = False
    for row in rows:
        if row.get("scenario", "moving_target") != "moving_target":
            continue
        mode = _latency_mode(row)
        if mode is None:
            continue
        delay = number(row.get("planner_delay_s"))
        errors = [error for error in pregrasp_samples(row) if number(error) is not None]
        if delay in (1, 2, 3):
            controlled |= bool(errors)
        elif delay is None and (latency := number(row.get("planner_replan_s"))) is not None and .5 <= latency < 3.5:
            delay = int(latency + .5)
            observed |= bool(errors)
        else:
            continue
        samples[mode, delay].extend(errors)
    if observed and controlled:
        raise ValueError("render imposed delays and observed request bins in separate Fig. 2 exports")
    if source == "synthetic" and observed:
        raise ValueError("synthetic Fig. 2 requires imposed planner delays")
    mpl, figure = _canvas(4.35)
    from matplotlib.lines import Line2D

    values = {mode: [float(np.percentile(samples[mode, delay], 90)) * 1000 if samples[mode, delay] else np.nan
                     for delay in (1, 2, 3)] for mode in MODES}
    markers = ("o", "s", "D", "^")
    with mpl.rc_context(STYLE):
        grid = figure.add_gridspec(3, 2, height_ratios=(.2, 2, .85))
        legend_ax = figure.add_subplot(grid[0, :])
        legend_ax.axis("off")
        legend = [Line2D([], [], color=color, marker=marker, label=label)
                  for color, marker, label in zip(COLORS, markers, MODE_LABELS)]
        legend.append(Line2D([], [], color="#6A7280", ls="--", label="25 mm target"))
        legend_ax.legend(handles=legend, loc="center", ncol=5)
        panels = (
            ("a   All modes", MODES),
            ("b   Fast-loop modes", MODES[1:]),
        )
        for j, (title, modes) in enumerate(panels):
            ax = figure.add_subplot(grid[1, j])
            ax.set_title(title, loc="left", fontweight="bold")
            for mode, color, marker in zip(MODES, COLORS, markers):
                if mode in modes:
                    ax.plot((1, 2, 3), values[mode], color=color, marker=marker, lw=1.4)
            ax.axhline(25, ls="--", color="#6A7280", lw=.8)
            ax.set_xlim(.8, 3.2)
            ax.set_ylim(bottom=0)
            ax.set_xticks((1, 2, 3))
            ax.set_xlabel("Planner latency bin center (s)" if observed else "Planner delay (s)")
            ax.set_ylabel("TCP XY error, p90 (mm)")
            ax.grid(axis="y", color="#E9EBEE", linewidth=.55)
            ax.set_axisbelow(True)
            if not any(np.isfinite(values[mode]).any() for mode in modes):
                ax.text(.5, .56, "No eligible samples", ha="center", transform=ax.transAxes, color="#435263")
        ax = figure.add_subplot(grid[2, :])
        ax.axis("off")
        rows = [[label, *(str(len(samples[mode, delay])) for delay in (1, 2, 3))]
                for mode, label in zip(MODES, MODE_LABELS)]
        table = ax.table(cellText=rows, colLabels=("Pre-close samples", "1 s", "2 s", "3 s"),
                         bbox=(0, 0, 1, .94), cellLoc="center", colWidths=[.31, .23, .23, .23])
        _style_table(table)
        basis = ("Observed request duration · 1 s bins" if observed else
                 "Imposed planner delay" if controlled else "No latency samples")
        _heading(figure, "Planner delay and fast-loop ablations", f"{SOURCE_LABELS[source]}  |  {basis}")
        return _save(figure, out, "fig_latency_ablation")


def _hardware_inputs(directory: Path):
    memory = {}
    with (directory / "memory_peaks.csv").open(encoding="utf-8", newline="") as stream:
        for row in csv.DictReader(stream):
            if row["role"] not in ("device_total", "planner", "monitor", "perception"):
                continue
            mib = float(row["peak_mib"])
            if number(mib) is None:
                raise ValueError("invalid peak memory in Phase 1-B CSV")
            peaks = memory.setdefault(row["attempt"], {})
            peaks[row["role"]] = max(mib, peaks.get(row["role"], 0))
    data = read_json(directory / "phase1b_measurements.json")
    latency = []
    for attempt in data["attempts"]:
        name = attempt["name"]
        probe = attempt.get("planner_probe") or {}
        if (ms := number(probe.get("latency_ms"))) is not None:
            latency.append((f"{name}\nPlanner probe", ms, None, None))
        monitor = attempt.get("monitor_latency") or {}
        if (ms := number(monitor.get("p50_ms"))) is not None:
            latency.append((f"{name}\nMonitor", ms, number(monitor.get("p90_ms")), monitor.get("samples")))
    for episode in data.get("episodes", []):
        planner = episode.get("planner_request_latency") or {}
        if (ms := number(planner.get("p50_ms"))) is not None:
            latency.append((f'{episode["episode"]}\nPlanner requests', ms, number(planner.get("p90_ms")),
                            planner.get("samples")))
    if not memory or not latency:
        raise ValueError("Phase 1-B inputs must contain both memory measurements and timed requests")
    return memory, latency, data.get("gates", {}).get("gpu_is_l4") is True


def fig_vram_latency_profile(directory: Path, out: Path, *, source: str) -> tuple[Path, Path]:
    memory, latency, is_l4 = _hardware_inputs(directory)
    mpl, figure = _canvas(6.75)
    with mpl.rc_context(STYLE):
        mem_ax, lat_ax = figure.subplots(2, height_ratios=(2.7, 1.38))
        names = list(memory)
        y = np.arange(len(names))
        for role, color, marker, label in zip(("device_total", "planner", "monitor", "perception"),
                                              ("#C8D4E1", *COLORS), ("o", "D", "s", "^"),
                                              ("Device total", "Planner", "Monitor", "Perception")):
            x = [memory[name].get(role, np.nan) / 1024 for name in names]
            if role == "device_total":
                mem_ax.barh(y, x, height=.63, color=color, label=label)
                for ypos, peak in zip(y, x):
                    if np.isfinite(peak):
                        mem_ax.text(peak + .25, ypos, f"{peak:.1f}", va="center", fontsize=6, color="#435263")
            elif np.isfinite(x).any():
                mem_ax.scatter(x, y, marker=marker, s=12, color=color, label=label, zorder=3)
        mem_ax.set_yticks(y, names)
        mem_ax.invert_yaxis()
        mem_ax.set_xlim(right=max(mem_ax.get_xlim()[1], max(item.get("device_total", 0) for item in memory.values()) / 1024 + 2))
        mem_ax.set_xlabel("Peak GPU memory (GiB)")
        mem_ax.set_title("a   Serving memory by attempt", loc="left", fontweight="bold")
        mem_ax.legend(ncol=4, loc="lower left", bbox_to_anchor=(0, 1.07))
        for index, (_, p50, p90, n) in enumerate(latency):
            if p90 is not None:
                lat_ax.hlines(index, p50 / 1000, p90 / 1000, color=COLORS[0], lw=1.15)
                lat_ax.scatter(p90 / 1000, index, s=20, facecolor="white", edgecolor=COLORS[0], zorder=3)
            lat_ax.scatter(p50 / 1000, index, s=17, color=COLORS[0], zorder=3)
            end = (p90 if p90 is not None else p50) / 1000
            lat_ax.text(end + .25, index, f"n={n}" if n is not None else "single probe", va="center", fontsize=6)
        lat_ax.set_yticks(range(len(latency)), ["\n".join(wrap(name, 44, replace_whitespace=False))
                                               for name, *_ in latency])
        lat_ax.invert_yaxis()
        lat_ax.set_xlim(0, max((p90 if p90 is not None else p50) / 1000 for _, p50, p90, _ in latency) * 1.17 + 1)
        lat_ax.set_xlabel("Request latency (s)")
        lat_ax.set_title("b   Inference latency · median to p90, or single probe", loc="left", fontweight="bold")
        for ax in (mem_ax, lat_ax):
            ax.grid(axis="x", color="#E9EBEE", linewidth=.55)
            ax.set_axisbelow(True)
            ax.tick_params(axis="y", length=0)
        label = "Measured Phase 1-B · NVIDIA L4" if source == "measured" and is_l4 else SOURCE_LABELS[source]
        _heading(figure, "Serving memory and inference latency", label)
        return _save(figure, out, "fig_vram_latency_profile")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="figure", required=True)
    for name in ("slow-drift", "latency", "hardware"):
        plot = subparsers.add_parser(name)
        plot.add_argument("--source", choices=SOURCE_LABELS, required=True)
        plot.add_argument("--out", type=Path, required=True)
        if name != "latency":
            plot.add_argument("input", type=Path)
    latency = subparsers.choices["latency"].add_mutually_exclusive_group(required=True)
    latency.add_argument("--input", type=Path, help="Run root or explicit JSON delay-sweep bundle")
    latency.add_argument("--tabletop", action="store_true", help="Run the synthetic CPU tabletop sweep")
    args = parser.parse_args()
    try:
        if args.figure == "hardware":
            fig_vram_latency_profile(args.input, args.out, source=args.source)
        elif args.figure == "slow-drift":
            rows, _, _, _ = load_report_inputs(args.input)
            fig_slow_drift_overview(rows, args.out, source=args.source)
        else:
            rows, source = latency_input(args.input, args.tabletop, args.source)
            fig_latency_ablation(rows, args.out, source=source)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


def latency_input(path: Path | None, tabletop: bool, source: str) -> tuple[list[dict], str]:
    if tabletop:
        if source != "synthetic":
            raise ValueError("the tabletop sweep requires --source synthetic")
        from liverua.eval.tabletop import synthetic_latency_samples

        return synthetic_latency_samples(), source
    if path.is_file():
        bundle = read_json(path)
        if bundle["data_source"] != source:
            raise ValueError("latency bundle and requested data source disagree")
        return bundle["episodes"], source
    rows, _, _, _ = load_report_inputs(path)
    return rows, source


if __name__ == "__main__":
    main()
