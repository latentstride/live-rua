"""Create Phase 4 reports, figures and matched demos from local results."""

from __future__ import annotations

import argparse
from pathlib import Path
from tempfile import TemporaryDirectory

from liverua.eval import gif_render, plots, release, release_plots, report


def _hardware_directory(root: Path, supplied: Path | None) -> Path:
    if supplied is not None:
        return supplied
    names = ("memory_peaks.csv", "phase1b_measurements.json")
    candidates = [directory for directory in (root, *sorted(root.parent.glob("phase1-b-l4-*")))
                  if all((directory / name).is_file() for name in names)]
    candidates = list(dict.fromkeys(candidates))
    if len(candidates) != 1:
        raise ValueError("supply --phase1b for the directory containing memory_peaks.csv and phase1b_measurements.json")
    return candidates[0]


def _highlights(episodes, out, source, draws):
    lines = ["# Moving-target results", "", report.SOURCE_LABELS[source], ""]
    for speed in plots.SPEEDS:
        rows = [ep for ep in episodes if ep["scenario"] == "moving_target" and ep.get("speed_m_s") == speed]
        for baseline in ("clean_fixed", "phase2_detect"):
            arms = report.paired_arms(rows, (baseline, "phase3_full"))
            if not arms[0]:
                continue
            result = report.bootstrap_rates(arms, draws=draws)
            for metric, label in (("task_sr", "SR"), ("first_event_recall", "first-event recall")):
                arm = result["arms"][1][metric]
                comparison = result["deltas"][1][metric]
                if comparison["ci95"] is None:
                    continue
                low, high = comparison["ci95"]
                lines.append(f'- {speed:g} m/s · {label} {arm["value"]:.1%} '
                             f'({arm["numerator"]}/{arm["denominator"]}) · '
                             f'{comparison["delta"] * 100:+.1f} pp vs {baseline} '
                             f'(95% CI {low * 100:+.1f} to {high * 100:+.1f} pp, '
                             f'{len(arms[0])} episode pairs, {result["blocks"]} task–seed blocks).')
    if len(lines) == 4:
        lines.append("No eligible moving-target comparisons.")
    (out / "highlights.md").write_text("\n".join(lines) + "\n", encoding="utf-8")


def run(args):
    if args.out.exists() or args.out.is_symlink():
        raise ValueError("choose a new --out directory for the Phase 4 bundle")
    episodes, billing, directories, profile = report.load_report_inputs(
        args.root, score_paths=args.score, gate=args.gate)
    final_a100 = (args.source == "measured" and profile == "gate2" and billing.get("device_preset") == "a100_40g"
                  and (args.root / "run-receipt.json").is_file())
    evidence = release.build_evidence(args.root, episodes, directories) if final_a100 else None
    if evidence is not None:
        billing["observed_balance_delta_cu"] = evidence["receipt"]["observed_balance_delta_cu"]
    summary = report.build_report(episodes, source=args.source, billing=billing, profile=profile, draws=args.draws)
    if args.demo:
        demos = [tuple(gif_render.load_clip(path, source=args.source) for path in args.demo)]
    elif final_a100 and (args.root / "demos.json").is_file():
        demos = gif_render.archived_demo_pairs(args.root, directories)
    elif args.source == "measured":
        demos = gif_render.find_demo_pairs(directories)
    else:
        demos = []
    delay_source = "synthetic" if args.synthetic_latency else args.latency_source or args.source
    delay_rows = episodes
    if args.synthetic_latency or args.latency_input:
        delay_rows, delay_source = plots.latency_input(args.latency_input, args.synthetic_latency, delay_source)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(prefix=".phase4-", dir=args.out.parent) as temp:
        staging = Path(temp) / "bundle"
        if evidence is not None:
            summary["release_evidence"] = evidence
        if final_a100 and args.phase1b is None and not args.synthetic_latency and args.latency_input is None:
            figure_paths = [release_plots.success(episodes, staging), release_plots.detection(evidence, staging),
                            release_plots.memory(evidence, staging), release_plots.timing(evidence, staging)]
            summary["figures"] = {paths[0].stem: {"data_source": "measured"} for paths in figure_paths}
        else:
            hardware = _hardware_directory(args.root, args.phase1b)
            plots.fig_slow_drift_overview(episodes, staging, source=args.source, draws=args.draws)
            plots.fig_latency_ablation(delay_rows, staging, source=delay_source)
            plots.fig_vram_latency_profile(hardware, staging, source=args.hardware_source)
            summary["figures"] = {
                "fig_slow_drift_overview": {"data_source": args.source},
                "fig_latency_ablation": {"data_source": delay_source},
                "fig_vram_latency_profile": {"data_source": args.hardware_source},
            }
        gif_names = []
        for i, (left, right) in enumerate(demos):
            name = ("demo_pair.gif" if len(demos) == 1 else f"demo_pair_{i + 1:02d}.gif")
            if final_a100 and left.speed_m_s is not None:
                name = f"moving_{left.speed_m_s:g}_mps.gif"
            if name in gif_names:
                name = f"{Path(name).stem}_{i + 1:02d}.gif"
            gif_render.render_pair(left, right, staging / name, source=args.source,
                                   width=400 if final_a100 else 360, fps=5 if final_a100 else 8)
            gif_names.append(name)
        summary["demo"] = {"data_source": args.source, "files": gif_names,
                           "status": "rendered" if gif_names else "no archived paired RGB frames"}
        report.write_report(summary, staging)
        _highlights(episodes, staging, args.source, args.draws)
        if args.out.exists() or args.out.is_symlink():
            raise ValueError("the Phase 4 output directory already exists")
        staging.rename(args.out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    report.add_report_args(parser)
    parser.add_argument("--phase1b", type=Path, help="Hardware profile directory. Defaults to the only L4 sibling.")
    parser.add_argument("--hardware-source", choices=report.SOURCE_LABELS, default="measured")
    parser.add_argument("--demo", nargs=2, type=Path, metavar=("BASELINE", "CANDIDATE"),
                        help="Use this explicit aligned pair instead of autodetecting archived demo RGB frames")
    latency = parser.add_mutually_exclusive_group()
    latency.add_argument("--latency-input", type=Path, help="Explicit delay-sweep run root or JSON bundle")
    latency.add_argument("--synthetic-latency", action="store_true", help="Render the local synthetic tabletop sweep")
    parser.add_argument("--latency-source", choices=report.SOURCE_LABELS, help="Data source of --latency-input")
    args = parser.parse_args()
    if args.latency_source and not args.latency_input:
        parser.error("--latency-source requires --latency-input")
    try:
        run(args)
    except (ImportError, OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
