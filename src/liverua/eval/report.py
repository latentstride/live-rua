"""Build reproducible Phase 4 tables from scorer JSON and archived episode records."""

from __future__ import annotations

import argparse
import csv
import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

from liverua.eval.scorer import episode_directories, percentiles, rate, read_jsonl, score_episode

VARIANTS = ("clean_fixed", "phase2_detect", "phase3_full", "phase3_feedback_only",
            "phase3_lead_only", "oracle", "oracle_sem")
CONDITION = ("scenario", "speed_m_s", "cohort", "perception_backend")
RATES = ("first_event_recall", "clean_tick_fpr", "clean_episode_fpr", "task_sr")
BINARY = ("first_event_recall", "clean_episode_fpr", "task_sr")
QUANTILES = ("intervention_delay_s", "pregrasp_tcp_xy_m", "control_added_ms")
QUANTILE_ENDPOINTS = {"intervention_delay_s": (50, 90), "pregrasp_tcp_xy_m": (90,),
                      "control_added_ms": (50, 90, 95)}
SOURCE_LABELS = {"measured": "Measured rollout data", "synthetic": "Synthetic benchmark"}
BOOTSTRAP_SEED = 0
BOOTSTRAP_DRAWS = 10000


def read_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def number(value):
    return value if type(value) in (int, float) and math.isfinite(value) and value >= 0 else None


def variant_of(episode: dict) -> str | None:
    variant = episode.get("evaluation_variant")
    observer = episode.get("observer_mode")
    if variant in VARIANTS:
        return variant
    if observer in ("oracle", "oracle_sem"):
        return observer
    if variant in ("phase2", "phase3-off"):
        return "phase2_detect"
    if variant and variant.replace("-", "_") in VARIANTS:
        return variant.replace("-", "_")
    if variant not in (None, "phase1"):
        return None
    mode = episode.get("fast_loop_mode")
    if mode in ("full", "feedback_only", "lead_only"):
        return f"phase3_{mode}"
    if episode.get("tracker_mode") == "fuse":
        return "phase2_detect"
    if episode.get("polling_mode") == "clean_fixed" and observer in ("exec_aware", "decoupled_vcd"):
        return "clean_fixed"
    return None


def block_of(episode: dict) -> tuple:
    return episode["task"], episode["seed"]


def condition_of(episode: dict) -> tuple:
    return tuple(episode.get(field) for field in CONDITION)


def pair_key(episode: dict) -> tuple:
    return (*condition_of(episode), *block_of(episode))


def rate_counts(episode: dict) -> tuple:
    return (
        (int(episode["first_event_hit"]), int(episode["gt_events"] > 0)),
        (episode["false_stop_ticks"], episode["clean_ticks"]),
        (int(episode["false_stop_episode"]), int(episode["clean_episode"])),
        (int(episode["task_success"]), 1),
    )


def exact_mcnemar(candidate_only: int, baseline_only: int) -> float:
    """Two-sided exact binomial tail for the discordant pairs."""
    if any(type(count) is not int or count < 0 for count in (candidate_only, baseline_only)):
        raise ValueError("McNemar requires nonnegative integer discordances")
    n = candidate_only + baseline_only
    if not n:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(candidate_only, baseline_only) + 1))
    return min(1.0, tail / (2 ** (n - 1)))


def holm_bonferroni(p_values: list[float]) -> list[float]:
    if any(not 0 <= p <= 1 for p in p_values):
        raise ValueError("Holm requires p values in [0, 1]")
    adjusted = [0.0] * len(p_values)
    cumulative = 0.0
    for rank, index in enumerate(sorted(range(len(p_values)), key=p_values.__getitem__)):
        cumulative = min(1.0, max(cumulative, (len(p_values) - rank) * p_values[index]))
        adjusted[index] = cumulative
    return adjusted


def _proportions(counts: np.ndarray) -> np.ndarray:
    numerator, denominator = counts[..., 0], counts[..., 1]
    return np.divide(numerator, denominator, out=np.full(numerator.shape, np.nan), where=denominator > 0)


def _interval(values: np.ndarray) -> tuple[list[float] | None, int]:
    valid = values[np.isfinite(values)]
    return (np.percentile(valid, [2.5, 97.5]).tolist() if valid.size else None, int(valid.size))


def bootstrap_rates(arms: list[list[dict]], *, draws: int = BOOTSTRAP_DRAWS) -> dict:
    """Estimate arm rates and deltas vs arm zero on one aligned, block-resampled sample."""
    if type(draws) is not int or draws < 1 or not arms:
        raise ValueError("bootstrap requires at least one draw and one arm")
    keys = [pair_key(ep) for ep in arms[0]]
    if len(set(keys)) != len(keys) or any([pair_key(ep) for ep in arm] != keys for arm in arms[1:]):
        raise ValueError("bootstrap episodes must have unique, aligned condition/task/seed keys")
    # Aggregate counts inside a block before sampling. Scenarios and speeds from
    # the same task/seed always enter or leave a pooled draw together.
    blocks = sorted({block_of(ep) for ep in arms[0]})
    indices = {key: i for i, key in enumerate(blocks)}
    counts = np.zeros((len(blocks), len(arms), len(RATES), 2), dtype=np.int64)
    for i, arm in enumerate(arms):
        for ep in arm:
            counts[indices[block_of(ep)], i] += rate_counts(ep)
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    estimates = _proportions(counts.sum(axis=0))
    samples = np.full((draws, len(arms), len(RATES)), np.nan)
    if blocks:
        # Bound the intermediate memory independently of the run size.
        batch = max(1, min(512, 1000000 // (len(blocks) * len(arms) * len(RATES) * 2)))
        for start in range(0, draws, batch):
            stop = min(start + batch, draws)
            selection = rng.integers(len(blocks), size=(stop - start, len(blocks)))
            samples[start:stop] = _proportions(counts[selection].sum(axis=1))
    arm_results, deltas = [], []
    for i in range(len(arms)):
        arm, delta = {}, {}
        for j, metric in enumerate(RATES):
            ci, valid = _interval(samples[:, i, j])
            arm[metric] = {**rate(*map(int, counts[:, i, j].sum(axis=0))),
                           "ci95": ci, "bootstrap_valid_draws": valid}
            ci, valid = _interval(samples[:, i, j] - samples[:, 0, j])
            difference = estimates[i, j] - estimates[0, j]
            delta[metric] = {"delta": float(difference) if np.isfinite(difference) else None,
                             "ci95": ci, "bootstrap_valid_draws": valid}
        arm_results.append(arm)
        deltas.append(delta)
    return {"blocks": len(blocks), "arms": arm_results, "deltas": deltas}


def _pair_tests(baseline: list[dict], candidate: list[dict]) -> dict:
    tests = {}
    for metric in BINARY:
        j = RATES.index(metric)
        paired = [(block_of(a), rate_counts(a)[j][0], rate_counts(b)[j][0])
                  for a, b in zip(baseline, candidate) if rate_counts(a)[j][1] and rate_counts(b)[j][1]]
        # Exact McNemar needs independent pairs. Report it within condition
        # when pooled data contain multiple binary trials per task/seed.
        independent = len({block for block, _, _ in paired}) == len(paired)
        b_only = sum(bool(a and not b) for _, a, b in paired)
        c_only = sum(bool(b and not a) for _, a, b in paired)
        tests[metric] = {
            "eligible_pairs": len(paired), "candidate_only_positive": c_only, "baseline_only_positive": b_only,
            "p_value": exact_mcnemar(c_only, b_only) if paired and independent else None,
            "holm_p_value": None,
            "unavailable_reason": (None if paired and independent else
                                   "multiple trials per task/seed" if paired else "no jointly eligible pairs"),
        }
    return tests


def pregrasp_samples(episode: dict) -> list:
    # Prefer the common evaluation-only stream, with compatibility for Phase 3 telemetry.
    if "pregrasp_tcp_xy_m" in episode:
        return episode["pregrasp_tcp_xy_m"]
    return episode.get("fast_loop", {}).get("pregrasp_tcp_xy_m", [])


def _quantile_samples(ep, metric):
    if metric == "intervention_delay_s":
        delay = ep.get("intervention_delay_s")
        return [] if delay is None else [delay]
    if metric == "pregrasp_tcp_xy_m":
        return pregrasp_samples(ep)
    return ep.get("fast_loop", {}).get("added_ms", [])


def _weighted_quantiles(data, quantiles, weights):
    # A sampled block contributes all of its samples, repeated according to
    # the block multiplicity. Match NumPy's linear percentile with interpolation.
    values, block_indices = data
    cumulative = weights[:, block_indices].cumsum(axis=1)
    total = cumulative[:, -1]
    positions = np.maximum(0, total[:, None] - 1) * quantiles
    low, high = np.floor(positions), np.ceil(positions)
    left = (cumulative[:, None, :] > low[..., None]).argmax(axis=-1)
    right = (cumulative[:, None, :] > high[..., None]).argmax(axis=-1)
    result = values[left] + (values[right] - values[left]) * (positions - low)
    result[total == 0] = np.nan
    return result


def paired_quantiles(baseline: list[dict], candidate: list[dict], draws: int) -> dict:
    index = {block: i for i, block in enumerate(sorted({block_of(ep) for ep in baseline}))}
    result = {}
    for metric, endpoints in QUANTILE_ENDPOINTS.items():
        arms = []
        for episodes in (baseline, candidate):
            sample = sorted((value, index[block_of(ep)]) for ep in episodes for value in _quantile_samples(ep, metric))
            values = np.array([value for value, _ in sample], dtype=float)
            indices = np.array([i for _, i in sample], dtype=int)
            arms.append((values, indices))
        if all(len(values) for values, _ in arms):
            quantiles = np.array(endpoints) / 100
            sizes = [len(values) for values, _ in arms]
            batch = max(1, min(256, 500000 // (max(sizes) * len(endpoints))))
            rng = np.random.default_rng(BOOTSTRAP_SEED)
            samples = np.empty((draws, len(endpoints)))
            estimates = np.percentile(arms[1][0], endpoints) - np.percentile(arms[0][0], endpoints)
            for start in range(0, draws, batch):
                stop = min(start + batch, draws)
                selected = rng.integers(len(index), size=(stop - start, len(index)))
                weights = np.zeros_like(selected)
                np.add.at(weights, (np.arange(stop - start)[:, None], selected), 1)
                samples[start:stop] = (_weighted_quantiles(arms[1], quantiles, weights)
                                       - _weighted_quantiles(arms[0], quantiles, weights))
        else:
            sizes = [len(values) for values, _ in arms]
            estimates = [None] * len(endpoints)
            samples = np.empty((0, len(endpoints)))
        for j, quantile in enumerate(endpoints):
            interval, valid = _interval(samples[:, j])
            result[f"{metric}_p{quantile}"] = {
                "delta": float(estimates[j]) if estimates[j] is not None else None,
                "ci95": interval, "bootstrap_valid_draws": valid, "baseline_n": sizes[0], "candidate_n": sizes[1],
            }
    return result


def _group_summary(episodes: list[dict]) -> dict:
    counts = np.asarray([rate_counts(ep) for ep in episodes], dtype=int).reshape(-1, len(RATES), 2).sum(axis=0)
    peaks = [ep["peak_vram_mib"] for ep in episodes if ep.get("peak_vram_mib") is not None]
    control = [sample for ep in episodes for sample in ep.get("fast_loop", {}).get("added_ms", [])]
    return {
        "episodes": len(episodes),
        "blocks": len({block_of(ep) for ep in episodes}),
        **{metric: rate(*map(int, counts[j])) for j, metric in enumerate(RATES)},
        "intervention_delay_s": percentiles(ep.get("intervention_delay_s") for ep in episodes),
        "intervention_lead_s": percentiles(ep.get("intervention_lead_s") for ep in episodes),
        "pregrasp_tcp_xy_m": percentiles(sample for ep in episodes for sample in pregrasp_samples(ep)),
        "control_added_ms": {**percentiles(control), "p95": float(np.percentile(control, 95)) if control else None},
        "peak_vram_mib": {"n": len(peaks), "max": max(peaks, default=None)},
    }


def paired_arms(episodes: list[dict], variants: tuple[str, ...]) -> list[list[dict]]:
    indexes = [{pair_key(ep): ep for ep in episodes if variant_of(ep) == variant} for variant in variants]
    keys = sorted(set.intersection(*(set(index) for index in indexes)), key=repr)
    return [[index[key] for key in keys] for index in indexes]


def _compare(episodes: list[dict], reference: str, candidate: str, draws: int) -> dict:
    baseline, other = paired_arms(episodes, (reference, candidate))
    # Baseline-only conditions outside the candidate's registered experiment
    # are accounted for separately from missing counterpart episodes.
    conditions = {condition_of(ep) for ep in episodes if variant_of(ep) == candidate}
    baseline_in_scope = [ep for ep in episodes if variant_of(ep) == reference and condition_of(ep) in conditions]
    candidate_count = sum(variant_of(ep) == candidate for ep in episodes)
    boot = bootstrap_rates([baseline, other], draws=draws)
    return {
        "variant": candidate, "baseline": reference,
        "pairs": len(other), "blocks": boot["blocks"],
        "baseline_only": len(baseline_in_scope) - len(baseline),
        "candidate_only": candidate_count - len(other),
        "baseline_outside_candidate_conditions": sum(variant_of(ep) == reference for ep in episodes)
        - len(baseline_in_scope),
        "baseline_rates": boot["arms"][0], "candidate_rates": boot["arms"][1],
        "deltas": {**boot["deltas"][1], **paired_quantiles(baseline, other, draws)},
        "mcnemar": _pair_tests(baseline, other),
    }


def build_report(episodes: list[dict], *, source: str, draws: int = BOOTSTRAP_DRAWS, billing: dict | None = None,
                 profile: str = "all") -> dict:
    if source not in SOURCE_LABELS:
        raise ValueError("data source must be measured or synthetic")
    by_condition = defaultdict(list)
    seen = set()
    included = []
    excluded = 0
    for episode in episodes:
        variant = variant_of(episode)
        if variant is None:
            excluded += 1
            continue
        key = variant, pair_key(episode)
        if key in seen:
            raise ValueError(f"duplicate {variant} episode for the same condition/task/seed")
        seen.add(key)
        by_condition[condition_of(episode)].append(episode)
        included.append(episode)
    if not included:
        raise ValueError("no Phase 4 evaluation variants found")
    scopes = [(None, included), *sorted(by_condition.items(), key=lambda item: repr(item[0]))]
    groups, comparisons, family = [], [], []
    for condition, rows in scopes:
        fields = dict.fromkeys(CONDITION) if condition is None else dict(zip(CONDITION, condition))
        fields["scope"] = "overall" if condition is None else "condition"
        for variant in VARIANTS:
            arm = [ep for ep in rows if variant_of(ep) == variant]
            if arm or condition is None:
                groups.append({**fields, "variant": variant, **_group_summary(arm)})
            if variant == "clean_fixed" or not arm:
                continue
            references = ["clean_fixed"]
            if variant == "phase3_full":
                references.extend(reference for reference in ("phase2_detect", "phase3_feedback_only", "phase3_lead_only")
                                  if any(variant_of(ep) == reference for ep in rows))
            for reference in references:
                comparison = {**fields, **_compare(rows, reference, variant, draws)}
                comparisons.append(comparison)
                if condition is not None:
                    family.extend(test for test in comparison["mcnemar"].values() if test["p_value"] is not None)
    # Pooled estimates repeat the same trials. The inferential family is the
    # condition-level tests across variants, endpoints, speeds and cohorts.
    for row in comparisons:
        if row["scope"] == "overall":
            for test in row["mcnemar"].values():
                test["p_value"] = None
                test["unavailable_reason"] = "exact tests reported by condition"
    for test, adjusted in zip(family, holm_bonferroni([test["p_value"] for test in family])):
        test["holm_p_value"] = adjusted
    return {
        "schema_version": 1, "data_source": source, "profile": profile,
        "bootstrap": {"draws": draws, "seed": BOOTSTRAP_SEED, "confidence": 0.95, "block": ["task", "seed"]},
        "holm": {"family": "all eligible condition-level exact tests", "tests": len(family)},
        "excluded_other_variant_episodes": excluded, "billing": billing or {},
        "groups": groups, "comparisons": comparisons,
    }


def _billing(root: Path, manifest: dict) -> dict:
    billing = {"device_preset": manifest.get("config", {}).get("gpu_preset")}
    if (path := root / "cu-ledger.json").is_file():
        totals = defaultdict(lambda: {"leases": 0, "estimated_cu": 0.0, "open_reserved_cu": 0.0})
        for lease in read_json(path)["leases"]:
            gate = f"gate{int(lease['gate'])}"
            totals[gate]["leases"] += 1
            if (value := number(lease.get("estimated_cu"))) is not None:
                totals[gate]["estimated_cu"] += value
            elif (value := number(lease.get("reserved_cu"))) is not None:
                totals[gate]["open_reserved_cu"] += value
        billing["gates"] = dict(totals)
    if (path := root / "cu.json").is_file():
        balance = read_json(path)
        before, after = number(balance.get("before")), number(balance.get("after"))
        billing["observed_balance_delta_cu"] = before - after if before is not None and after is not None else None
    return billing


def _replan_latency(events: list[dict]) -> float | None:
    """First successful, untruncated planner request after the first host preemption."""
    after_stop = False
    for event in events:
        after_stop |= event.get("kind") == "preempted"
        if (after_stop and event.get("kind") == "request" and event.get("status") == 200
                and event.get("finish_reason") != "length"):
            return number(event.get("seconds"))
    return None


def load_report_inputs(root: Path, *, score_paths: tuple[Path, ...] = (),
                       gate: str = "auto") -> tuple[list[dict], dict, list[Path], str]:
    manifest_path = root / "manifest.json"
    manifest = read_json(manifest_path) if manifest_path.is_file() else {}
    entries = manifest.get("episodes", {})
    if gate == "auto":
        gate = "gate2" if any(entry["state"] == "complete" and entry.get("spec", {}).get("cohort") in ("seen", "heldout")
                              for entry in entries.values()) and manifest.get("config", {}).get("a100_plan") else "all"
        if gate == "all" and manifest.get("config", {}).get("a100_plan"):
            gate = "gate1"

    def selected(cohort):
        return gate == "all" or (gate == "gate1" and cohort == "smoke") or (gate == "gate2" and cohort in ("seen", "heldout"))

    if not score_paths:
        filenames = [f"{gate}-score.json"] if gate != "all" else ["gate1-score.json", "gate2-score.json", "score.json"]
        if gate == "all" and any((root / name).is_file() for name in filenames[:2]):
            filenames.pop()
        score_paths = tuple(root / name for name in filenames if (root / name).is_file())
    scores = {}
    for path in score_paths:
        for row in read_json(path)["episodes"]:
            name = row["episode"]
            if selected(row.get("cohort")) and (not entries or entries.get(name, {}).get("state") == "complete"):
                if name in scores and scores[name] != row:
                    raise ValueError(f"conflicting scorer records for {name}")
                scores[name] = row
    # A copied score bundle may intentionally omit raw episodes. A run root
    # with a manifest, on the other hand, should contain its complete records.
    directories = []
    if entries or (root / "rt_trace.jsonl").is_file() or any(root.rglob("rt_trace.jsonl")):
        directories = episode_directories([root])
        if entries:
            directories = [path for path in directories if selected(entries[path.name].get("spec", {}).get("cohort"))]
    for directory in directories:
        row = score_episode(directory)
        if not selected(row.get("cohort")):
            continue
        previous = scores.get(row["episode"])
        if previous is not None and (pair_key(previous), variant_of(previous)) != (pair_key(row), variant_of(row)):
            raise ValueError(f"scorer output and immutable records disagree for {row['episode']}")
        # Re-score available raw records so newer telemetry is always accounted for.
        row["planner_replan_s"] = _replan_latency(read_jsonl(directory / "events.jsonl"))
        scores[row["episode"]] = row
    for name, row in scores.items():
        entry = entries.get(name, {})
        gpu = entry.get("gpu", {})
        row["peak_vram_mib"] = number(gpu.get("device_mib", row.get("peak_vram_mib")))
    return list(scores.values()), _billing(root, manifest), directories, gate


def _flat_group(group: dict) -> dict:
    fields = ("scope", *CONDITION, "variant", "episodes", "blocks")
    row = {key: group[key] for key in fields}
    for metric in (*RATES, *QUANTILES, "intervention_lead_s", "peak_vram_mib"):
        row.update({f"{metric}_{key}": value for key, value in group[metric].items()})
    return row


def _fmt(value, digits=3):
    return f"{value:.{digits}f}" if value is not None else "N/A"


def _rate_cell(item):
    value = _fmt(100 * item["value"], 1) + "%" if item["value"] is not None else "N/A"
    return f'{item["numerator"]}/{item["denominator"]} ({value})'


def _quantile_cell(item, keys, scale=1):
    values = [_fmt(item[key] * scale if item[key] is not None else None) for key in keys]
    return f'{" / ".join(values)} (n={item["n"]})'


HEADINGS = ("Variant", "Condition", "Episodes", "Recall", "Clean-tick FPR", "Clean-episode FPR", "SR",
            "Intervention p50/p90 (s)", "Pre-close XY p90 (mm)", "Added control p50/p90/p95 (ms)", "Peak VRAM (MiB)")


def _condition_label(row):
    return "Overall" if row["scope"] == "overall" else " / ".join(
        str(row[key]) for key in CONDITION if row[key] not in ("", None))


def _table_row(group):
    peak = group["peak_vram_mib"]
    return [group["variant"], _condition_label(group), str(group["episodes"]), *(_rate_cell(group[key]) for key in RATES),
            _quantile_cell(group["intervention_delay_s"], ("p50", "p90")),
            _quantile_cell(group["pregrasp_tcp_xy_m"], ("p90",), 1000),
            _quantile_cell(group["control_added_ms"], ("p50", "p90", "p95")),
            f'{peak["max"] if peak["max"] is not None else "N/A"} (n={peak["n"]})']


def _billing_rows(billing):
    rows = [(gate, _fmt(row["estimated_cu"]), _fmt(row["open_reserved_cu"]), "N/A")
            for gate, row in sorted(billing.get("gates", {}).items())]
    if "observed_balance_delta_cu" in billing:
        rows.append(("Run", "N/A", "N/A", _fmt(billing["observed_balance_delta_cu"])))
    return rows or [("Run", "N/A", "N/A", "N/A")]


BILLING_HEADINGS = ("Scope", "Estimated CU", "Open reserved CU", "Observed balance delta (CU)")


def _md_table(headings, rows):
    def line(cells):
        return "| " + " | ".join(cell.replace("|", r"\|").replace("\n", " ") for cell in cells) + " |"

    return "\n".join([line(headings), line(["---"] * len(headings)), *(line(row) for row in rows)])


def _tex_table(headings, rows, alignment, environment="tabular"):
    replacements = dict(zip(r"\{}$&#_%^~", (r"\textbackslash{}", r"\{", r"\}", r"\$", r"\&", r"\#",
                                                 r"\_", r"\%", r"\textasciicircum{}", r"\textasciitilde{}")))

    def line(cells):
        escaped = ["".join(replacements.get(char, char) for char in cell) for cell in cells]
        return " & ".join(cell.replace(r"\_", r"\_\allowbreak{}") if len(cell) > 18 else cell
                          for cell in escaped) + r" \\"

    header = [r"\hline", line(headings), r"\hline"]
    if environment == "longtable":
        header.append(r"\endhead")
    return "\n".join([rf"\begin{{{environment}}}{{{alignment}}}", *header,
                      *(line(row) for row in rows), r"\hline", rf"\end{{{environment}}}"])


def _tex_widths(*widths):
    return "".join(r">{\raggedright\arraybackslash}p{" + f"{width:g}" + r"\linewidth}" for width in widths)


PAIR_HEADINGS = ("Condition", "Candidate / baseline", "Endpoint", "Pairs", "Eligible", "Delta (pp)",
                 "95% CI (pp)", "Exact p", "Holm p")


def _pair_table_rows(comparisons):
    for row in comparisons:
        for metric in RATES:
            delta = row["deltas"][metric]
            test = row["mcnemar"].get(metric, {})
            interval = delta["ci95"]
            yield [
                _condition_label(row), f"{row['variant']} / {row['baseline']}", metric,
                str(row["pairs"]), str(test.get("eligible_pairs", "N/A")),
                _fmt(delta["delta"] * 100 if delta["delta"] is not None else None, 2),
                " to ".join(_fmt(x * 100, 2) for x in interval) if interval is not None else "N/A",
                _fmt(test.get("p_value"), 4), _fmt(test.get("holm_p_value"), 4),
            ]


def write_report(report: dict, out: Path) -> None:
    out.mkdir(parents=True, exist_ok=True)
    (out / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    compare_index = defaultdict(list)
    for pair in report["comparisons"]:
        key = pair["scope"], *(pair[key] for key in CONDITION), pair["variant"]
        compare_index[key].append(pair)
    csv_rows = []
    for group in report["groups"]:
        key = group["scope"], *(group[key] for key in CONDITION), group["variant"]
        for pair in compare_index.get(key, [{}]):
            row = _flat_group(group)
            row["comparison_baseline"] = pair.get("baseline")
            for field in ("pairs", "blocks", "baseline_only", "candidate_only", "baseline_outside_candidate_conditions"):
                row[f"paired_{field}"] = pair.get(field)
            delta_endpoints = (*RATES, *(f"{metric}_p{q}" for metric, quants in QUANTILE_ENDPOINTS.items() for q in quants))
            for metric in delta_endpoints:
                delta = pair.get("deltas", {}).get(metric, {})
                low, high = delta.get("ci95") or (None, None)
                row.update({f"{metric}_delta": delta.get("delta"), f"{metric}_ci95_low": low,
                            f"{metric}_ci95_high": high, f"{metric}_valid_draws": delta.get("bootstrap_valid_draws")})
                if metric not in RATES:
                    row.update({f"{metric}_paired_{side}_n": delta.get(f"{side}_n") for side in ("baseline", "candidate")})
                if metric in BINARY:
                    test = pair.get("mcnemar", {}).get(metric, {})
                    row.update({f"{metric}_{field}": test.get(field) for field in
                                ("eligible_pairs", "candidate_only_positive", "baseline_only_positive",
                                 "p_value", "holm_p_value", "unavailable_reason")})
            csv_rows.append(row)
    billing_rows = _billing_rows(report["billing"])
    # Session CU includes setup and idle time. Do not divide it across variants.
    raw_gates = report["billing"].get("gates", {})
    csv_billing = [
        {"scope": gate, "estimated_cu": values["estimated_cu"], "open_reserved_cu": values["open_reserved_cu"]}
        for gate, values in sorted(raw_gates.items())
    ]
    if "observed_balance_delta_cu" in report["billing"]:
        csv_billing.append({"scope": "run", "observed_balance_delta_cu": report["billing"]["observed_balance_delta_cu"]})
    for row in csv_billing:
        row["record_type"] = "billing"
    for row in csv_rows:
        row["record_type"] = "metrics"
    fields = ["record_type", *[key for key in csv_rows[0] if key != "record_type"],
              "estimated_cu", "open_reserved_cu", "observed_balance_delta_cu"]
    with (out / "comparison.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows([*csv_rows, *csv_billing])

    label = SOURCE_LABELS[report["data_source"]]
    rows = [_table_row(group) for group in report["groups"]]
    pairs = list(_pair_table_rows(report["comparisons"]))
    paired_notes = ("Intervals resample task–seed blocks. Exact McNemar and Holm-adjusted p values are shown "
                    "for eligible condition-level binary endpoints. Backend and test eligibility details "
                    "are preserved in the CSV and JSON.")
    (out / "comparison.md").write_text(
        f"# Phase 4 comparison\n\n{label} · profile {report['profile']}\n\n"
        + _md_table(HEADINGS, rows) + "\n\n"
        + _md_table(BILLING_HEADINGS, billing_rows)
        + "\n\n## Paired comparisons\n\n" + paired_notes + "\n\n" + _md_table(PAIR_HEADINGS, pairs) + "\n",
        encoding="utf-8",
    )
    tex_headings = ("Variant", "Condition", "n", "Recall", "Tick FPR", "Episode FPR", "SR",
                    "Delay (s)", "XY p90 (mm)", "Control (ms)", "VRAM (MiB)")
    (out / "comparison.tex").write_text(
        f"% {label}; profile {report['profile']}. Requires array, longtable and pdflscape.\n"
        + "\\begin{landscape}\n\\footnotesize\n\\setlength{\\tabcolsep}{2pt}\n"
        + _tex_table(tex_headings, rows, _tex_widths(.13, .17, .03, .074, .074, .074, .074, .08, .07, .08, .058),
                     environment="longtable")
        + "\n\n" + _tex_table(BILLING_HEADINGS, billing_rows, "lrrr")
        + "\n\n% " + paired_notes + "\n"
        + _tex_table(PAIR_HEADINGS, pairs, _tex_widths(.21, .19, .14, .04, .055, .06, .105, .055, .055),
                     environment="longtable")
        + "\n\\end{landscape}\n", encoding="utf-8",
    )


def add_report_args(parser):
    parser.add_argument("root", type=Path, help="Run root, episode directory or directory containing score JSON")
    parser.add_argument("--score", type=Path, action="append", default=[], help="Additional or standalone scorer JSON")
    parser.add_argument("--gate", choices=("auto", "all", "gate1", "gate2"), default="auto")
    parser.add_argument("--source", choices=SOURCE_LABELS, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--draws", type=int, default=BOOTSTRAP_DRAWS)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    add_report_args(parser)
    args = parser.parse_args()
    try:
        episodes, billing, _, profile = load_report_inputs(args.root, score_paths=args.score, gate=args.gate)
        write_report(build_report(episodes, source=args.source, billing=billing, profile=profile, draws=args.draws),
                     args.out)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
