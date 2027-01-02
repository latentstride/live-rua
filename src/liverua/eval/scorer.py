"""Score immutable Harness events, runtime traces and simulator verdicts."""

from __future__ import annotations

import argparse
import json
import math
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Iterable

import numpy as np

REASONS = {
    "object_moved": "object_moved",
    "vcd_visual_change": "object_moved",
    "human_redirect": "human_redirect",
    "vcd_human_redirect": "human_redirect",
    "goal_switch": "human_redirect",
}
WINDOW_S = 0.75


@dataclass(frozen=True)
class Onset:
    step: int
    first_step: int
    reason: str
    monotonic_s: float
    primitive_id: int | None = None
    target: str | None = None

    def in_window(self, row: dict, dt: float) -> bool:
        step = row["sim_step"]
        if step < self.first_step or (step - self.step) * dt > WINDOW_S + 1e-9:
            return False
        # An early detection must belong to the sustained displacement and primitive.
        if step < self.step:
            return row.get("primitive_id") == self.primitive_id
        return True

    def accepts(self, row: dict, dt: float) -> bool:
        return (
            self.in_window(row, dt)
            and REASONS.get(str(row.get("reason", "")).strip().lower()) == self.reason
            and (self.target is None or row.get("target") == self.target)
        )


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as stream:
        return [json.loads(line) for line in stream if line.strip()]


def range_trace(rows: list[dict]) -> tuple[dict, dict]:
    if (len(rows) < 2 or rows[0].get("kind") != "episode_start"
            or rows[0].get("schema_version") != 1 or rows[-1].get("kind") != "episode_end"):
        raise ValueError("expected a complete version-1 evaluation trace")
    if any(type(row["sim_step"]) is not int or row["sim_step"] < 0 or not math.isfinite(row["monotonic_s"])
           for row in rows):
        raise ValueError("invalid simulation or monotonic timestamp")
    for before, after in zip(rows, rows[1:]):
        if before["sim_step"] > after["sim_step"] or before["monotonic_s"] > after["monotonic_s"]:
            raise ValueError("evaluation trace is out of order")
    return rows[0], rows[-1]


def episode_onsets(rows: list[dict], scenario: str, aliases: dict[str, str]) -> tuple[list[Onset], bool]:
    onsets = []
    covered = False
    early = None
    primitive = None
    found = False
    for row in rows:
        if scenario == "moving_target" and row["kind"] == "moving_sample":
            if row["primitive_id"] != primitive:
                primitive, early, found = row["primitive_id"], None, False
            if not row["active"]:
                early = None
                continue
            if not row.get("target"):
                raise ValueError("moving sample lacks a target identity")
            covered = True
            if found:
                continue
            displacement = row["displacement_m"]
            if displacement < 0.030 - 1e-9:
                early = None
            elif displacement < 0.040 - 1e-9:
                if early is None:
                    early = row
            else:
                first = early if early is not None else row
                target = row["target"]
                onsets.append(Onset(row["sim_step"], first["sim_step"], "object_moved",
                                    row["monotonic_s"], primitive, aliases.get(target, target)))
                found = True
        if row["kind"] != "ground_truth":
            continue
        event_type = row["event_type"]
        if event_type == "sudden_shift" and scenario == "sudden_shift":
            onsets.append(Onset(row["sim_step"], row["sim_step"], "object_moved", row["monotonic_s"]))
        elif event_type == "human_bargein" and row["actionable"] and scenario in ("human_bargein", "goal_switch"):
            onsets.append(Onset(row["sim_step"], row["sim_step"], "human_redirect", row["monotonic_s"]))
    return onsets, covered


def match_events(onsets: list[Onset], actions: Iterable[dict], dt: float) -> dict[int, dict]:
    """Assign each decision to the earliest eligible unmatched event."""
    matched: dict[int, dict] = {}
    for action in actions:
        for index, onset in enumerate(onsets):
            if index not in matched and onset.accepts(action, dt):
                matched[index] = action
                break
    return matched


def _action_key(row: dict) -> tuple:
    return (*_tick_key(row), row.get("reason"), row.get("target"))


def _tick_key(row: dict) -> tuple:
    return row["sim_step"], row.get("primitive_id")


def _map_target(row: dict, aliases: dict[str, str]) -> dict:
    target = row.get("target")
    return {**row, "target": aliases[target]} if target in aliases else row


def _fast_loop_score(rows: list[dict], start: dict, dt: float) -> dict:
    ticks = [row for row in rows if row["kind"] == "servo_tick"]
    refs = {row["sim_step"]: np.asarray(row["reference_xyz"][:2])
            for row in rows if row["kind"] == "moving_sample" and "reference_xyz" in row}
    close_steps = defaultdict(list)
    for row in rows:
        if row["kind"] == "grasp" and "close_step" in row:
            close_steps[row.get("primitive_id")].append((row["close_step"], row["sim_step"]))
    tracker_positions = {
        (row.get("target"), row.get("sample_step", row["sim_step"])): row["p_world"]
        for row in rows if row["kind"] == "tracker_tick" and row.get("age_s") == 0 and row.get("p_world") is not None
    }
    estimate_errors, tcp_errors, intercept_errors, velocity_errors = [], [], [], []
    scored_velocity_steps = set()
    for row in ticks:
        step = row["control_step"]
        target = row.get("target")
        if target != start.get("target_label"):
            continue
        age = row.get("age_s")
        seen_step = row.get("observation_step")
        estimate = row.get("estimate_xyz")
        if seen_step is None:
            seen_step = step
            estimate = tracker_positions.get((target, seen_step))
        velocity = row.get("velocity_xyz")
        if (velocity is not None and age is not None and 0 <= age <= 0.100000001
                and seen_step not in scored_velocity_steps and seen_step in refs and seen_step - 1 in refs):
            reference = (refs[seen_step] - refs[seen_step - 1]) / dt
            velocity_errors.append(float(np.linalg.norm(np.asarray(velocity[:2]) - reference)))
            scored_velocity_steps.add(seen_step)
        closes = [pair for pair in close_steps[row["primitive_id"]] if 0 < (pair[0] - step) * dt <= 0.100000001]
        if not closes:
            continue
        _, contact = min(closes)
        if step in refs and row.get("tcp_xyz") is not None:
            tcp_errors.append(float(np.linalg.norm(np.asarray(row["tcp_xyz"][:2]) - refs[step])))
        if seen_step in refs and estimate is not None and (age is None or age <= 0.100000001):
            estimate_errors.append(float(np.linalg.norm(np.asarray(estimate[:2]) - refs[seen_step])))
        if contact in refs and row.get("intercept_xy_m") is not None:
            intercept_errors.append(float(np.linalg.norm(np.asarray(row["intercept_xy_m"]) - refs[contact])))
    return {
        "terminal_approaches": sum(row["kind"] == "terminal_approach" for row in rows),
        "engaged_approaches": len({row["primitive_id"] for row in rows if row["kind"] == "servo_engage"}),
        "fallback_reasons": dict(Counter(row["reason"] for row in rows if row["kind"] == "servo_fallback")),
        "overruns": sum(row["overrun"] for row in ticks),
        "ticks": len(ticks),
        "added_ms": [row["added_ms"] for row in ticks],
        "control_ms": [row["control_ms"] for row in ticks],
        "pregrasp_estimate_xy_m": estimate_errors,
        "pregrasp_tcp_xy_m": tcp_errors,
        "pregrasp_intercept_xy_m": intercept_errors,
        "velocity_error_m_s": velocity_errors,
    }


def _grasp_candidates(rows: list[dict]) -> list[dict]:
    candidates = {row["candidate_id"]: row for row in rows if row["kind"] == "grasp_candidate"}
    return list(candidates.values())


def _candidate_summary(candidates: list[dict]) -> dict:
    return {
        "candidates": len(candidates),
        **{field: sum(row[field] for row in candidates)
           for field in ("ast_marked", "terminal_approach", "servo_engage", "servo_ticks")},
        **{field: percentiles(row[field] for row in candidates)
           for field in ("pre_close_xy_mm", "pre_close_tcp_xy_mm")},
        "close_measurements": {
            field: sum(row["stage"] == "close" and row[field] is not None for row in candidates)
            for field in ("pre_close_xy_mm", "pre_close_tcp_xy_mm")
        },
        "reject_reasons": dict(Counter(row["reject_reason"] for row in candidates if row["reject_reason"])),
    }


def _preclose_tcp_errors(rows: list[dict], dt: float) -> list[float]:
    """Common pre-close metric for control variants, including the fast loop off."""
    errors = []
    for grasp in rows:
        if grasp["kind"] != "grasp":
            continue
        if grasp.get("pre_close_tcp_xy_mm") is not None:
            errors.append(grasp["pre_close_tcp_xy_mm"] / 1000)
            continue
        for sample in grasp.get("preclose_samples", []):
            if 0 < (grasp["close_step"] - sample["sim_step"]) * dt <= 0.100000001:
                error = np.asarray(sample["tcp_xyz"][:2]) - sample["reference_xyz"][:2]
                errors.append(float(np.linalg.norm(error)))
    return errors


def score_episode(directory: Path) -> dict[str, Any]:
    events = read_jsonl(directory / "events.jsonl")
    rows = read_jsonl(directory / "rt_trace.jsonl")
    start, end = range_trace(rows)
    result = json.loads((directory / "result.json").read_text(encoding="utf-8"))
    verdict = result["verdict"]
    if type(verdict.get("success")) is not bool:
        raise ValueError("result.json lacks a boolean simulator goal verdict")
    if result.get("end") in ("error", "gateway_error") or verdict.get("failure"):
        raise ValueError("result.json identifies an infrastructure failure")
    if any(key in result and result[key] != start.get(key)
           for key in ("task", "seed", "polling_mode", "tracker_mode", "tracker_hz", "fast_loop_mode", "evaluation_variant")):
        raise ValueError("result.json and evaluation trace describe different episodes")
    dt = start["control_dt_s"]
    if not math.isfinite(dt) or dt <= 0:
        raise ValueError("control_dt_s must be positive")
    scenario = start["event_mode"]
    goal_switch = start.get("initial_goal_switch")
    if scenario == "human_bargein" and goal_switch is not None:
        scenario = "goal_switch"
    aliases = {start["target"]: start["target_label"]} if start.get("target") and start.get("target_label") else {}
    onsets, moving_available = episode_onsets(rows, scenario, aliases)
    ticks = [row for row in rows if row["kind"] == "monitor_tick"]
    tracker_mode = start.get("tracker_mode", "off")
    tracker_ticks = [row for row in rows if row["kind"] == "tracker_tick"]
    tracker_valid = [row for row in tracker_ticks if row["eligible"]]
    preempts = [row for row in rows if row["kind"] == "preempt"]
    tracker_preempt_keys = {_tick_key(row) for row in preempts if row.get("source") == "tracker"}
    explicit_detections = {_action_key(row) for row in rows if row["kind"] == "detect"}
    tracker_detections = [row for row in rows if row["kind"] == "detect" and row.get("source") == "tracker"]
    detections = [row for row in rows if row["kind"] == "detect"
                  or (row["kind"] == "monitor_tick" and row["action"] == "PREEMPT"
                      and row.get("decision_eligible", True)
                      and _action_key(row) not in explicit_detections
                      and _tick_key(row) not in tracker_preempt_keys)]
    if start["observer_mode"] in ("oracle", "oracle_sem"):
        detections = [_map_target(row, aliases) for row in detections]
        preempts = [_map_target(row, aliases) for row in preempts]
    detections_by_event = match_events(onsets, detections, dt)
    interventions = match_events(onsets, preempts, dt)
    tracker_onsets = [onset for onset in onsets if onset.reason == "object_moved"]
    if scenario == "sudden_shift" and start.get("target_label"):
        tracker_onsets = [
            Onset(onset.step, onset.first_step, onset.reason, onset.monotonic_s, target=start["target_label"])
            for onset in tracker_onsets
        ]
    tracker_matches = match_events(tracker_onsets, tracker_detections, dt)
    pending_motion = {(row["sim_step"], row["primitive_id"]) for row in rows
                      if row["kind"] == "moving_sample" and row["active"]
                      and 0.030 - 1e-9 <= row["displacement_m"] < 0.040 - 1e-9}
    unmatched_stops_in_early_band = sum(
        (row["sim_step"], row.get("primitive_id")) in pending_motion
        and REASONS.get(row.get("reason")) == "object_moved"
        and not any(onset.accepts(row, dt) for onset in onsets)
        for row in preempts
    )
    clean_monitor = [row for row in ticks if not any(onset.in_window(row, dt) for onset in onsets)]
    tracker_clean_keys = {_tick_key(row) for row in tracker_valid
                          if not any(onset.in_window(row, dt) for onset in onsets)}
    if tracker_mode == "fuse":
        clean_keys = {_tick_key(row) for row in clean_monitor} | tracker_clean_keys
        clean_ticks = len(clean_keys)
        false_stop_ticks = len(clean_keys & {_tick_key(row) for row in preempts})
    else:
        clean_ticks = len(clean_monitor)
        false_stop_ticks = sum(row["action"] == "PREEMPT" for row in clean_monitor)
    tracker_detect_keys = {_tick_key(row) for row in tracker_detections}
    first = detections_by_event.get(0)
    first_intervention = interventions.get(0)
    on_time = first is not None and first["sim_step"] >= onsets[0].step
    if scenario == "goal_switch" and (not end.get("goal_switch") or not goal_switch):
        raise ValueError("goal switch requires both initial and final simulator checks")
    # An untriggered goal switch has no new instruction and carries no new-goal SR credit.
    task_success = (bool(onsets and end["goal_switch"]["goal_switch_success"])
                    if scenario == "goal_switch" else verdict["success"])
    return {
        "episode": directory.name,
        "cohort": start.get("cohort", ""),
        "task": start["task"], "seed": start["seed"],
        "scenario": scenario, "speed_m_s": start.get("speed_m_s"),
        "polling_mode": start["polling_mode"], "observer_mode": start["observer_mode"],
        "tracker_mode": tracker_mode, "tracker_hz": start.get("tracker_hz"),
        "perception_backend": start["perception_backend"],
        "gt_events": len(onsets), "matched_detections": len(detections_by_event),
        "matched_interventions": len(interventions), "unmatched_detections": len(detections) - len(detections_by_event),
        "unconfirmed_early_stops": unmatched_stops_in_early_band,
        "first_event_step": onsets[0].step if onsets else None,
        "first_detection_step": first["sim_step"] if first is not None else None,
        "first_event_hit": first is not None,
        "early_lead_s": round((onsets[0].step - first["sim_step"]) * dt, 9) if first is not None and not on_time else None,
        "detection_delay_s": round((first["sim_step"] - onsets[0].step) * dt, 9) if on_time else None,
        "intervention_delay_s": (round((first_intervention["sim_step"] - onsets[0].step) * dt, 9)
                                 if first_intervention is not None and first_intervention["sim_step"] >= onsets[0].step else None),
        "intervention_lead_s": (round((onsets[0].step - first_intervention["sim_step"]) * dt, 9)
                                if first_intervention is not None and first_intervention["sim_step"] < onsets[0].step else None),
        "intervention_wall_s": (max(0.0, first_intervention["monotonic_s"] - onsets[0].monotonic_s)
                               if first_intervention is not None and first_intervention["sim_step"] >= onsets[0].step else None),
        "monitor_ticks": len(ticks), "clean_ticks": clean_ticks, "false_stop_ticks": false_stop_ticks,
        "clean_episode": not onsets, "false_stop_episode": not onsets and bool(preempts),
        "tracker_ticks": len(tracker_ticks), "tracker_valid_ticks": len(tracker_valid),
        "tracker_clean_ticks": len(tracker_clean_keys),
        "tracker_false_alarm_ticks": len(tracker_clean_keys & tracker_detect_keys),
        "tracker_clean_episode": tracker_mode != "off" and not onsets,
        "tracker_false_alarm_episode": not onsets and bool(tracker_detections),
        "tracker_positive_episode": tracker_mode != "off" and bool(tracker_onsets),
        "tracker_first_hit": 0 in tracker_matches,
        "moving_sample_available": moving_available,
        "injection_bound": start.get("target") is not None,
        **({"pregrasp_tcp_xy_m": _preclose_tcp_errors(rows, dt)}
           if any("preclose_samples" in row or row.get("pre_close_tcp_xy_mm") is not None for row in rows) else {}),
        "grasp_candidates": _grasp_candidates(rows),
        "servo_engagements": sum(row["kind"] == "servo_engage" for row in rows),
        "grasps": sum(row["kind"] == "grasp" for row in rows),
        "distractors": sum(row.get("event_type") == "human_distractor" for row in rows),
        "host_preemptions": sum(row.get("kind") == "preempted" for row in events),
        "task_success": task_success, "original_task_success": verdict["success"],
        "initial_goal_switch_satisfied": goal_switch["goal_switch_success"] if goal_switch is not None else None,
        "goal_switch_verdict_error": end["goal_switch"].get("error") if goal_switch is not None else None,
        "planner_turns": result.get("turns"), "wall_seconds": result.get("seconds"),
        **({"fast_loop_mode": start["fast_loop_mode"], "fast_loop": _fast_loop_score(rows, start, dt)}
           if "fast_loop_mode" in start else {}),
        **({"evaluation_variant": start["evaluation_variant"]} if "evaluation_variant" in start else {}),
    }


def rate(numerator: int, denominator: int) -> dict:
    return {"numerator": numerator, "denominator": denominator,
            "value": numerator / denominator if denominator else None}


def percentiles(values: Iterable[float | None]) -> dict:
    data = [value for value in values if value is not None]
    return {"n": len(data), "p50": float(np.percentile(data, 50)) if data else None,
            "p90": float(np.percentile(data, 90)) if data else None}


GROUP_FIELDS = ("scenario", "speed_m_s", "polling_mode", "observer_mode", "tracker_mode", "tracker_hz",
                "perception_backend", "cohort")


def summarize(episodes: list[dict]) -> dict:
    def counts(field: str) -> int:
        return sum(ep[field] for ep in episodes)
    n = len(episodes)
    positive = sum(ep["gt_events"] > 0 for ep in episodes)
    fast = [ep["fast_loop"] for ep in episodes if "fast_loop" in ep]
    return {
        "episodes": n,
        "grasp_candidates": _candidate_summary([row for ep in episodes for row in ep.get("grasp_candidates", [])]),
        "clean_tick_fpr": rate(counts("false_stop_ticks"), counts("clean_ticks")),
        "clean_episode_fpr": rate(counts("false_stop_episode"), counts("clean_episode")),
        "first_event_recall": rate(counts("first_event_hit"), positive),
        "trigger_coverage": rate(positive, n),
        "early_detection_coverage": rate(sum(ep["early_lead_s"] is not None for ep in episodes), positive),
        "early_lead_s": percentiles(ep["early_lead_s"] for ep in episodes),
        "detection_delay_s": percentiles(ep["detection_delay_s"] for ep in episodes),
        "intervention_delay_s": percentiles(ep["intervention_delay_s"] for ep in episodes),
        "intervention_lead_s": percentiles(ep.get("intervention_lead_s") for ep in episodes),
        "intervention_wall_s": percentiles(ep["intervention_wall_s"] for ep in episodes),
        "tracker_clean_tick_fpr": rate(sum(ep.get("tracker_false_alarm_ticks", 0) for ep in episodes),
                                       sum(ep.get("tracker_clean_ticks", 0) for ep in episodes)),
        "tracker_clean_episode_fpr": rate(sum(ep.get("tracker_false_alarm_episode", False) for ep in episodes),
                                          sum(ep.get("tracker_clean_episode", False) for ep in episodes)),
        "tracker_first_event_recall": rate(sum(ep.get("tracker_first_hit", False) for ep in episodes),
                                           sum(ep.get("tracker_positive_episode", False) for ep in episodes)),
        "tracker_valid_coverage": rate(sum(ep.get("tracker_valid_ticks", 0) for ep in episodes),
                                       sum(ep.get("tracker_ticks", 0) for ep in episodes)),
        "task_sr": rate(counts("task_success"), n),
        "original_task_sr": rate(counts("original_task_success"), n),
        "initial_goal_switch_satisfied": rate(sum(ep["initial_goal_switch_satisfied"] is True for ep in episodes),
                                            sum(ep["initial_goal_switch_satisfied"] is not None for ep in episodes)),
        "moving_sample_coverage": rate(counts("moving_sample_available"), sum(ep["scenario"] == "moving_target" for ep in episodes)),
        "matched_detections": counts("matched_detections"), "matched_interventions": counts("matched_interventions"),
        "unmatched_detections": counts("unmatched_detections"),
        "unconfirmed_early_stops": counts("unconfirmed_early_stops"),
        "planner_turns": percentiles(ep["planner_turns"] for ep in episodes),
        **({"fast_loop": summarize_fast_loop(fast)} if fast else {}),
    }


def group_episodes(episodes: list[dict], fields: tuple[str, ...]) -> dict[tuple, list[dict]]:
    groups: dict[tuple, list[dict]] = defaultdict(list)
    for ep in episodes:
        groups[tuple(ep.get(key) for key in fields)].append(ep)
    return groups


def summarize_fast_loop(episodes: list[dict]) -> dict:
    reasons = Counter()
    for ep in episodes:
        reasons.update(ep["fallback_reasons"])
    results = {
        "engagement_rate": rate(sum(ep["engaged_approaches"] for ep in episodes),
                                sum(ep["terminal_approaches"] for ep in episodes)),
        "fallback_reasons": dict(reasons),
        "overrun_rate": rate(sum(ep["overruns"] for ep in episodes), sum(ep["ticks"] for ep in episodes)),
    }
    for field in ("added_ms", "control_ms", "pregrasp_estimate_xy_m", "pregrasp_tcp_xy_m",
                  "pregrasp_intercept_xy_m", "velocity_error_m_s"):
        values = [sample for ep in episodes for sample in ep[field]]
        results[field] = {**percentiles(values), "p95": float(np.percentile(values, 95)) if values else None}
    return results


def score_groups(episodes: list[dict]) -> list[dict]:
    extra = tuple(field for field in ("evaluation_variant", "fast_loop_mode") if any(field in ep for ep in episodes))
    fields = GROUP_FIELDS + extra
    return [{**dict(zip(fields, key)), **summarize(items)} for key, items in group_episodes(episodes, fields).items()]


def _paired_rate_counts(ep: dict) -> np.ndarray:
    return np.array([
        [ep["false_stop_ticks"], ep["clean_ticks"]],
        [ep["false_stop_episode"], ep["clean_episode"]],
        [ep["first_event_hit"], ep["gt_events"] > 0],
        [ep["task_success"], 1],
    ])


def paired_comparison(episodes: list[dict], baseline: list[dict], draws: int = 2000) -> list[dict]:
    fields = ("scenario", "speed_m_s", "perception_backend", "cohort")
    left_groups = group_episodes(episodes, fields)
    right_groups = group_episodes(baseline, fields)
    rng = np.random.default_rng(0)
    output = []
    for key, left in left_groups.items():
        right = right_groups.get(key, [])
        indexes = [{(ep["task"], ep["seed"]): ep for ep in side} for side in (left, right)]
        if len(indexes[0]) != len(left) or len(indexes[1]) != len(right):
            raise ValueError("paired comparison requires a single variant per task/seed within each cohort")
        keys = sorted(indexes[0].keys() & indexes[1].keys())
        report = {**dict(zip(fields, key)), "pairs": len(keys),
                  "candidate_only": len(left) - len(keys), "baseline_only": len(right) - len(keys)}
        output.append(report)
        if not keys:
            continue
        lhs, rhs = ([side[pair] for pair in keys] for side in indexes)
        a, b = (np.stack([_paired_rate_counts(ep) for ep in side]) for side in (lhs, rhs))
        sample = rng.integers(0, len(keys), size=(draws, len(keys)))

        def proportions(counts: np.ndarray) -> np.ndarray:
            num, denom = counts[..., 0], counts[..., 1]
            return np.divide(num, denom, out=np.full(num.shape, np.nan), where=denom > 0)

        diffs = proportions(a[sample].sum(axis=1)) - proportions(b[sample].sum(axis=1))
        estimates = proportions(a.sum(axis=0)) - proportions(b.sum(axis=0))
        for i, metric in enumerate(("clean_tick_fpr", "clean_episode_fpr", "first_event_recall", "task_sr")):
            valid = diffs[np.isfinite(diffs[:, i]), i]
            report[metric] = {
                "delta": float(estimates[i]) if math.isfinite(estimates[i]) else None,
                "ci95": list(map(float, np.percentile(valid, [2.5, 97.5]))) if len(valid) else None,
                "bootstrap_valid_draws": len(valid),
            }
        wins = sum(x["task_success"] and not y["task_success"] for x, y in zip(lhs, rhs))
        losses = sum(y["task_success"] and not x["task_success"] for x, y in zip(lhs, rhs))
        discordant = wins + losses
        p_value = min(1.0, sum(math.comb(discordant, i) for i in range(min(wins, losses) + 1)) / (2 ** (discordant - 1))) if discordant else 1.0
        report["sr_exact_mcnemar"] = {"wins": wins, "losses": losses, "p_value": p_value}
    # Holm correction across the reported scenario comparisons.
    tests = [row["sr_exact_mcnemar"] for row in output if "sr_exact_mcnemar" in row]
    previous = 0.0
    for rank, test in enumerate(sorted(tests, key=lambda row: row["p_value"])):
        previous = min(1.0, max(previous, (len(tests) - rank) * test["p_value"]))
        test["holm_p_value"] = previous
    return output


def episode_directories(paths: list[Path]) -> list[Path]:
    directories: set[Path] = set()

    def add_manifest(manifest: Path) -> None:
        run = json.loads(manifest.read_text(encoding="utf-8"))
        episodes = (manifest.parent / "episodes").resolve()
        for name, entry in run["episodes"].items():
            if entry["state"] != "complete":
                continue
            directory = (episodes / name).resolve()
            if directory.parent != episodes:
                raise ValueError(f"invalid manifest episode name: {name}")
            directories.add(directory)

    for path in paths:
        manifest = path / "manifest.json"
        if (path / "rt_trace.jsonl").is_file():
            directories.add(path.resolve())
        elif manifest.is_file():
            add_manifest(manifest)
        else:
            manifests = list(path.glob("*/manifest.json"))
            for nested in manifests:
                add_manifest(nested)
            run_roots = {item.parent for item in manifests}
            directories.update(item.parent.resolve() for item in path.rglob("rt_trace.jsonl")
                               if run_roots.isdisjoint(item.parents))
    if not directories:
        raise ValueError("no complete evaluation episodes found")
    return sorted(directories)


def load_episodes(paths: list[Path]) -> list[dict]:
    return [score_episode(directory) for directory in episode_directories(paths)]


def markdown(groups: list[dict]) -> str:
    def fraction(item):
        share = item["value"]
        return f'{item["numerator"]}/{item["denominator"]} ({share:.1%})' if share is not None else "N/A"

    def quantiles(item):
        return f'{item["p50"]:.3f} / {item["p90"]:.3f} ({item["n"]})' if item["n"] else "N/A"

    def label(value):
        return str(value).replace("|", r"\|") if value is not None and value != "" else "—"

    extra = [field for field in ("evaluation_variant", "fast_loop_mode") if any(field in group for group in groups)]
    extra_header = "".join(f"{field.replace('_', ' ').title()} | " for field in extra)
    header = ("| Scenario | m/s | Polling | Observer | Tracker | Hz | Perception | Cohort | " + extra_header
              + "Episodes | Clean-tick FPR | "
              "Clean-episode FPR | First-event Recall | GT coverage | Early coverage | Lead p50/p90 s (n) | "
              "Detection p50/p90 s (n) | Intervention p50/p90 s (n) | Tracker valid | "
              "Tracker tick FPR | Tracker episode FPR | Tracker Recall | Task SR |")
    rows = [header, "|" + " --- |" * (header.count("|") - 1)]
    for group in groups:
        row = [label(group[key]) for key in (*GROUP_FIELDS, *extra)] + [str(group["episodes"])]
        row.extend(fraction(group[key]) for key in ("clean_tick_fpr", "clean_episode_fpr", "first_event_recall",
                                                    "trigger_coverage", "early_detection_coverage"))
        row.extend(quantiles(group[key]) for key in ("early_lead_s", "detection_delay_s", "intervention_delay_s"))
        row.extend(fraction(group[key]) for key in ("tracker_valid_coverage", "tracker_clean_tick_fpr",
                                                    "tracker_clean_episode_fpr", "tracker_first_event_recall"))
        row.append(fraction(group["task_sr"]))
        rows.append("| " + " | ".join(row) + " |")
    if any("fast_loop" in group for group in groups):
        rows.extend(["", "| Variant | Scenario | m/s | Engaged approaches | Fallbacks | Added p95 ms | "
                     "20 Hz overruns | Pre-grasp estimate p90 mm | Pre-grasp TCP p90 mm |",
                     "| --- | --- | --- | --- | --- | --- | --- | --- | --- |"])
        for group in groups:
            if fast := group.get("fast_loop"):
                def metric(field, quantile, scale):
                    value = fast[field][quantile]
                    return f"{value * scale:.3f}" if value is not None else "N/A"

                row = [label(group.get("evaluation_variant") or group.get("fast_loop_mode")),
                       label(group["scenario"]), label(group["speed_m_s"]), fraction(fast["engagement_rate"]),
                       ", ".join(f"{why} ({n})" for why, n in sorted(fast["fallback_reasons"].items())) or "—",
                       metric("added_ms", "p95", 1), fraction(fast["overrun_rate"]),
                       metric("pregrasp_estimate_xy_m", "p90", 1000), metric("pregrasp_tcp_xy_m", "p90", 1000)]
                rows.append("| " + " | ".join(row) + " |")
    return "\n".join(rows) + "\n"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("paths", type=Path, nargs="+", help="Episode directories or run roots")
    parser.add_argument("--baseline", type=Path, nargs="+", help="Optional run roots for paired comparison")
    parser.add_argument("--out", type=Path, required=True, help="Directory for score.json and score.md")
    args = parser.parse_args()
    outputs = [args.out / name for name in ("score.json", "score.md")]
    if any(path.exists() or path.is_symlink() for path in outputs):
        parser.error("score outputs must be new files")
    try:
        episodes = load_episodes(args.paths)
        groups = score_groups(episodes)
        report = {"schema_version": 1, "match_window_s": WINDOW_S, "groups": groups, "episodes": episodes}
        if args.baseline:
            baseline = load_episodes(args.baseline)
            if any(ep.get("evaluation_variant") or ep.get("fast_loop_mode") is not None for ep in episodes):
                report["paired"] = [
                    {**row, "evaluation_variant": variant, "fast_loop_mode": mode}
                    for (variant, mode), group in group_episodes(episodes, ("evaluation_variant", "fast_loop_mode")).items()
                    for row in paired_comparison(group, baseline)
                ]
            else:
                report["paired"] = paired_comparison(episodes, baseline)
    except (OSError, ValueError, KeyError, TypeError) as exc:
        parser.error(str(exc))
    args.out.mkdir(parents=True, exist_ok=True)
    for path, content in zip(outputs, (json.dumps(report, indent=2, allow_nan=False) + "\n", markdown(groups))):
        with path.open("x", encoding="utf-8") as stream:
            stream.write(content)


if __name__ == "__main__":
    main()
