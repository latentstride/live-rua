"""Derive the measured A100 release evidence from the immutable run archive."""

from __future__ import annotations

import csv
import hashlib
import math
from collections import Counter
from pathlib import Path

from liverua.benches.libero.terminal import TERMINAL_MARK
from liverua.eval.report import load_report_inputs, read_json, variant_of
from liverua.eval.scorer import episode_onsets, match_events, read_jsonl, summarize

ROLES = ("device", "planner", "monitor", "perception")


def _memory(root: Path) -> dict:
    with (root / "memory_peaks.csv").open(newline="", encoding="utf-8") as stream:
        samples = list(csv.DictReader(stream))
    result = {"capacity_mib": 40960}
    # Sampler rows are phase maxima. A role's maximum can precede the device
    # maximum, so the per-role values cannot be stacked into a device total.
    for key, selected in (
        ("joint_probe_mib", [s for s in samples if s["phase"] == "probe-joint"]),
        ("rollout_peak_mib", [s for s in samples if s["phase"].startswith("episode-")]),
    ):
        result[key] = {role: max(int(s["peak_mib"]) for s in selected if s["role"] == role) for role in ROLES}
    return result


def _validate_score(root, gate, episodes):
    archived = {ep["episode"]: ep for ep in read_json(root / f"{gate}-score.json")["episodes"]}
    if set(archived) != {ep["episode"] for ep in episodes}:
        raise ValueError(f"rescored {gate} records disagree with the archived score")
    for ep in episodes:
        expected = archived[ep["episode"]]
        for field, value in expected.items():
            observed = ep.get(field)
            if observed == value:
                continue
            # NumPy norm can differ by a final bit across runtimes.
            if field == "pregrasp_tcp_xy_m" and observed is not None and len(observed) == len(value) and all(
                math.isclose(a, b, rel_tol=1e-12, abs_tol=1e-12) for a, b in zip(observed, value)
            ):
                continue
            raise ValueError(f"rescored {gate} field {field} disagrees with the archived score for {ep['episode']}")


def _moving(episode, directory, trace):
    head = trace[0]
    dt = head["control_dt_s"]
    tracker = [row for row in trace if row["kind"] == "detect" and row["source"] == "tracker"]
    onsets, _ = episode_onsets(trace, "moving_target", {head["target"]: head["target_label"]})
    detection = match_events(onsets, tracker, dt).get(0)
    grasps = [row for row in trace if row["kind"] == "grasp"]
    counts = Counter(row["kind"] for row in trace)
    markers = sum(TERMINAL_MARK in row["code"] for row in read_jsonl(directory / "cells.jsonl"))
    return {
        "episode": episode["episode"], "variant": variant_of(episode), "speed_m_s": episode["speed_m_s"],
        "success": episode["task_success"], "has_onset": bool(onsets),
        "tracker_hit": episode["tracker_first_hit"],
        "first_event_hit": episode["first_event_hit"],
        "tracker_lead_signed_s": round((detection["sim_step"] - onsets[0].step) * dt, 9) if detection else None,
        "intervention_signed_s": (episode["intervention_delay_s"] if episode["intervention_delay_s"] is not None
                                  else -episode["intervention_lead_s"] if episode["intervention_lead_s"] is not None
                                  else None),
        "planner_replan_wall_s": episode["planner_replan_s"],
        "marked_cells": markers, "terminal_approaches": counts["terminal_approach"],
        "servo_engages": counts["servo_engage"], "servo_ticks": counts["servo_tick"],
        "grasp_calls": len(grasps), "holding_grasps": sum(g["holding"] for g in grasps),
        "preclose_tcp_xy_m": episode.get("pregrasp_tcp_xy_m", []),
    }


def _goal_switch(episode, directory, trace):
    preemptions = [event for event in read_jsonl(directory / "events.jsonl")
                   if event["kind"] == "preempted" and event["reason"] == "human_redirect"]
    initial, final = trace[0]["initial_goal_switch"], trace[-1]["goal_switch"]
    return {
        "episode": episode["episode"], "variant": variant_of(episode),
        "initial_satisfied": initial["goal_switch_success"], "original_task_success": episode["original_task_success"],
        "new_goal_success": episode["task_success"], "first_event_hit": episode["first_event_hit"],
        "redirect_preemptions": len(preemptions),
        "fresh_redirect_frame": any(event.get("fresh_frame", False) for event in preemptions),
        "initial_xy_m": initial.get("xy_dist_m"), "final_xy_m": final.get("xy_dist_m"),
        "alt_object_xy_displacement_m": (
            sum((a - b) ** 2 for a, b in zip(initial["alt_obj_pos"][:2], final["alt_obj_pos"][:2])) ** 0.5
            if "alt_obj_pos" in initial and "alt_obj_pos" in final else None
        ),
        "verdict_error": episode["goal_switch_verdict_error"],
    }


def build_evidence(root: Path, episodes: list[dict], directories: list[Path]) -> dict:
    """Preserve denominators, sampling scope and signed simulation-time delay."""
    _validate_score(root, "gate2", episodes)
    smoke, _, _, _ = load_report_inputs(root, gate="gate1")
    _validate_score(root, "gate1", smoke)
    coverage = read_json(root / "gate2-score.json")["coverage"]
    receipt = read_json(root / "run-receipt.json")
    by_name = {path.name: path for path in directories}
    moving, goal_switch = [], []
    for ep in episodes:
        if ep["scenario"] in ("moving_target", "goal_switch"):
            directory = by_name[ep["episode"]]
            trace = read_jsonl(directory / "rt_trace.jsonl")
            if ep["scenario"] == "moving_target":
                moving.append(_moving(ep, directory, trace))
            else:
                goal_switch.append(_goal_switch(ep, directory, trace))
    manifest = read_json(root / "manifest.json")["episodes"]
    return {
        "gate1": {"completed": len(smoke), "planned": receipt["gate1"]["planned"], "scored": summarize(smoke)},
        "gate2": {"completed": len(episodes), "planned": receipt["gate2"]["planned"], "coverage": coverage},
        "core_arms": {variant: summarize([ep for ep in episodes if variant_of(ep) == variant])
                      for variant in ("clean_fixed", "phase2_detect", "phase3_full")},
        "gpu": _memory(root),
        "episode_device_mib": {f"gate{i}": [manifest[ep["episode"]]["gpu"]["device_mib"] for ep in rows]
                               for i, rows in ((1, smoke), (2, episodes))},
        "moving_target": moving,
        "goal_switch": goal_switch,
        "fast_loop": {
            "configured_episodes": sum("fast_loop" in ep for ep in episodes),
            "terminal_approaches": sum(ep.get("fast_loop", {}).get("terminal_approaches", 0) for ep in episodes),
            "servo_ticks": sum(ep.get("fast_loop", {}).get("ticks", 0) for ep in episodes),
        },
        "receipt": {
            "active_sessions_after_release": receipt["active_sessions_after_release"],
            "observed_balance_delta_cu": float(receipt["cu_consumed_displayed_balance_delta"]),
            "original_cu": float(receipt["original_cu_consumed_displayed_balance_delta"]),
            "continuation_cu": float(receipt["continuation_cu_consumed_displayed_balance_delta"]),
            "meter_rate_cu_per_hour": float(receipt["meter_rate_cu_per_hour"]),
        },
        "source_sha256": {name: hashlib.sha256((root / name).read_bytes()).hexdigest()
                          for name in ("gate1-score.json", "gate2-score.json", "memory_peaks.csv")},
    }
