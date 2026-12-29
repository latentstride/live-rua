"""Offline scoring against immutable, synthetic episode records."""

from __future__ import annotations

import json

import pytest

from liverua.eval import scorer


def row(kind, step, **fields):
    return {"kind": kind, "sim_step": step, "monotonic_s": step * 0.05, **fields}


def motion(step, distance, primitive=1, active=True, target="sim_bowl"):
    return row("moving_sample", step, primitive_id=primitive, displacement_m=distance, target=target, active=active)


def fact(step, event, actionable=True):
    return row("ground_truth", step, event_type=event, actionable=actionable, payload={})


def action(step, kind="monitor_tick", reason="object_moved", target="black bowl", primitive=1, decision="PREEMPT"):
    return row(kind, step, reason=reason, target=target, primitive_id=primitive, action=decision)


def episode(tmp_path, *, scenario="moving_target", samples=(), success=True, observer="exec_aware",
            backend="sam3", initial=None, goal=None, dt=0.05, seed=0):
    tmp_path.mkdir(parents=True, exist_ok=True)
    moving = scenario == "moving_target"
    source = [
        row("episode_start", 0, schema_version=1, task="task", seed=seed, control_dt_s=dt, event_mode=scenario,
            polling_mode="clean_fixed", observer_mode=observer, perception_backend=backend,
            target="sim_bowl" if moving else None, target_label="black bowl" if moving else None,
            speed_m_s=0.045 if moving else None, initial_goal_switch=initial),
        *sorted(samples, key=lambda event: event["sim_step"]),
        row("episode_end", 120, goal_switch=goal),
    ]
    (tmp_path / "rt_trace.jsonl").write_text("".join(json.dumps(event) + "\n" for event in source))
    (tmp_path / "events.jsonl").write_text('{"kind":"start"}\n{"kind":"preempted"}\n')
    (tmp_path / "result.json").write_text(json.dumps({"success": not success, "verdict": {"success": success},
                                                    "task": "task", "seed": seed, "turns": 3}))
    (tmp_path / "episode_rt_metrics.json").write_text('{"bad_legacy_fpr":999}\n')
    return tmp_path


def test_first_event_early_hit_and_one_to_one(tmp_path):
    rows = [motion(7, 0.028), motion(8, 0.030), action(8, kind="detect"), action(8),
            motion(9, 0.039), action(9), motion(10, 0.040), action(10, kind="preempt"),
            motion(30, 0.040, primitive=2), action(30, primitive=2), action(31, primitive=2)]
    result = scorer.score_episode(episode(tmp_path, samples=rows))
    assert result["first_event_step"] == 10 and result["first_detection_step"] == 8
    assert result["early_lead_s"] == 0.1
    assert result["matched_detections"] == 2
    assert result["unmatched_detections"] == 2
    assert result["matched_interventions"] == 1
    assert result["intervention_delay_s"] == 0
    assert result["task_success"]
    assert result["host_preemptions"] == 1


@pytest.mark.parametrize(("stop", "reason", "target", "hit"), [
    (25, "object_moved", "black bowl", True),
    (26, "object_moved", "black bowl", False),
    (10, "human_redirect", "black bowl", False),
    (10, "object_moved", "wrong bowl", False),
    (10, "binary_stop", "black bowl", False),
    (10, "object_moved", None, False),
])
def test_moving_match_checks_boundary_cause_and_identity(tmp_path, stop, reason, target, hit):
    rows = [motion(10, 0.040), action(stop, reason=reason, target=target),
            action(stop, kind="preempt", reason=reason, target=target)]
    result = scorer.score_episode(episode(tmp_path, samples=rows))
    assert result["first_event_hit"] is hit
    assert result["clean_episode"] is False
    assert result["false_stop_ticks"] == int(stop > 25)
    assert result["detection_delay_s"] == (0.75 if hit else None)


def test_discrete_events_distinguish_speech_from_object(tmp_path):
    result = scorer.score_episode(episode(tmp_path, scenario="sudden_shift", samples=[
        fact(3, "sudden_shift"), action(4, reason="human_redirect"), action(6, reason="vcd_visual_change"),
    ]))
    assert result["matched_detections"] == 1 and result["first_detection_step"] == 6
    assert result["detection_delay_s"] == 0.15


@pytest.mark.parametrize("interruption", ["reversal", "primitive_change", "grasp"])
def test_moving_early_detection_needs_sustained_displacement(tmp_path, interruption):
    rows = [motion(3, 0.030), action(3)]
    if interruption == "reversal":
        rows += [motion(4, 0.020), motion(8, 0.040)]
    elif interruption == "primitive_change":
        rows += [motion(8, 0.040, primitive=2)]
    else:
        rows += [motion(4, 0.040, active=False)]
    result = scorer.score_episode(episode(tmp_path, samples=rows))
    assert not result["first_event_hit"] and result["early_lead_s"] is None
    assert result["false_stop_ticks"] == 1
    assert result["moving_sample_available"]
    assert result["gt_events"] == int(interruption != "grasp")


def test_runtime_moving_drift_label_cannot_set_offline_onset(tmp_path):
    samples = [fact(3, "moving_target_drift"), motion(7, 0.031), motion(10, 0.040)]
    result = scorer.score_episode(episode(tmp_path, samples=samples))
    assert result["first_event_step"] == 10


def test_fast_loop_scores_phase3_events_and_time_aligned_errors(tmp_path):
    target = "black bowl"

    def ref(step):
        return {**motion(step, 0.04), "reference_xyz": (step * 0.002, 0., 0.08)}

    active = [row("terminal_approach", 4, primitive_id=1), row("servo_engage", 6, primitive_id=1),
              row("grasp", 13, primitive_id=1, close_step=10),
              row("terminal_approach", 14, primitive_id=2),
              row("servo_fallback", 15, primitive_id=2, reason="stale_observation")]
    ticks = [row("servo_tick", step + 1, primitive_id=1, target=target, control_step=step,
                 added_ms=2 + 0.2 * step, control_ms=11 if step < 9 else 51, overrun=step == 9,
                 observation_step=step - 1, tcp_xyz=(step * 0.002 + 0.005, 0., 0.08),
                 estimate_xyz=((step - 1) * 0.002 + 0.003, 0., 0.08), age_s=0.05,
                 intercept_xy_m=(0.025, 0.), velocity_xyz=(0.04, 0., 0.)) for step in (7, 8, 9)]
    record = episode(tmp_path, samples=[*(ref(step) for step in range(4, 14)), *active, *ticks])
    trace = record / "rt_trace.jsonl"
    rows = scorer.read_jsonl(trace)
    rows[0].update(fast_loop_mode="full", evaluation_variant="phase3-full")
    trace.write_text("".join(json.dumps(item) + "\n" for item in rows))
    scored = scorer.score_episode(record)
    groups = scorer.score_groups([scored])
    group = groups[0]["fast_loop"]
    assert group["engagement_rate"] == scorer.rate(1, 2)
    assert group["fallback_reasons"] == {"stale_observation": 1}
    assert group["overrun_rate"] == scorer.rate(1, 3)
    assert group["added_ms"]["p95"] == pytest.approx(3.78)
    assert group["pregrasp_estimate_xy_m"]["p90"] == pytest.approx(0.003)
    assert group["pregrasp_tcp_xy_m"]["p90"] == pytest.approx(0.005)
    assert group["pregrasp_intercept_xy_m"]["p90"] == pytest.approx(0.001)
    assert group["velocity_error_m_s"]["p90"] == pytest.approx(0.)
    assert "phase3-full" in scorer.markdown(groups)


def test_stop_before_threshold_without_a_counterfactual_is_reported(tmp_path):
    rows = [motion(7, 0.031), action(7), action(7, kind="preempt")]
    result = scorer.score_episode(episode(tmp_path, samples=rows))
    assert result["unconfirmed_early_stops"] == 1
    assert not result["first_event_hit"] and result["early_lead_s"] is None


def test_window_uses_time_and_does_not_round_up(tmp_path):
    rows = [fact(10, "human_bargein"), action(18, reason="human_redirect")]
    scored = scorer.score_episode(episode(tmp_path, scenario="human_bargein", samples=rows, dt=0.1))
    assert not scored["first_event_hit"]
    assert scored["false_stop_ticks"] == 1


@pytest.mark.parametrize("scenario", ["static", "human_distractor"])
def test_clean_episode_and_tick_denominators_are_distinct(tmp_path, scenario):
    rows = [fact(1, "human_distractor", actionable=False)] if scenario != "static" else []
    rows += [action(2), action(2, kind="preempt"), action(10, decision="SPEAK"), action(12, decision="SILENT")]
    result = scorer.score_episode(episode(tmp_path, scenario=scenario, samples=rows))
    summary = scorer.summarize([result])
    assert summary["clean_tick_fpr"] == scorer.rate(1, 3)
    assert summary["clean_episode_fpr"] == scorer.rate(1, 1)
    assert summary["first_event_recall"] == scorer.rate(0, 0)
    assert result["distractors"] == int(scenario == "human_distractor")


def test_open_loop_has_undefined_tick_fpr_and_valid_episode_fpr(tmp_path):
    result = scorer.score_episode(episode(tmp_path, scenario="static", observer="none"))
    summary = scorer.summarize([result])
    assert summary["clean_tick_fpr"]["value"] is None
    assert summary["clean_episode_fpr"]["value"] == 0


def test_goal_switch_and_original_verdict_reported_independently(tmp_path):
    result = scorer.score_episode(episode(tmp_path, scenario="human_bargein", success=False,
                                          initial={"goal_switch_success": True}, goal={"goal_switch_success": True},
                                          samples=[fact(5, "human_bargein"), action(5, reason="human_redirect")]))
    assert result["scenario"] == "goal_switch"
    assert result["task_success"] and not result["original_task_success"]
    assert result["initial_goal_switch_satisfied"]
    assert scorer.summarize([result])["initial_goal_switch_satisfied"]["numerator"] == 1


def test_score_cli_leaves_inputs_unchanged_and_separates_backends(tmp_path, monkeypatch):
    inputs = [episode(tmp_path / backend, scenario="static", backend=backend) for backend in ("sam3", "fallback")]
    before = {path: path.read_bytes() for folder in inputs for path in folder.iterdir()}
    out = tmp_path / "reports"
    monkeypatch.setattr("sys.argv", ["liverua-score", str(tmp_path), "--out", str(out)])
    scorer.main()
    assert all(path.read_bytes() == data for path, data in before.items())
    report = json.loads((out / "score.json").read_text())
    assert {row["perception_backend"] for row in report["groups"]} == {"sam3", "fallback"}
    assert all(row["episodes"] == 1 for row in report["groups"])
    assert "Clean-tick FPR" in (out / "score.md").read_text()


def test_paired_mcnemar_preserves_task_seed_and_backend(tmp_path):
    episodes = [
        scorer.score_episode(episode(tmp_path / f"ep{seed}", scenario="static", seed=seed))
        for seed in range(4)
    ]
    baseline = [{**ep, "task_success": False} for ep in episodes]
    baseline.append({**baseline[-1], "seed": 99})
    baseline.append({**baseline[0], "perception_backend": "fallback"})
    report, = scorer.paired_comparison(episodes, baseline, draws=30)
    assert report["pairs"] == 4 and report["baseline_only"] == 1
    assert report["task_sr"]["ci95"] == [1.0, 1.0]
    assert report["sr_exact_mcnemar"] == {"wins": 4, "losses": 0, "p_value": 0.125, "holm_p_value": 0.125}


def test_run_root_discards_uncommitted_attempts(tmp_path):
    run = tmp_path / "run"
    episode(run / "episodes" / "verified", scenario="static")
    episode(run / "attempts" / "retry", scenario="static")
    (run / "manifest.json").write_text(json.dumps({"episodes": {
        "verified": {"state": "complete"}, "retry": {"state": "failed"},
    }}))
    verified, = scorer.load_episodes([tmp_path])
    assert verified["episode"] == "verified"


def test_incomplete_or_out_of_order_trace_is_rejected(tmp_path):
    path = episode(tmp_path, scenario="static") / "rt_trace.jsonl"
    header, end = scorer.read_jsonl(path)
    path.write_text(json.dumps(header) + "\n")
    with pytest.raises(ValueError, match="complete"):
        scorer.score_episode(tmp_path)
    path.write_text("\n".join(map(json.dumps, (header, action(9), action(8), end))))
    with pytest.raises(ValueError, match="order"):
        scorer.score_episode(tmp_path)
