"""Exercise sensor-only tracking through the 20 Hz arm hook and offline scorer."""

from __future__ import annotations

import json
import sys
import time
from types import SimpleNamespace

import numpy as np
import pytest
from phase2_scene import TableScene
from test_phase1_colab import colab as colab
from test_phase1_polling import Arm, follow
from test_phase1_polling import harness as harness
from test_phase1_scorer import action, episode, row

from liverua.benches.libero import runner
from liverua.benches.libero.tracking_input import AgentViewInput
from liverua.eval.scorer import score_episode, summarize
from liverua.events import EventLogEntry
from liverua.interruptible import install_interruptible_arm
from liverua.observer import LiveObserver, TrackingMonitor
from liverua.tracking import RobotTelemetry, TargetROI


class SensorArm(Arm):
    def __init__(self, speed=0.045, *, holding=False, transition=(), rest=False):
        super().__init__(rest=rest)
        self.scene = TableScene()
        self.speed, self.transition = speed, transition
        self.grip_goal = int(holding)
        self.sim.finger_speed = lambda: 0.0
        self.sim.tcp = lambda: np.array([[1, 0, 0, 0.25], [0, 1, 0, -0.35],
                                         [0, 0, 1, 0.22], [0, 0, 0, 1]])
        self.sim.observe = self.observe

    def level(self):
        return self.grip_goal - int(self.sim.steps in self.transition)

    def observe(self, cams, robot_mask):
        assert cams == ["agentview"] and robot_mask is False
        self.sim.frames.append(self.sim.steps)
        sample = self.scene.frame(self.sim.steps * 0.05, xy=(self.sim.steps * 0.05 * self.speed, 0))
        camera = sample.calibration
        return {"step": self.sim.steps, "images": {"agentview": sample.rgb},
                "depth": {"agentview": sample.depth_m}, "cameras": {"agentview": {
                    "pose": camera.world_from_camera @ np.diag([1, -1, -1, 1]), "focal": camera.fx,
                    "width": self.scene.size, "height": self.scene.size,
                }}}


class OfflineLabels:
    def __init__(self, arm, *, scenario="moving_target", label="moving_target_drift", tagged_step=10,
                 speech_step=None, speech="", actionable=True):
        self.arm = arm
        self.spec = SimpleNamespace(mode=scenario, start_step=0)
        self.tagged_step, self.label = tagged_step, label
        self.speech_step, self.speech, self.actionable = speech_step, speech, actionable
        self.pending_utterances = []
        self.target_name = "evaluation-object"
        self.moving_active = True

    def on_control_step(self, step, tcp_world):
        events = []
        if step == self.tagged_step:
            events.append(EventLogEntry(step, time.monotonic(), self.label, self.actionable))
        if step == self.speech_step:
            self.pending_utterances.append({"text": self.speech, "actionable": self.actionable,
                                            "new_goal": "label unavailable to the observer"})
            events.append(EventLogEntry(step, time.monotonic(), self.label, self.actionable))
        return events

    def pop_utterances(self):
        utterances, self.pending_utterances = self.pending_utterances, []
        return utterances

    def target_world_pos(self):
        return np.array([self.arm.sim.steps * 0.05 * self.arm.speed, 0, 0.065])

    def target_displacement_since_last(self):
        return self.target_world_pos()[0]

    def mark_observed(self):
        pass


@pytest.fixture
def fingers_still():
    sys.modules["rua_harness.benches"].arm.FINGERS_STILL = 0.02


def run(arm, facts, *, monitor_mode="exec_aware", tracker_mode="fuse", hz=20, language="</silence>",
        polling="clean_fixed", monitor_interval=10, length=57):
    active = TrackingMonitor(tracker_mode, hz)
    observer = LiveObserver(monitor_mode, task_text="Pick up the blue block.")
    requests = []

    def post(messages):
        requests.append(messages[-1])
        return language if "[HUMAN]" in messages[-1]["content"][0]["text"] else "</silence>"

    observer._post_chat = post
    bbox = arm.scene.frame(0, roi=True).roi.xyxy
    visual_input = AgentViewInput("episode", "blue block", bbox)
    log = []
    metrics = install_interruptible_arm(
        arm, facts, observer, monitor_interval, polling_mode=polling, record=log.append, observer_target="blue block",
        tracking=active, tracking_input=visual_input,
    )
    result = follow(arm, length)
    return result, log, metrics, requests, observer


@pytest.mark.parametrize(("mode", "hz", "expected"), [
    ("shadow", 20, 16), ("shadow", 2, 40), ("fuse", 20, 16), ("fuse", 2, 40),
])
def test_shadow_and_fuse_trajectory_and_camera_cadence(fingers_still, mode, hz, expected):
    arm = SensorArm()
    result, trace, _, _, _ = run(arm, OfflineLabels(arm), tracker_mode=mode, hz=hz)
    detection, = [entry for entry in trace if entry["kind"] == "detect"]
    assert detection["source"] == "tracker" and detection["sim_step"] == expected
    assert detection["target"] == "blue block" and detection["direction_xy"][0] > 0.98
    ticks = [entry["sim_step"] for entry in trace if entry["kind"] == "tracker_tick"]
    assert ticks[0] == 0 and all(b - a == 20 // hz for a, b in zip(ticks, ticks[1:]))
    assert len(arm.sim.frames) == len(set(arm.sim.frames))
    if mode == "fuse":
        actual, = [entry for entry in trace if entry["kind"] == "preempt"]
        assert actual["sim_step"] == expected and actual["source"] == "tracker"
        assert result["preempted"] and result["preempt_reason"] == "object_moved" and result["settled"] == 5
        assert result["preempt_guidance_data"] == actual["guidance_data"]
        assert json.loads(result["preempt_guidance"].split(". ", 1)[1])["displacement_m"] >= 0.03
    else:
        assert not result["preempted"] and result["steps"] == 57
        assert not any(entry["kind"] == "preempt" for entry in trace)


@pytest.mark.parametrize(("scenario", "language", "reason"), [
    ("human_bargein", "</response> Stopping. </delegation> [PREEMPT:human_redirect] Stop the arm.", "human_redirect"),
    ("human_bargein", "</response> Changing. </delegation> [PREEMPT:goal_switch] Pick up the red cup.", "goal_switch"),
    ("human_distractor", "</response> Thanks, continuing.", None),
    ("human_distractor", "</response> Something moved. </delegation> [PREEMPT:object_moved] Replan.", None),
    ("human_bargein", "</response> Stopping. </delegation> [PREEMPT:hazard] Hold position.", "hazard"),
])
def test_held_object_does_not_gate_voice(fingers_still, scenario, language, reason):
    arm = SensorArm(speed=0.08, holding=True)
    manager = OfflineLabels(arm, scenario=scenario, label=scenario, speech_step=7, speech="Live speech.",
                            actionable=reason is not None)
    result, log, metrics, requests, observer = run(arm, manager, language=language)
    ticks = [entry for entry in log if entry["kind"] == "tracker_tick"]
    assert ticks and all(entry["holding"] and entry["gated"] and not entry["eligible"] for entry in ticks)
    assert not any(entry["kind"] == "detect" for entry in log)
    assert any("[HUMAN] Live speech." in msg["content"][0]["text"] for msg in requests)
    assert all("label unavailable" not in msg["content"][0]["text"] for msg in requests)
    if reason is None:
        assert not result["preempted"]
        if "object_moved" in language:
            tick, = [entry for entry in log if entry.get("reason") == "object_moved"]
            assert tick["decision_eligible"] is False and metrics.speaks_without_preempt == 0
        else:
            assert metrics.speaks_without_preempt == 1
    else:
        assert result["preempt_reason"] == reason
        if reason != "hazard":
            assert observer.task_text == result["preempt_guidance"]


def test_pending_transcript_has_priority_on_a_tracker_only_tick(fingers_still):
    arm = SensorArm()
    facts = OfflineLabels(arm, label="human_bargein", speech_step=16, speech="Stop.")
    reply = "</response> Stopping. </delegation> [PREEMPT:human_redirect] Stop the arm."
    result, trace, _, _, _ = run(arm, facts, language=reply)
    assert result["preempt_reason"] == "human_redirect"
    tick, = [entry for entry in trace if entry["kind"] == "monitor_tick" and entry["action"] == "PREEMPT"]
    assert tick["sim_step"] == 16
    assert any(entry["kind"] == "detect" and entry["sim_step"] == tick["sim_step"] for entry in trace)


def test_between_frames_gripper_transition_is_latched(fingers_still):
    arm = SensorArm(speed=0.08, transition=(13, 14))
    _, trace, _, _, _ = run(arm, OfflineLabels(arm), hz=2)
    ticks = {entry["sim_step"]: entry for entry in trace if entry["kind"] == "tracker_tick"}
    assert ticks[20]["gated"] and not ticks[20]["gripper_transition"]
    assert ticks[30]["eligible"] and not ticks[30]["gated"]
    assert not any(entry["kind"] == "detect" and entry["sim_step"] < 50 for entry in trace)


def test_clean_fixed_two_hz_shares_the_global_tick_after_roi_bootstrap(fingers_still):
    arm = SensorArm(speed=0)
    arm.sim.steps = 3
    _, trace, _, _, _ = run(arm, OfflineLabels(arm), tracker_mode="shadow", hz=2, length=20)
    assert [row["sim_step"] for row in trace if row["kind"] == "tracker_tick"] == [3, 10, 20]
    assert [row["sim_step"] for row in trace if row["kind"] == "monitor_tick"] == [10, 20]
    assert arm.sim.frames == [3, 10, 20]


def test_static_shadow_keeps_the_original_open_loop_controller(fingers_still):
    arm = SensorArm(speed=0)
    upstream = {"reached": True, "steps": 25}

    def original(path, start, guard, strain):
        for item in path:
            arm.step(item)
        return upstream

    arm.follow = original
    facts = OfflineLabels(arm, scenario="static")
    result, trace, _, _, _ = run(arm, facts, monitor_mode="none", tracker_mode="shadow", hz=2, length=25)
    assert result is upstream and arm.sim.steps == 25
    assert [entry["sim_step"] for entry in trace] == [0, 10, 20]
    assert all(entry["kind"] == "tracker_tick" and entry["eligible"] for entry in trace)


@pytest.mark.parametrize("polling", ["clean_fixed", "upstream_exact"])
def test_relabel_ground_truth_with_fixed_sensors_and_audio(fingers_still, polling):
    runs = []
    for mode, label, actionable, tag_step in [
        ("moving_target", "object_moved", True, 8), ("static", "hazard", False, 12),
    ]:
        arm = SensorArm()
        facts = OfflineLabels(arm, scenario=mode, label=label, actionable=actionable,
                              speech_step=8, speech="Good progress.", tagged_step=tag_step)
        result, trace, _, requests, observer = run(arm, facts, language="</response> Thanks.",
                                                    polling=polling, monitor_interval=4)
        omit = ("monotonic_s", "sample_monotonic_s", "render_ms", "adapter_ms", "tracker_ms")
        decisions = [
            {k: v for k, v in item.items() if k not in omit}
            for item in trace if item["kind"] not in ("ground_truth", "moving_sample")
        ]
        runs.append((arm.sim.frames, decisions, result["preempt_guidance_data"], requests, observer.task_text))
    assert runs[0] == runs[1]


def test_early_fuse_detection_scored_against_motion_during_safe_settle(tmp_path, fingers_still):
    arm = SensorArm()
    result, trace, _, _, _ = run(arm, OfflineLabels(arm), monitor_mode="none")
    base = episode(tmp_path, samples=(), observer="none")
    path = base / "rt_trace.jsonl"
    start, end = map(json.loads, path.read_text().splitlines())
    start.update(tracker_mode="fuse", tracker_hz=20, target="evaluation-object", target_label="blue block")
    end.update(sim_step=arm.sim.steps, monotonic_s=time.monotonic())
    path.write_text("".join(json.dumps(item) + "\n" for item in [start, *trace, end]))
    scored = score_episode(base)
    assert result["settled"] == 5
    assert (scored["first_event_step"], scored["first_detection_step"]) == (18, 16)
    assert scored["early_lead_s"] == scored["intervention_lead_s"] == 0.1
    assert scored["first_event_hit"] and scored["tracker_first_hit"]
    assert scored["matched_interventions"] == 1 and scored["false_stop_ticks"] == 0


@pytest.mark.parametrize(("mode", "system_fpr"), [("shadow", (0, 1)), ("fuse", (1, 2))])
def test_offline_fpr_uses_effective_interventions_and_deduplicates_ticks(tmp_path, mode, system_fpr):
    rows = [row("tracker_tick", 1, primitive_id=1, eligible=True), action(1, decision="SILENT"),
            row("tracker_tick", 2, primitive_id=1, eligible=False),
            row("tracker_tick", 3, primitive_id=1, eligible=True),
            {**action(3, kind="detect"), "source": "tracker"}]
    if mode == "fuse":
        rows.append({**action(3, kind="preempt"), "source": "tracker"})
    base = episode(tmp_path, scenario="static", samples=rows)
    path = base / "rt_trace.jsonl"
    trace = [json.loads(line) for line in path.read_text().splitlines()]
    trace[0].update(tracker_mode=mode, tracker_hz=20)
    path.write_text("".join(json.dumps(item) + "\n" for item in trace))
    report = summarize([score_episode(base)])
    assert (report["clean_tick_fpr"]["numerator"], report["clean_tick_fpr"]["denominator"]) == system_fpr
    assert report["tracker_clean_tick_fpr"]["value"] == 0.5
    assert report["tracker_clean_episode_fpr"]["value"] == 1
    assert report["clean_episode_fpr"]["value"] == int(mode == "fuse")


def test_manual_box_is_half_open_and_stale_host_boxes_are_rejected():
    arm = SensorArm()
    pack = arm.observe(["agentview"], robot_mask=False)
    adapter = AgentViewInput("episode")
    roi = TargetROI("block", (11, 15, 50, 65))
    assert adapter.offer_box(0, roi)
    arm.sim.steps = 1
    assert adapter.frame(arm.observe(["agentview"], False), 1, 0.05, RobotTelemetry(), needs_roi=True).roi is None
    assert adapter.offer_box(0, roi)
    assert adapter.frame(pack, 1, 0.0, RobotTelemetry(), needs_roi=True).roi == roi
    assert adapter.frame(pack, 1, 0.0, RobotTelemetry(), needs_roi=True).roi is None


def test_cli_rejects_oracle_fusion_and_exposes_both_cadences(monkeypatch):
    base = ["liverua-libero", "--python", "python", "--out", "out", "--api-base", "api", "--model", "model"]
    monkeypatch.setattr(sys, "argv", base + ["--tracker-mode", "fuse", "--observer-mode", "oracle"])
    with pytest.raises(SystemExit):
        runner.parse_args()
    monkeypatch.setattr(sys, "argv", base + ["--tracker-mode", "shadow", "--tracker-hz", "20"])
    args = runner.parse_args()
    assert (args.tracker_mode, args.tracker_hz) == ("shadow", 20)


@pytest.mark.parametrize("op", ["goto", "arc", "home"])
def test_runner_passes_tracker_spec_and_motion_preempt_to_frozen_planner(monkeypatch, tmp_path, op):
    env = {}
    bench = SimpleNamespace(check_module=lambda name: name, server_env=lambda *_: {})
    guide = {"delta_xy_m": [0.034, -0.001], "displacement_m": 0.034, "source": "rgbd_tracker"}
    log = []
    result = {"planned_steps": 25, "steps": 19, "settled": 5, "preempted": True,
              "preempt_reason": "object_moved", "preempt_guidance_data": guide,
              "preempt_guidance": json.dumps(guide)}

    class Host:
        def _call(self, name, **kwargs):
            assert name == op
            return {"result": result}

        def _goto(self, **kwargs):
            return self._call("goto", **kwargs)

        def _look(self, cam):
            assert cam == "agentview"

        def log(self, entry):
            log.append(entry)

    class Session:
        def __init__(self, *args, **kwargs):
            pass

        def result_fields(self, verdict):
            return {}

    class Episode:
        def __init__(self, session, settings, out):
            self.session = session
            self.rec = SimpleNamespace(dir=out / "episode")

        def run(self):
            child = bench.server_env()
            spec = json.loads(child["RT_TRACKER_SPEC_JSON"])
            assert spec == {"mode": "fuse", "hz": 20, "target": "blue block",
                            "bbox": [10, 20, 30, 40], "sam3_url": ""}
            assert child["RT_TRACE_PATH"] == str(self.rec.dir / "rt_trace.jsonl")
            assert self.session.result_fields({}) == {"tracker_mode": "fuse", "tracker_hz": 20}
            host = self.session.host_class()
            with pytest.raises(RuntimeError, match="object_moved") as failure:
                host._goto() if op == "goto" else host._call(op)
            assert '"delta_xy_m": [0.034, -0.001]' in str(failure.value)
            assert log[0]["guidance_data"] == guide and log[0]["fresh_frame"] is True and log[0]["sent"] == 14

    modules = {
        "rua_harness.benches": SimpleNamespace(session=bench),
        "rua_harness.benches.libero.host": SimpleNamespace(LiberoHost=Host),
        "rua_harness.benches.libero.session": SimpleNamespace(LiberoSession=Session),
        "rua_harness.kernel.host": SimpleNamespace(CallFailed=RuntimeError),
        "rua_harness.runtime.episode": SimpleNamespace(Episode=Episode,
                                                      Settings=SimpleNamespace(from_config=lambda cfg: cfg)),
    }
    for name, module in modules.items():
        monkeypatch.setitem(sys.modules, name, module)
    monkeypatch.setattr(runner.os, "environ", env)
    monkeypatch.setattr(sys, "argv", [
        "liverua-libero", "--python", sys.executable, "--out", str(tmp_path), "--api-base", "api", "--model", "model",
        "--tracker-mode", "fuse", "--tracker-hz", "20", "--tracker-target", "blue block",
        "--tracker-bbox", "10", "20", "30", "40",
    ])
    runner.main()


def test_colab_heldout_matrix_has_paired_negative_and_speed_arms(request):
    cfg = request.getfixturevalue("colab").cfg
    cases = {f"libero_{suite}_t{number}": {"injection_target": f"eval_obj_{number}",
                                          "visual_label": f"colored target for task {number}"}
             for suite in ("spatial", "object", "goal", "10") for number in (8, 9)}
    plan = {"cohort": "heldout", "seeds": [11, 12, 13, 14, 15], "tasks": cases}
    episodes = cfg.tracker_matrix(plan)
    assert len(episodes) == len({ep.id for ep in episodes}) == 160
    assert sum(ep.scenario == "static" for ep in episodes) == 40
    assert sum(ep.scenario == "human_distractor" for ep in episodes) == 40
    for speed in (0.045, 0.08):
        moving = [ep for ep in episodes if ep.speed == speed]
        assert len(moving) == 40
        flags = moving[0].flags()
        assert flags[flags.index("--observer-target") + 1] == moving[0].visual_label
        assert flags[flags.index("--target-obj") + 1] == moving[0].injection_target
    with pytest.raises(ValueError, match="task or target binding"):
        cfg.tracker_matrix({**plan, "cohort": "seen"})
