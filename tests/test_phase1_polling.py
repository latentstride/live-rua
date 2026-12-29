"""CPU contracts for the live control wrapper and its observer inputs."""

from __future__ import annotations

import copy
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from liverua.events import DynamicEventManager, DynamicEventSpec, EventLogEntry
from liverua.interruptible import install_interruptible_arm
from liverua.observer import LiveObserver, ObserverDecision


class Sim:
    def __init__(self, step=0):
        self.steps = step
        self.over = False
        self.frames = []

    def arm_joints(self):
        return np.zeros(7)

    def observe(self, cams, robot_mask):
        assert cams == ["agentview"] and robot_mask is False
        self.frames.append(self.steps)
        return {"images": {"agentview": np.full((8, 8, 3), self.steps, np.uint8)}}

    def tcp(self):
        tcp = np.eye(4)
        tcp[0, 3] = self.steps / 100
        return tcp

    def finger_width(self):
        return 0.05


class Arm:
    def __init__(self, step=0, rest=True):
        self.sim = Sim(step)
        self.integral = np.zeros(7)
        self.elbow = SimpleNamespace(margin=lambda bend: 0.0)
        self.grip_goal = 0
        self.rest = rest
        self.hold = None

    def follow(self, path, start, guard=True, strain=True):
        raise AssertionError("expected the wrapped follow")

    def step(self, _):
        self.sim.steps += 1
        return True

    def arm_command(self, *poses):
        return poses

    def bend(self):
        return 0

    def _stretching(self, margin):
        return False, margin

    def straining(self):
        return False

    def _lag(self, pose):
        return 0, 0

    def _not_keeping_up(self, *args):
        return False

    def site_now(self):
        return None, self.sim.tcp()

    def resting(self):
        return self.rest


@pytest.fixture(autouse=True)
def harness(monkeypatch):
    arm = SimpleNamespace(DT=0.05, VERY_FAR=(1, 1), ARRIVED=(0.01, 0.01), BLOCKED_STEPS=10, SETTLE_STEPS=0)
    monkeypatch.setitem(sys.modules, "rua_harness.benches", SimpleNamespace(arm=arm))


def follow(arm: Arm, length: int) -> dict:
    return arm.follow([np.eye(4)] * length, np.eye(4))


def manager_for(arm, actionable, fired_step):
    manager = DynamicEventManager(arm.sim, DynamicEventSpec(
        mode="human_bargein" if actionable else "human_distractor", trigger_step=7,
        utterance="Keep the current target.", new_goal="offline truth only",
    ))
    control = manager.on_control_step

    def tagged(step, tcp_world=None):
        events = control(step, tcp_world)
        if step == fired_step:
            events.append(EventLogEntry(step, 0.0, "synthetic_label", actionable))
        return events

    manager.on_control_step = tagged
    return manager


@pytest.mark.parametrize("mode", ("exec_aware", "naive_joyai", "binary_stop", "binary_stop_fwd", "decoupled_vcd"))
def test_clean_fixed_invariant_to_ground_truth(mode):
    def run(actionable, fired_step):
        arm = Arm(step=3)
        observer = LiveObserver(mode=mode, vcd_threshold=0.5)
        packets, model_requests, updates = [], [], []
        real_observe, real_update = observer.observe, observer.apply_preempt_update

        def capture(**kwargs):
            packets.append({**kwargs, "rgb_frame": kwargs["rgb_frame"].tolist()})
            return real_observe(**kwargs)

        def post(messages):
            model_requests.append(copy.deepcopy(messages))
            return "</response> Ready. </delegation> [PREEMPT:object_moved] Check again." if len(model_requests) == 3 else "</silence>"

        def update(decision, *, event_mode):
            updates.append(event_mode)
            return real_update(decision, event_mode=event_mode)

        observer.observe = capture
        observer._post_chat = post
        observer.apply_preempt_update = update
        recorder = []
        metrics = install_interruptible_arm(
            arm, manager_for(arm, actionable, fired_step), observer, 5,
            polling_mode="clean_fixed", record=recorder.append,
        )
        follow(arm, 6)
        follow(arm, 12)
        decisions = [(row["sim_step"], row["action"], row["reason"]) for row in metrics.preempt_log
                     if row.get("kind") == "monitor_tick"]
        return arm.sim.frames, packets, model_requests, decisions, updates, recorder

    truth_a = run(True, 6)
    truth_b = run(False, 8)
    assert truth_a[:-1] == truth_b[:-1]
    assert truth_a[0] == ([5, 10, 15, 20] if mode == "decoupled_vcd" else [5, 10, 15])
    assert truth_a[1][1]["utterances"] == [{"text": "Keep the current target."}]
    assert all(packet["oracle_signal"] is None for packet in truth_a[1])
    assert [item["sim_step"] for item in truth_a[-1] if item.get("event_type") == "synthetic_label"] == [6]
    assert all(mode == "" for mode in truth_a[-2])


def test_upstream_exact_still_event_wakes_and_resets_grid_each_primitive():
    arm = Arm(step=3)
    observer = LiveObserver(mode="exec_aware")
    observer.observe = lambda **kwargs: ObserverDecision("SILENT", latency_ms=1.5)
    metrics = install_interruptible_arm(arm, manager_for(arm, True, 6), observer, 5)
    follow(arm, 6)
    follow(arm, 7)
    assert arm.sim.frames == [6, 7, 8, 14]
    payload = metrics.to_dict()
    assert "polling_mode" not in payload
    assert payload["total_monitor_calls"] == 4
    assert payload["observer_latency_ms_p50"] == 1.5
    assert [row["sent"] for row in payload["preempt_log"]] == [3, 4, 5, 5]


@pytest.mark.parametrize("mode", ("oracle", "oracle_sem"))
@pytest.mark.parametrize("polling", ("clean_fixed", "upstream_exact"))
def test_oracle_and_oracle_sem_human_closed_loop(mode, polling):
    arm = Arm(rest=False)
    speech = "Put the bowl behind the plate"
    manager = DynamicEventManager(arm.sim, DynamicEventSpec(
        mode="human_bargein", trigger_step=3, utterance=speech, alt_obj="bowl", alt_dst="plate",
    ))
    observer = LiveObserver(mode=mode, task_text="Original goal")
    metrics = install_interruptible_arm(arm, manager, observer, 5, polling_mode=polling)
    result = follow(arm, 10)
    assert result["preempted"] and result["settled"] == 5 and result["steps"] == 8
    assert arm.sim.frames == [3]
    assert result["preempt_reason"] == "human_redirect"
    if mode == "oracle_sem":
        assert result["preempt_guidance"] == f"Structured human directive: {speech}. Re-localize target and replan."
        assert metrics.preempt_log[0]["raw"] == "[ORACLE_SEM_PREEMPT]"
    else:
        assert result["preempt_guidance"] == speech
        assert metrics.preempt_log[0]["raw"] == "[ORACLE_PREEMPT]"
    assert observer.task_text == result["preempt_guidance"]


@pytest.mark.parametrize("mode", ("oracle", "oracle_sem"))
def test_oracles_only_speak_for_nonactionable_speech(mode):
    arm = Arm()
    observer = LiveObserver(mode=mode)
    manager = DynamicEventManager(arm.sim, DynamicEventSpec(mode="human_distractor", trigger_step=3))
    metrics = install_interruptible_arm(arm, manager, observer, polling_mode="clean_fixed")
    result = follow(arm, 9)
    assert not result["preempted"]
    assert metrics.speaks_without_preempt == 1


@pytest.mark.parametrize("mode", ("oracle", "oracle_sem"))
def test_oracles_stop_for_physical_scene_change(mode):
    arm = Arm()
    observer = LiveObserver(mode=mode)
    manager = DynamicEventManager(arm.sim, DynamicEventSpec(mode="sudden_shift"))
    manager._obj_name = "test_bowl"
    manager.target_displacement_since_last = lambda: 0.12
    manager.on_control_step = lambda step, **kwargs: [EventLogEntry(step, 0.0, "sudden_shift", True)] if step == 3 else []
    recorded = []
    install_interruptible_arm(arm, manager, observer, polling_mode="clean_fixed", record=recorded.append)
    result = follow(arm, 9)
    assert result["preempt_reason"] == "object_moved"
    assert "test bowl shifted by ~12 cm" in result["preempt_guidance"]
    assert recorded[-1]["target"] == "test_bowl"
