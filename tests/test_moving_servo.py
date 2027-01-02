"""CPU replay of recorded cells and closed-loop motion through the LIBERO RPCs."""

import importlib.util
import json
import sys
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
from test_phase3_fast_loop import RecordingArm, SensorSim

from liverua.benches.libero.fast_vision import FastExecution, VisionRequest, VisionResult
from liverua.benches.libero.terminal import mark_terminal_approaches, unpack_terminal
from liverua.eval.scorer import _candidate_summary, _grasp_candidates
from liverua.eval.tabletop import TARGET, pose, snapshot
from liverua.events import DynamicEventSpec
from liverua.interruptible import install_interruptible_arm
from liverua.observer import LiveObserver
from liverua.tracking import Calibration, RobotTelemetry
from liverua.tracking.geometry import finger_depth_exclusion, gripper_exclusion
from liverua.tracking.servo import DT, MAX_ALIGNMENT_STEPS, TerminalServo

ARCHIVE = json.loads((Path(__file__).parent / "fixtures/a100_moving_grasps.json").read_text())


class Plant(SensorSim):
    def __init__(self, speed, *, axis):
        super().__init__(35)
        self.speed, self.axis = speed, axis
        self.actual = pose(0.44, -0.12, 0.075)
        self.anchor = self.actual[:3, 3].copy()
        self.to_start = np.eye(4)
        self.closes = []

    def target(self):
        xyz = self.anchor.copy()
        xyz[self.axis] += self.steps * DT * self.speed
        xyz[2] = 0.01
        return xyz

    def tcp(self):
        return self.actual.copy()


class PlantArm(RecordingArm):
    def __init__(self, plant):
        super().__init__(None)
        self.sim = plant

    def step(self, command):
        self.sim.actual[:3, 3] += 0.8 * (command[1][:3, 3] - self.sim.actual[:3, 3])
        return super().step(command)

    def _lag(self, goal):
        return np.linalg.norm(self.sim.tcp()[:3, 3] - goal[:3, 3]), 0.


class BaseServer:
    def _reply(self, result):
        return {"result": result}

    def op_goto(self, goal, grip, dry_run, check, speed):
        start = self.sim.tcp()
        if dry_run:
            return self._reply({"moved": False})
        if grip is not None:
            self.robot.grip_goal = 1 - 2 * grip
        if np.linalg.norm(goal[:3, 3] - start[:3, 3]) < 0.01:
            path = [goal]
        else:
            # Smooth vertical descent with acceleration and speed below the pinned planner limits.
            path = []
            for u in np.linspace(0., 1., 13)[1:]:
                waypoint = goal.copy()
                waypoint[:3, 3] = start[:3, 3] + (goal[:3, 3] - start[:3, 3]) * u * u * (3 - 2 * u)
                path.append(waypoint)
        return self._reply(self.robot.follow(path, start))

    def op_gripper(self, opening):
        if opening <= 0.05:
            sim = self.sim
            sim.closes.append(float(np.linalg.norm(sim.tcp()[:2, 3] - sim.target()[:2])))
            sim.steps += 3
        return self._reply({"reached": True})


@pytest.fixture
def server_class(monkeypatch):
    harness = SimpleNamespace(DT=DT, VERY_FAR=(1, 1), ARRIVED=(0.01, 0.01), BLOCKED_STEPS=10,
                              SETTLE_STEPS=8, FINGERS_STILL=0.001, MIN_SPEED=0.01, ARM_SPEED=0.25, ARM_ACCEL=1.)
    for name, module in {
        "rua_harness.benches": SimpleNamespace(arm=harness),
        "rua_harness.benches.armserver": SimpleNamespace(Refused=ValueError, prepare=None, main=None),
        "rua_harness.benches.libero.server": SimpleNamespace(Server=BaseServer),
    }.items():
        monkeypatch.setitem(sys.modules, name, module)
    import liverua.benches.libero

    path = Path(liverua.benches.libero.__file__).parent / "server.py"
    spec = importlib.util.spec_from_file_location("route_b_test_server", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.InterruptibleLiberoServer


def instrument(server_class, *, mode="full", speed=0.08, scenario="moving_target", axis=0, target=TARGET):
    server = server_class()
    server.sim = Plant(speed, axis=axis)
    server.robot = PlantArm(server.sim)
    server.trace = True
    trace = []
    server._record = trace.append
    server.tracker_target = TARGET
    server._check_servo_pose = lambda site: (0.16 < site[0, 3] < 0.78 and site[2, 3] >= 0.005)
    server.event_mgr = SimpleNamespace(spec=DynamicEventSpec(mode=scenario, speed=speed),
                                       target_world_pos=server.sim.target, target_name="bound_bowl",
                                       moving_active=scenario == "moving_target",
                                       on_control_step=lambda *args, **kwargs: [], pending_utterances=[])
    vision = SimpleNamespace(wait_for_sample=lambda step: None, invalidate=lambda *a, **k: None, close=lambda: None)
    fast = FastExecution(mode, vision) if mode != "off" else None
    server.fast = fast

    def sample():
        step = server.sim.steps
        primitive = fast.primitive_id
        xyz = server.sim.target()
        vx = (speed, 0.) if axis == 0 else (0., speed)
        latest = snapshot(step, tuple(xyz[:2]), speed=vx, target=target)
        latest = replace(latest, observation=replace(latest.observation, primitive_id=primitive))
        packet = VisionRequest(fast.command_epoch, step, primitive, step * DT, {}, RobotTelemetry(), 0.)
        drift = SimpleNamespace(eligible=True, gated=False, delta_xy_m=(), displacement_m=0., event=None)
        return VisionResult(packet, latest, drift, 0., 0.), ()

    vision.take = sample
    install_interruptible_arm(server.robot, server.event_mgr, LiveObserver(mode="none"), record=trace.append,
                              fast=fast)
    return server, trace


def drive(server, code, **setup):
    def goto(xyz=None, *, by=None, grip=None, speed=None, dry_run=False, **_):
        marked, grip = unpack_terminal(grip)
        if grip == "open":
            grip = 1.
        goal = server.sim.tcp()
        if xyz is not None:
            goal[:3, 3] = xyz
        if by is not None:
            goal[:3, 3] += by
        out = server.op_goto(goal, grip, dry_run, speed=speed, ast_marked=marked)["result"]
        return SimpleNamespace(ok=out.get("reached", False))

    def gripper(value):
        opening = {"close": 0., "open": 1.}.get(value, value)
        server.op_gripper(opening)
        return SimpleNamespace(holding=False)

    env = {"robot": SimpleNamespace(goto=goto, gripper=gripper, look=lambda *a, **k: None,
                                    state=lambda: None, to_world=lambda *a, **k: None),
           "np": np, **setup}
    exec(compile(mark_terminal_approaches(code), "<planner cell>", "exec"), env)


@pytest.mark.parametrize("speed", (0.045, 0.08))
@pytest.mark.parametrize("cross_cell", (False, True))
def test_moving_target_intercept(server_class, speed, cross_cell):
    code = "r = robot.goto((0.44, -0.12, 0.026), grip='open')"
    close = "if r.ok:\n    robot.close_gripper()"
    results = {}
    for mode in ("off", "full", "feedback_only", "lead_only"):
        server, trace = instrument(server_class, mode=mode, speed=speed, axis=1)
        try:
            if cross_cell:
                drive(server, code)
                drive(server, "robot.gripper('close')")
            else:
                drive(server, code + "\n" + close)
            candidates = _candidate_summary(_grasp_candidates(trace))
            ticks = [r for r in trace if r["kind"] == "servo_tick"]
            results[mode] = (server.sim.closes, candidates, ticks)
        finally:
            if server.fast is not None:
                server.fast.close()
    off, full = results["off"], results["full"]
    print(f"{speed=} {cross_cell=} off={[round(e*1000, 1) for e in off[0]]} mm "
          f"full={[round(e*1000, 1) for e in full[0]]} mm "
          f"rejects={ {mode: row[1]['reject_reasons'] for mode, row in results.items()} }")
    assert off[0][0] > (0.075 if speed == 0.045 else 0.130)
    assert full[0] and full[0][0] < 0.025
    assert full[1]["terminal_approach"] == 1 and full[1]["servo_engage"] == 1
    assert full[1]["servo_ticks"] > 0 and full[1]["close_measurements"]["pre_close_tcp_xy_mm"] == 1
    assert sum(row["alignment"] for row in full[2]) <= MAX_ALIGNMENT_STEPS + 1
    intercepts = {mode: [r["intercept_xy_m"] for r in row[2] if r["intercept_xy_m"] is not None]
                  for mode, row in results.items()}
    assert intercepts["full"][0] != intercepts["feedback_only"][0]
    assert len(set(intercepts["lead_only"])) == 1
    assert len(set(intercepts["full"])) > 1 and len(set(intercepts["feedback_only"])) > 1


@pytest.mark.parametrize("scenario", ("static", "human_distractor", "human_bargein"))
def test_other_scenarios_use_nominal_motion(server_class, scenario):
    server, trace = instrument(server_class, scenario=scenario)
    try:
        drive(server, "robot.goto((0.44, -0.12, 0.026), grip='open')\nrobot.gripper('close')")
        assert not any(row["kind"] in {"terminal_approach", "servo_tick", "servo_engage"} for row in trace)
        assert [r["reject_reason"] for r in trace if r["kind"] == "grasp_candidate"][0] == "scenario"
        assert len(server.sim.closes) == 1
    finally:
        server.fast.close()


@pytest.mark.parametrize("case", ARCHIVE, ids=lambda item: item["case"])
def test_recorded_first_grasp_reaches_terminal_follow(server_class, case):
    server, trace = instrument(server_class, speed=0.045, axis=1)
    # Bind variables carried over from earlier cells. Adopt the recorded approach point
    # as the synthetic plant's initial XY so the fixture tests recognition and dispatch.
    xyz = np.array([0.64, 0.23, 0.025])
    nominal_goto = server.op_goto

    def reposition(goal, *args, **kwargs):
        server.sim.anchor[:2] = goal[:2, 3]
        server.sim.actual[:2, 3] = goal[:2, 3]
        return nominal_goto(goal, *args, **kwargs)

    server.op_goto = reposition
    try:
        drive(server, case["code"], grasp=xyz, grasp_xyz=xyz, target=SimpleNamespace(center=(0.64, 0.268, 0.025)))
        assert any(row["kind"] == "terminal_approach" and row["ast_marked"] for row in trace)
        assert any(row["kind"] == "servo_engage" for row in trace)
    finally:
        server.fast.close()



@pytest.mark.parametrize("case", ARCHIVE, ids=lambda item: item["case"])
def test_recorded_tracker_measurement_must_match_target_and_control_time(case):
    archived = case["tracker_sample"]
    measured = np.array(archived["xyz"])
    goal = pose(measured[0], measured[1] - 0.12, 0.025)
    servo = TerminalServo("full", archived["target"], 0, 1, goal, speed=0.25, acceleration=1.,
                          check_pose=lambda site: True, moving=True)
    raw = snapshot(archived["step"], tuple(measured[:2]), target=archived["target"],
                   confidence=archived["confidence"], p_world=tuple(measured))
    at_entry = servo.step(goal, goal, goal, now_s=case["approach_step"] * DT, reach_close_s=0.2,
                          snapshot=raw, robot=RobotTelemetry())
    age = (case["approach_step"] - archived["step"]) * DT
    assert at_entry.engaged == (0 <= age <= 0.100000001)
    at_sample = servo.step(goal, goal, goal, now_s=archived["step"] * DT, reach_close_s=0.2,
                           snapshot=raw, robot=RobotTelemetry())
    assert at_entry.engaged or at_sample.engaged


def test_missing_bound_target_aborts_close(server_class):
    server, trace = instrument(server_class, target="plate")
    try:
        drive(server, "robot.goto((0.44, -0.12, 0.026))\nrobot.gripper('close')")
        assert not server.sim.closes
        assert not any(row["kind"] == "servo_engage" for row in trace)
        assert _candidate_summary(_grasp_candidates(trace))["reject_reasons"] == {"servo_target_mismatch": 1}
    finally:
        server.fast.close()



def test_depth_mask_preserves_the_rgbd_target_between_the_fingers():
    calibration = Calibration(320, 320, 48, 48, np.eye(4))
    axes = ((1., 0., 0.), (0., 1., 0.), (0., 0., 1.))
    robot = RobotTelemetry((0., 0., 0.7), -1., 0.08, tool_axes=axes)
    depth = np.full((96, 96), 0.7, dtype=np.float32)
    mask = finger_depth_exclusion(depth, calibration, robot)
    assert gripper_exclusion(depth.shape, calibration, robot, 0.045)[48, 48]
    assert not mask[48, 48]
    assert mask[70, 48] and mask[26, 48]
    depth[70, 48] = 0.76
    assert not finger_depth_exclusion(depth, calibration, robot)[70, 48]
