"""Deterministic 20 Hz tabletop plant and the LIBERO adapter's safety contract."""

import ast
import inspect
import sys
from dataclasses import replace
from threading import Event
from time import perf_counter
from types import SimpleNamespace

import numpy as np
import pytest
from test_phase1_polling import Arm, Sim

from liverua.benches.libero import fast_vision, terminal
from liverua.events import DynamicEventManager, DynamicEventSpec
from liverua.interruptible import install_interruptible_arm
from liverua.observer import LiveObserver, ObserverDecision
from liverua.tracking import RobotTelemetry, TrackObservation
from liverua.tracking import servo as servo_module
from liverua.tracking import velocity as velocity_module
from liverua.tracking.contracts import PositionSample
from liverua.tracking.servo import DT, FAST_LOOP_MODES, EpochGate, ServoSnapshot, TerminalServo
from liverua.tracking.velocity import VelocityEstimate, VelocityEstimator

TARGET = "tabletop block"
GRIP_TOL_M = 0.018


def pose(x=0.43, y=-0.12, z=0.08):
    matrix = np.eye(4)
    matrix[:3, :3] = ((0., -1., 0.), (1., 0., 0.), (0., 0., 1.))
    matrix[:3, 3] = (x, y, z)
    return matrix


def snapshot(step, xy, *, speed=(0.045, 0.), epoch=0, track_id=1, **obs_fields):
    xyz = (*xy, 0.08)
    fields = dict(target=TARGET, p_world=xyz, confidence=0.95, occluded=False, age_s=0.,
                  needs_reacquire=False, track_id=track_id)
    fields.update(obs_fields)
    obs = TrackObservation("ep", 1, step * DT, **fields)
    fit = VelocityEstimate(xyz, (*speed, 0.), 0.001, 0.005, 8, 0., 0.95, "ok")
    return ServoSnapshot(epoch, step, obs, fit)


def workspace(candidate):
    xyz = candidate[:3, 3]
    return bool(np.all((xyz >= (0.16, -0.35, 0.07)) & (xyz <= (0.70, 0.16, 0.35))))


def controller(mode, goal=None, check=workspace):
    return TerminalServo(mode, TARGET, 0, 1, pose() if goal is None else goal,
                         speed=0.25, acceleration=1., check_pose=check)


def command(servo, observation, *, step=10, robot=RobotTelemetry(), goal=None, reach_close=0.15):
    nominal = pose() if goal is None else goal
    return servo.step(nominal, nominal, nominal, now_s=step * DT, reach_close_s=reach_close,
                      snapshot=observation, robot=robot)


def tabletop_run(delay, mode, speed, seed):
    """Only the sensor function and offline grader can see the plant's object trajectory."""
    rng = np.random.default_rng(seed)
    heading = seed * np.pi / 4
    drift = speed * np.array((np.cos(heading), np.sin(heading)))
    origin = np.array((0.43, -0.12))
    estimator = VelocityEstimator()
    history = []
    actual_step = 0

    def ground_position(tick):
        return origin + tick * DT * drift

    def sample_camera():
        t = actual_step * DT
        xy = ground_position(actual_step) + rng.normal(0., 0.0007, 2)
        history.append(PositionSample(t, (*xy, 0.08), 0.95))
        return replace(snapshot(actual_step, xy), velocity=estimator.update(history[-11:], t))

    latest = sample_camera()
    frozen_plan = latest.observation.p_world[:2]
    release = int(delay / DT)
    # Position sensing and object motion continue while the slow planner is blocked.
    for actual_step in range(1, release + 1):
        previous, latest = latest, sample_camera()
    plan_xy = frozen_plan if seed % 4 == 0 else latest.observation.p_world[:2]
    goal = pose(*plan_xy)
    initial = pose(*plan_xy, 0.095)
    # Six path waypoints with endpoint ramps and two gripper ticks to contact.
    path = [pose(*plan_xy, 0.095 - 0.015 * share) for share in (0.06, 0.20, 0.40, 0.62, 0.84, 1.)]
    servo = controller(mode, goal, check=lambda p: abs(p[0, 3] - origin[0]) < 0.32
                       and abs(p[1, 3] - origin[1]) < 0.32 and 0.07 <= p[2, 3] <= 0.35)
    tcp = initial.copy()
    last_offset = np.zeros(2)
    close_ticks = 2
    errors, timings = [], []
    for i, nominal in enumerate(path):
        before = path[i - 1] if i else initial
        after = path[min(i + 1, len(path) - 1)]
        started = perf_counter()
        decision = servo.step(nominal, before, after, now_s=actual_step * DT,
                              reach_close_s=(len(path) - i + close_ticks) * DT, snapshot=previous,
                              robot=RobotTelemetry(tuple(tcp[:3, 3]), -1.))
        timings.append((perf_counter() - started) * 1000.)
        if decision.fallback:
            return [], False, timings, decision.fallback
        np.testing.assert_array_equal(decision.pose[:3, :3], nominal[:3, :3])
        assert decision.pose[2, 3] == nominal[2, 3]
        assert np.linalg.norm(np.asarray(decision.offset_xy) - last_offset) <= 0.004000001
        assert np.linalg.norm(decision.pose[:3, 3] - tcp[:3, 3]) <= 0.25 * DT + 1e-9
        last_offset = np.asarray(decision.offset_xy)
        tcp = decision.pose
        actual_step += 1
        previous, latest = latest, sample_camera()
    # Once closing starts the arm holds. Ground truth belongs to the grader.
    for i in range(close_ticks + 1):
        if 0 < close_ticks - i <= 2:
            errors.append(np.linalg.norm(tcp[:2, 3] - ground_position(actual_step)))
        if i < close_ticks:
            actual_step += 1
    assert actual_step == release + len(path) + close_ticks
    return errors, np.linalg.norm(tcp[:2, 3] - ground_position(actual_step)) <= GRIP_TOL_M, timings, None


@pytest.mark.parametrize("delay", (1, 2, 3))
def test_paired_grasp_with_independent_planner_delay(delay):
    results = {}
    for mode in FAST_LOOP_MODES:
        cases = [tabletop_run(delay, mode, speed, seed) for speed in (0.045, 0.08) for seed in range(8)]
        errors = [err for report in cases for err in report[0]]
        p90 = float(np.percentile(errors, 90)) * 1000 if errors else float("nan")
        successes = sum(report[1] for report in cases)
        fallbacks = [report[3] for report in cases if report[3]]
        results[mode] = p90, successes, fallbacks
        print(f"delay={delay}s {mode}: XY p90={p90:.2f} mm n={len(errors)}, "
              f"success={successes}/{len(cases)}, holds={fallbacks}")
    assert not results["off"][2]
    assert results["full"][2] == ["path_deviation"] * 4
    assert results["full"][1] >= results["lead_only"][1] >= results["feedback_only"][1] > results["off"][1]
    assert results["full"][0] < results["off"][0]


def test_ablation_horizon_latency_and_fresh_feedback():
    first = snapshot(9, (0.43, -0.12))
    second = snapshot(10, (0.43225, -0.12))
    next_intercepts = {}
    for mode, requested in (("feedback_only", 0.43), ("lead_only", 0.448), ("full", 0.448)):
        servo = controller(mode)
        initial = command(servo, first, reach_close=0.39)
        assert initial.intercept_xy == pytest.approx((requested, -0.12))
        update = command(servo, second, step=11)
        assert max(abs(x) for x in update.offset_xy) <= 0.008
        next_intercepts[mode] = update.intercept_xy[0]
    assert next_intercepts == pytest.approx(dict(feedback_only=0.43225, lead_only=0.448, full=0.44125))


def test_staleness_and_mismatch_three_tick_guard():
    servo = controller("feedback_only")
    old = snapshot(8, (0.439, -0.12))
    assert command(servo, old).engaged  # Exactly 100 ms is allowed.
    assert command(servo, old, step=11).fallback == "stale_observation"
    for mismatch in (None, snapshot(10, (0.435, -0.12), target="other"),
                     snapshot(10, (0.435, -0.12), confidence=0.2),
                     snapshot(10, (0.435, -0.12), epoch=1),
                     snapshot(10, (0.435, -0.12), track_id=2)):
        servo = controller("feedback_only")
        assert command(servo, snapshot(10, (0.439, -0.12))).engaged
        assert command(servo, mismatch).fallback is None
        assert command(servo, mismatch, step=11).fallback is None
        stopped = command(servo, mismatch, step=12)
        assert stopped.fallback == "target_mismatch" and stopped.offset_xy == (0., 0.)
        assert command(servo, snapshot(13, (0.439, -0.12)), step=13).fallback == "target_mismatch"


@pytest.mark.parametrize("reason", ("velocity_uncertain", "velocity_reversal", "velocity_residual_jump",
                                    "path_deviation", "workspace_ik", "motion_limits"))
def test_fail_closed(reason):
    observation = snapshot(10, (0.435, -0.12))
    checker = workspace
    if reason == "velocity_uncertain":
        observation = replace(observation, velocity=replace(observation.velocity, uncertainty_m_s=0.026))
    elif reason.startswith("velocity_"):
        observation = replace(observation, velocity=replace(observation.velocity, status=reason[9:]))
    elif reason == "path_deviation":
        observation = snapshot(10, (0.468, -0.12))
    elif reason == "workspace_ik":
        def checker(site):
            return site[0, 3] <= 0.431

    servo = controller("full", check=checker)
    if reason == "motion_limits":
        nominal = pose()
        stopped = servo.step(nominal, pose(0.39), nominal, now_s=0.5, reach_close_s=0.15,
                             snapshot=observation, robot=RobotTelemetry())
    else:
        stopped = command(servo, observation)
    assert stopped.fallback == reason
    assert stopped.offset_xy == (0., 0.)
    np.testing.assert_array_equal(stopped.pose, pose())


@pytest.mark.parametrize("telemetry", (RobotTelemetry(holding=True), RobotTelemetry(gripper_transition=True),
                                       RobotTelemetry(gripper_goal=1.)))
def test_gripper_and_holding_takes_priority(telemetry):
    latest = snapshot(10, (0.440, -0.12))
    servo = controller("full")
    assert command(servo, latest, robot=telemetry).offset_xy == (0., 0.)
    assert command(servo, latest).engaged
    stopped = command(servo, latest, robot=telemetry)
    assert stopped.fallback == "gripper_frozen" and stopped.offset_xy == (0., 0.)


def test_offset_velocity_acceleration_and_callback_cost():
    timings = []
    for _ in range(15):
        servo = controller("feedback_only")
        actual = pose()
        last_delta = np.zeros(3)
        changes = []
        for i in range(17):
            latest = snapshot(i, (0.46, -0.12))
            t0 = perf_counter()
            decision = command(servo, latest, step=i)
            timings.append((perf_counter() - t0) * 1000.)
            diff = decision.pose[:3, 3] - actual[:3, 3]
            assert decision.fallback is None
            assert np.linalg.norm(diff) <= 0.004000001
            assert np.linalg.norm(diff - last_delta) <= DT**2 + 1e-9
            changes.append(decision.offset_xy[0])
            actual, last_delta = decision.pose, diff
        assert changes[-1] == pytest.approx(0.03, abs=0.001)
    p95 = np.percentile(timings, 95)
    print(f"servo callback additional p95={p95:.3f} ms, overrun={sum(t > 50 for t in timings)}/{len(timings)}")
    assert p95 <= 10


def test_epoch_fences_stale_and_duplicate_commands():
    gate = EpochGate()
    writes = []
    assert gate.accept(0, 1) and not gate.accept(0, 1)
    assert gate.write(0, 99, lambda: writes.append("first"))[0]
    next_epoch = gate.invalidate("human_redirect")
    assert next_epoch == 1 and gate.reason(0) == "human_redirect"
    assert not gate.accept(0, 2)
    assert not gate.write(0, 100, lambda: writes.append("stale"))[0]
    assert gate.accept(next_epoch, 1)
    assert gate.write(next_epoch, 101, lambda: writes.append("second"))[0]
    assert not gate.write(next_epoch, 101, lambda: writes.append("duplicate"))[0]
    assert writes == ["first", "second"]


def test_delayed_monitor_result_does_not_survive_human_stop():
    fast = fast_vision.FastExecution("full", None)
    started, release = Event(), Event()
    observer = LiveObserver(mode="exec_aware")

    def infer(**_):
        started.set()
        assert release.wait(2)
        return ObserverDecision("PREEMPT", reason="old_plan")

    observer.observe = infer
    try:
        fast.submit_monitor(observer, 5, 1, 0.)
        assert started.wait(1)
        assert fast.take_monitor(observer) is None
        fast.request_stop()
        assert not fast.gate.write(0, 1, lambda: pytest.fail("stale waypoint"), permit=fast.can_write)[0]
        assert fast.service_stop()
        fast.command_epoch = fast.gate.epoch
        release.set()
        fast._monitor.future.result(timeout=1)
        assert fast.take_monitor(observer) is None
    finally:
        release.set()
        fast.close()


def test_only_explicit_adjacent_bound_grasp_is_tagged():
    code = (
        'robot.goto(above)\nrobot.goto(target.top)\nprint(robot.gripper("close"))\n'
        'robot.goto(place)\nrobot.gripper("open")\n'
        'robot.goto(by=(0, 0, -.01))\nrobot.gripper(0)\n'
        'robot.goto(target.top, dry_run=True)\nrobot.gripper(0)\n'
        'robot.goto(other, grip="open")\nrobot.gripper(0)\n'
    )
    marked = terminal.mark_terminal_approaches(code)
    assert marked.count(terminal.TERMINAL_MARK) == 1
    assert ast.unparse(ast.parse(marked).body[1]).startswith("robot.goto(target.top, grip=")
    assert terminal.mark_terminal_approaches("robot.goto(p)\nrobot.home()") == "robot.goto(p)\nrobot.home()"


def test_fast_modules_have_no_privileged_inputs():
    forbidden = {"objects_dict", "qpos", "qvel", "_check_grasp", "robot_mask", "ground_truth", "target_world_pos"}
    for module in (fast_vision, servo_module, velocity_module, terminal):
        tree = ast.parse(inspect.getsource(module))
        names = {node.attr for node in ast.walk(tree) if isinstance(node, ast.Attribute)}
        names |= {node.id for node in ast.walk(tree) if isinstance(node, ast.Name)}
        names |= {node.value for node in ast.walk(tree) if isinstance(node, ast.Constant) and isinstance(node.value, str)}
        assert not (forbidden & names)


class SensorSim(Sim):
    def __getattr__(self, name):
        if name in {"objects_dict", "qpos", "qvel", "_check_grasp"}:
            raise AssertionError(f"privileged sensor access: {name}")
        raise AttributeError(name)

    def tcp(self):
        return pose()

    def finger_speed(self):
        return 0.


class RecordingArm(Arm):
    def __init__(self, stop):
        super().__init__()
        self.sim = SensorSim()
        self.grip_goal = -1.
        self.level = lambda: self.grip_goal
        self.settle_tol = (0.002, 0.002)
        self.settle_rest = True
        self.commands = []
        self.stop = stop

    def site_now(self):
        return np.eye(4), self.sim.tcp()

    def step(self, command):
        self.commands.append(command)
        alive = super().step(command)
        if len(self.commands) == 1 and self.stop is not None:
            self.stop()
        return alive


@pytest.mark.parametrize("case", ("ordinary", "tracking", "workspace", "human_stop", "human_redirect"))
def test_follow_execution_uses_sensor_only_and_fences_stale_waypoints(monkeypatch, case):
    harness = SimpleNamespace(DT=DT, VERY_FAR=(1, 1), ARRIVED=(0.01, 0.01), BLOCKED_STEPS=10,
                              SETTLE_STEPS=2, FINGERS_STILL=0.001, MIN_SPEED=0.01, ARM_SPEED=0.25, ARM_ACCEL=1.)
    monkeypatch.setitem(sys.modules, "rua_harness.benches", SimpleNamespace(arm=harness))
    vision = SimpleNamespace()
    fast = fast_vision.FastExecution("feedback_only", vision)
    arm = RecordingArm(fast.request_stop if case == "human_stop" else None)
    if case != "ordinary":
        fast.approach = fast_vision.Approach(TARGET, 0.25,
                                             (lambda site: False) if case == "workspace" else workspace)
    assert fast.gate.accept(0, 1)
    invalidations = []
    vision.invalidate = lambda epoch, *, clear_target: invalidations.append((epoch, clear_target))

    def latest():
        step = arm.sim.steps
        packet = fast_vision.VisionRequest(0, step, 1, step * DT, {}, RobotTelemetry(), 0.)
        drift = SimpleNamespace(eligible=True, gated=False, delta_xy_m=(), displacement_m=0., event=None)
        return fast_vision.VisionResult(packet, snapshot(step, (0.442, -0.12)), drift, 0., 0.), ()

    vision.take = latest
    mgr = DynamicEventManager(arm.sim, DynamicEventSpec())
    mgr.target_world_pos = lambda: pytest.fail("controller read an evaluation-only position")
    observer = LiveObserver(mode="exec_aware" if case == "human_redirect" else "none")
    if case == "human_redirect":
        def speech(step, **_):
            if step == 1:
                mgr.pending_utterances.append({"text": "Use another object"})
            return []

        mgr.on_control_step = speech
        observer.observe = lambda **_: ObserverDecision("PREEMPT", reason="human_redirect", guidance="another object")
    trace = []
    install_interruptible_arm(arm, mgr, observer, record=trace.append, fast=fast)
    nominal = pose()
    result = arm.follow([nominal] * 4, nominal)
    ticks = [row for row in trace if row["kind"] == "servo_tick"]
    if case == "ordinary":
        assert not result["preempted"] and len(arm.commands) == 4 and not ticks
        assert np.array_equal(arm.commands[0][1], nominal)
    elif case == "tracking":
        assert not result["preempted"] and len(arm.commands) == 4 and len(ticks) == 4
        assert sum(row["kind"] == "servo_engage" for row in trace) == 1
        assert np.percentile([row["added_ms"] for row in ticks], 95) <= 10.
        assert not any(row["overrun"] for row in ticks)
        assert arm.commands[0][1][0, 3] > nominal[0, 3]
        np.testing.assert_array_equal(arm.commands[0][1][:3, :3], nominal[:3, :3])
    else:
        reason = "servo_workspace_ik" if case == "workspace" else case
        assert result["preempted"] and result["preempt_reason"] == reason
        assert fast.halted == (case == "human_stop")
        assert any(row["kind"] == "preempt" and row["reason"] == reason for row in trace)
        count = 0 if case == "workspace" else 1
        assert len(arm.commands) == count
        assert (arm.step((nominal,) * 3)) is False and len(arm.commands) == count
        assert not fast.gate.accept(0, 2) and invalidations == [(1, case != "workspace")]
