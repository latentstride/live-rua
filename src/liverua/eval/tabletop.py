"""The deterministic Phase 3 tabletop delay sweep used by Phase 4 Fig. 2."""

from dataclasses import replace
from time import perf_counter

import numpy as np

from liverua.tracking import RobotTelemetry, TrackObservation
from liverua.tracking.contracts import PositionSample
from liverua.tracking.servo import DT, FAST_LOOP_MODES, ServoSnapshot, TerminalServo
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


def synthetic_latency_samples() -> list[dict]:
    rows = []
    for delay in (1, 2, 3):
        for mode in FAST_LOOP_MODES:
            for speed in (0.045, 0.08):
                for seed in range(8):
                    errors, success, _, fallback = tabletop_run(delay, mode, speed, seed)
                    rows.append({"planner_delay_s": delay, "fast_loop_mode": mode, "speed_m_s": speed,
                                 "task": "tabletop", "seed": seed, "task_success": success,
                                 "fallback": fallback, "pregrasp_tcp_xy_m": [float(error) for error in errors]})
    return rows
