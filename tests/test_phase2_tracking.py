"""Test tracking and gating with metric, noisy pinhole RGB-D streams."""

from __future__ import annotations

import ast
from dataclasses import replace
from math import ceil
from pathlib import Path

import numpy as np
import pytest
from phase2_scene import TableScene, replay

import liverua.tracking as tracking
from liverua.tracking import DriftDetector, RGBDTracker, RobotTelemetry, TrackObservation
from liverua.tracking.geometry import backproject, estimate_background_motion, project, wrist_calibration


@pytest.mark.parametrize("hz", [2, 20])
def test_static_noisy_table_fast_arm_crossings(hz):
    trials = [replay(TableScene(seed=seed), hz, 0, duration=12, crossing=True) for seed in range(5)]
    ticks = [tick for trial in trials for _, _, tick in trial]
    assert sum(tick.eligible for tick in ticks) >= (1000 if hz == 20 else 100)
    assert any(obs.occluded for trial in trials for _, obs, _ in trial)
    assert not any(tick.event for tick in ticks)
    assert max(tick.displacement_m or 0 for tick in ticks) < 0.013


@pytest.mark.parametrize(("hz", "speed", "detect_s"), [
    (2, 0.045, 2.0), (2, 0.08, 1.5), (20, 0.045, 0.80), (20, 0.08, 0.50),
])
def test_metric_drift_and_signed_latency(hz, speed, detect_s):
    rows = replay(TableScene(), hz, speed)
    (t, event), = [(t, tick.event) for t, _, tick in rows if tick.event is not None]
    assert t == pytest.approx(detect_s, abs=1e-8)
    assert event.displacement_m == pytest.approx(t * speed, abs=0.005)
    assert event.direction_xy == pytest.approx((1, 0), abs=0.08)
    onset_s = 0.05 * ceil(0.04 / speed / 0.05 - 1e-9)
    if hz == 20:
        assert -0.15 <= t - onset_s <= 0.1
    else:
        assert 0.75 < t - onset_s <= 1.2


def test_short_and_long_occlusions_and_visual_reacquisition():
    scene = TableScene()
    tracker, detector = RGBDTracker(), DriftDetector()
    observations = []
    for i in range(38):
        arm = 0.0 if (2 <= i <= 5 or 9 <= i <= 32) else None
        frame = scene.frame(i / 20, roi=i in (0, 35), arm_x=arm)
        obs = tracker.update(frame)
        observations.append(obs)
        assert detector.update(obs, frame.robot).event is None
    initial, short, recovered, lost, waiting, reacquired = [observations[i] for i in (0, 4, 6, 31, 34, 35)]
    assert short.occluded and not short.needs_reacquire and short.p_world is not None
    assert 0 < short.confidence < initial.confidence and short.age_s == pytest.approx(0.15)
    assert recovered.fresh and recovered.track_id == initial.track_id
    assert lost.needs_reacquire and lost.p_world is None and lost.confidence == 0 and lost.age_s > 1.0
    assert waiting.needs_reacquire
    assert reacquired.fresh and reacquired.track_id != initial.track_id
    assert tracker.position_window[0].sim_time_s == 35 / 20


def test_wrist_projection_and_camera_motion():
    scene = TableScene(noise=False)
    tracker = RGBDTracker()
    first = scene.frame(0, roi=True)
    cal = first.calibration
    p = np.array([[0.02, -0.03, 0.065], [0.18, 0.2, 0.10]])
    uv, depth = project(cal, p)
    assert np.allclose(backproject(cal, uv, depth), p)
    angle = 0.025
    rotated = np.array([[np.cos(angle), -np.sin(angle), 0, 0], [np.sin(angle), np.cos(angle), 0, 0],
                        [0, 0, 1, 0], [0, 0, 0, 1]])
    pose = scene.pose.copy()
    pose[:3, 3] += [0.037, -0.016, -0.01]
    rotated[:3, 3] = [0.006, 0, 0]
    wrist = wrist_calibration((cal.fx, cal.fy, cal.cx, cal.cy), pose, rotated)
    initial = tracker.update(first)
    obs = tracker.update(scene.frame(0.05, pose=wrist.world_from_camera))
    assert obs.fresh and obs.valid_features >= 4
    assert obs.p_world == pytest.approx(initial.p_world, abs=0.004)


def test_background_ransac_rejects_foreground_outliers():
    reference = np.random.default_rng(4).uniform(0, 200, (24, 2))
    angle = 0.13
    linear = 1.07 * np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    expected = reference @ linear.T + [14, -5]
    measured = expected.copy()
    measured[:8] += np.arange(8)[:, None] * [10, 4] + 20
    motion = estimate_background_motion(reference, measured)
    assert motion.inliers == 16
    assert np.allclose(motion.apply(reference), expected)
    assert np.allclose(motion.stabilize(expected), reference)
    assert estimate_background_motion(reference[:5], measured[:5]) is None


def test_uncalibrated_camera_translation_uses_background_reference():
    scene = TableScene(noise=False)
    tracker, detector = RGBDTracker(), DriftDetector()
    first = tracker.update(scene.frame(0, roi=True, calibrated=False))
    for i in range(1, 12):
        pose = scene.pose.copy()
        pose[:3, 3] += [i * 0.003, -i * 0.002, 0]
        frame = scene.frame(i / 20, pose=pose, calibrated=False)
        obs = tracker.update(frame)
        assert obs.fresh and obs.background_inliers >= 6 and obs.p_world is None
        assert obs.stabilized_uv == pytest.approx(first.stabilized_uv, abs=1.8)
        assert not detector.update(obs, frame.robot).eligible
    scene.table[:] = 110
    failed = tracker.update(scene.frame(0.6, calibrated=False))
    assert failed.occluded and failed.background_inliers == 0 and failed.confidence < obs.confidence


def observation(step, x, *, primitive=1, episode="episode", **fields):
    return TrackObservation(episode, primitive, step / 20, "target", (x, 0., 0.065),
                            **{"confidence": 1.0, "occluded": False, "age_s": 0.0,
                               "needs_reacquire": False, **fields})


def test_hysteresis_direction_reversal_and_one_shot():
    detect = DriftDetector()
    samples = [0, 0.031, -0.031, 0.031, 0.014, 0.032, 0.024, 0.033, 0.0, 0.04, 0.06, 0.08]
    events = [i for i, x in enumerate(samples) if detect.update(observation(i, x), RobotTelemetry()).event]
    assert events == [7]


def test_projected_target_reversals_do_not_integrate_travel():
    scene, tracker, detector = TableScene(), RGBDTracker(), DriftDetector()
    displacement = 0.025 * np.sin(np.arange(101) / 20 * 2 * np.pi)
    for i, x in enumerate(displacement):
        frame = scene.frame(i / 20, xy=(x, 0.0), roi=i == 0)
        obs = tracker.update(frame)
        assert obs.fresh
        assert detector.update(obs, frame.robot).event is None
    assert np.sum(np.abs(np.diff(displacement))) > 0.48


@pytest.mark.parametrize("gate", [RobotTelemetry(holding=True), RobotTelemetry(gripper_transition=True)])
def test_holding_and_gripper_transition_reset_reference_until_roi_confirmed(gate):
    detect = DriftDetector()
    for i, x in enumerate([0.0, 0.034, 0.04]):
        assert not detect.update(observation(i, x), RobotTelemetry()).event
    assert detect.update(observation(3, 0.05), gate).gated
    assert detect.update(observation(4, 0.08), gate).gated
    assert detect.update(observation(5, 0.09), RobotTelemetry()).gated
    missed = observation(6, 0.09, occluded=True, age_s=0.05)
    assert detect.update(missed, RobotTelemetry()).gated
    assert detect.update(observation(7, 0.12), RobotTelemetry()).gated
    assert detect.update(observation(8, 0.12), RobotTelemetry()).displacement_m == 0
    for i, x in enumerate([0.153, 0.158], start=9):
        assert not detect.update(observation(i, x), RobotTelemetry()).event
    assert detect.update(observation(11, 0.164), RobotTelemetry()).event


def test_phase3_window_duplicate_frames_and_short_primitives():
    scene = TableScene()
    tracker, detector = RGBDTracker(), DriftDetector()
    previous = None
    for i in range(8):
        frame = scene.frame(i / 20, roi=i == 0, xy=(0.008 * i, 0), primitive=1 + i // 2)
        obs = tracker.update(frame)
        assert detector.update(obs, frame.robot).event is None
        assert tracker.update(frame) is None and detector.update(obs, frame.robot) is None
        if previous is not None:
            assert tracker.update(previous) is None
        previous = frame
    assert [position.sim_time_s for position in tracker.position_window] == [0.30, 0.35]
    for i in range(8, 25):
        frame = scene.frame(i / 20, xy=(0.056, 0), primitive=4)
        tracker.update(frame)
    assert len(tracker.position_window) == 11
    assert tracker.position_window[-1].p_world[0] == pytest.approx(0.056, abs=0.005)


def test_visual_identity_and_episode_change_clear_reference():
    scene = TableScene()
    tracker, detect = RGBDTracker(), DriftDetector()
    first = scene.frame(0, roi=True)
    initial = tracker.update(first)
    assert detect.update(initial, first.robot).displacement_m == 0
    changed = scene.frame(0.05, roi=True, xy=(0.06, 0), target="other")
    new = tracker.update(changed)
    assert new.target == "other" and new.track_id != initial.track_id
    assert detect.update(new, changed.robot).displacement_m == 0
    next_episode = replace(first, episode_id="next")
    next_obs = tracker.update(next_episode)
    assert next_obs.fresh
    assert detect.update(next_obs, next_episode.robot).displacement_m == 0


def test_sensor_contract_and_static_privilege_boundary():
    scene = TableScene()
    frame = scene.frame(0, roi=True)
    with pytest.raises(TypeError):
        replace(frame, event_mode="moving_target")
    with pytest.raises(TypeError, match="sensor telemetry"):
        replace(frame, robot={"holding": False, "qpos": [0, 0, 0]})
    with pytest.raises(ValueError, match="float32 optical depth"):
        replace(frame, depth_m=frame.depth_m.astype(float))
    with pytest.raises(ValueError, match="timestamp"):
        replace(frame, sim_time_s=float("nan"))
    blocked = {"objects_dict", "qpos", "qvel", "body_xpos", "_check_grasp", "robot_mask", "event_mode",
               "ground_truth", "oracle_signal", "mujoco", "robosuite", "rua_harness", "liverua.events"}
    for source in Path(tracking.__file__).parent.glob("*.py"):
        modules = ast.parse(source.read_text())
        for node in ast.walk(modules):
            names = []
            if isinstance(node, ast.Attribute):
                names.append(node.attr)
            if isinstance(node, ast.Name):
                names.append(node.id)
            if isinstance(node, ast.Constant) and isinstance(node.value, str):
                names.append(node.value)
            if isinstance(node, ast.alias):
                names.extend((node.name, node.name.split(".")[0]))
            if isinstance(node, ast.ImportFrom) and node.module:
                names.extend((node.module, node.module.split(".")[0]))
            assert not blocked.intersection(names), (source.name, names)
