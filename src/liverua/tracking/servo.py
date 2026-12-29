"""Sensor-only 20 Hz local correction and command epoch fencing."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from math import isfinite
from threading import Lock
from typing import TypeVar

import numpy as np

from .contracts import RobotTelemetry, TrackObservation
from .velocity import MAX_AGE_S, MIN_CONFIDENCE, VelocityEstimate

FAST_LOOP_MODES = ("off", "feedback_only", "lead_only", "full")
DT = 0.05
MAX_STEP_M = 0.004
MAX_OFFSET_M = 0.035
MAX_UNCERTAINTY_M_S = 0.025
_EPS = 1e-9
T = TypeVar("T")


class EpochGate:
    """Linearize stop and actuator writes. Planner and waypoint sequences are independent."""

    def __init__(self):
        self._lock = Lock()
        self._epoch = 0
        self._planner_seq = self._waypoint_seq = -1
        self._reason = ""

    @property
    def epoch(self) -> int:
        with self._lock:
            return self._epoch

    def invalidate(self, reason: str) -> int:
        with self._lock:
            self._epoch += 1
            self._reason = reason
            self._planner_seq = self._waypoint_seq = -1
            return self._epoch

    def reason(self, epoch: int | None) -> str | None:
        with self._lock:
            return None if type(epoch) is int and epoch == self._epoch else self._reason

    def accept(self, epoch: int, seq: int) -> bool:
        with self._lock:
            if type(epoch) is not int or type(seq) is not int or epoch != self._epoch or seq <= self._planner_seq:
                return False
            self._planner_seq = seq
            return True

    def write(self, epoch: int, seq: int, output: Callable[[], T], *,
              permit: Callable[[], bool] | None = None) -> tuple[bool, T | None]:
        with self._lock:
            if (type(epoch) is not int or type(seq) is not int or epoch != self._epoch or seq <= self._waypoint_seq
                    or (permit is not None and not permit())):
                return False, None
            self._waypoint_seq = seq
            return True, output()


@dataclass(frozen=True, slots=True)
class ServoSnapshot:
    epoch: int
    seq: int
    observation: TrackObservation
    velocity: VelocityEstimate


@dataclass(frozen=True, slots=True)
class ServoStep:
    pose: np.ndarray
    following: np.ndarray
    offset_xy: tuple[float, float] = (0., 0.)
    intercept_xy: tuple[float, float] | None = None
    fallback: str | None = None
    engaged: bool = False


class TerminalServo:
    """One explicitly tagged approach. Poses and visual samples share the robot base frame."""

    def __init__(self, mode: str, target: str, epoch: int, primitive_id: int, goal: np.ndarray,
                 *, speed: float, acceleration: float, check_pose: Callable[[np.ndarray], bool]):
        if mode not in FAST_LOOP_MODES or not target or not (speed > 0 and acceleration > 0):
            raise ValueError("invalid mode, target or motion limits")
        self.mode, self.target, self.epoch, self.primitive_id = mode, target, epoch, primitive_id
        self._goal_xy = goal[:2, 3].copy()
        self._validate = check_pose
        self._speed_step, self._accel_step = speed * DT, acceleration * DT**2
        self._offset = np.zeros(2)
        self._change = np.zeros(2)
        self._last_delta = np.zeros(3)
        self._intercept: np.ndarray | None = None
        self._track: tuple[str, int] | None = None
        self._seq = -1
        self._misses = 0
        self._engaged = False
        self._reason: str | None = None

    def step(self, pose: np.ndarray, previous: np.ndarray, following: np.ndarray, *,
             now_s: float, reach_close_s: float, snapshot: ServoSnapshot | None,
             robot: RobotTelemetry) -> ServoStep:
        if self.mode == "off":
            return ServoStep(pose, following)
        if self._reason is not None:
            return ServoStep(pose, following, fallback=self._reason)
        if robot.holding or robot.gripper_transition or (robot.gripper_goal is not None and robot.gripper_goal > 0):
            if self._engaged:
                return self._fallback(pose, following, "gripper_frozen")
            return ServoStep(pose, following)

        desired, failed = self._target(snapshot, now_s, reach_close_s)
        if failed:
            return self._fallback(pose, following, failed)
        if desired is None and not self._engaged:
            self._last_delta = pose[:3, 3] - previous[:3, 3]
            return ServoStep(pose, following)
        desired_offset = self._offset if desired is None else desired - self._goal_xy
        if np.linalg.norm(desired_offset) > MAX_OFFSET_M + _EPS:
            return self._fallback(pose, following, "path_deviation")
        nominal_delta = pose[:3, 3] - previous[:3, 3]
        next_delta = following[:3, 3] - pose[:3, 3]
        change = self._bounded_change(desired_offset - self._offset, nominal_delta, next_delta)
        if change is None:
            return self._fallback(pose, following, "motion_limits")
        offset = self._offset + change
        if np.linalg.norm(offset) > MAX_OFFSET_M + _EPS:
            return self._fallback(pose, following, "path_deviation")
        corrected, corrected_next = pose.copy(), following.copy()
        corrected[:2, 3] += offset
        corrected_next[:2, 3] += offset
        if np.linalg.norm(offset) > _EPS:
            if not self._validate(corrected) or (
                not np.array_equal(corrected, corrected_next) and not self._validate(corrected_next)
            ):
                return self._fallback(pose, following, "workspace_ik")
        engage = not self._engaged and np.linalg.norm(offset) > _EPS
        self._engaged |= engage
        self._offset, self._change = offset, change
        self._last_delta = nominal_delta + np.r_[change, 0.]
        intercept = None if desired is None else tuple(map(float, desired))
        return ServoStep(corrected, corrected_next, tuple(map(float, offset)), intercept, engaged=engage)

    def _fallback(self, pose: np.ndarray, following: np.ndarray, reason: str) -> ServoStep:
        self._reason = reason
        return ServoStep(pose, following, fallback=reason)

    def _target(self, snapshot: ServoSnapshot | None, now_s: float,
                reach_close_s: float) -> tuple[np.ndarray | None, str | None]:
        observation = snapshot.observation if snapshot is not None else None
        if observation is not None and snapshot.epoch == self.epoch:
            if observation.age_s is not None:
                age = now_s - observation.sim_time_s + observation.age_s
                if age > MAX_AGE_S + _EPS:
                    return None, "stale_observation"
            else:
                age = None
        else:
            age = None
        match = (
            observation is not None and snapshot.epoch == self.epoch and snapshot.seq >= self._seq
            and observation.primitive_id in (self.primitive_id - 1, self.primitive_id)
            and observation.target == self.target and observation.p_world is not None
            and all(map(isfinite, observation.p_world)) and age is not None and age >= -_EPS
            and not observation.needs_reacquire and not observation.occluded
            and MIN_CONFIDENCE <= observation.confidence <= 1.0
        )
        if match:
            identity = (observation.episode_id, observation.track_id)
            match = self._track is None or self._track == identity
        if not match:
            self._misses += 1
            return None, "target_mismatch" if self._misses >= 3 else None
        self._track, self._seq, self._misses = identity, snapshot.seq, 0

        position = np.array(observation.p_world[:2])
        if self.mode == "feedback_only":
            return position, None
        fit = snapshot.velocity
        if not fit.valid:
            if fit.status in ("reversal", "residual_jump", "outliers") or self._engaged:
                return None, f"velocity_{fit.status}"
            return None, None
        if (fit.uncertainty_m_s is None or not 0. <= fit.uncertainty_m_s <= MAX_UNCERTAINTY_M_S
                or not MIN_CONFIDENCE <= fit.confidence <= 1.0 or not all(map(isfinite, fit.v_hat))):
            return None, "velocity_uncertain"
        predicted = position + np.array(fit.v_hat[:2]) * np.clip(max(0., age) + reach_close_s, 0., 0.40)
        # The lead-only ablation latches one intercept while checking fresh
        # observations for safety. The full controller closes the visual loop.
        if self._intercept is None or (self.mode == "full" and reach_close_s <= 0.40 + _EPS):
            self._intercept = predicted
        return self._intercept, None

    def _bounded_change(self, want: np.ndarray, nominal: np.ndarray, following: np.ndarray) -> np.ndarray | None:
        # The next feed-forward waypoint carries the same offset. Check both
        # adjacent velocity differences against the original path envelope.
        def admissible(delta: np.ndarray) -> bool:
            step = nominal + np.r_[delta, 0.]
            return bool(
                np.linalg.norm(delta) <= MAX_STEP_M + _EPS
                and np.linalg.norm(step) <= self._speed_step + _EPS
                and np.linalg.norm(following) <= self._speed_step + _EPS
                and np.linalg.norm(step - self._last_delta) <= self._accel_step + _EPS
                and np.linalg.norm(following - step) <= self._accel_step + _EPS
            )

        length = np.linalg.norm(want)
        if length > MAX_STEP_M:
            want = want * (MAX_STEP_M / length)
        for fraction in (1., 0.75, 0.5, 0.25, 0.125, 0.):
            candidate = fraction * want
            if admissible(candidate):
                return candidate
        # Retain momentum when suddenly stopping the lateral step would itself
        # violate the combined acceleration bound.
        if admissible(self._change):
            return self._change
        return None
