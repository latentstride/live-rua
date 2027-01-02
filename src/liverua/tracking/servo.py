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
CAPTURE_RADIUS_M = 0.220
MAX_CORRECTION_M = 0.300
CLOSE_RADIUS_M = 0.020
CLOSE_LEAD_S = 0.15
MAX_ALIGNMENT_STEPS = 32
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
    observed_xy: tuple[float, float] | None = None


class TerminalServo:
    """One explicitly tagged approach. Poses and visual samples share the robot base frame."""

    def __init__(self, mode: str, target: str, epoch: int, primitive_id: int, goal: np.ndarray,
                 *, speed: float, acceleration: float, check_pose: Callable[[np.ndarray], bool],
                 moving: bool = False):
        if mode not in FAST_LOOP_MODES or not target or not (speed > 0 and acceleration > 0):
            raise ValueError("invalid mode, target or motion limits")
        self.mode, self.target, self.epoch, self.primitive_id = mode, target, epoch, primitive_id
        self._goal_xy = goal[:2, 3].copy()
        self._capture_xy = self._goal_xy.copy()
        self.moving = moving
        self._max_offset = MAX_CORRECTION_M if moving else MAX_OFFSET_M
        self._max_step = speed * DT if moving else MAX_STEP_M
        self._observed: np.ndarray | None = None
        self.reject_reason: str | None = None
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

    def begin_alignment(self, primitive_id: int, goal: np.ndarray) -> None:
        """Start the close gate from the settled TCP while retaining the intercept and track."""
        self.primitive_id = primitive_id
        self._goal_xy = goal[:2, 3].copy()
        self._offset.fill(0.)
        self._change.fill(0.)
        self._last_delta.fill(0.)

    def step(self, pose: np.ndarray, previous: np.ndarray, following: np.ndarray, *,
             now_s: float, reach_close_s: float, snapshot: ServoSnapshot | None,
             robot: RobotTelemetry) -> ServoStep:
        if self.mode == "off":
            return ServoStep(pose, following)
        if self._reason is not None:
            return ServoStep(pose, following, fallback=self._reason)
        if robot.holding or robot.gripper_transition or (not self.moving and robot.gripper_goal is not None and robot.gripper_goal > 0):
            if self._engaged:
                return self._fallback(pose, following, "gripper_frozen")
            return ServoStep(pose, following)

        self._observed = None
        desired, failed = (self._moving_target(snapshot, now_s, reach_close_s) if self.moving
                           else self._target(snapshot, now_s, reach_close_s))
        if failed:
            return self._fallback(pose, following, failed)
        if desired is None and not self._engaged:
            self._last_delta = pose[:3, 3] - previous[:3, 3]
            return ServoStep(pose, following)
        desired_offset = self._offset if desired is None else desired - self._goal_xy
        if np.linalg.norm(desired_offset) > self._max_offset + _EPS:
            return self._fallback(pose, following, "path_deviation")
        nominal_delta = pose[:3, 3] - previous[:3, 3]
        next_delta = following[:3, 3] - pose[:3, 3]
        change = self._bounded_change(desired_offset - self._offset, nominal_delta, next_delta)
        if change is None:
            return self._fallback(pose, following, "motion_limits")
        offset = self._offset + change
        if np.linalg.norm(offset) > self._max_offset + _EPS:
            return self._fallback(pose, following, "path_deviation")
        corrected, corrected_next = pose.copy(), following.copy()
        corrected[:2, 3] += offset
        corrected_next[:2, 3] += offset
        if self.moving and np.linalg.norm(corrected[:2, 3] - pose[:2, 3] + self._goal_xy
                                          - self._capture_xy) > self._max_offset + _EPS:
            return self._fallback(pose, following, "capture_radius")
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
        observed = None if self._observed is None else tuple(map(float, self._observed))
        return ServoStep(corrected, corrected_next, tuple(map(float, offset)), intercept, engaged=engage,
                         observed_xy=observed)

    def _fallback(self, pose: np.ndarray, following: np.ndarray, reason: str) -> ServoStep:
        self._reason = reason
        return ServoStep(pose, following, fallback=reason)

    def _moving_target(self, snapshot: ServoSnapshot | None, now_s: float,
                       reach_close_s: float) -> tuple[np.ndarray | None, str | None]:
        reason = None
        if snapshot is None:
            reason = "missing_observation"
        else:
            obs = snapshot.observation
            age = None if obs.age_s is None else now_s - obs.sim_time_s + obs.age_s
            if (snapshot.epoch != self.epoch or snapshot.seq < self._seq or obs.target != self.target
                    or obs.primitive_id not in (self.primitive_id - 1, self.primitive_id)
                    or self._track not in (None, (obs.episode_id, obs.track_id))):
                reason = "target_mismatch"
            elif age is None or age < -_EPS or age > MAX_AGE_S + _EPS:
                reason = "stale_observation"
            elif not obs.fresh or obs.p_world is None or not MIN_CONFIDENCE <= obs.confidence <= 1.0:
                reason = "invalid_observation"
            elif not all(map(isfinite, obs.p_world)):
                reason = "invalid_observation"
        self.reject_reason = reason
        if reason is not None:
            self._misses += 1
            return None, reason if self._engaged and self._misses >= 3 else None

        self._track, self._seq, self._misses = (obs.episode_id, obs.track_id), snapshot.seq, 0
        position = np.asarray(obs.p_world[:2])
        radius = self._max_offset if self._engaged else CAPTURE_RADIUS_M
        if np.linalg.norm(position - self._capture_xy) > radius + _EPS:
            return None, "capture_radius"
        self._observed = position
        if self.mode == "feedback_only":
            return position, None
        if self.mode == "lead_only" and self._intercept is not None:
            return self._intercept, None

        fit = snapshot.velocity
        trustworthy = (fit.valid and fit.uncertainty_m_s is not None
                       and 0 <= fit.uncertainty_m_s <= MAX_UNCERTAINTY_M_S
                       and MIN_CONFIDENCE <= fit.confidence <= 1 and all(map(isfinite, fit.v_hat)))
        if not trustworthy:
            # Full keeps using fresh position feedback while the velocity fit restarts.
            self.reject_reason = "velocity_" + (fit.status if not fit.valid else "uncertain")
            return (position if self.mode == "full" else None), None
        vx = np.asarray(fit.v_hat[:2])
        if self.mode == "full":
            self._observed = position + vx * max(0., age)
        predicted = position + vx * np.clip(max(0., age) + reach_close_s, 0., 0.4)
        offset = predicted - self._goal_xy
        distance = np.linalg.norm(offset)
        self._intercept = (predicted if distance <= self._max_offset
                           else self._goal_xy + offset * (self._max_offset / distance))
        return self._intercept, None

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

    def _moving_change(self, want: np.ndarray, nominal: np.ndarray, following: np.ndarray) -> np.ndarray | None:
        # Preserve the descent and spend only its remaining speed and acceleration on XY.
        def planar_budget(limit, vertical):
            return np.sqrt(max(0., limit * limit - vertical * vertical))

        def clip(vector, limit):
            length = np.linalg.norm(vector)
            return vector * (limit / length) if length > limit else vector

        z, next_z = nominal[2], following[2]
        previous_xy = self._last_delta[:2]
        dz = z - self._last_delta[2]
        if abs(z) > self._speed_step + _EPS or abs(dz) > self._accel_step + _EPS:
            return None
        speed = min(planar_budget(self._speed_step, z),
                    planar_budget(self._speed_step, next_z) + planar_budget(self._accel_step, next_z - z))
        acceleration = planar_budget(self._accel_step, dz)
        feasible = clip(previous_xy, speed)
        if np.linalg.norm(feasible - previous_xy) > acceleration + _EPS:
            return None
        requested = clip(nominal[:2] + want, speed)
        if np.linalg.norm(requested - previous_xy) <= acceleration + _EPS:
            return requested - nominal[:2]
        # Search the line inside the speed disk for the last reachable point.
        lo, hi = 0., 1.
        for _ in range(12):
            mid = (lo + hi) / 2
            point = feasible + mid * (requested - feasible)
            if np.linalg.norm(point - previous_xy) <= acceleration:
                lo = mid
            else:
                hi = mid
        return feasible + lo * (requested - feasible) - nominal[:2]

    def _bounded_change(self, want: np.ndarray, nominal: np.ndarray, following: np.ndarray) -> np.ndarray | None:
        # The next feed-forward waypoint carries the same offset. Check both
        # adjacent velocity differences against the original path envelope.
        def admissible(delta: np.ndarray) -> bool:
            step = nominal + np.r_[delta, 0.]
            return bool(
                np.linalg.norm(delta) <= self._max_step + _EPS
                and np.linalg.norm(step) <= self._speed_step + _EPS
                and np.linalg.norm(following) <= self._speed_step + _EPS
                and np.linalg.norm(step - self._last_delta) <= self._accel_step + _EPS
                and np.linalg.norm(following - step) <= self._accel_step + _EPS
            )

        length = np.linalg.norm(want)
        if length > self._max_step:
            want = want * (self._max_step / length)
        if self.moving:
            return self._moving_change(want, nominal, following)
        for fraction in (1., 0.75, 0.5, 0.25, 0.125, 0.):
            candidate = fraction * want
            if admissible(candidate):
                return candidate
        # Retain momentum when suddenly stopping the lateral step would itself
        # violate the combined acceleration bound.
        if admissible(self._change):
            return self._change
        return None
