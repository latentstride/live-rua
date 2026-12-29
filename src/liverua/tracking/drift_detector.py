"""Primitive-local net table-plane displacement with telemetry gating."""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite

from .contracts import RobotTelemetry, TrackObservation


@dataclass(frozen=True, slots=True)
class DriftConfig:
    enter_m: float = 0.030
    exit_m: float = 0.015
    confirmations: int = 3
    release_confirmations: int = 2
    min_confidence: float = 0.55
    def __post_init__(self):
        if not (isfinite(self.enter_m) and 0 <= self.exit_m < self.enter_m
                and self.confirmations >= 1 and self.release_confirmations >= 1
                and 0 < self.min_confidence <= 1):
            raise ValueError("invalid drift thresholds or confirmation counts")


@dataclass(frozen=True, slots=True)
class DriftEvent:
    target: str
    delta_xy_m: tuple[float, float]
    displacement_m: float
    confidence: float

    @property
    def direction_xy(self) -> tuple[float, float]:
        x, y = self.delta_xy_m
        return x / self.displacement_m, y / self.displacement_m


@dataclass(frozen=True, slots=True)
class DriftTick:
    eligible: bool
    gated: bool
    delta_xy_m: tuple[float, float] | None = None
    displacement_m: float | None = None
    event: DriftEvent | None = None


class DriftDetector:
    def __init__(self, config: DriftConfig = DriftConfig()):
        self.config = config
        self._episode: str | None = None
        self._primitive = -1
        self._stamp = -1.0
        self._track: tuple[str | None, int] | None = None
        self._reference: tuple[float, float] | None = None
        self._pending_reference: tuple[float, float] | None = None
        self._release_count = 0
        self._gated = False
        self._entered = False
        self._count = 0
        self._reported = False
        self._last_delta: tuple[float, float] | None = None

    def _clear_reference(self) -> None:
        self._reference = self._pending_reference = None
        self._release_count = self._count = 0
        self._entered = False
        self._last_delta = None

    def pause(self) -> None:
        """Latch even a telemetry transition shorter than the camera's sample period."""
        self._gated = True
        self._clear_reference()

    def update(self, obs: TrackObservation, robot: RobotTelemetry) -> DriftTick | None:
        if obs.episode_id != self._episode:
            if self._episode is not None:
                self._gated = False
            self._episode, self._primitive, self._stamp = obs.episode_id, -1, -1.0
        if obs.sim_time_s <= self._stamp or obs.primitive_id < self._primitive:
            return None
        if obs.primitive_id != self._primitive:
            self._primitive = obs.primitive_id
            self._reported = False
            self._clear_reference()
        self._stamp = obs.sim_time_s

        track = obs.target, obs.track_id
        if track != self._track:
            self._track = track
            self._clear_reference()
        if robot.holding or robot.gripper_transition:
            self.pause()
            return DriftTick(False, True)
        if (not obs.fresh or obs.target is None or obs.p_world is None
                or not all(map(isfinite, obs.p_world))
                or not isfinite(obs.confidence) or obs.confidence < self.config.min_confidence):
            self._count = self._release_count = 0
            self._pending_reference = None
            self._last_delta = None
            if obs.needs_reacquire:
                self._clear_reference()
            return DriftTick(False, self._gated)

        xy = obs.p_world[:2]
        if self._gated:
            if self._release_count == 0:
                self._pending_reference = xy
            self._release_count += 1
            if self._release_count < self.config.release_confirmations:
                return DriftTick(False, True)
            self._reference = self._pending_reference
            self._gated = False
        if self._reference is None:
            self._reference = xy
        delta = xy[0] - self._reference[0], xy[1] - self._reference[1]
        distance = hypot(*delta)
        if self._last_delta is not None and sum(a * b for a, b in zip(delta, self._last_delta)) < 0:
            self._entered = False
            self._count = 0
        self._last_delta = delta
        if distance >= self.config.enter_m:
            self._entered = True
        elif distance <= self.config.exit_m:
            self._entered = False
        self._count = self._count + 1 if self._entered else 0
        event = None
        if (distance >= self.config.enter_m and not self._reported
                and self._count >= self.config.confirmations):
            self._reported = True
            event = DriftEvent(obs.target, delta, distance, obs.confidence)
        return DriftTick(True, False, delta, distance, event)
