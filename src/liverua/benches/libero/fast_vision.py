"""Latest-only perception worker for the LIBERO control adapter."""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from copy import copy
from dataclasses import dataclass
from threading import Condition, Thread
from time import perf_counter

import numpy as np

from liverua.benches.libero.tracking_input import AgentViewInput
from liverua.observer import LiveObserver, ObserverDecision, TrackingMonitor
from liverua.tracking import DriftTick, RobotTelemetry, TargetROI
from liverua.tracking.servo import CLOSE_LEAD_S, EpochGate, ServoSnapshot, TerminalServo
from liverua.tracking.velocity import VelocityEstimator


@dataclass(frozen=True, slots=True)
class VisionRequest:
    epoch: int
    step: int
    primitive_id: int
    sim_time_s: float
    pack: dict
    robot: RobotTelemetry
    render_ms: float


@dataclass(frozen=True, slots=True)
class VisionResult:
    request: VisionRequest
    snapshot: ServoSnapshot
    drift: DriftTick
    adapter_ms: float
    tracker_ms: float


class FastVision:
    """The simulator thread owns rendering. Only sensor packets cross to this worker."""

    def __init__(self, tracking: TrackingMonitor, adapter: AgentViewInput):
        self._tracking, self._adapter = tracking, adapter
        self._condition = Condition()
        self._request: VisionRequest | None = None
        self._roi_request: VisionRequest | None = None
        self._latest: VisionResult | None = None
        self._events: deque[VisionResult] = deque(maxlen=32)
        self._box: tuple[int, TargetROI] | None = None
        self._epoch = 0
        self._clear = False
        self._closed = False
        self._worker = Thread(target=self._run, name="liverua-rgbd", daemon=True)
        self._worker.start()

    def submit(self, request: VisionRequest) -> None:
        with self._condition:
            if not self._closed and request.epoch == self._epoch:
                if self._box is not None and self._box[0] == request.step:
                    self._roi_request = request
                else:
                    self._request = request
                self._condition.notify()

    def wait_for_sample(self, step: int, timeout: float = 0.65) -> None:
        with self._condition:
            self._condition.wait_for(lambda: self._closed or
                                     (self._latest is not None and self._latest.request.step >= step), timeout)

    def take(self) -> tuple[VisionResult | None, tuple[VisionResult, ...]]:
        with self._condition:
            events = tuple(self._events)
            self._events.clear()
            return self._latest, events

    def offer_box(self, step: int, box: TargetROI) -> bool:
        with self._condition:
            if self._closed or not self._tracking.tracker.needs_reacquire:
                return False
            self._box = step, box
            return True

    def invalidate(self, epoch: int, *, clear_target: bool) -> None:
        with self._condition:
            if epoch < self._epoch:
                return
            self._epoch = epoch
            self._clear |= clear_target
            self._request = self._roi_request = self._latest = self._box = None
            self._events.clear()

    def close(self) -> None:
        with self._condition:
            self._closed = True
            self._condition.notify()
        self._worker.join()

    def _run(self) -> None:
        fit = VelocityEstimator()
        identity = None
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._roi_request is not None or self._request is not None)
                if self._closed:
                    return
                if self._roi_request is not None:
                    request, self._roi_request = self._roi_request, None
                else:
                    request, self._request = self._request, None
                clear, self._clear = self._clear, False
                box = self._box
                if box is not None and box[0] <= request.step:
                    self._box = None
            if clear:
                self._tracking.tracker.clear_target()
                self._tracking.pause()
                self._adapter.clear_target()
            if box is not None and box[0] == request.step:
                self._adapter.offer_box(*box)
            begin = perf_counter()
            if request.robot.holding or request.robot.gripper_transition:
                self._tracking.pause()
            try:
                frame = self._adapter.frame(request.pack, request.primitive_id, request.sim_time_s,
                                            request.robot, needs_roi=self._tracking.tracker.needs_reacquire)
                started = perf_counter()
                sample = self._tracking.sample(frame)
            except (ValueError, TypeError, RuntimeError, KeyError, OSError):
                # A failed sensor packet publishes no estimate. The executor
                # ages the last valid snapshot and follows its normal guards.
                continue
            if sample is None:
                continue
            observation, drift = sample
            track = (request.epoch, observation.episode_id, observation.track_id)
            if track != identity or request.robot.holding or request.robot.gripper_transition:
                identity, fit = track, VelocityEstimator()
            estimate = fit.update(self._tracking.tracker.position_window, request.sim_time_s)
            result = VisionResult(request, ServoSnapshot(request.epoch, request.step, observation, estimate),
                                  drift, (started - begin) * 1000, (perf_counter() - started) * 1000)
            with self._condition:
                if request.epoch == self._epoch:
                    self._latest = result
                    self._condition.notify_all()
                    if drift.event is not None:
                        self._events.append(result)


@dataclass(slots=True)
class Approach:
    target: str
    speed: float
    check_pose: Callable[[np.ndarray], bool]
    moving: bool = False
    ast_marked: bool = False
    align: bool = False
    aligned: bool = False
    candidate_id: int | None = None
    servo: TerminalServo | None = None
    starts: int = 0
    engages: int = 0
    ticks: int = 0
    reject_reason: str | None = None
    pre_close_xy_mm: float | None = None


@dataclass(slots=True)
class MonitorPoll:
    epoch: int
    primitive_id: int
    step: int
    sent: int
    sampled_at: float
    observer: LiveObserver
    future: Future[ObserverDecision]


class FastExecution:
    """State shared by the server's motion RPC and the single arm writer."""

    def __init__(self, mode: str, vision: FastVision | None):
        self.mode, self.vision = mode, vision
        self.gate = EpochGate()
        self.command_epoch = 0
        self.approach: Approach | None = None
        self.primitive_id = 0
        self.close_s = CLOSE_LEAD_S
        self._monitor_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="liverua-monitor")
        self._monitor: MonitorPoll | None = None
        self._stop_requested = False
        self.halted = False

    def submit_monitor(self, observer: LiveObserver, step: int, sent: int, sampled_at: float, **inputs) -> None:
        if self._monitor is not None:
            return
        worker = copy(observer)
        worker.history = observer.history.copy()
        worker.call_latencies_ms = []
        future = self._monitor_pool.submit(worker.observe, **inputs)
        self._monitor = MonitorPoll(self.command_epoch, self.primitive_id, step, sent, sampled_at, worker, future)

    def take_monitor(self, observer: LiveObserver, *, discard: bool = False) -> tuple[MonitorPoll, ObserverDecision] | None:
        pending = self._monitor
        if pending is None:
            return None
        if discard:
            pending.epoch = -1
        if not pending.future.done():
            return None
        self._monitor = None
        if ((pending.epoch, pending.primitive_id) != (self.command_epoch, self.primitive_id)
                or self.gate.reason(pending.epoch) is not None):
            return None
        decision = pending.future.result()
        observer.history = pending.observer.history
        observer.call_latencies_ms.extend(pending.observer.call_latencies_ms)
        observer.step_idx = pending.observer.step_idx
        observer._vcd_prev_gray = pending.observer._vcd_prev_gray
        return pending, decision

    def close(self) -> None:
        self._monitor_pool.shutdown(wait=False, cancel_futures=True)
        if self.vision is not None:
            self.vision.close()

    def request_stop(self) -> None:
        # Signal ingress must never wait on the command writer's locks.
        self._stop_requested = True

    def can_write(self) -> bool:
        return not self._stop_requested

    def service_stop(self) -> bool:
        if not self._stop_requested:
            return False
        self._stop_requested = False
        self.stop("human_stop", clear_target=True)
        return True

    def stop(self, reason: str, *, clear_target: bool = False) -> None:
        if reason == "human_stop":
            self.halted = True
        epoch = self.gate.invalidate(reason)
        if self.vision is not None:
            self.vision.invalidate(epoch, clear_target=clear_target)
