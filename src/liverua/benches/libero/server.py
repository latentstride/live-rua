"""Interruptible LIBERO simulator server subclassing Fast-RUA's Libero Server.

Reads runtime configuration from environment variables:
  - ``RT_EVENT_SPEC_JSON``    : JSON dict for :class:`liverua.events.DynamicEventSpec`
  - ``RT_OBSERVER_SPEC_JSON`` : JSON dict for :class:`liverua.observer.LiveObserver`
  - ``RT_MONITOR_INTERVAL``   : int control steps between observer polls (default 10 = 2 Hz)
  - ``RT_METRICS_PATH``       : path to dump episode JSON telemetry on close
  - ``RT_POLLING_MODE``       : upstream_exact or clean_fixed
  - ``RT_TRACE_PATH``         : append-only evaluation trace for a new episode
  - ``RT_TRACKER_SPEC_JSON``  : tracker mode/rate and its visual ROI source
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from rua_harness.benches.armserver import (
    Refused,
    prepare,  # noqa: F401
)
from rua_harness.benches.armserver import main as serve_main  # noqa: F401
from rua_harness.benches.libero.server import Server as BaseLiberoServer

from liverua.benches.libero.tracking_input import AgentViewInput
from liverua.events import DynamicEventManager, DynamicEventSpec
from liverua.interruptible import POLLING_MODES, InterruptMetrics, install_interruptible_arm
from liverua.observer import TRACKER_MODES, TRACKER_RATES, LiveObserver, TrackingMonitor
from liverua.tracking import TargetROI


class _HomePreempt(Exception):
    """Return a follow result before home starts the next sub-motion."""


class InterruptibleLiberoServer(BaseLiberoServer):
    def __init__(self) -> None:
        super().__init__()
        self.event_mgr: DynamicEventManager | None = None
        self.observer: LiveObserver | None = None
        self.rt_metrics: InterruptMetrics | None = None
        self.metrics_path: Path | None = None
        self.trace: TextIO | None = None
        self.polling_mode = "upstream_exact"
        self.tracking: TrackingMonitor | None = None
        self.tracking_input: AgentViewInput | None = None
        self.sam = None

    def open(
        self,
        task: str,
        seed: int,
        size: int = 512,
        embodiment: str | None = None,
        profile=None,
        camera_config=None,
        camera_view=None,
        camera_seed=None,
    ) -> dict:
        out = super().open(
            task=task,
            seed=seed,
            size=size,
            embodiment=embodiment,
            profile=profile,
            camera_config=camera_config,
            camera_view=camera_view,
            camera_seed=camera_seed,
        )
        ev_raw = os.environ.get("RT_EVENT_SPEC_JSON", "{}")
        obs_raw = os.environ.get("RT_OBSERVER_SPEC_JSON", '{"mode": "none"}')
        interval = int(os.environ.get("RT_MONITOR_INTERVAL", "10"))
        mpath = os.environ.get("RT_METRICS_PATH", "")
        self.metrics_path = Path(mpath) if mpath else None

        ev_dict = json.loads(ev_raw) if ev_raw.strip() else {}
        ev_dict.setdefault("seed", int(seed))
        spec = DynamicEventSpec(
            **{k: v for k, v in ev_dict.items() if k in DynamicEventSpec.__dataclass_fields__}
        )

        obs_dict = json.loads(obs_raw) if obs_raw.strip() else {"mode": "none"}
        obs_dict.setdefault("task_text", str(out.get("facts", {}).get("instruction", "")))
        self.observer = LiveObserver(**obs_dict)
        self.event_mgr = DynamicEventManager(self.sim, spec)
        self.polling_mode = os.environ.get("RT_POLLING_MODE", "upstream_exact")
        trace_path = os.environ.get("RT_TRACE_PATH")
        observer_target = os.environ.get("RT_OBSERVER_TARGET") or None
        tracker_spec = json.loads(os.environ.get("RT_TRACKER_SPEC_JSON", "{}"))
        tracker_mode = tracker_spec.get("mode", "off")
        if tracker_mode not in TRACKER_MODES:
            raise ValueError("unknown tracker mode")
        if tracker_mode != "off":
            self.tracking = TrackingMonitor(tracker_mode, tracker_spec.get("hz", 2))
            if not trace_path:
                trace_path = str((self.metrics_path.parent if self.metrics_path else Path.cwd()) / "rt_trace.jsonl")
            sam_url = tracker_spec.get("sam3_url")
            if sam_url:
                from rua_harness.vision.sam3_client import Sam3Client

                self.sam = Sam3Client(sam_url, timeout_s=2)
            bbox = tracker_spec.get("bbox")
            self.tracking_input = AgentViewInput(
                f"{task}:{seed}", tracker_spec.get("target") or "", tuple(bbox) if bbox else None,
                self._locate_target if self.sam is not None else None,
            )
        if trace_path:
            self.trace = Path(trace_path).open("x", encoding="utf-8", buffering=1)
            self._record({"kind": "episode_start", "schema_version": 1, "task": task, "seed": seed,
                          "sim_step": self.sim.steps, "monotonic_s": time.monotonic(),
                          "control_dt_s": self.event_mgr.CONTROL_DT, "event_mode": spec.mode,
                          "monitor_interval": interval, "polling_mode": self.polling_mode,
                          "observer_mode": self.observer.mode, "observer_target": observer_target,
                          **({"tracker_mode": tracker_mode, "tracker_hz": self.tracking.hz,
                              "tracker_target": tracker_spec.get("target")} if self.tracking is not None else {}),
                          "cohort": os.environ.get("RT_EPISODE_COHORT", ""),
                          "target": self.event_mgr.target_name,
                          "target_label": os.environ.get("RT_EVAL_TARGET_LABEL") or self.event_mgr.target_name,
                          "speed_m_s": spec.speed if spec.mode == "moving_target" else None,
                          "perception_backend": os.environ.get("RT_PERCEPTION_BACKEND", "unspecified"),
                          "initial_goal_switch": self.event_mgr.check_goal_switch()})
        self.rt_metrics = install_interruptible_arm(
            self.robot,
            event_mgr=self.event_mgr,
            observer=self.observer,
            monitor_interval=interval,
            polling_mode=self.polling_mode,
            record=self._record if self.trace is not None else None,
            observer_target=observer_target,
            tracking=self.tracking,
            tracking_input=self.tracking_input,
        )
        return out

    def _locate_target(self, rgb, target: str) -> TargetROI | None:
        from rua_harness.vision.sam3_client import Sam3Error

        try:
            candidates = self.sam.segment(rgb, text=target, max_masks=3, min_score=0.35)
        except Sam3Error as exc:
            print(f"[liverua.libero.server] tracker localization failed: {exc}", file=sys.stderr)
            return None
        for segment in sorted(candidates, key=lambda candidate: -candidate.score):
            if segment.area >= 24:
                x0, y0, x1, y1 = segment.box
                return TargetROI(target, (x0, y0, x1 + 1, y1 + 1), segment.mask)
        return None

    def op_tracking_box(self, step: int, target: str, xyxy: list[int]) -> dict:
        if self.tracking_input is None or not self.tracking.tracker.needs_reacquire or step != self.sim.steps:
            return {"accepted": False}
        try:
            box = TargetROI(target, tuple(xyxy))
        except (ValueError, TypeError) as exc:
            raise Refused(str(exc)) from None
        return {"accepted": self.tracking_input.offer_box(step, box)}

    def op_home(self) -> dict:
        if self.tracking is None or self.tracking.mode != "fuse":
            return super().op_home()
        follow = self.robot.follow

        def interruptible_home_part(*args, **kwargs):
            result = follow(*args, **kwargs)
            if result.get("preempted"):
                raise _HomePreempt(result)
            return result

        self.robot.follow = interruptible_home_part
        try:
            return super().op_home()
        except _HomePreempt as exc:
            return self._reply(exc.args[0])
        finally:
            self.robot.follow = follow

    def _record(self, payload: dict[str, Any]) -> None:
        self.trace.write(json.dumps(payload, allow_nan=False) + "\n")

    def _dump_metrics(self, status: dict, events: dict) -> None:
        if self.metrics_path is None:
            return
        payload: dict[str, Any] = {
            "sim_status": status,
            "event_summary": events,
            "interrupt_metrics": self.rt_metrics.to_dict() if self.rt_metrics is not None else {},
        }
        if self.polling_mode == "clean_fixed":
            payload["polling_mode"] = self.polling_mode
        if self.tracking is not None:
            payload.update(tracker_mode=self.tracking.mode, tracker_hz=self.tracking.hz)
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def op_close(self) -> dict:
        try:
            if self.metrics_path is not None or self.trace is not None:
                status = self.sim.status() if self.sim is not None else {}
                events = self.event_mgr.summary() if self.event_mgr is not None else {}
                self._dump_metrics(status, events)
                if self.trace is not None:
                    self._record({"kind": "episode_end", "sim_step": status["step"],
                                  "monotonic_s": time.monotonic(), "goal_switch": events.get("goal_switch")})
        except Exception as exc:
            print(f"[liverua.libero.server] warning dumping metrics: {exc}", file=sys.stderr)
        finally:
            if self.trace is not None:
                self.trace.close()
                self.trace = None
            if self.sam is not None:
                self.sam.close()
                self.sam = None
            self.tracking = self.tracking_input = None
        return super().op_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--polling-mode", choices=POLLING_MODES)
    parser.add_argument("--tracker-mode", choices=TRACKER_MODES)
    parser.add_argument("--tracker-hz", choices=TRACKER_RATES, type=int)
    args, remaining = parser.parse_known_args()
    if args.polling_mode is not None:
        os.environ["RT_POLLING_MODE"] = args.polling_mode
    if args.tracker_mode is not None or args.tracker_hz is not None:
        tracker_spec = json.loads(os.environ.get("RT_TRACKER_SPEC_JSON", "{}"))
        if args.tracker_mode is not None:
            tracker_spec["mode"] = args.tracker_mode
        if args.tracker_hz is not None:
            tracker_spec["hz"] = args.tracker_hz
        os.environ["RT_TRACKER_SPEC_JSON"] = json.dumps(tracker_spec)
    serve_main(remaining, InterruptibleLiberoServer())
