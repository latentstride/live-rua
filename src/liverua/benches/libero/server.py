"""Interruptible LIBERO simulator server subclassing Fast-RUA's Libero Server.

Reads runtime configuration from environment variables:
  - ``RT_EVENT_SPEC_JSON``    : JSON dict for :class:`liverua.events.DynamicEventSpec`
  - ``RT_OBSERVER_SPEC_JSON`` : JSON dict for :class:`liverua.observer.LiveObserver`
  - ``RT_MONITOR_INTERVAL``   : int control steps between observer polls (default 10 = 2 Hz)
  - ``RT_METRICS_PATH``       : path to dump episode JSON telemetry on close
  - ``RT_POLLING_MODE``       : upstream_exact or clean_fixed
  - ``RT_TRACE_PATH``         : append-only evaluation trace for a new episode
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import time
from pathlib import Path
from typing import Any, TextIO

from rua_harness.benches.armserver import main as serve_main  # noqa: F401
from rua_harness.benches.armserver import prepare  # noqa: F401
from rua_harness.benches.libero.server import Server as BaseLiberoServer

from liverua.events import DynamicEventManager, DynamicEventSpec
from liverua.interruptible import POLLING_MODES, InterruptMetrics, install_interruptible_arm
from liverua.observer import LiveObserver


class InterruptibleLiberoServer(BaseLiberoServer):
    def __init__(self) -> None:
        super().__init__()
        self.event_mgr: DynamicEventManager | None = None
        self.observer: LiveObserver | None = None
        self.rt_metrics: InterruptMetrics | None = None
        self.metrics_path: Path | None = None
        self.trace: TextIO | None = None
        self.polling_mode = "upstream_exact"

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
        if trace_path:
            self.trace = Path(trace_path).open("x", encoding="utf-8", buffering=1)
            self._record({"kind": "episode_start", "schema_version": 1, "task": task, "seed": seed,
                          "sim_step": self.sim.steps, "monotonic_s": time.monotonic(),
                          "control_dt_s": self.event_mgr.CONTROL_DT, "event_mode": spec.mode,
                          "monitor_interval": interval, "polling_mode": self.polling_mode,
                          "observer_mode": self.observer.mode, "observer_target": observer_target,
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
        )
        return out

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
        return super().op_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False, allow_abbrev=False)
    parser.add_argument("--polling-mode", choices=POLLING_MODES)
    args, remaining = parser.parse_known_args()
    if args.polling_mode is not None:
        os.environ["RT_POLLING_MODE"] = args.polling_mode
    serve_main(remaining, InterruptibleLiberoServer())
