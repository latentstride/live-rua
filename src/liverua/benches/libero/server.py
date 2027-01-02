"""Interruptible LIBERO simulator server subclassing Fast-RUA's Libero Server.

Reads runtime configuration from environment variables:
  - ``RT_EVENT_SPEC_JSON``    : JSON dict for :class:`liverua.events.DynamicEventSpec`
  - ``RT_OBSERVER_SPEC_JSON`` : JSON dict for :class:`liverua.observer.LiveObserver`
  - ``RT_MONITOR_INTERVAL``   : int control steps between observer polls (default 10 = 2 Hz)
  - ``RT_METRICS_PATH``       : path to dump episode JSON telemetry on close
  - ``RT_POLLING_MODE``       : upstream_exact or clean_fixed
  - ``RT_TRACE_PATH``         : append-only evaluation trace for a new episode
  - ``RT_TRACKER_SPEC_JSON``  : tracker mode/rate and its visual ROI source
  - ``RT_FAST_LOOP_MODE``     : terminal approach ablation
"""
from __future__ import annotations

import argparse
import json
import os
import signal
import sys
import time
from collections import deque
from math import ceil
from pathlib import Path
from typing import Any, TextIO

import numpy as np
from PIL import Image
from rua_harness.benches import arm as A
from rua_harness.benches.armserver import (
    Refused,
    prepare,  # noqa: F401
)
from rua_harness.benches.armserver import main as serve_main  # noqa: F401
from rua_harness.benches.libero.server import Server as BaseLiberoServer

from liverua.benches.libero.fast_vision import Approach, FastExecution, FastVision
from liverua.benches.libero.tracking_input import AgentViewInput, agentview_calibration, robot_telemetry
from liverua.events import DynamicEventManager, DynamicEventSpec
from liverua.interruptible import POLLING_MODES, InterruptMetrics, install_interruptible_arm
from liverua.observer import TRACKER_MODES, TRACKER_RATES, LiveObserver, TrackingMonitor
from liverua.tracking import TargetROI
from liverua.tracking.servo import CLOSE_LEAD_S, DT, FAST_LOOP_MODES

MAX_GRASP_Z_M = 0.09
MAX_GRASP_RISE_M = 0.035
MOTION_OPS = ("goto", "arc", "push_arc", "home", "gripper", "wait")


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
        self.fast: FastExecution | None = None
        self.sam = None
        self.demo_rgb: Path | None = None
        self._recorded_sim_step = None
        self.moving_primitive: int | None = None
        self.grasp_candidate = None
        self.candidate_seq = 0
        self.tracker_target = ""
        self.latest_tracker_tick = None
        self.preclose_samples: deque[dict] = deque(maxlen=ceil(0.1 / DT))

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
        self.moving_primitive = None
        self.grasp_candidate = None
        self.candidate_seq = 0
        self.latest_tracker_tick = None
        self.preclose_samples.clear()
        self.polling_mode = os.environ.get("RT_POLLING_MODE", "upstream_exact")
        trace_path = os.environ.get("RT_TRACE_PATH")
        observer_target = os.environ.get("RT_OBSERVER_TARGET") or None
        tracker_spec = json.loads(os.environ.get("RT_TRACKER_SPEC_JSON", "{}"))
        tracker_mode = tracker_spec.get("mode", "off")
        self.tracker_target = tracker_spec.get("target") or ""
        fast_mode = os.environ.get("RT_FAST_LOOP_MODE")
        if tracker_mode not in TRACKER_MODES:
            raise ValueError("unknown tracker mode")
        if fast_mode is not None and fast_mode not in FAST_LOOP_MODES:
            raise ValueError("unknown fast loop mode")
        fast_active = fast_mode not in (None, "off")
        fast_tracking = fast_mode is not None and tracker_mode == "fuse" and tracker_spec.get("hz") == 20
        if fast_active and not fast_tracking:
            raise ValueError("active fast loop requires the 20 Hz fused RGB-D tracker")
        if tracker_mode != "off":
            self.tracking = TrackingMonitor(tracker_mode, tracker_spec.get("hz", 2), continuous_history=fast_tracking)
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
        if fast_mode is not None:
            vision = FastVision(self.tracking, self.tracking_input) if fast_tracking else None
            self.fast = FastExecution(fast_mode, vision)
            if not trace_path:
                trace_path = str((self.metrics_path.parent if self.metrics_path else Path.cwd()) / "rt_trace.jsonl")
        if trace_path:
            self.trace = Path(trace_path).open("x", encoding="utf-8", buffering=1)
            self._record({"kind": "episode_start", "schema_version": 1, "task": task, "seed": seed,
                          "sim_step": self.sim.steps, "monotonic_s": time.monotonic(),
                          "control_dt_s": self.event_mgr.CONTROL_DT, "event_mode": spec.mode,
                          "monitor_interval": interval, "polling_mode": self.polling_mode,
                          "observer_mode": self.observer.mode, "observer_target": observer_target,
                          **({"tracker_mode": tracker_mode, "tracker_hz": self.tracking.hz,
                              "tracker_target": tracker_spec.get("target")} if self.tracking is not None else {}),
                          **({"fast_loop_mode": fast_mode} if fast_mode is not None else {}),
                          **({"evaluation_variant": variant}
                             if (variant := os.environ.get("RT_EVALUATION_VARIANT")) else {}),
                          "cohort": os.environ.get("RT_EPISODE_COHORT", ""),
                          "target": self.event_mgr.target_name,
                          "target_label": os.environ.get("RT_EVAL_TARGET_LABEL") or self.event_mgr.target_name,
                          "speed_m_s": spec.speed if spec.mode == "moving_target" else None,
                          "perception_backend": os.environ.get("RT_PERCEPTION_BACKEND", "unspecified"),
                          "initial_goal_switch": self.event_mgr.check_goal_switch()})
        if demo_dir := os.environ.get("RT_DEMO_RGB_DIR"):
            self.demo_rgb = Path(demo_dir)
            self.demo_rgb.mkdir()
            self._save_demo_frame()
        moving_eval = self.trace is not None and spec.mode == "moving_target"
        if self.demo_rgb is not None or moving_eval:
            step = self.sim.step
            self._recorded_sim_step = step

            def recorded_step(action):
                before = self.sim.steps
                if moving_eval:
                    self._sample_preclose(before)
                alive = step(action)
                if self.demo_rgb is not None and self.sim.steps != before and self.sim.steps % 4 == 0:
                    self._save_demo_frame()
                return alive

            self.sim.step = recorded_step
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
            fast=self.fast,
        )
        return out

    def _sample_preclose(self, step: int) -> None:
        if (not self.event_mgr.moving_active or step < self.event_mgr.spec.start_step
                or (self.preclose_samples and self.preclose_samples[-1]["sim_step"] == step)):
            return
        truth = self.event_mgr.target_world_pos()
        if truth is not None:
            self.preclose_samples.append({"sim_step": int(step), "tcp_xyz": self.sim.tcp()[:3, 3].tolist(),
                                          "reference_xyz": (self.sim.to_start @ np.r_[truth, 1.])[:3].tolist()})

    def _save_demo_frame(self) -> None:
        pack = self.sim.observe(["agentview"], robot_mask=False)
        Image.fromarray(pack["images"]["agentview"]).save(self.demo_rgb / f"{self.sim.steps:04d}.png")
        if self.trace is not None and (camera := pack.get("cameras", {}).get("agentview")):
            cal = agentview_calibration(camera)
            self._record({"kind": "demo_camera", "sim_step": int(self.sim.steps),
                          "monotonic_s": time.monotonic(), "intrinsics": [cal.fx, cal.fy, cal.cx, cal.cy],
                          "world_from_camera": cal.world_from_camera.tolist()})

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

    def op_tracking_box(self, step: int, target: str, xyxy: list[int], epoch: int | None = None) -> dict:
        if self.fast is not None and self.fast.gate.reason(epoch) is not None:
            return {"accepted": False}
        if self.tracking_input is None or not self.tracking.tracker.needs_reacquire or step != self.sim.steps:
            return {"accepted": False}
        try:
            box = TargetROI(target, tuple(xyxy))
        except (ValueError, TypeError) as exc:
            raise Refused(str(exc)) from None
        adapter = self.fast.vision if self.fast is not None and self.fast.vision is not None else self.tracking_input
        return {"accepted": adapter.offer_box(step, box)}

    def handle(self, op: str, args: dict) -> dict:
        fast = self.fast
        if fast is not None and fast.service_stop():
            self._record_human_stop()
        if op in MOTION_OPS and op not in ("goto", "gripper"):
            self.grasp_candidate = None
        if fast is None or op not in MOTION_OPS:
            return super().handle(op, args)
        if fast.halted:
            return self._stale_reply("human_stop")
        args = dict(args)
        epoch, seq = args.pop("epoch", None), args.pop("seq", None)
        if not fast.gate.accept(epoch, seq):
            self.grasp_candidate = None
            return self._stale_reply()
        fast.command_epoch = epoch
        reply = super().handle(op, args)
        if fast.gate.reason(epoch) is not None and not reply.get("result", {}).get("preempted"):
            return self._stale_reply(fast.gate.reason(epoch))
        return reply

    def _stale_reply(self, reason: str = "stale_epoch") -> dict:
        return self._reply({"moved": True, "reached": False, "preempted": True,
                            "preempt_reason": reason, "steps": 0, "planned_steps": 0, "settled": 0})

    def op_fast_epoch(self) -> dict:
        if self.fast is None:
            raise Refused("fast loop evaluation is disabled")
        return {"epoch": self.fast.gate.epoch, "halted": self.fast.halted}

    def op_fast_stop(self) -> dict:
        if self.fast is None:
            raise Refused("fast loop evaluation is disabled")
        self.fast.stop("human_stop", clear_target=True)
        self._record_human_stop()
        return self.op_fast_epoch()

    def _record_human_stop(self) -> None:
        if self.trace is not None:
            self._record({"kind": "preempt", "sim_step": int(self.sim.steps),
                          "monotonic_s": time.monotonic(), "primitive_id": self.fast.primitive_id,
                          "reason": "human_stop", "epoch": self.fast.gate.epoch})

    def request_fast_stop(self, signum, frame) -> None:
        if self.fast is not None:
            self.fast.request_stop()

    def _check_servo_pose(self, site: np.ndarray) -> bool:
        tool = site.copy()
        tool[:3, :3] = tool[:3, :3] @ self.site_to_tool
        try:
            reach = self._check(tool)
        except (Refused, ValueError, RuntimeError, np.linalg.LinAlgError):
            return False
        return bool(reach.get("ok") and reach.get("limit_margin", 0.) > 0.)

    def _new_candidate(self, ast_marked: bool, speed=None) -> Approach:
        self.candidate_seq += 1
        target = self.tracker_target or (self.tracking_input.target if self.tracking_input is not None else "")
        return Approach(target, A.ARM_SPEED if speed is None else float(speed), self._check_servo_pose,
                        moving=True, ast_marked=ast_marked, candidate_id=self.candidate_seq)

    def _grasp_rejection(self, robot: Any, xyz: np.ndarray, grip) -> str | None:
        if self.event_mgr.spec.mode != "moving_target" or self.event_mgr.spec.speed <= 0:
            return "scenario"
        if xyz[2] > MAX_GRASP_Z_M or xyz[2] - robot.tcp_xyz[2] > MAX_GRASP_RISE_M:
            return "not_grasp_height"
        if robot.holding:
            return "holding"
        if grip is not None and grip <= 0.05:
            return "inline_close"
        if self.fast is None or self.fast.mode == "off":
            return "servo_disabled"
        if self.fast.vision is None:
            return "tracking_disabled"
        return None

    def _candidate_trace(self, candidate: Approach, stage: str, *, tcp_error=None) -> None:
        if self.trace is not None:
            self._record({"kind": "grasp_candidate", "stage": stage, "sim_step": int(self.sim.steps),
                          "monotonic_s": time.monotonic(), "candidate_id": candidate.candidate_id,
                          "target": candidate.target, "ast_marked": candidate.ast_marked,
                          "terminal_approach": int(candidate.starts > 0), "servo_engage": candidate.engages,
                          "servo_ticks": candidate.ticks, "pre_close_xy_mm": candidate.pre_close_xy_mm,
                          "pre_close_tcp_xy_mm": tcp_error, "reject_reason": candidate.reject_reason})

    def op_goto(self, pose, grip=None, dry_run=False, check=True, speed=None, ast_marked=False) -> dict:
        if dry_run or (not ast_marked and self.fast is None and
                       (self.trace is None or self.event_mgr.spec.mode != "moving_target")):
            return super().op_goto(pose, grip, dry_run, check, speed)
        self.grasp_candidate = None
        robot = self.robot
        telemetry = robot_telemetry(robot, A.FINGERS_STILL,
                                    track_between_fingers=self.event_mgr.spec.mode == "moving_target")
        tool_pose = np.asarray(pose)
        if tool_pose.shape != (4, 4):
            return super().op_goto(pose, grip, dry_run, check, speed)
        xyz = tool_pose[:3, 3]
        candidate = self._new_candidate(ast_marked, speed)
        reason = self._grasp_rejection(telemetry, xyz, grip)
        candidate.reject_reason = reason or ("target_unbound" if not candidate.target else None)
        if not ast_marked or candidate.reject_reason:
            result = super().op_goto(pose, grip, dry_run, check, speed)
        else:
            follow = robot.follow

            def terminal_follow(path, start, guard=True, strain=True):
                self.fast.approach = candidate if guard and strain else None
                try:
                    return follow(path, start, guard=guard, strain=strain)
                finally:
                    self.fast.approach = None

            robot.follow = terminal_follow
            try:
                result = super().op_goto(pose, grip, dry_run, True, speed)
            finally:
                robot.follow = follow

        motion = result.get("result", result)
        if candidate.reject_reason is None and not motion.get("reached"):
            candidate.reject_reason = motion.get("preempt_reason") or (
                "approach_incomplete" if motion.get("moved") else "nominal_unreachable")
        if ast_marked:
            self._candidate_trace(candidate, "approach")
        if motion.get("reached") and reason in (None, "servo_disabled", "tracking_disabled"):
            epoch = self.fast.command_epoch if self.fast is not None else None
            self.grasp_candidate = (epoch, int(self.sim.steps), candidate)
        return result

    def op_gripper(self, opening) -> dict:
        candidate_info = self.grasp_candidate
        self.grasp_candidate = None
        moving_eval = self.trace is not None and self.event_mgr.spec.mode == "moving_target"
        closing = float(opening) <= 0.05 and (self.fast is not None or moving_eval)
        if not closing:
            return super().op_gripper(opening)

        robot = self.robot
        telemetry = robot_telemetry(robot, A.FINGERS_STILL,
                                    track_between_fingers=self.event_mgr.spec.mode == "moving_target")
        epoch = self.fast.command_epoch if self.fast is not None else None
        before = int(self.sim.steps)
        recent = candidate_info is not None and candidate_info[:2] == (epoch, before)
        if recent:
            candidate = candidate_info[2]
        else:
            candidate = self._new_candidate(False)
            candidate.reject_reason = "no_recent_approach"
        if self.sim.over or telemetry.holding:
            candidate.reject_reason = "episode_over" if self.sim.over else "holding"
        elif recent and self.fast is not None:
            reason = self._grasp_rejection(telemetry, np.asarray(telemetry.tcp_xyz), None)
            if reason is None and candidate.target:
                candidate.align = True
                self.fast.approach = candidate
                try:
                    _, start = robot.site_now()
                    alignment = robot.follow([start], start)
                finally:
                    self.fast.approach = None
                if not candidate.aligned or alignment.get("preempted"):
                    if not alignment.get("preempted"):
                        self.fast.stop("servo_alignment_blocked")
                        alignment.update(preempted=True, preempt_reason="servo_alignment_blocked")
                    candidate.reject_reason = alignment["preempt_reason"]
                    self._candidate_trace(candidate, "close_rejected")
                    return self._reply(alignment)
            else:
                candidate.reject_reason = reason or "target_unbound"
        start_step = int(self.sim.steps)
        preclose = list(self.preclose_samples) if moving_eval else None
        tcp_error = None
        if moving_eval and (truth := self.event_mgr.target_world_pos()) is not None:
            reference = (self.sim.to_start @ np.r_[truth, 1.])[:2]
            tcp_error = 1000 * float(np.linalg.norm(self.sim.tcp()[:2, 3] - reference))
            tick = self.latest_tracker_tick
            if candidate.pre_close_xy_mm is None and tick is not None and tick["target"] == candidate.target:
                sample_step = tick.get("sample_step", tick["sim_step"])
                if 0 <= start_step - sample_step <= 2:
                    candidate.pre_close_xy_mm = 1000 * float(
                        np.linalg.norm(self.sim.tcp()[:2, 3] - tick["p_world"][:2]))
        self._candidate_trace(candidate, "close", tcp_error=tcp_error)
        was_open = robot.level() < 0.9
        reply = super().op_gripper(opening)
        if (self.trace is not None and was_open
                and (self.fast is None or self.fast.gate.reason(epoch) is None)):
            final_robot = robot_telemetry(robot, A.FINGERS_STILL)
            close_s = (int(self.sim.steps) - start_step) * DT
            if self.fast is not None and close_s > 0 and not final_robot.gripper_transition:
                # First rim contact occurs before the fingers finish the full squeeze.
                self.fast.close_s = min(CLOSE_LEAD_S, close_s / 2)
            self._record({"kind": "grasp", "sim_step": int(self.sim.steps), "close_step": start_step,
                          "monotonic_s": time.monotonic(), "primitive_id": (self.fast.primitive_id if self.fast is not None
                                                                           else self.moving_primitive),
                          "candidate_id": candidate.candidate_id,
                          "pre_close_xy_mm": candidate.pre_close_xy_mm, "pre_close_tcp_xy_mm": tcp_error,
                          "holding": final_robot.holding and not final_robot.gripper_transition, "close_s": close_s,
                          "tcp_xyz": final_robot.tcp_xyz,
                          **({"preclose_samples": preclose} if preclose is not None else {}),
                          **({"epoch": epoch} if self.fast is not None else {})})
        return reply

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
        if (payload["kind"] == "tracker_tick" and payload.get("p_world") is not None
                and payload.get("age_s") == 0 and not payload.get("occluded")
                and not payload.get("needs_reacquire")):
            self.latest_tracker_tick = payload
        if payload["kind"] == "moving_sample":
            self.moving_primitive = payload["primitive_id"]
            # Legacy Phase 3 metric streams still use the injection samples.
            if self.fast is not None and (truth := self.event_mgr.target_world_pos()) is not None:
                payload = {**payload, "reference_xyz": (self.sim.to_start @ np.r_[truth, 1.])[:3].tolist()}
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
        if self.fast is not None:
            payload["fast_loop_mode"] = self.fast.mode
        self.metrics_path.parent.mkdir(parents=True, exist_ok=True)
        self.metrics_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    def op_close(self) -> dict:
        try:
            if self.demo_rgb is not None:
                if self.sim.steps % 4:
                    self._save_demo_frame()
                self.demo_rgb = None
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
            if self._recorded_sim_step is not None:
                self.sim.step = self._recorded_sim_step
                self._recorded_sim_step = None
            self.demo_rgb = None
            if self.fast is not None:
                self.fast.close()
            self.fast = None
            if self.trace is not None:
                self.trace.close()
                self.trace = None
            if self.sam is not None:
                self.sam.close()
                self.sam = None
            self.tracking = self.tracking_input = None
        return super().op_close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0], allow_abbrev=False)
    parser.add_argument("--polling-mode", choices=POLLING_MODES)
    parser.add_argument("--tracker-mode", choices=TRACKER_MODES)
    parser.add_argument("--tracker-hz", choices=TRACKER_RATES, type=int)
    parser.add_argument("--fast-loop-mode", choices=FAST_LOOP_MODES)
    args, remaining = parser.parse_known_args()
    if args.polling_mode is not None:
        os.environ["RT_POLLING_MODE"] = args.polling_mode
    if args.fast_loop_mode is not None:
        os.environ["RT_FAST_LOOP_MODE"] = args.fast_loop_mode
    if args.tracker_mode is not None or args.tracker_hz is not None:
        tracker_spec = json.loads(os.environ.get("RT_TRACKER_SPEC_JSON", "{}"))
        if args.tracker_mode is not None:
            tracker_spec["mode"] = args.tracker_mode
        if args.tracker_hz is not None:
            tracker_spec["hz"] = args.tracker_hz
        os.environ["RT_TRACKER_SPEC_JSON"] = json.dumps(tracker_spec)
    server = InterruptibleLiberoServer()
    if os.environ.get("RT_FAST_LOOP_MODE") is not None:
        signal.signal(signal.SIGUSR1, server.request_fast_stop)
    serve_main(remaining, server)
