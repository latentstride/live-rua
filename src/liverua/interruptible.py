"""Non-destructive interruptible execution hook for turn-based RUA motion primitives.

Wraps an Arm controller's 20 Hz ``follow()`` loop to:
  1. Advance deterministic dynamic events every control step.
  2. Poll ``LiveObserver`` periodically (default 2 Hz = every 10 steps) or on event ticks.
  3. On ``PREEMPT``, safely brake and hold the current end-effector pose (5-step soft settle),
     then return ``preempted=True`` with semantic guidance so the host unwinds remaining stale
     statements in the Python cell via ``CallFailed("Preempted", ...)``.
"""
from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from liverua.benches.libero.tracking_input import AgentViewInput, robot_telemetry
from liverua.events import DynamicEventManager
from liverua.observer import LiveObserver, ObserverDecision, TrackingMonitor
from liverua.tracking import DriftEvent, RobotTelemetry

POLLING_MODES = ("upstream_exact", "clean_fixed")
ORACLE_MODES = ("oracle", "oracle_sem")


@dataclass
class InterruptMetrics:
    """Episode-level telemetry for continuous perception and preemption evaluation."""

    mode: str
    event_mode: str
    total_monitor_calls: int = 0
    num_preempts: int = 0
    true_preempts: int = 0
    false_preempts: int = 0
    speaks_without_preempt: int = 0
    interruption_latencies_steps: list[int] = field(default_factory=list)
    observer_latencies_ms: list[float] = field(default_factory=list)
    preempt_log: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        obs_ms = self.observer_latencies_ms
        return {
            "observer_mode": self.mode,
            "event_mode": self.event_mode,
            "total_monitor_calls": self.total_monitor_calls,
            "num_preempts": self.num_preempts,
            "true_preempts": self.true_preempts,
            "false_preempts": self.false_preempts,
            "false_preemption_rate": self.false_preempts / max(1, self.total_monitor_calls),
            "speaks_without_preempt": self.speaks_without_preempt,
            "interruption_latencies_steps": list(self.interruption_latencies_steps),
            "mean_interruption_latency_steps": (
                float(np.mean(self.interruption_latencies_steps))
                if self.interruption_latencies_steps
                else None
            ),
            "mean_interruption_latency_s": (
                float(np.mean(self.interruption_latencies_steps)) * 0.05
                if self.interruption_latencies_steps
                else None
            ),
            "observer_latency_ms_p50": float(np.percentile(obs_ms, 50)) if obs_ms else None,
            "observer_latency_ms_p90": float(np.percentile(obs_ms, 90)) if obs_ms else None,
            "preempt_log": self.preempt_log,
        }


def install_interruptible_arm(
    arm: Any,
    event_mgr: DynamicEventManager,
    observer: LiveObserver,
    monitor_interval: int = 10,
    metrics: InterruptMetrics | None = None,
    *,
    polling_mode: str = "upstream_exact",
    record: Callable[[dict[str, Any]], None] | None = None,
    observer_target: str | None = None,
    tracking: TrackingMonitor | None = None,
    tracking_input: AgentViewInput | None = None,
) -> InterruptMetrics:
    """Wrap ``arm.follow`` in-place with continuous perception and safe soft preemption."""
    if polling_mode not in POLLING_MODES or monitor_interval < 1:
        raise ValueError("expected a valid polling mode and a positive monitor interval")
    if metrics is None:
        metrics = InterruptMetrics(mode=observer.mode, event_mode=event_mgr.spec.mode)

    orig_follow = arm.follow
    unhandled_actionable_step: list[int] = []
    oracle = observer.mode in ORACLE_MODES
    clean_observer = polling_mode == "clean_fixed" and not oracle
    fuse = tracking is not None and tracking.mode == "fuse"
    if fuse and oracle:
        raise ValueError("fuse requires a sensor-based observer")
    if (tracking is None) != (tracking_input is None):
        raise ValueError("tracking requires a sensor adapter")
    primitive_id = 0

    def injection_tcp_world():
        try:
            return arm.sim.data.site_xpos[arm.sim.site_id].copy()
        except Exception:
            return None

    def record_injection(tcp_world, motion_origin):
        fired = event_mgr.on_control_step(arm.sim.steps, tcp_world=tcp_world)
        for ev in fired:
            if ev.actionable:
                unhandled_actionable_step.append(ev.sim_step)
            if record is not None:
                record({"kind": "ground_truth", "sim_step": ev.sim_step, "primitive_id": primitive_id,
                        "monotonic_s": ev.wall_time, "event_type": ev.event_type,
                        "actionable": ev.actionable, "payload": ev.payload})
        if motion_origin is not None:
            position = event_mgr.target_world_pos()
            record({"kind": "moving_sample", "sim_step": arm.sim.steps, "primitive_id": primitive_id,
                    "monotonic_s": time.monotonic(), "target": event_mgr.target_name,
                    "displacement_m": float(np.linalg.norm(position[:2] - motion_origin[:2])),
                    "active": event_mgr.moving_active and arm.sim.steps >= event_mgr.spec.start_step})
        return fired

    def sample_tracking(
        pack: dict, robot: RobotTelemetry, sim_time_s: float, sensor_ms: float,
    ) -> DriftEvent | None:
        t0 = time.perf_counter()
        frame = tracking_input.frame(pack, primitive_id, sim_time_s, robot,
                                     needs_roi=tracking.tracker.needs_reacquire)
        t1 = time.perf_counter()
        sample = tracking.sample(frame)
        if sample is None:
            return None
        observation, drift = sample
        tracker_ms = (time.perf_counter() - t1) * 1000
        if record is not None:
            now = time.monotonic()
            stamp = {"sim_step": arm.sim.steps, "primitive_id": primitive_id, "monotonic_s": now}
            record({"kind": "tracker_tick", **asdict(observation), **stamp, "eligible": drift.eligible,
                    "gated": drift.gated, "holding": robot.holding, "gripper_transition": robot.gripper_transition,
                    "delta_xy_m": drift.delta_xy_m, "displacement_m": drift.displacement_m,
                    "render_ms": sensor_ms, "adapter_ms": (t1 - t0) * 1000, "tracker_ms": tracker_ms})
            if drift.event is not None:
                record({"kind": "detect", **stamp, "source": "tracker", "reason": "object_moved",
                        **asdict(drift.event), "direction_xy": drift.event.direction_xy})
        return drift.event

    def observe_pack() -> tuple[dict, float]:
        t0 = time.perf_counter()
        pack = arm.sim.observe(["agentview"], robot_mask=False)
        return pack, (time.perf_counter() - t0) * 1000

    def tracking_telemetry(fingers_still: float) -> RobotTelemetry:
        robot = robot_telemetry(arm, fingers_still)
        if robot.holding or robot.gripper_transition:
            tracking.pause()
        return robot

    def tracker_tick_due(sent: int, interval: int) -> bool:
        clock = arm.sim.steps if polling_mode == "clean_fixed" else sent
        return clock % interval == 0

    def interruptible_follow(path, start, guard=True, strain=True):
        nonlocal primitive_id
        static_open = observer.mode == "none" and event_mgr.spec.mode == "static"
        if static_open and tracking is None:
            return orig_follow(path, start, guard=guard, strain=strain)

        from rua_harness.benches import arm as A

        planned = len(path)
        primitive_id += 1
        track_interval = round(1 / (A.DT * tracking.hz)) if tracking is not None else None
        if tracking is not None and planned and not arm.sim.over:
            robot = tracking_telemetry(A.FINGERS_STILL)
            pack, sensor_ms = observe_pack()
            sample_tracking(pack, robot, arm.sim.steps * A.DT, sensor_ms)

        if static_open and not fuse:
            # Keep the original open-loop controller and settle behavior in shadow.
            original_step = arm.step
            sent = 0

            def passive_step(*args, **kwargs):
                nonlocal sent
                alive = original_step(*args, **kwargs)
                sent += 1
                if alive and sent < planned:
                    robot = tracking_telemetry(A.FINGERS_STILL)
                    if tracker_tick_due(sent, track_interval):
                        pack, sensor_ms = observe_pack()
                        sample_tracking(pack, robot, arm.sim.steps * A.DT, sensor_ms)
                return alive

            arm.step = passive_step
            try:
                return orig_follow(path, start, guard=guard, strain=strain)
            finally:
                arm.step = original_step

        goal_site = path[-1] if path else start
        arm.came_from = arm.sim.arm_joints()
        arm.integral[:] = 0.0
        steps, behind, blocked, alive = 0, 0, False, not arm.sim.over
        stretched, jammed, margin = False, False, arm.elbow.margin(arm.bend())
        preempted, preempt_dec = False, None

        moving = record is not None and event_mgr.spec.mode == "moving_target"
        motion_origin = event_mgr.target_world_pos() if moving else None
        for i, pose in enumerate(path):
            if not alive:
                break
            before = path[i - 1] if i > 0 else start
            after = path[i + 1] if i + 1 < planned else pose
            alive = arm.step(arm.arm_command(before, pose, after))
            steps += 1

            fired = record_injection(injection_tcp_world(), motion_origin)
            robot = tracking_telemetry(A.FINGERS_STILL) if tracking is not None else None

            if strain and arm.straining():
                jammed = True
                break
            stretched, margin = arm._stretching(margin)
            if guard and stretched:
                break
            stretched = False
            lag_m, lag_r = arm._lag(pose)
            if lag_m > A.VERY_FAR[0] or lag_r > A.VERY_FAR[1] or arm._not_keeping_up(lag_m, lag_r, before, after):
                behind += 1
            else:
                behind = 0
            if behind >= A.BLOCKED_STEPS:
                blocked = True
                break

            due = (arm.sim.steps % monitor_interval == 0 if clean_observer
                   else steps % monitor_interval == 0 or (not fuse and bool(fired)))
            monitor_due = observer.mode != "none" and due and steps < planned
            tracker_due = (tracking is not None and alive and steps < planned
                           and tracker_tick_due(steps, track_interval))
            dec = ObserverDecision("SILENT")
            decision_target = observer_target
            visual = None
            if tracker_due or monitor_due:
                obs_pack, sensor_ms = observe_pack()
            if tracker_due:
                visual = sample_tracking(obs_pack, robot, arm.sim.steps * A.DT, sensor_ms)
                if fuse and visual is not None and observer.mode != "none":
                    monitor_due |= bool(event_mgr.pending_utterances)
            if monitor_due:
                rgb = obs_pack["images"]["agentview"]
                tcp = arm.sim.tcp()
                exec_state = {
                    "op": "goto",
                    "sent": steps,
                    "planned": planned,
                    "progress_pct": 100.0 * steps / max(1, planned),
                    "tcp_x": float(tcp[0, 3]),
                    "tcp_y": float(tcp[1, 3]),
                    "tcp_z": float(tcp[2, 3]),
                    "holding": bool(arm.grip_goal > 0.0 and arm.sim.finger_width() > 0.004),
                }
                utts = event_mgr.pop_utterances()
                if clean_observer or fuse:
                    utts = [{"text": u["text"]} for u in utts]

                oracle_sig = None
                if oracle:
                    act_utt = [u for u in utts if u.get("actionable")]
                    if act_utt:
                        oracle_sig = {
                            "actionable": True,
                            "reason": "human_redirect",
                            "guidance": act_utt[-1].get("text", ""),
                        }
                    elif unhandled_actionable_step and event_mgr.spec.mode in ("sudden_shift", "moving_target"):
                        disp = event_mgr.target_displacement_since_last()
                        obj_lbl = (event_mgr._obj_name or "target object").replace("_", " ")
                        oracle_sig = {
                            "actionable": True,
                            "reason": "object_moved",
                            "guidance": f"Target {obj_lbl} shifted by ~{disp * 100:.0f} cm; re-perceive workspace and replan grasp.",
                        }

                sampled_at = time.monotonic() if record is not None else None
                dec = observer.observe(
                    rgb_frame=rgb,
                    sim_time_s=arm.sim.steps * A.DT,
                    exec_state=exec_state,
                    utterances=utts,
                    oracle_signal=oracle_sig,
                )
                if record is not None:
                    decision_time = time.monotonic()
                    decision_target = (event_mgr.target_name if oracle and dec.reason == "object_moved"
                                       else observer_target)
                    record({"kind": "monitor_tick", "sim_step": arm.sim.steps, "primitive_id": primitive_id,
                            "sample_monotonic_s": sampled_at, "monotonic_s": decision_time,
                            "action": dec.action, "reason": dec.reason, "target": decision_target,
                            **({"decision_eligible": tracking.uses_monitor_preempt(dec)}
                               if fuse and dec.action == "PREEMPT" else {})})
                metrics.total_monitor_calls += 1
                metrics.observer_latencies_ms.append(dec.latency_ms)
                metrics.preempt_log.append(
                    {
                        "kind": "monitor_tick",
                        "sim_step": arm.sim.steps,
                        "sent": steps,
                        "planned": planned,
                        "action": dec.action,
                        "reason": dec.reason,
                        "raw": dec.raw_text[:160],
                        "latency_ms": round(dec.latency_ms, 1),
                    }
                )

            if fuse:
                dec = tracking.arbitrate(dec, visual)
                if dec.guidance_data is not None:
                    decision_target = dec.guidance_data["target"]
            if dec.action == "SPEAK":
                metrics.speaks_without_preempt += 1
            elif dec.action == "PREEMPT":
                if record is not None:
                    detail = ({"source": "tracker", "guidance_data": dec.guidance_data}
                              if dec.guidance_data is not None else {})
                    record({"kind": "preempt", "sim_step": arm.sim.steps, "primitive_id": primitive_id,
                            "monotonic_s": time.monotonic(), "reason": dec.reason, "target": decision_target,
                            **detail})
                preempted = True
                preempt_dec = dec
                metrics.num_preempts += 1
                if unhandled_actionable_step:
                    trig = unhandled_actionable_step.pop(0)
                    metrics.true_preempts += 1
                    metrics.interruption_latencies_steps.append(max(0, arm.sim.steps - trig))
                elif event_mgr.spec.mode == "moving_target" and event_mgr.target_displacement_since_last() >= 0.03:
                    metrics.true_preempts += 1
                else:
                    metrics.false_preempts += 1

                if dec.guidance_data is None:
                    event_mgr.mark_observed()
                switched = observer.apply_preempt_update(dec, event_mode="" if clean_observer or fuse else event_mgr.spec.mode)
                if switched and tracking is not None:
                    tracking.tracker.clear_target()
                    tracking_input.clear_target()
                metrics.preempt_log.append(
                    {
                        "sim_step": arm.sim.steps,
                        "sent": steps,
                        "planned": planned,
                        "reason": dec.reason,
                        "speech": dec.speech,
                        "guidance": dec.guidance,
                        "latency_ms": dec.latency_ms,
                    }
                )
                break

        settled, stalled = 0, False
        if preempted:
            _, hold_now = arm.site_now()
            for _ in range(5):
                if not alive or arm.resting():
                    break
                alive = arm.step(arm.arm_command(hold_now, hold_now, hold_now))
                steps += 1
                settled += 1
                if fuse:
                    # Disturbances are independent of the command; observe any real onset during braking.
                    record_injection(injection_tcp_world(), motion_origin)
            arm.integral[:] = 0.0
            _, arm.hold = arm.site_now()
            err_m, err_r = arm._lag(goal_site)
            _, now = arm.site_now()
            return {
                "moved": True,
                "reached": False,
                "blocked": False,
                "stretched": False,
                "jammed": False,
                "preempted": True,
                "preempt_reason": preempt_dec.reason if preempt_dec else "preempt",
                "preempt_speech": preempt_dec.speech if preempt_dec else "",
                "preempt_guidance": preempt_dec.guidance if preempt_dec else "",
                **({"preempt_guidance_data": preempt_dec.guidance_data}
                   if preempt_dec and preempt_dec.guidance_data is not None else {}),
                "steps": steps,
                "planned_steps": planned,
                "settled": settled,
                "stalled": False,
                "err_m": float(err_m),
                "err_deg": float(np.degrees(err_r)),
                "pose": now,
                "alive": alive,
            }

        if not blocked and not stretched and not jammed:
            for _ in range(A.SETTLE_STEPS):
                if not alive:
                    break
                lag_m, lag_r = arm._lag(goal_site)
                if lag_m < arm.settle_tol[0] and lag_r < arm.settle_tol[1] and (not arm.settle_rest or arm.resting()):
                    break
                alive = arm.step(arm.arm_command(goal_site, goal_site, goal_site))
                steps += 1
                settled += 1
        gave_way, (back, moved_gw) = 0, (False, 0.0)
        if jammed or stretched:
            gave_way, alive = arm.give_way(None if jammed else arm.came_from)
            back, moved_gw = arm.last_give_way
            steps += gave_way
        err_m, err_r = arm._lag(goal_site)
        reached = not blocked and not stretched and not jammed and err_m < A.ARRIVED[0] and err_r < A.ARRIVED[1]
        _, now = arm.site_now()
        arm.hold = now.copy()
        return {
            "moved": True,
            "reached": bool(reached),
            "blocked": bool(blocked),
            "stretched": bool(stretched),
            "jammed": bool(jammed),
            "preempted": False,
            "steps": steps,
            "planned_steps": planned,
            "settled": settled,
            "stalled": bool(stalled),
            "gave_way": int(gave_way > 0),
            "gave_way_back": bool(back),
            "gave_way_m": float(moved_gw),
            "err_m": float(err_m),
            "err_deg": float(np.degrees(err_r)),
            "pose": now,
            "alive": alive,
        }

    arm.follow = interruptible_follow
    return metrics
