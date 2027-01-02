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

from liverua.benches.libero.fast_vision import FastExecution, VisionRequest
from liverua.benches.libero.tracking_input import AgentViewInput, robot_telemetry
from liverua.events import DynamicEventManager
from liverua.observer import VISUAL_DRIFT_REASONS, LiveObserver, ObserverDecision, TrackingMonitor
from liverua.tracking import DriftEvent, RobotTelemetry
from liverua.tracking.servo import CLOSE_RADIUS_M, DT, MAX_ALIGNMENT_STEPS, TerminalServo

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
    fast: FastExecution | None = None,
) -> InterruptMetrics:
    """Wrap ``arm.follow`` in-place with continuous perception and safe soft preemption."""
    if polling_mode not in POLLING_MODES or monitor_interval < 1:
        raise ValueError("expected a valid polling mode and a positive monitor interval")
    if metrics is None:
        metrics = InterruptMetrics(mode=observer.mode, event_mode=event_mgr.spec.mode)

    orig_follow = arm.follow
    original_arm_step = arm.step
    unhandled_actionable_step: list[int] = []
    oracle = observer.mode in ORACLE_MODES
    clean_observer = polling_mode == "clean_fixed" and not oracle
    fuse = tracking is not None and tracking.mode == "fuse"
    if fuse and oracle:
        raise ValueError("fuse requires a sensor-based observer")
    if (tracking is None) != (tracking_input is None):
        raise ValueError("tracking requires a sensor adapter")
    primitive_id = 0
    motion_origin = None
    last_fired = []

    if fast is not None:
        def fenced_step(*args, **kwargs):
            nonlocal last_fired
            fast.service_stop()
            before = int(arm.sim.steps)
            allowed, alive = fast.gate.write(
                fast.command_epoch, before + 1, lambda: original_arm_step(*args, **kwargs),
                permit=fast.can_write)
            fast.service_stop()
            last_fired = (record_injection(injection_tcp_world(), motion_origin)
                          if allowed and arm.sim.steps > before else [])
            return allowed and alive

        arm.step = fenced_step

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
        record_tracking(observation, drift, robot, sensor_ms, (t1 - t0) * 1000, tracker_ms,
                        int(arm.sim.steps), primitive_id)
        return drift.event

    def record_tracking(observation, drift, robot, render_ms, adapter_ms, tracker_ms,
                        sample_step, sampled_primitive, *, tick=True, event=True):
        if record is None:
            return
        stamp = {"sim_step": int(arm.sim.steps), "primitive_id": sampled_primitive,
                 "monotonic_s": time.monotonic()}
        if tick:
            record({"kind": "tracker_tick", **asdict(observation), **stamp, "eligible": drift.eligible,
                    "gated": drift.gated, "holding": robot.holding, "gripper_transition": robot.gripper_transition,
                    "delta_xy_m": drift.delta_xy_m, "displacement_m": drift.displacement_m,
                    "render_ms": render_ms, "adapter_ms": adapter_ms, "tracker_ms": tracker_ms,
                    **({"sample_step": sample_step} if fast is not None else {})})
        if event and drift.event is not None:
            record({"kind": "detect", **stamp, "source": "tracker", "reason": "object_moved",
                    **asdict(drift.event), "direction_xy": drift.event.direction_xy,
                    **({"sample_step": sample_step} if fast is not None else {})})

    def send_tracking(pack, robot, step, sensor_ms):
        if fast is not None and fast.vision is not None:
            sensor_pack = {key: pack[key] for key in ("step", "images", "depth", "cameras") if key in pack}
            fast.vision.submit(VisionRequest(fast.command_epoch, step, primitive_id, step * DT,
                                             sensor_pack, robot, sensor_ms))
            return None
        return sample_tracking(pack, robot, step * DT, sensor_ms)

    def observe_pack() -> tuple[dict, float]:
        t0 = time.perf_counter()
        pack = arm.sim.observe(["agentview"], robot_mask=False)
        return pack, (time.perf_counter() - t0) * 1000

    def tracking_telemetry(fingers_still: float) -> RobotTelemetry:
        robot = robot_telemetry(arm, fingers_still, track_between_fingers=bool(
            fast is not None and fast.approach is not None and fast.approach.moving))
        if tracking is not None and (fast is None or fast.vision is None) and (robot.holding or robot.gripper_transition):
            tracking.pause()
        return robot

    def tracker_tick_due(sent: int, interval: int) -> bool:
        clock = arm.sim.steps if polling_mode == "clean_fixed" else sent
        return clock % interval == 0

    def interruptible_follow(path, start, guard=True, strain=True):
        nonlocal primitive_id, motion_origin
        static_open = observer.mode == "none" and event_mgr.spec.mode == "static"
        if static_open and tracking is None and fast is None:
            return orig_follow(path, start, guard=guard, strain=strain)

        from rua_harness.benches import arm as A

        planned = len(path)
        primitive_id += 1
        approach = None if fast is None else fast.approach
        servo = None
        snapshot = None
        recorded_sample = -1
        if fast is not None:
            fast.primitive_id = primitive_id
            if planned and approach is not None:
                base_from_link = arm.site_now()[0]
                link_from_base = np.linalg.inv(base_from_link)
                speed = float(np.clip(approach.speed, A.MIN_SPEED, A.ARM_SPEED))
                if approach.align and approach.servo is not None:
                    servo = approach.servo
                    servo.begin_alignment(primitive_id, base_from_link @ path[-1])
                else:
                    servo = TerminalServo(fast.mode, approach.target, fast.command_epoch, primitive_id,
                                          base_from_link @ path[-1], speed=A.ARM_SPEED if approach.moving else speed,
                                          acceleration=A.ARM_ACCEL if approach.moving else A.ARM_ACCEL * speed / A.ARM_SPEED,
                                          check_pose=approach.check_pose, moving=approach.moving)
                    approach.servo = servo
                if approach.starts == 0 and record is not None:
                    record({"kind": "terminal_approach", "sim_step": int(arm.sim.steps),
                            "monotonic_s": time.monotonic(), "primitive_id": primitive_id,
                            "target": approach.target, "epoch": fast.command_epoch,
                            "candidate_id": approach.candidate_id, "ast_marked": approach.ast_marked})
                approach.starts += 1
        active_servo = servo is not None and fast.mode != "off"
        async_monitor = servo is not None and fast.vision is not None

        def read_vision():
            nonlocal snapshot, recorded_sample
            if fast is None or fast.vision is None:
                return None
            latest, events = fast.vision.take()
            if latest is not None and latest.request.epoch == fast.command_epoch:
                snapshot = latest.snapshot
                req = latest.request
                if req.step > recorded_sample:
                    record_tracking(snapshot.observation, latest.drift, req.robot, req.render_ms,
                                    latest.adapter_ms, latest.tracker_ms, req.step, req.primitive_id, event=False)
                    recorded_sample = req.step
            visual = None
            for result in events:
                req = result.request
                if req.epoch != fast.command_epoch or req.primitive_id != primitive_id:
                    continue
                record_tracking(result.snapshot.observation, result.drift, req.robot, req.render_ms,
                                result.adapter_ms, result.tracker_ms, req.step, req.primitive_id, tick=False)
                visual = result.drift.event
            return visual

        def propose(pose, before, after, remaining):
            begin = time.perf_counter()
            robot = tracking_telemetry(A.FINGERS_STILL)
            reach_s = remaining * DT
            if not approach.moving:
                reach_s = max(reach_s, np.linalg.norm((base_from_link @ pose)[:3, 3] - robot.tcp_xyz) / speed)
            decision = servo.step(base_from_link @ pose, base_from_link @ before, base_from_link @ after,
                                  now_s=arm.sim.steps * DT, reach_close_s=reach_s + fast.close_s,
                                  snapshot=snapshot, robot=robot)
            if approach.align:
                approach.pre_close_xy_mm = None
                if decision.observed_xy is not None:
                    residual = np.asarray(robot.tcp_xyz[:2]) - decision.observed_xy
                    approach.pre_close_xy_mm = 1000 * float(np.linalg.norm(residual))
            if fast.mode == "off" or decision.fallback or not any(decision.offset_xy):
                corrected, following = pose, after
            else:
                # Transform only the base XY translation. Keep path orientation bit-for-bit.
                translation = link_from_base[:3, :3] @ np.r_[decision.offset_xy, 0.]
                corrected, following = pose.copy(), after.copy()
                corrected[:3, 3] += translation
                following[:3, 3] += translation
            return decision, corrected, following, (time.perf_counter() - begin) * 1000, robot

        def record_servo(decision, added_ms, elapsed_ms, robot, step):
            approach.ticks += 1
            approach.engages += int(decision.engaged)
            approach.reject_reason = decision.fallback or servo.reject_reason
            if record is None:
                return
            stamp = {"sim_step": int(arm.sim.steps), "control_step": step,
                     "monotonic_s": time.monotonic(), "primitive_id": primitive_id,
                     "target": approach.target, "epoch": fast.command_epoch,
                     "candidate_id": approach.candidate_id}
            observation = snapshot.observation if snapshot is not None else None
            estimate = snapshot.velocity if snapshot is not None else None
            record({"kind": "servo_tick", **stamp, "added_ms": added_ms, "control_ms": elapsed_ms,
                    "overrun": elapsed_ms > DT * 1000, "offset_xy_m": decision.offset_xy,
                    "alignment": approach.align, "reject_reason": approach.reject_reason,
                    "intercept_xy_m": decision.intercept_xy, "tcp_xyz": robot.tcp_xyz,
                    "holding": robot.holding, "gripper_transition": robot.gripper_transition,
                    "observation_step": snapshot.seq if snapshot is not None and observation.fresh else None,
                    "estimate_xyz": observation.p_world if observation is not None and observation.fresh else None,
                    "velocity_xyz": estimate.v_hat if estimate is not None and estimate.valid else None,
                    "velocity_status": estimate.status if estimate is not None else None,
                    "velocity_residual_m": estimate.residual_m if estimate is not None else None,
                    "velocity_uncertainty_m_s": estimate.uncertainty_m_s if estimate is not None else None,
                    "velocity_n_samples": estimate.n_samples if estimate is not None else 0,
                    "age_s": (step * DT - observation.sim_time_s + observation.age_s
                              if observation is not None and observation.age_s is not None else None)})
            if decision.engaged:
                record({"kind": "servo_engage", **stamp})
            if decision.fallback:
                record({"kind": "servo_fallback", **stamp, "reason": decision.fallback})

        def record_monitor(dec, step, sent, sampled_at):
            target = (event_mgr.target_name if oracle and dec.reason == "object_moved" else observer_target)
            if record is not None:
                current_step = int(arm.sim.steps)
                record({"kind": "monitor_tick", "sim_step": current_step, "primitive_id": primitive_id,
                        **({"sample_step": step} if current_step != step else {}),
                        "sample_monotonic_s": sampled_at, "monotonic_s": time.monotonic(),
                        "action": dec.action, "reason": dec.reason, "target": target,
                        **({"decision_eligible": tracking.uses_monitor_preempt(dec)}
                           if fuse and dec.action == "PREEMPT" else {})})
            metrics.total_monitor_calls += 1
            metrics.observer_latencies_ms.append(dec.latency_ms)
            metrics.preempt_log.append({
                "kind": "monitor_tick", "sim_step": step, "sent": sent, "planned": planned,
                "action": dec.action, "reason": dec.reason, "raw": dec.raw_text[:160],
                "latency_ms": round(dec.latency_ms, 1),
            })
            return target

        track_interval = round(1 / (A.DT * tracking.hz)) if tracking is not None else None
        if tracking is not None and planned and not arm.sim.over:
            robot = tracking_telemetry(A.FINGERS_STILL)
            pack, sensor_ms = observe_pack()
            send_tracking(pack, robot, arm.sim.steps, sensor_ms)
            if approach is not None and approach.moving and fast.vision is not None:
                fast.vision.wait_for_sample(int(arm.sim.steps))

        if static_open and not fuse and fast is None:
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
        actual_before = start
        terminal_preempt = None

        moving = record is not None and event_mgr.spec.mode == "moving_target"
        motion_origin = event_mgr.target_world_pos() if moving else None
        for i, pose in enumerate(path):
            if not alive:
                break
            if fast is not None:
                fast.service_stop()
                terminal_preempt = fast.gate.reason(fast.command_epoch)
                if terminal_preempt is not None:
                    break
            tick_start = time.perf_counter()
            control_step = int(arm.sim.steps)
            visual = read_vision()
            previous = path[i - 1] if i > 0 else start
            before = actual_before
            after = path[i + 1] if i + 1 < planned else pose
            correction = None
            if servo is not None:
                correction = propose(pose, previous, after, planned - i)
                decision, pose, after, added_ms, servo_robot = correction
                if decision.fallback is not None:
                    record_servo(decision, added_ms, (time.perf_counter() - tick_start) * 1000,
                                 servo_robot, control_step)
                    terminal_preempt = "servo_" + decision.fallback
                    break
                goal_site = pose if i + 1 == planned else goal_site
            alive = arm.step(arm.arm_command(before, pose, after))
            if fast is not None and fast.gate.reason(fast.command_epoch) is not None:
                terminal_preempt = fast.gate.reason(fast.command_epoch)
                if arm.sim.steps > control_step:
                    steps += 1
                    if correction is not None:
                        record_servo(decision, added_ms, (time.perf_counter() - tick_start) * 1000,
                                     servo_robot, control_step)
                break
            actual_before = pose
            steps += 1

            fired = last_fired if fast is not None else record_injection(injection_tcp_world(), motion_origin)
            robot = tracking_telemetry(A.FINGERS_STILL) if tracking is not None else None

            if strain and arm.straining():
                jammed = True
                if correction is not None:
                    record_servo(decision, added_ms, (time.perf_counter() - tick_start) * 1000,
                                 servo_robot, control_step)
                break
            stretched, margin = arm._stretching(margin)
            if guard and stretched:
                if correction is not None:
                    record_servo(decision, added_ms, (time.perf_counter() - tick_start) * 1000,
                                 servo_robot, control_step)
                break
            stretched = False
            lag_m, lag_r = arm._lag(pose)
            if lag_m > A.VERY_FAR[0] or lag_r > A.VERY_FAR[1] or arm._not_keeping_up(lag_m, lag_r, before, after):
                behind += 1
            else:
                behind = 0
            if behind >= A.BLOCKED_STEPS:
                blocked = True
                if correction is not None:
                    record_servo(decision, added_ms, (time.perf_counter() - tick_start) * 1000,
                                 servo_robot, control_step)
                break

            due = (arm.sim.steps % monitor_interval == 0 if clean_observer
                   else steps % monitor_interval == 0 or (not fuse and bool(fired)))
            monitor_due = observer.mode != "none" and due and steps < planned
            if fast is not None and observer.mode != "none" and event_mgr.pending_utterances:
                monitor_due = True
            tracker_due = (tracking is not None and alive and (steps < planned or servo is not None)
                           and tracker_tick_due(steps, track_interval))
            dec = ObserverDecision("SILENT")
            decision_target = observer_target
            if tracker_due or monitor_due:
                obs_pack, sensor_ms = observe_pack()
            if tracker_due:
                sampled = send_tracking(obs_pack, robot, arm.sim.steps, sensor_ms)
                visual = visual or sampled
                if fuse and visual is not None and observer.mode != "none":
                    monitor_due |= bool(event_mgr.pending_utterances)
            if async_monitor:
                pending = fast.take_monitor(observer, discard=bool(event_mgr.pending_utterances))
                if pending is not None:
                    poll, dec = pending
                    decision_target = record_monitor(dec, poll.step, poll.sent, poll.sampled_at)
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

                sampled_at = time.monotonic()
                inputs = {"rgb_frame": rgb, "sim_time_s": arm.sim.steps * A.DT, "exec_state": exec_state,
                          "utterances": utts, "oracle_signal": oracle_sig}
                if async_monitor and not utts:
                    if dec.action != "PREEMPT":
                        fast.submit_monitor(observer, int(arm.sim.steps), steps, sampled_at, **inputs)
                else:
                    dec = observer.observe(**inputs)
                    decision_target = record_monitor(dec, int(arm.sim.steps), steps, sampled_at)

            if fuse:
                dec = tracking.arbitrate(dec, None if active_servo else visual)
                if dec.guidance_data is not None:
                    decision_target = dec.guidance_data["target"]
            if correction is not None:
                record_servo(decision, added_ms, (time.perf_counter() - tick_start) * 1000,
                             servo_robot, control_step)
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
                switched = observer.apply_preempt_update(dec, event_mode="" if clean_observer or fuse else event_mgr.spec.mode)
                if fast is not None:
                    fast.stop(dec.reason, clear_target=switched)
                metrics.num_preempts += 1
                if unhandled_actionable_step:
                    trig = unhandled_actionable_step.pop(0)
                    metrics.true_preempts += 1
                    metrics.interruption_latencies_steps.append(max(0, arm.sim.steps - trig))
                elif (fast is None and event_mgr.spec.mode == "moving_target"
                      and event_mgr.target_displacement_since_last() >= 0.03):
                    metrics.true_preempts += 1
                else:
                    metrics.false_preempts += 1

                if fast is None and dec.guidance_data is None:
                    event_mgr.mark_observed()
                if switched and tracking is not None and (fast is None or fast.vision is None):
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
        if active_servo and not (preempted or terminal_preempt or blocked or stretched or jammed):
            nominal_goal = path[-1]
            aligned = False
            for _ in range(MAX_ALIGNMENT_STEPS if approach.align else A.SETTLE_STEPS):
                if not alive:
                    break
                fast.service_stop()
                terminal_preempt = fast.gate.reason(fast.command_epoch)
                if terminal_preempt is not None:
                    break
                pending = fast.take_monitor(observer, discard=bool(event_mgr.pending_utterances))
                if pending is not None:
                    poll, monitor = pending
                    record_monitor(monitor, poll.step, poll.sent, poll.sampled_at)
                    if monitor.action == "PREEMPT" and monitor.reason not in VISUAL_DRIFT_REASONS:
                        preempt_dec = monitor
                        terminal_preempt = monitor.reason
                        break
                lag_m, lag_r = arm._lag(goal_site)
                if (not approach.align and lag_m < arm.settle_tol[0] and lag_r < arm.settle_tol[1]
                        and (not arm.settle_rest or arm.resting())):
                    break
                tick_start = time.perf_counter()
                control_step = int(arm.sim.steps)
                read_vision()
                decision, corrected, following, added_ms, servo_robot = propose(
                    nominal_goal, nominal_goal, nominal_goal, 0)
                if decision.fallback is not None:
                    terminal_preempt = "servo_" + decision.fallback
                elif (approach.align and approach.pre_close_xy_mm is not None
                      and approach.pre_close_xy_mm <= CLOSE_RADIUS_M * 1000
                      and decision.intercept_xy is not None
                      and np.linalg.norm(np.asarray(servo_robot.tcp_xyz[:2]) - decision.intercept_xy) <= CLOSE_RADIUS_M
                      and not event_mgr.pending_utterances):
                    approach.aligned = aligned = True
                else:
                    alive = arm.step(arm.arm_command(actual_before, corrected, following))
                    terminal_preempt = fast.gate.reason(fast.command_epoch)
                    if terminal_preempt is None:
                        steps += 1
                        settled += 1
                        goal_site = actual_before = corrected
                        if observer.mode != "none" and event_mgr.pending_utterances:
                            # Return control to the same human-priority monitor path handoff.
                            # The next waypoint must wait for interpretation of the new speech.
                            pack, _ = observe_pack()
                            sampled_at = time.monotonic()
                            human = observer.observe(
                                rgb_frame=pack["images"]["agentview"], sim_time_s=arm.sim.steps * DT,
                                exec_state={"op": "goto", "holding": servo_robot.holding},
                                utterances=[{"text": u["text"]} for u in event_mgr.pop_utterances()],
                            )
                            record_monitor(human, int(arm.sim.steps), steps, sampled_at)
                            if human.action == "PREEMPT" and human.reason not in VISUAL_DRIFT_REASONS:
                                preempt_dec = human
                                terminal_preempt = human.reason
                        if tracking is not None and alive:
                            pack, sensor_ms = observe_pack()
                            send_tracking(pack, tracking_telemetry(A.FINGERS_STILL), arm.sim.steps, sensor_ms)
                record_servo(decision, added_ms, (time.perf_counter() - tick_start) * 1000,
                             servo_robot, control_step)
                if terminal_preempt is not None or aligned:
                    break
                jammed = strain and arm.straining()
                stretched, margin = arm._stretching(margin)
                stretched = stretched and guard
                if jammed or stretched:
                    break

            if approach.align and not (aligned or terminal_preempt):
                terminal_preempt = "servo_" + (approach.reject_reason or "alignment_timeout")

        if terminal_preempt is not None:
            preempted = True
            switched = preempt_dec is not None and observer.apply_preempt_update(preempt_dec, event_mode="")
            preempt_dec = preempt_dec or ObserverDecision(
                "PREEMPT", reason=terminal_preempt, guidance="Hold and re-localize the target before replanning.")
            if fast.gate.reason(fast.command_epoch) is None:
                fast.stop(terminal_preempt, clear_target=switched)
            metrics.num_preempts += 1
            if record is not None:
                record({"kind": "preempt", "sim_step": int(arm.sim.steps), "primitive_id": primitive_id,
                        "monotonic_s": time.monotonic(), "source": "servo", "reason": terminal_preempt,
                        "target": approach.target if approach is not None else None})
        if preempted:
            alive = not arm.sim.over
            _, hold_now = arm.site_now()
            hold_epoch = fast.gate.epoch if fast is not None else None
            for _ in range(5):
                if not alive or arm.resting():
                    break
                hold = arm.arm_command(hold_now, hold_now, hold_now)
                if fast is None:
                    alive = original_arm_step(hold)
                else:
                    fast.service_stop()
                    written, alive = fast.gate.write(hold_epoch, int(arm.sim.steps) + 1,
                                                     lambda: original_arm_step(hold), permit=fast.can_write)
                    if not written:
                        break
                steps += 1
                settled += 1
                if fuse or fast is not None:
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

        if not active_servo and not blocked and not stretched and not jammed:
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
            **({"servo_goal_xyz": (base_from_link @ goal_site)[:3, 3].tolist()}
               if active_servo and approach.moving and approach.engages else {}),
            "pose": now,
            "alive": alive,
        }

    arm.follow = interruptible_follow
    return metrics
