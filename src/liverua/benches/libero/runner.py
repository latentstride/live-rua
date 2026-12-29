"""CLI runner for closed-loop LIBERO-Live & verifiable Goal-Switch evaluation."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
from typing import Any

import numpy as np

from liverua.benches.libero.context_window import bounded_ask
from liverua.benches.libero.terminal import TERMINAL_MARK, mark_terminal_approaches
from liverua.interruptible import ORACLE_MODES, POLLING_MODES
from liverua.observer import TRACKER_MODES, TRACKER_RATES
from liverua.tracking.servo import FAST_LOOP_MODES, MAX_OFFSET_M

FENCED_OPS = ("goto", "arc", "push_arc", "home", "gripper", "wait")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Run LiveRUA closed-loop evaluation on LIBERO-Live")
    p.add_argument("--task", default="libero_spatial_t0")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--profile", default="libero")
    p.add_argument("--python", required=True, help="Path to LIBERO Python executable")
    p.add_argument("--egl", default="0")
    p.add_argument("--out", required=True)
    # Frozen RUA Planner (Fast-RUA) endpoint
    p.add_argument("--api-base", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--sam3-url", default="")
    p.add_argument("--depth", action="store_true", default=True)
    p.add_argument("--max-turns", type=int, default=25)
    p.add_argument("--budget-s", type=float, default=240.0)
    # Dynamic event config
    p.add_argument(
        "--event-mode",
        default="static",
        choices=["static", "moving_target", "sudden_shift", "human_bargein", "human_distractor"],
    )
    p.add_argument("--target-obj", default=None)
    p.add_argument("--speed", type=float, default=0.08)
    p.add_argument("--start-step", type=int, default=0)
    p.add_argument("--mean-reversal-s", type=float, default=12.0)
    p.add_argument("--trigger-step", type=int, default=35)
    p.add_argument("--trigger-dist-m", type=float, default=None)
    p.add_argument("--shift-dx", type=float, default=0.0)
    p.add_argument("--shift-dy", type=float, default=0.12)
    p.add_argument("--utterance", default="")
    p.add_argument("--alt-obj", default="")
    p.add_argument("--alt-dst", default="")
    # Streaming Monitor (LiveObserver) config
    p.add_argument(
        "--observer-mode",
        default="none",
        choices=["none", "naive_joyai", "exec_aware", "binary_stop", "binary_stop_fwd", "decoupled_vcd", "oracle", "oracle_sem"],
    )
    p.add_argument("--observer-api-base", default="http://127.0.0.1:7060/v1")
    p.add_argument("--observer-model", default="rtrua_lora_v25")
    p.add_argument("--monitor-interval", type=int, default=10)
    p.add_argument("--polling-mode", choices=POLLING_MODES, default="upstream_exact")
    p.add_argument("--observer-target", help="Pre-registered visual target identity for offline scoring")
    p.add_argument("--eval-target-label", help="Offline label for the bound simulation target")
    p.add_argument("--tracker-mode", choices=TRACKER_MODES)
    p.add_argument("--tracker-hz", type=int, choices=TRACKER_RATES)
    p.add_argument("--fast-loop-mode", choices=FAST_LOOP_MODES, default=argparse.SUPPRESS,
                   help="Terminal approach ablation (default: off)")
    p.add_argument("--evaluation-variant", help="Paired manifest variant label")
    p.add_argument("--tracker-target", default="", help="Visual label for tracker ROI and SAM3 text acquisition")
    p.add_argument("--tracker-bbox", type=int, nargs=4, metavar=("X0", "Y0", "X1", "Y1"),
                   help="First agentview ROI in half-open pixel bounds")
    p.add_argument("--perception-backend", choices=("sam3", "open_vocab_gdino_sam2", "cpu_fallback", "fallback", "unspecified"), default="unspecified")
    p.add_argument("--context-tokens", type=int, help="Use the vLLM chat tokenizer before a planner request")
    p.add_argument("--demo-rgb", action="store_true", help="Save agentview RGB at 5 Hz of simulation time")
    p.add_argument("--record-eval", action="store_true", help="Record the offline telemetry in upstream_exact")
    p.add_argument("--episode-cohort", default="", help="Optional cohort label for offline grouping")
    args = p.parse_args()
    args.fast_loop_eval = hasattr(args, "fast_loop_mode")
    args.fast_loop_mode = getattr(args, "fast_loop_mode", "off")
    active = args.fast_loop_mode != "off"
    args.tracker_mode = args.tracker_mode or ("fuse" if active else "off")
    args.tracker_hz = args.tracker_hz or (20 if active else 2)
    if active and (args.tracker_mode != "fuse" or args.tracker_hz != 20):
        p.error("active fast loop requires --tracker-mode fuse --tracker-hz 20")
    if args.tracker_mode == "fuse" and args.observer_mode in ORACLE_MODES:
        p.error("--tracker-mode fuse requires a sensor-based observer")
    if args.tracker_bbox is not None:
        x0, y0, x1, y1 = args.tracker_bbox
        if not (0 <= x0 < x1 and 0 <= y0 < y1):
            p.error("--tracker-bbox requires nonnegative, increasing pixel bounds")
    return args


def main() -> None:
    args = parse_args()
    from rua_harness.benches import session as _bench_session
    from rua_harness.benches.libero.host import LiberoHost
    from rua_harness.benches.libero.session import LiberoSession
    from rua_harness.kernel.host import CallFailed
    from rua_harness.runtime.episode import Episode, Settings

    _orig_check_module = _bench_session.check_module
    _orig_server_env = _bench_session.server_env

    def _allow_rt_module(module: str) -> str:
        if module == "liverua.benches.libero.server":
            return module
        return _orig_check_module(module)

    def _rt_server_env(env_file=None, egl_device=None):
        env = _orig_server_env(env_file, egl_device)
        src_root = str(Path(__file__).resolve().parents[3])
        cur_pp = env.get("PYTHONPATH", "")
        env["PYTHONPATH"] = f"{src_root}:{cur_pp}" if cur_pp else src_root
        for k in (
            "RT_DEMO_RGB_DIR",
            "RT_EVENT_SPEC_JSON",
            "RT_OBSERVER_SPEC_JSON",
            "RT_MONITOR_INTERVAL",
            "RT_METRICS_PATH",
            "RT_POLLING_MODE",
            "RT_TRACE_PATH",
            "RT_OBSERVER_TARGET",
            "RT_EVAL_TARGET_LABEL",
            "RT_PERCEPTION_BACKEND",
            "RT_EPISODE_COHORT",
            "RT_TRACKER_SPEC_JSON",
            "RT_FAST_LOOP_MODE",
            "RT_EVALUATION_VARIANT",
            "NO_PROXY",
            "no_proxy",
        ):
            if k in os.environ:
                env[k] = os.environ[k]
        return env

    _bench_session.check_module = _allow_rt_module
    _bench_session.server_env = _rt_server_env

    class InterruptibleLiberoHost(LiberoHost):
        plan_epoch = None
        command_seq = 0
        measured_target = None

        def begin_plan(self):
            status = self.session.call("fast_epoch")
            if status["halted"]:
                from rua_harness.runtime.llm import GatewayError

                raise GatewayError("Episode halted by human stop", "stopped")
            self.plan_epoch = status["epoch"]

        def _measure(self, target, *, cams="auto"):
            self.measured_target = None
            measured = super()._measure(target, cams=cams)
            if args.fast_loop_eval and measured.found and measured.center_xyz is not None:
                self.measured_target = measured
            return measured

        def _find(self, cam, text=None, *, at=None, points=None, labels=None, box=None):
            masks = super()._find(cam, text, at=at, points=points, labels=labels, box=box)
            if args.tracker_mode != "off" and len(masks) == 1 and masks[0].cam == "agentview":
                visual = masks[0]
                x0, y0, x1, y1 = visual.box
                self._call("tracking_box", step=visual.seq, target=visual.label, xyxy=[x0, y0, x1 + 1, y1 + 1],
                           **({"epoch": self.plan_epoch} if args.fast_loop_eval else {}))
            return masks

        def _call(self, op, **kwargs):
            if args.fast_loop_eval and op in FENCED_OPS:
                self.command_seq += 1
                kwargs.update(epoch=self.plan_epoch, seq=self.command_seq)
            reply = super()._call(op, **kwargs)
            if ((args.fast_loop_eval and op in FENCED_OPS)
                    or (args.tracker_mode == "fuse" and op in ("arc", "home"))):
                res = reply.get("result", {})
                if res.get("preempted") and not kwargs.get("dry_run"):
                    self._raise_preempt(res)
            return reply

        def _goto(
            self,
            xyz=None,
            *,
            by=None,
            pitch=None,
            yaw=None,
            roll=None,
            grip=None,
            speed=None,
            dry_run=False,
        ):
            orig_call = self._call
            captured: dict[str, Any] = {}
            terminal = args.fast_loop_eval and isinstance(grip, tuple) and grip == (TERMINAL_MARK, None)
            if terminal:
                grip = None

            def _wrapped_call(op, **kwargs):
                measured = self.measured_target
                if terminal and op == "goto" and measured is not None:
                    label = measured.label
                    declared = args.tracker_target
                    position = kwargs["pose"][:3, 3]
                    if ((not declared or declared.casefold() == label.casefold())
                            and np.linalg.norm(position[:2] - measured.center_xyz[:2]) <= MAX_OFFSET_M):
                        kwargs["terminal_target"] = declared or label
                out = orig_call(op, **kwargs)
                if op == "goto":
                    captured["res"] = out.get("result", {})
                return out

            self._call = _wrapped_call
            try:
                move = super()._goto(
                    xyz=xyz, by=by, pitch=pitch, yaw=yaw, roll=roll, grip=grip, speed=speed, dry_run=dry_run
                )
            finally:
                self._call = orig_call

            res = captured.get("res") or {}
            if res.get("preempted") and not dry_run:
                self._raise_preempt(res)
            return move

        def _raise_preempt(self, res):
            self.measured_target = None
            sent = int(res.get("steps", 0)) - int(res.get("settled", 0))
            planned = int(res.get("planned_steps", max(1, sent)))
            pct = 100.0 * sent / max(1, planned)
            reason = res.get("preempt_reason", "dynamic_change")
            speech = res.get("preempt_speech", "")
            guidance = res.get("preempt_guidance", "")
            guidance_data = res.get("preempt_guidance_data")
            fresh_frame = False
            try:
                self._look("agentview")
                fresh_frame = True
            except Exception:
                pass
            if "human_redirect" in str(reason).lower() or (args.tracker_mode == "fuse" and reason == "goal_switch"):
                tail = (
                    "IMPORTANT: The human has updated the instruction mid-execution. "
                    "Remaining lines in this cell were aborted; follow the updated human instruction above "
                    "from the attached fresh workspace image (do NOT continue the superseded old target)."
                )
            else:
                tail = (
                    "Remaining lines in this cell were aborted to prevent stale execution; "
                    "fresh workspace image is attached — re-perceive and replan from current state."
                )
            msg = (
                f"[PREEMPTED] Motion stopped safely after {sent}/{planned} steps ({pct:.0f}%). "
                f"Reason={reason}. "
                + (f"Monitor/Human: {speech} " if speech else "")
                + (f"Updated guidance: {guidance} " if guidance else "")
                + tail
            )
            self.log({
                "kind": "preempted", "reason": reason, "sent": sent, "planned": planned,
                "speech": speech, "guidance": guidance,
                **({"guidance_data": guidance_data} if guidance_data is not None else {}),
                **({"settled_steps": res.get("settled"), "fresh_frame": fresh_frame} if record_eval else {}),
            })
            raise CallFailed("Preempted", msg)

    class InterruptibleLiberoSession(LiberoSession):
        server_module = "liverua.benches.libero.server"
        host_class = InterruptibleLiberoHost

        def result_fields(self, verdict):
            fields = super().result_fields(verdict)
            if args.polling_mode == "clean_fixed":
                fields = {**fields, "polling_mode": args.polling_mode}
            if args.tracker_mode != "off":
                fields = {**fields, "tracker_mode": args.tracker_mode, "tracker_hz": args.tracker_hz}
            if args.fast_loop_eval:
                fields = {**fields, "fast_loop_mode": args.fast_loop_mode}
            if args.evaluation_variant:
                fields = {**fields, "evaluation_variant": args.evaluation_variant}
            return fields

    class InterruptibleEpisode(Episode):
        def _setup(self):
            super()._setup()
            if args.fast_loop_eval or args.context_tokens:
                ask = self.gateway.ask

                def evaluated_ask(*positional, **kwargs):
                    if args.fast_loop_eval:
                        self.session.host.begin_plan()
                    if args.context_tokens:
                        return bounded_ask(ask, args.api_base, args.context_tokens, self.rec.event, *positional,
                                           model=self.gateway.model, output_tokens=self.gateway.max_tokens, **kwargs)
                    return ask(*positional, **kwargs)

                self.gateway.ask = evaluated_ask

        def _cell(self, code):
            return super()._cell(mark_terminal_approaches(code) if args.fast_loop_eval else code)

    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    ev_spec = {
        "mode": args.event_mode,
        "seed": args.seed,
        "target_obj": args.target_obj,
        "speed": args.speed,
        "start_step": args.start_step,
        "mean_reversal_s": args.mean_reversal_s,
        "trigger_step": args.trigger_step,
        "trigger_dist_m": args.trigger_dist_m,
        "shift_xy": [args.shift_dx, args.shift_dy],
        "utterance": args.utterance,
        "alt_obj": args.alt_obj,
        "alt_dst": args.alt_dst,
    }
    obs_spec = {
        "mode": args.observer_mode,
        "api_base": args.observer_api_base,
        "model": args.observer_model,
    }
    metrics_path = out_dir / f"{args.task}_s{args.seed}_{args.event_mode}_{args.observer_mode}_rt_metrics.json"
    os.environ["RT_EVENT_SPEC_JSON"] = json.dumps(ev_spec)
    os.environ["RT_OBSERVER_SPEC_JSON"] = json.dumps(obs_spec)
    os.environ["RT_MONITOR_INTERVAL"] = str(args.monitor_interval)
    os.environ["RT_METRICS_PATH"] = str(metrics_path)
    record_eval = args.record_eval or args.polling_mode == "clean_fixed" or args.tracker_mode != "off" or args.fast_loop_eval
    os.environ["RT_POLLING_MODE"] = args.polling_mode
    os.environ["RT_TRACE_PATH"] = ""
    os.environ["RT_OBSERVER_TARGET"] = args.observer_target or ""
    os.environ["RT_EVAL_TARGET_LABEL"] = args.eval_target_label or ""
    os.environ["RT_PERCEPTION_BACKEND"] = args.perception_backend
    os.environ["RT_EPISODE_COHORT"] = args.episode_cohort
    if args.fast_loop_eval:
        os.environ["RT_FAST_LOOP_MODE"] = args.fast_loop_mode
    else:
        os.environ.pop("RT_FAST_LOOP_MODE", None)
    if args.evaluation_variant:
        os.environ["RT_EVALUATION_VARIANT"] = args.evaluation_variant
    else:
        os.environ.pop("RT_EVALUATION_VARIANT", None)
    os.environ["RT_TRACKER_SPEC_JSON"] = json.dumps({
        "mode": args.tracker_mode, "hz": args.tracker_hz, "target": args.tracker_target,
        "bbox": args.tracker_bbox, "sam3_url": args.sam3_url,
    })
    os.environ.setdefault("OPENAI_API_KEY", "local-eval")

    cfg = {
        "api": "openai",
        "api_base": args.api_base,
        "model": args.model,
        "sam3_url": args.sam3_url,
        "responses": False,
        "stream": False,
        "reasoning_effort": "",
        "depth": bool(args.depth),
        "max_turns": args.max_turns,
        "budget_s": args.budget_s,
        "images_max": int(os.environ.get("RT_IMAGES_MAX", "20")),
        "images_low": int(os.environ.get("RT_IMAGES_LOW", "14")),
    }
    info = {"task_name": args.task, "eval_seed": args.seed}
    session = InterruptibleLiberoSession(
        info, python=args.python, egl_device=str(args.egl), profile=args.profile
    )
    episode_cls = InterruptibleEpisode if args.fast_loop_eval or args.context_tokens else Episode
    episode = episode_cls(session, Settings.from_config(cfg), out_dir)
    if record_eval:
        record_dir = episode.rec.dir.resolve()
        metrics_path = record_dir / metrics_path.name
        os.environ["RT_METRICS_PATH"] = str(metrics_path)
        os.environ["RT_TRACE_PATH"] = str(record_dir / "rt_trace.jsonl")
    if args.demo_rgb:
        os.environ["RT_DEMO_RGB_DIR"] = str(episode.rec.dir.resolve() / "demo-rgb")
    else:
        os.environ.pop("RT_DEMO_RGB_DIR", None)
    episode.run()
    print("DONE. RT metrics:", metrics_path)


if __name__ == "__main__":
    main()
