"""Run one validated A100 gate with Fast-RUA, JoyAI LoRA, LIBERO and segmentation."""

from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import time
from dataclasses import asdict, replace
from pathlib import Path
from statistics import median

import config as cfg
from a100_budget import StageClock
from a100_plan import VARIANTS, expand, moving_servo_plan
from manifest import Manifest, load_json, write_json
from models import (
    MERGED_MONITOR,
    consume_token,
    prepare_models,
    sam_access,
    select_backend,
    stage_merged_monitor,
)
from phase1 import execute_episode, probe, runtime_env, start_service, stopped, sync_session
from services import Supervisor, log_has_oom, sam_command, vllm_command

from liverua.eval.gif_render import load_clip, render_pair
from liverua.eval.scorer import markdown, paired_comparison, score_episode, score_groups

SOURCE = Path(__file__).resolve().parents[2]
CUDA_FAILURE = re.compile(r"illegal memory access|device-side assert|cuda error|timed out|TimeoutError|ReadTimeout", re.I)


def perception_device(gpu: cfg.GPU) -> str:
    return "cpu" if gpu.preset == "l4_24g" else "cuda"


def gate1_checks(scores: list[dict]) -> dict:
    static = {}
    for variant in ("open_loop", "clean_fixed"):
        rows = [item for item in scores if item["scenario"] == "static" and item["evaluation_variant"] == variant]
        static[variant] = {"successes": sum(item["task_success"] for item in rows), "episodes": len(rows)}
    dynamic = [item["gt_events"] > 0 for item in scores if item["scenario"] != "static"]
    passed = all(arm["episodes"] == 4 and arm["successes"] >= 2 for arm in static.values())
    return {"passed": passed and len(dynamic) == 3 and all(dynamic), "static": static,
            "injections_observed": dynamic, "oom": 0, "timeouts": 0}


def score_run(root: Path, matrix, phase: str, *, baseline_variant="clean_fixed") -> list[dict]:
    scores = [score_episode(path) for ep in matrix if (path := root / "episodes" / ep.id).is_dir()]
    groups = score_groups(scores)
    by_variant = {name: [row for row in scores if row.get("evaluation_variant") == name] for name in VARIANTS}
    baseline = by_variant[baseline_variant]
    paired = {}
    for name, items in by_variant.items():
        if name in (baseline_variant, "open_loop") or not items:
            continue
        # Ablations are pre-registered only on the two moving conditions.
        keys = {(row["scenario"], row["speed_m_s"], row["cohort"]) for row in items}
        comparison = [row for row in baseline if (row["scenario"], row["speed_m_s"], row["cohort"]) in keys]
        paired[name] = paired_comparison(items, comparison)
    write_json(root / f"{phase}-score.json", {"episodes": scores, "groups": groups, f"paired_vs_{baseline_variant}": paired})
    report = root / f"{phase}-score.md"
    report.write_text(markdown(groups), encoding="utf-8")
    return scores


def servo_trigger_gate(score: dict) -> dict:
    fast = score.get("fast_loop", {})
    approaches, ticks, engaged = (fast.get(field, 0) for field in ("terminal_approaches", "ticks", "engaged_approaches"))
    return {"passed": min(approaches, ticks, engaged) > 0, "terminal_approach": approaches,
            "servo_tick": ticks, "servo_engage": engaged}


def render_servo_demo(root: Path, matrix) -> None:
    demos = {ep.variant: root / "episodes" / ep.id for ep in matrix if ep.demo}
    source = "measured"
    render_pair(load_clip(demos["phase2_detect"], source=source), load_clip(demos["phase3_full"], source=source),
                root / "moving-servo-demo.gif", source=source)


def choose_backend(root: Path, token: str | None) -> str:
    path = root / "manifest.json"
    if not path.exists():
        return select_backend(os.environ.get("LIVERUA_PERCEPTION_BACKEND", "auto"), False, token)
    backend = load_json(path)["config"]["perception_backend"]
    if backend == "sam3":
        sam_access(token)
    if backend not in ("sam3", "open_vocab_gdino_sam2"):
        raise ValueError("A100 quality runs require a model-backed perception service")
    return backend


def check_logs(logs: Path) -> None:
    if log_has_oom(logs):
        raise RuntimeError("GPU out of memory")
    for path in logs.glob("*.log"):
        if CUDA_FAILURE.search(path.read_text(errors="replace")):
            raise RuntimeError(f"CUDA fault or timeout in {path.name}")


def run(args) -> bool:
    plan = load_json(args.plan)
    moving_servo = getattr(args, "moving_servo", False)
    smoke, blocks = expand(plan)
    if moving_servo:
        _, blocks = moving_servo_plan(plan)
    baseline_variant = "phase2_detect" if moving_servo else "clean_fixed"
    gate = args.lease["gate"]
    clock = StageClock(args.lease)
    if gate not in ((2,) if moving_servo else (1, 2)) or clock.remaining_seconds() <= 0:
        raise ValueError("no active A100 gate budget")
    gpu = cfg.detect_gpu(subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,memory.total,driver_version,uuid", "--format=csv,noheader,nounits",
    ], text=True, timeout=8))
    if gpu.preset not in ("a100_80g", "a100_40g"):
        raise ValueError("A100 paired evaluation requires an A100")
    if gpu.preset == "a100_40g":
        gpu = replace(gpu, reserve_mib=2048)
    session = f"gate{gate}-{args.lease['id']}"
    session_drive = args.root / "sessions" / session
    session_drive.mkdir(parents=True)
    logs = args.work / "logs" / args.root.name / session
    token = consume_token()
    backend = choose_backend(args.root, token)
    device = perception_device(gpu)
    merged_monitor = args.work / "models" / MERGED_MONITOR if gpu.preset == "a100_80g" else None
    models = [cfg.PLANNER, cfg.MONITOR, cfg.LORA, *([cfg.SAM] if backend == "sam3" else [cfg.GDINO, cfg.SAM2])]
    metadata = {
        "source_id": args.source_id, "a100_plan": plan, "polling_mode": "clean_fixed",
        **({"moving_servo": True} if moving_servo else {}),
        "perception_backend": backend, "perception_device": device, "gpu_preset": gpu.preset,
        "planner_precision": "bf16" if gpu.preset == "a100_80g" else "fp8_weights_bf16_kv",
        "monitor_precision": "bf16_merged_lora" if merged_monitor else "bf16_lora",
        "planner_context": 16384, "monitor_context": 8192,
        "pins": {"fast_rua": cfg.FASTRUA, "libero_pro": cfg.LIBERO_PRO, "libero": cfg.LIBERO,
                 "libero_assets": cfg.LIBERO_ASSETS, "sam3_source": cfg.SAM_SOURCE, "vllm": cfg.VLLM,
                 "hf": {model.repo: model.revision for model in models}},
        "variants": {name: asdict(variant) for name, variant in VARIANTS.items()},
    }
    manifest = Manifest(args.root, metadata)
    if gate == 2 and not moving_servo:
        if not all(manifest.recover(ep.id, ep.spec()) for ep in smoke):
            raise RuntimeError("Gate 1 artifacts must pass integrity checks before Gate 2")
        if not gate1_checks(score_run(args.root, smoke, "gate1"))["passed"]:
            raise RuntimeError("Gate 1 quality checks did not pass")
    matrix = smoke if gate == 1 else [ep for block in blocks for ep in block]
    for ep in matrix:
        manifest.entry(ep.id, ep.spec())
    manifest.save()
    pending = {ep.id for ep in matrix if not manifest.recover(ep.id, ep.spec())}
    receipt = args.root / f"gate{gate}.json"
    first_full = matrix[0].id if moving_servo else None
    quality = {}
    if moving_servo and first_full not in pending:
        quality = servo_trigger_gate(score_episode(args.root / "episodes" / first_full))
        if not quality["passed"]:
            write_json(receipt, clock.report("quality_failed", **quality))
            return False
    if not pending:
        scores = score_run(args.root, matrix, f"gate{gate}", baseline_variant=baseline_variant)
        checks = gate1_checks(scores) if gate == 1 else quality or {"passed": True}
        if moving_servo:
            render_servo_demo(args.root, matrix)
        write_json(receipt, clock.report("passed" if checks["passed"] else "quality_failed", **checks))
        return checks["passed"]

    preflight = args.work / "preflight"
    if not (preflight / "libero.json").is_file():
        raise FileNotFoundError("missing LIBERO EGL preflight")
    shutil.copytree(preflight, session_drive / "preflight", ignore=shutil.ignore_patterns("perception.json"))
    observations = {
        ep.id: manifest.data["episodes"][ep.id]["wall_s"] for ep in matrix if ep.id not in pending
    }
    static_rt = [manifest.data["episodes"][ep.id]["wall_s"] for ep in smoke
                 if gate == 2 and not moving_servo and ep.variant == "clean_fixed"]
    provisional_seconds = max(45., 1.15 * median(static_rt)) if static_rt else 95.
    status = "interrupted"
    started = time.monotonic()
    sv = Supervisor(gpu, logs, clock.deadline, runtime_env(args.work))
    sv.env["RUA_HARNESS_MAX_TOKENS"] = "1536"
    sv.perception_ceiling_mib = 3072 if backend == "open_vocab_gdino_sam2" else None
    canary = str(SOURCE / "scripts/colab/probe.py")
    policy = str(args.work / "envs/policy/bin/python")
    try:
        with sv:
            inventory = prepare_models(args.drive, args.work, backend,
                                       planner_native=True, monitor_native=merged_monitor is None, token=token)
            if merged_monitor is not None:
                inventory[MERGED_MONITOR] = stage_merged_monitor(args.drive, args.work)
            del token
            write_json(session_drive / "snapshots.json", inventory)
            start_service(sv, "perception", sam_command(args.work, SOURCE, backend, device=device),
                          cfg.SAM_URL + "/health", backend)
            probe(sv, "probe-perception", [sv.env["LIBERO_BENCH_PY"], str(SOURCE / "scripts/colab/preflight.py"),
                                          str(preflight), backend], 90)
            shutil.copy2(preflight / "perception.json", session_drive / "preflight/perception.json")
            probe(sv, "probe-bindings", [sv.env["LIBERO_BENCH_PY"], str(SOURCE / "scripts/colab/preflight.py"),
                                        "--paired", str(args.plan), str(session_drive / "bindings.json")], 90)
            for role, url, model in (("planner", cfg.PLANNER_URL, cfg.PLANNER_ID),
                                     ("monitor", cfg.MONITOR_URL, cfg.ADAPTER_ID)):
                checkpoint = merged_monitor if role == "monitor" else None
                start_service(sv, role, vllm_command(args.work, role, gpu, checkpoint, a100_paired=True),
                              url + "/models", model)
            probe(sv, "probe-joint", [policy, canary, "joint", str(preflight)], 180)
            check_logs(logs)
            for block in ([ep] for ep in smoke) if gate == 1 else blocks:
                todo = [ep for ep in block if ep.id in pending]
                if not todo:
                    continue
                forecast = max(45., 1.15 * median(observations.values())) if observations else provisional_seconds
                if clock.remaining_seconds() < len(todo) * forecast:
                    status = "budget_paused"
                    if gate == 1:
                        raise TimeoutError("Gate 1 exhausted the modeled episode allowance")
                    return False
                for ep in todo:
                    print(clock.report("running", episode=ep.id, pending=len(pending),
                                       projected_pending_cu=round(len(pending) * forecast * args.lease["cu_per_hour"] / 3600, 3)),
                          flush=True)
                    execute_episode(sv, ep, manifest, args.work, backend)
                    check_logs(logs)
                    pending.remove(ep.id)
                    observations[ep.id] = manifest.data["episodes"][ep.id]["wall_s"]
                    sync_session(logs, session_drive, sv, started)
                    write_json(session_drive / "budget.json", clock.report("running", pending=len(pending)))
                    if ep.id == first_full:
                        quality = servo_trigger_gate(score_episode(args.root / "episodes" / first_full))
                        if not quality["passed"]:
                            status = "quality_failed"
                            return False
            if gate == 1:
                quality = gate1_checks(score_run(args.root, smoke, "gate1"))
                status = "passed" if quality["passed"] else "quality_failed"
            else:
                if moving_servo:
                    render_servo_demo(args.root, matrix)
                status = "passed"
    except TimeoutError:
        if status != "budget_paused":
            status = "infrastructure_failed"
        raise
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        status = "infrastructure_failed"
        raise
    finally:
        sync_session(logs, session_drive, sv, started)
        report = clock.report(status, pending=len(pending), **quality)
        write_json(session_drive / "budget.json", report)
        write_json(receipt, report)
        score_run(args.root, matrix, f"gate{gate}", baseline_variant=baseline_variant)
    return status == "passed"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("plan", "root", "work", "drive"):
        parser.add_argument(f"--{name}", type=Path, required=True)
    parser.add_argument("--source-id", required=True)
    parser.add_argument("--lease", type=json.loads, required=True)
    parser.add_argument("--moving-servo", action="store_true")
    signal.signal(signal.SIGTERM, stopped)
    raise SystemExit(0 if run(parser.parse_args()) else 2)
