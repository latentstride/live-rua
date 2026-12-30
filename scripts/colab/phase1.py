"""Run and recover the Phase 1 Colab smoke from a pinned local checkout."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import math
import shutil
import signal
import subprocess
import sys
import time
import uuid
from dataclasses import asdict
from pathlib import Path

import config as cfg
from manifest import Manifest, identifier, load_json, sha256_file, write_json
from models import SamAccessError, consume_token, prepare_models, select_backend
from services import Supervisor, log_has_oom, sam_command, vllm_command

from liverua.eval.scorer import (
    WINDOW_S,
    load_episodes,
    markdown,
    paired_comparison,
    read_jsonl,
    score_groups,
)
from liverua.observer import TRACKER_MODES, TRACKER_RATES

SOURCE = Path(__file__).resolve().parents[2]


def get_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-id", required=True, type=identifier)
    parser.add_argument("--source-id", required=True, help="Git commit from the checked-out source archive")
    parser.add_argument("--gpu", choices=("auto", "a100_80g", "a100_40g", "l4_24g"), default="auto")
    parser.add_argument("--polling-mode", choices=("upstream_exact", "clean_fixed"), default="upstream_exact")
    parser.add_argument("--tracker-mode", choices=TRACKER_MODES, default="off")
    parser.add_argument("--tracker-hz", type=int, choices=TRACKER_RATES, default=2)
    parser.add_argument("--tracker-cases", type=Path, help="Pre-registered paired evaluation matrix")
    parser.add_argument("--variants", nargs="+", choices=tuple(cfg.VARIANTS),
                        help="Run multiple paired variants on the same --tracker-cases matrix")
    parser.add_argument("--stage", choices=("smoke", "short", "all"), default="all")
    parser.add_argument("--backend", choices=("auto", "sam3", "open_vocab_gdino_sam2", "cpu_fallback", "fallback"), default="sam3")
    parser.add_argument("--fallback-on-denied", action="store_true")
    parser.add_argument("--l4-full", action="store_true")
    parser.add_argument("--planner-quant-dir", type=Path)
    parser.add_argument("--monitor-quant-dir", type=Path)
    parser.add_argument("--qualification", type=Path, help="Pinned prequantized replay and weight receipt")
    parser.add_argument("--max-wall-minutes", type=float, default=90)
    parser.add_argument("--started-at-unix", type=float, help="Include bootstrap time in the wall budget")
    parser.add_argument("--drive-root", type=Path, default=cfg.DRIVE)
    parser.add_argument("--work-root", type=Path, default=cfg.WORK)
    return parser.parse_args()


def stage_quantized(directory: Path, role: str, qualification: dict, work: Path) -> tuple[Path, dict]:
    base = cfg.PLANNER if role == "planner" else cfg.MONITOR
    spec = qualification[role]
    inventory = spec["sha256"]
    if spec["base_revision"] != base.revision or (role == "monitor" and spec.get("merged_lora_revision") != cfg.LORA.revision):
        raise ValueError(f"{role} quantization must derive from the locked model revisions")
    if role == "planner" and spec["image_tools_parsed"] < 10:
        raise ValueError("quantized planner needs 10 successful image/tool-call probes")
    if role == "monitor" and (spec["decisions_match"] < 19 or spec["clips"] != 20 or spec["added_clean_preempts"] != 0):
        raise ValueError("quantized monitor needs at least 19/20 matching decisions and zero additional clean stops")
    files = {path.name for path in directory.iterdir() if path.is_file()}
    if set(inventory) != files or "config.json" not in files or not any(name.endswith(".safetensors") for name in files):
        raise ValueError(f"{role} quantization receipt must list every model file and its SHA-256")
    quant = load_json(directory / "config.json").get("quantization_config") or {}
    weight_bits = {group.get("weights", {}).get("num_bits") for group in quant.get("config_groups", {}).values()}
    if quant.get("bits") != 4 and weight_bits != {4}:
        raise ValueError(f"{role} must have a prequantized W4 model config")
    fingerprint = hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()
    target = work / "models" / f"{role}-w4-{fingerprint[:12]}"
    target.mkdir(parents=True, exist_ok=True)
    missing_bytes = sum((directory / name).stat().st_size for name in files if not (target / name).is_file())
    if shutil.disk_usage(target).free < missing_bytes + 512 * 1024 ** 2:
        raise OSError(f"insufficient local disk for quantized {role} ({missing_bytes:,} bytes pending)")
    subprocess.run(["rsync", "-rt", "--partial", f"{directory}/", f"{target}/"], check=True)
    for name, digest in inventory.items():
        if sha256_file(target / name) != digest:
            raise ValueError(f"{role} quantized file hash mismatch: {name}")
    return target, spec


def runtime_env(work: Path) -> dict[str, str]:
    env_path = work / "Fast-RUA/harness/.bench-data/libero-pro/env.sh"
    raw = subprocess.check_output(["bash", "-c", 'source "$1" && env -0', "phase1", str(env_path)])
    env = dict(entry.decode().split("=", 1) for entry in raw.split(b"\0") if entry)
    env.update(PYTHONPATH=str(work / "Fast-RUA/harness/src"), NO_PROXY="localhost,127.0.0.1",
               no_proxy="localhost,127.0.0.1", OPENAI_API_KEY="local-eval", CUDA_VISIBLE_DEVICES="0",
               RT_IMAGES_MAX="8", RT_IMAGES_LOW="6", RUA_HARNESS_MAX_TOKENS="2048",
               RUA_HARNESS_REQUEST_TIMEOUT_S="90", RUA_HARNESS_CELL_TOTAL_S="240")
    return env


def probe(sv: Supervisor, role: str, args: list[str], timeout: float) -> None:
    sv.enter_phase(role)
    sv.start(role, args, SOURCE)
    try:
        sv.wait(role, timeout)
    finally:
        sv.stop_one(role)


def start_service(sv: Supervisor, name: str, command: list[str], url: str, expected_id: str) -> None:
    sv.enter_phase(f"startup-{name}")
    sv.start(name, command, SOURCE)
    ready = sv.ready(name, url)
    if name == "perception":
        if not ready.get("ok") or ready.get("perception_backend", "sam3") != expected_id:
            raise RuntimeError("unexpected perception endpoint")
    elif expected_id not in {row["id"] for row in ready.get("data", [])}:
        raise RuntimeError(f"unexpected {name} model IDs: {ready.get('data')}")
    sv.enter_phase(f"idle-{name}")
    sv.sample()


def execute_episode(sv: Supervisor, ep: cfg.Episode, manifest: Manifest, work: Path, backend: str) -> None:
    spec = ep.spec()
    attempt = manifest.begin(ep.id, spec)
    stage = work / "results" / manifest.root.name / ep.id / f"attempt-{attempt}-{uuid.uuid4().hex[:8]}"
    stage.mkdir(parents=True)
    python = work / "envs/policy/bin/python"
    command = [str(python), "-m", "liverua.benches.libero.runner", *ep.flags(),
               "--out", str(stage), "--python", sv.env["LIBERO_BENCH_PY"], "--profile", "libero", "--egl", "0",
               "--api-base", cfg.PLANNER_URL, "--model", cfg.PLANNER_ID, "--sam3-url", cfg.SAM_URL,
               "--observer-api-base", cfg.MONITOR_URL, "--observer-model", cfg.ADAPTER_ID,
               "--polling-mode", manifest.config["polling_mode"], "--monitor-interval", "10",
               "--perception-backend", backend, "--record-eval", "--max-turns", "25",
               "--budget-s", "150" if manifest.config.get("a100_plan") else "240"]
    if manifest.config.get("a100_plan"):
        command += ["--context-tokens", "16384"]
    if spec.get("demo"):
        command += ["--demo-rgb"]
    variant = manifest.config.get("variants", {}).get(ep.variant)
    settings = variant if variant is not None else manifest.config
    tracker_mode = settings.get("tracker_mode", "off")
    if tracker_mode != "off":
        command += ["--tracker-mode", tracker_mode, "--tracker-hz", str(settings["tracker_hz"]),
                    "--tracker-target", ep.visual_label or cfg.TARGET_LABELS[ep.task]]
    if settings.get("fast_loop_mode") is not None:
        command += ["--fast-loop-mode", settings["fast_loop_mode"]]
    if ep.variant is not None:
        command += ["--evaluation-variant", ep.variant]
    phase = f"episode-{ep.id}"
    sv.enter_phase(phase)
    started = time.monotonic()
    try:
        try:
            sv.start("episode", command, SOURCE, stage / "runner.log")
            sv.wait("episode", 180 if manifest.config.get("a100_plan") else 420)
        finally:
            if "episode" in sv.live:
                sv.stop_one("episode")
        if log_has_oom(sv.logs):
            raise RuntimeError("service out of memory")
        record, = list(stage.glob("*/result.json"))
        shutil.copy2(stage / "runner.log", record.parent / "runner.log")
        manifest.commit(ep.id, record.parent, spec, time.monotonic() - started, sv.peaks[phase])
    except (Exception, KeyboardInterrupt) as exc:
        manifest.fail(ep.id, str(exc) or type(exc).__name__, time.monotonic() - started, sv.peaks[phase])
        manifest.archive(ep.id, stage, stage.name)
        raise
    print(f"Validated and synchronized {ep.id}", flush=True)


def smoke_checks(manifest: Manifest, split: bool) -> dict:
    smoke = cfg.episode_matrix("smoke", split)
    ready = all(manifest.recover(ep.id, ep.spec()) for ep in smoke)
    if not ready:
        return {"artifact_gate": False}
    paths = [manifest.root / "episodes" / ep.id for ep in smoke]
    scores = {ep["episode"]: ep for ep in load_episodes(paths)}
    checks = {"artifact_gate": True, "static_success": any(item["task_success"] for item in scores.values()
                                                           if item["scenario"] == "static")}
    if not split:
        shift = paths[2]
        events = read_jsonl(shift / "events.jsonl")
        replanned = any(
            event.get("kind") == "preempted" and event.get("fresh_frame") and 0 <= event.get("settled_steps", -1) <= 5
            and any(later.get("kind") == "request" and later.get("status") == 200 for later in events[i + 1:])
            for i, event in enumerate(events)
        )
        checks.update(shift_safe_replan=scores[smoke[2].id]["first_event_hit"] and replanned,
                      moving_0045_threshold=bool(scores[smoke[3].id]["gt_events"]),
                      moving_008_threshold=bool(scores[smoke[4].id]["gt_events"]))
    return checks


def save_report(manifest: Manifest, attempts: Path, split: bool) -> None:
    if not any(entry["state"] == "complete" for entry in manifest.data["episodes"].values()):
        return
    episodes = load_episodes([manifest.root])
    groups = score_groups(episodes)
    report = {"schema_version": 1, "match_window_s": WINDOW_S, "groups": groups, "episodes": episodes}
    if variants := manifest.config.get("variants"):
        by_variant = {name: [ep for ep in episodes if ep.get("evaluation_variant") == name] for name in variants}
        report["paired"] = [
            {**row, "evaluation_variant": name, "baseline_variant": baseline}
            for baseline in ("phase1", "phase2", "phase3-off") if baseline in by_variant
            for name, items in by_variant.items() if name != baseline
            for row in paired_comparison(items, by_variant[baseline])
        ]
    write_json(attempts / "score.json", report)
    (attempts / "score.md").write_text(markdown(groups), encoding="utf-8")
    if manifest.config.get("tracker_cases"):
        checks = {"artifact_gate": len(episodes) == len(manifest.data["episodes"])}
    else:
        checks = smoke_checks(manifest, split)
        short = [row for row in episodes if row["cohort"] == "short" and row["scenario"] == "human_distractor"]
        checks["short_distractor_no_false_stops"] = len(short) == 4 and all(
            row["distractors"] > 0 and not row["false_stop_episode"] for row in short
        )
    write_json(attempts / "gate_checks.json", checks)


def main() -> None:
    args = get_args()
    cases = load_json(args.tracker_cases) if args.tracker_cases is not None else None
    case_episodes = cfg.tracker_matrix(cases) if cases is not None else None
    if args.variants:
        if case_episodes is None or args.tracker_mode != "off" or args.tracker_hz != 2:
            raise ValueError("--variants requires --tracker-cases and uses the manifest's per-variant tracker settings")
        case_episodes = cfg.paired_matrix(case_episodes, args.variants)
    if not math.isfinite(args.max_wall_minutes) or args.max_wall_minutes <= 0:
        raise ValueError("--max-wall-minutes must be positive")
    elapsed = max(0.0, time.time() - args.started_at_unix) if args.started_at_unix else 0.0
    deadline = time.monotonic() + args.max_wall_minutes * 60 - elapsed
    if time.monotonic() >= deadline:
        raise TimeoutError("configured Phase 1 wall-clock budget reached")
    token = consume_token()
    gpu = cfg.detect_gpu(subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,memory.total,driver_version,uuid", "--format=csv,noheader,nounits",
    ], text=True, timeout=8), args.gpu)
    backend = select_backend(args.backend, args.fallback_on_denied, token)
    split = gpu.preset == "l4_24g" and not args.l4_full
    if args.l4_full and (gpu.preset != "l4_24g" or backend not in ("fallback", "cpu_fallback") or not args.monitor_quant_dir):
        raise ValueError("L4 full loop requires two qualified W4 models and the CPU fallback backend")
    if gpu.preset == "l4_24g" and not args.planner_quant_dir:
        raise ValueError("L4 needs a qualified prequantized W4 planner directory")
    if args.monitor_quant_dir and not args.l4_full:
        raise ValueError("the merged W4 monitor is only enabled in the L4 full-loop preset")
    if cases is not None and split:
        raise ValueError("the Phase 2 matrix needs a joint planner and monitor")
    episodes = case_episodes if case_episodes is not None else cfg.episode_matrix(args.stage, split)
    work, drive = args.work_root.resolve(), args.drive_root.resolve()
    if not drive.is_dir():
        raise ValueError("mount the project Drive before running Phase 1")
    preflight = work / "preflight"
    if not (preflight / "libero.json").is_file():
        raise FileNotFoundError("run scripts/colab/bootstrap.sh to complete pinned preflight")
    qual = load_json(args.qualification) if args.qualification else {}
    planner, planner_spec = stage_quantized(args.planner_quant_dir, "planner", qual, work) if args.planner_quant_dir else (None, None)
    monitor, monitor_spec = stage_quantized(args.monitor_quant_dir, "monitor", qual, work) if args.monitor_quant_dir else (None, None)
    suffix = {"sam3": "", "fallback": "-fallback", "cpu_fallback": "-cpu-fallback",
              "open_vocab_gdino_sam2": "-open-vocab"}[backend]
    run_id = args.run_id if args.run_id.endswith(suffix) else identifier(f"{args.run_id}{suffix}")
    drive_run = drive / "results" / run_id
    metadata = {
        "source_id": args.source_id, "polling_mode": args.polling_mode, "perception_backend": backend,
        **({"tracker_mode": args.tracker_mode, "tracker_hz": args.tracker_hz} if args.tracker_mode != "off" else {}),
        **({"tracker_cases": cases} if cases is not None else {}),
        **({"variants": {name: asdict(cfg.VARIANTS[name]) for name in args.variants}} if args.variants else {}),
        "gpu": {key: value for key, value in asdict(gpu).items() if key != "uuid"},
        "topology": "split_l4" if split else "joint",
        "pins": {"fast_rua": cfg.FASTRUA, "libero_pro": cfg.LIBERO_PRO, "libero": cfg.LIBERO,
                 "libero_assets": cfg.LIBERO_ASSETS, "sam3_source": cfg.SAM_SOURCE, "vllm": cfg.VLLM,
                 "hf": {model.name: model.revision for model in (cfg.PLANNER, cfg.MONITOR, cfg.LORA, cfg.SAM,
                        *([cfg.GDINO, cfg.SAM2] if backend == "open_vocab_gdino_sam2" else []))}},
        "planner_quant": planner_spec, "monitor_quant": monitor_spec,
    }
    print(f"Run {run_id} · {gpu.preset} · {backend} · GPU ceiling {gpu.ceiling_mib} MiB", flush=True)
    locks = work / "locks"
    locks.mkdir(parents=True, exist_ok=True)
    with (locks / f"{run_id}.lock").open("w", encoding="utf-8") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = Manifest(drive_run, metadata)
        for ep in episodes:
            manifest.entry(ep.id, ep.spec())
        manifest.save()
        pending = [ep for ep in episodes if not manifest.recover(ep.id, ep.spec())]
        if cases is None and args.stage == "short" and not all(smoke_checks(manifest, False).values()):
            raise RuntimeError("the smoke gates must pass on this run ID before expanding to the short matrix")
        session = time.strftime("%Y%m%dT%H%M%SZ", time.gmtime()) + "-" + uuid.uuid4().hex[:8]
        logs = work / "logs" / run_id / session
        session_drive = drive_run / "sessions" / session
        session_drive.mkdir(parents=True)
        shutil.copytree(preflight, session_drive / "preflight", ignore=shutil.ignore_patterns("perception.json"))
        marker = drive_run / "monitor_replay.json"
        need_replay = split and not marker.exists()
        if not pending and not need_replay:
            save_report(manifest, session_drive, split)
            print("All requested episodes already validated", flush=True)
            return
        model_inventory = prepare_models(drive, work, backend, planner_native=planner is None,
                                         monitor_native=monitor is None, token=token)
        del token
        write_json(session_drive / "snapshots.json", model_inventory)
        env = runtime_env(work)
        policy = str(work / "envs/policy/bin/python")
        supervise_run(args, work, gpu, env, logs, session_drive, deadline, manifest,
                      pending, split, need_replay, planner, monitor, policy, marker)


def supervise_run(args, work, gpu, env, logs, session_drive, deadline, manifest,
                  pending, split, need_replay, planner, monitor, policy, marker) -> None:
    backend = manifest.config["perception_backend"]
    preflight = work / "preflight"
    model_probe = str(SOURCE / "scripts/colab/probe.py")
    sv = Supervisor(gpu, logs, deadline, env)
    started = time.monotonic()
    try:
        with sv:
            sv.check()
            if pending:
                device = "cpu" if gpu.preset == "l4_24g" else "cuda"
                start_service(sv, "perception", sam_command(work, SOURCE, backend, device=device),
                              cfg.SAM_URL + "/health", backend)
                probe(sv, "probe-perception", [env["LIBERO_BENCH_PY"], str(SOURCE / "scripts/colab/preflight.py"),
                                              str(preflight), backend], 180)
                shutil.copy2(preflight / "perception.json", session_drive / "preflight/perception.json")
                start_service(sv, "planner", vllm_command(work, "planner", gpu, planner), cfg.PLANNER_URL + "/models", cfg.PLANNER_ID)
                if not split:
                    start_service(sv, "monitor", vllm_command(work, "monitor", gpu, monitor), cfg.MONITOR_URL + "/models", cfg.ADAPTER_ID)
                probe(sv, "probe-models", [policy, model_probe, "planner" if split else "joint", str(preflight)], 200)
                checked_smoke = args.stage == "short" or args.tracker_cases is not None
                for ep in pending:
                    if ep.cohort == "short" and not checked_smoke:
                        checks = smoke_checks(manifest, False)
                        write_json(session_drive / "gate_checks.json", checks)
                        if not all(checks.values()):
                            raise RuntimeError(f"Phase 1 smoke quality gate failed: {checks}")
                        checked_smoke = True
                    execute_episode(sv, ep, manifest, work, backend)
                    sync_session(logs, session_drive, sv, started)
            if need_replay:
                sv.stop_all()
                start_service(sv, "monitor", vllm_command(work, "monitor", gpu, None), cfg.MONITOR_URL + "/models", cfg.ADAPTER_ID)
                probe(sv, "probe-monitor-replay", [policy, model_probe, "monitor", str(preflight)], 180)
                last_line = (logs / "probe-monitor-replay.log").read_text(encoding="utf-8").splitlines()[-1]
                write_json(marker, {"topology": "monitor_only", "replay": json.loads(last_line)})
            if log_has_oom(logs):
                raise RuntimeError("out of memory reported by a service")
    finally:
        sync_session(logs, session_drive, sv, started)
        save_report(manifest, session_drive, split)


def sync_session(logs: Path, session_drive: Path, sv: Supervisor, started: float) -> None:
    shutil.copytree(logs, session_drive / "logs", dirs_exist_ok=True)
    write_json(session_drive / "runtime.json", {"service_wall_s": time.monotonic() - started,
                                              "gpu_uuid": sv.gpu.uuid, "phase_peaks": dict(sv.peaks)})


def stopped(signum, frame) -> None:
    raise KeyboardInterrupt(f"received signal {signum}")


if __name__ == "__main__":
    signal.signal(signal.SIGTERM, stopped)
    try:
        main()
    except (SamAccessError, OSError, RuntimeError, ValueError, KeyError, subprocess.SubprocessError, KeyboardInterrupt) as exc:
        print(f"Phase 1 stopped: {exc}", file=sys.stderr)
        sys.exit(1)
