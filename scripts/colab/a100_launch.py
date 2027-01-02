"""Meter bootstrap and A100 stages from the notebook's kernel."""

from __future__ import annotations

import fcntl
import math
import os
import signal
import subprocess
import time
from pathlib import Path

from a100_budget import Budget
from a100_plan import expand, moving_servo_plan
from config import detect_gpu
from manifest import identifier, load_json


def run_process(argv, deadline, *, env, log=None) -> None:
    seconds = deadline - time.time()
    if seconds <= 0:
        raise TimeoutError("CU allowance exhausted before launch")
    with subprocess.Popen(list(map(str, argv)), env=env, stdin=subprocess.DEVNULL, stdout=log,
                          stderr=subprocess.STDOUT, start_new_session=True) as process:
        try:
            code = process.wait(timeout=seconds)
        except (KeyboardInterrupt, subprocess.TimeoutExpired):
            if process.poll() is None:
                os.killpg(process.pid, signal.SIGTERM)
                try:
                    process.wait(timeout=20)
                except subprocess.TimeoutExpired:
                    os.killpg(process.pid, signal.SIGKILL)
            raise
        if code:
            raise subprocess.CalledProcessError(code, argv)


def launch(source: Path, source_id: str, drive: Path, work: Path, run_id: str,
           rate: float, balance: float, started: float, token: str | None,
           backend: str = "open_vocab_gdino_sam2", *, moving_servo: bool = False) -> None:
    plan = source / "configs/a100_paired_eval.json"
    data = load_json(plan)
    expand(data)
    limits = moving_servo_plan(data)[0] if moving_servo else data["budget"]
    root = drive / "results" / identifier(run_id)
    root.mkdir(parents=True, exist_ok=True)
    with (root / ".a100.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        budget = Budget(root / "cu-ledger.json", limits, rate)
        run_gates(source, source_id, drive, work, root, plan, budget, balance, started, token, backend, moving_servo=moving_servo)


def run_gates(source, source_id, drive, work, root, plan, budget, balance, started, token, backend,
              *, moving_servo=False):
    def status(gate):
        path = root / f"gate{gate}.json"
        return load_json(path).get("status") if path.is_file() else None

    if status(2) == "passed":
        print("Both gates are already complete.", flush=True)
        return
    if status(1) in ("quality_failed", "infrastructure_failed"):
        raise RuntimeError("Inspect the recorded Gate 1 failure before starting a new run")
    if moving_servo and status(2) == "quality_failed":
        raise RuntimeError("The first full servo episode failed its trigger gate")
    stages = (2,) if moving_servo or status(1) == "passed" else (1, 2)
    required = sum(budget.remaining_cu(stage) for stage in stages) + budget.limits["release_reserve_cu"]
    if not math.isfinite(balance) or required > balance - 30:
        raise ValueError("displayed CU balance must cover the remaining budget and the 30 CU floor")
    if (root / "manifest.json").exists():
        previous = load_json(root / "manifest.json")["config"]
        if bool(previous.get("moving_servo")) != moving_servo:
            raise ValueError("continuing a run requires the original matrix selection")
        if previous["source_id"] != source_id:
            raise ValueError("continuing a run requires the original source archive")
        if previous["perception_backend"] != backend:
            raise ValueError("continuing a run requires the original perception backend")
    else:
        # This identity also covers bootstrap failures before the episode manifest is created.
        source_file = root / "source-id.txt"
        if source_file.exists() and source_file.read_text().strip() != source_id:
            raise ValueError("continuing a run requires the original source archive")
        source_file.write_text(source_id + "\n", encoding="utf-8")
    gpu = detect_gpu(subprocess.check_output([
        "nvidia-smi", "--query-gpu=name,memory.total,driver_version,uuid", "--format=csv,noheader,nounits",
    ], text=True, timeout=8))
    if gpu.preset not in ("a100_80g", "a100_40g"):
        raise ValueError("select an A100 runtime")

    if backend not in ("sam3", "open_vocab_gdino_sam2"):
        raise ValueError("A100 paired evaluation requires a model-backed perception service")
    env = {**os.environ, "LIVERUA_WORK": str(work), "MPLBACKEND": "Agg",
           "LIVERUA_PERCEPTION_BACKEND": backend}
    env.pop("HF_TOKEN", None)
    stamp = work / f".a100-bootstrap-{source_id}-{backend}"
    scripts = source / "scripts/colab"
    for gate in stages:
        lease = budget.acquire(gate, started)
        print(f"Gate {gate} · reserve {lease['reserved_cu']:.2f} CU at {budget.rate:.2f} CU/h", flush=True)
        end_state = "interrupted"
        try:
            if not stamp.exists():
                (root / "bootstrap").mkdir(exist_ok=True)
                with (root / "bootstrap" / f"{lease['id']}.log").open("wb") as log:
                    run_process(["bash", scripts / "bootstrap.sh"], lease["deadline_unix"] - 30, env=env, log=log)
                stamp.touch()
            worker_env = {**env, **({"HF_TOKEN": token} if token else {})}
            run_process([work / "envs/policy/bin/python", scripts / "a100.py", "--source-id", source_id,
                         "--plan", plan, "--root", root, "--work", work, "--drive", drive,
                         "--lease", Budget.stage_command(lease),
                         *(["--moving-servo"] if moving_servo else [])], lease["deadline_unix"] - 8, env=worker_env)
            end_state = "passed"
        finally:
            budget.close(lease, end_state if end_state == "passed" else status(gate) or end_state)
            started = time.time()
