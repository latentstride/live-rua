"""Process groups, sampled GPU memory, and pinned serving commands."""

from __future__ import annotations

import json
import os
import re
import signal
import subprocess
import time
import urllib.error
import urllib.request
import xml.etree.ElementTree as ET
from collections import defaultdict
from pathlib import Path

from config import ADAPTER_ID, GPU, LORA, MONITOR, PLANNER, PLANNER_ID, SAM

HTTP = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def request_json(url: str, payload: dict | None = None, timeout: float = 2) -> dict:
    body = json.dumps(payload).encode() if payload is not None else None
    req = urllib.request.Request(url, data=body, headers={"Content-Type": "application/json"})
    with HTTP.open(req, timeout=timeout) as response:
        return json.load(response)


def gpu_stats(xml: str) -> tuple[int, list[dict]]:
    root = ET.fromstring(xml)
    gpu, = root.findall("gpu")
    memory = gpu.findtext("fb_memory_usage/used")
    if not memory:
        raise ValueError("could not read device memory from nvidia-smi")
    entries = []
    for proc in gpu.findall("processes/process_info"):
        used = proc.findtext("used_memory", "")
        if used.split() and used.split()[0].isdigit():
            entries.append({"pid": int(proc.findtext("pid")), "type": proc.findtext("type", ""),
                            "name": proc.findtext("process_name", ""), "mib": int(used.split()[0])})
    return int(memory.split()[0]), entries


class Supervisor:
    def __init__(self, gpu: GPU, logs: Path, deadline: float, env: dict[str, str]):
        logs.mkdir(parents=True, exist_ok=True)
        self.gpu, self.logs, self.deadline, self.env = gpu, logs, deadline, env
        self.live: dict[str, subprocess.Popen] = {}
        self.phase = "idle"
        self.sample_after = 0.0
        self.peaks: dict[str, dict] = defaultdict(lambda: {"device_mib": 0, "processes": {}})
        self.last_sample_at = 0.0
        self.perception_ceiling_mib: int | None = None

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.stop_all()

    def enter_phase(self, phase: str) -> None:
        self.phase = phase
        self.sample_after = 0.0
        self.peaks.pop(phase, None)

    def start(self, name: str, args: list[str], cwd: Path, log: Path | None = None) -> subprocess.Popen:
        if name in self.live:
            raise ValueError(f"process already tracked: {name}")
        print(f"Starting {name}", flush=True)
        with (log or self.logs / f"{name}.log").open("ab") as output:
            process = subprocess.Popen(args, cwd=cwd, env=self.env, stdin=subprocess.DEVNULL,
                                       stdout=output, stderr=subprocess.STDOUT, start_new_session=True)
        self.live[name] = process
        return process

    def sample(self) -> None:
        now = time.monotonic()
        if now < self.sample_after:
            return
        xml = subprocess.check_output(["nvidia-smi", "-q", "-x"], text=True, timeout=8)
        used, processes = gpu_stats(xml)
        phase = self.peaks[self.phase]
        phase["device_mib"] = max(phase["device_mib"], used)
        for proc in processes:
            try:
                pgid = os.getpgid(proc["pid"])
            except ProcessLookupError:
                pgid = None
            role = next((role for role, process in self.live.items() if process.pid == pgid), "unattributed")
            proc["role"] = role
            key = str(proc["pid"])
            previous = phase["processes"].get(key)
            if previous is None or previous["mib"] < proc["mib"]:
                phase["processes"][key] = proc
        with (self.logs / "gpu.jsonl").open("a", encoding="utf-8") as stream:
            stream.write(json.dumps({"elapsed_clock_s": now, "phase": self.phase,
                                     "device_mib": used, "processes": processes}) + "\n")
        self.last_sample_at = now
        self.sample_after = now + 0.5
        if limit := self.perception_ceiling_mib:
            if sum(row["mib"] for row in processes if row["role"] == "perception") > limit:
                raise RuntimeError(f"Perception exceeded {limit} MiB of device memory")
        if used > self.gpu.ceiling_mib:
            raise RuntimeError(f"GPU memory guard tripped: {used} MiB > {self.gpu.ceiling_mib} MiB")

    def check(self, *, exclude: str | None = None) -> None:
        if time.monotonic() >= self.deadline:
            raise TimeoutError("configured Phase 1 wall-clock budget reached")
        for name, process in self.live.items():
            if name != exclude and process.poll() is not None:
                raise RuntimeError(f"{name} exited with status {process.returncode}")
        self.sample()

    def ready(self, name: str, url: str) -> dict:
        limit = time.monotonic() + 480
        while time.monotonic() < limit:
            self.check()
            try:
                return request_json(url)
            except (urllib.error.URLError, TimeoutError, ValueError, ConnectionError):
                time.sleep(0.5)
        raise TimeoutError(f"{name} did not become healthy within 480 s")

    def wait(self, name: str, limit_s: float) -> None:
        process = self.live[name]
        deadline = time.monotonic() + limit_s
        while process.poll() is None:
            self.check(exclude=name)
            if time.monotonic() > deadline:
                raise TimeoutError(f"{name} exceeded its wall-clock deadline")
            time.sleep(0.25)
        self.check(exclude=name)
        if process.returncode:
            raise RuntimeError(f"{name} exited with status {process.returncode}")

    def stop_all(self) -> None:
        stop_groups(list(self.live.values()))
        self.live.clear()

    def stop_one(self, name: str) -> None:
        stop_groups([self.live[name]])
        del self.live[name]


def stop_groups(groups: list[subprocess.Popen]) -> None:
    signal_groups(groups, signal.SIGTERM)
    stop_at = time.monotonic() + 8
    remaining = groups
    while remaining and time.monotonic() < stop_at:
        for process in remaining:
            process.poll()
        remaining = [process for process in remaining if group_alive(process.pid)]
        if remaining:
            time.sleep(0.25)
    signal_groups(remaining, signal.SIGKILL)
    for process in groups:
        process.wait(timeout=5)


def group_alive(pid: int) -> bool:
    try:
        os.killpg(pid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def signal_groups(processes: list[subprocess.Popen], sig: int) -> None:
    for process in processes:
        try:
            os.killpg(process.pid, sig)
        except ProcessLookupError:
            continue


def sam_command(work: Path, source: Path, backend: str, *, device: str = "cuda") -> list[str]:
    if backend in ("fallback", "cpu_fallback"):
        return [str(work / "envs/policy/bin/python"), str(source / "scripts/colab/fallback.py"),
                "--port", "18300", "--cache-images", "16", "--backend", backend]
    if backend == "open_vocab_gdino_sam2":
        return [str(work / "envs/sam/bin/python"), str(source / "scripts/colab/open_vocab.py"),
                "--port", "18300", "--cache-images", "16", "--models", str(work / "models"), "--device", device]
    return [str(work / "envs/sam/bin/python"), str(work / "Fast-RUA/harness/services/sam3_server.py"),
            "--port", "18300", "--cache-images", "16", "--checkpoint", str(work / "models" / SAM.name / "sam3.pt")]


def vllm_command(work: Path, role: str, gpu: GPU, quantized: Path | None, *, a100_paired: bool = False) -> list[str]:
    model = PLANNER if role == "planner" else MONITOR
    path = quantized or (work / "models" / model.name)
    # vLLM checks this fraction against free memory at startup even with a fixed KV allocation.
    utilization = {"a100_80g": "0.33", "a100_40g": "0.40", "l4_24g": "0.45"}[gpu.preset]
    if gpu.preset == "l4_24g" and role == "monitor" and quantized is None:
        utilization = "0.75"
    command = [
        str(work / "envs/vllm/bin/vllm"), "serve", str(path), "--host", "127.0.0.1", "--dtype", "bfloat16",
        "--enforce-eager", "--max-num-seqs", "1", "--max-num-batched-tokens", "2048",
        "--enable-prefix-caching", "--enable-chunked-prefill", "--limit-mm-per-prompt",
        '{"image":{"count":8,"width":512,"height":512},"video":0}',
        "--default-chat-template-kwargs", '{"enable_thinking":false}', "--kv-cache-memory-bytes", "1610612736",
        "--gpu-memory-utilization", utilization,
    ]
    if a100_paired:
        utilization = "0.24" if gpu.preset == "a100_80g" else "0.20"
        command[command.index("--gpu-memory-utilization") + 1] = utilization
        cache_mib = (2304 if gpu.preset == "a100_40g" else 2560) if role == "planner" else 1280
        command[command.index("--kv-cache-memory-bytes") + 1] = str(cache_mib * 1024**2)
        if role == "planner" and gpu.preset == "a100_80g":
            command[command.index("--max-num-batched-tokens") + 1] = "4096"
    if role == "planner":
        command += ["--port", "18080", "--served-model-name", PLANNER_ID, "--max-model-len", "16384",
                    "--enable-auto-tool-choice", "--tool-call-parser", "qwen3_xml"]
        if a100_paired and gpu.preset == "a100_40g" and quantized is None:
            command += ["--quantization", "fp8"]
        if not a100_paired and gpu.planner_offload_gib and quantized is None:
            command += ["--cpu-offload-gb", str(gpu.planner_offload_gib)]
    else:
        command += ["--port", "7060", "--max-model-len", "8192"]
        if quantized is not None:
            command += ["--served-model-name", ADAPTER_ID]
        else:
            command += ["--enable-lora", "--max-lora-rank", "32",
                        "--lora-modules", f"{ADAPTER_ID}={work / 'models' / LORA.name}"]
    return command


def log_has_oom(log_dir: Path) -> bool:
    pattern = re.compile(r"cuda out of memory|outofmemoryerror|gpu out of memory|cublas_status_alloc_failed", re.I)
    return any(pattern.search(path.read_text(errors="replace")) for path in log_dir.glob("*.log"))
