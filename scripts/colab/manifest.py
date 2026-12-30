"""Durable episode commits and recovery validation for the Colab driver."""

from __future__ import annotations

import hashlib
import json
import re
import shutil
import uuid
from pathlib import Path

from liverua.eval.scorer import read_jsonl, score_episode

SAFE_NAME = re.compile(r"[A-Za-z0-9][A-Za-z0-9_.-]{0,127}\Z")
OOM = re.compile(r"cuda out of memory|outofmemoryerror|gpu out of memory|cublas_status_alloc_failed", re.I)


def identifier(text: str) -> str:
    if not SAFE_NAME.fullmatch(text):
        raise ValueError(f"invalid run or episode ID: {text!r}")
    return text


def write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        with tmp.open("x", encoding="utf-8") as stream:
            json.dump(payload, stream, indent=2, allow_nan=False)
            stream.write("\n")
            stream.flush()
        tmp.replace(path)
    finally:
        tmp.unlink(missing_ok=True)


def load_json(path: Path) -> dict:
    return json.loads(path.read_text(encoding="utf-8"))


def sha256_file(path: Path) -> str:
    """Hash large artifacts with bounded memory on Python 3.10+."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def validate_episode(directory: Path, spec: dict, config: dict) -> dict:
    for name in ("result.json", "events.jsonl", "server.log", "rt_trace.jsonl"):
        if not (directory / name).is_file():
            raise ValueError(f"missing {name}")
    metric_paths = list(directory.glob("*_rt_metrics.json"))
    if len(metric_paths) != 1:
        raise ValueError("expected one _rt_metrics.json")
    metrics = load_json(metric_paths[0])
    if not {"sim_status", "event_summary", "interrupt_metrics"} <= metrics.keys():
        raise ValueError("incomplete _rt_metrics.json")
    result = load_json(directory / "result.json")
    if not result.get("end") or result["end"] in ("error", "gateway_error") or result.get("errors") or result["verdict"].get("failure"):
        raise ValueError(f"episode infrastructure error: {result.get('end')}, {result.get('errors')}")
    events = read_jsonl(directory / "events.jsonl")
    if not any(event.get("kind") == "start" and event.get("perception") is True for event in events):
        raise ValueError("Harness did not initialize the perception endpoint")
    if any(event.get("kind") in ("error", "perception_unavailable") for event in events):
        raise ValueError("Harness recorded a protocol or perception error")
    server_log = (directory / "server.log").read_text(errors="replace")
    if OOM.search(server_log):
        raise ValueError("simulator reported out of memory")
    if config.get("a100_plan"):
        bad_response = any(event.get("kind") == "request" and (
            event.get("status") != 200 or event.get("finish_reason") == "length"
        ) for event in events)
        timeout = re.search(r"\btimed out\b|\btimeout(?:error|exception)\b|illegal memory access", server_log, re.I)
        if result["end"] == "time_limit" or bad_response or timeout:
            raise ValueError("A100 planner or monitor request failed, timed out or truncated")
        if spec.get("demo") and len(list((directory / "demo-rgb").glob("*.png"))) < 2:
            raise ValueError("missing demo RGB sequence")
    score = score_episode(directory)
    if spec["scenario"] == "goal_switch" and score["goal_switch_verdict_error"]:
        raise ValueError("could not resolve the goal-switch objects")
    expected = {"task": spec["task"], "seed": spec["seed"], "scenario": spec["scenario"],
                "observer_mode": spec["observer"], "cohort": spec["cohort"], "speed_m_s": spec["speed"],
                "polling_mode": config["polling_mode"], "perception_backend": config["perception_backend"]}
    settings = config
    if variant := spec.get("variant"):
        settings = config["variants"][variant]
        expected["evaluation_variant"] = variant
    if settings.get("tracker_mode", "off") != "off":
        expected.update(tracker_mode=settings["tracker_mode"], tracker_hz=settings["tracker_hz"])
    elif variant:
        expected.update(tracker_mode="off", tracker_hz=None)
    if settings.get("fast_loop_mode") is not None:
        expected["fast_loop_mode"] = settings["fast_loop_mode"]
    if any(score.get(key) != value for key, value in expected.items()):
        raise ValueError("episode artifacts do not match the requested configuration")
    if spec["scenario"] in ("moving_target", "sudden_shift") and not score["injection_bound"]:
        raise ValueError("could not bind the injection object")
    return score


def artifact_inventory(directory: Path) -> dict:
    files = {}
    for path in sorted(directory.rglob("*")):
        if path.is_symlink():
            raise ValueError(f"symlink in episode artifacts: {path.name}")
        if not path.is_file() or path.name == "episode.json":
            continue
        files[path.relative_to(directory).as_posix()] = artifact_inventory_source_entry(path)
    return files


class Manifest:
    def __init__(self, root: Path, config: dict):
        self.root = root
        self.path = root / "manifest.json"
        self.config = config
        self.data = load_json(self.path) if self.path.exists() else {"schema_version": 1, "config": config, "episodes": {}}
        if self.data["schema_version"] != 1 or self.data["config"] != config:
            raise ValueError("run ID already exists with a different configuration; choose a new run ID")

    def save(self) -> None:
        write_json(self.path, self.data)

    def entry(self, name: str, spec: dict) -> dict:
        identifier(name)
        entry = self.data["episodes"].setdefault(name, {"state": "pending", "spec": spec, "attempts": 0})
        if entry["spec"] != spec:
            raise ValueError(f"episode configuration drift for {name}")
        return entry

    def recover(self, name: str, spec: dict) -> bool:
        entry = self.entry(name, spec)
        folder = self.root / "episodes" / name
        if folder.exists():
            try:
                capsule = load_json(folder / "episode.json")
                if (capsule["spec"] != spec or capsule["config"] != self.config
                        or artifact_inventory(folder) != capsule["artifacts"]):
                    raise ValueError("episode or inventory mismatch")
                validate_episode(folder, spec, self.config)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self.archive(name, folder, f"integrity-{uuid.uuid4().hex[:8]}", move=True)
                entry.update(state="failed", error=str(exc))
                self.save()
                return False
            entry.update(state="complete", wall_s=capsule["wall_s"], gpu=capsule["gpu"])
            entry.pop("error", None)
            self.save()
            return True
        if entry["state"] in ("running", "complete"):
            entry.update(state="failed", error="interrupted before a verified Drive commit")
            self.save()
        return False

    def begin(self, name: str, spec: dict) -> int:
        entry = self.entry(name, spec)
        entry["attempts"] += 1
        entry.update(state="running")
        entry.pop("error", None)
        self.save()
        return entry["attempts"]

    def commit(self, name: str, source: Path, spec: dict, wall_s: float, gpu: dict) -> dict:
        score = validate_episode(source, spec, self.config)
        final = self.root / "episodes" / identifier(name)
        final.parent.mkdir(parents=True, exist_ok=True)
        if final.exists():
            raise FileExistsError(final)
        staging = final.with_name(f".{name}.{uuid.uuid4().hex}.partial")
        try:
            shutil.copytree(source, staging, ignore=shutil.ignore_patterns("workspace"), symlinks=True)
            inventory = artifact_inventory(staging)
            if any(info != artifact_inventory_source_entry(source / path) for path, info in inventory.items()):
                raise ValueError("artifact changed during transfer")
            write_json(staging / "episode.json", {"spec": spec, "config": self.config, "wall_s": wall_s,
                                                 "gpu": gpu, "artifacts": inventory})
            validate_episode(staging, spec, self.config)
            staging.rename(final)
        finally:
            if staging.exists():
                shutil.rmtree(staging)
        if not self.recover(name, spec):
            raise ValueError("Drive artifact verification failed after commit")
        return score

    def archive(self, name: str, source: Path, suffix: str, *, move: bool = False) -> None:
        path = self.root / "attempts" / identifier(name) / identifier(suffix)
        path.parent.mkdir(parents=True, exist_ok=True)
        if move:
            source.rename(path)
        elif source.exists():
            shutil.copytree(source, path, ignore=shutil.ignore_patterns("workspace"), symlinks=True)

    def fail(self, name: str, error: str, wall_s: float, gpu: dict) -> None:
        self.data["episodes"][name].update(state="failed", error=error, wall_s=wall_s, gpu=gpu)
        self.save()


def artifact_inventory_source_entry(path: Path) -> dict:
    digest = sha256_file(path)
    return {"bytes": path.stat().st_size, "sha256": digest}
