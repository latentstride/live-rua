"""Local CPU tests for the Colab matrix, Drive commit, pins and fallback."""

from __future__ import annotations

import base64
import hashlib
import io
import json
import os
import subprocess
import sys
import threading
import urllib.error
from dataclasses import asdict
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import ModuleType, SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from test_phase1_scorer import episode


@pytest.fixture
def colab(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts" / "colab"))
    import config
    import fallback
    import manifest
    import models
    import phase1
    import services

    return SimpleNamespace(cfg=config, fallback=fallback, manifest=manifest, models=models,
                           phase1=phase1, services=services)


@pytest.mark.parametrize(("name", "memory", "preset", "reserve", "offload"), [
    ("NVIDIA A100-SXM4-80GB", 81148, "a100_80g", 8, 0),
    ("NVIDIA A100-SXM4-40GB", 40536, "a100_40g", 4, 8),
    ("NVIDIA L4", 23034, "l4_24g", 2, 0),
])
def test_gpu_profile_uses_reported_memory(colab, name, memory, preset, reserve, offload):
    raw = f"{name}, {memory}, 570.10.5, GPU-example"
    gpu = colab.cfg.detect_gpu(raw)
    assert (gpu.preset, gpu.ceiling_mib, gpu.planner_offload_gib) == (preset, memory - reserve * 1024, offload)
    assert colab.cfg.detect_gpu(raw, preset) == gpu
    with pytest.raises(ValueError, match="requested"):
        colab.cfg.detect_gpu(raw, "mismatch")
    with pytest.raises(ValueError, match="exactly one"):
        colab.cfg.detect_gpu(f"{raw}\n{raw}")


@pytest.mark.parametrize(("backend", "gpu", "native", "open_vocab", "l4"), [
    ("sam3", "NVIDIA A100", True, False, False),
    ("open_vocab_gdino_sam2", "NVIDIA L4", False, True, True),
    ("fallback", "NVIDIA L4", False, False, True),
    ("cpu_fallback", "NVIDIA A100", False, False, False),
])
def test_bootstrap_installs_and_checks_only_selected_dependencies(tmp_path, backend, gpu, native, open_vocab, l4):
    script = Path(__file__).resolve().parents[1] / "scripts/colab/bootstrap.sh"
    work = tmp_path / "work"
    commands = tmp_path / "bin"
    commands.mkdir()
    stub = commands / "stub"
    stub.write_text("""#!/bin/bash
printf '%s %s\n' "$0" "$*" >> "$COMMAND_LOG"
case "${0##*/}" in
  nvidia-smi) printf '%s\n' "$GPU_NAME" ;;
  uname) echo x86_64 ;;
  git) [[ " $* " != *" rev-parse "* ]] || echo fixture-revision ;;
  python3) echo fixture-revision ;;
esac
""")
    stub.chmod(0o755)
    for command in ("uname", "nvidia-smi", "df", "free", "apt-get", "ldconfig", "ls", "git", "python3", "uv"):
        (commands / command).symlink_to(stub)
    for name in ("policy", "vllm", "sam", "libero"):
        python = work / f"envs/{name}/bin/python"
        python.parent.mkdir(parents=True)
        python.symlink_to(stub)
    harness = work / "Fast-RUA/harness"
    setup = harness / "scripts/setup/setup_libero.sh"
    setup.parent.mkdir(parents=True)
    setup.touch()
    libero_env = harness / ".bench-data/libero-pro/env.sh"
    libero_env.parent.mkdir(parents=True)
    libero_env.write_text('LIBERO_BENCH_PY="$LIVERUA_WORK/envs/libero/bin/python"\n')
    log = tmp_path / "commands.log"
    env = {**os.environ, "PATH": f"{commands}:{os.environ['PATH']}", "LIVERUA_WORK": str(work),
           "LIVERUA_PERCEPTION_BACKEND": backend, "COMMAND_LOG": str(log), "GPU_NAME": gpu}
    subprocess.run(["bash", script], env=env, check=True, capture_output=True, text=True)
    calls = log.read_text()
    assert "envs/libero/bin/python -m pip install" in calls
    assert any("envs/libero/bin/python -m pip install" in line and "httpx==0.28.1" in line
               for line in calls.splitlines())
    assert any("envs/libero/bin/python -c" in line and "import cv2, httpx" in line
               and "rua_harness.vision.sam3_client" in line and "liverua.benches.libero.server" in line
               for line in calls.splitlines())
    for package in ("pycocotools==2.0.11", "build_sam3_image_model", "sam3 @ git+"):
        assert (package in calls) == native
    for symbol in ("GroundingDinoForObjectDetection", "Sam2Processor", "open_vocab.py --help"):
        assert (symbol in calls) == open_vocab
    for package in ("accelerate==1.12.0", "peft==0.18.1", "bitsandbytes==0.49.2", "Linear4bit"):
        assert (package in calls) == l4
    assert ("envs/sam/bin/python" in calls) == (native or open_vocab)


def test_gpu_memory_query_includes_graphics_and_compute(colab):
    runtime_xml = """<nvidia_smi_log><gpu>
      <fb_memory_usage><used>4000 MiB</used></fb_memory_usage><processes>
      <process_info><pid>30</pid><type>G</type><process_name>EGL</process_name><used_memory>250 MiB</used_memory></process_info>
      <process_info><pid>39</pid><type>C</type><process_name>monitor</process_name><used_memory>3750 MiB</used_memory></process_info>
      </processes></gpu></nvidia_smi_log>"""
    used, processes = colab.services.gpu_stats(runtime_xml)
    assert used == 4000
    assert [(item["type"], item["mib"]) for item in processes] == [("G", 250), ("C", 3750)]


def test_gpu_budget_stops_supervisor(colab, tmp_path, monkeypatch):
    gpu = colab.cfg.detect_gpu("NVIDIA L4, 23034, 570, GPU-example")
    xml = f"<log><gpu><fb_memory_usage><used>{gpu.ceiling_mib + 1} MiB</used></fb_memory_usage></gpu></log>"
    monkeypatch.setattr(colab.services.subprocess, "check_output", lambda *args, **kwargs: xml)
    supervisor = colab.services.Supervisor(gpu, tmp_path, float("inf"), {})
    with pytest.raises(RuntimeError, match="memory guard tripped"):
        supervisor.check()
    assert supervisor.peaks["idle"]["device_mib"] == gpu.ceiling_mib + 1
    assert (tmp_path / "gpu.jsonl").is_file()


def test_supervisor_stops_its_process_group(colab, tmp_path):
    gpu = colab.cfg.detect_gpu("NVIDIA L4, 23034, 570, GPU-example")
    with colab.services.Supervisor(gpu, tmp_path, float("inf"), {}) as supervisor:
        service = supervisor.start("dummy", [sys.executable, "-c", "import time; time.sleep(60)"], tmp_path)
        assert colab.services.group_alive(service.pid)
    assert service.poll() is not None and not colab.services.group_alive(service.pid)


def test_matrix_and_service_flags(colab, tmp_path):
    cfg = colab.cfg
    smoke = cfg.episode_matrix("smoke")
    assert [(ep.scenario, ep.observer, ep.speed) for ep in smoke] == [
        ("static", "none", None), ("static", "exec_aware", None), ("sudden_shift", "exec_aware", None),
        ("moving_target", "exec_aware", 0.045), ("moving_target", "exec_aware", 0.08),
    ]
    short = cfg.episode_matrix("short")
    assert len(short) == 20 and len({ep.id for ep in short}) == 20
    for task in cfg.TASKS:
        for seed in (0, 1):
            assert len([ep for ep in short if ep.task == task and ep.seed == seed]) == 5
    assert cfg.episode_matrix("all", split_l4=True) == smoke[:1]
    assert "--target-obj" in smoke[-1].flags() and "--start-step" in smoke[-1].flags()
    gpu = cfg.detect_gpu("NVIDIA A100-SXM4-40GB, 40536, 570, GPU-example")
    command = colab.services.vllm_command(tmp_path, "planner", gpu, None)
    assert command[command.index("--cpu-offload-gb") + 1] == "8"
    assert command[command.index("--tool-call-parser") + 1] == "qwen3_xml"
    command = colab.services.vllm_command(tmp_path, "monitor", gpu, None)
    assert command[command.index("--max-model-len") + 1] == "8192"
    assert "--enable-lora" in command


def test_sam_access_denial_fallback_is_explicit(colab, monkeypatch):
    hub = ModuleType("huggingface_hub")
    errors = ModuleType("huggingface_hub.errors")

    class HubError(Exception):
        response = SimpleNamespace(status_code=403)

    def deny(url, *, token):
        assert colab.cfg.SAM.revision in url and token == "test-token"
        raise HubError()

    hub.get_hf_file_metadata = deny
    hub.hf_hub_url = lambda repo, file, revision: f"https://example.test/{repo}/{revision}/{file}"
    errors.HfHubHTTPError = HubError
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setitem(sys.modules, "huggingface_hub.errors", errors)
    with pytest.raises(colab.models.SamAccessError, match="HTTP 403.*HF_TOKEN"):
        colab.models.select_backend("sam3", False, "test-token")
    assert colab.models.select_backend("sam3", True, "test-token") == "fallback"
    assert colab.models.select_backend("fallback", False, None) == "fallback"
    HubError.response.status_code = 503
    with pytest.raises(HubError):
        colab.models.select_backend("sam3", True, "test-token")


def test_snapshot_uses_pinned_revision_and_drive_as_recovery_cache(colab, tmp_path, monkeypatch):
    drive, work = tmp_path / "drive", tmp_path / "content"
    model = colab.cfg.SAM
    hub = ModuleType("huggingface_hub")

    def info(repo, *, revision, files_metadata, token):
        assert (repo, revision, files_metadata, token) == (model.repo, model.revision, True, "test")
        return SimpleNamespace(sha=revision, siblings=[SimpleNamespace(rfilename="sam3.pt", size=4),
                                                      SimpleNamespace(rfilename="README.md", size=9)])

    def download(repo, *, revision, token, local_dir, allow_patterns, max_workers):
        assert (repo, revision, token, allow_patterns) == (model.repo, model.revision, "test", ["sam3.pt"])
        assert local_dir == drive / "checkpoints/hf" / model.repo / model.revision
        (local_dir / "sam3.pt").write_bytes(b"test")

    def rsync(args, *, check):
        assert args[:3] == ["rsync", "-rt", "--partial"] and check
        source, target = map(Path, args[-2:])
        (target / "sam3.pt").write_bytes((source / "sam3.pt").read_bytes())

    hub.HfApi = lambda: SimpleNamespace(model_info=info)
    hub.snapshot_download = download
    monkeypatch.setitem(sys.modules, "huggingface_hub", hub)
    monkeypatch.setattr(colab.models.subprocess, "run", rsync)
    inventory = colab.models.stage_snapshot(model, drive, work, "test")
    assert inventory["files"] == {"sam3.pt": 4}
    assert (work / "models/sam3/sam3.pt").read_bytes() == b"test"


def static_artifacts(colab, tmp_path, *, backend="fallback"):
    record = episode(tmp_path, scenario="static", observer="none", backend=backend)
    (record / "server.log").write_text("server ready")
    (record / "events.jsonl").write_text('{"kind":"start","perception":true}\n')
    (record / "episode_rt_metrics.json").write_text('{"sim_status":{},"event_summary":{},"interrupt_metrics":{}}')
    result = json.loads((record / "result.json").read_text())
    result["end"] = "finish"
    (record / "result.json").write_text(json.dumps(result))
    return record


def test_manifest_atomic_commit_and_recovery(colab, tmp_path):
    config = {"perception_backend": "fallback", "polling_mode": "clean_fixed"}
    record = static_artifacts(colab, tmp_path / "local")
    payload = bytes(range(256)) * 4097
    (record / "sample.bin").write_bytes(payload)
    spec = asdict(colab.cfg.Episode("open", "", "task", 0, "static", "none"))
    root = tmp_path / "drive"
    log = colab.manifest.Manifest(root, config)
    assert not log.recover("open", spec)
    assert log.begin("open", spec) == 1
    log.commit("open", record, spec, 5.1, {"device_mib": 43})
    archived = root / "episodes" / "open"
    assert (archived / "rt_trace.jsonl").read_bytes() == (record / "rt_trace.jsonl").read_bytes()
    assert colab.manifest.load_json(archived / "episode.json")["artifacts"]["sample.bin"] == {
        "bytes": len(payload), "sha256": hashlib.sha256(payload).hexdigest(),
    }
    log.data["episodes"]["open"]["state"] = "running"
    log.save()
    recovered = colab.manifest.Manifest(root, config)
    assert recovered.recover("open", spec)
    assert recovered.data["episodes"]["open"]["attempts"] == 1
    assert recovered.data["episodes"]["open"]["wall_s"] == 5.1
    with pytest.raises(ValueError, match="different configuration"):
        colab.manifest.Manifest(root, {**config, "perception_backend": "sam3"})


def test_paired_phase3_manifest_recovers_each_variant(colab, tmp_path):
    cfg = colab.cfg
    names = list(cfg.VARIANTS)
    matrix = cfg.tracker_matrix({"cohort": "seen", "seeds": [0], "tasks": {
        "libero_spatial_t0": {"injection_target": "sim_bowl", "visual_label": "black bowl"},
    }})
    paired = cfg.paired_matrix(matrix, names)
    assert len(paired) == 24 and len({ep.id for ep in paired}) == 24
    assert all(retrieved.flags() == original.flags()
               for retrieved, original in zip(paired[::len(names)], matrix))
    config = {"perception_backend": "fallback", "polling_mode": "clean_fixed",
              "variants": {name: asdict(value) for name, value in cfg.VARIANTS.items()}}
    root = tmp_path / "drive"
    manifest = colab.manifest.Manifest(root, config)
    for name in names:
        record = static_artifacts(colab, tmp_path / "local" / name)
        trace = record / "rt_trace.jsonl"
        rows = colab.manifest.read_jsonl(trace)
        rows[0]["evaluation_variant"] = name
        variant = cfg.VARIANTS[name]
        if variant.tracker_mode != "off":
            rows[0].update(tracker_mode=variant.tracker_mode, tracker_hz=variant.tracker_hz)
        if variant.fast_loop_mode is not None:
            rows[0]["fast_loop_mode"] = variant.fast_loop_mode
        trace.write_text("".join(json.dumps(row) + "\n" for row in rows))
        spec = cfg.Episode(name, "", "task", 0, "static", "none", variant=name).spec()
        assert manifest.begin(name, spec) == 1
        manifest.commit(name, record, spec, 5.1, {})
        assert colab.manifest.Manifest(root, config).recover(name, spec)


def test_manifest_retries_incomplete_and_quarantines_corruption(colab, tmp_path):
    config = {"perception_backend": "fallback", "polling_mode": "clean_fixed"}
    record = static_artifacts(colab, tmp_path / "local")
    spec = asdict(colab.cfg.Episode("open", "", "task", 0, "static", "none"))
    root = tmp_path / "drive"
    log = colab.manifest.Manifest(root, config)
    log.begin("open", spec)
    assert not log.recover("open", spec)
    assert log.begin("open", spec) == 2
    (record / "server.log").unlink()
    with pytest.raises(ValueError, match="missing server.log"):
        log.commit("open", record, spec, 5.1, {})
    assert not (root / "episodes" / "open").exists()
    (record / "server.log").write_text("ok")
    log.commit("open", record, spec, 5.1, {})
    (root / "episodes" / "open" / "server.log").write_text("truncated")
    assert not log.recover("open", spec)
    assert log.data["episodes"]["open"]["state"] == "failed"
    assert list((root / "attempts" / "open").glob("integrity-*/episode.json"))
    assert log.begin("open", spec) == 3


def test_manifest_rejects_mislabeled_and_protocol_error_artifacts(colab, tmp_path):
    spec = asdict(colab.cfg.Episode("open", "", "task", 0, "static", "none"))
    path = static_artifacts(colab, tmp_path / "local")
    with pytest.raises(ValueError, match="configuration"):
        colab.manifest.validate_episode(path, spec, {"perception_backend": "sam3", "polling_mode": "clean_fixed"})
    (path / "events.jsonl").write_text('{"kind":"start","perception":true}\n{"kind":"perception_unavailable"}\n')
    with pytest.raises(ValueError, match="protocol"):
        colab.manifest.validate_episode(path, spec, {"perception_backend": "fallback", "polling_mode": "clean_fixed"})


def test_fallback_wire_protocol_and_cache(colab):
    fallback = colab.fallback
    with ThreadingHTTPServer(("127.0.0.1", 0), fallback.Handler) as server:
        server.service = fallback.Service(cache_images=1)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{server.server_port}"
        request = colab.services.request_json
        try:
            assert request(url + "/health")["perception_backend"] == "fallback"
            rgb = np.full((24, 20, 3), 165, np.uint8)
            rgb[5:11, 7:12] = 0
            raw = rgb.tobytes()
            uploaded = request(url + "/image", {"shape": [24, 20], "rgb_b64": base64.b64encode(raw).decode()})
            key = hashlib.sha256(b"24x20:" + raw).hexdigest()
            assert uploaded["image_id"] == key
            for kind, prompt in (("box", {"box": [7, 5, 11, 10]}),
                                 ("points", {"points": [[8, 6]], "labels": [1]}),
                                 ("text", {"text": "black bowl"})):
                reply = request(url + "/segment", {"image_id": key, **prompt})
                assert reply["kind"] == kind
                mask, = reply["masks"]
                assert mask["box"] == [7, 5, 11, 10] and mask["area"] == 30
                with Image.open(io.BytesIO(base64.b64decode(mask["png_b64"]))) as image:
                    np.testing.assert_array_equal(np.asarray(image) > 0, rgb[..., 0] == 0)
            assert request(url + "/segment", {"image_id": key, "text": "unregistered object"})["masks"] == []
            with pytest.raises(urllib.error.HTTPError) as bad:
                request(url + "/segment", {"image_id": key, "box": [70, 80, 100, 100]})
            assert bad.value.code == 400
            request(url + "/image", {"shape": [1, 1], "rgb_b64": base64.b64encode(b"abc").decode()})
            with pytest.raises(urllib.error.HTTPError) as missing:
                request(url + "/segment", {"image_id": key, "text": "black bowl"})
            assert missing.value.code == 404
            assert json.load(missing.value) == {"error": "unknown image"}
        finally:
            server.shutdown()
            thread.join(timeout=3)
