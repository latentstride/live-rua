"""CPU regression coverage for the A100 plan, wire protocol and runtime guards."""

from __future__ import annotations

import base64
import hashlib
import importlib.util
import io
import json
import os
import sys
import threading
from copy import deepcopy
from http.server import ThreadingHTTPServer
from pathlib import Path
from types import SimpleNamespace
from urllib.error import HTTPError

import numpy as np
import pytest
from PIL import Image

from liverua.benches.libero.context_window import fit_context

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def colab(monkeypatch):
    monkeypatch.syspath_prepend(str(ROOT / "scripts/colab"))
    import a100
    import a100_budget
    import a100_plan
    import config
    import fallback
    import models
    import open_vocab
    import services

    return SimpleNamespace(a100=a100, budget=a100_budget, plan=a100_plan, cfg=config, fallback=fallback,
                           models=models, vision=open_vocab, services=services)


@pytest.fixture
def matrix():
    return json.loads((ROOT / "configs/a100_paired_eval.json").read_text())


def test_moving_servo_matrix_and_first_episode_gate(colab, matrix):
    budget, blocks = colab.plan.moving_servo_plan(matrix)
    assert budget["total_cu"] == 8
    eps = [ep for block in blocks for ep in block]
    assert len(eps) == 16
    assert {ep.speed for ep in eps} == {0.045, 0.08}
    assert all([ep.variant for ep in block] == ["phase3_full", "phase2_detect"] for block in blocks)
    assert eps[0].speed == 0.08
    assert {(ep.task, ep.seed, ep.speed, ep.variant) for ep in eps if ep.demo} == {
        ("libero_spatial_t8", 0, 0.08, "phase3_full"),
        ("libero_spatial_t8", 0, 0.08, "phase2_detect"),
    }
    trace = dict(terminal_approaches=1, ticks=4, engaged_approaches=1)
    assert colab.a100.servo_trigger_gate({"fast_loop": trace})["passed"]
    for field in trace:
        assert not colab.a100.servo_trigger_gate({"fast_loop": {**trace, field: 0}})["passed"]
    assert not colab.a100.servo_trigger_gate({})["passed"]


def test_frozen_matrix(colab, matrix):
    smoke, core = colab.plan.expand(matrix)
    assert len(smoke) == 11
    assert len(core) == 24
    rows = [ep for block in core for ep in block]
    assert len(rows) == 88
    assert len({ep.id for ep in [*smoke, *rows]}) == 99
    assert len([ep for ep in rows if ep.demo]) == 2
    for block in core:
        assert len({(ep.task, ep.seed, ep.scenario, ep.speed, ep.observer) for ep in block}) == 1
        assert set(matrix["gate2"]["core_variants"]) <= {ep.variant for ep in block}
        if block[0].scenario == "goal_switch":
            flags = block[0].flags()
            assert flags[flags.index("--event-mode") + 1] == "human_bargein"
            assert flags[flags.index("--alt-obj") + 1] == "akita_black_bowl_2"
    assert {ep.observer for ep in smoke if ep.scenario == "static"} == {"none", "exec_aware"}


@pytest.mark.parametrize("field", ["over_budget", "no_heldout", "no_static_threshold", "missing_variant", "bad_demo"])
def test_matrix_rejects_invalid_design(colab, matrix, field):
    damaged = deepcopy(matrix)
    if field == "over_budget":
        damaged["budget"]["gate2_cu"] = 28.1
    elif field == "no_heldout":
        damaged["gate2"]["cohorts"]["heldout"] = []
    elif field == "no_static_threshold":
        damaged["gate1"]["static_min_success_per_mode"] = 1
    elif field == "missing_variant":
        damaged["gate2"]["core_variants"].remove("phase2_detect")
    else:
        damaged["gate2"]["demo"]["seed"] = 99
    with pytest.raises(ValueError):
        colab.plan.expand(damaged)


def test_static_quality_gate_is_separate_per_arm(colab):
    static = [{"scenario": "static", "evaluation_variant": variant, "task_success": i < 2}
              for variant in ("clean_fixed", "open_loop") for i in range(4)]
    stress = [{"scenario": scenario, "gt_events": 1}
              for scenario in ("sudden_shift", "moving_target", "moving_target")]
    assert colab.a100.gate1_checks(static + stress)["passed"]
    static[4]["task_success"] = False
    static[2]["task_success"] = True
    assert not colab.a100.gate1_checks(static + stress)["passed"]


def test_leases_charge_setup_and_reserve_abandoned_session(colab, matrix, tmp_path, monkeypatch):
    clock = [1000]
    monkeypatch.setattr(colab.budget.time, "time", lambda: clock[0])
    path = tmp_path / "cu.json"
    limits = matrix["budget"]
    budget = colab.budget.Budget(path, limits, 12.)
    first = budget.acquire(1, 970.)
    clock[0] += 270
    budget.close(first, "paused")
    assert limits["gate1_cu"] == 10 and limits["total_cu"] == 32
    assert budget.remaining_cu(1) == 9.
    assert budget.remaining_cu(2) == 21.
    budget.acquire(1, clock[0])
    restarted = colab.budget.Budget(path, limits, 15.)
    assert restarted.remaining_cu(1) == 0.
    assert restarted.remaining_cu(2) == 21.


def test_selection_and_a100_commands(colab, monkeypatch, tmp_path):
    monkeypatch.setattr(colab.models, "sam_access", lambda token: None)
    assert colab.models.select_backend("auto", False, "example") == "sam3"

    def deny(token):
        raise colab.models.SamAccessError("HTTP 403")

    monkeypatch.setattr(colab.models, "sam_access", deny)
    assert colab.models.select_backend("auto", False, None) == "open_vocab_gdino_sam2"
    assert colab.models.select_backend("cpu_fallback", False, None) == "cpu_fallback"
    for profile, mib in (("a100_80g", 81148), ("a100_40g", 40536)):
        gpu = colab.cfg.detect_gpu(f"A100, {mib}, driver, GPU-example", profile)
        planner = colab.services.vllm_command(tmp_path, "planner", gpu, None, a100_paired=True)
        monitor = colab.services.vllm_command(tmp_path, "monitor", gpu, None, a100_paired=True)
        assert planner[planner.index("--max-model-len") + 1] == "16384"
        assert monitor[monitor.index("--max-model-len") + 1] == "8192"
        assert "--enable-lora" in monitor
        assert "--quantization" not in monitor
        assert "--cpu-offload-gb" not in planner + monitor
        assert ("--quantization" in planner) == (profile == "a100_40g")
        assert planner[planner.index("--max-num-batched-tokens") + 1] == ("4096" if profile == "a100_80g" else "2048")
        device = colab.a100.perception_device(gpu)
        perception = colab.services.sam_command(tmp_path, ROOT, "open_vocab_gdino_sam2", device=device)
        assert perception[-2:] == ["--device", "cuda"]
    l4 = colab.cfg.detect_gpu("NVIDIA L4, 23034, driver, GPU-example", "l4_24g")
    assert colab.a100.perception_device(l4) == "cpu"
    merged = colab.services.vllm_command(tmp_path, "monitor", gpu, tmp_path / colab.models.MERGED_MONITOR,
                                       a100_paired=True)
    assert "--enable-lora" not in merged and colab.cfg.ADAPTER_ID in merged


class FakeModels:
    def __init__(self):
        self.calls = []

    def detect(self, image, text, threshold, limit):
        self.calls.append(("detect", image.size, text, threshold, limit))
        return [([1, 1, 4, 3], .71), ([4, 1, 6, 4], .91)]

    def masks(self, image, *, boxes=None, points=None, labels=None, multimask=False):
        self.calls.append(("mask", boxes, points, labels, multimask))
        n, variants = len(boxes) if boxes else 1, 3 if multimask else 1
        masks = np.zeros((n, variants, image.height, image.width), dtype=bool)
        for i in range(n):
            masks[i, :, 1:3, 1 + 2 * i:3 + 2 * i] = True
        return masks, np.full((n, variants), .88)


@pytest.fixture
def service(colab):
    models = FakeModels()
    seg = colab.vision.Segmenter(models)
    server = ThreadingHTTPServer(("127.0.0.1", 0), colab.fallback.Handler)
    server.service = colab.fallback.Service(1, colab.vision.BACKEND, "cpu", seg)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        yield f"http://127.0.0.1:{server.server_port}", models
    finally:
        server.shutdown()
        server.server_close()
        thread.join()


def test_open_vocab_http_contract(colab, service):
    api, models = service
    request = colab.services.request_json
    health = request(api + "/health")
    assert health["ok"] and health["perception_backend"] == "open_vocab_gdino_sam2"
    rgb = np.arange(6 * 7 * 3, dtype=np.uint8).reshape(6, 7, 3)
    raw = {"shape": [6, 7], "rgb_b64": base64.b64encode(rgb).decode()}
    uploaded = request(api + "/image", raw)
    key = hashlib.sha256(b"6x7:" + rgb.tobytes()).hexdigest()
    assert uploaded["image_id"] == key and not uploaded["cached"]
    assert request(api + "/image", raw)["cached"]
    reply = request(api + "/segment", {"image_id": key, "text": "black bowl", "min_score": .8, "max_masks": 2})
    assert reply["kind"] == "text" and (reply["h"], reply["w"]) == (6, 7)
    mask, = reply["masks"]
    assert mask["box"] == [3, 1, 4, 2]
    assert mask["area"] == 4 and mask["score"] == .91
    pixels = np.asarray(Image.open(io.BytesIO(base64.b64decode(mask["png_b64"]))))
    assert pixels.shape == (6, 7) and np.count_nonzero(pixels) == 4
    assert request(api + "/segment", {"image_id": key, "box": [0, 0, 4, 4]})["kind"] == "box"
    assert len(request(api + "/segment", {"image_id": key, "points": [[2, 1]]})["masks"]) == 3
    mixed = {"image_id": key, "box": [-3, 0, 4, 4], "points": [[2, 1], [6, 5]], "labels": [1, 0]}
    assert request(api + "/segment", mixed)["kind"] == "points+box"
    assert models.calls[-1] == ("mask", [[0, 0, 4, 4]], [[2, 1], [6, 5]], [1, 0], False)
    with pytest.raises(HTTPError) as exc:
        request(api + "/segment", {"image_id": key, "points": [[8, 1]]})
    assert exc.value.code == 400
    with pytest.raises(HTTPError) as exc:
        request(api + "/segment", {"image_id": "evicted", "text": "bowl"})
    assert exc.value.code == 404
    for format_name in ("PNG", "JPEG"):
        picture = io.BytesIO()
        Image.fromarray(rgb).save(picture, format=format_name)
        received = request(api + "/image", {f"{format_name.lower()}_b64": base64.b64encode(picture.getvalue()).decode()})
        assert (received["h"], received["w"]) == (6, 7)


def test_pinned_fast_rua_client_when_checkout_available(service):
    checkout = os.environ.get("FASTRUA_CONTRACT_ROOT")
    if checkout is None:
        pytest.skip("set FASTRUA_CONTRACT_ROOT to run the pinned upstream client integration")
    client_file = Path(checkout) / "harness/src/rua_harness/vision/sam3_client.py"
    spec = importlib.util.spec_from_file_location("upstream_sam3_client", client_file)
    client_module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = client_module
    try:
        spec.loader.exec_module(client_module)
        url, _ = service
        rgb = np.zeros((6, 7, 3), dtype=np.uint8)
        with client_module.Sam3Client(url) as client:
            assert client.available()
            assert len(client.segment(rgb, text="plate")) == 2
            assert client.segment(rgb, box=(0, 0, 6, 5))[0].mask.shape == (6, 7)
            assert len(client.segment(rgb, points=[(3, 2)], multimask=True)) == 3
            client.upload(np.ones_like(rgb))  # evicts the first image in the service
            assert client.segment(rgb, text="bowl")[0].area == 4  # upstream auto-uploads on 404
    finally:
        del sys.modules[spec.name]


def test_context_drops_complete_old_turns():
    header = [{"role": "system"}, {"role": "user"}]
    turn = [{"role": "assistant", "tool_calls": [{}]}, {"role": "tool"}, {"role": "user"}]
    messages = [*header, *turn, *turn]
    candidate, tokens, removed = fit_context(messages, lambda items: len(items) * 100, 500)
    assert candidate == [*header, *turn]
    assert (tokens, removed) == (500, 3)
    assert len(messages) == 8
    with pytest.raises(ValueError, match="most recent tool exchange"):
        fit_context(messages, lambda items: len(items) * 100, 400)



def test_dino_ranks_relation_without_treating_plate_as_bowl(colab):
    terms, refs = colab.vision.detection_terms("black bowl between the plate and the ramekin")
    assert terms[:3] == ["black bowl", "round flat plate", "small silver ramekin"]
    assert refs == 2
    scores = np.array([[.54, .05, .03], [.49, .11, .17], [.15, .84, .02], [.16, .03, .69]], dtype=np.float32)
    centers = np.array([[.86, .49], [.75, .58], [.77, .72], [.71, .49]], dtype=np.float32)
    ranked = colab.vision.rank_detections(scores, centers, refs)
    assert ranked[1] > .35 > ranked[0]
    assert ranked[2:].tolist() == [0., 0.]
    scores[:, 2] = .10
    assert not colab.vision.rank_detections(scores, centers, refs).any()
