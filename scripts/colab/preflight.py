"""Verify pinned BDDL/init-state access, EGL, RGB-D and smoke target binding."""

from __future__ import annotations

import hashlib
import json
import sys
from pathlib import Path

import numpy as np
from config import SAM_URL, TARGET, TARGET_LABELS, TASKS
from PIL import Image


def main(out: Path) -> None:
    from rua_harness.benches.egl import pin

    pin("0")
    from liberopro.liberopro import benchmark
    from rua_harness.benches.libero.profiles import resolve_profile
    from rua_harness.benches.libero.sim import LiberoSim, task_of

    from liverua.benches.libero.server import InterruptibleLiberoServer  # noqa: F401
    from liverua.events import DynamicEventManager, DynamicEventSpec

    out.mkdir(parents=True, exist_ok=True)
    suites = {}
    for key in ("libero_spatial", "libero_object", "libero_goal", "libero_10"):
        suite = benchmark.get_benchmark_dict()[key]()
        assert suite.n_tasks == 10, (key, suite.n_tasks)
        tasks = []
        for index in range(10):
            task, states, bddl = task_of(key, index)
            assert len(states) > 0, (key, index)
            tasks.append({"bddl": task.bddl_file, "init_states": len(states),
                          "bddl_sha256": hashlib.sha256(Path(bddl).read_bytes()).hexdigest()})
        suites[key] = tasks

    checks = []
    samples = [(f"{suite}_t0", 0) for suite in suites] + [(TASKS[0], 1), (TASKS[1], 0), (TASKS[1], 1)]
    for task, seed in samples:
        sim = LiberoSim(task, **resolve_profile("libero", task, seed))
        try:
            info = sim.reset(seed)
            if task in TASKS:
                manager = DynamicEventManager(sim, DynamicEventSpec(mode="moving_target", target_obj=TARGET))
                assert manager.target_name == TARGET and manager.target_world_pos() is not None
            if (task, seed) == (TASKS[0], 0):
                Image.fromarray(sim.observe(["agentview"], robot_mask=False)["images"]["agentview"]).save(out / "frame-00.png")
            sim.step(np.zeros(7))
            obs = sim.observe(["agentview", "wrist"], robot_mask=False)
            assert obs["step"] == 1 and set(obs["images"]) == {"agentview", "wrist"}
            for cam, rgb in obs["images"].items():
                depth = obs["depth"][cam]
                assert rgb.shape == (512, 512, 3) and np.ptp(rgb) > 0, cam
                assert depth.shape == (512, 512) and np.mean(np.isfinite(depth) & (depth > 0)) > 0.95, cam
            if (task, seed) == (TASKS[0], 0):
                Image.fromarray(obs["images"]["agentview"]).save(out / "agentview.png")
            Image.fromarray(obs["images"]["agentview"]).save(out / f"frame-{len(checks) + 1:02d}.png")
            checks.append({"task": task, "seed": seed, "instruction": info["instruction"], "init_state": info["init_state"]})
        finally:
            sim.close()
    (out / "libero.json").write_text(json.dumps({
        "suites": suites, "checks": checks, "visual_identity_map": {task: {TARGET: TARGET_LABELS[task]} for task in TASKS},
    }, indent=2) + "\n", encoding="utf-8")


def probe_perception(out: Path, backend: str) -> None:
    from rua_harness.benches.egl import pin

    pin("0")
    from rua_harness.benches.libero.profiles import resolve_profile
    from rua_harness.benches.libero.sim import LiberoSim
    from rua_harness.vision.cameras import Camera
    from rua_harness.vision.rgbd import DepthScene, DepthView

    task = TASKS[0]
    sim = LiberoSim(task, **resolve_profile("libero", task, 0))
    try:
        sim.reset(0)
        cam = "agentview"
        obs = sim.observe([cam], robot_mask=False)
        c = obs["cameras"][cam]
        rgb = obs["images"][cam]
        camera = Camera(cam, c["focal"], np.asarray(c["pose"]), c["width"], c["height"], k=c.get("k"))
        view = DepthView(cam, rgb, obs["depth"][cam], camera, np.zeros(rgb.shape[:2], bool))
        scene = DepthScene(SAM_URL, cams=[cam], check_cam=lambda name: name)
        try:
            scene.bind(lambda cams: {cam: view})
            masks = scene.find(cam, "black bowl")
            assert masks, "text segmentation returned no masks"
            ys, xs = np.nonzero(masks[0].pixels)
            box = (int(xs.min()), int(ys.min()), int(xs.max()), int(ys.max()))
            assert scene.find(cam, box=box), "box segmentation returned no masks"
            thing = scene.measure(masks[0], cams=[cam])
            assert thing.found and np.isfinite(thing.center_xyz).all(), "find → measure did not yield a 3D position"
            (out / "perception.json").write_text(json.dumps({"perception_backend": backend,
                "text_masks": len(masks), "box": box, "center_xyz_m": list(map(float, thing.center_xyz))}) + "\n")
        finally:
            scene.close()
    finally:
        sim.close()


def probe_bindings(cases: Path, out: Path) -> None:
    from a100_plan import expand
    from rua_harness.benches.egl import pin

    pin("0")
    from rua_harness.benches.libero.profiles import resolve_profile
    from rua_harness.benches.libero.sim import LiberoSim

    from liverua.events import DynamicEventManager, DynamicEventSpec

    plan = json.loads(cases.read_text())
    smoke, blocks = expand(plan)
    pairs = sorted({(ep.task, ep.seed) for ep in smoke}
                   | {(ep.task, ep.seed) for block in blocks for ep in block})
    results = []
    for task, seed in pairs:
        spec = plan["task_bindings"][task]
        redirect = spec["redirect"]
        sim = LiberoSim(task, **resolve_profile("libero", task, seed))
        try:
            sim.reset(seed)
            manager = DynamicEventManager(sim, DynamicEventSpec(
                mode="moving_target", target_obj=spec["injection_target"],
                alt_obj=redirect["object"], alt_dst=redirect["destination"],
            ))
            check = manager.check_goal_switch()
            if manager.target_name != spec["injection_target"] or manager.target_world_pos() is None:
                raise ValueError(f"{task}/{seed}: failed to resolve moving object")
            if check.get("error") or check["goal_switch_success"]:
                raise ValueError(f"{task}/{seed}: goal switch invalid or already satisfied")
            results.append({"task": task, "seed": seed, "target": manager.target_name, "redirect": check})
        finally:
            sim.close()
    out.write_text(json.dumps({"checks": results}, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    if len(sys.argv) == 4 and sys.argv[1] == "--paired":
        probe_bindings(Path(sys.argv[2]), Path(sys.argv[3]))
    elif len(sys.argv) == 3:
        probe_perception(Path(sys.argv[1]), sys.argv[2])
    else:
        main(Path(sys.argv[1]))
