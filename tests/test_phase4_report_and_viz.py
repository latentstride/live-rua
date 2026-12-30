"""CPU regressions for the Phase 4 report, PDF/PNG and synchronized GIF."""

from __future__ import annotations

import csv
import json
import os
import shutil
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from phase2_scene import TableScene
from PIL import Image
from test_phase1_scorer import episode as raw_episode
from test_phase1_scorer import motion, row

from liverua.eval import gif_render, plots, release, report, scorer
from liverua.eval.tabletop import GRIP_TOL_M, TARGET, controller, pose, synthetic_latency_samples
from liverua.tracking import DriftDetector, RGBDTracker, RobotTelemetry
from liverua.tracking.servo import ServoSnapshot
from liverua.tracking.velocity import VelocityEstimator


def score(variant="clean_fixed", seed=0, *, speed=.045, scenario="moving_target", hit=False, success=False,
          false_ticks=0, ticks=20, positive=True, false_stop=False, **extra):
    return {
        "episode": f"{variant}-{scenario}-{speed}-{seed}", "evaluation_variant": variant, "task": "tabletop",
        "seed": seed, "scenario": scenario, "speed_m_s": speed, "cohort": "heldout", "perception_backend": "fixture",
        "first_event_hit": hit, "gt_events": int(positive), "task_success": success, "false_stop_ticks": false_ticks,
        "clean_ticks": ticks, "false_stop_episode": false_stop, "clean_episode": not positive, **extra,
    }


def test_paired_bootstrap_resamples_whole_task_seed_blocks():
    base = [score(seed=seed, speed=speed, success=bool(seed)) for seed in (0, 1) for speed in (.045, .08)]
    candidate = [dict(ep, task_success=not ep["task_success"]) for ep in base]
    result = report.bootstrap_rates([base, candidate], draws=400)
    assert result == report.bootstrap_rates([base, candidate], draws=400)
    assert result["blocks"] == 2
    # Each seed owns two speed rows, so two independent draws can land in
    # either block together and produce the full [-1, +1] delta range.
    assert result["deltas"][1]["task_sr"] == {"delta": 0, "ci95": [-1., 1.], "bootstrap_valid_draws": 400}
    assert result["arms"][0]["task_sr"]["denominator"] == 4
    with pytest.raises(ValueError, match="aligned"):
        report.bootstrap_rates([base, candidate[::-1]])
    with pytest.raises(ValueError, match="at least"):
        report.bootstrap_rates([base], draws=0)


def test_bootstrap_empty_denominators_and_continuous_samples():
    common = dict(positive=False, ticks=0, intervention_delay_s=None, pregrasp_tcp_xy_m=[.01, .03])
    base = [score(**common)]
    candidate = [score(**{**common, "pregrasp_tcp_xy_m": [.02, .06]})]
    result = report.bootstrap_rates([base, candidate], draws=20)
    assert result["deltas"][1]["first_event_recall"] == {"delta": None, "ci95": None, "bootstrap_valid_draws": 0}
    assert result["deltas"][1]["clean_tick_fpr"]["ci95"] is None
    assert result["deltas"][1]["task_sr"]["ci95"] == [0., 0.]
    assert report.bootstrap_rates([[], []], draws=20)["blocks"] == 0
    deltas = report.paired_quantiles(base, candidate, 20)
    assert deltas["pregrasp_tcp_xy_m_p90"]["delta"] == pytest.approx(.028)
    assert deltas["pregrasp_tcp_xy_m_p90"]["ci95"] == pytest.approx([.028, .028])
    assert deltas["intervention_delay_s_p50"]["bootstrap_valid_draws"] == 0


@pytest.mark.parametrize(("b", "c", "p"), [(0, 0, 1.), (1, 0, 1.), (5, 0, .0625), (1, 6, .125), (4, 4, 1.)])
def test_exact_mcnemar(b, c, p):
    assert report.exact_mcnemar(b, c) == p
    assert report.exact_mcnemar(c, b) == p


def test_holm_step_down_preserves_order_and_monotonicity():
    assert report.holm_bonferroni([.04, .01, .03, .9]) == pytest.approx([.09, .04, .09, .9])
    assert report.holm_bonferroni([.02, .02, 1., 0.]) == pytest.approx([.06, .06, 1., 0.])
    assert report.holm_bonferroni([]) == []
    with pytest.raises(ValueError):
        report.holm_bonferroni([float("nan")])
    with pytest.raises(ValueError):
        report.exact_mcnemar(-1, 0)


def test_report_joint_eligibility_and_missing_variants(tmp_path):
    episodes = [score(seed=i) for i in range(6)] + [score("phase3_full", seed=i, hit=True, success=True) for i in range(5)]
    episodes.append(score("phase3_full", seed=5, positive=False, false_stop=True))
    episodes += [score(variant, scenario="static", speed=None, positive=False,
                       false_stop=variant == "phase3_full") for variant in ("clean_fixed", "phase3_full")]
    data = report.build_report(episodes, source="synthetic", draws=256)
    result = next(r for r in data["comparisons"] if r["scope"] == "condition" and r["scenario"] == "moving_target")
    assert result["pairs"] == 6
    assert result["mcnemar"]["first_event_recall"]["eligible_pairs"] == 5
    assert result["mcnemar"]["first_event_recall"]["p_value"] == .0625
    assert result["mcnemar"]["clean_episode_fpr"]["p_value"] is None
    assert result["mcnemar"]["task_sr"]["p_value"] == .0625
    assert result["mcnemar"]["task_sr"]["holm_p_value"] == .25
    assert data["holm"]["tests"] == 4
    assert all(row["mcnemar"]["task_sr"]["p_value"] is None for row in data["comparisons"] if row["scope"] == "overall")
    overall = [row for row in data["groups"] if row["scope"] == "overall"]
    assert [row["variant"] for row in overall] == list(report.VARIANTS)
    assert overall[-1]["task_sr"] == {"denominator": 0, "numerator": 0, "value": None}
    report.write_report(data, tmp_path)
    assert json.loads((tmp_path / "summary.json").read_text()) == data
    with (tmp_path / "comparison.csv").open(newline="") as stream:
        csv_rows = list(csv.DictReader(stream))
    assert any(row["first_event_recall_p_value"] == "0.0625" for row in csv_rows)
    assert r"phase3\_full" in (tmp_path / "comparison.tex").read_text()
    assert "Synthetic benchmark" in (tmp_path / "comparison.md").read_text()
    assert "Exact p" in (tmp_path / "comparison.md").read_text()
    assert "0.0625" in (tmp_path / "comparison.tex").read_text()
    with pytest.raises(ValueError, match="duplicate"):
        report.build_report(episodes + episodes[:1], source="synthetic")


def test_manifest_raw_records_billing_gate_and_preclose(tmp_path):
    root = tmp_path / "run"
    preclose = [{"sim_step": step, "reference_xyz": [.15, .15, 0], "tcp_xyz": [.15 + error, .15, 0]}
                for step, error in ((17, .5), (18, .01), (19, .02), (20, .3))]
    arm = raw_episode(root / "episodes" / "gate2-baseline", samples=[
        motion(17, .04), row("grasp", 25, close_step=20, primitive_id=1, preclose_samples=preclose),
    ])
    trace = scorer.read_jsonl(arm / "rt_trace.jsonl")
    trace[0].update(cohort="heldout", evaluation_variant="clean_fixed")
    (arm / "rt_trace.jsonl").write_text("\n".join(json.dumps(event) for event in trace))
    (arm / "events.jsonl").write_text(
        '{"kind":"request","status":200,"seconds":9}\n'
        '{"kind":"preempted"}\n'
        '{"kind":"request","status":200,"seconds":1.2,"finish_reason":"length"}\n'
        '{"kind":"request","status":200,"seconds":2.03}\n')
    (root / "manifest.json").write_text(json.dumps({
        "config": {"gpu_preset": "a100_40g", "a100_plan": {"gate2": {}}},
        "episodes": {"gate2-baseline": {"state": "complete", "spec": {"cohort": "heldout"}, "gpu": {"device_mib": 33001}},
                     "incomplete": {"state": "failed", "spec": {"cohort": "heldout"}}},
    }))
    (root / "cu-ledger.json").write_text(json.dumps({"leases": [
        {"gate": 1, "estimated_cu": 4.25, "reserved_cu": 6}, {"gate": 2, "reserved_cu": 22},
    ]}))
    (root / "gate2-score.json").write_text(json.dumps({"episodes": [scorer.score_episode(arm)]}))
    episodes, billing, directories, profile = report.load_report_inputs(root)
    assert profile == "gate2" and directories == [arm] and len(episodes) == 1
    assert episodes[0]["planner_replan_s"] == 2.03
    assert episodes[0]["pregrasp_tcp_xy_m"] == pytest.approx([.01, .02])
    assert episodes[0]["peak_vram_mib"] == 33001
    assert billing["gates"]["gate1"]["estimated_cu"] == 4.25
    assert billing["gates"]["gate2"]["open_reserved_cu"] == 22
    assert report.pregrasp_samples({"pregrasp_tcp_xy_m": [], "fast_loop": {"pregrasp_tcp_xy_m": [.2]}}) == []


def make_hardware_fixture(root):
    root.mkdir(parents=True)
    with (root / "memory_peaks.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["attempt", "phase", "role", "pid", "peak_mib"])
        writer.writerows([["fixture", "startup", "device_total", "", 100],
                          ["fixture", "serve", "device_total", "", 200],
                          ["fixture", "serve", "planner", 2, 180]])
    (root / "phase1b_measurements.json").write_text(json.dumps({
        "attempts": [{"name": "fixture", "planner_probe": {"latency_ms": 1020}},
                     {"name": "monitor-fixture", "monitor_latency": {"p50_ms": 100, "p90_ms": 150, "samples": 3}}],
        "episodes": [],
    }))
    return root


def _check_figure(files):
    png, pdf = files
    with Image.open(png) as image:
        assert image.format == "PNG"
        assert image.width >= 2100
        assert image.info["dpi"] == pytest.approx((300, 300), abs=.1)
        image.verify()
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF-") and data.rstrip().endswith(b"%%EOF")
    assert b"/Subtype /Type0" in data
    assert b"/Subtype /Image" not in data


def test_all_three_figures(tmp_path):
    rows = [
        score(variant, seed, scenario=scenario, speed=speed, positive=speed is not None,
              success=i >= 1 or seed == 1, hit=speed is not None and (i == 2 or seed == 1))
        for scenario, speed in (("moving_target", .045), ("moving_target", .08),
                                ("static", None), ("human_distractor", None))
        for i, variant in enumerate(plots.CORE) for seed in range(3)
    ]
    _check_figure(plots.fig_slow_drift_overview(rows, tmp_path, source="synthetic", draws=50))
    _check_figure(plots.fig_latency_ablation(synthetic_latency_samples(), tmp_path, source="synthetic"))
    real = os.environ.get("LIVERUA_PHASE1B_PROFILE")
    profile = Path(real) if real else make_hardware_fixture(tmp_path / "hardware")
    source = "measured" if real else "synthetic"
    _check_figure(plots.fig_vram_latency_profile(profile, tmp_path, source=source))
    memory, latency, is_l4 = plots._hardware_inputs(profile)
    if real:
        assert is_l4 and len(memory) == 12 and len(latency) == 4
    else:
        assert memory["fixture"]["device_total"] == 200
        assert latency[0][1:3] == (1020, None)


def test_measured_latency_bins_and_explicit_provenance(tmp_path):
    rows = [score("phase3_full", planner_replan_s=1.1, pregrasp_tcp_xy_m=[.012, .014]),
            score("phase2_detect", planner_replan_s=2.2, pregrasp_tcp_xy_m=[.04])]
    _check_figure(plots.fig_latency_ablation(rows, tmp_path, source="measured"))
    with pytest.raises(ValueError, match="separate"):
        plots.fig_latency_ablation([*rows, dict(rows[0], planner_delay_s=2)], tmp_path, source="measured")
    bundle = tmp_path / "latency.json"
    bundle.write_text(json.dumps({"data_source": "measured", "episodes": rows}))
    with pytest.raises(ValueError, match="disagree"):
        plots.latency_input(bundle, False, "synthetic")


def make_preview_pair(root):
    """Ray-cast synchronized frames and record CPU-derived tracking/servo overlays."""
    for variant in gif_render.VARIANTS:
        candidate = variant == "phase3_full"
        folder = root / variant
        (folder / "frames").mkdir(parents=True)
        scene = TableScene(size=192, seed=17, noise=False)
        tracker, detector, estimator = RGBDTracker(), DriftDetector(), VelocityEstimator()
        entries = [row("episode_start", 0, schema_version=1, task="synthetic_tabletop", seed=17,
                       control_dt_s=.05, event_mode="moving_target", speed_m_s=.08, evaluation_variant=variant)]
        arm_x = -.22
        new_plan = None
        servo = None
        engaged = False
        preempted = False
        success = False
        held_x = None
        end = 38 if candidate else 46
        for step in range(end + 1):
            elapsed = .05 * step
            x = held_x if held_x is not None else -.14 + .08 * elapsed
            frame = scene.frame(elapsed, xy=(x, 0), arm_x=None, roi=step == 0, target=TARGET)
            if candidate and step <= 30:
                observation = tracker.update(frame)
                tick = detector.update(observation, frame.robot)
                entries.append(row("tracker_tick", step, image_box_xyxy=observation.image_box_xyxy,
                                   displacement_m=tick.displacement_m, occluded=observation.occluded))
                fit = estimator.update(tracker.position_window, elapsed)
                if tick.event and not preempted:
                    entries.append(row("preempt", step))
                    preempted = True
                if step == 26 and observation.fresh:
                    new_plan = pose(observation.p_world[0] + .43, -.12)
                    servo = controller("full", new_plan)
                if servo is not None and observation.fresh:
                    snap = ServoSnapshot(0, step, replace(observation, p_world=(observation.p_world[0] + .43,
                                                                               -.12, .08)), fit)
                    decision = servo.step(new_plan, new_plan, new_plan, now_s=elapsed, reach_close_s=.18,
                                          snapshot=snap, robot=RobotTelemetry())
                    engaged = (engaged or decision.engaged) and decision.fallback is None
                    arm_x = float(decision.pose[0, 3] - .43)
                if fit.valid:
                    entries.append(row("servo_tick", step, active=engaged, velocity_xyz=fit.v_hat,
                                       estimate_xyz=observation.p_world))
            if not candidate or new_plan is None:
                arm_x = min(-.14, -.28 + elapsed * .085)
            if step == 30:
                success = abs(x - arm_x) <= GRIP_TOL_M
                held_x = x if success else None
                entries.append(row("grasp", step))
            if step % 2 == 0 or step == end:
                frame = scene.frame(elapsed, xy=(x, 0), arm_x=arm_x)
                Image.fromarray(frame.rgb).save(folder / "frames" / f"{step:04}.png")
                cal = frame.calibration
                entries.append(row("demo_camera", step, intrinsics=[cal.fx, cal.fy, cal.cx, cal.cy],
                                   world_from_camera=cal.world_from_camera.tolist()))
        entries.append(row("episode_end", end))
        (folder / "telemetry.json").write_text(json.dumps({"schema_version": 1, "data_source": "synthetic",
                                                          "success": success, "trace": entries}))
    return tuple(root / variant for variant in gif_render.VARIANTS)


@pytest.fixture(scope="module")
def preview_pair(tmp_path_factory):
    return make_preview_pair(tmp_path_factory.mktemp("preview_pair"))


def test_gif_pair_and_validation(tmp_path, preview_pair):
    left, right = [gif_render.load_clip(path, source="synthetic") for path in preview_pair]
    assert not left.success and right.success
    assert any(tick["image_box_xyxy"] for tick in right.tracks.values())
    assert right.preempts and any(row["active"] for row in right.servo.values())
    assert right.cameras and any(row.get("velocity_xyz") for row in right.servo.values())
    filename = gif_render.render_pair(left, right, tmp_path / "preview.gif", source="synthetic",
                                     fps=8, width=240, max_frames=12)
    assert filename.read_bytes().startswith(b"GIF89a") and filename.stat().st_size < 6_000_000
    with Image.open(filename) as image:
        assert 4 < image.n_frames <= 12
        assert image.width > 480
        image.seek(image.n_frames - 1)
        assert image.info["duration"] == 1400
    with pytest.raises(ValueError, match="must agree"):
        gif_render.render_pair(left, replace(right, seed=23), filename, source="synthetic")
    with pytest.raises(ValueError, match="budget|byte limit"):
        gif_render.render_pair(left, right, filename, source="synthetic", max_bytes=1)
    with pytest.raises(ValueError, match="source"):
        gif_render.load_clip(preview_pair[0], source="measured")


def test_single_command_bundle(tmp_path, preview_pair):
    source = tmp_path / "score-bundle"
    source.mkdir()
    rows = [score(variant, seed, hit=variant == "phase3_full", success=variant == "phase3_full")
            for variant in plots.CORE for seed in range(2)]
    (source / "score.json").write_text(json.dumps({"episodes": rows}))
    hardware = make_hardware_fixture(tmp_path / "l4-profile")
    out = tmp_path / "bundle"
    command = [sys.executable, "-m", "liverua.eval.pipeline", str(source), "--phase1b", str(hardware),
               "--source", "synthetic", "--hardware-source", "synthetic", "--synthetic-latency",
               "--draws", "100", "--demo", *map(str, preview_pair), "--out", str(out)]
    subprocess.run(command, check=True, capture_output=True, text=True)
    data = json.loads((out / "summary.json").read_text())
    assert data["demo"]["files"] == ["demo_pair.gif"]
    assert set(data["figures"]) == {"fig_slow_drift_overview", "fig_latency_ablation", "fig_vram_latency_profile"}
    assert len(list(out.glob("*.png"))) == len(list(out.glob("*.pdf"))) == 3
    assert (out / "highlights.md").is_file() and (out / "demo_pair.gif").is_file()
    replay = subprocess.run(command, capture_output=True, text=True)
    assert replay.returncode != 0 and "choose a new --out" in replay.stderr


def test_native_demo_autodiscovery(tmp_path, preview_pair):
    archives = []
    for source in preview_pair:
        archive = tmp_path / source.name
        archive.mkdir()
        shutil.copytree(source / "frames", archive / "demo-rgb")
        telemetry = json.loads((source / "telemetry.json").read_text())
        (archive / "rt_trace.jsonl").write_text("\n".join(json.dumps(row) for row in telemetry["trace"]))
        (archive / "result.json").write_text(json.dumps({"verdict": {"success": telemetry["success"]}}))
        archives.append(archive)
    with pytest.raises(ValueError, match="counterpart"):
        gif_render.find_demo_pairs(archives[:1])
    (left, right), = gif_render.find_demo_pairs(archives[::-1])
    assert (left.variant, right.variant) == gif_render.VARIANTS
    assert left.end > right.end and not left.success and right.success


def test_release_demo_uses_archived_rgb_and_native_verdict(tmp_path, preview_pair):
    case = "heldout-tabletop-s0-moving-0.08"
    (tmp_path / "demos.json").write_text(json.dumps({"paired_cases": [{"case": case, "frames_per_arm": 2}]}))
    episodes = []
    for fixture in preview_pair:
        name = f"{case}-{fixture.name}"
        episode = tmp_path / "episodes" / name
        episode.mkdir(parents=True)
        episodes.append(episode)
        archive = tmp_path / "demo_frames" / case / fixture.name
        (archive / "rgb").mkdir(parents=True)
        images = sorted((fixture / "frames").glob("*.png"))[:2]
        for image in images:
            shutil.copyfile(image, archive / "rgb" / image.name)
        telemetry = json.loads((fixture / "telemetry.json").read_text())
        (episode / "rt_trace.jsonl").write_text("\n".join(json.dumps(row) for row in telemetry["trace"]))
        (episode / "result.json").write_text(json.dumps({"verdict": {"success": telemetry["success"]}}))
        metadata = archive / "telemetry.json"
        metadata.write_text(json.dumps({"episode": name, "frames": [image.name for image in images],
                                        "events": telemetry["trace"]}))
    (left, right), = gif_render.archived_demo_pairs(tmp_path, episodes)
    assert not left.success and right.success and len(right.frames) == 2
    changed = json.loads(metadata.read_text())
    changed["events"] = changed["events"][:-1]
    metadata.write_text(json.dumps(changed))
    with pytest.raises(ValueError, match="differs from the native trace"):
        gif_render.archived_demo_pairs(tmp_path, episodes)


def test_release_validates_score_without_platform_norm_rounding(tmp_path):
    expected = score(pregrasp_tcp_xy_m=[0.0822539674667414])
    (tmp_path / "gate2-score.json").write_text(json.dumps({"episodes": [expected]}))
    observed = {**expected, "pregrasp_tcp_xy_m": [0.08225396746674142]}
    release._validate_score(tmp_path, "gate2", [observed])
    with pytest.raises(ValueError, match="task_success"):
        release._validate_score(tmp_path, "gate2", [dict(observed, task_success=True)])
