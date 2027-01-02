"""Render a synchronized clean_fixed / phase3_full RGB demo with Pillow."""

from __future__ import annotations

import argparse
import math
from bisect import bisect_right
from dataclasses import dataclass
from io import BytesIO
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont, ImageOps

from liverua.eval.report import read_json
from liverua.eval.scorer import range_trace, read_jsonl
from liverua.tracking import Calibration
from liverua.tracking.drift_detector import DriftConfig
from liverua.tracking.geometry import project

SOURCES = {"synthetic": "Synthetic Preview", "measured": "Measured Rollout"}
VARIANTS = ("clean_fixed", "phase3_full")
TRIGGER_M = DriftConfig().enter_m
COLORS = {"ink": "#EFF5FA", "muted": "#B5C5D3", "track": "#64E6C2", "preempt": "#FFC467",
          "success": "#77E1AE", "fail": "#FF938E", "paper": "#111923", "bar": "#334253"}


@dataclass
class Clip:
    task: str
    seed: int
    scenario: str
    speed_m_s: float | None
    variant: str
    cohort: str
    perception_backend: str
    dt: float
    start: int
    end: int
    success: bool
    frames: dict[int, Path]
    tracks: dict[int, dict]
    servo: dict[int, dict]
    cameras: dict[int, Calibration]
    preempts: dict[int, bool]


def _frames(directory: Path) -> dict[int, Path]:
    frames = {}
    for path in directory.iterdir():
        if path.suffix.lower() in (".png", ".jpg", ".jpeg") and path.stem.isdecimal():
            step = int(path.stem)
            if step in frames:
                raise ValueError(f"duplicate RGB image for simulation step {step}")
            frames[step] = path
    if len(frames) < 2:
        raise ValueError("each side needs at least two integer-step RGB frames")
    return frames


def load_clip(directory: Path, *, source: str, archive: Path | None = None) -> Clip:
    custom = directory / "telemetry.json"
    native = not custom.is_file()
    if not native:
        payload = read_json(custom)
        if payload["data_source"] != source or payload["schema_version"] != 1:
            raise ValueError("telemetry source or schema does not match the requested demo")
        rows = payload["trace"]
        success = payload["success"]
        directory = directory / "frames"
    else:
        if source != "measured":
            raise ValueError("synthetic clips require an explicitly labeled telemetry.json")
        rows = read_jsonl(directory / "rt_trace.jsonl")
        result = read_json(directory / "result.json")
        if result.get("end") in ("error", "gateway_error") or result["verdict"].get("failure"):
            raise ValueError("demo episode has an infrastructure failure")
        success = result["verdict"]["success"]
        directory = directory / "demo-rgb"
    if archive is not None:
        if not native:
            raise ValueError("archived RGB requires a native episode verdict")
        directory = archive / "rgb"
    start, end = range_trace(rows)
    dt = start["control_dt_s"]
    scenario = start["event_mode"]
    if native and scenario == "human_bargein" and start.get("initial_goal_switch") is not None:
        scenario = "goal_switch"
        success = bool(end["goal_switch"]["goal_switch_success"] and any(
            row["kind"] == "ground_truth" and row.get("event_type") == "human_bargein" and row.get("actionable")
            for row in rows))
    images = _frames(directory)
    if (type(success) is not bool or not math.isfinite(dt) or dt <= 0
            or min(images) < start["sim_step"] or max(images) > end["sim_step"]):
        raise ValueError("demo frames or verdict do not agree with evaluation telemetry")
    tracks, servos, cameras, stops = {}, {}, {}, {}
    engaged_primitive = None
    for row in rows:
        step, kind = row["sim_step"], row["kind"]
        if kind == "tracker_tick":
            tracks[step] = row
        elif kind == "servo_tick":
            servos[step] = {**row, "active": row.get("active", engaged_primitive == row.get("primitive_id")
                                                   and engaged_primitive is not None)}
        elif kind == "servo_engage":
            engaged_primitive = row.get("primitive_id")
            if step in servos:
                servos[step]["active"] = True
        elif kind in ("terminal_approach", "servo_fallback", "grasp", "preempt"):
            engaged_primitive = None
            if step in servos:
                servos[step]["active"] = False
            if kind == "preempt":
                stops[step] = True
        elif kind == "demo_camera":
            cameras[step] = Calibration(*row["intrinsics"], row["world_from_camera"])
    return Clip(start["task"], start["seed"], scenario, start.get("speed_m_s"), start["evaluation_variant"],
                start.get("cohort", ""), start.get("perception_backend", ""), dt,
                start["sim_step"], end["sim_step"], success,
                images, tracks, servos, cameras, stops)


def _prior(index, keys, step):
    pos = bisect_right(keys, step) - 1
    if pos >= 0:
        stamp = keys[pos]
        return stamp, index[stamp]
    return None, None


def _font(size):
    try:
        return ImageFont.load_default(size=max(9, round(size)))
    except TypeError:
        return ImageFont.load_default()


def _badge(draw, xy, label, color, font):
    x, y = xy
    width = draw.textlength(label, font=font) + 15
    height = draw.textbbox((0, 0), label, font=font)[3]
    draw.rounded_rectangle((x, y, x + width, y + height + 8), radius=5, fill=color)
    draw.text((x + 7, y + 4), label, font=font, fill=COLORS["paper"])
    return width


def _arrow(draw, start, end, color):
    angle = math.atan2(end[1] - start[1], end[0] - start[0])
    if math.dist(start, end) < 2:
        return
    draw.line((*start, *end), fill=color, width=3)
    draw.polygon([end, *[(end[0] - 8 * math.cos(angle + offset), end[1] - 8 * math.sin(angle + offset))
                         for offset in (-.48, .48)]], fill=color)


def _vector(row, calibration):
    if row is None:
        return None
    if row.get("velocity_arrow_xyxy") is not None:
        return row["velocity_arrow_xyxy"]
    position, velocity = row.get("estimate_xyz"), row.get("velocity_xyz")
    if calibration is None or position is None or velocity is None:
        return None
    end = [p + .65 * v for p, v in zip(position, velocity)]
    uv, depths = project(calibration, [position, end])
    if min(depths) > 0:
        return uv.reshape(-1).tolist()
    return None


class _Panel:
    def __init__(self, clip, width, height):
        self.clip = clip
        self.width = width
        self.height = height
        self.keys = [sorted(index) for index in (clip.frames, clip.tracks, clip.servo, clip.cameras, clip.preempts)]
        self.last_image = None
        self.last_path = None

    def _rgb(self, path):
        if path != self.last_path:
            with Image.open(path) as image:
                scaled = ImageOps.contain(image.convert("RGB"), (self.width, self.height),
                                           method=Image.Resampling.BILINEAR)
                self.last_image = scaled, image.size
            self.last_path = path
        return self.last_image

    def draw(self, canvas, x, y, elapsed, final, font):
        clip = self.clip
        step = min(clip.end, clip.start + math.floor(elapsed / clip.dt + 1e-8))
        image_step, path = _prior(clip.frames, self.keys[0], step)
        if path is None:
            image_step = self.keys[0][0]
            path = clip.frames[image_step]
        image, (w0, h0) = self._rgb(path)
        anchor = (x + (self.width - image.width) // 2, y + (self.height - image.height) // 2)
        view = image.copy()
        draw = ImageDraw.Draw(view)
        track_step, track = _prior(clip.tracks, self.keys[1], image_step)
        servo_step, servo = _prior(clip.servo, self.keys[2], image_step)
        _, camera = _prior(clip.cameras, self.keys[3], image_step)
        preempt_step, _ = _prior(clip.preempts, self.keys[4], step)
        fresh_track = track and (image_step - track_step) * clip.dt <= .28 and not track.get("occluded")
        fresh_servo = servo and (image_step - servo_step) * clip.dt <= .22
        if fresh_track and (box := track.get("image_box_xyxy")) is not None:
            coords = [value * scale for value, scale in zip(box, (image.width / w0, image.height / h0) * 2)]
            draw.rectangle(coords, outline=COLORS["track"], width=2)
        if fresh_servo and (vector := _vector(servo, camera)) is not None:
            u0, v0, u1, v1 = [value * scale for value, scale in
                              zip(vector, (image.width / w0, image.height / h0) * 2)]
            _arrow(draw, (u0, v0), (u1, v1), COLORS["track"])
            draw.text((u1 + 4, v1 - 10), "v-hat", font=font, fill=COLORS["track"], stroke_width=1,
                      stroke_fill=COLORS["paper"])
        active_badge = 8
        if preempt_step is not None and (step - preempt_step) * clip.dt <= .65 and step < clip.end and not final:
            active_badge += _badge(draw, (8, 8), "PREEMPT", COLORS["preempt"], font) + 5
        if fresh_servo and servo["active"] and step < clip.end and not final:
            _badge(draw, (active_badge, 8), "FAST-LOOP SERVO", COLORS["track"], font)
        canvas.paste(view, anchor)
        draw = ImageDraw.Draw(canvas)
        displacement = track.get("displacement_m") if fresh_track else None
        threshold = TRIGGER_M
        bar_y = y + self.height + 26
        label = f"Net drift  {displacement * 1000:.0f} / {threshold * 1000:.0f} mm" if displacement is not None else "Net drift  unavailable"
        draw.text((x, bar_y - 19), label, font=font, fill=COLORS["muted"])
        bar_end = x + self.width
        draw.rounded_rectangle((x, bar_y, bar_end, bar_y + 6), radius=3, fill=COLORS["bar"])
        if displacement is not None:
            limit = self.width * min(max(displacement / (2 * threshold), 0), 1)
            if limit:
                draw.rounded_rectangle((x, bar_y, x + limit, bar_y + 6), radius=3, fill=COLORS["track"])
            middle = x + self.width / 2
            draw.line((middle, bar_y - 3, middle, bar_y + 9), fill=COLORS["preempt"], width=2)
        if final or step >= clip.end:
            result = "SUCCESS" if clip.success else "FAIL"
            _badge(draw, (x, bar_y + 14), result, COLORS[result.lower()], font)


def _identity(clip):
    return clip.task, clip.seed, clip.scenario, clip.speed_m_s, clip.cohort, clip.perception_backend, clip.dt


def render_pair(left: Clip, right: Clip, output: Path, *, source: str, fps: int = 8, width: int = 360,
                max_frames: int = 140, max_bytes: int = 6_000_000) -> Path:
    """Align on elapsed simulation time, hold the shorter side and preserve both verdicts."""
    if source not in SOURCES or left.variant not in ("clean_fixed", "phase2_detect") or right.variant != "phase3_full":
        raise ValueError("expected a baseline on the left and phase3_full on the right")
    if _identity(left) != _identity(right):
        raise ValueError("paired demo task, seed, condition and control period must agree")
    if not 1 <= fps <= 20 or not 160 <= width <= 640 or max_frames < 3 or max_bytes < 1:
        raise ValueError("invalid GIF frame rate, panel width, frame limit or byte budget")
    elapsed = max((clip.end - clip.start) * clip.dt for clip in (left, right))
    if elapsed <= 0:
        raise ValueError("demo episode must span positive simulation time")
    frame_count = max(2, min(math.ceil(elapsed * fps), max_frames - 1))
    # The clip is resampled across the full simulation duration so early and
    # late events and shorter-run verdicts survive a frame-budget reduction.
    for panel_width, count, palette in ((width, frame_count, 128), (max(160, width * 4 // 5), frame_count, 96),
                                        (max(160, width * 2 // 3), max(2, frame_count // 2), 64)):
        result = _encode(left, right, source, elapsed, panel_width, count, palette)
        if len(result) <= max_bytes:
            output.parent.mkdir(parents=True, exist_ok=True)
            output.write_bytes(result)
            return output
    raise ValueError(f"GIF exceeds the {max_bytes:,}-byte limit after reducing size and frame count")


def _encode(left, right, source, elapsed, width, count, palette):
    height = round(width * .86)
    margin, gutter = 14, 14
    top = 69
    full_width = 2 * width + gutter + 2 * margin
    panels = [_Panel(clip, width, height) for clip in (left, right)]
    font, title_font = _font(width * .043), _font(width * .054)
    frames = []
    for index in range(count + 1):
        t = index * elapsed / count
        canvas = Image.new("RGB", (full_width, top + height + 73), COLORS["paper"])
        draw = ImageDraw.Draw(canvas)
        draw.text((margin, 9), SOURCES[source], font=title_font, fill=COLORS["ink"])
        draw.text((full_width - margin, 12), f"Frame {index + 1:03d}  ·  {t:05.2f} s",
                  anchor="ra", font=font, fill=COLORS["muted"])
        speed = f" · {left.speed_m_s:g} m/s" if left.speed_m_s is not None else ""
        draw.text((margin, 33), f"{left.task} / seed {left.seed} · {left.scenario.replace('_', ' ')}{speed}",
                  font=font, fill=COLORS["muted"])
        for i, panel in enumerate(panels):
            x = margin + i * (width + gutter)
            baseline_label = "Phase 2 detect  |  tracker" if left.variant == "phase2_detect" else "Clean fixed  |  baseline"
            label = (baseline_label, "Phase 3 full  |  tracker + servo config")[i]
            draw.text((x, top - 14), label, font=font, fill=COLORS["ink"])
            panel.draw(canvas, x, top + 5, t, index == count, font)
        frames.append(canvas.quantize(colors=palette, method=Image.Quantize.FASTOCTREE, dither=Image.Dither.NONE))
    target_ms = round(elapsed * 100)
    step_ms = max(2, target_ms // count)
    delays = [10 * (step_ms + int(i < target_ms - step_ms * count)) for i in range(count)]
    # GIF delays are limited to a 16-bit count of hundredths of a second.
    durations = [min(655350, value) for value in delays]
    out = BytesIO()
    frames[0].save(out, format="GIF", save_all=True, append_images=frames[1:], loop=0,
                   duration=[*durations, 1400], optimize=True, disposal=2)
    return out.getvalue()


def find_demo_pairs(directories: list[Path]) -> list[tuple[Clip, Clip]]:
    grouped: dict[tuple, dict[str, Clip]] = {}
    for directory in directories:
        if not (directory / "demo-rgb").is_dir():
            continue
        clip = load_clip(directory, source="measured")
        if clip.variant not in VARIANTS:
            continue
        key = _identity(clip)
        bucket = grouped.setdefault(key, {})
        if clip.variant in bucket:
            raise ValueError("duplicate demo arm for one task, seed and scenario")
        bucket[clip.variant] = clip
    if any(set(arms) != set(VARIANTS) for arms in grouped.values()):
        raise ValueError("an archived demo arm is missing its synchronized counterpart")
    return [tuple(arms[variant] for variant in VARIANTS) for arms in grouped.values()]


def archived_demo_pairs(root: Path, directories: list[Path]) -> list[tuple[Clip, Clip]]:
    """Validate the final archive's RGB inventory against the completed episodes."""
    paired_cases = read_json(root / "demos.json")["paired_cases"]
    episodes = {path.name: path for path in directories}
    pairs = []
    cases = set()
    for entry in paired_cases:
        name = entry["case"]
        if Path(name).name != name or name in (".", "..") or name in cases:
            raise ValueError("invalid or duplicate archived demo case")
        cases.add(name)
        clips = []
        for variant in VARIANTS:
            archive = root / "demo_frames" / name / variant
            telemetry = read_json(archive / "telemetry.json")
            episode = episodes.get(telemetry["episode"])
            if episode is None or telemetry["episode"] != f"{name}-{variant}":
                raise ValueError("archived demo arm does not match a completed evaluation episode")
            if telemetry["events"] != read_jsonl(episode / "rt_trace.jsonl"):
                raise ValueError("archived demo telemetry differs from the native trace")
            clip = load_clip(episode, source="measured", archive=archive)
            names = [path.name for _, path in sorted(clip.frames.items())]
            if names != telemetry["frames"] or len(names) != entry["frames_per_arm"]:
                raise ValueError("archived demo frame inventory disagrees with its manifest")
            clips.append(clip)
        pairs.append((clips[0], clips[1]))
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--source", choices=SOURCES, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--fps", type=int, default=8)
    parser.add_argument("--width", type=int, default=360)
    parser.add_argument("--max-bytes", type=int, default=6_000_000)
    args = parser.parse_args()
    try:
        left, right = (load_clip(path, source=args.source) for path in (args.baseline, args.candidate))
        render_pair(left, right, args.out, source=args.source, fps=args.fps, width=args.width, max_bytes=args.max_bytes)
    except (OSError, KeyError, TypeError, ValueError) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
