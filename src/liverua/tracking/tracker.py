"""Sparse RGB-D target tracking from a visual ROI and synchronized robot telemetry."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from math import ceil, exp

import numpy as np

from .contracts import PositionSample, RGBDFrame, TrackObservation
from .features import gray, match_points, pyramid, select_points
from .geometry import (
    BackgroundMotion,
    backproject,
    estimate_background_motion,
    finger_depth_exclusion,
    gripper_exclusion,
    project,
    robust_depth,
)


@dataclass(frozen=True, slots=True)
class TrackerConfig:
    min_features: int = 4
    max_features: int = 18
    max_occlusion_s: float = 1.05
    history_s: float = 0.5
    tcp_padding_m: float = 0.045
    search_speed_m_s: float = 0.16
    max_search_px: int = 64
    depth_tolerance_m: float = 0.025
    centre_tolerance_m: float = 0.012
    continuous_history: bool = False

    def __post_init__(self):
        if not (3 <= self.min_features <= self.max_features and self.max_search_px >= 4):
            raise ValueError("invalid feature count or search radius")
        scales = (self.max_occlusion_s, self.history_s, self.tcp_padding_m, self.search_speed_m_s,
                  self.depth_tolerance_m, self.centre_tolerance_m)
        if not np.isfinite(scales).all() or min(scales) <= 0:
            raise ValueError("tracker scales must be finite and positive")


@dataclass(slots=True)
class _Anchor:
    images: list[np.ndarray]
    points: np.ndarray
    offsets: np.ndarray
    depth_m: float
    centre_world: np.ndarray | None
    last_uv: np.ndarray
    background: np.ndarray
    motion: BackgroundMotion | None = None


def _depth_near(frame: RGBDFrame, points: np.ndarray, excluded: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Sample disjoint neighbourhoods with a local median and invalid-depth rejection."""
    h, w = frame.depth_m.shape
    x, y = points.T
    dx, dy = np.tile((-1, 0, 1), 3), np.repeat((-1, 0, 1), 3)
    x, y = x[:, None] + dx, y[:, None] + dy
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    x, y = np.clip(x, 0, w - 1), np.clip(y, 0, h - 1)
    depth = frame.depth_m[y, x]
    good = inside & ~excluded[y, x] & np.isfinite(depth) & (depth > 0)
    ordered = np.sort(np.where(good, depth, np.inf), axis=1)
    count = good.sum(axis=1)
    median = ordered[np.arange(len(points)), np.maximum(0, (count - 1) // 2)]
    safe_median = np.where(count, median, 0)
    similar = good & (np.abs(np.where(good, depth, 0) - safe_median[:, None]) <= 0.008)
    return median, similar.sum(axis=1)


class RGBDTracker:
    """Track the same visual target until a new ROI is needed or supplied for another target."""

    def __init__(self, config: TrackerConfig = TrackerConfig()):
        self.config = config
        self._episode: str | None = None
        self._primitive = -1
        self._stamp = -1.0
        self._anchor: _Anchor | None = None
        self._latest: TrackObservation | None = None
        self._target: str | None = None
        self._track_id = 0
        self._history: deque[PositionSample] = deque(maxlen=128)

    @property
    def needs_reacquire(self) -> bool:
        return self._anchor is None

    @property
    def position_window(self) -> tuple[PositionSample, ...]:
        return tuple(self._history)

    def clear_position_window(self) -> None:
        self._history.clear()

    def clear_target(self) -> None:
        self._anchor = self._latest = None
        self._target = None
        self._history.clear()

    def _seed(self, frame: RGBDFrame, images: list[np.ndarray], excluded: np.ndarray) -> bool:
        roi = frame.roi
        if roi is None:
            return False
        h, w = frame.depth_m.shape
        x0, y0, x1, y1 = roi.xyxy
        x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
        if x1 - x0 < 7 or y1 - y0 < 7:
            return False
        eligible = np.zeros((h, w), dtype=bool)
        eligible[y0:y1, x0:x1] = True
        if roi.mask is not None:
            eligible &= roi.mask
        size = int(eligible.sum())
        eligible &= ~excluded
        if int(eligible.sum()) < 0.7 * size:
            return False
        y, x = np.nonzero(eligible)
        depths = frame.depth_m[y, x]
        good = robust_depth(depths)
        n_pixels = int(good.sum())
        if n_pixels < max(24, size // 2):
            return False
        eligible[y[~good], x[~good]] = False
        points = select_points(images[0], eligible, cell=8, limit=self.config.max_features)
        depths_at_points, counts = _depth_near(frame, points, ~eligible)
        keep = counts >= 4
        points, depths_at_points = points[keep], depths_at_points[keep]
        if len(points) < self.config.min_features:
            return False
        uv = np.column_stack((x[good], y[good]))
        centre_uv = np.median(uv, axis=0)
        centre_world = None
        offsets = points - centre_uv
        bg = np.empty((0, 2), dtype=int)
        if frame.calibration is not None:
            centre_world = np.median(backproject(frame.calibration, uv, depths[good]), axis=0)
            offsets = backproject(frame.calibration, points, depths_at_points) - centre_world
        else:
            background = ~excluded
            background[max(y0 - 8, 0):y1 + 8, max(x0 - 8, 0):x1 + 8] = False
            bg = select_points(images[0], background, cell=max(12, min(h, w) // 7), limit=28)
        self._anchor = _Anchor(images, points, offsets, float(np.median(depths[good])),
                               centre_world, centre_uv.copy(), bg)
        self._track_id += 1
        stabilized = centre_uv if centre_world is None else None
        self._visible(frame, centre_world, stabilized, n_pixels, len(points), 1.0, 0, (x0, y0, x1, y1))
        return True

    def _visible(self, frame, centre, stabilized_uv, pixels, features, confidence, bg_inliers, image_box):
        position = tuple(map(float, centre)) if centre is not None else None
        self._latest = TrackObservation(
            frame.episode_id, frame.primitive_id, frame.sim_time_s, self._target,
            position, float(confidence), pixels, features, False, 0.0, False,
            tuple(map(float, stabilized_uv)) if stabilized_uv is not None else None, bg_inliers, self._track_id, image_box,
        )
        if position is not None and not (frame.robot.holding or frame.robot.gripper_transition):
            self._history.append(PositionSample(frame.sim_time_s, position, float(confidence)))

    def _missing(self, frame: RGBDFrame) -> TrackObservation:
        age = None if self._latest is None else frame.sim_time_s - self._latest.sim_time_s
        if age is None or age > self.config.max_occlusion_s:
            self._anchor = None
            self._history.clear()
        confidence = 0.0 if self._anchor is None else self._latest.confidence * exp(-age / 0.35)
        return TrackObservation(
            frame.episode_id, frame.primitive_id, frame.sim_time_s, self._target,
            self._latest.p_world if self._anchor is not None else None, confidence,
            age_s=age, needs_reacquire=self._anchor is None, track_id=self._track_id,
        )

    def _track(self, frame: RGBDFrame, images: list[np.ndarray], excluded: np.ndarray) -> bool:
        anchor = self._anchor
        cal = frame.calibration
        dt = frame.sim_time_s - self._latest.sim_time_s
        bg_inliers = 0
        if cal is not None:
            predictions, expected_depth = project(cal, anchor.centre_world + anchor.offsets)
            positive = expected_depth[expected_depth > 0]
            if not positive.size:
                return False
            scale = max(cal.fx, cal.fy) / np.median(positive)
            radius = min(self.config.max_search_px, max(4, ceil(scale * dt * self.config.search_speed_m_s) + 2))
        else:
            radius = min(self.config.max_search_px, max(6, ceil(92 * dt)))
            bg = anchor.background
            expected_bg = bg if anchor.motion is None else anchor.motion.apply(bg)
            found_bg, consistent = match_points(anchor.images, images, bg, expected_bg, radius)
            motion = estimate_background_motion(bg[consistent], found_bg[consistent])
            if motion is None:
                return False
            anchor.motion = motion
            bg_inliers = anchor.motion.inliers
            predictions = anchor.motion.apply(anchor.last_uv + anchor.offsets)
            expected_depth = np.full(len(predictions), anchor.depth_m)
        points, consistent = match_points(anchor.images, images, anchor.points, predictions, radius)
        points, depth_expected, offsets = points[consistent], expected_depth[consistent], anchor.offsets[consistent]
        depths, counts = _depth_near(frame, points, excluded)
        depth_band = self.config.depth_tolerance_m + min(0.045, dt * self.config.search_speed_m_s / 2)
        good = (counts >= 4) & (np.abs(depths - depth_expected) <= depth_band)
        points, depths, counts, offsets = points[good], depths[good], counts[good], offsets[good]
        if len(points) < self.config.min_features:
            return False

        if cal is not None:
            centres = backproject(cal, points, depths) - offsets
            radius = self.config.centre_tolerance_m
        else:
            centres = anchor.motion.stabilize(points) - offsets
            radius = 3.0
        centre = np.median(centres, axis=0)
        residual = np.linalg.norm(centres - centre, axis=1)
        consistent = residual <= radius
        support = int(consistent.sum())
        if support < self.config.min_features or support * 2 < len(points):
            return False
        centre = np.median(centres[consistent], axis=0)
        confidence = min(1.0, support / max(self.config.min_features, len(anchor.points) / 2))
        confidence *= 1 - 0.35 * float(np.median(residual[consistent])) / radius
        if cal is not None:
            anchor.centre_world = centre
        else:
            anchor.last_uv = centre
        visible_points = points[consistent]
        low = np.floor(visible_points.min(axis=0))
        high = np.ceil(visible_points.max(axis=0)) + 1
        image_box = tuple(map(float, (*low, *high)))
        self._visible(frame, centre if cal is not None else None, centre if cal is None else None,
                      int(counts[consistent].sum()), support, confidence, bg_inliers, image_box)
        return True

    def update(self, frame: RGBDFrame) -> TrackObservation | None:
        """Process one new sample, returning None for repeated or out-of-order frames."""
        if frame.episode_id != self._episode:
            self.clear_target()
            self._episode, self._primitive, self._stamp = frame.episode_id, -1, -1.0
        if frame.sim_time_s <= self._stamp or frame.primitive_id < self._primitive:
            return None
        if ((frame.primitive_id != self._primitive and not self.config.continuous_history)
                or frame.robot.holding or frame.robot.gripper_transition):
            self._history.clear()
        self._primitive, self._stamp = frame.primitive_id, frame.sim_time_s
        while self._history and self._stamp - self._history[0].sim_time_s > self.config.history_s + 1e-9:
            self._history.popleft()
        if frame.roi is not None and frame.roi.target != self._target:
            self.clear_target()
            self._target = frame.roi.target
        if self._anchor is not None and (
            self._anchor.images[0].shape != frame.depth_m.shape
            or (self._anchor.centre_world is None) != (frame.calibration is None)
            or frame.sim_time_s - self._latest.sim_time_s > self.config.max_occlusion_s
        ):
            self._anchor = None
            self._history.clear()
        if self._anchor is None and frame.roi is None:
            return self._missing(frame)
        if frame.calibration is not None and frame.robot.tcp_xyz is not None and frame.robot.tool_axes is not None:
            excluded = finger_depth_exclusion(frame.depth_m, frame.calibration, frame.robot)
        else:
            excluded = gripper_exclusion(frame.depth_m.shape, frame.calibration, frame.robot, self.config.tcp_padding_m)
        levels = 3 if min(frame.depth_m.shape) >= 40 else 1
        images = pyramid(gray(frame.rgb), levels)
        visible = (self._seed(frame, images, excluded) if self._anchor is None
                   else self._track(frame, images, excluded))
        return self._latest if visible else self._missing(frame)
