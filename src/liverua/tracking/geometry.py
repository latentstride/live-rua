"""Pinhole geometry and robust registration of stationary background features."""

from __future__ import annotations

from dataclasses import dataclass
from itertools import combinations

import numpy as np

from .contracts import Calibration, RobotTelemetry


def wrist_calibration(intrinsics, world_from_tcp, tcp_from_camera) -> Calibration:
    """Compose time-aligned FK with a constant optical hand-eye transform."""
    return Calibration(*intrinsics, np.asarray(world_from_tcp) @ np.asarray(tcp_from_camera))


def project(cal: Calibration, world: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    local = (world - cal.world_from_camera[:3, 3]) @ cal.world_from_camera[:3, :3]
    depth = local[..., 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        uv = local[..., :2] / depth[..., None] * (cal.fx, cal.fy) + (cal.cx, cal.cy)
    return uv, depth


def backproject(cal: Calibration, uv: np.ndarray, depth: np.ndarray) -> np.ndarray:
    xy = (uv - (cal.cx, cal.cy)) / (cal.fx, cal.fy) * depth[..., None]
    local = np.concatenate((xy, depth[..., None]), axis=-1)
    return local @ cal.world_from_camera[:3, :3].T + cal.world_from_camera[:3, 3]


def gripper_exclusion(
    shape: tuple[int, int], cal: Calibration | None, telemetry: RobotTelemetry, padding_m: float,
) -> np.ndarray:
    """Project a conservative box enclosing a sphere around the TCP and fingers."""
    mask = np.zeros(shape, dtype=bool)
    if cal is None or telemetry.tcp_xyz is None:
        return mask
    radius = padding_m + (telemetry.finger_width_m or 0) / 2
    tcp = np.asarray(telemetry.tcp_xyz)
    # Build the enclosing volume in the optical frame so it bounds off-axis projections too.
    axes = cal.world_from_camera[:3, :3]
    signs = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                      [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]])
    uv, z = project(cal, tcp + radius * (signs @ axes.T))
    if np.max(z) <= 0:
        return mask
    if np.min(z) <= 0:
        mask[:] = True
        return mask
    h, w = shape
    x0, y0 = np.clip(np.floor(uv.min(axis=0)), (0, 0), (w, h)).astype(int)
    x1, y1 = np.clip(np.ceil(uv.max(axis=0)) + 1, (0, 0), (w, h)).astype(int)
    mask[y0:y1, x0:x1] = True
    return mask


def finger_depth_exclusion(depth: np.ndarray, cal: Calibration, telemetry: RobotTelemetry) -> np.ndarray:
    """Mask sensed points on the wrist and fingers using the calibrated TCP frame."""
    mask = np.zeros(depth.shape, dtype=bool)
    axes = np.asarray(telemetry.tool_axes)
    tcp = np.asarray(telemetry.tcp_xyz)
    gap = (telemetry.finger_width_m or 0.) / 2
    height, width = depth.shape
    boxes = (
        ((-0.032, gap + 0.009, 0.), (0.041, 0.012, 0.020)),
        ((-0.032, -gap - 0.009, 0.), (0.041, 0.012, 0.020)),
        ((-0.097, 0., 0.), (0.037, 0.058, 0.035)),
    )
    signs = np.array([[-1, -1, -1], [-1, -1, 1], [-1, 1, -1], [-1, 1, 1],
                      [1, -1, -1], [1, -1, 1], [1, 1, -1], [1, 1, 1]])
    for center, half_extent in boxes:
        bounds, z = project(cal, tcp + (center + signs * half_extent) @ axes)
        if np.any(z <= 0):
            continue
        x0, y0 = np.clip(np.floor(bounds.min(axis=0)), (0, 0), (width, height)).astype(int)
        x1, y1 = np.clip(np.ceil(bounds.max(axis=0)) + 1, (0, 0), (width, height)).astype(int)
        y, x = np.mgrid[y0:y1, x0:x1]
        points = backproject(cal, np.stack((x, y), axis=-1), depth[y0:y1, x0:x1])
        local = (points - tcp) @ axes.T
        mask[y0:y1, x0:x1] |= (np.abs(local - center) <= half_extent).all(axis=-1)
    return mask


def robust_depth(values: np.ndarray, *, floor_m: float = 0.008) -> np.ndarray:
    """Flag positive finite depths within a median/MAD band."""
    valid = np.isfinite(values) & (values > 0)
    if valid.any():
        centre = np.median(values[valid])
        residual = np.abs(values - centre)
        mad = np.median(residual[valid])
        valid &= residual <= max(floor_m, 3.5 * 1.4826 * mad)
    return valid


@dataclass(frozen=True, slots=True)
class BackgroundMotion:
    """Similarity from reference pixels to the current image."""

    linear: np.ndarray
    translation: np.ndarray
    inliers: int

    def apply(self, uv: np.ndarray) -> np.ndarray:
        return uv @ self.linear.T + self.translation

    def stabilize(self, uv: np.ndarray) -> np.ndarray:
        return (uv - self.translation) @ np.linalg.inv(self.linear).T


def estimate_background_motion(
    reference_uv: np.ndarray, current_uv: np.ndarray, *, tolerance_px: float = 1.75,
) -> BackgroundMotion | None:
    """Deterministic two-point RANSAC, followed by a similarity least-squares fit."""
    n = len(reference_uv)
    if n < 6:
        return None
    pairs = np.array(list(combinations(range(n), 2)))
    if len(pairs) > 128:
        pairs = pairs[np.random.default_rng(0).choice(len(pairs), 128, replace=False)]
    source = reference_uv[:, 0] + 1j * reference_uv[:, 1]
    dest = current_uv[:, 0] + 1j * current_uv[:, 1]
    i, j = pairs.T
    usable = np.abs(source[j] - source[i]) >= 8
    i, j = i[usable], j[usable]
    gain = (dest[j] - dest[i]) / (source[j] - source[i])
    usable = (np.abs(gain) >= 0.65) & (np.abs(gain) <= 1.55)
    gain, i = gain[usable], i[usable]
    if not len(i):
        return None
    offset = dest[i] - gain * source[i]
    errors = np.abs(gain[:, None] * source + offset[:, None] - dest)
    masks = errors <= tolerance_px
    best = np.lexsort((np.minimum(errors, tolerance_px).sum(axis=1), -masks.sum(axis=1)))[0]
    support = masks[best]
    count = int(support.sum())
    if count < max(6, (n + 1) // 2):
        return None
    x, y = source[support], dest[support]
    if np.min(np.ptp(reference_uv[support], axis=0)) < 12:
        return None
    delta = x - x.mean()
    scale = np.vdot(delta, y - y.mean()) / np.vdot(delta, delta)
    shift = y.mean() - scale * x.mean()
    return BackgroundMotion(np.array([[scale.real, -scale.imag], [scale.imag, scale.real]]),
                            np.array([shift.real, shift.imag]), count)
