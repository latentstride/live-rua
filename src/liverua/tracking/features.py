"""Bounded sparse gradient selection and forward/backward patch matching."""

from __future__ import annotations

from functools import lru_cache

import numpy as np

PATCH_RADIUS = 3
MAX_PATCH_RMS = 30


@lru_cache(maxsize=1)
def _opencv():
    try:
        import cv2
    except (ImportError, OSError):
        return None
    return cv2


def gray(rgb: np.ndarray) -> np.ndarray:
    cv2 = _opencv()
    if cv2 is not None:
        return cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    red, green, blue = np.moveaxis(rgb.astype(np.uint16), -1, 0)
    return ((77 * red + 150 * green + 29 * blue + 128) >> 8).astype(np.uint8)


def pyramid(image: np.ndarray, levels: int) -> list[np.ndarray]:
    cv2 = _opencv()
    images = [image]
    for _ in range(1, levels):
        a = images[-1]
        h, w = (n // 2 * 2 for n in a.shape)
        if cv2 is not None:
            small = cv2.resize(a[:h, :w], (w // 2, h // 2), interpolation=cv2.INTER_AREA)
        else:
            total = np.add(a[:h:2, :w:2], a[1:h:2, :w:2], dtype=np.uint16)
            total += a[:h:2, 1:w:2]
            total += a[1:h:2, 1:w:2]
            small = (total >> 2).astype(np.uint8)
        images.append(small)
    return images


def select_points(image: np.ndarray, eligible: np.ndarray, *, cell: int, limit: int) -> np.ndarray:
    """Keep the strongest textured corner per cell, with uniform spatial coverage."""
    score = np.zeros(image.shape, dtype=np.int16)
    img = image.astype(np.int16)
    gx = np.abs(img[1:-1, 2:] - img[1:-1, :-2])
    gy = np.abs(img[2:, 1:-1] - img[:-2, 1:-1])
    score[1:-1, 1:-1] = np.minimum(gx, gy)
    y, x = np.nonzero(eligible & (score >= 8))
    if not len(x):
        return np.empty((0, 2), dtype=int)
    h, w = image.shape
    keep = (x >= PATCH_RADIUS) & (y >= PATCH_RADIUS) & (x < w - PATCH_RADIUS) & (y < h - PATCH_RADIUS)
    x, y = x[keep], y[keep]
    order = np.argsort(-score[y, x], kind="stable")
    cell_ids = (y[order] // cell) * ((w + cell - 1) // cell) + x[order] // cell
    _, first = np.unique(cell_ids, return_index=True)
    winners = order[np.sort(first)]
    separated = []
    for point in zip(x[winners], y[winners]):
        if all(max(abs(point[0] - u), abs(point[1] - v)) >= 4 for u, v in separated):
            separated.append(point)
            if len(separated) == limit:
                break
    return np.asarray(separated, dtype=int).reshape(-1, 2)


def _match(
    source: np.ndarray, dest: np.ndarray, source_xy: np.ndarray, dest_xy: np.ndarray, radius: int,
) -> tuple[np.ndarray, float]:
    px, py = source_xy
    x, y = dest_xy
    r = PATCH_RADIUS
    h, w = dest.shape
    x0, x1 = max(r, x - radius), min(w - r, x + radius + 1)
    y0, y1 = max(r, y - radius), min(h - r, y + radius + 1)
    if not (r <= px < source.shape[1] - r and r <= py < source.shape[0] - r and x0 < x1 and y0 < y1):
        return dest_xy, float("inf")
    patch = source[py - r:py + r + 1, px - r:px + r + 1]
    view = dest[y0 - r:y1 + r, x0 - r:x1 + r]
    cv2 = _opencv()
    if cv2 is not None:
        cost = cv2.matchTemplate(view, patch, cv2.TM_SQDIFF)
    else:
        windows = np.lib.stride_tricks.sliding_window_view(view, patch.shape)
        diff = np.subtract(windows, patch, dtype=np.int16)
        cost = np.square(diff, dtype=np.int32).sum(axis=(-1, -2), dtype=np.int32)
    iy, ix = np.unravel_index(cost.argmin(), cost.shape)
    return np.array([x0 + ix, y0 + iy]), max(0.0, float(cost[iy, ix]) / patch.size)


def match_points(
    reference: list[np.ndarray], current: list[np.ndarray], points: np.ndarray,
    predictions: np.ndarray, radius: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Find correspondences and reject high residuals or an inconsistent reverse match."""
    result = np.zeros_like(points)
    valid = np.zeros(len(points), dtype=bool)
    level = min(len(reference) - 1, len(current) - 1, 2 if radius > 24 else int(radius > 10))
    for i, (p, q) in enumerate(zip(points, predictions)):
        if not np.isfinite(q).all():
            continue
        estimate = np.rint(q).astype(int)
        q, error = _match(reference[0], current[0], p, estimate, min(radius, 5))
        if radius > 5 and error > 9 ** 2:
            q = np.rint(estimate / (2 ** level)).astype(int)
            search = max(2, (radius + 2 ** level - 1) // (2 ** level))
            for exponent in range(level, -1, -1):
                ref_xy = np.rint(p / (2 ** exponent)).astype(int)
                q, error = _match(reference[exponent], current[exponent], ref_xy, q, search)
                if exponent:
                    q *= 2
                    search = 4
        if error > MAX_PATCH_RMS ** 2:
            continue
        reverse, reverse_error = _match(current[0], reference[0], q, p, 4)
        if reverse_error <= MAX_PATCH_RMS ** 2 and np.max(np.abs(reverse - p)) <= 1:
            result[i] = q
            valid[i] = True
    return result, valid
