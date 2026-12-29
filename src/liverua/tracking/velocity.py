"""Estimate planar target velocity from the RGB-D tracker's position window."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from math import isfinite, sqrt

import numpy as np

from .contracts import XYZ, PositionSample

MIN_CONFIDENCE = 0.45
MAX_AGE_S = 0.100
_STAMP_EPS = 1e-9


@dataclass(frozen=True, slots=True)
class VelocityEstimate:
    p_latest: XYZ | None
    v_hat: XYZ
    residual_m: float | None
    uncertainty_m_s: float | None
    n_samples: int
    age_s: float | None
    confidence: float
    status: str

    @property
    def valid(self) -> bool:
        return self.status == "ok"


class VelocityEstimator:
    """Robust local fit with a reset boundary for each confirmed change of motion."""

    def __init__(self):
        self._boundary = -float("inf")
        self._stamp = -float("inf")
        self._last: VelocityEstimate | None = None
        self._slope: np.ndarray | None = None
        self._point: np.ndarray | None = None
        self._fit_stamp = -float("inf")

    def update(self, window: Sequence[PositionSample], now_s: float) -> VelocityEstimate:
        if not isfinite(now_s):
            raise ValueError("expected a finite control timestamp")
        samples: dict[float, PositionSample] = {}
        for sample in window:
            t = sample.sim_time_s
            if (self._boundary <= t <= now_s + _STAMP_EPS and now_s - t <= 0.50 + _STAMP_EPS
                    and MIN_CONFIDENCE <= sample.confidence <= 1.0
                    and len(sample.p_world) == 3 and all(map(isfinite, sample.p_world))):
                samples[t] = sample
        points = [samples[t] for t in sorted(samples)]
        if not points:
            return VelocityEstimate(None, (0., 0., 0.), None, None, 0, None, 0., "missing")
        latest = points[-1]
        age = max(0., now_s - latest.sim_time_s)
        if age > MAX_AGE_S + _STAMP_EPS:
            return VelocityEstimate(latest.p_world, (0., 0., 0.), None, None, len(points), age, 0., "stale")
        if latest.sim_time_s == self._stamp and self._last is not None:
            previous = self._last
            return VelocityEstimate(previous.p_latest, previous.v_hat, previous.residual_m,
                                    previous.uncertainty_m_s, previous.n_samples, age,
                                    previous.confidence, previous.status)

        t = np.array([sample.sim_time_s - latest.sim_time_s for sample in points])
        xy = np.array([sample.p_world[:2] for sample in points])
        self._stamp = latest.sim_time_s
        reset = self._change(xy, t, latest.sim_time_s)
        if reset:
            # Seed the next fit at the first reliable post-change position.
            self._boundary = latest.sim_time_s
            self._slope = self._point = None
            self._last = VelocityEstimate(latest.p_world, (0., 0., 0.), None, None, 1, age, 0., reset)
        elif len(t) < 5 or -t[0] < 0.20 - _STAMP_EPS:  # five samples cover five 50 ms slots
            self._last = VelocityEstimate(latest.p_world, (0., 0., 0.), None, None, len(t), age, 0., "warmup")
        else:
            base = np.array([p.confidence for p in points]) ** 2 * np.exp(t / 0.35)
            weights = base
            for _ in range(4):
                mean_t = float(weights @ t / weights.sum())
                mean_p = weights @ xy / weights.sum()
                centered = t - mean_t
                spread = float(weights @ centered**2)
                slope = (weights * centered) @ (xy - mean_p) / spread
                point = mean_p - mean_t * slope
                errors = np.linalg.norm(xy - point - t[:, None] * slope, axis=1)
                scale = max(0.001, 1.4826 * float(np.median(errors)))
                weights = base * np.minimum(1., 1.5 * scale / np.maximum(errors, 1e-9))
            good = errors <= max(0.003, 3. * scale)
            n_good = int(good.sum())
            residual = sqrt(float(weights @ errors**2 / weights.sum()))
            uncertainty = max(0.00075, residual) / sqrt(spread)
            confidence = float(np.mean([p.confidence for p in points])) / (1. + residual / 0.010)
            status = "ok" if n_good >= 5 else "outliers"
            self._slope, self._point, self._fit_stamp = slope, point, latest.sim_time_s
            self._last = VelocityEstimate(latest.p_world, (*map(float, slope), 0.), residual,
                                          uncertainty, n_good, age, confidence, status)
        return self._last

    def _change(self, xy: np.ndarray, t: np.ndarray, stamp: float) -> str | None:
        if self._slope is None or self._last is None:
            return None
        lag = stamp - self._fit_stamp
        prediction = self._point + lag * self._slope
        residual = float(np.linalg.norm(xy[-1] - prediction))
        if residual > max(0.012, 4. * (self._last.residual_m or 0.)):
            return "residual_jump"
        if len(t) >= 3 and -t[-3] <= 0.15:
            # Require motion in both recent intervals, so a single noisy point
            # cannot reverse the existing fit on its own.
            speed = float(np.linalg.norm(self._slope))
            if speed >= 0.015:
                projection = (np.diff(xy[-3:], axis=0) @ self._slope / speed) / np.diff(t[-3:])
                if np.all(projection < -0.016):
                    return "reversal"
        return None
