"""Deterministic CPU RGB-D scenes and a reproducible tracking microbenchmark."""

from __future__ import annotations

import json
from dataclasses import replace
from time import perf_counter

import numpy as np

from liverua.tracking import Calibration, DriftDetector, RGBDFrame, RGBDTracker, RobotTelemetry, TargetROI


class TableScene:
    """Ray-cast three horizontal surfaces with world-anchored texture and optical depth."""

    def __init__(self, size=192, seed=0, *, noise=True):
        self.size, self.noise = size, noise
        self.rng = np.random.default_rng(seed)
        rng = np.random.default_rng(118)
        self.table = rng.uniform(80, 185, (137, 137))
        self.target_texture = rng.uniform(24, 232, (35, 35))
        v, u = np.indices((size, size), dtype=float)
        focal = size * 1.2
        self.rays = np.stack(((u - (size - 1) / 2) / focal,
                              (v - (size - 1) / 2) / focal, np.ones_like(u)), -1)
        self.pose = np.array([[1, 0, 0, 0], [0, -1, 0, 0], [0, 0, -1, 0.9], [0, 0, 0, 1]], dtype=float)

    @staticmethod
    def _texture(texture, u, v):
        u, v = u % texture.shape[1], v % texture.shape[0]
        x, y = u.astype(int), v.astype(int)
        xp, yp = (x + 1) % texture.shape[1], (y + 1) % texture.shape[0]
        a, b = u - x, v - y
        return (1 - b) * ((1 - a) * texture[y, x] + a * texture[y, xp]) + b * (
            (1 - a) * texture[yp, x] + a * texture[yp, xp])

    def frame(
        self, t, *, xy=(0.0, 0.0), arm_x=None, pose=None, roi=False, calibrated=True, primitive=1,
        robot=None, target="blue block",
    ):
        pose = self.pose if pose is None else pose
        origin = pose[:3, 3]
        dirs = self.rays @ pose[:3, :3].T
        tabletop_z, target_z, arm_z = 0.0, 0.065, 0.25
        depth = (tabletop_z - origin[2]) / dirs[..., 2]
        u = origin[0] + dirs[..., 0] * depth
        v = origin[1] + dirs[..., 1] * depth
        table = self._texture(self.table, u * 155, v * 155)
        rgb = np.stack((table * 1.12, table, table * 0.78), axis=-1)

        z = (target_z - origin[2]) / dirs[..., 2]
        u = origin[0] + dirs[..., 0] * z - xy[0]
        v = origin[1] + dirs[..., 1] * z - xy[1]
        mask = (np.abs(u) <= 0.068) & (np.abs(v) <= 0.052)
        light = self._texture(self.target_texture, u[mask] * 240, v[mask] * 240)
        rgb[mask] = np.column_stack((light * 0.74, light, light * 0.72 + 45))
        depth[mask] = z[mask]
        if arm_x is not None:
            z = (arm_z - origin[2]) / dirs[..., 2]
            u = origin[0] + dirs[..., 0] * z - arm_x
            v = origin[1] + dirs[..., 1] * z
            arm = (np.abs(u) < 0.040) & (np.abs(v) < 0.14)
            rgb[arm] = (35, 20, 34)
            depth[arm] = z[arm]
            mask &= ~arm
            robot = replace(robot or RobotTelemetry(), tcp_xyz=(arm_x, 0.0, arm_z), finger_width_m=0.02)
        if self.noise:
            rgb += self.rng.normal(0, 2.0, rgb.shape[:2])[..., None]
            depth += self.rng.normal(0, 0.0008, depth.shape)
            depth[self.rng.random(depth.shape) < 0.004] = 0.0
            depth[self.rng.random(depth.shape) < 0.004] += 0.09
        focal = self.size * 1.2
        c = (self.size - 1) / 2
        cal = Calibration(focal, focal, c, c, pose) if calibrated else None
        region = None
        if roi and mask.any():
            yy, xx = np.nonzero(mask)
            region = TargetROI(target, (int(xx.min()), int(yy.min()), int(xx.max()) + 1, int(yy.max()) + 1), mask)
        return RGBDFrame("episode", primitive, t, np.clip(rgb, 0, 255).astype(np.uint8),
                         depth.astype(np.float32), cal, robot or RobotTelemetry(), region)


def replay(scene, hz, speed, duration=3.0, *, crossing=False, timings=None):
    tracker, detector = RGBDTracker(), DriftDetector()
    result = []
    for i in range(round(duration * hz)):
        t = i / hz
        arm_x = -0.25 + 0.5 * (t % 1.65) / 1.65 if crossing and i else None
        frame = scene.frame(t, xy=(speed * t, 0), roi=i == 0, arm_x=arm_x)
        started = perf_counter()
        obs = tracker.update(frame)
        tick = detector.update(obs, frame.robot)
        if timings is not None:
            timings.append((perf_counter() - started) * 1000)
        result.append((t, obs, tick))
    return result


def benchmark():
    durations = []
    for hz in (2, 20):
        static = [replay(TableScene(seed=seed), hz, 0, duration=240 / hz, crossing=True) for seed in range(5)]
        clean = [tick for episode in static for _, _, tick in episode if tick.eligible]
        print(json.dumps({"hz": hz, "static_false_alarm_ticks": sum(t.event is not None for t in clean),
                          "eligible_static_ticks": len(clean),
                          "static_false_alarm_episodes": sum(any(t.event for _, _, t in ep) for ep in static),
                          "static_episodes": len(static)}))
        for speed in (0.045, 0.08):
            detected, lead = [], []
            for seed in range(5):
                rows = replay(TableScene(size=512, seed=seed), hz, speed, timings=durations)
                onset_step = int(np.ceil(0.04 / speed / 0.05 - 1e-9))
                first = next((t for t, _, tick in rows if tick.event is not None), None)
                if first is not None:
                    detected.append(first)
                    lead.append(round(first - 0.05 * onset_step, 4))
            print(json.dumps({"hz": hz, "speed": speed, "first_detection_s": detected,
                              "signed_delay_from_40mm_s": lead}))
    print(json.dumps({"resolution": 512, "timed_updates": len(durations),
                      "cpu_ms_p50_p95": list(np.percentile(durations, [50, 95]))}))


if __name__ == "__main__":
    benchmark()
