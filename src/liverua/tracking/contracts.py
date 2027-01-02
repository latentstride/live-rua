"""Inputs and outputs shared by the RGB-D tracker and drift detector."""

from __future__ import annotations

from dataclasses import dataclass
from math import isfinite
from numbers import Integral

import numpy as np

XYZ = tuple[float, float, float]


@dataclass(frozen=True, slots=True)
class Calibration:
    """Rectified intrinsics and optical (+x right, +y down, +z forward) pose."""

    fx: float
    fy: float
    cx: float
    cy: float
    world_from_camera: np.ndarray

    def __post_init__(self):
        pose = np.array(self.world_from_camera, dtype=float, copy=True)
        if (not all(map(isfinite, (self.fx, self.fy, self.cx, self.cy)))
                or min(self.fx, self.fy) <= 0 or pose.shape != (4, 4)
                or not np.isfinite(pose).all() or not np.allclose(pose[3], (0, 0, 0, 1))):
            raise ValueError("expected valid pinhole intrinsics and a homogeneous pose")
        rotation = pose[:3, :3]
        if not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-5) or np.linalg.det(rotation) <= 0:
            raise ValueError("expected a proper optical-frame rotation")
        pose.flags.writeable = False
        object.__setattr__(self, "world_from_camera", pose)


@dataclass(frozen=True, slots=True)
class RobotTelemetry:
    tcp_xyz: XYZ | None = None
    gripper_goal: float | None = None
    finger_width_m: float | None = None
    holding: bool = False
    gripper_transition: bool = False
    tool_axes: tuple[XYZ, XYZ, XYZ] | None = None

    def __post_init__(self):
        if self.tcp_xyz is not None and (len(self.tcp_xyz) != 3 or not all(map(isfinite, self.tcp_xyz))):
            raise ValueError("expected finite TCP XYZ")
        if self.gripper_goal is not None and not isfinite(self.gripper_goal):
            raise ValueError("expected a finite gripper goal")
        if self.finger_width_m is not None and (not isfinite(self.finger_width_m) or self.finger_width_m < 0):
            raise ValueError("expected a nonnegative finger width in metres")


@dataclass(frozen=True, slots=True)
class TargetROI:
    """A visual target identity and half-open pixel bounds in the current frame."""

    target: str
    xyxy: tuple[int, int, int, int]
    mask: np.ndarray | None = None

    def __post_init__(self):
        x0, y0, x1, y1 = self.xyxy
        if (not isinstance(self.target, str) or not self.target.strip()
                or not all(isinstance(value, Integral) and not isinstance(value, bool) for value in self.xyxy)
                or not (x0 < x1 and y0 < y1)):
            raise ValueError("expected a visual target and nonempty pixel bounds")


@dataclass(frozen=True, slots=True)
class RGBDFrame:
    """An aligned, rectified sensor sample. Arrays are borrowed for the duration of update()."""

    episode_id: str
    primitive_id: int
    sim_time_s: float
    rgb: np.ndarray
    depth_m: np.ndarray
    calibration: Calibration | None
    robot: RobotTelemetry = RobotTelemetry()
    roi: TargetROI | None = None

    def __post_init__(self):
        if (not isinstance(self.episode_id, str) or not self.episode_id
                or type(self.primitive_id) is not int or self.primitive_id < 0):
            raise ValueError("expected an episode ID and nonnegative primitive sequence number")
        if not isfinite(self.sim_time_s) or self.sim_time_s < 0:
            raise ValueError("expected a nonnegative sample timestamp")
        if (type(self.robot) is not RobotTelemetry
                or (self.calibration is not None and type(self.calibration) is not Calibration)
                or (self.roi is not None and type(self.roi) is not TargetROI)):
            raise TypeError("expected explicit sensor telemetry, calibration and visual ROI contracts")
        if (self.rgb.dtype != np.uint8 or self.rgb.ndim != 3 or self.rgb.shape[2] != 3
                or min(self.rgb.shape[:2]) < 8 or self.depth_m.dtype != np.float32
                or self.depth_m.shape != self.rgb.shape[:2]):
            raise ValueError("expected aligned uint8 RGB and float32 optical depth in metres")
        if self.roi is not None and self.roi.mask is not None:
            if self.roi.mask.dtype != bool or self.roi.mask.shape != self.depth_m.shape:
                raise ValueError("expected a boolean visual mask aligned to the RGB-D frame")


@dataclass(frozen=True, slots=True)
class PositionSample:
    sim_time_s: float
    p_world: XYZ
    confidence: float


@dataclass(frozen=True, slots=True)
class TrackObservation:
    episode_id: str
    primitive_id: int
    sim_time_s: float
    target: str | None = None
    p_world: XYZ | None = None
    confidence: float = 0.0
    valid_pixels: int = 0
    valid_features: int = 0
    occluded: bool = True
    age_s: float | None = None
    needs_reacquire: bool = True
    stabilized_uv: tuple[float, float] | None = None
    background_inliers: int = 0
    track_id: int = 0
    image_box_xyxy: tuple[float, float, float, float] | None = None

    @property
    def fresh(self) -> bool:
        return not self.occluded and not self.needs_reacquire and self.age_s == 0
