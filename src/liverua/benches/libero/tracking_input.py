"""Adapt the Harness's published camera and proprioception data to sensor frames."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import numpy as np

from liverua.tracking import Calibration, RGBDFrame, RobotTelemetry, TargetROI

VIEW = "agentview"
_GL_FROM_OPTICAL = np.diag([1.0, -1.0, -1.0, 1.0])


def agentview_calibration(camera: dict) -> Calibration:
    k = camera.get("k")
    if k is None:
        parameters = (camera["focal"], camera["focal"],
                      (camera["width"] - 1) / 2, (camera["height"] - 1) / 2)
    else:
        k = np.asarray(k)
        parameters = (k[0, 0], k[1, 1], k[0, 2], k[1, 2])
    return Calibration(*map(float, parameters), np.asarray(camera["pose"]) @ _GL_FROM_OPTICAL)


def robot_telemetry(arm: Any, fingers_still_m_s: float, *, track_between_fingers: bool = False) -> RobotTelemetry:
    goal = float(arm.grip_goal)
    width = max(0.0, float(arm.sim.finger_width()))
    pose = arm.sim.tcp()
    tcp = tuple(map(float, pose[:3, 3]))
    axes = tuple(tuple(map(float, axis)) for axis in pose[:3, :3].T) if track_between_fingers else None
    transition = abs(arm.level() - goal) > 1e-6 or arm.sim.finger_speed() >= fingers_still_m_s
    if not track_between_fingers:
        return RobotTelemetry(tcp, goal, width, goal > 0 and width > 0.004, transition)
    # The native goal is +1 closed and -1 open. A partial opening still has
    # a nonzero empty gap, so compare with that gap before inferring contact.
    half_stroke = 0.0425 if getattr(arm.sim, "embodiment", None) == "droid" else 0.04
    empty_width = (1.0 - goal) * half_stroke
    return RobotTelemetry(tcp, goal, width, goal > -0.9 and width > empty_width + 0.004, transition, axes)


class AgentViewInput:
    """Bind a visual prompt or consume the first fresh visual box from the planner."""

    def __init__(
        self, episode_id: str, target: str = "", bbox: tuple[int, int, int, int] | None = None,
        segment: Callable[[np.ndarray, str], TargetROI | None] | None = None,
    ):
        self.episode_id = episode_id
        self.target = target
        self._segment = segment
        self._bbox = TargetROI(target or "target", bbox) if bbox is not None else None
        self._bbox_step: int | None = None
        self._next_localization_s = 0.0
        self._camera_pose: np.ndarray | None = None
        self._camera_key: tuple | None = None
        self._calibration: Calibration | None = None

    def clear_target(self) -> None:
        self.target = ""
        self._bbox = None
        self._bbox_step = None
        self._next_localization_s = 0.0

    def offer_box(self, step: int, box: TargetROI) -> bool:
        if self.target or self._bbox is not None:
            return False
        self._bbox, self._bbox_step = box, step
        return True

    def _calibrate(self, camera: dict | None) -> Calibration | None:
        if camera is None:
            return None
        k = camera.get("k")
        key = (camera["width"], camera["height"], camera.get("focal"),
               tuple(np.ravel(k)) if k is not None else None)
        if self._camera_key != key or not np.array_equal(self._camera_pose, camera["pose"]):
            self._calibration = agentview_calibration(camera)
            self._camera_key = key
            self._camera_pose = np.array(camera["pose"], copy=True)
        return self._calibration

    def frame(
        self, observation: dict, primitive_id: int, sim_time_s: float, robot: RobotTelemetry,
        *, needs_roi: bool,
    ) -> RGBDFrame:
        rgb = observation["images"][VIEW]
        roi = None
        if needs_roi and not (robot.holding or robot.gripper_transition):
            if self._bbox is not None:
                if self._bbox_step is None or self._bbox_step == observation["step"]:
                    roi = self._bbox
                    if not self.target and self._segment is not None and self._bbox_step is not None:
                        self.target = roi.target
                self._bbox, self._bbox_step = None, None
            if (roi is None and self.target and self._segment is not None
                    and sim_time_s >= self._next_localization_s):
                self._next_localization_s = sim_time_s + 0.5
                roi = self._segment(rgb, self.target)
        return RGBDFrame(self.episode_id, primitive_id, sim_time_s, rgb, observation["depth"][VIEW],
                         self._calibrate(observation.get("cameras", {}).get(VIEW)), robot, roi)
