"""The objects Claude's Python code can use: `robot` and `cam`.

They are thin, safe facades: every motion still goes through the checks in
`robot.Robot`, and nothing here gives access to the motor bus.
"""

from __future__ import annotations

import numpy as np

from .backends.base import Backend
from .robot import Robot
from .vision import CameraCalibration, find_color


class RobotAPI:
    """Control of the arm. Lengths in metres, angles in degrees, robot frame (x forward, y left, z up, table z=0)."""

    def __init__(self, robot: Robot):
        self._r = robot
        for name in ("move_to", "move_rel", "move_joints", "gripper", "open_gripper", "close_gripper", "pick", "approach", "grasp", "place", "go_pose", "home", "rest", "roll_for_yaw"):
            setattr(self, name, getattr(robot, name))

    def state(self) -> dict:
        """Current state of the arm. `holding_object` is certain here: the jaws close further first if they have to find out."""
        self._r.check_hold()
        return self._r.state()

    def reachable(self, x: float, y: float, z: float, pitch: float | None = None, roll: float = 0.0) -> dict:
        """Check a target without moving: {'ok': True, 'pitch': ...} or {'ok': False, 'reason': ...}."""
        from .kinematics import KinematicsError

        kin = self._r.kin
        try:
            self._r._check_target(x, y, z)
            if pitch is None:
                q, pitch = kin.ik_auto(x, y, z, roll)
            else:
                q = kin.ik(x, y, z, pitch, roll)
            problem = kin.check(np.r_[q, 0.0], self._r.limits.floor_margin)
            if problem:
                return {"ok": False, "reason": problem}
            return {"ok": True, "pitch": round(float(pitch), 1), "jaw_yaw_deg": round(kin.jaw_yaw(q), 1)}
        except (KinematicsError, Exception) as e:  # noqa: BLE001 - report every reason as text
            return {"ok": False, "reason": str(e)}


class CameraAPI:
    """Camera images (BGR numpy arrays, like cv2) and the pixel <-> table mapping of calibrated cameras."""

    def __init__(self, backend: Backend, calibration: CameraCalibration, table_z: float = 0.0):
        self._b, self._cal, self._table_z = backend, calibration, table_z
        self.find_color = find_color

    @property
    def names(self) -> list[str]:
        return self._b.camera_names

    def capture(self, name: str) -> np.ndarray:
        """Current image of a camera (height x width x 3, BGR)."""
        return self._b.capture(name)

    def is_calibrated(self, name: str) -> bool:
        return self._cal.has(name)

    def pixel_to_table(self, name: str, u: float, v: float, height: float = 0.0) -> tuple[float, float]:
        """Table position (x, y) in metres shown at pixel (u, v). height = height of that point above the table."""
        return self._cal.pixel_to_table(name, u, v, height)

    def table_to_pixel(self, name: str, x: float, y: float) -> tuple[float, float]:
        return self._cal.table_to_pixel(name, x, y)

    def locate(self, name: str, color: str, height: float = 0.0, min_area: int = 60) -> list[dict]:
        """Colour blobs of a calibrated camera in TABLE coordinates, largest first.

        height = height of the visible (top) surface above the table. Each entry: x, y (centre, metres),
        size (two side lengths in metres, from the minimum-area rectangle), yaw_deg (table direction of the
        first side; a good `yaw` for robot.pick is yaw_deg or yaw_deg + 90), plus pixel `center` and `area`.
        """
        import cv2

        out = []
        for blob in find_color(self.capture(name), color, min_area):
            rect = (blob["center"], blob["rect_size"], blob["rect_angle"])
            corners = np.array([self.pixel_to_table(name, u, v, height) for u, v in cv2.boxPoints(rect)])
            a, b = corners[1] - corners[0], corners[2] - corners[1]
            x, y = self.pixel_to_table(name, *blob["center"], height)
            out.append(
                {
                    "x": round(x, 4),
                    "y": round(y, 4),
                    "size": (round(float(np.linalg.norm(a)), 4), round(float(np.linalg.norm(b)), 4)),
                    "yaw_deg": round(float(np.degrees(np.arctan2(a[1], a[0]))), 1),
                    "center": blob["center"],
                    "area": blob["area"],
                }
            )
        return out

    def draw_grid(self, name: str, image: np.ndarray | None = None) -> np.ndarray:
        """Image with the table coordinate grid drawn on it (labels in cm)."""
        return self._cal.draw_grid(name, self.capture(name) if image is None else image)

    # calibration of a fixed camera from point pairs
    def calibration_add_point(self, name: str, u: float, v: float, x: float, y: float, z: float | None = None) -> int:
        """Record that pixel (u, v) of camera `name` shows the point (x, y, z) of the robot frame; without z, a point on the table.

        For the tip of the fixed jaw pass robot.state()["tip"] (it is not the TCP). Returns the number of points.
        """
        return self._cal.add_point(name, u, v, x, y, z)

    def calibration_solve(self, name: str) -> dict:
        """Fit and save the calibration from the recorded points, and say how good it is.

        At least 8 points at two clearly different heights give an exact calibration for any camera. Points at one
        height only (>= 4, spread out) are exact only if they lie on the table or the camera looks straight down.
        """
        return self._cal.solve(name, self._table_z)

    def calibration_clear(self, name: str) -> None:
        self._cal.clear(name)
