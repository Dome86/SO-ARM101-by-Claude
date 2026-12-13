"""The real SO-101 follower arm, driven through LeRobot's Feetech bus.

Joint angles are converted between servo ticks and the model convention like this:

    angle [rad] = (ticks - 2048) * 2*pi / 4096 + offset

LeRobot's calibration puts 2048 at the "middle" pose that the arm was held in during
`lerobot-calibrate`, which is the zero pose of the MuJoCo model. Small deviations can be
trimmed per joint with `offsets_deg` in the config. The gripper is mapped by its
calibrated range instead: fully closed = model fully closed.
"""

from __future__ import annotations

import logging
import math
import threading
import time

import cv2
import numpy as np

from ..kinematics import GRIPPER_CLOSED, GRIPPER_OPEN
from ..model import JOINTS
from .base import Backend
from .sim import SimBackend

log = logging.getLogger(__name__)
TICK = 2 * math.pi / 4096
MAX_GRIPPER_TORQUE_LIMIT = 500  # of 1000; LeRobot limits the gripper servo to 50 %


class Camera:
    """Keeps grabbing frames in the background so that `read()` always returns a fresh one."""

    def __init__(self, name: str, index: int, width: int = 640, height: int = 480, rotate: int = 0):
        self.name, self.index, self.rotate = name, index, rotate
        self._size = (width, height)
        self._frame: np.ndarray | None = None
        self._stamp = 0.0
        self._lock = threading.Lock()
        self._running = False
        self._cap: cv2.VideoCapture | None = None
        self._thread: threading.Thread | None = None

    def start(self) -> None:
        self._cap = cv2.VideoCapture(self.index)
        if not self._cap.isOpened():
            raise RuntimeError(
                f"Camera '{self.name}' (index {self.index}) cannot be opened. "
                "Check the index with `python -m so101_agent cameras` and the camera permission in the macOS System Settings."
            )
        self._cap.set(cv2.CAP_PROP_FRAME_WIDTH, self._size[0])
        self._cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self._size[1])
        self._running = True
        self._thread = threading.Thread(target=self._loop, name=f"camera-{self.name}", daemon=True)
        self._thread.start()

    def _loop(self) -> None:
        rotations = {90: cv2.ROTATE_90_CLOCKWISE, 180: cv2.ROTATE_180, 270: cv2.ROTATE_90_COUNTERCLOCKWISE}
        while self._running:
            ok, frame = self._cap.read()
            if not ok:
                time.sleep(0.05)
                continue
            if self.rotate in rotations:
                frame = cv2.rotate(frame, rotations[self.rotate])
            with self._lock:
                self._frame, self._stamp = frame, time.monotonic()

    def read(self) -> np.ndarray:
        deadline = time.monotonic() + 3.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._frame is not None and time.monotonic() - self._stamp < 1.0:
                    return self._frame.copy()
            time.sleep(0.02)
        raise RuntimeError(f"Camera '{self.name}' is not delivering images.")

    def stop(self) -> None:
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.5)  # the camera is not released under a read that is still running
            self._thread = None
        if self._cap is not None:
            self._cap.release()
            self._cap = None


class RealBackend(Backend):
    name = "real"

    def __init__(self, port: str, robot_id: str = "follower", cameras: dict | None = None, offsets_deg: dict | None = None, limit_margin_deg: float = 2.0, limits_deg: dict | None = None):
        self.port, self.robot_id = port, robot_id
        self._offsets = np.array([math.radians((offsets_deg or {}).get(j, 0.0)) for j in JOINTS])
        unknown = set(limits_deg or {}) - set(JOINTS[:5])
        if unknown:
            raise ValueError(f"limits_deg: unknown joint(s) {sorted(unknown)}; allowed are {list(JOINTS[:5])}")
        self._limits_deg = {j: (float(lo), float(hi)) for j, (lo, hi) in (limits_deg or {}).items()}
        for j, (lo, hi) in self._limits_deg.items():
            if not lo < hi:
                raise ValueError(f"limits_deg: {j} = [{lo}, {hi}] must be [min, max] with min < max")
        self._margin = math.radians(limit_margin_deg)
        self._cameras = {name: Camera(name, **cfg) for name, cfg in (cameras or {}).items()}
        self._io = threading.RLock()
        self._torque = False
        self._health: dict = {}
        self._health_at = 0.0
        self._twin = SimBackend(scene=None, kinematic=True)
        self.robot = None
        self.bus = None

    # ------------------------------------------------------------ connection
    def connect(self) -> None:
        from lerobot.robots.so_follower import SO101Follower, SO101FollowerConfig

        self.robot = SO101Follower(SO101FollowerConfig(port=self.port, id=self.robot_id))
        cal = self.robot.calibration
        if not cal:
            raise RuntimeError(
                f"No calibration found for the arm '{self.robot_id}' ({self.robot.calibration_fpath}). "
                "Please calibrate it with `lerobot-calibrate` first."
            )
        self._setup_conversion(cal)

        # LeRobot's connect() configures the servos and switches the torque ON when it is done.
        # The motors must stay off until the operator switches them on, so the "on" is suppressed
        # for the duration of connect(): the arm is never energised at start, not even briefly.
        bus = self.robot.bus
        bus.enable_torque = lambda *args, **kwargs: None
        try:
            self.robot.connect(calibrate=False)
        finally:
            del bus.enable_torque  # back to the method of the class
        self.bus = bus
        with self._io:
            self.bus.disable_torque()
        self._torque = False
        if not self.bus.is_calibrated:
            log.warning("The calibration stored in the servos differs from the calibration file - angles may be wrong. Please run `lerobot-calibrate` again.")
        for cam in self._cameras.values():
            cam.start()
        self._twin.connect()

    def close(self) -> None:
        for cam in self._cameras.values():
            cam.stop()
        self._twin.close()
        if self.robot is not None and self.robot.is_connected:
            with self._io:
                self.robot.disconnect()  # switches the torque off
        self._torque = False

    # ------------------------------------------------------------ conversion
    def _setup_conversion(self, cal: dict) -> None:
        """Derive the ticks <-> radians mapping and the joint limits from LeRobot's calibration."""
        self._zero = np.full(6, 2048.0)
        self._zero[5] = cal["gripper"].range_min - GRIPPER_CLOSED / TICK  # closed = model closed
        self._raw_min = np.array([cal[j].range_min for j in JOINTS], dtype=float)
        self._raw_max = np.array([cal[j].range_max for j in JOINTS], dtype=float)
        lo = self._to_rad(self._raw_min) + self._margin
        hi = self._to_rad(self._raw_max) - self._margin
        lo[5], hi[5] = GRIPPER_CLOSED, min(GRIPPER_OPEN, hi[5] + self._margin)
        # limits found on this arm (a cable, an attachment): they can only narrow the calibrated range
        for j, (a, b) in self._limits_deg.items():
            i = JOINTS.index(j)
            lo[i], hi[i] = max(lo[i], math.radians(a)), min(hi[i], math.radians(b))
            if not lo[i] < hi[i]:
                raise ValueError(f"limits_deg: {j} = [{a}, {b}] lies outside the range the calibration allows")
        self.joint_limits = np.column_stack([lo, hi])

    def _to_rad(self, raw: np.ndarray) -> np.ndarray:
        return (raw - self._zero) * TICK + self._offsets

    def _to_raw(self, q: np.ndarray) -> np.ndarray:
        raw = (np.asarray(q, dtype=float) - self._offsets) / TICK + self._zero
        return np.clip(np.round(raw), self._raw_min, self._raw_max)

    # ------------------------------------------------------------ Backend API
    def read_joints(self) -> np.ndarray:
        with self._io:
            raw = self.bus.sync_read("Present_Position", normalize=False, num_retry=3)
        q = self._to_rad(np.array([raw[j] for j in JOINTS], dtype=float))
        self._twin.set_kinematic_joints(q)
        return q

    def write_joints(self, q: np.ndarray) -> None:
        if not self._torque:
            return
        raw = self._to_raw(q)
        with self._io:
            self.bus.sync_write("Goal_Position", {j: int(v) for j, v in zip(JOINTS, raw)}, normalize=False)

    def set_torque(self, on: bool) -> None:
        with self._io:
            if on:
                # hold the present position: never jump to an old goal
                raw = self.bus.sync_read("Present_Position", normalize=False, num_retry=3)
                self.bus.sync_write("Goal_Position", {j: int(raw[j]) for j in JOINTS}, normalize=False)
                try:
                    self.bus.enable_torque(num_retry=2)
                except Exception:
                    # some motors may be on now and others not: an arm in that state is neither held nor free
                    try:
                        self.bus.disable_torque(num_retry=2)
                    except Exception:  # noqa: BLE001 - the first error is the one to report
                        log.warning("could not switch the motors off again after a failed switch-on", exc_info=True)
                    raise
            else:
                self.bus.disable_torque(num_retry=2)
        self._torque = on

    @property
    def torque_on(self) -> bool:
        return self._torque

    def set_gripper_force(self, fraction: float) -> None:
        value = int(max(60, min(1.0, fraction) * MAX_GRIPPER_TORQUE_LIMIT))
        try:
            with self._io:
                self.bus.write("Torque_Limit", "gripper", value, normalize=False)
        except Exception as e:  # noqa: BLE001 - a failed force limit must not crash the task
            log.warning("Could not set the gripper force: %s", e)

    def read_health(self) -> dict:
        if time.monotonic() - self._health_at < 2.0:
            return self._health
        health: dict = {}
        for key, register, scale in (("temperature_c", "Present_Temperature", 1.0), ("voltage_v", "Present_Voltage", 0.1), ("load", "Present_Load", 1.0)):
            try:
                with self._io:
                    raw = self.bus.sync_read(register, normalize=False, num_retry=1)
                health[key] = {j: round(float(raw[j]) * scale, 1) for j in JOINTS}
            except Exception:  # noqa: BLE001 - optional telemetry
                continue
        self._health, self._health_at = health, time.monotonic()
        return health

    @property
    def camera_indices(self) -> dict[int, str]:
        """Which camera index of the computer each of the arm's cameras uses."""
        return {cam.index: name for name, cam in self._cameras.items()}

    @property
    def camera_names(self) -> list[str]:
        return list(self._cameras)

    def capture(self, camera: str) -> np.ndarray:
        if camera == "twin":
            self.read_joints() if self.bus is not None else None
            return self._twin.capture("side")
        if camera not in self._cameras:
            raise KeyError(f"unknown camera {camera!r}; available: {', '.join(self._cameras) or 'none configured'}")
        return self._cameras[camera].read()


def list_cameras(max_index: int = 6) -> list[dict]:
    """Probe camera indices (used by `python -m so101_agent cameras`)."""
    found = []
    for i in range(max_index):
        cap = cv2.VideoCapture(i)
        if cap.isOpened():
            ok, frame = cap.read()
            if ok:
                found.append({"index": i, "width": frame.shape[1], "height": frame.shape[0], "frame": frame})
        cap.release()
    return found
