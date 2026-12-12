"""Physics simulation of the SO-101 on a table with MuJoCo.

One thread owns the MuJoCo data and the OpenGL context: it steps the physics in
real time and renders camera images on request. With `kinematic=True` there is no
physics; the model just mirrors joint angles it is given (used as a "digital twin"
view of the real arm).
"""

from __future__ import annotations

import queue
import threading
import time
from concurrent.futures import Future

import mujoco
import numpy as np

from ..model import JOINTS, SCENES, load_model
from .base import Backend

MAX_GRIPPER_TORQUE = 1.5  # Nm at force fraction 1.0 (the real gripper is limited to about half of the servo torque)


class SimBackend(Backend):
    name = "sim"

    def __init__(self, scene: str | None = "cubes", kinematic: bool = False, width: int = 640, height: int = 480):
        self.scene = scene
        self.kinematic = kinematic
        self.width, self.height = width, height
        self._lock = threading.RLock()
        self._jobs: queue.Queue = queue.Queue()
        self._running = False
        self._thread: threading.Thread | None = None
        self._torque = False
        self._force = 0.4
        self._load(scene)

    # ------------------------------------------------------------ model
    def _load(self, scene: str | None) -> None:
        self.model = load_model(scene)
        self.data = mujoco.MjData(self.model)
        self._qadr = np.array([self.model.joint(j).qposadr[0] for j in JOINTS])
        self._act = np.array([self.model.actuator(j).id for j in JOINTS])
        park_pan = SCENES[scene].get("park_pan", 0.0) if scene else 0.0  # some scenes need the space in front of the base
        self._rest = np.radians([park_pan, -98.0, 95.0, 52.0, 0.0, 0.0])
        self.data.qpos[self._qadr] = self._rest
        self.data.ctrl[self._act] = self._rest
        mujoco.mj_forward(self.model, self.data)
        self.scene = scene
        self._apply_torque()
        self._apply_force()

    def _apply_torque(self) -> None:
        flag = int(mujoco.mjtDisableBit.mjDSBL_ACTUATION)
        if self._torque:
            self.model.opt.disableflags &= ~flag
        else:
            self.model.opt.disableflags |= flag

    def _apply_force(self) -> None:
        g = self._act[5]
        limit = max(0.05, self._force) * MAX_GRIPPER_TORQUE
        self.model.actuator_forcerange[g] = (-limit, limit)

    # ------------------------------------------------------------ thread
    def connect(self) -> None:
        if self._running:
            return
        self._running = True
        self._thread = threading.Thread(target=self._run, name="mujoco-sim", daemon=True)
        self._thread.start()

    def close(self) -> None:
        self._running = False
        if self._thread:
            self._thread.join(timeout=2)

    def _run(self) -> None:
        renderer = None
        sim_time = time.perf_counter()
        dt = self.model.opt.timestep
        while self._running:
            # 1) jobs that need the GL context or exclusive access to the model
            try:
                while True:
                    kind, arg, fut = self._jobs.get_nowait()
                    try:
                        if kind == "render":
                            if renderer is None:
                                renderer = mujoco.Renderer(self.model, self.height, self.width)
                            with self._lock:
                                renderer.update_scene(self.data, camera=arg)
                            fut.set_result(renderer.render()[:, :, ::-1].copy())
                        elif kind == "reset":
                            with self._lock:
                                if renderer is not None:
                                    renderer.close()
                                    renderer = None
                                self._load(arg)
                                dt = self.model.opt.timestep
                            fut.set_result(None)
                    except Exception as e:  # noqa: BLE001 - report to the caller
                        fut.set_exception(e)
            except queue.Empty:
                pass
            # 2) physics in real time
            now = time.perf_counter()
            if self.kinematic:
                time.sleep(0.01)
                continue
            steps = int((now - sim_time) / dt)
            if steps > 100:  # fell behind (e.g. after a reset): do not try to catch up
                sim_time = now
                steps = 10
            if steps:
                with self._lock:
                    for _ in range(steps):
                        mujoco.mj_step(self.model, self.data)
                sim_time += steps * dt
            time.sleep(0.002)

    def _job(self, kind: str, arg) -> Future:
        if not self._running:
            raise RuntimeError("simulation is not running")
        fut: Future = Future()
        self._jobs.put((kind, arg, fut))
        return fut

    # ------------------------------------------------------------ Backend API
    def read_joints(self) -> np.ndarray:
        with self._lock:
            return self.data.qpos[self._qadr].copy()

    def write_joints(self, q: np.ndarray) -> None:
        with self._lock:
            self.data.ctrl[self._act] = q

    def set_kinematic_joints(self, q: np.ndarray) -> None:
        """Mirror measured joint angles (kinematic twin only)."""
        with self._lock:
            self.data.qpos[self._qadr] = q
            mujoco.mj_forward(self.model, self.data)

    def set_torque(self, on: bool) -> None:
        with self._lock:
            if on and not self._torque:
                self.data.ctrl[self._act] = self.data.qpos[self._qadr]
            self._torque = on
            self._apply_torque()

    @property
    def torque_on(self) -> bool:
        return self._torque

    def set_gripper_force(self, fraction: float) -> None:
        with self._lock:
            self._force = float(min(1.0, max(0.0, fraction)))
            self._apply_force()

    @property
    def camera_names(self) -> list[str]:
        return ["top", "side", "wrist"]

    def capture(self, camera: str) -> np.ndarray:
        return self._job("render", camera).result(timeout=10)

    # ------------------------------------------------------------ sim only
    def reset(self, scene: str | None = None) -> None:
        """Put all objects (and the arm) back to the start. Optionally switch the scene."""
        scene = self.scene if scene is None else scene
        if scene is not None and scene not in SCENES:
            raise ValueError(f"unknown scene {scene!r}; available: {', '.join(SCENES)}")
        self._job("reset", scene).result(timeout=20)

    def camera_projection(self, camera: str) -> np.ndarray:
        """3x4 projection matrix (robot frame -> pixel) of a fixed simulated camera."""
        with self._lock:
            cid = self.model.camera(camera).id
            pos = self.data.cam_xpos[cid].copy()
            rot = self.data.cam_xmat[cid].reshape(3, 3).copy()
            fovy = float(self.model.cam_fovy[cid])
        f = 0.5 * self.height / np.tan(np.radians(fovy) / 2)
        # MuJoCo cameras look along -z with +y up; image u to the right, v down
        k = np.array([[f, 0, self.width / 2], [0, f, self.height / 2], [0, 0, 1]])
        flip = np.diag([1.0, -1.0, -1.0])
        r = flip @ rot.T
        return k @ np.column_stack([r, -r @ pos])

    def _free_bodies(self) -> list[int]:
        m = self.model
        return [i for i in range(m.nbody) if m.body_jntnum[i] == 1 and m.jnt_type[m.body_jntadr[i]] == mujoco.mjtJoint.mjJNT_FREE]

    def object_positions(self) -> dict[str, list[float]]:
        """Ground-truth positions of all loose objects (for tests and the simulated "human hand")."""
        with self._lock:
            return {self.model.body(i).name: [round(float(v), 4) for v in self.data.xpos[i]] for i in self._free_bodies()}

    def set_object_pose(self, name: str, x: float, y: float, z: float, yaw: float = 0.0) -> None:
        """Put a loose object somewhere, upright and at rest (the simulated "human hand")."""
        self.set_object_poses({name: (x, y, z, yaw)})

    def set_object_poses(self, poses: dict[str, tuple]) -> None:
        """Move several objects at once (so that they never overlap half-way through)."""
        with self._lock:
            for name, (x, y, z, *rest) in poses.items():
                yaw = rest[0] if rest else 0.0
                joint = self.model.body(name).jntadr[0]
                adr, vadr = self.model.jnt_qposadr[joint], self.model.jnt_dofadr[joint]
                self.data.qpos[adr : adr + 7] = [x, y, z, np.cos(yaw / 2), 0.0, 0.0, np.sin(yaw / 2)]
                self.data.qvel[vadr : vadr + 6] = 0.0
            mujoco.mj_forward(self.model, self.data)
