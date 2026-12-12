"""Forward/inverse kinematics and collision checks for the SO-101, based on its MuJoCo model.

The SO-101 has five arm joints. Its three "bending" joints (shoulder_lift,
elbow_flex, wrist_flex) have parallel axes, so the pitch of the gripper is simply
their sum. A Cartesian target is therefore described by

    position (x, y, z) of the tool centre point (TCP, between the jaw tips),
    pitch  - angle of the gripper below horizontal (0 = horizontal, 90 deg = straight down),
    roll   - angle of the wrist_roll joint.

The yaw of the gripper cannot be chosen freely: the gripper always points away
from the base (it is set by shoulder_pan).
"""

from __future__ import annotations

import math
import threading
from dataclasses import dataclass

import mujoco
import numpy as np

from .model import ARM_JOINTS, JOINTS, TCP_SITE, load_model

GRIPPER_CLOSED = -0.1745  # rad, model joint limit
GRIPPER_OPEN = 1.7453


class KinematicsError(Exception):
    """Target not reachable or not allowed."""


@dataclass
class Pose:
    x: float
    y: float
    z: float
    pitch: float  # deg
    roll: float  # deg

    def as_dict(self) -> dict:
        return {k: round(v, 4 if k in "xyz" else 1) for k, v in self.__dict__.items()}


# Gripper geometry measured on the model: the TCP sits FIXED_JAW_OFFSET from the inner
# face of the fixed jaw; the gap between the jaws grows by about 1.55 mm per percent.
FIXED_JAW_OFFSET = 0.012
MAX_GRASP_WIDTH = 0.065


def width_to_percent(width: float) -> float:
    """Gripper opening (percent) at which the gap between the jaws is `width` metres."""
    return min(100.0, max(0.0, (width * 1000.0 - 2.0) / 1.55))


def gripper_to_rad(percent: float) -> float:
    p = min(100.0, max(0.0, percent)) / 100.0
    return GRIPPER_CLOSED + p * (GRIPPER_OPEN - GRIPPER_CLOSED)


def gripper_to_percent(rad: float) -> float:
    return 100.0 * (rad - GRIPPER_CLOSED) / (GRIPPER_OPEN - GRIPPER_CLOSED)


class Kinematics:
    """Kinematic twin of the arm (robot + table plane, no objects). Thread-safe."""

    # Elbow-up seeds for the solver: (shoulder_lift, elbow_flex) in rad.
    _SEEDS = [(lift, elbow) for elbow in (0.6, 1.4, 0.0, -0.8) for lift in (-0.4, -1.2, 0.4, 1.2)]

    def __init__(self, joint_limits: np.ndarray | None = None, table_z: float = 0.0):
        self.model = load_model(None)
        self.data = mujoco.MjData(self.model)
        self._lock = threading.RLock()
        self._site = self.model.site(TCP_SITE).id
        self._tip_site = self.model.site("gripperframe").id
        self._qadr = np.array([self.model.joint(j).qposadr[0] for j in JOINTS])
        self._dadr = np.array([self.model.joint(j).dofadr[0] for j in JOINTS])
        self.limits = self.model.jnt_range[[self.model.joint(j).id for j in JOINTS]].copy()
        if joint_limits is not None:  # intersect with the limits of the real arm
            self.limits[:, 0] = np.maximum(self.limits[:, 0], joint_limits[:, 0])
            self.limits[:, 1] = np.minimum(self.limits[:, 1], joint_limits[:, 1])
        self.table_z = table_z
        self._table_geom = self.model.geom("table").id
        self._base_body = self.model.body("base").id
        self._shoulder_body = self.model.body("shoulder").id
        # the hand (with its camera) must not run into the fixed part of the arm
        self._hand_bodies = {self.model.body(n).id for n in ("gripper", "wrist_camera_mount", "wrist_camera", "moving_jaw_so101_v1")}
        self._trunk_bodies = {self.model.body(n).id for n in ("base", "shoulder", "upper_arm")}

    # ---------------------------------------------------------------- forward
    def _set(self, q: np.ndarray) -> None:
        self.data.qpos[self._qadr[: len(q)]] = q
        mujoco.mj_kinematics(self.model, self.data)

    def fk(self, q: np.ndarray) -> Pose:
        """Pose of the TCP for joint angles q (rad, at least the 5 arm joints)."""
        with self._lock:
            self._set(np.asarray(q, dtype=float))
            p = self.data.site_xpos[self._site]
            return Pose(float(p[0]), float(p[1]), float(p[2]), math.degrees(q[1] + q[2] + q[3]), math.degrees(q[4]))

    def tip(self, q: np.ndarray) -> np.ndarray:
        """Position of the tip of the fixed jaw (where the closed jaws meet)."""
        with self._lock:
            self._set(np.asarray(q, dtype=float))
            return self.data.site_xpos[self._tip_site].copy()

    def jaw_axis(self, q: np.ndarray) -> np.ndarray:
        """Unit vector (robot frame) pointing from the fixed jaw towards the moving jaw."""
        with self._lock:
            self._set(np.asarray(q, dtype=float))
            return self.data.site_xmat[self._site].reshape(3, 3)[:, 2].copy()

    def tcp_frame(self, q: np.ndarray) -> np.ndarray:
        """Orientation of the gripper (3x3, columns = its axes in the robot frame; the third is the jaw axis)."""
        with self._lock:
            self._set(np.asarray(q, dtype=float))
            return self.data.site_xmat[self._site].reshape(3, 3).copy()

    def jaw_yaw(self, q: np.ndarray) -> float:
        """Yaw (deg, in the table plane) of the axis along which the jaws close."""
        axis = self.jaw_axis(q)
        return math.degrees(math.atan2(axis[1], axis[0]))

    # ---------------------------------------------------------------- inverse
    def ik(self, x: float, y: float, z: float, pitch: float = 90.0, roll: float = 0.0, seed: np.ndarray | None = None) -> np.ndarray:
        """Arm joint angles (5, rad) that put the TCP at (x, y, z) with the given pitch/roll (deg)."""
        target = np.array([x, y, z], dtype=float)
        pitch_r, roll_r = math.radians(pitch), math.radians(roll)
        seeds = []
        if seed is not None:
            seeds.append((float(seed[1]), float(seed[2])))
        seeds += self._SEEDS
        best = None
        for lift0, elbow0 in seeds:
            q, err = self._solve(target, pitch_r, roll_r, lift0, elbow0)
            in_limits = bool(np.all(q >= self.limits[:5, 0] - 1e-6) and np.all(q <= self.limits[:5, 1] + 1e-6))
            if err < 5e-4 and in_limits:
                return q
            if best is None or (err, not in_limits) < (best[1], best[2]):
                best = (q, err, not in_limits)
        q, err, out = best
        if err >= 5e-4:
            reach = math.hypot(x, y)
            raise KinematicsError(
                f"Target x={x:.3f} y={y:.3f} z={z:.3f} pitch={pitch:.0f} is out of reach "
                f"(closest solution misses by {err * 1000:.0f} mm; horizontal distance from base {reach:.3f} m). "
                "Try a position closer to the base, a different height or a different pitch."
            )
        names = [n for n, v, (lo, hi) in zip(ARM_JOINTS, q, self.limits[:5]) if v < lo - 1e-6 or v > hi + 1e-6]
        raise KinematicsError(
            f"Target x={x:.3f} y={y:.3f} z={z:.3f} pitch={pitch:.0f} roll={roll:.0f} needs joint angles beyond the limits "
            f"of {', '.join(names)}. Try a different pitch (e.g. flatter when far away, steeper when close) or roll."
        )

    def ik_auto(self, x: float, y: float, z: float, roll: float = 0.0, prefer: float = 90.0, seed: np.ndarray | None = None) -> tuple[np.ndarray, float]:
        """Like ik(), but chooses the feasible pitch closest to `prefer` (deg). Returns (q, pitch)."""
        first_error: KinematicsError | None = None
        for delta in range(0, 95, 5):
            for pitch in ([prefer] if delta == 0 else [prefer - delta, prefer + delta]):
                if not 0.0 <= pitch <= 100.0:
                    continue
                try:
                    q = self.ik(x, y, z, pitch, roll, seed)
                except KinematicsError as e:
                    first_error = first_error or e
                    continue
                if self.check(np.r_[q, 0.0]) is None:
                    return q, float(pitch)
        raise KinematicsError(
            f"Target x={x:.3f} y={y:.3f} z={z:.3f} cannot be reached with any pitch between 0 and 100 deg. "
            "Rough reach of the SO-101: 0.11-0.29 m in front of the base for top-down grasps near the table, "
            "up to about 0.42 m with a flat gripper; heights above 0.10 m need a flatter pitch."
        ) from first_error

    def _solve(self, target: np.ndarray, pitch: float, roll: float, lift0: float, elbow0: float) -> tuple[np.ndarray, float]:
        """Damped Newton iteration on (pan, lift, elbow) with wrist_flex = pitch - lift - elbow."""
        with self._lock:
            # shoulder_pan axis is at x = 0.0388; positive pan turns the arm towards -y
            v = np.array([-math.atan2(target[1], target[0] - 0.0388), lift0, elbow0])
            jac = np.zeros((3, self.model.nv))
            lo, hi = self.limits[:3, 0] - 0.2, self.limits[:3, 1] + 0.2
            for _ in range(60):
                q = np.array([v[0], v[1], v[2], pitch - v[1] - v[2], roll])
                self._set(q)
                err = target - self.data.site_xpos[self._site]
                if np.linalg.norm(err) < 1e-5:
                    break
                mujoco.mj_comPos(self.model, self.data)
                mujoco.mj_jacSite(self.model, self.data, jac, None, self._site)
                j = jac[:, self._dadr[:4]]
                jr = np.column_stack([j[:, 0], j[:, 1] - j[:, 3], j[:, 2] - j[:, 3]])
                step = jr.T @ np.linalg.solve(jr @ jr.T + 1e-8 * np.eye(3), err)
                v = np.clip(v + np.clip(step, -0.4, 0.4), lo, hi)
            q = np.array([v[0], v[1], v[2], pitch - v[1] - v[2], roll])
            self._set(q)
            return q, float(np.linalg.norm(target - self.data.site_xpos[self._site]))

    # ---------------------------------------------------------------- checks
    def check(self, q: np.ndarray, floor_margin: float = 0.0) -> str | None:
        """None if the configuration q (6, rad) is allowed, otherwise a description of the problem."""
        q = np.asarray(q, dtype=float)
        for name, v, (lo, hi) in zip(JOINTS, q, self.limits):
            if v < lo - 1e-3 or v > hi + 1e-3:
                return f"joint {name} = {math.degrees(v):.1f} deg is outside its limits [{math.degrees(lo):.1f}, {math.degrees(hi):.1f}]"
        with self._lock:
            self.data.qpos[self._qadr] = q
            mujoco.mj_kinematics(self.model, self.data)
            # The table is a fixed geom, and MuJoCo does not recompute the pose of fixed geoms here: set it directly.
            # (Changing model.geom_pos alone left the table at z = 0, whatever table_z was.)
            self.data.geom_xpos[self._table_geom][2] = self.table_z + floor_margin
            mujoco.mj_collision(self.model, self.data)
            for c in self.data.contact[: self.data.ncon]:
                if c.dist > 0:
                    continue
                g1, g2 = int(c.geom1), int(c.geom2)
                if self._table_geom not in (g1, g2):
                    b1, b2 = int(self.model.geom_bodyid[g1]), int(self.model.geom_bodyid[g2])
                    if (b1 in self._hand_bodies and b2 in self._trunk_bodies) or (b2 in self._hand_bodies and b1 in self._trunk_bodies):
                        hand, trunk = (b1, b2) if b1 in self._hand_bodies else (b2, b1)
                        return (
                            f"the {self.model.body(hand).name.split('_so101')[0]} would hit the arm's own {self.model.body(trunk).name}. "
                            "Use a position further from the base, or a different roll or pitch."
                        )
                    continue
                other = g2 if g1 == self._table_geom else g1
                body = int(self.model.geom_bodyid[other])
                if body in (self._base_body, self._shoulder_body):
                    continue  # the base stands on the table
                return (
                    f"the {self.model.body(body).name} would hit the table "
                    f"(by {-c.dist * 1000:.0f} mm). Use a larger z, or a steeper pitch."
                )
        return None

    def lowest_point(self, q: np.ndarray) -> float:
        """Height (m) of the lowest point of the gripper above the table plane z = table_z."""
        with self._lock:
            self.data.qpos[self._qadr] = np.asarray(q, dtype=float)
            mujoco.mj_kinematics(self.model, self.data)
            low = math.inf
            for body in ("gripper", "moving_jaw_so101_v1"):
                bid = self.model.body(body).id
                for g in range(self.model.ngeom):
                    if self.model.geom_bodyid[g] != bid or self.model.geom_group[g] != 3:
                        continue
                    mid = self.model.geom_dataid[g]
                    a, n = self.model.mesh_vertadr[mid], self.model.mesh_vertnum[mid]
                    verts = self.model.mesh_vert[a : a + n].astype(np.float64)
                    zrow = self.data.geom_xmat[g].reshape(3, 3)[2]
                    low = min(low, float(self.data.geom_xpos[g][2] + np.einsum("ij,j->i", verts, zrow).min()))
            return low - self.table_z
