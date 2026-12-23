"""High-level, safety-checked control of the arm. Identical for simulation and real hardware.

Every motion goes through `Robot._run_path`, which
  * validates the whole path first (joint limits, no part of the arm below the table),
  * streams smoothly interpolated joint targets at a limited speed,
  * aborts when the STOP event is set or the arm does not follow (blocked/overloaded).
"""

from __future__ import annotations

import logging
import math
import threading
import time
from contextlib import contextmanager
from dataclasses import dataclass, field

import numpy as np

from .backends.base import Backend
from .kinematics import FIXED_JAW_OFFSET, MAX_GRASP_WIDTH, Kinematics, KinematicsError, gripper_to_percent, gripper_to_rad, width_to_percent
from .model import JOINTS

log = logging.getLogger(__name__)

class RobotError(Exception):
    """A motion was refused or failed. The message is meant to be read by the agent."""


class Blocked(RobotError):
    """The arm ran into something (or a motor gave up) and stands where it was stopped."""


class Stopped(RobotError):
    """The STOP button was pressed."""


@dataclass
class Limits:
    max_speed_deg_s: float = 70.0  # peak joint speed at speed=1.0
    max_speed_factor: float = 1.5
    min_z: float = 0.004  # lowest allowed TCP height above the table (m)
    max_radius: float = 0.46  # TCP must stay within this distance from the base (m)
    max_z: float = 0.45
    table_z: float = 0.0  # height of the work surface relative to the bottom of the base (m)
    floor_margin: float = 0.0  # extra clearance between arm and table (m)
    default_grip_force: float = 0.35
    max_grip_force: float = 0.8
    stall_deg: float = 4.0  # a joint this far from its target after settling counts as blocked
    warn_temp_c: float = 60.0
    max_temp_c: float = 68.0
    # allowed box for the TCP in the robot frame, e.g. to keep away from a wall or a monitor
    box: dict = field(default_factory=lambda: {"x": [-0.10, 0.46], "y": [-0.40, 0.40]})


# Top-down grasp: how far the fixed jaw stays clear of the object's side while descending, and how much
# wider than the object the gripper opens. Generous, because the fingers lean over the object when the
# gripper cannot point straight down (far reach), and the object's measured position is a few mm off.
JAW_CLEARANCE = 0.008
OPEN_EXTRA = 0.030

POSES_DEG = {
    # arm folded on itself, safe to switch the motors off
    "rest": [0.0, -98.0, 95.0, 52.0, 0.0],
    # folded back so that the cameras have a free view of the table
    "home": [0.0, -75.0, 60.0, 80.0, 0.0],
    # like home, but turned to the robot's left: the area in front of the base is completely free
    "side": [-90.0, -75.0, 60.0, 80.0, 0.0],
}


class Robot:
    DT = 0.02  # s, command period
    # The servos are plain P controllers: under gravity they stop short of the commanded angle, up to
    # 3 deg, which is more than 1 cm at the gripper when the arm reaches out. After a motion the command
    # is therefore nudged until the measured angles match the target (`_trim`, kept for the next motion).
    SQUEEZE = math.radians(12.0)  # how far beyond the contact the jaws are commanded when they hold something
    MAX_TRIM = math.radians(4.0)
    TRIM_TOLERANCE = math.radians(0.2)

    def __init__(self, backend: Backend, limits: Limits | None = None):
        self.backend = backend
        self.limits = limits or Limits()
        self.kin = Kinematics(backend.joint_limits, table_z=self.limits.table_z)
        self.stop_event = threading.Event()
        self._stops = 0  # how often STOP was pressed
        self._local = threading.local()  # per calling thread: see command() and go_pose()
        self._motion = threading.Lock()
        self._target: np.ndarray | None = None
        self._trim = np.zeros(6)  # command = target + trim
        self.last_trim_error = 0.0  # rad, largest joint error left after the last motion
        self._grip_force = self.limits.default_grip_force
        self.holding = False
        self._grasp_plan: dict | None = None  # set by approach(), used by grasp()
        self._grip_goal = 0.0  # where the last gripper command wanted the jaws (rad)
        self._squeezed_at = 0.0  # when the grip was last tightened
        self._held_offset: float | None = None  # how far the centre of the held object is from the TCP, towards the fixed jaw
        # shoulder_pan (deg) of the folded poses 'home' and 'rest'. -90 folds the arm to the robot's left,
        # which keeps it off something that lies in front of the base (a chess board).
        self.park_pan = 0.0
        # TCP height (m) above everything that stands in front of the base (chess pieces), or None if nothing does.
        # Folding the arm away starts with going straight up to it, whoever asks: the idle timer, "Motors off", Claude.
        self.clear_height: float | None = None
        self.moving_time = 0.0  # seconds spent moving (for the task summary)
        self.last_motion_end = time.monotonic()
        self.busy = False
        self._notice: str | None = None

    @contextmanager
    def command(self):
        """One command of the agent (a tool call, a piece of its code), run by the calling thread.

        A STOP ends it for good: code that is still running when STOP is released - because it was waiting, or
        because it caught the error - cannot move the arm any more. What the operator starts afterwards can.
        """
        self._local.stops = self._stops
        try:
            yield
        finally:
            self._local.stops = None

    # ------------------------------------------------------------------ notices for the agent
    def notify(self, text: str) -> None:
        """Remember something the agent must be told with its next tool result."""
        self._notice = text

    def take_notice(self) -> str | None:
        note, self._notice = self._notice, None
        return note

    def auto_park(self, idle_s: float) -> bool:
        """Fold an idle, extended arm back to the home pose to protect the motors from overheating."""
        if idle_s <= 0 or self.busy or not self.backend.torque_on or self.stop_event.is_set():
            return False
        if time.monotonic() - self.last_motion_end < idle_s:
            return False
        if self._folded(self.joints()):
            return False
        try:
            self.home(speed=0.6)
        except RobotError:
            self.last_motion_end = time.monotonic()
            return False
        self.notify(
            "While you were thinking, the arm was idle for a long time and was automatically moved to the 'home' pose "
            "to keep the motors from overheating. The gripper was not changed. Re-check the arm state before the next motion."
        )
        return True

    # ------------------------------------------------------------------ state
    def joints(self) -> np.ndarray:
        return self.backend.read_joints()

    def state(self) -> dict:
        """Current state of the arm (angles in degrees, lengths in metres)."""
        q = self.joints()
        pose = self.kin.fk(q)
        health = self.backend.read_health()
        out = {
            "mode": self.backend.name,
            "motors_on": self.backend.torque_on,
            "tcp": pose.as_dict(),
            "tip": [round(float(v), 4) for v in self.kin.tip(q)],  # tip of the fixed jaw
            "gripper_percent": round(float(gripper_to_percent(q[5])), 1),
            "holding_object": self._still_holding(q),
            "jaw_yaw_deg": round(self.kin.jaw_yaw(q), 1),
            "joints_deg": {n: round(math.degrees(v), 1) for n, v in zip(JOINTS[:5], q)},
            "gripper_clearance_m": round(self.kin.lowest_point(q), 3),
            "stopped": self.stop_event.is_set(),
        }
        if health:
            out["health"] = health
        return out

    def _still_holding(self, q: np.ndarray) -> bool:
        """Whether an object is in the gripper, as far as the jaws can tell (see _grip_step)."""
        if not self.holding:
            return False
        free = self.backend.torque_on and not self.stop_event.is_set() and self._motion.acquire(blocking=False)
        try:
            return self._grip_step(q, free) != "gone"
        finally:
            if free:
                self._motion.release()

    def _grip_step(self, q: np.ndarray, may_move: bool) -> str:
        """Look at the grip once: 'firm', 'gone' or 'following'.

        After a grasp the jaws are commanded a little beyond where the object stopped them, never towards
        "fully closed" against it. An object counts as held while it keeps them away from that command. When
        they get there, either the object is gone or it has given way (soft, or round and sliding to a narrower
        place) - and then it is held with almost no force, because the force comes from the gap between where
        the jaws are and where they are told to be. So the command follows the jaws, a step at a time: a held
        object stops them again, with a firm grip; without one they end up closed, and only then is it 'gone'.
        """
        if not self.holding or self._target is None:
            return "gone"
        if time.monotonic() - self._squeezed_at < 0.3:
            return "following"  # the jaws are still reacting to the last step
        gap = q[5] - self._target[5]
        if gap >= self.SQUEEZE / 2:
            return "firm"
        if self._target[5] <= self._grip_goal + 1e-6:  # commanded all the way
            if gap >= math.radians(3.0):
                return "firm"  # something thin
            self.holding = False
            return "gone"
        if may_move:
            cmd = self._target.copy()
            cmd[5] = max(self._grip_goal, float(q[5]) - self.SQUEEZE)
            self._send(cmd)
            self._squeezed_at = time.monotonic()
        return "following"

    def _settle_grip(self, locked: bool = False, timeout: float = 4.0) -> None:
        """Wait until it is certain whether the gripper holds something. locked: the caller holds the motion lock."""
        t0 = time.monotonic()
        while self.holding and time.monotonic() - t0 < timeout:
            self._check_stop()
            if locked:
                state = self._grip_step(self.joints(), True)
            elif self._motion.acquire(timeout=1.0):
                try:
                    state = self._grip_step(self.joints(), self.backend.torque_on)
                finally:
                    self._motion.release()
            else:
                break
            if state != "following":
                break
            time.sleep(0.1)

    def check_hold(self) -> bool:
        """Whether the gripper holds an object. Takes up to a few seconds if the jaws have to find out by closing further."""
        if self.backend.torque_on and not self.stop_event.is_set():
            self._settle_grip()
        return self._still_holding(self.joints())

    # ------------------------------------------------------------------ power / stop
    def _folded(self, q: np.ndarray) -> bool:
        """Whether the arm is folded close to the base, where holding it costs the motors little.

        Only the two joints that carry the arm count. The wrist does not: the arm that was set down
        for switching off has its wrist lowered onto the table, well away from the 'rest' pose.
        """
        return any(float(np.max(np.abs(q[1:3] - self._pose(name)[1:3]))) < math.radians(12.0) for name in POSES_DEG)

    def motors_on(self) -> dict:
        """Switch the motors on; the arm holds the pose it is in. A STOP that is active stays active."""
        if not self._motion.acquire(blocking=False):
            return self.state()  # a motion is running, so the motors are on: its target is not to be touched
        try:
            self.last_motion_end = time.monotonic()  # the idle time counts from switching on, not from the last motion before
            q = self._measured()
            self._target = q.copy()
            self._trim[:] = 0.0
            self._forget_grip(q)
            self.backend.set_gripper_force(self._grip_force)
            self.backend.write_joints(q)
            self.backend.set_torque(True)
        finally:
            self._motion.release()
        return self.state()

    def _measured(self) -> np.ndarray:
        """The measured joint angles, fit to be a target: jaws pressed shut or opened by hand may stand just outside the model's range."""
        q = self.joints()
        q[5] = float(np.clip(q[5], self.kin.limits[5, 0], self.kin.limits[5, 1]))
        return q

    def _forget_grip(self, q: np.ndarray) -> None:
        """With the motors off nothing is held, and whatever was planned with the object is void. The jaws stay where they are."""
        self.holding = False
        self._held_offset = None
        self._grasp_plan = None
        self._grip_goal = float(q[5])

    def motors_off(self, park: bool = True) -> dict:
        """Switch the motors off. With park=True the arm first folds into the rest pose.

        If it cannot (STOP is active, the way is blocked), the motors stay on and the reason is raised: an arm
        that is switched off where it stands drops. park=False switches off at once, whatever the pose.
        """
        if park and self.backend.torque_on:
            if self.stop_event.is_set():
                raise RobotError("STOP is active, so the arm cannot be parked before the motors go off. Release STOP first, or switch off without parking.")
            try:
                self.rest()
                try:
                    self._settle()
                except Stopped:
                    raise
                except RobotError:
                    pass  # folded is good enough
            except RobotError as e:
                raise RobotError(f"The arm could not be parked, so the motors are still on. {e}") from None
        self.backend.set_torque(False)
        self._target = None
        self._forget_grip(self.joints())
        return self.state()

    def _settle(self) -> None:
        """Lower the folded gripper to just above the table, so the arm hardly drops when the motors go off."""
        cur = self._current_target()
        margin = self.limits.floor_margin
        best, height = None, self.kin.lowest_point(cur)
        for step in range(1, 21):
            q = cur.copy()
            q[3] = cur[3] + math.radians(2.0 * step)
            low = self.kin.lowest_point(q)
            if low >= height or low < margin + 0.008 or self.kin.check(q, margin) is not None:
                break
            best, height = q, low
        if best is not None:
            self._run_path([best], 0.4)

    def stop(self) -> None:
        """Abort the running motion and refuse new ones until `clear_stop()`. The arm holds its position."""
        again = self.stop_event.is_set()
        self.stop_event.set()
        self._stops += 1
        if self._target is not None:
            # the jaws keep their command, but from now on they do not close further on their own (see _grip_step),
            # not even after the stop is released: whatever made the operator press STOP may be between them
            self._grip_goal = max(self._grip_goal, float(self._target[5]))
        # An arm at rest is told to stay where it really is, which also takes back whatever it was still pressing
        # with. Once only: it gives a little under its own weight each time, and STOP may be pressed repeatedly.
        if self.backend.torque_on and not self.busy and not again:
            try:
                self._hold()
            except Exception:  # noqa: BLE001 - e.g. the arm does not answer: STOP is set all the same
                log.exception("STOP: could not tell the arm to hold its position")

    def clear_stop(self) -> None:
        self.stop_event.clear()

    def _hold(self) -> None:
        q = self._measured()
        if self._target is not None:
            # Keep squeezing a held object - but jaws that were stopped on their way to "closed" must not go on
            # pressing with all they have: they get the command a held object gets, a little beyond where they are.
            q[5] = max(float(self._target[5]), float(q[5]) - self.SQUEEZE)
            self._grip_goal = max(self._grip_goal, float(q[5]))
        self._target = q
        self._trim[:] = 0.0
        self.backend.write_joints(q)

    # ------------------------------------------------------------------ motions
    def move_joints(self, speed: float = 1.0, **angles_deg: float) -> dict:
        """Move single joints to absolute angles in degrees, e.g. move_joints(shoulder_pan=20, wrist_roll=90)."""
        cur = self._current_target()
        goal = cur.copy()
        for name, deg in angles_deg.items():
            if name not in JOINTS[:5]:
                raise RobotError(f"unknown joint {name!r}; joints are {', '.join(JOINTS[:5])} (use gripper() for the gripper)")
            goal[JOINTS.index(name)] = math.radians(float(deg))
        if not np.all(np.isfinite(goal)):
            raise RobotError("Joint angles must be numbers.")
        self._run_path([goal], speed, workspace=True)
        return self.state()

    def move_to(self, x: float, y: float, z: float, pitch: float | None = None, roll: float | None = None, speed: float = 1.0, linear: bool = False) -> dict:
        """Move the TCP (point between the jaw tips) to x, y, z in metres.

        pitch: gripper angle below horizontal in degrees (90 = straight down, 0 = horizontal).
               None chooses the feasible pitch closest to straight down.
        roll:  wrist_roll joint angle in degrees; None keeps the current one.
        linear=True moves the TCP on a straight line (for approaching/retreating), otherwise
        the joints are interpolated, which is faster but moves the TCP on an arc.
        """
        cur = self._current_target()
        roll = math.degrees(cur[4]) if roll is None else float(roll)
        self._check_target(x, y, z)
        try:
            if linear:
                path = self._linear_path(cur, np.array([x, y, z], dtype=float), pitch, roll)
            else:
                q = self._ik(x, y, z, pitch, roll, cur)
                path = [np.r_[q, cur[5]]]
        except KinematicsError as e:
            raise RobotError(str(e)) from None
        self._run_path(path, speed, workspace=True)
        return self.state()

    def move_rel(self, dx: float = 0.0, dy: float = 0.0, dz: float = 0.0, speed: float = 1.0) -> dict:
        """Move the TCP on a straight line by (dx, dy, dz) metres. Keeps roll, and the pitch where possible."""
        cur = self._current_target()
        pose = self.kin.fk(cur)
        target = np.array([pose.x + dx, pose.y + dy, pose.z + dz], dtype=float)
        self._check_target(*target)
        try:
            try:
                path = self._linear_path(cur, target, pose.pitch, pose.roll)
            except KinematicsError:  # the pitch cannot be kept all the way (e.g. lifting high): let it change gradually
                path = self._linear_path(cur, target, None, pose.roll)
        except KinematicsError as e:
            raise RobotError(str(e)) from None
        self._run_path(path, speed, workspace=True)
        return self.state()

    def _pose(self, name: str) -> np.ndarray:
        deg = list(POSES_DEG[name])
        if name in ("home", "rest"):
            deg[0] = self.park_pan
        return np.radians(deg)

    def go_pose(self, name: str, speed: float = 1.0) -> dict:
        if name not in POSES_DEG:
            raise RobotError(f"unknown pose {name!r}; available: {', '.join(POSES_DEG)}")
        # folding the arm away is what overheated motors need: these two poses are not refused for the heat
        self._local.hot_ok = name in ("home", "rest")
        try:
            self._rise_clear(speed)
            cur = self._current_target()
            goal = np.r_[self._pose(name), cur[5]]
            lo, hi = self.kin.limits[:5, 0] + 0.03, self.kin.limits[:5, 1] - 0.03
            goal[:5] = np.clip(goal[:5], lo, hi)
            path = [*self._leave_low_pose(cur, goal), goal]
            self._run_path(path, speed)
        finally:
            self._local.hot_ok = False
        return self.state()

    def _rise_clear(self, speed: float) -> None:
        """Lift the gripper straight up out of what stands around it, before the arm turns away (see clear_height)."""
        if self.clear_height is None or self.kin.fk(self._current_target()).x <= 0.10:
            return
        self.rise_to(self.clear_height, speed)

    def rise_to(self, z: float, speed: float = 1.0) -> bool:
        """Go straight up to height z, or as far towards it as the arm can from here. True if z was reached.

        A lift that is refused is tried less high. One that is blocked is not tried again: Blocked is raised.
        """
        for part in (1.0, 0.7, 0.4):
            dz = z - self.kin.fk(self._current_target()).z
            if dz <= 0.005:
                return True
            try:
                self.move_rel(dz=part * dz, speed=speed)
                return part == 1.0
            except (Blocked, Stopped):
                raise
            except RobotError:
                self._require_ready()  # only "out of reach" is worth another try, not hot or switched-off motors
        return False

    def _leave_low_pose(self, cur: np.ndarray, goal: np.ndarray) -> list[np.ndarray]:
        """Waypoints to insert before `goal` when the gripper is close to the table.

        Going straight to a folded pose can sweep the gripper over the table or press it down.
        Several ways of lifting it first are tried; the first one on which the gripper never
        comes closer to the table than it is now (or than 2 cm) is used.
        """
        if self.kin.fk(cur).z >= 0.10:
            return []
        lo, hi = self.kin.limits[:5, 0] + 0.03, self.kin.limits[:5, 1] - 0.03
        candidates: list[list[np.ndarray]] = []
        if cur[1] > math.radians(-20.0):  # reaching forward: pull the shoulder back first
            mid = cur.copy()
            mid[1] = float(np.clip(math.radians(-20.0), lo[1], hi[1]))
            candidates.append([mid])
        mid = cur.copy()  # folded (e.g. the rest pose): open the elbow first, that lifts the gripper
        mid[2] = goal[2]
        mid[:5] = np.clip(mid[:5], lo, hi)  # a waypoint has to lie inside the joint limits
        candidates += [[mid], []]
        floor = min(self.kin.lowest_point(cur), 0.02) - 0.001
        for mids in candidates:
            if any(self.kin.check(m, self.limits.floor_margin) for m in mids):
                continue
            if self._lowest_on_path([cur, *mids, goal]) >= floor:
                return mids
        return []  # nothing better: _validate decides whether the direct way is allowed

    def _lowest_on_path(self, knots: list[np.ndarray]) -> float:
        lowest = math.inf
        for a, b in zip(knots[:-1], knots[1:]):
            steps = max(1, int(np.max(np.abs(b[:5] - a[:5])) / math.radians(2.0)))
            for i in range(1, steps + 1):
                lowest = min(lowest, self.kin.lowest_point(a + (b - a) * (i / steps)))
        return lowest

    def home(self, speed: float = 1.0) -> dict:
        """Fold the arm back so the cameras see the whole table."""
        return self.go_pose("home", speed)

    def rest(self, speed: float = 1.0) -> dict:
        """Fold the arm into its rest pose (little load on the motors)."""
        return self.go_pose("rest", speed)

    # ------------------------------------------------------------------ gripper
    def gripper(self, percent: float = 0.0, force: float | None = None, width: float | None = None) -> dict:
        """Open/close the gripper: 100 = fully open, 0 = closed. force 0..1 limits the squeezing force.

        Instead of percent, `width` (metres) sets the gap between the jaws (up to about 0.065).

        Returns the reached opening and `holding_object` (True when the jaws were stopped by
        something before reaching the requested opening).
        """
        self._require_ready()
        if width is not None:
            percent = width_to_percent(width)
        if not math.isfinite(percent) or (force is not None and not math.isfinite(force)):
            raise RobotError("The gripper opening and the force must be numbers.")
        percent = float(min(100.0, max(0.0, percent)))
        # a force given for one grasp does not stay for the next
        self._grip_force = float(min(self.limits.max_grip_force, max(0.05, self.limits.default_grip_force if force is None else force)))
        with self._motion:
            self.busy = True
            try:
                self.holding = False  # until this command has shown otherwise (also if it is cut short)
                self.backend.set_gripper_force(self._grip_force)
                cur = self._current_target()
                start, goal = cur[5], gripper_to_rad(percent)
                duration = max(0.25, abs(goal - start) / math.radians(200.0))
                t0 = time.monotonic()
                while True:
                    s = min(1.0, (time.monotonic() - t0) / duration)
                    cur[5] = start + (goal - start) * s
                    self._send(cur)
                    if s >= 1.0:
                        break
                    time.sleep(self.DT)
                # wait until the jaws stand still
                last, still_since, t1 = self.joints()[5], time.monotonic(), time.monotonic()
                while time.monotonic() - t1 < 1.5:
                    time.sleep(0.05)
                    self._check_stop()
                    now = self.joints()[5]
                    if abs(now - last) > math.radians(0.4):
                        last, still_since = now, time.monotonic()
                    elif time.monotonic() - still_since > 0.25:
                        break
                reached = self.joints()[5]
                # stopped short of the commanded opening = something is between the jaws; this also holds when the
                # command opens them a little and the object still keeps them further apart
                blocked = gripper_to_percent(reached) - percent > 4.0
                self.holding = bool(blocked)
                self._grip_goal = goal
                if blocked:
                    # do not keep pushing towards "fully closed": squeeze only a little beyond the contact
                    cur[5] = max(goal, reached - self.SQUEEZE)
                    self._send(cur)
                    self._squeezed_at = time.monotonic()
                    self._settle_grip(locked=True)
                self.moving_time += time.monotonic() - t0
                self.last_motion_end = time.monotonic()
            finally:
                self.busy = False
        return {"gripper_percent": round(float(gripper_to_percent(self.joints()[5])), 1), "holding_object": self.holding}

    def open_gripper(self, percent: float = 40.0) -> dict:
        return self.gripper(percent)

    def close_gripper(self, force: float | None = None) -> dict:
        return self.gripper(0.0, force)

    # ------------------------------------------------------------------ convenience
    def roll_for_yaw(self, x: float, y: float, z: float, yaw: float, pitch: float = 90.0) -> float:
        """Wrist roll (deg) at which the jaws close along the table direction `yaw` (deg) for a grasp at (x, y, z).

        yaw is measured in the table plane from the x axis towards the y axis. The jaws are symmetric,
        so yaw and yaw + 180 are the same grasp; the smaller wrist rotation is returned, or the other
        one if the wrist cannot turn that far on this arm.
        """
        try:
            q0, pitch = self.kin.ik_auto(x, y, z, 0.0, prefer=pitch)
            base = self.kin.jaw_yaw(q0)
            sign = 1.0 if ((self.kin.jaw_yaw(self.kin.ik(x, y, z, pitch, 10.0, q0)) - base + 180.0) % 360.0 - 180.0) > 0 else -1.0
        except KinematicsError as e:
            raise RobotError(str(e)) from None
        roll = sign * ((yaw - base + 90.0) % 180.0 - 90.0)
        lo, hi = (math.degrees(v) for v in self.kin.limits[4])
        if roll > hi and roll - 180.0 >= lo:
            roll -= 180.0
        elif roll < lo and roll + 180.0 <= hi:
            roll += 180.0
        return roll

    def pick(self, x: float, y: float, z: float = 0.016, width: float = 0.03, roll: float = 0.0, force: float | None = None, lift: float = 0.05, yaw: float | None = None, clearance: float | None = None, pitch: float = 90.0, jaw_offset: float | None = None, speed: float = 1.0) -> dict:
        """Top-down grasp of an object whose centre is at (x, y) and that is `width` wide between the jaws.

        Opens the gripper a little wider than the object, approaches from above, descends until
        the TCP is at height z, closes and lifts by `lift`. The jaws close along the table direction
        `yaw` (deg, from the x axis towards y) if given, otherwise as set by the wrist `roll`.
        Check `holding_object` in the result.

        clearance: gap (m) left between each jaw and the object while descending. The default is generous;
        pass a small value (e.g. 0.005) for objects that stand close to others and whose position is known well.
        pitch: preferred gripper pitch (deg); the feasible pitch closest to it is used.
        jaw_offset: distance (m) from the TCP to where the fixed jaw touches this object, if known precisely
                    (it depends on how deep the object sits between the jaws). place() then puts the centre
                    of the object, not the TCP, on its target.
        speed: factor for all motions of the grasp (the descent and the lift run at 0.6 of it).
        """
        g = self._prepare_grasp(x, y, z, width, roll, yaw, clearance, pitch, jaw_offset, lift)
        self.move_to(g["x"], g["y"], g["z_above"], pitch=g["pitch_above"], roll=g["roll"], speed=speed)
        return self._close_and_lift(g, force, speed)

    def approach(self, x: float, y: float, z: float = 0.016, width: float = 0.03, roll: float = 0.0, yaw: float | None = None, height: float = 0.03, lift: float = 0.05, clearance: float | None = None, pitch: float = 90.0, jaw_offset: float | None = None, speed: float = 1.0) -> dict:
        """First half of a careful grasp: like pick(), but stop with the open gripper `height` above the grasp height.

        Look through the gripper camera then: the object must lie between the two jaws. Correct with
        move_rel(dx, dy) if it does not, and finish with grasp(). Worth the extra step whenever the position
        of the object is known only to a centimetre or so.
        """
        g = self._prepare_grasp(x, y, z, width, roll, yaw, clearance, pitch, jaw_offset, lift)
        self.move_to(g["x"], g["y"], g["z_above"], pitch=g["pitch_above"], roll=g["roll"], speed=speed)
        if 0.0 < height < g["z_above"] - z:
            try:
                p = self.kin.ik_auto(g["x"], g["y"], z + height, g["roll"], prefer=g["pitch"], seed=self._current_target())[1]
            except KinematicsError as e:
                raise RobotError(str(e)) from None
            self.move_to(g["x"], g["y"], z + height, pitch=p, roll=g["roll"], speed=0.6 * speed, linear=True)
        self._grasp_plan = g
        return self.state()

    def grasp(self, force: float | None = None, speed: float = 1.0) -> dict:
        """Second half of a careful grasp: straight down from where the TCP is now, close, lift (see approach())."""
        g = self._grasp_plan
        if g is None:
            raise RobotError("There is no grasp to finish: call approach(x, y, ...) first.")
        pose = self.kin.fk(self._current_target())
        if math.hypot(pose.x - g["x"], pose.y - g["y"]) > 0.05:
            self._grasp_plan = None
            raise RobotError("The arm has moved more than 5 cm away from where approach() left it. Call approach() again.")
        cur = self._current_target()
        try:
            pitch = self.kin.ik_auto(pose.x, pose.y, g["z"], g["roll"], prefer=g["pitch"], seed=cur)[1]
            z_above, pitch_above = self._approach(pose.x, pose.y, g["z"], g["lift"], pitch, g["roll"], cur)
        except KinematicsError as e:
            raise RobotError(str(e)) from None
        return self._close_and_lift({**g, "x": pose.x, "y": pose.y, "pitch": pitch, "z_above": z_above, "pitch_above": pitch_above}, force, speed)

    def _prepare_grasp(self, x: float, y: float, z: float, width: float, roll: float, yaw: float | None, clearance: float | None, pitch: float, jaw_offset: float | None, lift: float) -> dict:
        """Open the gripper for an object and work out where the TCP has to go to grasp it."""
        self._grasp_plan = None
        if width > MAX_GRASP_WIDTH:
            raise RobotError(f"The gripper can only grasp objects up to {MAX_GRASP_WIDTH * 1000:.0f} mm wide (requested {width * 1000:.0f} mm).")
        opening = width + OPEN_EXTRA if clearance is None else width + 2 * clearance
        side = JAW_CLEARANCE if clearance is None else clearance
        # The fixed jaw is only 12 mm from the TCP: shift the hand so that it clears the object;
        # the moving jaw then pushes the object against the fixed jaw.
        if clearance is None:
            shift = max(0.0, width / 2 - FIXED_JAW_OFFSET) + min(side, max(0.002, (MAX_GRASP_WIDTH - width) / 2))
        else:  # exact: the fixed jaw passes `clearance` from the object's side (negative shift for thin objects)
            shift = width / 2 - (FIXED_JAW_OFFSET if jaw_offset is None else jaw_offset) + side
        cur = self._current_target()
        try:
            gx, gy = x, y
            # The wrist roll for a jaw direction depends on where the hand is, and the hand is shifted along
            # that direction: work it out at the shifted point (twice is enough, the shift is small).
            lo, hi = (math.degrees(v) for v in self.kin.limits[4])
            for i in range(4 if yaw is not None else 1):
                if yaw is not None:
                    r = self.roll_for_yaw(gx, gy, z, yaw, pitch)
                    if i:  # the same grasp half a turn on would put the hand on the other side: stay with the first choice
                        r = min((v for v in (r, r - 180.0, r + 180.0) if lo <= v <= hi), key=lambda v: abs(v - roll))
                    roll = r
                axis = self.kin.jaw_axis(self.kin.ik_auto(gx, gy, z, roll, prefer=pitch, seed=cur)[0])
                gx, gy = x - shift * axis[0], y - shift * axis[1]
            pitch = self.kin.ik_auto(gx, gy, z, roll, prefer=pitch, seed=cur)[1]
            z_above, pitch_above = self._approach(gx, gy, z, lift, pitch, roll, cur)
        except KinematicsError as e:
            raise RobotError(str(e)) from None
        self._check_target(gx, gy, z)
        # only now, with a grasp that can be reached: opening the gripper lets go of whatever it holds
        self.gripper(width_to_percent(min(MAX_GRASP_WIDTH, opening)))
        return {"x": gx, "y": gy, "z": z, "pitch": pitch, "roll": roll, "z_above": z_above, "pitch_above": pitch_above, "lift": lift, "width": width, "jaw_offset": jaw_offset}

    def _close_and_lift(self, g: dict, force: float | None, speed: float) -> dict:
        self._grasp_plan = None
        self.move_to(g["x"], g["y"], g["z"], pitch=g["pitch"], roll=g["roll"], speed=0.6 * speed, linear=True)
        grip = self.gripper(0.0, force)
        self.move_to(g["x"], g["y"], g["z_above"], pitch=g["pitch_above"], roll=g["roll"], speed=0.6 * speed, linear=True)
        time.sleep(0.15)
        self.check_hold()
        state = self.state()
        self._held_offset = g["jaw_offset"] - g["width"] / 2 if (g["jaw_offset"] is not None and state["holding_object"]) else None
        return {**grip, **state}  # holding_object as it is after the lift

    def _approach(self, x: float, y: float, z: float, lift: float, pitch: float, roll: float, seed: np.ndarray) -> tuple[float, float]:
        """Height and pitch of the point above (x, y, z) from which to descend.

        Prefers the pitch of the low point; near the edge of the workspace the arm cannot stay
        that steep higher up, so the pitch may change during the descent, or the lift is reduced.
        """
        last: KinematicsError | None = None
        for h in (lift, lift * 0.6, 0.02):
            try:
                return z + h, self.kin.ik_auto(x, y, z + h, roll, prefer=pitch, seed=seed)[1]
            except KinematicsError as e:
                last = e
        raise last

    def place(self, x: float, y: float, z: float = 0.018, roll: float | None = None, lift: float = 0.05, release: float | None = None, yaw: float | None = None, pitch: float = 90.0, speed: float = 1.0) -> dict:
        """Carry the held object to (x, y), lower the TCP to z, open the gripper and retreat upwards.

        If the object was taken with pick(..., jaw_offset=...), (x, y) is where its centre ends up: the object
        sits against the fixed jaw, not at the TCP, and that offset is allowed for.

        yaw: table direction (deg) along which the jaws should point at release, e.g. to align a box.
        release: gripper opening in percent after letting go (default: about 25 mm wider than before).
        pitch: preferred gripper pitch (deg). An object stands upright only if it is set down at the pitch
               at which it was grasped.
        speed: factor for all motions (lowering and retreating run at about half of it).
        """
        self._grasp_plan = None
        cur = self._current_target()
        if yaw is not None:
            roll = self.roll_for_yaw(x, y, z, yaw, pitch)
        elif roll is None:
            roll = math.degrees(cur[4])
        self._check_target(x, y, z)
        try:
            q, pitch = self.kin.ik_auto(x, y, z, roll, prefer=pitch, seed=cur)
            if self._held_offset is not None and self._still_holding(self.joints()):
                axis, off = self.kin.jaw_axis(q), self._held_offset
                try:
                    pitch = self.kin.ik_auto(x + off * axis[0], y + off * axis[1], z, roll, prefer=pitch, seed=cur)[1]
                    x, y = x + off * axis[0], y + off * axis[1]
                except KinematicsError:
                    pass  # at the very edge of the reach: do without the correction of a few millimetres
            z_above, pitch_above = self._approach(x, y, z, lift, pitch, roll, cur)
        except KinematicsError as e:
            raise RobotError(str(e)) from None
        self.move_to(x, y, z_above, pitch=pitch_above, roll=roll, speed=speed)
        self.move_to(x, y, z, pitch=pitch, roll=roll, speed=0.5 * speed, linear=True)
        self._held_offset = None
        now = gripper_to_percent(self.joints()[5])
        self.gripper(release if release is not None else min(100.0, now + 16.0))
        self.move_to(x, y, z_above, pitch=pitch_above, roll=roll, speed=0.6 * speed, linear=True)
        return self.state()

    # ------------------------------------------------------------------ internals
    def _require_ready(self) -> None:
        if self.stop_event.is_set():
            raise Stopped("STOP is active. The operator must release it before the arm can move again.")
        began = getattr(self._local, "stops", None)
        if began is not None and began != self._stops:
            raise Stopped("STOP was pressed while this command was running, so it cannot go on, although STOP has been released since. Wait for the operator.")
        if not self.backend.torque_on:
            raise RobotError("The motors are off. The operator has to switch them on in the app first.")
        temps = self.backend.read_health().get("temperature_c") or {}
        hot = {n: t for n, t in temps.items() if t is not None and t >= self.limits.max_temp_c}
        if hot and not getattr(self._local, "hot_ok", False):
            raise RobotError(f"Motor(s) too hot: {hot}. Let the arm cool down in the rest pose (go_pose 'rest' still works) before moving on.")

    def _check_stop(self) -> None:
        if self.stop_event.is_set():
            self._hold()
            raise Stopped("STOP was pressed: the motion was aborted and the arm holds its position.")

    def _current_target(self) -> np.ndarray:
        self._require_ready()
        if self._target is None:
            self._target = self._measured()
            self._trim[:] = 0.0
        return self._target.copy()

    def _send(self, q: np.ndarray) -> None:
        self._check_stop()
        self._target = q.copy()
        self.backend.write_joints(q + self._trim)

    def _trim_to(self, goal: np.ndarray) -> float:
        """Nudge the command until the arm really is at `goal`; returns the largest joint error left (rad).

        Only an error that gives way is corrected. If the arm does not follow two nudges in a row that
        push harder, it is resting against something (the table, an object): those nudges are taken back,
        never piled up. Nudges that take an earlier correction back are always allowed - a joint that
        carries less load than at the previous target needs less of it, and often gives way only slowly.
        """
        stall = math.radians(self.limits.stall_deg)
        accepted = self._trim.copy()  # the last trim the arm responded to
        before: np.ndarray | None = None
        pushed = False  # did the last nudge push harder on the joint that was furthest off?
        misses, err = 0, math.inf
        fresh = not np.any(self._trim[:5])
        for _ in range(14):
            time.sleep(0.12)
            e = goal[:5] - self.joints()[:5]
            err = float(np.max(np.abs(e)))
            if err > stall:
                if not fresh:
                    # The correction kept from the previous pose may be what is wrong here (the load can act the
                    # other way): take it back and look again before calling the arm blocked.
                    fresh, before, misses = True, None, 0
                    self._trim[:5] = 0.0
                    accepted = self._trim.copy()
                    self._send(goal)
                    continue
                break  # blocked: the caller reports it
            if before is not None:
                j = int(np.argmax(np.abs(before)))
                if pushed and abs(before[j]) - abs(e[j]) < 0.2 * abs(before[j]):
                    misses += 1
                    if misses >= 2:
                        self._trim[:] = accepted
                        self._send(goal)
                        break
                else:
                    misses, accepted = 0, self._trim.copy()
            if err < self.TRIM_TOLERANCE:
                break
            before = e
            j = int(np.argmax(np.abs(e)))
            old = self._trim[:5].copy()
            self._trim[:5] = np.clip(old + 0.7 * e, -self.MAX_TRIM, self.MAX_TRIM)
            # taking a correction back stops at zero; beyond that it is a push and has to prove itself
            self._trim[:5][old * self._trim[:5] < 0] = 0.0
            pushed = abs(self._trim[j]) > abs(old[j])
            self._send(goal)
        self.last_trim_error = err
        return err

    def _check_target(self, x: float, y: float, z: float) -> None:
        if not all(math.isfinite(float(v)) for v in (x, y, z)):
            raise RobotError(f"Target x={x} y={y} z={z} is not a position.")
        lim = self.limits
        z_rel = z - lim.table_z
        if z_rel < lim.min_z:
            raise RobotError(f"z={z:.3f} is too low: the TCP must stay at least {lim.min_z * 1000:.0f} mm above the table (z >= {lim.table_z + lim.min_z:.3f}).")
        if z_rel > lim.max_z or math.hypot(x, y) > lim.max_radius:
            raise RobotError(f"Target x={x:.3f} y={y:.3f} z={z:.3f} is outside the workspace (radius <= {lim.max_radius} m, z <= {lim.max_z} m).")
        (x0, x1), (y0, y1) = lim.box["x"], lim.box["y"]
        if not (x0 <= x <= x1 and y0 <= y <= y1):
            raise RobotError(f"Target x={x:.3f} y={y:.3f} is outside the allowed area x in [{x0}, {x1}], y in [{y0}, {y1}].")

    def _ik(self, x: float, y: float, z: float, pitch: float | None, roll: float, seed: np.ndarray) -> np.ndarray:
        if pitch is None:
            return self.kin.ik_auto(x, y, z, roll, seed=seed)[0]
        return self.kin.ik(x, y, z, float(pitch), roll, seed)

    def _linear_path(self, cur: np.ndarray, goal: np.ndarray, pitch: float | None, roll: float) -> list[np.ndarray]:
        start = self.kin.fk(cur)
        p0 = np.array([start.x, start.y, start.z])
        if pitch is None:
            pitch = self.kin.ik_auto(*goal, roll, prefer=start.pitch, seed=cur)[1]
        n = max(2, int(np.linalg.norm(goal - p0) / 0.01) + 1)
        path, seed = [], cur
        for i in range(1, n + 1):
            s = i / n
            p = p0 + (goal - p0) * s
            q = self.kin.ik(p[0], p[1], p[2], start.pitch + (pitch - start.pitch) * s, start.roll + (roll - start.roll) * s, seed)
            seed = np.r_[q, cur[5]]
            path.append(seed)
        return path

    def _outside(self, q: np.ndarray) -> str | None:
        """Where the TCP is if it is outside the allowed area (5 mm of tolerance), else None. The table is not this check's business."""
        lim, pose, slack = self.limits, self.kin.fk(q), 0.005
        (x0, x1), (y0, y1) = lim.box["x"], lim.box["y"]
        inside = (
            x0 - slack <= pose.x <= x1 + slack
            and y0 - slack <= pose.y <= y1 + slack
            and math.hypot(pose.x, pose.y) <= lim.max_radius + slack
            and pose.z - lim.table_z <= lim.max_z + slack
        )
        return None if inside else f"x={pose.x:.3f} y={pose.y:.3f} z={pose.z:.3f}"

    def _validate(self, start: np.ndarray, path: list[np.ndarray], workspace: bool = False) -> None:
        margin = self.limits.floor_margin
        start_ok = self.kin.check(start, margin) is None
        # The allowed area holds for the whole way, not only for where a motion ends: joints that turn sweep the
        # gripper on an arc. An arm that is outside already (a folded pose can be) may always move back in.
        watch = workspace and self._outside(start) is None
        # A start pose that the model does not allow is tolerated (the real rest pose lies a little
        # beyond the model's joint limits), but only for motions that lead out of it: until the
        # path is in the allowed range, the gripper must not come closer to the table.
        floor = min(self.kin.lowest_point(start), margin + 0.02) - 0.001
        prev = start
        for goal in path:
            steps = max(1, int(np.max(np.abs(goal[:5] - prev[:5])) / math.radians(3.0)))
            for i in range(1, steps + 1):
                q = prev + (goal - prev) * (i / steps)
                if watch and (where := self._outside(q)):
                    box = self.limits.box
                    raise RobotError(
                        f"Motion refused: {'it ends' if (i == steps and goal is path[-1]) else 'on the way the gripper would be'} at {where}, outside the "
                        f"allowed area (x {box['x'][0]} to {box['x'][1]}, y {box['y'][0]} to {box['y'][1]}, within {self.limits.max_radius} m of the base, "
                        f"z up to {self.limits.table_z + self.limits.max_z:.2f}). Go via an intermediate position."
                    )
                problem = self.kin.check(q, margin)
                if problem and not start_ok and i < steps and self.kin.lowest_point(q) < floor:
                    raise RobotError(
                        "Motion refused: it would press the gripper towards the table while the arm leaves its "
                        "current pose. Open the elbow or lift the wrist first."
                    )
                if problem and (start_ok or i == steps):
                    where = "at the target" if (i == steps and goal is path[-1]) else "on the way to the target"
                    hint = "" if where == "at the target" else " Move up first (e.g. move_rel(dz=...)) or go via an intermediate position."
                    raise RobotError(f"Motion refused: {where} {problem}{hint}")
                start_ok = start_ok or problem is None
            prev = goal

    def _run_path(self, path: list[np.ndarray], speed: float, workspace: bool = False) -> None:
        """Run a validated path. workspace: the TCP must also stay inside the allowed area (not asked of the folded poses)."""
        self._require_ready()
        speed = float(min(self.limits.max_speed_factor, max(0.05, speed)))
        vmax = math.radians(self.limits.max_speed_deg_s) * speed
        with self._motion:
            self.busy = True
            t_start = time.monotonic()
            try:
                start = self._current_target()
                self._validate(start, path, workspace)
                # time-stamp the waypoints, then follow them with a smooth (cosine) time profile
                knots, times = [start, *path], [0.0]
                for a, b in zip(knots[:-1], knots[1:]):
                    times.append(times[-1] + max(1e-3, float(np.max(np.abs(b[:5] - a[:5]))) / vmax))
                total = max(0.3, times[-1] * math.pi / 2)
                scale = total / times[-1]
                times = [t * scale for t in times]
                t0 = time.monotonic()
                lag_since = None
                tick = 0
                while True:
                    t = min(total, time.monotonic() - t0)
                    tau = total * (1 - math.cos(math.pi * t / total)) / 2
                    i = min(len(knots) - 2, int(np.searchsorted(times, tau, side="right")) - 1)
                    s = (tau - times[i]) / (times[i + 1] - times[i])
                    cmd = knots[i] + (knots[i + 1] - knots[i]) * min(1.0, max(0.0, s))
                    self._send(cmd)
                    tick += 1
                    if tick % 5 == 0:  # watchdog: is the arm following?
                        lag = float(np.max(np.abs(self.joints()[:5] - cmd[:5])))
                        if lag > math.radians(20.0):
                            lag_since = lag_since or time.monotonic()
                            if time.monotonic() - lag_since > 0.5:
                                self._hold()
                                raise Blocked(
                                    "Motion aborted: the arm does not follow its commands (blocked by an obstacle, "
                                    "overloaded, or a motor switched off). The arm now holds its current position."
                                )
                        else:
                            lag_since = None
                    if t >= total:
                        break
                    time.sleep(self.DT)
                # let the arm settle, then correct what the servos left undone
                goal = knots[-1]
                t1 = time.monotonic()
                while time.monotonic() - t1 < 1.2:
                    err = float(np.max(np.abs(self.joints()[:5] - goal[:5])))
                    if err < math.radians(1.0):
                        break
                    self._check_stop()
                    time.sleep(self.DT)
                err = self._trim_to(goal)
                if err > math.radians(self.limits.stall_deg):
                    # something is in the way: stop pushing against it
                    self._hold()
                    got, want = self.kin.fk(self.joints()), self.kin.fk(goal)
                    raise Blocked(
                        f"The arm was blocked before reaching the target (a joint is {math.degrees(err):.0f} deg off). "
                        f"TCP is at x={got.x:.3f} y={got.y:.3f} z={got.z:.3f} instead of x={want.x:.3f} y={want.y:.3f} z={want.z:.3f}. "
                        "It probably touched an object or the table. The arm holds its current position; look at the cameras before continuing."
                    )
            finally:
                self.busy = False
                self.moving_time += time.monotonic() - t_start
                self.last_motion_end = time.monotonic()
