"""Whether the gripper holds something, judged from the jaws alone - without hardware."""

import math
import time

import numpy as np

from so101_agent.kinematics import GRIPPER_CLOSED, gripper_to_rad
from so101_agent.robot import Robot


class FakeGripper:
    """A fake arm whose jaws cannot close further than `stop` (an object between them).

    yield_to: the object gives way slowly under the squeeze, down to this jaw angle (its hard core).
    """

    name = "fake"
    joint_limits = None
    torque_on = True
    CREEP = math.radians(5.0)  # per second: too slow to be seen as "the jaws are still moving"

    def __init__(self, stop_deg: float | None, yield_to_deg: float | None = None):
        self.q = np.radians([0.0, -20.0, 40.0, 70.0, 0.0, 0.0])
        self.q[5] = gripper_to_rad(100.0)
        self.cmd = self.q.copy()
        self.stop = None if stop_deg is None else math.radians(stop_deg)
        self.core = self.stop if yield_to_deg is None else math.radians(yield_to_deg)
        self.t = time.monotonic()
        self.gripper_commands: list[float] = []

    def read_joints(self) -> np.ndarray:
        now, dt = time.monotonic(), time.monotonic() - self.t
        self.t = now
        self.q[:5] = self.cmd[:5]
        if self.stop is None:
            self.q[5] = self.cmd[5]
        else:
            if self.cmd[5] < self.stop:  # squeezed: the object gives way a little
                self.stop = max(self.core, self.stop - self.CREEP * dt)
            self.q[5] = max(self.cmd[5], self.stop)
        return self.q.copy()

    def write_joints(self, q: np.ndarray) -> None:
        self.read_joints()
        self.cmd = np.array(q, dtype=float)
        self.gripper_commands.append(float(q[5]))

    def set_torque(self, on: bool) -> None: ...
    def set_gripper_force(self, fraction: float) -> None: ...
    def read_health(self) -> dict:
        return {}


def test_a_rigid_object_is_held_with_a_command_a_little_beyond_the_contact():
    arm = FakeGripper(stop_deg=30.0)
    robot = Robot(arm)
    robot.motors_on()
    assert robot.close_gripper()["holding_object"]
    assert robot.check_hold()
    assert abs(math.degrees(arm.q[5]) - 30.0) < 0.1
    assert abs(math.degrees(arm.cmd[5]) - 18.0) < 0.5  # 12 deg beyond the contact, not "fully closed"


def test_an_object_that_gives_way_is_still_held_and_squeezed_again():
    arm = FakeGripper(stop_deg=35.0, yield_to_deg=20.0)  # like a soft plastic strawberry
    robot = Robot(arm)
    robot.motors_on()
    assert robot.close_gripper()["holding_object"]
    n = len(arm.gripper_commands)
    for _ in range(12):  # carrying it around for a while; the app asks for the state again and again
        time.sleep(0.5)
        assert robot.state()["holding_object"]
    assert robot.check_hold()
    assert abs(math.degrees(arm.q[5]) - 20.0) < 0.5  # squeezed down to its core
    assert math.degrees(arm.q[5] - arm.cmd[5]) >= 6.0  # and held there with force
    assert math.degrees(min(arm.gripper_commands[n:])) > 20.0 - 12.5  # never driven towards "closed" against it


def test_a_lost_object_is_noticed_once_the_jaws_have_closed():
    arm = FakeGripper(stop_deg=30.0)
    robot = Robot(arm)
    robot.motors_on()
    assert robot.close_gripper()["holding_object"]
    arm.stop = None  # the object drops out
    assert not robot.check_hold()
    assert abs(arm.q[5] - GRIPPER_CLOSED) < math.radians(1.0)
    assert not robot.state()["holding_object"]


def test_after_a_stop_the_jaws_do_not_close_further_on_their_own():
    arm = FakeGripper(stop_deg=30.0)
    robot = Robot(arm)
    robot.motors_on()
    robot.close_gripper()
    robot.stop()
    arm.stop = None  # the operator takes the object out
    n = len(arm.gripper_commands)
    for release in (False, True):
        if release:
            robot.clear_stop()
        for _ in range(3):
            time.sleep(0.4)
            robot.state()
        assert not robot.check_hold()
    assert all(abs(math.degrees(c) - 18.0) < 0.5 for c in arm.gripper_commands[n:])  # still the command from before the stop
    assert abs(math.degrees(arm.q[5]) - 18.0) < 0.5
