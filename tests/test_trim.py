"""The correction for servos that stop short of the commanded angle (gravity sag), without hardware."""

import math

import numpy as np

from so101_agent.robot import Robot


class SaggingArm:
    """A fake arm whose shoulder_lift ends `sag` short of the command, or cannot pass `wall` (an obstacle)."""

    name = "fake"
    joint_limits = None
    torque_on = True

    def __init__(self, sag_deg: float = 0.0, wall_deg: float | None = None):
        self.q = np.radians([0.0, -20.0, 40.0, 70.0, 0.0, 0.0])
        self.sag = math.radians(sag_deg)
        self.wall = None if wall_deg is None else math.radians(wall_deg)
        self.commands: list[np.ndarray] = []

    def read_joints(self) -> np.ndarray:
        return self.q.copy()

    def write_joints(self, q: np.ndarray) -> None:
        self.commands.append(np.array(q, dtype=float))
        self.q = np.array(q, dtype=float)
        self.q[1] -= self.sag
        if self.wall is not None:
            self.q[1] = max(self.q[1], self.wall)  # cannot go lower than the obstacle

    def set_torque(self, on: bool) -> None: ...
    def set_gripper_force(self, fraction: float) -> None: ...
    def read_health(self) -> dict:
        return {}


def test_a_sagging_joint_is_brought_to_its_target():
    arm = SaggingArm(sag_deg=2.5)
    robot = Robot(arm)
    robot.motors_on()
    robot.move_joints(shoulder_lift=-10.0)
    assert abs(math.degrees(arm.q[1]) - (-10.0)) < 0.25  # without the correction it would stop at -12.5
    assert abs(math.degrees(robot._trim[1]) - 2.5) < 0.3
    assert abs(math.degrees(robot._current_target()[1]) - (-10.0)) < 1e-6  # the target itself is not shifted


def test_the_correction_does_not_push_against_an_obstacle():
    arm = SaggingArm(wall_deg=-19.4)  # something stops the joint 0.6 deg above its target of -20
    robot = Robot(arm)
    robot.motors_on()
    arm.commands.clear()
    robot.move_joints(shoulder_lift=-20.0)
    assert abs(math.degrees(arm.q[1]) - (-19.4)) < 1e-6  # still resting on the obstacle
    pushed = max(-20.0 - math.degrees(c[1]) for c in arm.commands)
    assert 0.0 < pushed < 1.0  # two small nudges at most ...
    assert abs(math.degrees(robot._trim[1])) < 0.05  # ... and they are taken back
