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
        self.sticky = 0  # ignore this many commands before following again (a joint that gives way slowly)
        self.commands: list[np.ndarray] = []

    def read_joints(self) -> np.ndarray:
        return self.q.copy()

    def write_joints(self, q: np.ndarray) -> None:
        self.commands.append(np.array(q, dtype=float))
        if self.sticky > 0:
            self.sticky -= 1
            return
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


def test_a_correction_that_is_no_longer_needed_is_taken_back_even_if_the_joint_is_slow():
    arm = SaggingArm(sag_deg=3.0)
    robot = Robot(arm)
    robot.motors_on()
    robot.move_joints(shoulder_lift=-10.0)
    assert abs(math.degrees(robot._trim[1]) - 3.0) < 0.3
    arm.sag = math.radians(0.5)  # the next target loads the joint much less

    original = robot._trim_to

    def slow_joint(goal):
        arm.sticky = 2  # the joint does not follow the first nudges
        return original(goal)

    robot._trim_to = slow_joint
    robot.move_joints(shoulder_lift=-12.0)
    assert abs(math.degrees(arm.q[1]) - (-12.0)) < 0.25
    assert abs(math.degrees(robot._trim[1]) - 0.5) < 0.3


def test_switching_on_does_not_trigger_the_automatic_parking():
    arm = SaggingArm()  # an extended pose, far from 'home' and 'rest'
    robot = Robot(arm)
    robot.last_motion_end -= 3600.0  # the app has been running for an hour with the motors off
    robot.motors_on()
    arm.commands.clear()
    assert robot.auto_park(120.0) is False and not arm.commands
    robot.last_motion_end -= 3600.0  # ... but an extended arm that then idles for long is folded
    assert robot.auto_park(120.0) is True


def test_an_arm_set_down_for_switching_off_counts_as_folded():
    arm = SaggingArm()
    arm.q = np.radians([-0.1, -98.3, 91.1, 67.9, -0.2, 0.0])  # the real arm lying on the table, wrist lowered
    robot = Robot(arm)
    robot.motors_on()
    robot.last_motion_end -= 3600.0
    arm.commands.clear()
    assert robot.auto_park(120.0) is False and not arm.commands


def test_the_wrist_roll_for_a_grasp_direction_respects_a_narrowed_roll_range():
    arm = SaggingArm()
    # the real test arm: the encoder jumps at +90 deg, so the app keeps the roll below 80
    arm.joint_limits = np.radians([[-113.0, 121.0], [-104.9, 102.4], [-100.8, 89.8], [-101.7, 98.8], [-155.0, 80.0], [-10.0, 100.0]])
    robot = Robot(arm)
    folded = 0
    for yaw in range(0, 180, 5):
        roll = robot.roll_for_yaw(0.22, 0.03, 0.02, float(yaw))
        assert -155.0 <= roll <= 80.0
        folded += roll < -90.0
        got = robot.kin.jaw_yaw(robot.kin.ik(0.22, 0.03, 0.02, 90.0, roll))
        assert abs((got - yaw + 90.0) % 180.0 - 90.0) < 2.0  # the jaws close along the direction asked for
    assert folded >= 1  # some directions needed the other half turn
