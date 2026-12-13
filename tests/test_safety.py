"""What the arm does around STOP, switching the motors, heat and the allowed area - without hardware."""

import math
import threading
import time

import numpy as np
import pytest

from so101_agent.kinematics import GRIPPER_CLOSED, gripper_to_percent
from so101_agent.robot import Limits, Robot, RobotError, Stopped


class FakeArm:
    """An ideal arm that follows its commands at once. Its motors can be off, and its jaws may be blocked at `stop_deg`."""

    name = "fake"
    joint_limits = None
    camera_names: list[str] = []

    def __init__(self, stop_deg: float | None = None):
        self.q = np.radians([0.0, -20.0, 40.0, 70.0, 0.0, 30.0])
        self.cmd = self.q.copy()
        self.stop = None if stop_deg is None else math.radians(stop_deg)
        self.torque = False
        self.health: dict = {}
        self.commands: list[np.ndarray] = []
        self.forces: list[float] = []

    @property
    def torque_on(self) -> bool:
        return self.torque

    def read_joints(self) -> np.ndarray:
        if self.torque:
            self.q[:5] = self.cmd[:5]
            self.q[5] = self.cmd[5] if self.stop is None else max(self.cmd[5], self.stop)
        return self.q.copy()

    def write_joints(self, q: np.ndarray) -> None:
        if self.torque:
            self.cmd = np.array(q, dtype=float)
            self.commands.append(self.cmd.copy())

    def set_torque(self, on: bool) -> None:
        if on:
            self.cmd = self.q.copy()
        self.torque = on

    def set_gripper_force(self, fraction: float) -> None:
        self.forces.append(fraction)

    def read_health(self) -> dict:
        return self.health


def make(stop_deg: float | None = None, **limits) -> tuple[FakeArm, Robot]:
    arm = FakeArm(stop_deg)
    robot = Robot(arm, Limits(max_speed_deg_s=300.0, **limits))
    robot.motors_on()
    return arm, robot


def rest_error(robot: Robot) -> float:
    return float(np.max(np.abs(np.degrees(robot.joints()[:5] - robot._pose("rest")))))


# ---------------------------------------------------------------------- switching the motors off
def test_motors_off_folds_the_arm_away_first():
    arm, robot = make()
    robot.go_pose("home")
    robot.motors_off(park=True)
    assert not arm.torque_on and rest_error(robot) < 5.0


def test_an_arm_that_cannot_be_parked_keeps_its_motors_on():
    arm, robot = make()
    robot.go_pose("home")
    robot.stop()
    with pytest.raises(RobotError, match="STOP is active"):
        robot.motors_off(park=True)
    assert arm.torque_on  # an arm switched off where it stands drops
    robot.motors_off(park=False)  # the operator can still decide to do just that
    assert not arm.torque_on


def test_nothing_is_held_any_more_after_the_motors_were_off():
    arm, robot = make(stop_deg=30.0)
    assert robot.close_gripper()["holding_object"]
    robot.motors_off(park=False)
    arm.stop = None  # the object was taken out
    robot.motors_on()
    sent = len(arm.commands)
    for _ in range(8):  # the app asks for the state three times a second
        assert not robot.state()["holding_object"]
        time.sleep(0.05)
    assert len(arm.commands) == sent  # and the jaws do not start to close on their own


# ---------------------------------------------------------------------- STOP
def test_switching_the_motors_on_does_not_release_a_stop():
    _, robot = make()
    robot.stop()
    robot.motors_on()
    assert robot.stop_event.is_set()
    with pytest.raises(Stopped):
        robot.go_pose("home")


def test_a_stop_ends_the_command_that_was_running_for_good():
    _, robot = make()
    moves, stopped = [], threading.Event()

    def code():  # what Claude's own code can look like: it carries on after errors
        with robot.command():
            for i in range(200):
                try:
                    robot.move_joints(shoulder_pan=10.0 if i % 2 else -10.0)
                    moves.append(i)
                except RobotError:
                    stopped.set()
                    time.sleep(0.02)

    thread = threading.Thread(target=code, daemon=True)
    thread.start()
    time.sleep(0.4)
    robot.stop()
    assert stopped.wait(3.0)
    done = len(moves)
    robot.clear_stop()  # the operator releases STOP - the old code is still running
    time.sleep(0.6)
    assert len(moves) == done
    robot.move_joints(shoulder_pan=5.0)  # what is started now moves again
    thread.join(10.0)
    assert len(moves) == done


def test_pressing_stop_again_does_not_command_the_arm_again():
    arm, robot = make()
    robot.go_pose("home")
    robot.stop()
    sent = len(arm.commands)
    robot.stop()
    robot.stop()
    assert len(arm.commands) == sent


def test_jaws_that_were_stopped_while_closing_do_not_keep_pressing_shut():
    arm, robot = make(stop_deg=30.0)
    # as if STOP came in the middle of closing: the command is "closed", the jaws stand at the obstacle
    robot._target[5] = GRIPPER_CLOSED
    arm.cmd[5] = GRIPPER_CLOSED
    robot.stop()
    assert arm.cmd[5] >= math.radians(30.0) - robot.SQUEEZE - 1e-6
    for _ in range(5):  # and they stay there
        robot.state()
    assert arm.cmd[5] >= math.radians(30.0) - robot.SQUEEZE - 1e-6


# ---------------------------------------------------------------------- moving
def test_a_relative_move_that_is_blocked_is_not_tried_a_second_time(monkeypatch):
    _, robot = make()
    robot.go_pose("home")
    tries = []

    def blocked(path, speed, workspace=False):
        tries.append(len(path))
        raise RobotError("The arm is blocked.")

    monkeypatch.setattr(robot, "_run_path", blocked)
    with pytest.raises(RobotError, match="blocked"):
        robot.move_rel(dz=-0.02)
    assert len(tries) == 1


def test_hot_motors_may_still_be_folded_away():
    arm, robot = make()
    robot.go_pose("home")
    arm.health = {"temperature_c": {"elbow_flex": 80.0}}
    with pytest.raises(RobotError, match="too hot"):
        robot.move_joints(shoulder_pan=20.0)
    robot.go_pose("rest")
    assert rest_error(robot) < 5.0


def test_jaws_just_outside_the_models_range_do_not_block_the_arm():
    arm, robot = make()
    robot.motors_off(park=False)
    arm.q[5] = robot.kin.limits[5, 0] - 0.02  # pressed shut a little further than the model allows
    robot.motors_on()
    robot.move_joints(shoulder_pan=15.0)
    assert abs(math.degrees(robot.joints()[0]) - 15.0) < 0.5


def test_the_gripper_stays_inside_the_allowed_area_on_the_way_too():
    _, robot = make(box={"x": [0.0, 0.30], "y": [-0.30, 0.30]})
    robot.move_to(0.20, -0.22, 0.10)
    # turning the shoulder would swing the gripper out in front, past x = 0.30
    with pytest.raises(RobotError, match="on the way"):
        robot.move_to(0.20, 0.22, 0.10)
    robot.move_to(0.20, 0.22, 0.10, linear=True)  # the straight line stays inside
    with pytest.raises(RobotError, match="outside"):
        robot.move_joints(shoulder_pan=0.0)  # the same for single joints: straight ahead the arm reaches too far
    robot.go_pose("rest")  # folding away is always allowed


def test_targets_that_are_not_numbers_are_refused():
    arm, robot = make()
    sent = len(arm.commands)
    with pytest.raises(RobotError):
        robot.move_to(float("nan"), 0.0, 0.1)
    with pytest.raises(RobotError):
        robot.gripper(float("nan"))
    with pytest.raises(RobotError):
        robot.move_joints(shoulder_pan=float("inf"))
    assert len(arm.commands) == sent


# ---------------------------------------------------------------------- gripping
def test_a_grip_force_given_for_one_grasp_does_not_stay():
    arm, robot = make()
    robot.gripper(50.0, force=0.7)
    assert arm.forces[-1] == pytest.approx(0.7)
    robot.gripper(100.0)
    assert arm.forces[-1] == pytest.approx(robot.limits.default_grip_force)


def test_an_object_that_keeps_the_jaws_apart_is_held_whatever_the_last_command_was():
    _, robot = make(stop_deg=30.0)
    assert robot.close_gripper()["holding_object"]
    at = gripper_to_percent(math.radians(30.0))
    # a command a little more open than the last one, but still tighter than the object allows
    assert robot.gripper(at - 6.0)["holding_object"]
    assert not robot.gripper(at + 20.0)["holding_object"]


def test_the_gripper_is_not_opened_for_a_grasp_that_cannot_be_reached():
    arm, robot = make(stop_deg=30.0)
    assert robot.close_gripper()["holding_object"]
    jaws = arm.cmd[5]
    with pytest.raises(RobotError):
        robot.pick(0.60, 0.0)  # far out of reach
    assert arm.cmd[5] == jaws  # whatever is held is not dropped for nothing


@pytest.mark.parametrize(("x", "y", "yaw"), [(0.22, 0.10, -60.0), (0.22, 0.10, 70.0), (0.15, -0.12, 35.0), (0.15, -0.12, 70.0), (0.30, 0.0, -20.0)])
def test_the_jaws_point_the_asked_way_at_the_point_where_they_grasp(x, y, yaw):
    _, robot = make()
    robot.go_pose("home")
    robot.approach(x, y, width=0.045, yaw=yaw)
    g = robot._grasp_plan  # the hand is shifted to the side there, so that the fixed jaw clears the object
    q = robot.kin.ik(g["x"], g["y"], g["z"], g["pitch"], g["roll"], robot.joints())
    off = (robot.kin.jaw_yaw(q) - yaw + 90.0) % 180.0 - 90.0
    assert abs(off) < 2.0  # it was up to 12 degrees when the roll was worked out at the object's centre
