import math

import numpy as np
import pytest

from so101_agent.kinematics import Kinematics, KinematicsError, gripper_to_percent, gripper_to_rad, width_to_percent


@pytest.fixture(scope="module")
def kin():
    return Kinematics()


@pytest.mark.parametrize("x,y,z,pitch", [(0.20, 0.0, 0.02, 90), (0.25, 0.10, 0.05, 90), (0.15, -0.12, 0.03, 90), (0.35, 0.05, 0.10, 30), (0.30, -0.10, 0.15, 45)])
def test_ik_reaches_target(kin, x, y, z, pitch):
    q = kin.ik(x, y, z, pitch, roll=20)
    pose = kin.fk(q)
    assert (pose.x, pose.y, pose.z) == pytest.approx((x, y, z), abs=5e-4)
    assert pose.pitch == pytest.approx(pitch, abs=1e-6)
    assert pose.roll == pytest.approx(20)
    assert np.all(q >= kin.limits[:5, 0] - 1e-6) and np.all(q <= kin.limits[:5, 1] + 1e-6)


def test_out_of_reach_is_reported(kin):
    with pytest.raises(KinematicsError, match="out of reach"):
        kin.ik(0.60, 0.0, 0.05, 90)


def test_auto_pitch_flattens_far_away(kin):
    _, near = kin.ik_auto(0.20, 0.0, 0.03)
    _, far = kin.ik_auto(0.38, 0.0, 0.05)
    assert near == 90
    assert far < 80  # straight down is impossible that far out


def test_table_collision_is_detected(kin):
    ok = np.r_[kin.ik(0.22, 0.0, 0.02, 90), 0.3]
    assert kin.check(ok) is None
    low = np.r_[kin.ik(0.22, 0.0, -0.005, 90), 0.3]
    assert "table" in kin.check(low)


def test_joint_limits_are_checked(kin):
    q = np.zeros(6)
    q[1] = math.radians(140)
    assert "shoulder_lift" in kin.check(q)


def test_gripper_conversions():
    assert gripper_to_percent(gripper_to_rad(37.0)) == pytest.approx(37.0)
    assert width_to_percent(0.0) == 0.0
    assert 25 < width_to_percent(0.05) < 40


def test_table_height_is_respected_when_the_base_stands_higher():
    """With the base on a 10 cm pedestal the table is at z = -0.10: the arm may reach below its own base, but not into the table."""
    raised = Kinematics(table_z=-0.10)
    q = raised.ik(0.24, 0.0, -0.05, 90.0, 0.0)
    assert raised.check(np.r_[q, 0.0]) is None  # 5 cm above the lowered table
    assert Kinematics().check(np.r_[q, 0.0]) is not None  # the same pose is inside a table at z = 0
    low = raised.ik(0.24, 0.0, -0.095, 90.0, 0.0)  # the jaw tips reach about 1 cm below the grasp point
    assert "table" in (raised.check(np.r_[low, 0.0]) or "")


def test_leaving_the_real_rest_pose_never_presses_the_gripper_down():
    """The real arm rests a few degrees beyond the model's joint limits, gripper just above the table.

    Unfolding from there must lift the gripper from the first step on - and a path that would
    push it into the table has to be refused although the start pose itself is "not allowed".
    """
    import pytest

    from so101_agent.robot import POSES_DEG, Robot, RobotError

    class Arm:  # joint limits as derived from a real calibration file
        joint_limits = np.radians([[-113, 121], [-104.9, 102.4], [-100.8, 89.8], [-101.7, 98.8], [-178, 178], [-10, 100]])

    robot = Robot(Arm())
    rest = np.radians([0.5, -106.7, 90.6, 76.4, -3.0, 0.0])
    assert robot.kin.check(rest) is not None  # outside the model's limits
    start_height = robot.kin.lowest_point(rest)
    for pose in ("home", "side"):
        goal = np.r_[np.radians(POSES_DEG[pose]), rest[5]]
        path = [*robot._leave_low_pose(rest, goal), goal]
        assert robot._lowest_on_path([rest, *path]) >= start_height - 0.001
        robot._validate(rest, path)

    down = rest.copy()
    down[1] = math.radians(-98.0)  # leaning the folded arm forward pushes the gripper into the table
    with pytest.raises(RobotError, match="press the gripper"):
        robot._validate(rest, [down, np.r_[np.radians(POSES_DEG["home"]), rest[5]]])
