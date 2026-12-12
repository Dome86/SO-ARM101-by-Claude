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
