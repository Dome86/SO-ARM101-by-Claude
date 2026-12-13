"""Servo ticks <-> model angles for the real arm, without hardware."""

import math
from types import SimpleNamespace

import numpy as np
import pytest

from so101_agent.backends.real import RealBackend
from so101_agent.kinematics import GRIPPER_CLOSED, Kinematics
from so101_agent.model import JOINTS

# a typical LeRobot calibration of an SO-101 follower: (range_min, range_max) in ticks
RANGES = {"shoulder_pan": (737, 3452), "shoulder_lift": (832, 3236), "elbow_flex": (878, 3093), "wrist_flex": (868, 3195), "wrist_roll": (0, 4095), "gripper": (2001, 3479)}


@pytest.fixture()
def backend():
    b = RealBackend("/dev/null", offsets_deg={"elbow_flex": 3.0})
    b._setup_conversion({j: SimpleNamespace(range_min=lo, range_max=hi) for j, (lo, hi) in RANGES.items()})
    return b


def test_middle_pose_is_model_zero(backend):
    q = backend._to_rad(np.array([2048, 2048, 2048, 2048, 2048, 2001], dtype=float))
    assert q[:2] == pytest.approx([0, 0])
    assert q[2] == pytest.approx(math.radians(3.0))  # trim offset
    assert q[5] == pytest.approx(GRIPPER_CLOSED)  # calibrated "closed" is the model's "closed"


def test_round_trip_and_clipping(backend):
    q = np.radians([20.0, -45.0, 60.0, 30.0, -90.0, 40.0])
    assert backend._to_rad(backend._to_raw(q)) == pytest.approx(q, abs=math.radians(0.1))
    far = backend._to_raw(np.radians([400.0, 0, 0, 0, 0, 0]))
    assert far[0] == RANGES["shoulder_pan"][1]  # never commands beyond the calibrated range


def test_limits_fit_the_kinematic_model(backend):
    kin = Kinematics(backend.joint_limits)
    assert np.all(kin.limits[:, 0] < kin.limits[:, 1])
    for name, (lo, hi) in zip(JOINTS, np.degrees(kin.limits)):
        assert lo < 0 < hi or name == "gripper"
    # the home and rest poses must be usable with this arm's limits
    q = np.r_[kin.ik(0.22, 0.05, 0.03, 90), 0.0]
    assert kin.check(q) is None


def test_limits_found_on_the_arm_narrow_the_calibrated_range():
    cal = {j: SimpleNamespace(range_min=lo, range_max=hi) for j, (lo, hi) in RANGES.items()}
    b = RealBackend("/dev/null", offsets_deg={"wrist_roll": -90.0}, limits_deg={"wrist_roll": [-150.0, 60.0], "shoulder_pan": [-400.0, 30.0]})
    b._setup_conversion(cal)
    roll, pan = np.degrees(b.joint_limits[4]), np.degrees(b.joint_limits[0])
    assert roll == pytest.approx([-150.0, 60.0])
    assert pan[1] == pytest.approx(30.0) and pan[0] > -120.0  # a wider value does not extend the calibrated range
    kin = Kinematics(b.joint_limits)
    assert math.degrees(kin.limits[4, 1]) == pytest.approx(60.0)

    with pytest.raises(ValueError, match="unknown joint"):
        RealBackend("/dev/null", limits_deg={"wrist": [-10, 10]})
    with pytest.raises(ValueError, match="min < max"):
        RealBackend("/dev/null", limits_deg={"wrist_roll": [10, -10]})
    outside = RealBackend("/dev/null", limits_deg={"elbow_flex": [120.0, 130.0]})
    with pytest.raises(ValueError, match="outside the range"):
        outside._setup_conversion(cal)
