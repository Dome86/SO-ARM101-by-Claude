"""End-to-end checks in the physics simulation (no hardware, no Claude)."""

import threading
import time

import numpy as np
import pytest

from so101_agent.backends.sim import SimBackend
from so101_agent.robot import Robot, RobotError, Stopped
from so101_agent.vision import CameraCalibration, find_color


@pytest.fixture()
def rig():
    backend = SimBackend("cubes")
    backend.connect()
    robot = Robot(backend)
    time.sleep(0.3)
    robot.motors_on()
    yield backend, robot
    backend.close()


def test_pick_and_place_into_bin(rig):
    backend, robot = rig
    x, y, _ = backend.object_positions()["cube_red"]
    result = robot.pick(x, y, 0.016, width=0.028)
    assert result["holding_object"]
    assert backend.object_positions()["cube_red"][2] > 0.04  # lifted
    robot.place(0.20, 0.19, 0.05)
    robot.home()
    time.sleep(0.5)
    cx, cy, cz = backend.object_positions()["cube_red"]
    assert abs(cx - 0.20) < 0.05 and abs(cy - 0.19) < 0.05 and cz < 0.03  # inside the bin
    assert not robot.state()["holding_object"]


def test_losing_the_object_is_noticed(rig):
    backend, robot = rig
    x, y, _ = backend.object_positions()["cube_red"]
    assert robot.pick(x, y, 0.016, width=0.028)["holding_object"]
    with backend._lock:  # take the cube out of the gripper behind the robot's back
        adr = backend.model.jnt_qposadr[backend.model.body("cube_red").jntadr[0]]
        backend.data.qpos[adr : adr + 3] = (0.25, -0.20, 0.02)
    time.sleep(0.6)
    assert not robot.check_hold()  # the jaws close all the way to find out
    assert not robot.state()["holding_object"]


def test_grasping_nothing_is_noticed(rig):
    _, robot = rig
    assert not robot.pick(0.20, 0.0, 0.016)["holding_object"]


def test_stop_aborts_motion_and_blocks_until_released(rig):
    _, robot = rig
    robot.home()
    threading.Timer(0.4, robot.stop).start()
    with pytest.raises(Stopped):
        robot.move_to(0.25, 0.15, 0.05)
    held = robot.joints()
    time.sleep(0.4)
    assert np.max(np.abs(robot.joints()[:5] - held[:5])) < np.radians(2)  # holds its position
    with pytest.raises(Stopped):
        robot.home()
    robot.clear_stop()
    robot.home()


def test_unsafe_targets_are_refused(rig):
    _, robot = rig
    with pytest.raises(RobotError, match="too low"):
        robot.move_to(0.2, 0.0, -0.02)
    with pytest.raises(RobotError, match="table"):
        robot.move_to(0.2, 0.0, 0.006, pitch=90)
    with pytest.raises(RobotError, match="outside"):
        robot.move_to(0.2, 0.6, 0.05)


def test_blocked_motion_is_reported(rig):
    backend, robot = rig
    x, y, _ = backend.object_positions()["cube_blue"]
    robot.gripper(0)
    robot.move_to(x, y, 0.065, pitch=90)
    with pytest.raises(RobotError, match="blocked"):
        robot.move_to(x, y, 0.012, pitch=90, speed=0.5, linear=True)  # closed gripper pushes onto the cube


def test_motors_off_refuses_motion(rig):
    _, robot = rig
    robot.motors_off(park=False)
    with pytest.raises(RobotError, match="motors are off"):
        robot.home()


def test_camera_mapping_locates_cubes(rig):
    backend, robot = rig
    robot.home()
    cal = CameraCalibration()
    cal.set_projection("top", backend.camera_projection("top"))
    img = backend.capture("top")
    for color in ("red", "green", "blue"):
        u, v = find_color(img, color)[0]["center"]
        x, y = cal.pixel_to_table("top", u, v, height=0.028)
        tx, ty, _ = backend.object_positions()[f"cube_{color}"]
        assert np.hypot(x - tx, y - ty) < 0.005


def test_homography_from_points_matches_projection(rig):
    backend, _ = rig
    exact = CameraCalibration()
    exact.set_projection("top", backend.camera_projection("top"))
    fitted = CameraCalibration()
    for x, y in [(0.10, -0.15), (0.10, 0.15), (0.30, -0.10), (0.30, 0.10), (0.20, 0.0)]:
        fitted.add_point("top", *exact.table_to_pixel("top", x, y), x, y)
    assert fitted.solve("top")["max_error_mm"] < 0.5
    assert fitted.pixel_to_table("top", 300, 200) == pytest.approx(exact.pixel_to_table("top", 300, 200), abs=1e-4)


def test_rotated_cube_is_located_and_grasped_by_yaw(rig):
    backend, robot = rig
    from so101_agent.api import CameraAPI

    robot.home()
    cal = CameraCalibration()
    cal.set_projection("top", backend.camera_projection("top"))
    cam = CameraAPI(backend, cal)
    blob = cam.locate("top", "green", height=0.028)[0]  # the green cube is turned by 0.4 rad (23 deg)
    assert blob["size"] == pytest.approx((0.028, 0.028), abs=0.004)
    assert (blob["yaw_deg"] - np.degrees(0.4)) % 90 == pytest.approx(0, abs=4) or (blob["yaw_deg"] - np.degrees(0.4)) % 90 == pytest.approx(90, abs=4)
    result = robot.pick(blob["x"], blob["y"], 0.016, width=min(blob["size"]), yaw=blob["yaw_deg"])
    assert result["holding_object"]
    assert backend.object_positions()["cube_green"][2] > 0.04


def test_careful_grasp_in_two_steps_with_a_correction_in_between(rig):
    backend, robot = rig
    x, y, _ = backend.object_positions()["cube_red"]
    with pytest.raises(RobotError, match="approach"):
        robot.grasp()  # nothing to finish yet
    state = robot.approach(x + 0.012, y, 0.016, width=0.028)  # the position is 12 mm off
    assert abs(state["tcp"]["z"] - 0.046) < 0.004  # stopped 3 cm above the grasp height
    assert state["gripper_percent"] > 30 and backend.object_positions()["cube_red"][2] < 0.02  # open, cube untouched
    before = robot.state()["tcp"]
    robot.move_rel(dx=-0.012)  # what a look through the gripper camera would lead to
    result = robot.grasp()
    assert result["holding_object"]
    assert backend.object_positions()["cube_red"][2] > 0.04  # lifted
    assert abs(result["tcp"]["x"] - (before["x"] - 0.012)) < 0.004  # went down where the correction left it
    with pytest.raises(RobotError, match="approach"):
        robot.grasp()  # one approach, one grasp


def test_speed_applies_to_the_whole_pick(rig):
    backend, robot = rig
    x, y, _ = backend.object_positions()["cube_red"]
    t0 = robot.moving_time
    assert robot.pick(x, y, 0.016, width=0.028)["holding_object"]
    fast = robot.moving_time - t0
    robot.place(x, y, 0.018)
    robot.home()
    x, y, _ = backend.object_positions()["cube_red"]
    t0 = robot.moving_time
    assert robot.pick(x, y, 0.016, width=0.028, speed=0.4)["holding_object"]
    assert robot.moving_time - t0 > 1.6 * fast
