"""Camera calibration from points in space (as collected with the gripper tip), without hardware."""

import numpy as np
import pytest

from so101_agent.vision import CameraCalibration, project_points


def oblique_camera() -> np.ndarray:
    """A camera 35 cm above the table, 60 cm from the base, looking back at the workspace at an angle."""
    centre, target = np.array([0.45, -0.27, 0.35]), np.array([0.18, 0.0, 0.0])
    z = (target - centre) / np.linalg.norm(target - centre)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    r = np.array([x, np.cross(z, x), z])
    k = np.array([[900.0, 0, 640], [0, 900.0, 360], [0, 0, 1]])
    return k @ np.c_[r, -r @ centre]


def test_calibration_from_points_in_space(tmp_path):
    p = oblique_camera()
    rng = np.random.default_rng(1)
    xyz = np.array([[x, y, z] for x in (0.14, 0.20, 0.26) for y in (-0.12, 0.0, 0.12) for z in (0.005, 0.05)] + [[0.2, 0.0, 0.11], [0.25, 0.08, 0.10]])
    uv = project_points(p, xyz) + rng.normal(0, 1.0, (len(xyz), 2))  # detections are a pixel or so off
    cal = CameraCalibration(tmp_path / "cal.json")
    report = cal.solve_projection("top", np.c_[uv, xyz].tolist())
    assert report["mean_error_mm"] < 2.5 and report["max_error_mm"] < 8
    assert np.linalg.norm(np.array(report["camera_position"]) - [0.45, -0.27, 0.35]) < 0.08

    # a point on the table, and one 6 cm above it (parallax corrected with the camera position)
    for point in ([0.22, 0.05, 0.0], [0.17, -0.08, 0.06]):
        u, v = project_points(p, np.array([point]))[0]
        x, y = cal.pixel_to_table("top", u, v, height=point[2])
        assert abs(x - point[0]) < 0.004 and abs(y - point[1]) < 0.004

    again = CameraCalibration(tmp_path / "cal.json")  # stored on disk
    assert again.has("top") and np.allclose(again.pixel_to_table("top", 600, 300), cal.pixel_to_table("top", 600, 300))


def test_points_in_one_plane_are_refused(tmp_path):
    p = oblique_camera()
    xyz = np.array([[x, y, 0.005] for x in (0.14, 0.20, 0.26) for y in (-0.12, 0.0, 0.12)])
    cal = CameraCalibration(tmp_path / "cal.json")
    with pytest.raises(ValueError, match="one plane"):
        cal.solve_projection("top", np.c_[project_points(p, xyz), xyz].tolist())
