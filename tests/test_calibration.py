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


# ---------------------------------------------------------------------- calibration by clicking
def clicks(cal, p, points) -> None:
    for x, y, z in points:
        cal.add_point("top", *project_points(p, np.array([[x, y, z]]))[0], x, y, z)


SPOTS = [(0.14, -0.14), (0.14, 0.14), (0.27, -0.09), (0.27, 0.09), (0.20, 0.0), (0.22, -0.17), (0.22, 0.17), (0.29, 0.0)]


def test_clicked_points_at_two_heights_give_an_exact_calibration(tmp_path):
    p = oblique_camera()
    cal = CameraCalibration(tmp_path / "cal.json")
    clicks(cal, p, [(x, y, 0.066 if i % 2 else 0.018) for i, (x, y) in enumerate(SPOTS)])
    report = cal.solve("top")
    assert report["method"] == "projection" and report["max_error_mm"] < 0.5
    u, v = project_points(p, np.array([[0.2, 0.05, 0.0]]))[0]
    assert np.allclose(cal.pixel_to_table("top", u, v), (0.2, 0.05), atol=0.0005)  # a point on the table itself
    assert len(cal.points("top")) == 8  # more can be added and the fit repeated


def test_points_at_one_height_above_the_table_are_not_passed_off_as_exact(tmp_path):
    p = oblique_camera()
    cal = CameraCalibration(tmp_path / "cal.json")
    cal.solve_projection("top", [[*project_points(p, np.array([q]))[0], *q] for q in [(x, y, z) for x, y in SPOTS for z in (0.0, 0.08)]])
    assert "camera_position" in cal.data["top"]
    cal.data["top"]["points"] = []
    clicks(cal, p, [(x, y, 0.018) for x, y in SPOTS])
    report = cal.solve("top")
    assert report["method"] == "plane" and "18 mm above the table" in report["note"]
    assert report["max_error_mm"] < 0.5  # the points agree with each other - which is all that figure can say
    assert "camera_position" not in cal.data["top"]  # what an older calibration knew about the camera is not mixed in


def test_points_that_cannot_carry_a_calibration_are_refused(tmp_path):
    p = oblique_camera()
    cal = CameraCalibration(tmp_path / "cal.json")
    clicks(cal, p, [(0.2 + dx, dy, 0.018) for dx, dy in ((0, 0), (0.004, 0), (0, 0.004), (0.004, 0.004), (0.002, 0.001), (0.001, 0.003))])
    with pytest.raises(ValueError, match="too close together"):  # the arm did not move in between
        cal.solve("top")
    assert not cal.has("top")


def test_a_damaged_calibration_file_does_not_stop_the_app(tmp_path):
    path = tmp_path / "cal.json"
    path.write_text('{"top": {"H": [[1, 0')
    cal = CameraCalibration(path)
    assert not cal.has("top") and "calibrated again" in cal.problem
    assert (tmp_path / "cal.json.unreadable").read_text().startswith('{"top"')  # kept for whoever wants to repair it
    clicks(cal, oblique_camera(), [(x, y, 0.0) for x, y in SPOTS])
    cal.solve("top")
    assert CameraCalibration(path).has("top")


def test_the_grid_is_drawn_up_to_the_horizon_of_a_flat_looking_camera():
    cal = CameraCalibration()
    # a mapping whose horizon runs through the grid: points at x = 0.45 are infinitely far away in the picture
    cal.data["top"] = {"H": [[900.0, 0.0, 320.0], [0.0, 900.0, 240.0], [-1 / 0.45, 0.0, 1.0]]}
    image = np.zeros((480, 640, 3), np.uint8)
    assert cal.draw_grid("top", image).any()
