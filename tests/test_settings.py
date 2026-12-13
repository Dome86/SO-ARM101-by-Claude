"""The configuration page and the switch between simulation and real arm."""

import difflib
import shutil
import time
import tomllib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from so101_agent import server, settings
from so101_agent.backends.sim import SimBackend
from so101_agent.config import ConfigError, load_config
from so101_agent.vision import project_points

EXAMPLE = Path(__file__).parent.parent / "config.example.toml"


@pytest.fixture()
def path(tmp_path):
    shutil.copy(EXAMPLE, tmp_path / "config.toml")
    return tmp_path / "config.toml"


# ---------------------------------------------------------------------- the file
def test_saving_without_changes_leaves_the_file_as_it_is(path):
    before = path.read_text()
    settings.save(path, settings.read(path))
    assert path.read_text() == before


def test_a_change_touches_only_its_own_line_and_keeps_the_comments(path):
    before = path.read_text().splitlines()
    values = settings.read(path)
    values["limits"]["max_speed_deg_s"] = 40
    values["real"]["port"] = "/dev/tty.usbmodem42"
    settings.save(path, values)
    after = path.read_text().splitlines()
    changed = [(a, b) for a, b in zip(before, after) if a != b]
    assert len(before) == len(after) and len(changed) == 2
    assert any(b.startswith("max_speed_deg_s = 40 ") and "# peak joint speed" in b for _, b in changed)  # 40, not 40.0, comment kept
    assert any(b.startswith('port = "/dev/tty.usbmodem42"') and "# serial port" in b for _, b in changed)
    assert path.with_name("config.toml.bak").read_text().splitlines() == before


def test_cameras_joints_and_chess_are_written_as_sections_the_app_reads_back(path):
    values = settings.read(path)
    values["real"]["cameras"] = {"top": {"index": 0, "width": 1280, "height": 720, "rotate": 0}, "wrist": {"index": 1, "width": 640, "height": 480, "rotate": 180}}
    values["real"]["offsets_deg"] = {"wrist_roll": -90}
    values["real"]["limits_deg"] = {"wrist_roll": [-155, 80]}
    values["limits"]["box"]["x"] = [-0.05, 0.4]
    values["chess"].update(enabled=True, square=0.028)
    saved = settings.save(path, values)
    assert saved["real"]["cameras"] == values["real"]["cameras"]

    cfg = load_config(path)
    assert cfg.cameras == {"top": {"index": 0, "width": 1280, "height": 720}, "wrist": {"index": 1, "width": 640, "height": 480, "rotate": 180}}
    assert cfg.offsets_deg == {"wrist_roll": -90.0} and cfg.limits_deg == {"wrist_roll": [-155.0, 80.0]}
    assert cfg.limits.box["x"] == [-0.05, 0.4] and cfg.limits.box["y"] == [-0.4, 0.4]
    assert cfg.chess["enabled"] is True and cfg.chess["square"] == 0.028
    text = path.read_text()
    assert "# Chess on the real arm" in text  # the explanations of the example are still there
    for line, previous in zip(text.splitlines()[1:], text.splitlines()):
        if line.startswith("["):
            assert not previous.strip() or previous.lstrip().startswith("#"), f"no blank line before {line}"

    # taking a camera and a limit away again
    values = settings.read(path)
    del values["real"]["cameras"]["wrist"]
    values["real"]["limits_deg"] = {}
    settings.save(path, values)
    cfg = load_config(path)
    assert list(cfg.cameras) == ["top"] and cfg.limits_deg == {}


def test_a_new_entry_goes_before_the_comments_that_introduce_the_next_section(tmp_path):
    path = tmp_path / "config.toml"
    path.write_text('[real]\nport = "/dev/ttyACM0"\n\n[real.offsets_deg]\nwrist_roll = -90.0\n\n# About the limits.\n[real.limits_deg]\nwrist_roll = [-155.0, 80.0]\n')
    values = settings.read(path)
    values["real"]["offsets_deg"]["elbow_flex"] = 1.5
    settings.save(path, values)
    lines = path.read_text().splitlines()
    assert lines.index("elbow_flex = 1.5") == lines.index("wrist_roll = -90.0") + 1
    assert lines.index("# About the limits.") + 1 == lines.index("[real.limits_deg]")


def test_the_first_save_starts_from_the_commented_example(tmp_path):
    shutil.copy(EXAMPLE, tmp_path / "config.example.toml")
    path = tmp_path / "config.toml"
    values = settings.read(path)  # no file yet: the defaults
    values["real"]["port"] = "COM3"
    settings.save(path, values)
    assert load_config(path).serial_port == "COM3"
    assert path.read_text().startswith("# Copy this file to config.toml")


@pytest.mark.parametrize(
    "change, message",
    [
        (lambda v: v["real"]["cameras"].update({"Top View": {"index": 0, "width": 640, "height": 480, "rotate": 0}}), "Camera name"),
        (lambda v: v["real"]["cameras"].update({"twin": {"index": 0, "width": 640, "height": 480, "rotate": 0}}), "Camera name"),
        (lambda v: v["real"]["cameras"].update({"a": {"index": 1, "width": 640, "height": 480, "rotate": 0}, "b": {"index": 1, "width": 640, "height": 480, "rotate": 0}}), "both use index 1"),
        (lambda v: v["real"]["cameras"].update({"a": {"index": 1, "width": 640, "height": 480, "rotate": 45}}), "rotation"),
        (lambda v: v["real"]["cameras"].update({"a": {"index": None, "width": 640, "height": 480, "rotate": 0}}), "a number is needed"),
        (lambda v: v["real"]["limits_deg"].update({"wrist_roll": [80, -155]}), "smaller"),
        (lambda v: v["real"]["limits_deg"].update({"gripper": [0, 50]}), "unknown joint"),
        (lambda v: v["real"].update(port="/dev/tty usb"), "Serial port"),
        (lambda v: v["real"].update(robot_id="../follower"), "Calibration name"),
        (lambda v: v["limits"].update(max_speed_deg_s=900), "Top speed"),
        (lambda v: v["limits"].update(default_grip_force=3), "Grip force"),
        (lambda v: v["agent"].update(model="gpt"), "Model"),
        (lambda v: v.pop("chess"), "incomplete"),
    ],
)
def test_values_that_cannot_be_used_are_refused_and_nothing_is_written(path, change, message):
    before = path.read_text()
    values = settings.read(path)
    change(values)
    with pytest.raises(ConfigError, match=message):
        settings.save(path, values)
    assert path.read_text() == before and not path.with_name("config.toml.bak").exists()


def test_looking_for_cameras_reads_open_ones_through_the_app_and_opens_the_others_briefly(monkeypatch):
    import cv2

    opened, released = [], []

    class FakeCapture:
        def __init__(self, index):
            self.index = index
            opened.append(index)

        def isOpened(self):
            return self.index == 2

        def read(self):
            return True, np.full((480, 640, 3), 90, np.uint8)

        def release(self):
            released.append(self.index)

    class Backend:
        camera_indices = {0: "top", 1: "wrist"}

        def capture(self, name):
            if name == "wrist":
                raise RuntimeError("Camera 'wrist' is not delivering images.")
            return np.zeros((720, 1280, 3), np.uint8)

    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    found = settings.detect_cameras(Backend(), max_index=4)
    assert opened == [2, 3] and released == [2, 3]  # the two in use are not opened a second time
    assert [(c["index"], c["used_as"], c["width"], c["height"]) for c in found] == [(0, "top", 1280, 720), (1, "wrist", None, None), (2, None, 640, 480)]
    assert found[0]["image"] and found[1]["image"] is None


# ---------------------------------------------------------------------- the running app
class FakeArm(SimBackend):
    """Stands in for the real arm: a model without physics that reports itself as the arm and follows its commands at once."""

    name = "real"
    fail = False

    def __init__(self):
        super().__init__(scene=None, kinematic=True)

    def connect(self):
        if self.fail:
            raise RuntimeError("the arm does not answer")
        super().connect()

    def write_joints(self, q):
        super().write_joints(q)
        if self.torque_on:
            self.set_kinematic_joints(np.array(q, dtype=float))


@pytest.fixture()
def app(path, tmp_path, monkeypatch):
    values = settings.read(path)
    values["real"]["port"] = "COM7"  # not a /dev path: its existence is not checked up front
    settings.save(path, values)
    made = []

    def make_backend(cfg):
        if cfg.mode == "sim":
            return SimBackend(scene=cfg.scene)
        server.check_reachable(cfg)
        made.append(FakeArm())
        return made[-1]

    monkeypatch.setattr(server, "make_backend", make_backend)
    FakeArm.fail = False
    cfg = load_config(path, mode="sim")
    cfg.data_dir = tmp_path / "data"
    api = server.create_app(cfg)
    with TestClient(api, base_url="http://127.0.0.1:8101") as client:
        client.made = made
        client.ctx = api.state.ctx
        yield client


def test_switching_to_the_real_arm_and_back(app):
    assert app.get("/api/info").json()["mode"] == "sim"
    assert app.post("/api/mode", json={"mode": "real"}).json() == {"ok": True, "mode": "real"}
    info = app.get("/api/info").json()
    assert info["mode"] == "real" and info["scenes"] == {} and "twin" in info["cameras"]
    assert app.get("/api/state").json()["robot"]["motors_on"] is False  # connecting never energises the arm

    assert app.post("/api/motors", json={"on": True}).status_code == 200
    refused = app.post("/api/mode", json={"mode": "sim"})
    assert refused.status_code == 409 and "motors" in refused.json()["detail"]
    assert app.get("/api/info").json()["mode"] == "real"

    assert app.post("/api/motors", json={"on": False, "park": False}).status_code == 200
    assert app.post("/api/mode", json={"mode": "sim"}).status_code == 200
    info = app.get("/api/info").json()
    assert info["mode"] == "sim" and info["scene"] == "cubes" and "twin" not in info["cameras"]


def test_an_arm_that_does_not_answer_leaves_the_app_in_the_simulation(app):
    FakeArm.fail = True
    r = app.post("/api/mode", json={"mode": "real"})
    assert r.status_code == 502
    assert "the arm does not answer" in r.json()["detail"] and "running the simulation" in r.json()["detail"]
    assert app.get("/api/info").json()["mode"] == "sim"
    assert app.post("/api/motors", json={"on": True}).status_code == 200  # and the simulation works


def test_an_unplugged_arm_is_noticed_before_anything_is_given_up(app, path):
    values = settings.read(path)
    values["real"]["port"] = "/dev/tty.usbmodem-not-there"
    assert app.put("/api/config", json={"values": values}).status_code == 200
    app.post("/api/motors", json={"on": True})
    r = app.post("/api/mode", json={"mode": "real"})
    assert r.status_code == 400 and "not connected" in r.json()["detail"]
    assert app.made == []
    assert app.get("/api/state").json()["robot"]["motors_on"] is True  # the simulation was not even restarted


def test_saved_settings_apply_when_the_app_connects_again(app, path):
    state = app.get("/api/config").json()
    assert state["file"] == "config.toml" and state["problem"] is None and state["running"]["mode"] == "sim"
    values = state["values"]
    values["sim"]["scene"] = "sort"
    values["limits"]["max_speed_deg_s"] = 35
    assert app.put("/api/config", json={"values": values}).json()["values"]["sim"]["scene"] == "sort"
    assert app.get("/api/info").json()["scene"] == "cubes"  # not yet
    assert app.post("/api/mode", json={"mode": "sim"}).status_code == 200  # "Save and reconnect"
    assert app.get("/api/info").json()["scene"] == "sort"
    assert tomllib.loads(path.read_text())["limits"]["max_speed_deg_s"] == 35

    values["limits"]["max_speed_deg_s"] = 900
    r = app.put("/api/config", json={"values": values})
    assert r.status_code == 400 and "Top speed" in r.json()["detail"]


def test_a_file_that_cannot_be_read_is_reported_and_stops_a_switch(app, path):
    path.write_text("mode = \n")
    assert "cannot be read" in app.get("/api/config").json()["problem"]
    r = app.post("/api/mode", json={"mode": "sim"})
    assert r.status_code == 400 and "cannot be read" in r.json()["detail"]
    assert app.get("/api/info").json()["mode"] == "sim"


def test_the_listed_ports_include_the_saved_one_even_when_it_is_unplugged(app):
    ports = app.get("/api/config/ports").json()["ports"]
    assert {"device": "COM7", "label": "configured, but not connected now", "usb": False, "connected": False} in ports


def test_the_state_keeps_coming_when_the_arm_does_not_answer_for_a_moment(app):
    assert app.post("/api/mode", json={"mode": "real"}).status_code == 200  # the idle arm is watched on the real arm only
    calls = []

    def unplugged(idle_s):
        calls.append(idle_s)
        raise ConnectionError("no status packet")

    app.ctx.robot.auto_park = unplugged
    with app.websocket_connect("/ws", headers={"host": "127.0.0.1:8101"}) as ws:  # the app serves its own address only
        deadline = time.monotonic() + 8
        while not calls and time.monotonic() < deadline:
            ws.receive_json()
        assert calls
        assert [ws.receive_json()["type"] for _ in range(3)] == ["state"] * 3  # and the updates go on after it


def test_settings_that_cannot_be_used_are_reported_when_the_file_is_read(path):
    for line, message in (
        ('[limits]\nmin_z = "low"', "min_z must be a number"),
        ("[limits]\nbox = { x = [0.0, 0.4] }", "box must look like"),
        ('[sim]\nscene = "nope"', "unknown scene"),
        ('[agent]\nmodel = "gpt"', "unknown model"),
    ):
        path.write_text(line + "\n")
        with pytest.raises(ConfigError, match=message):
            load_config(path)

    for text, message in (  # the wrong kind of entry altogether
        ("[real.limits_deg]\nwrist_roll = 5", "two angles"),
        ("[real]\ncameras = 3", "section with entries"),
        ("[[real.cameras]]\nindex = 1", "section with entries"),
        ("limits = 5", "section with entries"),
        ("chess = 5", "section with entries"),
        ("[limits]\nmax_speed_deg_s = 0", "greater than 0"),
        ('[real]\nauto_park_s = "never"', "number of seconds"),
    ):
        path.write_text(text + "\n")
        with pytest.raises(ConfigError, match=message):
            settings.read(path)


COMMENTED = """mode = "sim"

[real]
port = "COM7"

# the large view
[real.cameras.top]
index = 0   # built in
width = 640
height = 480
rotate = 0   # upright

# on the gripper
[real.cameras.wrist]
index = 1
width = 640
height = 480
# the wrist was mounted a quarter turn off:
# that is corrected here

[real.offsets_deg]
elbow_flex = 0.0   # measured, nothing to correct
wrist_roll = -90.0
# the stops of the wrist

[real.limits_deg]
wrist_roll = [-160, 160]

[limits]
max_speed_deg_s = 40
"""


def changed_lines(path, change) -> tuple[list[str], list[str]]:
    """What a save takes out of the file and what it puts in (blank lines aside)."""
    before = path.read_text().splitlines()
    values = settings.read(path)
    change(values)
    settings.save(path, values)
    diff = [line for line in difflib.ndiff(before, path.read_text().splitlines()) if line[2:].strip()]
    return [line[2:] for line in diff if line.startswith("- ")], [line[2:] for line in diff if line.startswith("+ ")]


def test_saving_leaves_alone_what_was_not_changed(tmp_path):
    path = tmp_path / "config.toml"
    for change, gone, new in (
        (lambda v: v["limits"].update(max_speed_deg_s=50), ["max_speed_deg_s = 40"], ["max_speed_deg_s = 50"]),  # the zeros in the file stay
        (lambda v: v["real"]["cameras"]["top"].update(width=1280), ["width = 640"], ["width = 1280"]),  # "rotate = 0   # upright" stays
        (lambda v: v["real"]["offsets_deg"].pop("wrist_roll"), ["wrist_roll = -90.0"], ["wrist_roll = 0.0"]),  # the section and its notes stay
        (lambda v: v["real"]["limits_deg"].clear(), ["wrist_roll = [-160, 160]"], []),
        (lambda v: v["real"]["cameras"].pop("wrist"), ["[real.cameras.wrist]", "index = 1", "width = 640", "height = 480"], []),  # only its own lines
        (lambda v: v["real"].update(cameras={"above": v["real"]["cameras"]["top"], "wrist": v["real"]["cameras"]["wrist"]}), ["[real.cameras.top]"], ["[real.cameras.above]"]),
    ):
        path.write_text(COMMENTED)
        assert changed_lines(path, change) == (gone, new)
    assert list(load_config(path).cameras) == ["above", "wrist"]  # a renamed camera keeps its place: the first is the large view


def test_the_line_ends_of_the_file_are_kept(tmp_path):
    path = tmp_path / "config.toml"
    path.write_bytes(COMMENTED.replace("\n", "\r\n").encode())
    values = settings.read(path)
    values["limits"]["max_speed_deg_s"] = 50
    settings.save(path, values)
    text = path.read_bytes().decode()
    assert text.count("\r\n") == text.count("\n") == COMMENTED.count("\n")


def test_a_file_the_app_cannot_change_is_refused_with_a_reason(tmp_path):
    path = tmp_path / "config.toml"
    text = 'mode = "sim"\n[real]\nport = "COM7"\ncameras = { top = { index = 0, width = 640, height = 480 } }\n'
    path.write_text(text)
    values = settings.read(path)
    values["real"]["cameras"]["side"] = {"index": 2, "width": 640, "height": 480, "rotate": 0}
    with pytest.raises(ConfigError, match="in a text editor"):
        settings.save(path, values)
    assert path.read_text() == text


def test_the_real_arm_cannot_be_the_start_mode_without_a_port(tmp_path):
    path = tmp_path / "config.toml"
    values = settings.read(path)
    values["mode"] = "real"
    with pytest.raises(ConfigError, match="serial port has to be chosen"):
        settings.save(path, values)


# ---------------------------------------------------------------------- the running app: safety
def test_only_the_apps_own_page_may_call_it(app):
    for origin, status in (("http://127.0.0.1:8101", 200), ("http://localhost:3000", 403), ("http://127.0.0.1:9000", 403), ("https://example.com", 403), ("null", 403)):
        assert app.post("/api/release", json={}, headers={"origin": origin}).status_code == status, origin
    with pytest.raises(Exception):  # the live log with its camera pictures, too
        with app.websocket_connect("/ws", headers={"host": "127.0.0.1:8101", "origin": "http://localhost:3000"}):
            pass


def test_motors_off_does_not_drop_an_arm_that_cannot_be_parked(app):
    app.post("/api/motors", json={"on": True})
    app.post("/api/pose", json={"name": "home"})
    app.post("/api/stop", json={})
    r = app.post("/api/motors", json={"on": False})
    assert r.status_code == 424 and "STOP is active" in r.json()["detail"]
    assert app.get("/api/state").json()["robot"]["motors_on"] is True
    assert app.post("/api/motors", json={"on": False, "park": False}).status_code == 200  # after the page has asked
    assert app.get("/api/state").json()["robot"]["motors_on"] is False


def test_the_arm_is_folded_away_before_the_app_lets_go_of_it(app):
    assert app.post("/api/mode", json={"mode": "real"}).status_code == 200
    app.post("/api/motors", json={"on": True})
    assert app.post("/api/pose", json={"name": "home"}).status_code == 200
    arm, robot = app.made[-1], app.ctx.robot
    rest, switched = robot._pose("rest"), []
    set_torque = arm.set_torque

    def watch(on):
        switched.append((on, np.degrees(arm.read_joints()[:5] - rest)))
        set_torque(on)

    arm.set_torque = watch
    app.portal.call(app.ctx.shutdown)  # what happens when the app is ended
    on, off_rest = switched[-1]
    assert on is False and np.max(np.abs(off_rest)) < 5.0


def test_an_arm_that_was_unplugged_does_not_keep_the_app_from_switching_away(app):
    data_dir = app.ctx.cfg.data_dir
    assert app.post("/api/mode", json={"mode": "real"}).status_code == 200
    arm = app.made[-1]

    def gone(*args):
        raise ConnectionError("no status packet")

    arm.set_torque = arm.read_joints = gone
    assert app.post("/api/mode", json={"mode": "sim"}).status_code == 200
    assert app.get("/api/info").json()["mode"] == "sim"
    assert app.ctx.cfg.data_dir == data_dir  # where this run keeps its data does not change with the switch
    assert app.post("/api/motors", json={"on": True}).status_code == 200


def test_the_stop_and_motor_buttons_stay_right_while_the_arm_does_not_answer(app):
    app.post("/api/motors", json={"on": True})
    app.post("/api/stop", json={})

    def gone():
        raise ConnectionError("no status packet")

    app.ctx.robot.state = gone
    robot = app.get("/api/state").json()["robot"]
    assert "no status packet" in robot["error"] and robot["motors_on"] is True and robot["stopped"] is True


def test_requests_with_missing_numbers_are_refused_not_crashed(app):
    app.post("/api/motors", json={"on": True})
    for route, body in (("/api/move", {"x": 0.2}), ("/api/move", {"x": "far", "y": 0, "z": 0.1}), ("/api/pose", {"name": "home", "speed": None}), ("/api/calibration/top/point", {"u": 1})):
        assert app.post(route, json=body).status_code in (400, 404), route


def test_calibrating_by_clicking_takes_the_points_at_two_heights(app):
    assert app.post("/api/mode", json={"mode": "real"}).status_code == 200
    app.post("/api/motors", json={"on": True})
    camera = app.made[-1].camera_projection("top")
    app.delete("/api/calibration/top")
    heights = []
    for _ in range(8):
        reply = app.post("/api/calibration/top/goto", json={})
        assert reply.status_code == 200, reply.json()  # every spot can be reached
        tip = reply.json()["tip"]
        heights.append(tip[2])
        u, v = project_points(camera, np.array([tip]))[0]  # where a click on the gripper tip lands
        assert app.post("/api/calibration/top/point", json={"u": float(u), "v": float(v)}).status_code == 200
    assert max(heights) - min(heights) > 0.04
    result = app.post("/api/calibration/top/solve", json={}).json()
    assert result["method"] == "projection" and result["max_error_mm"] < 1.0
    u, v = project_points(camera, np.array([[0.21, -0.06, 0.0]]))[0]  # a point on the table itself
    assert np.allclose(app.ctx.calibration.pixel_to_table("top", u, v), (0.21, -0.06), atol=0.001)
