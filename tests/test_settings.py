"""The configuration page and the switch between simulation and real arm."""

import shutil
import tomllib
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from so101_agent import server, settings
from so101_agent.backends.sim import SimBackend
from so101_agent.config import ConfigError, load_config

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
    """Stands in for the real arm: a simulation that reports itself as the arm."""

    name = "real"
    fail = False

    def __init__(self):
        super().__init__(scene=None, kinematic=True)

    def connect(self):
        if self.fail:
            raise RuntimeError("the arm does not answer")
        super().connect()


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
