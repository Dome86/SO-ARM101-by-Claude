"""The configuration page: read `config.toml`, check changes and write them back, list serial ports and cameras.

The file stays the single source of the settings. It is edited in place: comments and the order of the
entries are kept, and only values that were actually changed are written.
"""

from __future__ import annotations

import base64
import os
import re
import sys
import tomllib
from dataclasses import asdict, fields
from pathlib import Path

import tomlkit
from tomlkit.items import AoT, InlineTable, Table

from .chess_game import ChessSetup
from .config import EFFORTS, MODELS, Config, ConfigError, parse_config
from .model import JOINTS, SCENES
from .robot import Limits

ARM_JOINTS = list(JOINTS[:5])
CAMERA_NAME = re.compile(r"^[a-z][a-z0-9_]{0,19}$")
ROBOT_ID = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,63}$")
RESERVED_CAMERAS = {"twin"}  # the app's own view of the digital twin
LIMIT_KEYS = ("max_speed_deg_s", "table_z", "default_grip_force")  # the [limits] entries the page offers
CHESS_KEYS = ("square", "x0", "y0", "surface_z", "piece_diameter")
MAX_GRIP_FORCE = Limits.max_grip_force


# ---------------------------------------------------------------------- reading
def _raw(path: Path) -> dict:
    try:
        return tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"{path.name} cannot be read: {e}") from None


def values_of(raw: dict) -> dict:
    """What the page shows: the file's entries with the defaults filled in."""
    cfg = parse_config(raw)
    real, chess = raw.get("real", {}), raw.get("chess", {})
    setup = asdict(ChessSetup())
    return {
        "mode": cfg.mode,
        "agent": {"model": cfg.model, "effort": cfg.effort},
        "sim": {"scene": cfg.scene},
        "real": {
            "port": cfg.serial_port,
            "robot_id": cfg.robot_id,
            "auto_park_s": float(real.get("auto_park_s", Config.auto_park_s)),
            "cameras": {
                str(name): {"index": int(c.get("index", 0)), "width": int(c.get("width", 640)), "height": int(c.get("height", 480)), "rotate": int(c.get("rotate", 0))}
                for name, c in cfg.cameras.items()
            },
            "offsets_deg": {j: float(v) for j, v in cfg.offsets_deg.items()},
            "limits_deg": {j: [float(v[0]), float(v[1])] for j, v in cfg.limits_deg.items()},
        },
        "limits": {**{k: getattr(cfg.limits, k) for k in LIMIT_KEYS}, "box": {a: [float(v) for v in cfg.limits.box[a]] for a in ("x", "y")}},
        "chess": {
            "enabled": bool(chess.get("enabled", False)),
            **{k: float(chess.get(k, setup[k])) for k in CHESS_KEYS},
            "bin": [float(v) for v in chess.get("bin", setup["bin"])],
            "camera": str(chess.get("camera", setup["camera"])),
        },
    }


def read(path: Path) -> dict:
    return values_of(_raw(path))


# ---------------------------------------------------------------------- checking
def _number(value, what: str, lo: float | None = None, hi: float | None = None) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or value != value:
        raise ConfigError(f"{what}: a number is needed")
    if (lo is not None and value < lo) or (hi is not None and value > hi):
        raise ConfigError(f"{what}: {value} is outside {lo} to {hi}")
    return float(value)


def _integer(value, what: str, lo: int, hi: int) -> int:
    number = _number(value, what, lo, hi)
    if number != int(number):
        raise ConfigError(f"{what}: a whole number is needed")
    return int(number)


def _pair(value, what: str, lo: float, hi: float) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != 2:
        raise ConfigError(f"{what}: two numbers are needed")
    return [_number(value[0], what, lo, hi), _number(value[1], what, lo, hi)]


def check(values: dict) -> dict:
    """The values from the page, cleaned; raises ConfigError naming the first entry that cannot be used."""
    try:
        agent, sim, real, limits, chess = (values[k] for k in ("agent", "sim", "real", "limits", "chess"))
        out: dict = {"mode": values["mode"], "agent": {"model": agent["model"], "effort": agent["effort"]}, "sim": {"scene": sim["scene"]}}
        if out["mode"] not in ("sim", "real"):
            raise ConfigError("Start mode: must be the simulation or the real arm")
        if out["agent"]["model"] not in MODELS or out["agent"]["effort"] not in EFFORTS:
            raise ConfigError("Model or effort: unknown")
        if out["sim"]["scene"] not in SCENES:
            raise ConfigError(f"Scene: unknown scene {out['sim']['scene']!r}")

        port, robot_id = str(real["port"]).strip(), str(real["robot_id"]).strip()
        if any(c.isspace() or ord(c) < 32 for c in port) or len(port) > 200:
            raise ConfigError("Serial port: must be a device name without spaces, such as /dev/tty.usbmodem1234 or COM3")
        if out["mode"] == "real" and not port:
            raise ConfigError("Start mode: to start on the real arm, the serial port has to be chosen first")
        if not ROBOT_ID.fullmatch(robot_id):
            raise ConfigError("Calibration name: letters, digits, '-', '_' and '.' only")
        cameras, seen = {}, {}
        for name, cam in real["cameras"].items():
            if not CAMERA_NAME.fullmatch(str(name)) or name in RESERVED_CAMERAS:
                raise ConfigError(f"Camera name {name!r}: lower-case letters, digits and '_' (starting with a letter), and not 'twin'")
            index = _integer(cam["index"], f"Camera {name}: index", 0, 15)
            if index in seen:
                raise ConfigError(f"Cameras {seen[index]} and {name} both use index {index}")
            seen[index] = name
            rotate = _integer(cam.get("rotate", 0), f"Camera {name}: rotation", 0, 270)
            if rotate not in (0, 90, 180, 270):
                raise ConfigError(f"Camera {name}: rotation must be 0, 90, 180 or 270")
            cameras[str(name)] = {
                "index": index,
                "width": _integer(cam["width"], f"Camera {name}: width", 160, 4096),
                "height": _integer(cam["height"], f"Camera {name}: height", 120, 4096),
                "rotate": rotate,
            }
        offsets = {}
        for joint, value in real["offsets_deg"].items():
            if joint not in JOINTS:
                raise ConfigError(f"Angle correction: unknown joint {joint!r}")
            if _number(value, f"Angle correction {joint}", -180, 180) != 0.0:
                offsets[joint] = float(value)
        joint_limits = {}
        for joint, value in real["limits_deg"].items():
            if joint not in ARM_JOINTS:
                raise ConfigError(f"Joint limit: unknown joint {joint!r}")
            lo, hi = _pair(value, f"Joint limit {joint}", -360, 360)
            if not lo < hi:
                raise ConfigError(f"Joint limit {joint}: the first angle must be smaller than the second")
            joint_limits[joint] = [lo, hi]
        out["real"] = {
            "port": port,
            "robot_id": robot_id,
            "auto_park_s": _number(real["auto_park_s"], "Automatic parking", 0, 3600),
            "cameras": cameras,
            "offsets_deg": offsets,
            "limits_deg": joint_limits,
        }

        box = {axis: _pair(limits["box"][axis], f"Workspace {axis}", -0.6, 0.6) for axis in ("x", "y")}
        for axis, (lo, hi) in box.items():
            if not lo < hi:
                raise ConfigError(f"Workspace {axis}: the first value must be smaller than the second")
        out["limits"] = {
            "max_speed_deg_s": _number(limits["max_speed_deg_s"], "Top speed", 5, 180),
            "table_z": _number(limits["table_z"], "Table height", -0.2, 0.3),
            "default_grip_force": _number(limits["default_grip_force"], "Grip force", 0.05, MAX_GRIP_FORCE),
            "box": box,
        }
        out["chess"] = {
            "enabled": bool(chess["enabled"]),
            "square": _number(chess["square"], "Chess: square", 0.015, 0.06),
            "x0": _number(chess["x0"], "Chess: distance of the board", 0.05, 0.4),
            "y0": _number(chess["y0"], "Chess: centre line", -0.3, 0.3),
            "surface_z": _number(chess["surface_z"], "Chess: board thickness", 0.0, 0.1),
            "piece_diameter": _number(chess["piece_diameter"], "Chess: piece thickness", 0.004, 0.04),
            "bin": _pair(chess["bin"], "Chess: box for captured pieces", -0.5, 0.5),
            "camera": str(chess["camera"]).strip(),
        }
        if not CAMERA_NAME.fullmatch(out["chess"]["camera"]):
            raise ConfigError("Chess: camera must be the name of a camera")
        return out
    except (KeyError, TypeError, AttributeError) as e:
        raise ConfigError(f"The configuration is incomplete: {type(e).__name__} {e}") from None


# ---------------------------------------------------------------------- writing
def _same(a, b) -> bool:
    if isinstance(a, (list, tuple)) and isinstance(b, (list, tuple)):
        return len(a) == len(b) and all(_same(x, y) for x, y in zip(a, b))
    if isinstance(a, bool) or isinstance(b, bool):
        return a is b or a == b and type(a) is type(b)
    if isinstance(a, (int, float)) and isinstance(b, (int, float)):
        return float(a) == float(b)
    return a == b


def _table(doc, *names):
    """The table doc[a][b]..., created where it is missing."""
    node = doc
    for name in names:
        if name not in node:
            node[name] = _new_table()
        node = node[name]
    return node


def _new_table():
    return tomlkit.table()


def _put(table, key: str, value) -> None:
    """Set table[key]. A new entry goes right after the table's last entry, not behind the comments that
    introduce the next section (TOML attaches those to the end of this one)."""
    if key in table:
        old = table[key]
        if isinstance(value, float) and value == int(value) and isinstance(old, int) and not isinstance(old, bool):
            value = int(value)  # the file says 40, not 40.0: keep it that way
        table[key] = value
        return
    container = table if isinstance(table, tomlkit.TOMLDocument) else table.value
    body = container.body
    plain = [i for i, (k, item) in enumerate(body) if k is not None and not isinstance(item, (Table, AoT))]
    tables = [i for i, (k, item) in enumerate(body) if isinstance(item, (Table, AoT))]
    if isinstance(value, dict) and not isinstance(value, InlineTable):
        value = _as_table(value)
    if isinstance(value, Table):
        table[key] = value
    elif plain and plain[-1] + 1 < len(body):
        container._insert_at(plain[-1] + 1, key, tomlkit.item(value))
    elif not plain and tables:
        container._insert_at(0, key, tomlkit.item(value))
    else:
        table[key] = value


def _as_table(values: dict):
    table = _new_table()
    for k, v in values.items():
        table[k] = v
    return table


def _set(doc, section: tuple, key: str, new, old) -> None:
    """Write one entry, unless it already has that value."""
    if not _same(new, old):
        _put(_table(doc, *section), key, new)


def _sync(doc, section: tuple, new: dict) -> None:
    """Make a table whose keys come and go (cameras, joints) match `new`, touching only what differs.

    A table that ends up empty stays in the file: the comments at its end introduce the next section.
    """
    if not new:
        node = doc
        for part in section:
            node = node.get(part) if isinstance(node, dict) else None
            if node is None:
                return  # not in the file, and nothing to put there
    table = _table(doc, *section)
    for key in [k for k in table if k not in new]:
        del table[key]
    for key, value in new.items():
        if isinstance(value, dict):
            if key not in table:
                _put(table, key, value)
                continue
            for k, v in value.items():
                if k not in table[key] or not _same(table[key][k], v):
                    _put(table[key], k, v)
            for k in [k for k in table[key] if k not in value]:
                del table[key][k]
        elif key not in table or not _same(table[key], value):
            _put(table, key, value)


def render(text: str, values: dict) -> str:
    """The text of config.toml with `values` (already checked) written into it."""
    new = values
    newline = "\r\n" if "\r\n" in text else "\n"
    text = _edit_camera_headers(text, list(new["real"]["cameras"]))
    doc = tomlkit.parse(text)
    raw = tomllib.loads(text)
    before = values_of(raw)
    _set(doc, (), "mode", new["mode"], before["mode"])
    for key in ("model", "effort"):
        _set(doc, ("agent",), key, new["agent"][key], before["agent"][key])
    _set(doc, ("sim",), "scene", new["sim"]["scene"], before["sim"]["scene"])
    for key in ("port", "robot_id", "auto_park_s"):
        _set(doc, ("real",), key, new["real"][key], before["real"][key])
    in_file = raw.get("real", {})
    # entries that say "nothing" (rotate = 0, a correction of 0) are not written - but they stay where the file has them
    cameras = {
        name: {k: v for k, v in cam.items() if k != "rotate" or v or "rotate" in in_file.get("cameras", {}).get(name, {})}
        for name, cam in new["real"]["cameras"].items()
    }
    if not _same_tables(new["real"]["cameras"], before["real"]["cameras"]):
        _sync(doc, ("real", "cameras"), cameras)
        table = doc["real"]["cameras"] if cameras else {}
        if list(table) != list(cameras):  # the first camera is the large view: the order is part of what was entered
            items = [(name, table[name]) for name in cameras]
            for name in list(table):
                del table[name]
            for name, item in items:
                table[name] = item
    offsets = {**{j: 0.0 for j in in_file.get("offsets_deg", {})}, **new["real"]["offsets_deg"]}
    if not _same_tables(offsets, before["real"]["offsets_deg"]):
        _sync(doc, ("real", "offsets_deg"), offsets)
    if not _same_tables(new["real"]["limits_deg"], before["real"]["limits_deg"]):
        _sync(doc, ("real", "limits_deg"), new["real"]["limits_deg"])
    for key in LIMIT_KEYS:
        _set(doc, ("limits",), key, new["limits"][key], before["limits"][key])
    if not _same_tables(new["limits"]["box"], before["limits"]["box"]):
        box = tomlkit.inline_table()
        box.update({axis: new["limits"]["box"][axis] for axis in ("x", "y")})
        _put(_table(doc, "limits"), "box", box)
    for key in ("enabled", *CHESS_KEYS, "bin", "camera"):
        _set(doc, ("chess",), key, new["chess"][key], before["chess"][key])
    return _tidy(tomlkit.dumps(doc), newline)


HEADING = re.compile(r"^\[{1,2}[^\[\]=]+\]{1,2}\s*(#.*)?$")
CAMERA_HEADING = re.compile(r"^(\[\s*real\s*\.\s*cameras\s*\.\s*)([A-Za-z0-9_-]+)(\s*\]\s*(?:#.*)?)$")


def _edit_camera_headers(text: str, wanted: list[str]) -> str:
    """Rename and remove cameras in the text itself, where they are written as [real.cameras.<name>] sections.

    This way a renamed camera keeps its place (the first camera is the large view) and its comments, and a
    removed one takes only its own lines with it, not the comments below it that introduce the next section.
    Whatever is written differently is left to the general code.
    """
    if '"""' in text or "'''" in text:
        return text  # lines of a multi-line text could look like headings
    lines = text.splitlines(keepends=True)
    found = [(i, m) for i, line in enumerate(lines) if (m := CAMERA_HEADING.match(line.strip()))]
    try:
        present = list(tomllib.loads(text).get("real", {}).get("cameras", {}))
    except tomllib.TOMLDecodeError:
        return text
    if [m.group(2) for _, m in found] != present:
        return text  # not (all) written as sections of their own
    renames = {}
    if len(present) == len(wanted):
        renames = {old: new for old, new in zip(present, wanted) if old != new and old not in wanted and new not in present}
    removed = [name for name in present if name not in wanted and name not in renames]
    drop: set[int] = set()
    for i, m in found:
        name = m.group(2)
        if name in renames:
            end = lines[i][len(lines[i].rstrip("\r\n")):]
            indent = lines[i][: len(lines[i]) - len(lines[i].lstrip())]
            lines[i] = f"{indent}{m.group(1)}{renames[name]}{m.group(3)}{end}"
        elif name in removed:
            stop = next((j for j in range(i + 1, len(lines)) if HEADING.match(lines[j].strip())), len(lines))
            last = max((j for j in range(i, stop) if lines[j].strip() and not lines[j].lstrip().startswith("#")), default=i)
            drop.update(range(i, last + 1))
            if last + 1 < len(lines) and not lines[last + 1].strip() and (i == 0 or not lines[i - 1].strip()):
                drop.add(last + 1)  # the blank line that separated it from what follows
    return "".join(line for i, line in enumerate(lines) if i not in drop)


def _tidy(text: str, newline: str = "\n") -> str:
    """A blank line before every section heading that follows an entry, exactly one newline at the end, the file's line ends."""
    if '"""' in text or "'''" in text:  # a multi-line text: its lines are not ours to touch
        return text
    out: list[str] = []
    for line in text.splitlines():
        if HEADING.match(line) and out and out[-1].strip() and not out[-1].lstrip().startswith("#"):
            out.append("")
        out.append(line)
    return newline.join(out).rstrip("\r\n") + newline


def _asked(values: dict) -> dict:
    """`values` as they read back from a file: corrections of 0 say the same as none."""
    real = {**values["real"], "offsets_deg": {j: v for j, v in values["real"]["offsets_deg"].items() if v}}
    return {**values, "real": real}


def _same_tables(a: dict, b: dict) -> bool:
    return a.keys() == b.keys() and all(_same_tables(a[k], b[k]) if isinstance(a[k], dict) else _same(a[k], b[k]) for k in a)


def save(path: Path, values: dict) -> dict:
    """Check `values` and write them to config.toml. Returns the values as they now read from the file."""
    new = check(values)
    try:
        if path.is_file():
            with path.open(encoding="utf-8", newline="") as f:  # as it is, line ends included
                text = f.read()
        else:  # first save: start from the commented example if it is there
            example = path.with_name("config.example.toml")
            text = example.read_text(encoding="utf-8") if example.is_file() else ""
    except UnicodeDecodeError as e:
        raise ConfigError(f"{path.name} cannot be read: {e}. Correct the file in a text editor first.") from None
    try:
        out = render(text, new)
    except (tomllib.TOMLDecodeError, ConfigError) as e:
        raise ConfigError(f"{path.name} cannot be read: {e}. Correct the file in a text editor first.") from None
    except (tomlkit.exceptions.TOMLKitError, ValueError, TypeError, AttributeError, KeyError) as e:
        # e.g. a section written on one line ({ ... }) that would now need entries of its own
        raise ConfigError(f"{path.name} is written in a way the app cannot change ({e}). Make this change in a text editor. Nothing was changed.") from None
    # the file as it would be written must load, and must say what was asked for
    try:
        raw = tomllib.loads(out)
        cfg = parse_config(raw)
        ChessSetup(**{k: (tuple(v) if k == "bin" else v) for k, v in cfg.chess.items() if k != "enabled"})
        known = {f.name for f in fields(Limits)}
        assert set(raw.get("limits", {})) <= known, "unknown entries in [limits]"
        written = _asked(values_of(raw))
        differ = [k for k in new if not (_same_tables(written[k], _asked(new)[k]) if isinstance(new[k], dict) else _same(written[k], new[k]))]
        assert not differ, f"it would not say what was entered for: {', '.join(differ)}"
        assert list(written["real"]["cameras"]) == list(new["real"]["cameras"]), "the cameras would not be in the order entered"
    except (tomllib.TOMLDecodeError, ConfigError, TypeError, AssertionError) as e:
        raise ConfigError(f"The configuration could not be written in a form the app can read back ({e}). Nothing was changed.") from None
    if path.is_file():
        path.with_name(path.name + ".bak").write_bytes(path.read_bytes())
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w", encoding="utf-8", newline="") as f:
        f.write(out)
    os.replace(tmp, path)
    return values_of(raw)


# ---------------------------------------------------------------------- what is connected
def list_ports(configured: str = "") -> list[dict]:
    """Serial ports of this computer; `usb` marks those that look like a USB adapter (the arm's controller is one)."""
    try:
        from serial.tools import list_ports as tool

        ports = tool.comports()
    except ImportError:  # pyserial comes with LeRobot; without it there is no arm to find either
        ports = []
    found = []
    for p in ports:
        device = p.device
        if sys.platform == "darwin" and device.startswith("/dev/cu."):  # LeRobot's own tools name the tty.* twin
            twin = "/dev/tty." + device[len("/dev/cu.") :]
            device = twin if os.path.exists(twin) else device
        usb = p.vid is not None or "usb" in device.lower()
        label = " ".join(x for x in (p.manufacturer, p.description if p.description and p.description != "n/a" else None) if x)
        found.append({"device": device, "label": label, "usb": usb, "connected": True})
    found.sort(key=lambda d: (not d["usb"], d["device"]))
    if configured and configured not in {d["device"] for d in found}:
        found.append({"device": configured, "label": "configured, but not connected now", "usb": False, "connected": False})
    return found


def calibration_names() -> list[str]:
    """Names of the LeRobot calibrations of SO-101 follower arms on this computer."""
    try:
        from lerobot.utils.constants import HF_LEROBOT_CALIBRATION

        folder = Path(HF_LEROBOT_CALIBRATION) / "robots" / "so_follower"
        return sorted(f.stem for f in folder.glob("*.json"))
    except Exception:  # noqa: BLE001 - LeRobot is optional (simulation only)
        return []


def detect_cameras(backend=None, max_index: int = 6) -> list[dict]:
    """A picture from every camera index that answers, to tell the cameras apart.

    Cameras the running app already has open are read through it; the others are opened briefly.
    """
    import cv2

    in_use = dict(getattr(backend, "camera_indices", {}) or {})  # index -> name
    found = []
    for index in range(max_index):
        frame, name = None, in_use.get(index)
        if name is not None:
            try:
                frame = backend.capture(name)
            except Exception:  # noqa: BLE001 - shown as "no picture"
                frame = None
        else:
            cap = cv2.VideoCapture(index)
            try:
                if cap.isOpened():
                    for _ in range(4):  # the first frames of many webcams are dark
                        ok, got = cap.read()
                        frame = got if ok else frame
            finally:
                cap.release()
        if frame is None and name is None:
            continue
        entry = {"index": index, "used_as": name, "width": None, "height": None, "image": None}
        if frame is not None:
            h, w = frame.shape[:2]
            small = cv2.resize(frame, (320, max(1, round(320 * h / w))))
            ok, jpg = cv2.imencode(".jpg", small, [cv2.IMWRITE_JPEG_QUALITY, 70])
            entry.update(width=w, height=h, image=base64.b64encode(jpg.tobytes()).decode() if ok else None)
        found.append(entry)
    return found
