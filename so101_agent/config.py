"""Configuration, read from `config.toml` in the working directory (see `config.example.toml`)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

from .model import SCENES
from .robot import Limits

MODELS = {
    "claude-opus-5-5": "Claude Opus 5.5",
    "claude-fable-5-2": "Claude Fable 5.2",
    "claude-sonnet-5-5": "Claude Sonnet 5.5",
    "claude-haiku-5-5": "Claude Haiku 5.5",
}
EFFORTS = ["low", "medium", "high", "xhigh"]


class ConfigError(ValueError):
    """Something in the configuration cannot be used; the message says what."""


@dataclass
class Config:
    mode: str = "sim"  # "sim" or "real"
    host: str = "127.0.0.1"
    port: int = 8101
    model: str = "claude-opus-5-5"
    effort: str = "medium"
    scene: str = "cubes"
    # real arm
    serial_port: str = ""
    robot_id: str = "follower"
    cameras: dict = field(default_factory=dict)  # name -> {index, width, height, rotate}
    offsets_deg: dict = field(default_factory=dict)  # joint -> trim in degrees
    limits_deg: dict = field(default_factory=dict)  # joint -> [min, max] in degrees, narrows the calibrated range
    auto_park_s: float = 45.0  # fold the idle arm back after this many seconds (0 = never)
    limits: Limits = field(default_factory=Limits)
    chess: dict = field(default_factory=dict)  # [chess] section: enabled, square, x0, y0, surface_z, piece_diameter, heights, bin, camera
    data_dir: Path = Path("data")
    path: Path = Path("config.toml")  # the file this was read from (it need not exist)
    overrides: dict = field(default_factory=dict)  # what the command line set; it wins over the file when the file is read again

    @property
    def calibration_file(self) -> Path:
        return self.data_dir / f"camera_calibration_{self.mode}.json"


def load_config(path: Path | None = None, **overrides) -> Config:
    path = path or Path("config.toml")
    try:
        raw = tomllib.loads(path.read_text(encoding="utf-8")) if path.is_file() else {}
    except (tomllib.TOMLDecodeError, UnicodeDecodeError) as e:
        raise ConfigError(f"{path.name} cannot be read: {e}") from None
    cfg = parse_config(raw, **overrides)
    cfg.path = path
    return cfg


def parse_config(raw: dict, **overrides) -> Config:
    """The configuration from the contents of a config.toml. Raises ConfigError for entries that cannot be used."""
    cfg = Config()

    def section(where: dict, name: str, title: str) -> dict:
        """A table of the file. Something else under that name (`chess = 5`) is a mistake to report, not to trip over."""
        value = where.get(name, {})
        if not isinstance(value, dict):
            raise ConfigError(f"config.toml: {title} must be a section with entries, not {value!r}")
        return value

    def text(where: dict, key: str, default: str, title: str) -> str:
        value = where.get(key, default)
        if not isinstance(value, str):
            raise ConfigError(f"config.toml: {title} must be a text in quotes, not {value!r}")
        return value

    agent, sim, real = section(raw, "agent", "[agent]"), section(raw, "sim", "[sim]"), section(raw, "real", "[real]")
    cfg.mode = text(raw, "mode", cfg.mode, "mode")
    cfg.host = text(raw, "host", cfg.host, "host")
    cfg.port = raw.get("port", cfg.port)
    if not _number(cfg.port) or cfg.port != int(cfg.port) or not 1 <= cfg.port <= 65535:
        raise ConfigError(f"config.toml: port must be a port number, not {cfg.port!r}")
    cfg.port = int(cfg.port)
    cfg.model = text(agent, "model", cfg.model, "[agent] model")
    cfg.effort = text(agent, "effort", cfg.effort, "[agent] effort")
    cfg.scene = text(sim, "scene", cfg.scene, "[sim] scene")
    cfg.serial_port = text(real, "port", cfg.serial_port, "[real] port")
    cfg.robot_id = text(real, "robot_id", cfg.robot_id, "[real] robot_id")
    cfg.auto_park_s = real.get("auto_park_s", cfg.auto_park_s)
    if not _number(cfg.auto_park_s) or cfg.auto_park_s < 0:
        raise ConfigError(f"config.toml: [real] auto_park_s must be a number of seconds (0 = never), not {cfg.auto_park_s!r}")
    cfg.auto_park_s = float(cfg.auto_park_s)
    cfg.cameras = {}
    for name, cam in section(real, "cameras", "[real.cameras]").items():
        cam = section({name: cam}, name, f"[real.cameras.{name}]")
        for key, value in cam.items():
            if key in ("index", "width", "height", "rotate", "fps") and (not _number(value) or value != int(value) or value < 0):
                raise ConfigError(f"config.toml: [real.cameras.{name}] {key} must be a whole number, not {value!r}")
        cfg.cameras[name] = cam
    cfg.offsets_deg = {}
    for joint, value in section(real, "offsets_deg", "[real.offsets_deg]").items():
        if not _number(value):
            raise ConfigError(f"config.toml: [real.offsets_deg] {joint} must be an angle in degrees, not {value!r}")
        cfg.offsets_deg[joint] = value
    cfg.limits_deg = {}
    for joint, value in section(real, "limits_deg", "[real.limits_deg]").items():
        if not (isinstance(value, (list, tuple)) and len(value) == 2 and all(_number(v) for v in value) and value[0] < value[1]):
            raise ConfigError(f"config.toml: [real.limits_deg] {joint} must be two angles like [-100, 100], not {value!r}")
        cfg.limits_deg[joint] = list(value)
    cfg.chess = dict(section(raw, "chess", "[chess]"))
    known = {f.name for f in fields(Limits)}
    for key, value in section(raw, "limits", "[limits]").items():
        if key not in known:
            raise ConfigError(f"config.toml: unknown entry [limits] {key}")
        setattr(cfg.limits, key, _limit(key, value))
    cfg.overrides = {k: v for k, v in overrides.items() if v is not None}
    for key, value in cfg.overrides.items():
        setattr(cfg, key, value)
    if cfg.mode not in ("sim", "real"):
        raise ConfigError(f"mode must be 'sim' or 'real', not {cfg.mode!r}")
    if cfg.model not in MODELS:
        raise ConfigError(f"config.toml: unknown model {cfg.model!r}; known are {', '.join(MODELS)}")
    if cfg.effort not in EFFORTS:
        raise ConfigError(f"config.toml: unknown effort {cfg.effort!r}; known are {', '.join(EFFORTS)}")
    if cfg.scene not in SCENES:
        raise ConfigError(f"unknown scene {cfg.scene!r}; there are {', '.join(SCENES)}")
    if cfg.mode == "sim":
        cfg.auto_park_s = 0.0
    return cfg


def _number(value) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


# [limits] entries that are divided by, or make no sense at 0 or below
POSITIVE_LIMITS = ("max_speed_deg_s", "max_speed_factor", "stall_deg", "max_radius", "max_z", "max_grip_force", "default_grip_force", "max_temp_c", "warn_temp_c")


def _limit(key: str, value):
    """A [limits] entry as the program needs it; a wrong kind of value is reported here, not at the first motion."""
    if key == "box":
        ok = isinstance(value, dict) and all(
            isinstance(value.get(a), (list, tuple)) and len(value[a]) == 2 and all(_number(v) for v in value[a]) and value[a][0] < value[a][1] for a in ("x", "y")
        )
        if not ok:
            raise ConfigError("config.toml: [limits] box must look like { x = [-0.10, 0.46], y = [-0.40, 0.40] }")
        return {a: [float(v) for v in value[a]] for a in ("x", "y")}
    if not _number(value) or value != value:
        raise ConfigError(f"config.toml: [limits] {key} must be a number, not {value!r}")
    if key in POSITIVE_LIMITS and value <= 0:
        raise ConfigError(f"config.toml: [limits] {key} must be greater than 0, not {value!r}")
    return float(value)
