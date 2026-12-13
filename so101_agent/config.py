"""Configuration, read from `config.toml` in the working directory (see `config.example.toml`)."""

from __future__ import annotations

import tomllib
from dataclasses import dataclass, field, fields
from pathlib import Path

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
        raw = tomllib.loads(path.read_text()) if path.is_file() else {}
    except tomllib.TOMLDecodeError as e:
        raise ConfigError(f"{path.name} cannot be read: {e}") from None
    cfg = parse_config(raw, **overrides)
    cfg.path = path
    return cfg


def parse_config(raw: dict, **overrides) -> Config:
    """The configuration from the contents of a config.toml. Raises ConfigError for entries that cannot be used."""
    cfg = Config()
    agent, sim, real = raw.get("agent", {}), raw.get("sim", {}), raw.get("real", {})
    try:
        cfg.mode = raw.get("mode", cfg.mode)
        cfg.host = raw.get("host", cfg.host)
        cfg.port = int(raw.get("port", cfg.port))
        cfg.model = agent.get("model", cfg.model)
        cfg.effort = agent.get("effort", cfg.effort)
        cfg.scene = sim.get("scene", cfg.scene)
        cfg.serial_port = real.get("port", cfg.serial_port)
        cfg.robot_id = real.get("robot_id", cfg.robot_id)
        cfg.cameras = real.get("cameras", {})
        cfg.offsets_deg = real.get("offsets_deg", {})
        cfg.limits_deg = real.get("limits_deg", {})
        cfg.auto_park_s = float(real.get("auto_park_s", cfg.auto_park_s))
    except (TypeError, ValueError, AttributeError) as e:
        raise ConfigError(f"config.toml: {e}") from None
    cfg.chess = dict(raw.get("chess", {}))
    known = {f.name for f in fields(Limits)}
    for key, value in raw.get("limits", {}).items():
        if key not in known:
            raise ConfigError(f"config.toml: unknown entry [limits] {key}")
        setattr(cfg.limits, key, value)
    cfg.overrides = {k: v for k, v in overrides.items() if v is not None}
    for key, value in cfg.overrides.items():
        setattr(cfg, key, value)
    if cfg.mode not in ("sim", "real"):
        raise ConfigError(f"mode must be 'sim' or 'real', not {cfg.mode!r}")
    if cfg.mode == "sim":
        cfg.auto_park_s = 0.0
    return cfg
