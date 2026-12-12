"""MuJoCo model of the SO-101 and the simulated table-top scenes.

Coordinate frame used everywhere in this project (the "robot frame"):
origin at the bottom centre of the robot base, x forward, y to the robot's left,
z up. The table surface is the plane z = 0. All lengths are metres.
"""

from __future__ import annotations

from pathlib import Path

import mujoco
import numpy as np

ASSET_DIR = Path(__file__).parent / "assets" / "so101"
ROBOT_XML = ASSET_DIR / "so101.xml"

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll", "gripper"]
ARM_JOINTS = JOINTS[:5]
TCP_SITE = "tcp"  # grasp centre between the jaws (see so101.xml)

# Fixed cameras of the simulation. "top" looks straight down, image-up = +x (away from the robot).
def _look_at(name: str, pos: tuple, target: tuple, fovy: float) -> str:
    """A camera at `pos` looking at `target`, image-up as close to world +z as possible."""
    d = np.subtract(target, pos).astype(float)
    d /= np.linalg.norm(d)
    x = np.cross(d, [0, 0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(x, d)
    axes = " ".join(f"{v:.4f}" for v in [*x, *y])
    return f'<camera name="{name}" pos="{pos[0]} {pos[1]} {pos[2]}" xyaxes="{axes}" fovy="{fovy}"/>'


SIM_CAMERAS = {
    "top": '<camera name="top" pos="0.25 0 0.62" xyaxes="0 -1 0 1 0 0" fovy="58"/>',
    "side": _look_at("side", (0.66, -0.50, 0.40), (0.20, 0.02, 0.05), 48),
}

_COLORS = {
    "red": "0.85 0.12 0.10 1",
    "green": "0.10 0.65 0.20 1",
    "blue": "0.10 0.25 0.85 1",
    "yellow": "0.95 0.80 0.05 1",
}


def _cube(name: str, color: str, x: float, y: float, size: float = 0.028, yaw: float = 0.0) -> str:
    h = size / 2
    return f"""
    <body name="{name}" pos="{x} {y} {h}" euler="0 0 {yaw}">
      <freejoint name="{name}"/>
      <geom name="{name}" type="box" size="{h} {h} {h}" rgba="{_COLORS[color]}" mass="0.025"
            friction="1.6 0.02 0.001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"/>
    </body>"""


def _bin(name: str, x: float, y: float, inner: float = 0.10, height: float = 0.035, rgba: str = "0.55 0.55 0.58 1") -> str:
    t = 0.004
    o = inner / 2 + t / 2
    walls = "".join(
        f'<geom type="box" pos="{px} {py} {height / 2}" size="{sx} {sy} {height / 2}" rgba="{rgba}"/>'
        for px, py, sx, sy in [
            (o, 0, t / 2, inner / 2 + t),
            (-o, 0, t / 2, inner / 2 + t),
            (0, o, inner / 2 + t, t / 2),
            (0, -o, inner / 2 + t, t / 2),
        ]
    )
    floor = f'<geom type="box" pos="0 0 0.001" size="{inner / 2} {inner / 2} 0.001" rgba="{rgba}"/>'
    return f'<body name="{name}" pos="{x} {y} 0">{walls}{floor}</body>'


def _chess_objects() -> str:
    from .chess_game import ChessSetup, sim_scene_objects  # imported late: that module needs this one

    return sim_scene_objects(ChessSetup())


SCENES: dict[str, dict] = {
    "cubes": {
        "title": "Four cubes and a bin",
        "objects": lambda: (
            _cube("cube_red", "red", 0.24, 0.06, yaw=0)
            + _cube("cube_green", "green", 0.30, -0.04, yaw=0.4)
            + _cube("cube_blue", "blue", 0.20, -0.09, yaw=-0.3)
            + _cube("cube_yellow", "yellow", 0.33, 0.08, yaw=0.7)
            + _bin("bin", 0.20, 0.19)
        ),
    },
    "sort": {
        "title": "Sort cubes (two bins)",
        "objects": lambda: (
            _cube("cube_red", "red", 0.22, 0.03, size=0.024)
            + _cube("cube_red2", "red", 0.31, -0.05, size=0.024, yaw=0.5)
            + _cube("cube_blue", "blue", 0.27, 0.06, size=0.024, yaw=-0.4)
            + _cube("cube_blue2", "blue", 0.19, -0.05, size=0.024, yaw=0.2)
            + _bin("bin_left", 0.18, 0.20)
            + _bin("bin_right", 0.18, -0.20, rgba="0.80 0.78 0.70 1")
        ),
    },
    "chess": {"title": "Chess board", "objects": lambda: _chess_objects(), "park_pan": -90.0},
    "empty": {"title": "Empty table", "objects": lambda: ""},
}


def scene_xml(scene: str | None) -> str:
    """Full MJCF for the robot standing on a table. `scene=None` gives robot + table only."""
    objects = SCENES[scene]["objects"]() if scene else ""
    cameras = "".join(SIM_CAMERAS.values())
    return f"""
<mujoco model="so101_scene">
  <include file="{ROBOT_XML.name}"/>
  <option timestep="0.002" integrator="implicitfast" cone="elliptic" impratio="10" noslip_iterations="3"/>
  <visual>
    <headlight diffuse="0.35 0.35 0.35" ambient="0.30 0.30 0.30" specular="0 0 0"/>
    <global offwidth="1280" offheight="960"/>
    <quality shadowsize="2048"/>
  </visual>
  <asset>
    <texture type="skybox" builtin="gradient" rgb1="0.75 0.80 0.85" rgb2="0.35 0.40 0.45" width="256" height="1536"/>
    <texture type="2d" name="table" builtin="checker" rgb1="0.80 0.78 0.74" rgb2="0.76 0.74 0.70"
             mark="edge" markrgb="0.62 0.60 0.56" width="200" height="200"/>
    <material name="table" texture="table" texuniform="true" texrepeat="10 10" reflectance="0.02"/>
  </asset>
  <worldbody>
    <light pos="0.2 0 1.5" dir="0 0 -1" directional="true" diffuse="0.35 0.35 0.35"/>
    <light pos="0.6 -0.4 1.0" dir="-0.3 0.3 -1" diffuse="0.15 0.15 0.15"/>
    <geom name="table" type="plane" size="0 0 0.05" material="table" friction="1.2 0.02 0.001"/>
    {cameras}
    {objects}
  </worldbody>
</mujoco>
"""


def load_model(scene: str | None = None) -> mujoco.MjModel:
    """Compile the scene. Mesh paths are resolved relative to the robot XML directory."""
    # The scene is generated as a string, so the robot XML and its meshes are handed
    # to the compiler as in-memory assets.
    assets = {ROBOT_XML.name: ROBOT_XML.read_bytes()}
    for mesh in (ASSET_DIR / "assets").iterdir():
        assets[f"assets/{mesh.name}"] = mesh.read_bytes()
    return mujoco.MjModel.from_xml_string(scene_xml(scene), assets)
