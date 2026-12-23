"""Chess with the arm: board geometry, physical execution of moves, reading the position from a camera.

The board lies in front of the robot with the robot's own pieces nearest to the base. The rules are
handled by python-chess; this module turns a legal move into grasps and checks the result.

What the SO-101 needs from a chess set (found in the simulation, see README):
  * squares of about 30 mm - smaller leaves no room for the fingers, larger does not fit the reach,
  * pieces that are slim where they are held (about 14 mm) and not taller than about 40 mm.

Pieces are always grasped diagonally to the board, because next to a piece there is no room for a
finger, but across the corner of its square there is.

The camera above the board does three things: it tells which squares are occupied by which colour
(to find the human's move and to check the board after the robot's), it finds where a piece really
stands on its square before the arm reaches for it, and it notices when the arm has put a piece
down badly, which is then put down once more.
"""

from __future__ import annotations

import logging
import math
import threading
import time
from dataclasses import dataclass, field, replace

import chess
import numpy as np

from .kinematics import KinematicsError, width_to_percent
from .robot import Blocked, Robot, RobotError, Stopped

log = logging.getLogger(__name__)
PIECE_LETTERS = {chess.PAWN: "P", chess.KNIGHT: "N", chess.BISHOP: "B", chess.ROOK: "R", chess.QUEEN: "Q", chess.KING: "K"}


# wrist angles to try for travelling over the board: close to the base the wrist camera would touch the arm at some of them
TRAVEL_ROLLS = (0.0, 45.0, -45.0, 90.0, -90.0)


class ChessError(Exception):
    """A chess move could not be played. The message is meant to be read by the agent or shown to the user."""


class NoMatch(ChessError):
    """The camera picture fits no legal move."""


class BoardMisplaced(ChessError):
    """The board lies too far from where it should be to play on it."""


@dataclass
class ChessSetup:
    """Where the board is and what the pieces look like. Lengths in metres, robot frame.

    surface_z is the height of the playing surface above the table (the thickness of the board).
    """

    square: float = 0.030
    x0: float = 0.125  # edge of the board nearest to the robot
    y0: float = 0.0  # centre line of the board
    turn_deg: float = 0.0  # how far the board is turned about its middle, seen from above, counter-clockwise
    surface_z: float = 0.0  # height of the playing surface above the table
    piece_diameter: float = 0.014  # thickness of a piece where the gripper holds it
    heights: dict = field(default_factory=lambda: {"P": 0.024, "N": 0.030, "B": 0.030, "R": 0.030, "Q": 0.034, "K": 0.038})
    grip_depth: float = 0.008  # the TCP is this far below the top of the piece when grasping
    clearance: float = 0.005  # gap between each jaw and the piece while descending
    jaw_contact: float = 0.0095  # from the TCP to where the tip of the fixed jaw touches a piece held near its top
    bin: tuple = (0.20, -0.215)  # centre of the box into which the robot drops captured pieces
    bin_size: float = 0.10
    camera: str = "top"

    def __post_init__(self) -> None:
        # heights given for some pieces only (in config.toml) are added to the usual ones, they do not replace them
        self.heights = {**ChessSetup.__dataclass_fields__["heights"].default_factory(), **dict(self.heights)}

    def height(self, piece_type: int) -> float:
        return float(self.heights[PIECE_LETTERS[piece_type]])

    @property
    def tallest(self) -> float:
        return max(self.heights.values())


def square_xy(setup: ChessSetup, square: int, robot_color: bool) -> tuple[float, float]:
    """Centre of a square on the table. The robot's back rank is the row nearest to the base."""
    f, r = chess.square_file(square), chess.square_rank(square)
    if robot_color == chess.BLACK:
        row, col = 7 - r, f - 3.5  # black sits behind rank 8 and has the a-file on its right (-y)
    else:
        row, col = r, 3.5 - f
    return on_board(setup, setup.square * (row - 3.5), setup.square * col)


def on_board(setup: ChessSetup, along: float, across: float) -> tuple[float, float]:
    """Table position of a point given from the middle of the board: `along` away from the robot, `across` to its left."""
    a = math.radians(setup.turn_deg)
    cx, cy = setup.x0 + 4 * setup.square, setup.y0
    return cx + along * math.cos(a) - across * math.sin(a), cy + along * math.sin(a) + across * math.cos(a)


# --------------------------------------------------------------------------- simulated chess set
SIM_COLORS = {"light": "0.74 0.70 0.56 1", "dark": "0.30 0.45 0.30 1", "w": "0.84 0.84 0.80 1", "b": "0.10 0.10 0.11 1"}
SIM_HUMAN_BIN = (0.30, 0.215)


def body_name(color: bool, piece_type: int, start_square: int) -> str:
    return f"chess_{'w' if color else 'b'}{PIECE_LETTERS[piece_type]}_{chess.square_name(start_square)}"


def sim_scene_objects(setup: ChessSetup, robot_color: bool = chess.BLACK) -> str:
    """MJCF for a board (drawn on the table), 32 pieces in the starting position, spare queens and two boxes."""
    s, out, turn = setup.square, [], math.radians(setup.turn_deg)
    for sq in chess.SQUARES:
        x, y = square_xy(setup, sq, robot_color)
        dark = (chess.square_file(sq) + chess.square_rank(sq)) % 2 == 0
        out.append(
            f'<geom type="box" pos="{x:.4f} {y:.4f} {setup.surface_z + 0.0003}" size="{s / 2} {s / 2} 0.0003" '
            f'euler="0 0 {turn}" rgba="{SIM_COLORS["dark" if dark else "light"]}" contype="0" conaffinity="0"/>'
        )
    cx = setup.x0 + 4 * s
    if setup.surface_z > 0:  # a board with a thickness: the pieces stand on it, and the arm can hit it
        t = setup.surface_z / 2
        out.append(f'<geom type="box" pos="{cx:.4f} {setup.y0} {t}" size="{4 * s + 0.006} {4 * s + 0.006} {t}" euler="0 0 {turn}" rgba="0.50 0.36 0.22 1" friction="1.2 0.02 0.001"/>')
    out.append(f'<geom type="box" pos="{cx:.4f} {setup.y0} {setup.surface_z + 0.0001}" size="{4 * s + 0.006} {4 * s + 0.006} 0.0001" euler="0 0 {turn}" rgba="0.50 0.36 0.22 1" contype="0" conaffinity="0"/>')

    def piece(name: str, color: bool, piece_type: int, x: float, y: float) -> str:
        h, r = setup.height(piece_type), setup.piece_diameter / 2
        rgba = SIM_COLORS["w" if color else "b"]
        return f"""
    <body name="{name}" pos="{x:.4f} {y:.4f} {setup.surface_z + h / 2}">
      <freejoint/>
      <geom type="cylinder" size="{r} {h / 2}" rgba="{rgba}" mass="0.006"
            friction="1.3 0.02 0.001" condim="4" solref="0.004 1" solimp="0.95 0.99 0.001"/>
      <geom type="cylinder" pos="0 0 {-h / 2 + 0.0015}" size="{r + 0.002} 0.0015" rgba="{rgba}" mass="0.004" friction="1.3 0.02 0.001"/>
    </body>"""

    board = chess.Board()
    for sq, p in board.piece_map().items():
        out.append(piece(body_name(p.color, p.piece_type, sq), p.color, p.piece_type, *square_xy(setup, sq, robot_color)))
    for i, color in enumerate((chess.WHITE, chess.BLACK)):  # spare queens for promotions, parked off the table view
        out.append(piece(f"chess_{'w' if color else 'b'}Q_spare", color, chess.QUEEN, -0.30, 0.40 + 0.05 * i))
    from .model import _bin  # local import: model.py imports this module for the scene

    out.append(_bin("chess_bin_robot", *setup.bin, inner=setup.bin_size))
    out.append(_bin("chess_bin_human", *SIM_HUMAN_BIN, inner=setup.bin_size, rgba="0.80 0.78 0.70 1"))
    return "".join(out)


# --------------------------------------------------------------------------- reading the board from a camera
class BoardReader:
    """Tells for every square whether it is empty or holds a white or a black piece.

    Two cues per square: how uneven the square looks (a piece adds an outline, a side wall and a
    shadow; an empty square is flat), and how dark its darker quarter is (the top of a black piece is
    darker than anything else on the board and fills a good part of the square). Neither needs the piece to stand exactly in the middle. The
    thresholds are learned from one image of the known starting position, so the reader adapts to
    the board, the pieces and the light.
    """

    def __init__(self, setup: ChessSetup, calibration, camera: str):
        self.setup, self.cal, self.camera = setup, calibration, camera
        self.thresholds: dict[str, float] | None = None
        self.colors: dict[str, np.ndarray] | None = None  # typical colours (LAB): 'w'/'b' piece tops, 'light'/'dark' squares
        self.blob_height: dict[str, float] = {}

    def _pixel(self, x: float, y: float, z: float) -> tuple[float, float]:
        cam, table_z = self._camera()
        if cam is not None and cam[2] > z:  # a point above the table appears where its line of sight meets the table
            k = (cam[2] - table_z) / (cam[2] - z)
            x, y = cam[0] + (x - cam[0]) * k, cam[1] + (y - cam[1]) * k
        return self.cal.table_to_pixel(self.camera, x, y)

    def _camera(self) -> tuple[list | None, float]:
        """Position of the camera, if the calibration knows it, and the height of the table plane its mapping is for."""
        entry = self.cal.data.get(self.camera, {})
        return entry.get("camera_position"), float(entry.get("table_z", 0.0))

    def _features(self, image: np.ndarray, robot_color: bool) -> dict[int, tuple[float, float]]:
        """{square: (unevenness, brightness of the darker quarter)}."""
        import cv2

        lab = cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)
        s, out = self.setup, {}
        z = s.surface_z + 0.8 * min(s.heights.values())  # roughly the height of the tops of the pieces
        half = 0.30 * s.square

        def box(x: float, y: float, d: float) -> np.ndarray:
            pts = np.array([self._pixel(x + a, y + b, z) for a in (-d, d) for b in (-d, d)])
            u0, v0 = np.floor(pts.min(axis=0)).astype(int)
            u1, v1 = np.ceil(pts.max(axis=0)).astype(int) + 1
            if u0 < 0 or v0 < 0 or u1 > image.shape[1] or v1 > image.shape[0]:
                raise ChessError(f"Camera {self.camera!r} does not see the whole board. Move the camera or the board.")
            return lab[v0:v1, u0:u1].reshape(-1, 3)

        for sq in chess.SQUARES:
            x, y = square_xy(s, sq, robot_color)
            pixels = box(x, y, half)
            out[sq] = (float(pixels.std(axis=0).sum()), float(np.percentile(pixels[:, 0], 25)))
        return out

    @staticmethod
    def _split(feats: dict, board: chess.Board) -> tuple[float, dict | None]:
        """How clearly the squares of a known position differ (1 = just enough), and the thresholds between them if they do."""
        empty = [feats[sq][0] for sq in chess.SQUARES if board.piece_at(sq) is None]
        full = [feats[sq][0] for sq in chess.SQUARES if board.piece_at(sq) is not None]
        white = [feats[sq][1] for sq in chess.SQUARES if (p := board.piece_at(sq)) and p.color]
        black = [feats[sq][1] for sq in chess.SQUARES if (p := board.piece_at(sq)) and not p.color]
        clear = min(min(full) / max(max(empty) * 1.5, 1e-6), (min(white) - max(black)) / 20)
        if clear < 1.0:
            return clear, None
        return clear, {"occupied": float(np.sqrt(min(full) * max(max(empty), 1.0))), "white": (min(white) + max(black)) / 2}

    def learn(self, image: np.ndarray, robot_color: bool) -> None:
        """`image` must show the starting position with nothing covering the board."""
        self.learn_thresholds(image, robot_color)
        self._learn_colors(image, robot_color)

    def learn_thresholds(self, image: np.ndarray, robot_color: bool) -> None:
        start = chess.Board()
        self.thresholds = self._split(self._features(image, robot_color), start)[1]
        if self.thresholds is None:
            raise ChessError(
                "The board camera cannot read the starting position reliably (pieces not set up, something covering the board, "
                "too little contrast, or the camera calibration is off)."
            )

    def find_board(self, image: np.ndarray, robot_color: bool) -> ChessSetup:
        """Roughly (to a few mm) where the board lies in a picture of the starting position, up to 18 mm from the setup.

        Where the squares are looked for in the right place, the tops of all white pieces look alike, and so do
        those of all black pieces and all empty squares of one colour. Beside it, edges and shadows get in.
        """
        lab, s, start = self._lab(image), self.setup, chess.Board()
        groups: dict[str, list] = {"w": [], "b": [], "light": [], "dark": []}
        for sq in chess.SQUARES:
            piece, (x, y) = start.piece_at(sq), square_xy(s, sq, robot_color)
            if piece is not None:
                groups["w" if piece.color else "b"].append((x, y, s.surface_z + s.height(piece.piece_type)))
            else:
                groups["light" if (chess.square_file(sq) + chess.square_rank(sq)) % 2 else "dark"].append((x, y, s.surface_z))
        steps, uneven = np.arange(-0.018, 0.0181, 0.003), {}
        for dx in steps:
            for dy in steps:
                total = 0.0
                for points in groups.values():
                    uv = np.round([self._pixel(x + dx, y + dy, z) for x, y, z in points]).astype(int)
                    if uv.min() < 0 or uv[:, 0].max() >= lab.shape[1] or uv[:, 1].max() >= lab.shape[0]:
                        break
                    seen = lab[uv[:, 1], uv[:, 0]]
                    total += float(np.abs(seen - np.median(seen, axis=0)).sum(axis=1).mean())
                else:
                    uneven[float(dx), float(dy)] = total
        if not uneven:
            return s
        least = min(uneven.values())
        good = [d for d, v in uneven.items() if v <= 1.3 * least + 2.0]  # anywhere on the tops is as good: take the middle
        dx, dy = np.mean(good, axis=0)
        return replace(s, x0=s.x0 + float(dx), y0=s.y0 + float(dy))

    def measure_board(self, image: np.ndarray, robot_color: bool) -> tuple[ChessSetup, float] | None:
        """Where the board really lies, from all pieces of the starting position, and how well they agree on it (m).

        One piece may stand anywhere on its square; the 32 together show where the squares are.
        """
        want, seen = [], []
        for sq, piece in chess.Board().piece_map().items():
            x, y = square_xy(self.setup, sq, robot_color)
            found = self.locate(image, x, y, self.setup.height(piece.piece_type), "w" if piece.color else "b")
            if found is not None:
                want.append((x, y))
                seen.append(found)
        if len(want) < 24:
            return None
        s, a, b = self.setup, np.array(want), np.array(seen)
        middle = np.array([s.x0 + 4 * s.square, s.y0])
        p, q = a - a.mean(0), b - b.mean(0)
        turn = math.atan2(float((p[:, 0] * q[:, 1] - p[:, 1] * q[:, 0]).sum()), float((p * q).sum()))
        rot = np.array([[math.cos(turn), -math.sin(turn)], [math.sin(turn), math.cos(turn)]])
        now = b.mean(0) + rot @ (middle - a.mean(0))
        rest = np.linalg.norm(q - p @ rot.T, axis=1)
        setup = replace(s, x0=s.x0 + float(now[0] - middle[0]), y0=float(now[1]), turn_deg=s.turn_deg + math.degrees(turn))
        return setup, float(np.percentile(rest, 90))

    def refresh(self, image: np.ndarray, robot_color: bool, board: chess.Board) -> None:
        """Follow the light: learn again from a picture that was just found to show `board`. Daylight fades during a game."""
        thresholds = self._split(self._features(image, robot_color), board)[1]
        if thresholds is None:
            return  # read correctly, but with little to spare: what was learned before stays
        self.thresholds = thresholds
        if self.colors is not None:
            self.colors = self._sample_colors(image, robot_color, board)

    def _lab(self, image: np.ndarray) -> np.ndarray:
        import cv2

        return cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)

    def _sample_colors(self, image: np.ndarray, robot_color: bool, start: chess.Board) -> dict[str, np.ndarray]:
        lab, s = self._lab(image), self.setup
        samples: dict[str, list] = {"w": [], "b": [], "light": [], "dark": []}
        for sq in chess.SQUARES:
            x, y = square_xy(s, sq, robot_color)
            piece = start.piece_at(sq)
            if piece is not None:  # the middle of the top of the piece
                u, v = self._pixel(x, y, s.surface_z + s.height(piece.piece_type))
                key, r = ("w" if piece.color else "b"), 1
            else:
                u, v = self._pixel(x, y, s.surface_z)
                key, r = ("light" if (chess.square_file(sq) + chess.square_rank(sq)) % 2 else "dark"), 3
            u, v = int(round(u)), int(round(v))
            samples[key].append(lab[v - r : v + r + 1, u - r : u + r + 1].reshape(-1, 3))
        # what lies around the board (its rim, the table): a dark rim must not be taken for part of a black piece
        half = 4 * s.square
        for key, d in (("rim", 0.003), ("around", 0.02)):
            samples[key] = []
            for t in np.linspace(-half, half, 17):
                for edge in ((-half - d, t), (half + d, t), (t, -half - d), (t, half + d)):
                    u, v = (int(round(c)) for c in self._pixel(*on_board(s, *edge), s.surface_z))
                    if 0 <= v < lab.shape[0] and 0 <= u < lab.shape[1]:
                        samples[key].append(lab[v : v + 1, u : u + 1].reshape(-1, 3))
        colors = {k: np.median(np.concatenate(v), axis=0) for k, v in samples.items() if v}
        for key in ("rim", "around"):  # useless as a cue if it looks like one of the piece colours
            if key in colors and min(float(np.linalg.norm(colors[key] - colors[c])) for c in ("w", "b")) < 45:
                del colors[key]
        return colors

    def _learn_colors(self, image: np.ndarray, robot_color: bool) -> None:
        s, start = self.setup, chess.Board()
        self.colors = self._sample_colors(image, robot_color, start)
        # Seen at an angle, a piece is a blob stretching from its foot to its top. Which height the middle of
        # that blob stands for depends on how the sides of the pieces look in this light: fit it per colour
        # on the starting position, where every piece is known to stand on its square.
        self.blob_height = {}
        for key in ("w", "b"):
            fits = []
            for k in np.arange(0.2, 1.01, 0.05):
                self.blob_height[key] = float(k)
                errors = []
                for sq, piece in start.piece_map().items():
                    if ("w" if piece.color else "b") != key:
                        continue
                    x, y = square_xy(s, sq, robot_color)
                    found = self.locate(image, x, y, s.height(piece.piece_type), key)
                    errors.append(math.hypot(found[0] - x, found[1] - y) if found else 0.02)
                fits.append((float(np.mean(errors)), float(k)))
            self.blob_height[key] = min(fits)[1]

    def locate(self, image: np.ndarray, x: float, y: float, height: float, color: str, reach: float | None = None) -> tuple[float, float] | None:
        """Where a piece of the given colour ('w'/'b') and height really stands, searched around (x, y).

        Returns the table position of its axis, or None if no such piece is found there. Humans rarely put
        a piece in the middle of its square, and the arm is a few millimetres off too.
        """
        import cv2

        if self.colors is None:
            return None
        s = self.setup
        reach = reach if reach is not None else 0.62 * s.square
        mid = s.surface_z + self.blob_height.get(color, 0.65) * height  # the blob of a piece in the image is centred on about this height
        corners = np.array([self._pixel(x + a, y + b, mid) for a in (-reach, reach) for b in (-reach, reach)])
        u0, v0 = np.floor(corners.min(axis=0)).astype(int)
        u1, v1 = np.ceil(corners.max(axis=0)).astype(int) + 1
        if u0 < 0 or v0 < 0 or u1 > image.shape[1] or v1 > image.shape[0]:
            return None
        lab = self._lab(image[v0:v1, u0:u1])
        dist = {k: np.linalg.norm(lab - c, axis=2) for k, c in self.colors.items()}
        others = np.minimum.reduce([d for k, d in dist.items() if k != color])
        mask = ((dist[color] < others) & (dist[color] < 60)).astype(np.uint8)
        # a piece on the board cannot show outside the outline of the board (taken at table height and at the piece's top)
        half = 4 * s.square
        outline = np.array(
            [self._pixel(*on_board(s, a * half, b * half), z) for z in (s.surface_z, s.surface_z + height) for a in (-1, 1) for b in (-1, 1)], dtype=np.float32
        )
        inside = np.zeros_like(mask)
        cv2.fillConvexPoly(inside, np.round(cv2.convexHull(outline).reshape(-1, 2) - (u0, v0)).astype(np.int32), 1)
        mask &= inside
        scale = np.linalg.norm(np.subtract(self._pixel(x + 0.01, y, mid), self._pixel(x, y, mid))) / 0.01  # pixels per metre
        # drop everything narrower than about half a piece: thin shadows, and a rim of the board in the colour of the pieces
        k = max(2, int(round(0.5 * s.piece_diameter * scale)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (k, k)))
        count, labels, stats, centroids = cv2.connectedComponentsWithStats(mask, connectivity=8)
        expect = np.subtract(self._pixel(x, y, mid), (u0, v0))
        least = 0.35 * math.pi * (s.piece_diameter / 2 * scale) ** 2
        best = None
        for i in range(1, count):
            if stats[i, cv2.CC_STAT_AREA] < least:
                continue
            d = float(np.linalg.norm(centroids[i] - expect))
            if best is None or d < best[0]:
                best = (d, centroids[i])
        if best is None or best[0] > reach * scale:
            return None
        u, v = best[1] + (u0, v0)
        tx, ty = self.cal.pixel_to_table(self.camera, float(u), float(v))
        cam, table_z = self._camera()
        if cam is not None and cam[2] > mid:  # back from the table plane to the height of the blob's centre
            k = (cam[2] - mid) / (cam[2] - table_z)
            tx, ty = cam[0] + (tx - cam[0]) * k, cam[1] + (ty - cam[1]) * k
        return float(tx), float(ty)


    def forget(self) -> None:
        """Drop what was learned from an earlier game: this one is played without the camera."""
        self.thresholds, self.colors, self.blob_height = None, None, {}

    def read(self, image: np.ndarray, robot_color: bool) -> dict[int, str | None]:
        """{square: 'w' | 'b' | None}."""
        if self.thresholds is None:
            raise ChessError("The board camera is not used in this game (it could not read the starting position).")
        t = self.thresholds
        return {sq: (None if rough < t["occupied"] else ("w" if dark > t["white"] else "b")) for sq, (rough, dark) in self._features(image, robot_color).items()}


def occupancy(board: chess.Board) -> dict[int, str | None]:
    return {sq: (("w" if p.color else "b") if (p := board.piece_at(sq)) else None) for sq in chess.SQUARES}


def differences(expected: dict, seen: dict) -> list[str]:
    names = {"w": "a white piece", "b": "a black piece", None: "empty"}
    return [f"{chess.square_name(sq)}: expected {names[expected[sq]]}, camera sees {names[seen[sq]]}" for sq in chess.SQUARES if expected[sq] != seen[sq]]


# --------------------------------------------------------------------------- the game
class ChessGame:
    """One game between the human and the robot, including the pieces on the table."""

    def __init__(self, robot: Robot, setup: ChessSetup | None = None, calibration=None, sim_backend=None):
        setup = setup or ChessSetup()
        # from here on surface_z is a height in the robot's frame: the table need not be at z = 0
        self.table_z = float(robot.limits.table_z)
        self.robot, self.setup, self.sim = robot, replace(setup, surface_z=setup.surface_z + self.table_z), sim_backend
        self.configured = self.setup  # the board as config.toml describes it; `setup` is where the camera then finds it
        self.reader = BoardReader(self.setup, calibration, self.setup.camera) if calibration is not None else None
        self.lock = threading.RLock()
        self.board = chess.Board()
        self.robot_color = chess.BLACK
        self.active = False
        self.heights: dict[int, float] = {}
        self.bodies: dict[int, str] = {}  # simulation only: which body stands on which square
        self.last_yaw: dict[int, float] = {}  # per piece (by square): jaw direction of its last grasp
        self._checked: tuple | None = None  # the board that check_setup() last found playable
        self._last_read: np.ndarray | None = None  # picture that read_camera() read last
        self._image: np.ndarray | None = None  # picture of the board taken before the current move
        self.dropped = 0  # pieces in the robot's box
        self.human_taken = 0
        self.note = ""  # last thing worth telling the user (e.g. "please put a queen on e1")
        self.vision_ok: bool | None = None
        self._state: dict | None = None  # what state() last returned
        self._begun: tuple | None = None  # (position, move) of a robot move that failed half-way ...
        self._steps_done: list[tuple] = []  # ... and the steps of it that were completed

    # ------------------------------------------------------------ setup
    @property
    def human_color(self) -> bool:
        return not self.robot_color

    def xy(self, square: int) -> tuple[float, float]:
        return square_xy(self.setup, square, self.robot_color)

    def new_game(self, human_plays: str = "white") -> dict:
        """Start from the initial position. In the simulation the pieces are set up; on the real table the human does that."""
        if human_plays not in ("white", "black"):
            raise ChessError("human_plays must be 'white' or 'black'")
        if not self.robot.backend.torque_on:
            raise ChessError("Switch the motors on first: the arm has to move out of the way of the board.")
        with self.lock:
            self.robot_color = chess.BLACK if human_plays == "white" else chess.WHITE
            self.board = chess.Board()
            self.heights = {sq: self.setup.height(p.piece_type) for sq, p in self.board.piece_map().items()}
            self.last_yaw = {}
            self.dropped = self.human_taken = 0
            self.note = ""
            self._begun, self._steps_done = None, []
            self.active = False  # while the arm folds away and the camera takes its first look
            self._image = None
            self._place_board(self.configured)
            if self.sim is not None:
                self._sim_setup()
            else:
                self.check_setup()
            if not self._park():
                raise ChessError("The arm could not fold away from the board. Clear its way (and release STOP), then start the game again.")
            self.vision_ok = None
            if self.reader is not None and self.reader.cal.has(self.setup.camera):
                time.sleep(0.4)
                try:
                    self.note = self._first_look(self.robot.backend.capture(self.setup.camera))
                    self.vision_ok = True
                except BoardMisplaced:
                    self._place_board(self.configured)
                    raise
                except Exception as e:  # noqa: BLE001 - also a camera that delivers no picture
                    # The game is played all the same, without the camera: moves are entered by clicking and the
                    # arm aims at the middle of the squares. (A camera that looks at the board at a flat angle
                    # cannot tell the squares apart: the pieces cover each other.)
                    log.warning("chess: the board camera is not used: %s", e)
                    self.reader.forget()
                    self._place_board(self.configured)
                    self.note = (
                        f"The board camera is not used in this game: {e} Enter your moves by clicking them here; "
                        "the arm aims at the middle of the squares. If the pieces are not set up yet, set them up and start again."
                    )
            if self.setup is not self.configured and self.sim is None:
                self.check_setup()  # the board lies a little elsewhere than configured: is all of it still in reach?
            self.active = True
            return self.state()

    def _place_board(self, setup: ChessSetup) -> None:
        """Take the board to lie where `setup` says."""
        self.setup = setup
        if self.reader is not None:
            self.reader.setup = setup
        self.robot.clear_height = self.clear_height

    @property
    def clear_height(self) -> float:
        """TCP height at which the gripper, with or without a piece, is above everything on the board."""
        return self.setup.surface_z + self.setup.tallest + 0.045

    SHIFT_LIMIT = 0.015  # a board further than this from where it should be is not played on ...
    TURN_LIMIT = 4.0  # ... nor one that is turned by more than this (deg)
    AGREE = 0.004  # how well the pieces must agree on where the board is for the arm to aim by the camera

    def _first_look(self, image: np.ndarray) -> str:
        """Learn the starting position from a picture and find out where the board really lies. Returns what the user should know.

        The camera was calibrated with the arm, so where the camera sees the board is where the arm finds it. A ruler
        is rarely that exact, and a few millimetres are what decides between beside a piece and on top of it.
        """
        reader, color = self.reader, self.robot_color
        self._place_board(reader.find_board(image, color))
        reader.learn(image, color)
        measured = reader.measure_board(image, color)
        if reader._camera()[0] is None:
            # Calibrated at one height only: the camera is good enough to tell which squares are taken, but the tops of the
            # pieces appear shifted by an unknown amount.
            if measured is None or measured[1] > self.AGREE or self._displaced(measured[0], self.configured) > self.AGREE:
                reader.colors = None
                self._place_board(self.configured)
                reader.learn_thresholds(image, color)
                return (
                    "The camera reads the moves, but the arm aims at the middle of the squares: the camera calibration does not say "
                    "where the camera is. Calibrate it with points at two heights to have the arm look where each piece stands."
                )
            return ""
        if measured is not None:
            near = self._displaced(measured[0], self.configured) <= self.TRUST  # as good as where it should be
            self._place_board(self.configured if near else measured[0])
            reader.learn(image, color)
            measured = reader.measure_board(image, color)
        if measured is None or measured[1] > self.AGREE:
            reader.colors = None
            return "The camera reads the moves, but it does not find the pieces exactly enough to guide the arm, which aims at the middle of the squares."
        s, c = self.setup, self.configured
        away, left = s.x0 - c.x0, s.y0 - c.y0
        turn = s.turn_deg - c.turn_deg
        if math.hypot(away, left) > self.SHIFT_LIMIT or abs(turn) > self.TURN_LIMIT:
            raise BoardMisplaced(f"The board does not lie where it should: the camera sees it off by {self._offset_text(away, left, turn)}. Move it and start again.")
        if self._displaced(s, c) > self.TRUST:
            return f"The camera sees the board a little off its configured place ({self._offset_text(away, left, turn)}). The game allows for that."
        return ""

    @staticmethod
    def _offset_text(away: float, left: float, turn: float) -> str:
        parts = []
        if abs(away) >= 0.0015:
            parts.append(f"{abs(away) * 1000:.0f} mm {'further from' if away > 0 else 'closer to'} the robot")
        if abs(left) >= 0.0015:
            parts.append(f"{abs(left) * 1000:.0f} mm further to the robot's {'left' if left > 0 else 'right'}")
        if abs(turn) >= 0.5:
            parts.append(f"turned {abs(turn):.1f} degrees {'counter-clockwise' if turn > 0 else 'clockwise'}")
        return ", ".join(parts)

    @staticmethod
    def _displaced(a: ChessSetup, b: ChessSetup) -> float:
        """The largest distance between the corners of two boards (m)."""
        half = 4 * a.square
        return max(math.dist(on_board(a, i * half, j * half), on_board(b, i * half, j * half)) for i in (-1, 1) for j in (-1, 1))

    def check_setup(self) -> None:
        """Raises ChessError if this arm cannot play on this board: a square out of reach, pieces too thin to feel.

        Asked before the game, because otherwise it shows in the middle of a move. The joint limits are those of the
        arm that is connected, which are narrower than the model's.
        """
        s = self.setup
        if self._checked == (s, self.robot_color):
            return
        if width_to_percent(s.piece_diameter) < 4.8:  # Robot.gripper takes anything narrower for closed jaws
            raise ChessError(f"Pieces {s.piece_diameter * 1000:.0f} mm thick are too thin: the gripper cannot tell them from nothing. They need about 10 mm or more where they are held.")
        bad = self._out_of_reach(s)
        if bad:
            others = sorted((mm / 1000 for mm in range(115, 161, 5)), key=lambda x: abs(x - s.x0))
            better = next((x for x in others if not self._out_of_reach(replace(s, x0=x), first=True)), None)
            hint = f" With the board {better * 100:.1f} cm from the middle of the base (x0 = {better:.3f}) all of it is in reach." if better else " No distance of the board helps: a thinner board or lower pieces are needed."
            raise ChessError(f"The arm cannot play on the whole board as it lies now; out of reach: {', '.join(bad)}.{hint}")
        self._checked = (s, self.robot_color)

    def _out_of_reach(self, setup: ChessSetup, first: bool = False) -> list[str]:
        """Squares (and the box) that the arm cannot take a piece from or carry one to. first: stop at the first one.

        Only the nearest and the furthest rank are tried: too close and too far are what goes wrong, and the squares
        in between are easier than both.
        """
        bad: list[str] = []
        kin, given = self.robot.kin, self.setup
        low, high = min(setup.heights.values()), setup.tallest
        travel = setup.surface_z + high + 0.012 - setup.grip_depth  # + the height of the piece that is carried
        self.setup = setup
        try:
            for sq in chess.SquareSet(chess.BB_RANK_1 | chess.BB_RANK_8):
                x, y = square_xy(setup, sq, self.robot_color)
                try:
                    for h in (low, high):
                        z = setup.surface_z + h - setup.grip_depth
                        self.robot._check_target(x, y, z)
                        self._grasp(x, y, z)
                        self._reachable(kin, x, y, travel + h)
                except (RobotError, KinematicsError):
                    bad.append(chess.square_name(sq))
                    if first:
                        return bad
            try:
                z = max(self.table_z + 0.045 + high - setup.grip_depth, travel + high)
                self.robot._check_target(*setup.bin, z)
                self._reachable(kin, *setup.bin, z)
            except (RobotError, KinematicsError):
                bad.append("the box for captured pieces")
        finally:
            self.setup = given
        return bad

    @staticmethod
    def _reachable(kin, x: float, y: float, z: float) -> None:
        for roll in TRAVEL_ROLLS:
            try:
                kin.ik_auto(x, y, z, roll)
                return
            except KinematicsError as e:
                last = e
        raise last

    def _sim_setup(self) -> None:
        self.bodies, poses = {}, {}
        for sq, p in self.board.piece_map().items():
            name = body_name(p.color, p.piece_type, sq)
            x, y = self.xy(sq)
            poses[name] = (x, y, self.setup.surface_z + self.heights[sq] / 2)
            self.bodies[sq] = name
        for i, c in enumerate("wb"):
            poses[f"chess_{c}Q_spare"] = (-0.30, 0.40 + 0.05 * i, self.setup.height(chess.QUEEN) / 2)
        self.sim.set_object_poses(poses)

    # ------------------------------------------------------------ state
    def state(self) -> dict:
        """The game as the app shows it. Never waits for a robot move to finish.

        A robot move holds the lock for as long as the arm is busy with the pieces, and the app asks for the
        state several times a second: meanwhile it gets the last state, which is still the true one.
        """
        if not self.lock.acquire(timeout=0.05):
            if self._state is not None:
                return dict(self._state)
            self.lock.acquire()
        try:
            self._state = self._read_state()
            return dict(self._state)
        finally:
            self.lock.release()

    def _read_state(self) -> dict:
        b = self.board
        # a draw that could be claimed (threefold repetition, fifty moves) does not end the game by itself
        outcome = b.outcome(claim_draw=False)
        result = None
        if outcome is not None:
            who = {True: "White wins", False: "Black wins", None: "Draw"}[outcome.winner]
            result = f"{who} ({outcome.termination.name.lower().replace('_', ' ')})"
        return {
            "active": self.active,
            "fen": b.fen(),
            "turn": "white" if b.turn else "black",
            "robot_plays": "white" if self.robot_color else "black",
            "robots_turn": self.active and outcome is None and b.turn == self.robot_color,
            "humans_turn": self.active and outcome is None and b.turn != self.robot_color,
            "move_number": b.fullmove_number,
            "in_check": b.is_check(),
            "result": result,
            "last_move": b.peek().uci() if b.move_stack else None,
            "moves_san": chess.Board().variation_san(b.move_stack) if b.move_stack else "",
            "legal_moves": sorted(m.uci() for m in b.legal_moves),
            "pieces": {chess.square_name(sq): p.symbol() for sq, p in b.piece_map().items()},
            "note": self.note,
            "vision": self.vision_ok,
        }

    def describe(self) -> str:
        """Text for the agent: position, whose turn, legal moves."""
        s = self.state()
        b = self.board
        lines = [
            f"You play {s['robot_plays']}. Move {s['move_number']}, {s['turn']} to move."
            + (" The side to move is in check." if s["in_check"] else ""),
            f"FEN: {s['fen']}",
            str(b),
            f"Game so far: {s['moves_san'] or '(no moves yet)'}",
        ]
        if s["result"]:
            lines.append(f"The game is over: {s['result']}.")
        elif s["robots_turn"]:
            lines.append("Your legal moves: " + " ".join(b.san(m) for m in b.legal_moves))
        else:
            lines.append("It is the human's turn.")
        return "\n".join(lines)

    # ------------------------------------------------------------ the robot's move
    def robot_move(self, text: str, ignore_camera: bool = False) -> dict:
        """Play a move for the robot: checks it, moves the pieces, updates the game, compares with the camera.

        Before the arm moves, the camera must see the board as the game has it. ignore_camera: play although it does not.
        """
        with self.lock:
            if not self.active:
                raise ChessError("No game is running. The operator starts one in the app.")
            b = self.board
            if b.is_game_over():
                raise ChessError("The game is over.")
            if b.turn != self.robot_color:
                raise ChessError("It is the human's turn, not yours.")
            move = self._parse(text)
            san = b.san(move)
            if self.robot.holding and self.robot.check_hold():
                # the next grasp would open the gripper wherever it is and drop the piece onto the others
                raise ChessError("The gripper is still holding a piece from an earlier attempt. Put it back on its square (place) first, then play the move.")
            self._play_physically(move, ignore_camera)
            b.push(move)
            self._begun, self._steps_done = None, []
            self.note = ""
            if move.promotion:
                self._after_promotion(move)
            self.state()  # the app shows the new position now, not only when the arm has folded away
            out = {"played": san, "uci": move.uci()}
            self._park()
            if not (move.promotion and self.sim is None):  # on the real board the pawn is still to be swapped by hand
                self._straighten(move.to_square)
            if self.robot.holding:
                out["still_holding"] = "The gripper still holds the piece: it could not be put down again. Place it on its square."
            problems = self.compare_with_camera()
            if problems:
                out["camera_check"] = "MISMATCH after your move - " + "; ".join(problems[:8])
            elif problems is not None:
                out["camera_check"] = "the camera sees the expected position"
            out["position"] = self.describe()
            return out

    def _parse(self, text: str) -> chess.Move:
        text = text.strip()
        try:
            move = chess.Move.from_uci(text.lower())
            if move in self.board.legal_moves:
                return move
            if not move.promotion and chess.Move(move.from_square, move.to_square, chess.QUEEN) in self.board.legal_moves:
                return chess.Move(move.from_square, move.to_square, chess.QUEEN)
        except ValueError:
            pass
        try:
            move = self.board.parse_san(text)
        except ValueError:
            move = None
        if not move or move not in self.board.legal_moves:  # "--" parses as a move that passes the turn
            legal = " ".join(self.board.san(m) for m in self.board.legal_moves)
            raise ChessError(f"{text!r} is not a legal move in this position. Legal moves: {legal}")
        return move

    def _play_physically(self, move: chess.Move, ignore_camera: bool = False) -> None:
        b = self.board
        if not self.robot.backend.torque_on:
            raise ChessError("The motors are off. The operator has to switch them on in the app first.")
        steps: list[tuple] = []  # what the arm has to do, in order
        if b.is_capture(move):
            victim = move.to_square
            if b.is_en_passant(move):
                victim = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
            steps.append(("capture", victim))
        steps.append(("move", move.from_square, move.to_square))
        if b.is_castling(move):
            rank = chess.square_rank(move.from_square)
            kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
            steps.append(("move", chess.square(7 if kingside else 0, rank), chess.square(5 if kingside else 3, rank)))
        # A move that failed after its first step (the captured piece is in the box already, the king has castled
        # but the rook has not) is taken up where it stopped. No other move fits the board any more.
        key = (b.fen(), move.uci())
        if self._steps_done and self._begun != key:
            raise ChessError(
                f"The move {self._begun[1]} was begun and not finished ({self._told(self._steps_done)}). "
                f"Play {self._begun[1]} again to finish it; what is done already is not repeated."
            )
        self._begun = key
        try:
            self._look()
            if not ignore_camera:
                self._check_before()
            for step in steps:
                if step in self._steps_done:
                    continue
                if step[0] == "capture":
                    try:
                        self._to_bin(step[1])
                    finally:
                        if step[1] not in self.heights:  # the piece has left the board, even if the arm was stopped afterwards
                            self._steps_done.append(step)
                else:
                    self._transfer(step[1], step[2])
                    self._steps_done.append(step)
        except RobotError as e:
            done = f" Already done: {self._told(self._steps_done)}; that part is not repeated when you play {move.uci()} again." if self._steps_done else ""
            held = " The gripper is still holding something: put it back where it belongs first." if self.robot.holding else ""
            raise ChessError(
                f"The move could not be completed physically: {e} The game state was NOT advanced.{done}{held} Look at the board "
                "with the camera, put the pieces right with the normal tools if needed, then try again."
            ) from None

    def _check_before(self) -> None:
        """Refuse to reach into a board that is not as the game has it (a move not made yet, a piece knocked over, a hand)."""
        if self._image is None or self.reader.thresholds is None:
            return
        seen = self.reader.read(self._image, self.robot_color)
        expected = {sq: (v if sq in self.heights else None) for sq, v in occupancy(self.board).items()}
        wrong = [sq for sq in chess.SQUARES if expected[sq] != seen[sq]]
        # also when the odd square is elsewhere: a piece that was knocked over lies in the way of the arm, too
        if wrong:
            raise ChessError(
                "The arm has not moved: the camera does not see the board as the game has it. "
                + "; ".join(differences(expected, seen)[:8])
                + ". Look at the board. If the human's move has not been made on it yet, or a piece or a hand is in the wrong place, ask the operator to "
                "put that right and play the move again. Only if you have looked and the board is right, play it with ignore_camera = true."
            )

    @staticmethod
    def _told(steps: list[tuple]) -> str:
        return ", ".join(
            f"the piece on {chess.square_name(s[1])} was put into the box" if s[0] == "capture" else f"{chess.square_name(s[1])} went to {chess.square_name(s[2])}"
            for s in steps
        )

    # ------------------------------------------------------------ where the pieces really stand
    TRUST = 0.0025  # the camera is good to about 2 mm: smaller deviations from the middle of a square are ignored
    TIDY = 0.005  # a piece that the arm left further than this from the middle of its square is put down again

    def _look(self) -> None:
        """Take a picture of the board (arm folded away) for locating the pieces of the coming move."""
        self._image = None
        if self.reader is None or self.reader.colors is None or not self.reader.cal.has(self.setup.camera):
            return
        if not self._park():
            return  # the arm may be in the picture
        time.sleep(0.25)
        try:
            self._image = self.robot.backend.capture(self.setup.camera)
        except Exception as e:  # noqa: BLE001 - no picture: the move is played without looking
            log.warning("chess: no picture from camera %r: %s", self.setup.camera, e)

    def _where(self, square: int) -> tuple[float, float]:
        """Position of the piece on a square: seen by the camera if possible, else the middle of the square."""
        x, y = self.xy(square)
        piece = self.board.piece_at(square)
        if self._image is None or piece is None or square not in self.heights:
            return x, y
        found = self.reader.locate(self._image, x, y, self.heights[square], "w" if piece.color else "b")
        if found is None or math.hypot(found[0] - x, found[1] - y) < self.TRUST:
            return x, y
        return found

    def _straighten(self, square: int) -> None:
        """After a move: if the piece ended up well off the middle of its square, put it down once more."""
        if square not in self.heights or self.robot.stop_event.is_set():
            return
        self._look()
        x, y = self.xy(square)
        fx, fy = self._where(square)
        if math.hypot(fx - x, fy - y) < self.TIDY:
            return
        try:
            self._transfer(square, square)
            self._park()
        except RobotError:
            self._park()  # the comparison with the camera that follows tells what the board looks like now

    # ------------------------------------------------------------ grasping
    def _occupied(self) -> set[int]:
        return set(self.heights)

    def _grasp(self, x: float, y: float, z: float, blocked: set[tuple[int, int]] | None = None, pitch: float = 90.0, avoid: float | None = None, only: float | None = None) -> tuple[float, float]:
        """Jaw direction (yaw, deg) and gripper pitch for a grasp at (x, y, z): the diagonal with more room.

        A grasp centres the piece along the jaws only. `avoid` is the direction of the piece's previous grasp:
        taking the other diagonal this time stops small sideways errors from adding up over several moves.
        `only` leaves no choice of the direction.
        """
        best = None
        for yaw, steps in ((45.0, ((1, 1), (-1, -1))), (135.0, ((-1, 1), (1, -1)))):
            if only is not None and yaw != only:
                continue
            try:
                roll = self.robot.roll_for_yaw(x, y, z, yaw, pitch)
                kin = self.robot.kin
                q, p = kin.ik_auto(x, y, z, roll, prefer=pitch)
                axis, reach = kin.jaw_axis(q), self.setup.clearance + 0.003  # the hand is shifted a little along the jaws
                for sign in (-1, 1):
                    kin.ik_auto(x + sign * reach * axis[0], y + sign * reach * axis[1], z, roll, prefer=p)
            except (RobotError, KinematicsError):
                continue
            crowd = sum(1 for st in steps if blocked and st in blocked)
            # a tilted gripper sets a piece down tilted, so an upright grasp comes first; then the emptier diagonal
            score = (abs(p - pitch) > 2.0, crowd, yaw == avoid, abs(p - pitch), abs(roll))
            if best is None or score < best[0]:
                best = (score, yaw, p)
        if best is None:
            raise RobotError(f"The gripper cannot reach x={x:.3f} y={y:.3f} z={z:.3f} for a diagonal grasp.")
        return best[1], best[2]

    def _neighbours(self, square: int, ignore: set[int] = frozenset()) -> set[tuple[int, int]]:
        """Occupied neighbour squares as steps (dx, dy) in the robot frame (units of one square)."""
        x, y = self.xy(square)
        out = set()
        for sq in self._occupied() - {square} - set(ignore):
            ox, oy = self.xy(sq)
            dx, dy = round((ox - x) / self.setup.square), round((oy - y) / self.setup.square)
            if max(abs(dx), abs(dy)) == 1:
                out.add((dx, dy))
        return out

    def _carry_height(self, h: float) -> float:
        """TCP height at which a held piece of height h clears everything on the board."""
        tallest = max(self.heights.values(), default=self.setup.tallest)
        return self.setup.surface_z + tallest + 0.012 + (h - self.setup.grip_depth)

    def _height(self, square: int) -> float:
        if square not in self.heights:
            raise RobotError(f"No piece is known to stand on {chess.square_name(square)}.")
        return self.heights[square]

    def _pick(self, square: int, pitch: float = 90.0, only: float | None = None) -> tuple[float, float]:
        s, h = self.setup, self._height(square)
        x, y = self._where(square)
        zg = s.surface_z + h - s.grip_depth
        yaw, p = self._grasp(x, y, zg, self._neighbours(square), pitch, self.last_yaw.get(square), only)
        self.last_yaw[square] = yaw
        self._go_above(x, y, self._carry_height(h))
        got = self.robot.pick(x, y, zg, width=s.piece_diameter, yaw=yaw, lift=self._carry_height(h) - zg, clearance=s.clearance, pitch=p, jaw_offset=s.jaw_contact)
        if not got["holding_object"]:
            raise RobotError(f"The gripper closed on nothing at {chess.square_name(square)} (the piece is not where it should be, or it slipped).")
        return h, p

    def _go_above(self, x: float, y: float, z: float) -> None:
        """Travel at a safe height: straight up first if the gripper is low, then across."""
        self.robot.rise_to(z)
        last: RobotError | None = None
        # close to the base some wrist angles are impossible up here (the wrist camera would touch the arm): try others
        for roll in (None, *TRAVEL_ROLLS):
            for linear in (True, False):
                try:
                    self.robot.move_to(x, y, z, roll=roll, linear=linear)
                    return
                except (Stopped, Blocked):
                    raise  # an arm that has run into something is not sent there again another way
                except RobotError as e:
                    last = e
        raise last

    UPRIGHT = 87.0  # gripper pitch (deg) from which on the gripper points straight down, as far as a piece is concerned

    def _agree(self, src: int, dst: int, z: float) -> tuple[float, float | None]:
        """One pitch, and one jaw direction if it matters, for taking a piece from `src` and setting it down on `dst`.

        A piece stands upright only if the hand holds it at the end as it did at the start. Pointing straight down it may
        turn as it likes in between. A leaning hand may not: taken along one diagonal and set down along the other,
        a piece held at a lean of 20 degrees arrives tilted by 27, tips over the edge of its foot and lands 10-15 mm off.
        """
        ends = ((*self.xy(src), self._neighbours(src)), (*self.xy(dst), self._neighbours(dst, {src})))
        pitch = min(self._grasp(x, y, z, near)[1] for x, y, near in ends)
        if pitch >= self.UPRIGHT:
            return pitch, None
        best: tuple | None = None
        for yaw, steps in ((45.0, {(1, 1), (-1, -1)}), (135.0, {(-1, 1), (1, -1)})):
            try:
                common = min(self._grasp(x, y, z, near, only=yaw)[1] for x, y, near in ends)
            except RobotError:
                continue
            score = (sum(len(near & steps) for *_, near in ends), yaw == self.last_yaw.get(src), -common)
            if best is None or score < best[0]:
                best = (score, common, yaw)
        return (best[1], best[2]) if best else (pitch, None)

    def _transfer(self, src: int, dst: int) -> None:
        s = self.setup
        dx, dy = self.xy(dst)
        h = self._height(src)
        zg = s.surface_z + h - s.grip_depth
        pitch, only = self._agree(src, dst, zg)
        h, p = self._pick(src, pitch, only)
        del self.heights[src]
        try:
            yaw, p_place = self._grasp(dx, dy, zg, self._neighbours(dst), p, only=only)
            carry = self._carry_height(h)
            self._go_above(dx, dy, carry)
            self.robot.place(dx, dy, zg + 0.001, lift=carry - zg, release=width_to_percent(s.piece_diameter + 2 * s.clearance), yaw=yaw, pitch=p_place)
        except RobotError:
            self.heights[src] = h  # the piece did not arrive: for the game it still belongs to the square it came from
            raise
        self.heights[dst] = h
        self.last_yaw[dst] = self.last_yaw.pop(src)
        if self.sim is not None and src != dst:
            self.bodies[dst] = self.bodies.pop(src)

    def _to_bin(self, square: int) -> None:
        s = self.setup
        h, _ = self._pick(square)
        del self.heights[square]
        i = self.dropped % 16
        step = s.bin_size / 4.6
        bx, by = s.bin[0] + (i % 4 - 1.5) * step, s.bin[1] + (i // 4 - 1.5) * step
        z = self.table_z + 0.045 + (h - s.grip_depth)  # above the rim of the box
        try:
            self._go_above(bx, by, max(z, self._carry_height(h)))
            self.robot.place(bx, by, self.table_z + 0.012 + (h - s.grip_depth), lift=0.045, release=width_to_percent(s.piece_diameter + 0.02))
        except RobotError:
            if self.robot.holding:  # still in the gripper: for the game it stands where it stood
                self.heights[square] = h
            raise  # (let go already, or lost on the way: it is off its square, which is what counts for this step)
        finally:
            if square not in self.heights:
                self.last_yaw.pop(square, None)
                self.dropped += 1
                if self.sim is not None:
                    self.bodies.pop(square, None)

    def _park(self) -> bool:
        """Fold the arm away to the side so that the human and the camera see the whole board. False if it could not."""
        if not self.robot.backend.torque_on or self.robot.stop_event.is_set():
            return False
        try:
            self.robot.go_pose("side")  # (with a chess board, 'home' is the same pose); goes straight up first, see clear_height
            return True
        except RobotError as e:
            log.warning("chess: the arm could not fold away: %s", e)
            return False

    def _after_promotion(self, move: chess.Move) -> None:
        sq, name = move.to_square, chess.square_name(move.to_square)
        piece = chess.piece_name(move.promotion)
        if self.sim is not None:  # the simulated hand swaps the pawn for a queen
            x, y = self.xy(sq)
            color = "w" if self.board.piece_at(sq).color else "b"
            if move.promotion == chess.QUEEN and f"chess_{color}Q_spare" not in self.bodies.values():
                self.sim.set_object_pose(self.bodies[sq], -0.35, 0.40 + 0.03 * len(self.bodies), 0.02)
                self.bodies[sq] = f"chess_{color}Q_spare"
                self.heights[sq] = self.setup.height(chess.QUEEN)
                self.sim.set_object_pose(self.bodies[sq], x, y, self.setup.surface_z + self.heights[sq] / 2)
        else:
            self.heights[sq] = self.setup.height(move.promotion)
            self.note = f"Promotion: please replace the pawn on {name} with a {piece}."

    # ------------------------------------------------------------ the human's move
    def human_move(self, text: str | None = None) -> dict:
        """Register the human's move.

        With `text` (e.g. "e2e4") the move is given; in the simulation the pieces are then moved by a
        simulated hand. Without it, the move is read from the board camera.
        """
        with self.lock:
            if not self.active:
                raise ChessError("No game is running.")
            b = self.board
            if b.is_game_over():
                raise ChessError("The game is over.")
            if b.turn == self.robot_color:
                raise ChessError("It is the robot's turn.")
            if text:
                move = self._parse(text)
            else:
                move = self._detect_move()
            san = b.san(move)
            self._apply_human_move(move)
            self.note = ""
            out = {"played": san, "uci": move.uci()}
            if text:
                if self.sim is not None:
                    time.sleep(0.4)
                problems = self.compare_with_camera()
                if problems:
                    out["camera_check"] = "; ".join(problems[:8])
                    if self.sim is None:
                        self.note = f"The camera does not see {san} on the board. Make the move there too. ({out['camera_check']})"
            return out

    def _detect_move(self) -> chess.Move:
        for attempt in range(3):  # the hand may still be leaving the picture
            try:
                return self._match_move(self.read_camera())
            except NoMatch:
                if attempt == 2:
                    raise
                time.sleep(0.5)
        raise AssertionError

    def _match_move(self, seen: dict) -> chess.Move:
        b = self.board
        matches = []
        for m in b.legal_moves:
            b.push(m)
            same = occupancy(b) == seen
            b.pop()
            if same:
                matches.append(m)
        if not matches:
            diff = differences(occupancy(b), seen)
            if not diff:
                raise NoMatch("The camera sees no change on the board. Make your move first.")
            raise NoMatch("The camera cannot match the board to a legal move. What it sees differs from the position before your move at: " + "; ".join(diff[:8]))
        queen = [m for m in matches if m.promotion in (None, chess.QUEEN)]
        return (queen or matches)[0]  # promotions look alike from above: assume a queen

    def _apply_human_move(self, move: chess.Move) -> None:
        b = self.board
        victim = None
        if b.is_capture(move):
            victim = move.to_square
            if b.is_en_passant(move):
                victim = chess.square(chess.square_file(move.to_square), chess.square_rank(move.from_square))
        rook = None
        if b.is_castling(move):
            rank = chess.square_rank(move.from_square)
            kingside = chess.square_file(move.to_square) > chess.square_file(move.from_square)
            rook = (chess.square(7 if kingside else 0, rank), chess.square(5 if kingside else 3, rank))
        if victim is not None:
            self.heights.pop(victim, None)
            self.last_yaw.pop(victim, None)
            if self.sim is not None:
                i = self.human_taken % 16
                step = self.setup.bin_size / 4.6
                self.sim.set_object_pose(self.bodies.pop(victim), SIM_HUMAN_BIN[0] + (i % 4 - 1.5) * step, SIM_HUMAN_BIN[1] + (i // 4 - 1.5) * step, 0.025 + 0.05 * (self.human_taken // 16))
            self.human_taken += 1
        for src, dst in [(move.from_square, move.to_square)] + ([rook] if rook else []):
            self.heights[dst] = self.heights.pop(src, None) or self.setup.height(b.piece_type_at(src))
            self.last_yaw.pop(src, None)  # the hand puts the piece down afresh
            if self.sim is not None:
                self.bodies[dst] = self.bodies.pop(src)
                x, y = self.xy(dst)
                self.sim.set_object_pose(self.bodies[dst], x, y, self.setup.surface_z + self.heights[dst] / 2)
        b.push(move)
        if move.promotion:
            self.heights[move.to_square] = self.setup.height(move.promotion)
            if self.sim is not None:
                self.heights[move.to_square] = self.setup.height(chess.PAWN)  # the simulated pawn body stays
                color = "w" if b.piece_at(move.to_square).color else "b"
                if move.promotion == chess.QUEEN and f"chess_{color}Q_spare" not in self.bodies.values():
                    x, y = self.xy(move.to_square)
                    self.sim.set_object_pose(self.bodies[move.to_square], -0.35, 0.40 + 0.03 * len(self.bodies), 0.02)
                    self.bodies[move.to_square] = f"chess_{color}Q_spare"
                    self.heights[move.to_square] = self.setup.height(chess.QUEEN)
                    self.sim.set_object_pose(self.bodies[move.to_square], x, y, self.setup.surface_z + self.heights[move.to_square] / 2)

    # ------------------------------------------------------------ camera
    def read_camera(self) -> dict[int, str | None]:
        if self.reader is None or not self.reader.cal.has(self.setup.camera):
            raise ChessError(f"Camera {self.setup.camera!r} is not calibrated, so the board cannot be read. Enter the move by hand instead.")
        try:
            image = self.robot.backend.capture(self.setup.camera)
        except Exception as e:  # noqa: BLE001 - e.g. the camera delivers no pictures
            raise ChessError(f"Camera {self.setup.camera!r} gave no picture ({e}). Enter the move by hand instead.") from None
        self._last_read = image
        return self.reader.read(image, self.robot_color)

    def compare_with_camera(self) -> list[str] | None:
        """Differences between the game state and what the camera sees; None if the camera cannot be used."""
        try:
            diff = differences(occupancy(self.board), self.read_camera())
        except ChessError:
            return None
        self.vision_ok = not diff
        if not diff and self._last_read is not None:
            self.reader.refresh(self._last_read, self.robot_color, self.board)
        return diff

    def stop(self) -> None:
        with self.lock:
            self.active = False


class ChessAPI:
    """What Claude's Python code may use of the chess game (the object `game`)."""

    def __init__(self, game: ChessGame):
        self._g = game

    def state(self) -> dict:
        """Position, whose turn it is, legal moves, result."""
        return self._g.state()

    def square_xy(self, square: str) -> tuple[float, float]:
        """Table position (x, y) of the centre of a square, e.g. 'e4'."""
        x, y = self._g.xy(chess.parse_square(square.lower()))
        return round(x, 4), round(y, 4)

    def piece_height(self, square: str) -> float | None:
        """Height (m) of the piece standing on a square, None if the square is empty."""
        return self._g.heights.get(chess.parse_square(square.lower()))

    def read_camera(self) -> dict[str, str | None]:
        """What the board camera sees on each square: 'w', 'b' or None (the arm must be out of the way)."""
        return {chess.square_name(sq): v for sq, v in self._g.read_camera().items()}

    def differences(self) -> list[str]:
        """Squares where the camera disagrees with the game state."""
        return self._g.compare_with_camera() or []
