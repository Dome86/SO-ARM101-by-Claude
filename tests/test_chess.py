"""Chess in the physics simulation: geometry, moving pieces, captures, reading the board with the camera."""

import time

import chess
import numpy as np
import pytest

from so101_agent.backends.sim import SimBackend
from so101_agent.chess_game import ChessError, ChessGame, ChessSetup, square_xy
from so101_agent.robot import Robot
from so101_agent.vision import CameraCalibration


@pytest.fixture()
def table():
    backend = SimBackend("chess")
    backend.connect()
    robot = Robot(backend)
    robot.park_pan = -90.0
    calibration = CameraCalibration()
    calibration.set_projection("top", backend.camera_projection("top"))
    time.sleep(0.3)
    robot.motors_on()
    game = ChessGame(robot, ChessSetup(), calibration, backend)
    yield backend, robot, game
    backend.close()


def piece_at(backend, game, square: str) -> np.ndarray:
    """Where the body that the game believes to be on `square` really is."""
    return np.array(backend.object_positions()[game.bodies[chess.parse_square(square)]])


def off_centre(backend, game, square: str) -> float:
    x, y = game.xy(chess.parse_square(square))
    return float(np.hypot(*(piece_at(backend, game, square)[:2] - (x, y))))


def standing(backend, game) -> bool:
    """Every piece on the board is upright on the board surface (none knocked over)."""
    for sq, name in game.bodies.items():
        z = backend.object_positions()[name][2]
        if abs(z - game.heights[sq] / 2) > 0.004:
            return False
    return True


def test_board_geometry():
    s = ChessSetup()
    # the robot's own back rank is nearest the base, whichever colour it plays
    assert square_xy(s, chess.E8, chess.BLACK)[0] < square_xy(s, chess.E1, chess.BLACK)[0]
    assert square_xy(s, chess.E1, chess.WHITE)[0] < square_xy(s, chess.E8, chess.WHITE)[0]
    # seen from the human's side the a-file is on the left for white, on the right for black
    assert square_xy(s, chess.A1, chess.BLACK)[1] < square_xy(s, chess.H1, chess.BLACK)[1]
    assert square_xy(s, chess.A1, chess.WHITE)[1] > square_xy(s, chess.H1, chess.WHITE)[1]
    x1, y1 = square_xy(s, chess.D4, chess.BLACK)
    x2, y2 = square_xy(s, chess.E5, chess.BLACK)
    assert abs(abs(x2 - x1) - s.square) < 1e-9 and abs(abs(y2 - y1) - s.square) < 1e-9


def test_game_needs_motors_and_a_legal_move(table):
    backend, robot, game = table
    robot.motors_off()
    with pytest.raises(ChessError):
        game.new_game("white")
    robot.motors_on()
    state = game.new_game("white")
    assert state["robot_plays"] == "black" and state["humans_turn"] and state["vision"] is True
    with pytest.raises(ChessError):  # not the robot's turn yet
        game.robot_move("e5")
    game.human_move("e2e4")
    with pytest.raises(ChessError):  # illegal
        game.robot_move("e7e4")
    assert game.state()["moves_san"] == "1. e4"  # nothing was advanced


def test_robot_moves_and_captures(table):
    backend, robot, game = table
    game.new_game("white")
    game.human_move("e2e4")
    out = game.robot_move("d5")
    assert out["played"] == "d5" and "expected position" in out["camera_check"]
    assert off_centre(backend, game, "d5") < 0.007
    game.human_move("b1c3")
    victim = game.bodies[chess.E4]
    out = game.robot_move("dxe4")  # capture: the white pawn goes into the box first
    assert out["played"] == "dxe4" and "expected position" in out["camera_check"]
    assert off_centre(backend, game, "e4") < 0.008
    vx, vy, _ = backend.object_positions()[victim]
    bx, by = game.setup.bin
    assert abs(vx - bx) < game.setup.bin_size / 2 and abs(vy - by) < game.setup.bin_size / 2
    game.human_move("c3e4")  # the human recaptures; the simulated hand takes the pawn away
    out = game.robot_move("Nf6")  # a knight from the back rank, right in front of the base
    assert off_centre(backend, game, "f6") < 0.008
    assert standing(backend, game)
    assert not robot.state()["holding_object"]
    assert game.state()["moves_san"] == "1. e4 d5 2. Nc3 dxe4 3. Nxe4 Nf6"


def test_robot_plays_white_and_castles(table):
    backend, robot, game = table
    state = game.new_game("black")
    assert state["robot_plays"] == "white" and state["robots_turn"]
    for mine, theirs in (("e4", "e7e5"), ("Nf3", "b8c6"), ("Bc4", "f8c5")):
        game.robot_move(mine)
        game.human_move(theirs)
    out = game.robot_move("O-O")
    assert "expected position" in out["camera_check"]
    assert off_centre(backend, game, "g1") < 0.008 and off_centre(backend, game, "f1") < 0.008
    assert standing(backend, game)


def test_camera_finds_the_humans_move(table):
    backend, robot, game = table
    game.new_game("white")
    with pytest.raises(ChessError, match="no change"):
        game.human_move()  # nothing was moved
    # a hand moves the knight g1-f3 on the board; the game is not told
    x, y = game.xy(chess.F3)
    backend.set_object_poses({game.bodies[chess.G1]: (x + 0.004, y - 0.003, game.heights[chess.G1] / 2)})  # not quite centred
    time.sleep(0.3)
    out = game.human_move()
    assert out["played"] == "Nf3"
    # a piece that disappears without a legal move is reported, not guessed
    game.robot_move("d5")
    backend.set_object_poses({game.bodies[chess.A2]: (0.30, 0.215, 0.05)})
    time.sleep(0.5)
    with pytest.raises(ChessError, match="a2"):
        game.human_move()
