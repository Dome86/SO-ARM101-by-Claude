"""Chess in the physics simulation: geometry, moving pieces, captures, reading the board with the camera."""

import threading
import time
from contextlib import contextmanager
from dataclasses import replace

import chess
import numpy as np
import pytest

from so101_agent.backends.sim import SimBackend
from so101_agent.chess_game import ChessError, ChessGame, ChessSetup, sim_scene_objects, square_xy
from so101_agent.model import SCENES
from so101_agent.robot import Blocked, Robot, RobotError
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


def test_a_capture_that_fails_half_way_is_finished_by_playing_it_again(table):
    backend, robot, game = table
    game.new_game("white")
    for uci in ("e2e4", "d7d5", "a2a3"):  # a hand makes the moves up to the capture, for both sides
        game._apply_human_move(chess.Move.from_uci(uci))
    victim, transfer = game.bodies[chess.E4], game._transfer

    def gripper_misses(src, dst):
        raise RobotError("The gripper closed on nothing at d5.")

    game._transfer = gripper_misses
    with pytest.raises(ChessError, match="e4 was put into the box"):  # the white pawn is gone, the black one has not moved
        game.robot_move("dxe4")
    game._transfer = transfer
    assert game.state()["moves_san"] == "1. e4 d5 2. a3" and game.dropped == 1
    with pytest.raises(ChessError, match="d5e4 again"):  # no other move fits the board any more
        game.robot_move("Nf6")

    done = {}
    mover = threading.Thread(target=lambda: done.update(game.robot_move("dxe4")))
    mover.start()
    time.sleep(1.5)  # the arm is busy with the pawn now
    t0 = time.monotonic()
    assert game.state()["moves_san"] == "1. e4 d5 2. a3"  # the app is not kept waiting for the state ...
    assert time.monotonic() - t0 < 0.5
    mover.join()
    assert done["played"] == "dxe4" and "expected position" in done["camera_check"]
    assert game.dropped == 1 and game.state()["moves_san"] == "1. e4 d5 2. a3 dxe4"  # the pawn was not looked for a second time
    vx, vy, _ = backend.object_positions()[victim]
    assert abs(vx - game.setup.bin[0]) < game.setup.bin_size / 2 and abs(vy - game.setup.bin[1]) < game.setup.bin_size / 2
    assert off_centre(backend, game, "e4") < 0.008 and standing(backend, game)


def test_a_piece_that_does_not_arrive_still_belongs_to_its_square(table):
    backend, robot, game = table
    game.new_game("black")
    place = robot.place

    def blocked(*args, **kwargs):
        raise RobotError("The arm was blocked before reaching the target.")

    robot.place = blocked
    with pytest.raises(ChessError, match="NOT advanced"):
        game.robot_move("e4")
    robot.place = place
    assert chess.E2 in game.heights and chess.E4 not in game.heights  # so the move can simply be played again


def test_a_camera_that_cannot_read_the_board_does_not_stop_the_game(table):
    backend, robot, game = table

    def unreadable(image, robot_color):  # e.g. a camera that looks at the board at a flat angle
        raise ChessError("The board camera cannot read the starting position reliably.")

    game.reader.learn = unreadable
    state = game.new_game("white")
    assert state["active"] and "not used in this game" in state["note"]
    assert game.human_move("e2e4")["played"] == "e4"
    assert game.robot_move("e5")["played"] == "e5"  # played blind, at the middle of the squares
    assert off_centre(backend, game, "e5") < 0.008 and standing(backend, game)


def test_a_captured_piece_that_does_not_reach_the_box_can_be_taken_again(table):
    backend, robot, game = table
    game.new_game("white")
    for uci in ("e2e4", "d7d5", "a2a3"):
        game._apply_human_move(chess.Move.from_uci(uci))
    place = robot.place

    def stopped_on_the_way(*args, **kwargs):
        raise RobotError("STOP is active.")

    robot.place = stopped_on_the_way
    with pytest.raises(ChessError, match="still holding something"):
        game.robot_move("dxe4")
    robot.place = place
    assert chess.E4 in game.heights and game.dropped == 0  # the pawn is in the gripper, not in the box
    x, y = game.xy(chess.E4)
    robot.place(x, y, game.setup.surface_z + game.heights[chess.E4] - game.setup.grip_depth + 0.001)  # someone puts it back
    assert game.robot_move("dxe4")["played"] == "dxe4"
    assert game.dropped == 1 and game.state()["moves_san"] == "1. e4 d5 2. a3 dxe4"
    assert game.human_move("b2b4")["played"] == "b4"  # and the game goes on


def test_a_pass_is_no_move_and_a_repetition_does_not_end_the_game_by_itself(table):
    backend, robot, game = table
    game.new_game("black")  # the robot has White and the first move
    for text in ("--", "0000", "Z0"):
        with pytest.raises(ChessError, match="not a legal move"):
            game.robot_move(text)
    assert game.state()["moves_san"] == ""
    for san in ("Nf3", "Nf6", "Ng1", "Ng8", "Nf3", "Nf6", "Ng1"):  # the position after Ng8 could come a third time now
        game.board.push_san(san)
    state = game.state()
    assert state["active"] and not state["result"] and state["humans_turn"]
    with pytest.raises(ChessError, match="not a legal move"):
        game.human_move("0000")


def test_piece_heights_given_in_part_are_added_to_the_usual_ones():
    usual, mine = ChessSetup(), ChessSetup(heights={"P": 0.020})
    assert mine.height(chess.PAWN) == 0.020 and mine.height(chess.KNIGHT) == usual.height(chess.KNIGHT)
    assert mine.tallest == usual.tallest


# ------------------------------------------------------------ what is different on a real table
@contextmanager
def table_with(real: ChessSetup, configured: ChessSetup):
    """A table on which the board lies as `real` says, while the game was told `configured`."""
    with pytest.MonkeyPatch.context() as patch:
        patch.setitem(SCENES["chess"], "objects", lambda: sim_scene_objects(real))
        backend = SimBackend("chess")
    backend.connect()
    robot = Robot(backend)
    robot.park_pan = -90.0
    calibration = CameraCalibration()
    calibration.set_projection("top", backend.camera_projection("top"))
    time.sleep(0.3)
    robot.motors_on()
    game = ChessGame(robot, configured, calibration, backend)

    def set_up():  # the human puts the pieces onto the real board
        game._place_board(real)
        ChessGame._sim_setup(game)
        game._place_board(configured)

    game._sim_setup = set_up
    try:
        yield backend, robot, game
    finally:
        backend.close()


def shoved(backend, game, before: dict, but: tuple = ()) -> list[str]:
    now = backend.object_positions()
    return [chess.square_name(sq) for sq, n in game.bodies.items() if chess.square_name(sq) not in but and np.linalg.norm(np.subtract(now[n], before[n])) > 0.004]


def test_folding_away_from_among_the_pieces_goes_straight_up_first(table):
    backend, robot, game = table
    game.new_game("white")
    x, y = game.xy(chess.E7)
    z = game.heights[chess.E7] - game.setup.grip_depth
    for fold in (lambda: robot.auto_park(1.0), robot.motors_off):  # the idle timer, and the button in the app
        robot.motors_on()
        game._sim_setup()
        before = backend.object_positions()
        yaw, pitch = game._grasp(x, y, z, game._neighbours(chess.E7))
        robot.gripper(14)
        game._go_above(x, y, game._carry_height(game.heights[chess.E7]))
        g = robot._prepare_grasp(x, y, z, 0.014, 0.0, yaw, game.setup.clearance, pitch, game.setup.jaw_contact, 0.05)
        robot.move_to(g["x"], g["y"], g["z"], pitch=g["pitch"], roll=g["roll"], linear=True, speed=0.6)
        robot.last_motion_end = 0.0  # as if a move had failed here a while ago
        fold()
        time.sleep(0.3)
        assert robot.joints()[0] < -1.4  # it did fold away
        assert shoved(backend, game, before) == []


def test_a_board_beside_its_configured_place_is_found_and_played_on():
    usual = ChessSetup()
    with table_with(replace(usual, x0=usual.x0 + 0.006, y0=-0.004, turn_deg=1.5), usual) as (backend, robot, game):
        state = game.new_game("white")
        assert state["vision"] and "The camera sees the board" in state["note"]
        s = game.setup
        assert abs(s.x0 - usual.x0 - 0.006) < 0.002 and abs(s.y0 + 0.004) < 0.002 and abs(s.turn_deg - 1.5) < 0.5
        game.human_move("e2e4")
        assert "expected position" in game.robot_move("d5")["camera_check"]
        game.human_move("a2a3")
        before = backend.object_positions()
        assert "expected position" in game.robot_move("dxe4")["camera_check"]
        assert off_centre(backend, game, "e4") < 0.008 and shoved(backend, game, before, ("e4",)) == []


def test_a_thick_board_can_be_played_on():
    thick = ChessSetup(surface_z=0.015, x0=0.130)
    with table_with(thick, thick) as (backend, robot, game):
        assert game.new_game("white")["vision"]
        game._apply_human_move(chess.Move.from_uci("e2e4"))
        game._apply_human_move(chess.Move.from_uci("d7d5"))
        game._apply_human_move(chess.Move.from_uci("e4d5"))
        before = backend.object_positions()
        assert "expected position" in game.robot_move("Qxd5")["camera_check"]  # the queen from right in front of the base
        assert off_centre(backend, game, "d5") < 0.008 and shoved(backend, game, before, ("d5",)) == []


def test_a_board_far_from_its_place_is_refused():
    usual = ChessSetup()
    with table_with(replace(usual, x0=usual.x0 + 0.012, y0=0.012), usual) as (backend, robot, game):
        with pytest.raises(ChessError, match="does not lie where it should"):
            game.new_game("white")
        assert not game.state()["active"] and game.setup is game.configured


def test_the_camera_follows_fading_light(table):
    backend, robot, game = table
    game.new_game("white")
    capture, gain = backend.capture, [1.0]
    backend.capture = lambda cam: np.clip(capture(cam) * gain[0], 0, 255).astype(np.uint8)
    for gain[0] in (0.93, 0.86, 0.8, 0.74, 0.68, 0.62, 0.56, 0.5):
        assert game.compare_with_camera() == []
    image = backend.capture("top")
    for sq, p in game.board.piece_map().items():
        assert game.reader.locate(image, *game.xy(sq), game.heights[sq], "w" if p.color else "b") is not None


def test_the_arm_does_not_reach_into_a_board_that_is_not_as_the_game_has_it(table):
    backend, robot, game = table
    game.new_game("white")
    before = backend.object_positions()
    game.human_move("e2e4")
    # the human clicked the move but has not made it on the board
    backend.set_object_poses({game.bodies[chess.E4]: tuple(before[game.bodies[chess.E4]])})
    x, y = game.xy(chess.D5)
    backend.set_object_poses({game.bodies[chess.A2]: (x, y, game.heights[chess.A2] / 2)})  # and something stands on d5
    time.sleep(0.3)
    with pytest.raises(ChessError, match="has not moved.*d5"):
        game.robot_move("d5")
    assert game.state()["robots_turn"]
    touched = []
    game._transfer = lambda src, dst: touched.append((src, dst))
    game.robot_move("d5", ignore_camera=True)
    assert touched == [(chess.D7, chess.D5)]


def test_a_blocked_arm_is_not_sent_again_another_way(table):
    backend, robot, game = table
    game.new_game("white")
    tries = []

    def blocked(*args, **kwargs):
        tries.append(args)
        raise Blocked("The arm was blocked before reaching the target.")

    robot.move_to = blocked
    with pytest.raises(Blocked):
        game._go_above(*game.xy(chess.E4), 0.08)
    robot.move_rel = blocked
    with pytest.raises(Blocked):  # nor does it travel on at the height at which its way up was blocked
        game.robot.rise_to(0.3)
    assert len(tries) == 2


def test_a_held_piece_is_not_dropped_by_the_next_move(table):
    backend, robot, game = table
    game.new_game("black")
    robot.holding, robot.check_hold = True, lambda: True
    with pytest.raises(ChessError, match="still holding a piece"):
        game.robot_move("e4")


def test_setup_that_this_arm_cannot_play_on_is_refused_before_the_game():
    class Arm:
        joint_limits, torque_on, name = None, True, "stand-in"

    robot = Robot(Arm())
    with pytest.raises(ChessError, match=r"e8.*x0 = 0\.130"):
        ChessGame(robot, ChessSetup(surface_z=0.015)).check_setup()
    ChessGame(robot, ChessSetup(surface_z=0.015, x0=0.130)).check_setup()
    with pytest.raises(ChessError, match="too thin"):
        ChessGame(robot, ChessSetup(piece_diameter=0.008)).check_setup()


def test_a_piece_set_down_by_a_leaning_gripper_lands_upright_on_its_square(table):
    backend, robot, game = table
    game.new_game("white")
    held = []
    pick, place = robot.pick, robot.place
    robot.pick = lambda *a, **k: (held.append(k["yaw"]), pick(*a, **k))[1]
    robot.place = lambda *a, **k: (held.append(k["yaw"]), place(*a, **k))[1]
    for name, src, dst in (("c8", chess.C1, chess.E2), ("d8", chess.D1, chess.D1)):  # on the ranks furthest from the robot
        # a black bishop / queen among the white pieces; what stood on its squares is taken off
        game.board, game.last_yaw = chess.Board(), {src: 45.0}
        game.heights = {sq: game.setup.height(p.piece_type) for sq, p in game.board.piece_map().items()}
        game._sim_setup()
        home = chess.parse_square(name)
        off = {game.bodies.pop(sq) for sq in {src, dst} if sq in game.bodies}
        game.bodies[src], game.heights[src] = game.bodies.pop(home), game.heights.pop(home)
        if dst != src:
            game.heights.pop(dst)
        x, y = game.xy(src)
        backend.set_object_poses({**{n: (-0.3, -0.3 - 0.04 * i, 0.02) for i, n in enumerate(off)}, game.bodies[src]: (x, y, game.heights[src] / 2)})
        time.sleep(0.3)
        game._image = None
        game._transfer(src, dst)
        time.sleep(0.3)
        assert held[-2] == held[-1]  # taken and set down along the same diagonal
        assert off_centre(backend, game, chess.square_name(dst)) < 0.006 and standing(backend, game)


def test_a_game_the_way_it_runs_on_the_real_arm():
    """The game knows nothing of the simulation here: it has the arm, the camera and what the human tells it."""
    thick = ChessSetup(surface_z=0.015, x0=0.130)
    with table_with(replace(thick, x0=0.134, y0=0.003), thick) as (backend, robot, stage):
        stage.board, stage.robot_color = chess.Board(), chess.BLACK
        stage.heights = {sq: thick.height(p.piece_type) for sq, p in stage.board.piece_map().items()}
        stage._sim_setup()  # the human puts the pieces up
        game = ChessGame(robot, thick, stage.reader.cal)
        state = game.new_game("white")
        assert state["active"] and state["vision"] and "a little off" in state["note"]

        def hand(src: str, dst: str) -> None:
            name = stage.bodies.pop(chess.parse_square(src))
            stage.bodies[chess.parse_square(dst)] = name
            sq = chess.parse_square(dst)
            backend.set_object_poses({name: (*game.xy(sq), game.setup.surface_z + thick.height(chess.PAWN) / 2)})
            time.sleep(0.3)

        hand("e2", "e4")
        assert game.human_move()["played"] == "e4"  # “I have moved”
        assert "expected position" in game.robot_move("d5")["camera_check"]
        game.human_move("e4d5")  # clicked, but not made on the board
        assert "does not see exd5" in game.state()["note"]
        with pytest.raises(ChessError, match="has not moved"):
            game.robot_move("Qxd5")
        backend.set_object_poses({stage.bodies.pop(chess.D7): (0.30, 0.215, 0.05)})  # now the human takes the pawn
        hand("e4", "d5")
        assert "expected position" in game.robot_move("Qxd5")["camera_check"]
        assert game.dropped == 1 and game.state()["moves_san"] == "1. e4 d5 2. exd5 Qxd5"
