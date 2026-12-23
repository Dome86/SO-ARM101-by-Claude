"""The tools Claude gets for controlling the arm (an in-process MCP server)."""

from __future__ import annotations

import asyncio
import base64
import json
import math
import time
import traceback
from typing import Any, Callable

import cv2
import numpy as np
from claude_agent_sdk import create_sdk_mcp_server, tool

from .api import CameraAPI, RobotAPI
from .robot import Robot, RobotError
from .vision import CameraCalibration, to_jpeg

SERVER_NAME = "robot"
MAX_IMAGES = 4
MAX_TEXT = 8000
WRIST_CAMERA = "wrist"  # the camera on the gripper, if there is one


def _as_picture(image) -> np.ndarray:
    """What the agent hands to show(): masks and float images are common, and JPEG wants 8-bit."""
    image = np.asarray(image)
    if image.dtype == bool:
        image = image.astype(np.uint8) * 255
    elif image.dtype != np.uint8:
        image = np.clip(image, 0, 255).astype(np.uint8)
    if image.ndim not in (2, 3) or image.size == 0:
        raise ValueError(f"an image is a 2-D or 3-D array, not shape {image.shape}")
    return np.ascontiguousarray(image)


def _num(desc: str) -> dict:
    return {"type": "number", "description": desc}


class Toolbox:
    """Builds the tools and keeps the persistent Python namespace of one conversation."""

    def __init__(self, robot: Robot, calibration: CameraCalibration, emit: Callable[[dict], None], chess=None):
        self.robot = robot
        self.chess = chess  # ChessGame or None
        self.calibration = calibration
        self.emit = emit  # sends an event to the user interface (thread-safe)
        self.api = RobotAPI(robot)
        self.cam = CameraAPI(robot.backend, calibration, robot.limits.table_z)
        self.reset_namespace()

    def reset_namespace(self) -> None:
        self.namespace: dict[str, Any] = {"robot": self.api, "cam": self.cam, "np": np, "cv2": cv2, "math": math, "time": time}
        if self.chess is not None:
            from .chess_game import ChessAPI

            self.namespace["game"] = ChessAPI(self.chess)

    # ------------------------------------------------------------------ results
    def _result(self, name: str, text: str, images: list[tuple[str, np.ndarray]] | None = None, is_error: bool = False) -> dict:
        note = self.robot.take_notice()
        if note:
            text = f"NOTE: {note}\n{text}"
        if len(text) > MAX_TEXT:
            text = text[:MAX_TEXT] + f"\n... (truncated, {len(text) - MAX_TEXT} more characters)"
        content: list[dict] = [{"type": "text", "text": text}]
        shown = []
        for caption, image in (images or [])[:MAX_IMAGES]:
            try:
                data = base64.b64encode(to_jpeg(_as_picture(image), quality=80, max_side=768)).decode()
            except Exception as e:  # noqa: BLE001 - the text of the result is still worth having
                content.append({"type": "text", "text": f"[{caption or 'image'}: cannot be shown as a picture ({type(e).__name__}: {e})]"})
                continue
            if caption:
                content.append({"type": "text", "text": caption})
            content.append({"type": "image", "data": data, "mimeType": "image/jpeg"})
            shown.append({"caption": caption, "data": data})
        self.emit({"type": "tool_result", "name": name, "text": text, "images": shown, "is_error": is_error})
        return {"content": content, "is_error": is_error}

    async def _thread(self, fn: Callable[[], Any]) -> Any:
        """Run blocking work of one tool call in a thread, as one command of the arm: a STOP ends it for good."""

        def run():
            with self.robot.command():
                return fn()

        return await asyncio.to_thread(run)

    async def _call(self, name: str, fn: Callable[[], Any]) -> dict:
        """Run a blocking robot call in a thread and turn its outcome into a tool result."""
        try:
            out = await self._thread(fn)
            return self._result(name, json.dumps(out, default=float))
        except RobotError as e:
            return self._result(name, f"{type(e).__name__}: {e}", is_error=True)
        except Exception as e:  # noqa: BLE001 - the agent should see every failure
            return self._result(name, f"{type(e).__name__}: {e}", is_error=True)

    # ------------------------------------------------------------------ python
    def _run_python(self, code: str) -> tuple[str, list, bool]:
        out: list[str] = []
        images: list[tuple[str, np.ndarray]] = []

        def _print(*args, sep=" ", end="\n", **_):
            out.append(sep.join(str(a) for a in args) + end)

        def show(image: np.ndarray, caption: str = "") -> None:
            """Attach an image (BGR array) to the result so that you can look at it."""
            if len(images) >= MAX_IMAGES:
                out.append(f"[show: only the first {MAX_IMAGES} images of a call are returned]\n")
                return
            images.append((caption, np.ascontiguousarray(image)))

        self.namespace.update(print=_print, show=show)
        failed = False
        try:
            exec(compile(code, "<agent>", "exec"), self.namespace)  # noqa: S102 - running the agent's code is the purpose of this tool
        except RobotError as e:
            failed = True
            out.append(f"{type(e).__name__}: {e}\n")
        except BaseException:  # noqa: BLE001 - report syntax errors, KeyboardInterrupt etc. as text
            failed = True
            lines = traceback.format_exc().splitlines()
            start = next((i for i, line in enumerate(lines) if '"<agent>"' in line), 0)
            out.append("\n".join(lines[start:]) + "\n")
        return "".join(out) or "(no output)", images, failed

    # ------------------------------------------------------------------ tools
    def build(self):
        r, api = self.robot, self.api

        @tool(
            "look",
            "Take pictures with the cameras and get the state of the arm. Calibrated fixed cameras get the table "
            "coordinate grid drawn on top (cyan lines = constant x, magenta lines = constant y, labels in cm) unless grid=false.",
            {
                "type": "object",
                "properties": {
                    "cameras": {"type": "array", "items": {"type": "string"}, "description": "Camera names; default: all cameras."},
                    "grid": {"type": "boolean", "description": "Draw the table coordinate grid (default true)."},
                },
            },
        )
        async def look(args):
            def run():
                names = args.get("cameras") or self.cam.names
                images = []
                for name in names:
                    img = self.cam.capture(name)
                    calibrated = self.calibration.has(name)
                    if calibrated and args.get("grid", True):
                        img = self.calibration.draw_grid(name, img)
                    h, w = img.shape[:2]
                    note = "pixel<->table mapping available" if calibrated else "not calibrated: no pixel<->table mapping"
                    images.append((f"Camera '{name}' ({w}x{h} px, {note}):", img))
                return images

            try:
                images = await self._thread(run)
                return self._result("look", json.dumps(await self._thread(api.state), default=float), images)
            except Exception as e:  # noqa: BLE001
                return self._result("look", f"{type(e).__name__}: {e}", is_error=True)

        @tool("robot_state", "Current state of the arm: TCP position, pitch, roll, gripper opening, whether it holds an object, joint angles.", {"type": "object", "properties": {}})
        async def robot_state(args):
            return await self._call("robot_state", api.state)

        @tool(
            "move_to",
            "Move the TCP (grasp centre between the jaws) to a position in the robot frame.",
            {
                "type": "object",
                "properties": {
                    "x": _num("metres, forward from the base"),
                    "y": _num("metres, positive = robot's left"),
                    "z": _num("metres above the table"),
                    "pitch": _num("gripper angle below horizontal in degrees, 90 = straight down. Omit to get the feasible pitch closest to 90."),
                    "roll": _num("wrist_roll joint angle in degrees. Omit to keep the current one."),
                    "speed": _num("speed factor 0.1-1.5 (default 1.0)"),
                    "linear": {"type": "boolean", "description": "true = straight-line TCP motion (approach/retreat); default false = fast joint motion on an arc."},
                },
                "required": ["x", "y", "z"],
            },
        )
        async def move_to(args):
            return await self._call("move_to", lambda: api.move_to(args["x"], args["y"], args["z"], args.get("pitch"), args.get("roll"), args.get("speed", 1.0), bool(args.get("linear", False))))

        @tool(
            "move_joints",
            "Move single joints to absolute angles in degrees. Joints not mentioned keep their angle.",
            {
                "type": "object",
                "properties": {**{j: _num("degrees") for j in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_roll")}, "speed": _num("speed factor 0.1-1.5 (default 1.0)")},
            },
        )
        async def move_joints(args):
            angles = {k: v for k, v in args.items() if k != "speed"}
            return await self._call("move_joints", lambda: api.move_joints(speed=args.get("speed", 1.0), **angles))

        @tool(
            "gripper",
            "Open or close the gripper. Returns the reached opening and holding_object (true when the jaws were stopped by an object).",
            {
                "type": "object",
                "properties": {
                    "percent": _num("0 = closed, 100 = fully open"),
                    "width": _num("alternative to percent: gap between the jaws in metres (max about 0.065)"),
                    "force": _num("squeezing force 0.05-0.8 (default 0.35). Use less for fragile objects."),
                },
            },
        )
        async def gripper(args):
            if args.get("percent") is None and args.get("width") is None:  # not "closed" by default: that lets go of nothing, but squeezes
                return self._result("gripper", "Say how far the gripper should open: percent (0 = closed, 100 = fully open) or width in metres.", is_error=True)
            return await self._call("gripper", lambda: api.gripper(args.get("percent") or 0.0, args.get("force"), args.get("width")))

        @tool(
            "go_pose",
            "Move to a named pose: 'home' folds the arm back so that the cameras see the whole table; 'side' is like home but turned "
            "to the robot's left, leaving the area in front of the base completely free; 'rest' is the parking pose.",
            {"type": "object", "properties": {"name": {"type": "string", "enum": ["home", "side", "rest"]}, "speed": _num("speed factor 0.1-1.5 (default 1.0)")}, "required": ["name"]},
        )
        async def go_pose(args):
            return await self._call("go_pose", lambda: r.go_pose(args["name"], args.get("speed", 1.0)))

        @tool(
            "pick",
            "Top-down grasp: open the gripper, approach from above, descend until the TCP is at height z, close, lift. "
            "(x, y) is the centre of the object, width its size between the jaws. holding_object in the result says whether the object is still in the gripper after the lift.",
            {
                "type": "object",
                "properties": {
                    "x": _num("metres"),
                    "y": _num("metres"),
                    "z": _num("TCP height while grasping, usually the height of the object's centre (default 0.016; the jaw tips reach 10 mm below the TCP)"),
                    "width": _num("width of the object between the jaws in metres (default 0.03)"),
                    "yaw": _num("table direction in degrees (from the x axis towards y) along which the jaws close, e.g. across two parallel faces of a box. Overrides roll."),
                    "roll": _num("wrist roll in degrees (default 0 = jaws close along the radial direction). Prefer yaw."),
                    "force": _num("squeezing force 0.05-0.8"),
                    "speed": _num("speed factor 0.1-1.5 for the whole grasp (default 1.0)"),
                },
                "required": ["x", "y"],
            },
        )
        async def pick(args):
            return await self._call("pick", lambda: api.pick(args["x"], args["y"], args.get("z", 0.016), args.get("width", 0.03), args.get("roll", 0.0), args.get("force"), yaw=args.get("yaw"), speed=args.get("speed", 1.0)))

        @tool(
            "approach",
            "First half of a careful grasp: like pick, but stop with the open gripper a little above the grasp height and return "
            "the picture of the gripper camera. Check in it that the object lies between the two jaws; if not, shift with move_to/"
            "robot.move_rel and look again. Then call grasp. Use this instead of pick whenever the object's position may be a centimetre off.",
            {
                "type": "object",
                "properties": {
                    "x": _num("metres"),
                    "y": _num("metres"),
                    "z": _num("TCP height at which the object will be grasped (default 0.016)"),
                    "width": _num("width of the object between the jaws in metres (default 0.03)"),
                    "yaw": _num("table direction in degrees along which the jaws close. Overrides roll."),
                    "roll": _num("wrist roll in degrees (default 0). Prefer yaw."),
                    "height": _num("how far above the grasp height to stop, in metres (default 0.03; more for tall objects)"),
                    "speed": _num("speed factor 0.1-1.5 (default 1.0)"),
                },
                "required": ["x", "y"],
            },
        )
        async def approach(args):
            def run():
                state = api.approach(args["x"], args["y"], args.get("z", 0.016), args.get("width", 0.03), args.get("roll", 0.0), yaw=args.get("yaw"), height=args.get("height", 0.03), speed=args.get("speed", 1.0))
                time.sleep(0.3)  # let the picture come to rest
                if WRIST_CAMERA not in self.cam.names:
                    return state, [], f" (no camera named '{WRIST_CAMERA}': check with look instead)"
                try:
                    return state, [(f"Camera '{WRIST_CAMERA}' with the open gripper above the object:", self.cam.capture(WRIST_CAMERA))], ""
                except Exception as e:  # noqa: BLE001 - the approach itself worked: say so, and that there is no picture
                    return state, [], f" (the gripper is in place, but camera '{WRIST_CAMERA}' gave no picture: {e}. Check with look instead.)"

            try:
                state, images, note = await self._thread(run)
            except Exception as e:  # noqa: BLE001 - the agent should see every failure
                return self._result("approach", f"{type(e).__name__}: {e}", is_error=True)
            return self._result("approach", json.dumps(state, default=float) + note, images)

        @tool(
            "grasp",
            "Second half of a careful grasp, after approach: straight down from where the gripper is now (including any shift you made), "
            "close, lift. holding_object in the result says whether the object is in the gripper after the lift.",
            {"type": "object", "properties": {"force": _num("squeezing force 0.05-0.8"), "speed": _num("speed factor 0.1-1.5 (default 1.0)")}},
        )
        async def grasp(args):
            return await self._call("grasp", lambda: api.grasp(args.get("force"), args.get("speed", 1.0)))

        @tool(
            "place",
            "Carry the held object to (x, y), lower the TCP to height z, open the gripper and retreat upwards.",
            {
                "type": "object",
                "properties": {"x": _num("metres"), "y": _num("metres"), "z": _num("TCP height at release (default 0.018)"), "yaw": _num("table direction of the jaws at release in degrees (default: keep the wrist roll)"), "roll": _num("wrist roll in degrees (default: keep)"), "speed": _num("speed factor 0.1-1.5 (default 1.0)")},
                "required": ["x", "y"],
            },
        )
        async def place(args):
            return await self._call("place", lambda: api.place(args["x"], args["y"], args.get("z", 0.018), args.get("roll"), yaw=args.get("yaw"), speed=args.get("speed", 1.0)))

        @tool(
            "run_python",
            "Run Python code in a persistent session (variables stay between calls). Available: robot, cam, np, cv2, math, time, "
            "print(...) and show(image, caption) to look at an image (at most 4 per call). Use it for image processing "
            "(e.g. locating objects precisely with OpenCV), for loops over several objects and for anything the other tools do not cover.",
            {"type": "object", "properties": {"code": {"type": "string", "description": "Python source code"}}, "required": ["code"]},
        )
        async def run_python(args):
            text, images, failed = await self._thread(lambda: self._run_python(args.get("code", "")))
            return self._result("run_python", text, images, is_error=failed)

        def no_chess() -> str | None:
            if self.chess is None or not self.chess.active:
                return "No chess game is running. The operator starts one in the app (Chess panel, 'New game')."
            return None

        @tool("chess_state", "Chess: the position of the running game - board, FEN, moves so far, whose turn it is and your legal moves.", {"type": "object", "properties": {}})
        async def chess_state(args):
            problem = no_chess()
            return self._result("chess_state", problem or self.chess.describe(), is_error=bool(problem))

        @tool(
            "chess_move",
            "Chess: play your move. The move is checked against the rules, then the arm moves the pieces (a captured piece goes "
            "into the box first; castling and en passant are handled), the game state is advanced and the board is compared with "
            "the camera. Returns the new position. Takes 10-30 seconds.",
            {"type": "object", "properties": {"move": {"type": "string", "description": "Your move in SAN (e.g. Nf3, exd5, O-O, e8=Q) or UCI (e.g. g1f3)."},
             "ignore_camera": {"type": "boolean", "description": "Play although the camera saw the board differently. Only after chess_move was refused for that and you have looked at the board yourself and found it right."}}, "required": ["move"]},
        )
        async def chess_move(args):
            from .chess_game import ChessError

            problem = no_chess()
            if problem:
                return self._result("chess_move", problem, is_error=True)
            try:
                out = await self._thread(lambda: self.chess.robot_move(str(args.get("move", "")), bool(args.get("ignore_camera", False))))
            except (ChessError, RobotError) as e:
                return self._result("chess_move", f"{type(e).__name__}: {e}", is_error=True)
            except Exception as e:  # noqa: BLE001
                return self._result("chess_move", f"{type(e).__name__}: {e}", is_error=True)
            text = f"Played {out['played']}."
            if "camera_check" in out:
                text += f" Camera check: {out['camera_check']}."
            if "still_holding" in out:
                text += f" {out['still_holding']}"
            return self._result("chess_move", text + "\n" + out["position"])

        tools = [look, robot_state, move_to, move_joints, gripper, go_pose, pick, approach, grasp, place, run_python, chess_state, chess_move]
        server = create_sdk_mcp_server(SERVER_NAME, "1.0.0", tools)
        return server, [f"mcp__{SERVER_NAME}__{t.name}" for t in tools]
