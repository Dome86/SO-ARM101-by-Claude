"""Web app: camera views, STOP button, prompt box and the live log of what Claude does."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .agent import AgentSession
from .backends.base import Backend
from .backends.sim import SimBackend
from .chess_game import ChessError, ChessGame, ChessSetup
from . import settings
from .config import EFFORTS, MODELS, Config, ConfigError, load_config
from .model import SCENES
from .robot import Robot, RobotError
from .vision import CameraCalibration, to_jpeg

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

# table positions (x, y) the arm visits during the click calibration of a camera
CALIBRATION_SPOTS = [(0.14, -0.14), (0.14, 0.14), (0.27, -0.09), (0.27, 0.09), (0.20, 0.0), (0.22, -0.17), (0.22, 0.17), (0.29, 0.0)]


def check_reachable(cfg: Config) -> None:
    """Fail early, with a message for the operator, where connecting cannot work."""
    if cfg.mode != "real":
        return
    if not cfg.serial_port:
        raise ConfigError("The serial port of the real arm is missing: choose it on the Configuration page, set port = \"/dev/tty...\" under [real] in config.toml, or pass --port.")
    if cfg.serial_port.startswith("/dev/") and not Path(cfg.serial_port).exists():
        raise ConfigError(
            f"The arm is not connected: there is no serial port {cfg.serial_port} right now. "
            "Plug in the arm's USB cable and its power supply, or choose another port on the Configuration page."
        )


def make_backend(cfg: Config) -> Backend:
    if cfg.mode == "sim":
        return SimBackend(scene=cfg.scene)
    from .backends.real import RealBackend

    check_reachable(cfg)
    return RealBackend(cfg.serial_port, cfg.robot_id, cfg.cameras, cfg.offsets_deg, limits_deg=cfg.limits_deg)


class App:
    """Everything the request handlers need."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.backend: Backend | None = None
        self.robot: Robot | None = None
        self.calibration: CameraCalibration | None = None
        self.agent: AgentSession | None = None
        self.chess: ChessGame | None = None
        self.sockets: set[WebSocket] = set()
        self.backlog: list[dict] = []
        self.calibration_step = 0
        self.switching = False  # between two backends: nothing may use the arm

    def start(self, cfg: Config | None = None) -> None:
        """Connect to the simulation or the arm that `cfg` names and build everything that hangs on it."""
        cfg = cfg or self.cfg
        self._adopt(cfg, *self._open(cfg))

    @staticmethod
    def _open(cfg: Config) -> tuple[Backend, ChessSetup]:
        """The slow part, which may fail: check the settings and connect. Changes nothing in the app."""
        options = {k: v for k, v in cfg.chess.items() if k != "enabled"}
        if "bin" in options:
            options["bin"] = tuple(options["bin"])
        try:
            setup = ChessSetup(**options)
        except TypeError as e:
            raise ConfigError(f"config.toml: unknown entry in [chess]: {e}") from None
        backend = make_backend(cfg)
        try:
            backend.connect()
        except BaseException:
            try:
                backend.close()
            except Exception:  # noqa: BLE001 - the connection error is the one to report
                log.debug("closing a backend that failed to connect", exc_info=True)
            raise
        return backend, setup

    def _adopt(self, cfg: Config, backend: Backend, setup: ChessSetup) -> None:
        """Make a connected backend the one the app works with (on the event loop: the agent session needs it)."""
        self.cfg, self.backend = cfg, backend
        self.calibration = CameraCalibration(cfg.calibration_file)
        self.calibration_step = 0
        self.robot = Robot(self.backend, self.cfg.limits)
        self._sim_calibration()
        self.chess = ChessGame(self.robot, setup, self.calibration, self.backend if isinstance(self.backend, SimBackend) else None)
        self.apply_scene()
        self.agent = AgentSession(self.cfg, self.robot, self.calibration, self.broadcast, self.chess)

    async def shutdown(self, park: bool = True) -> None:
        """Stop Claude, switch the motors off (parking the arm first if asked) and let go of the arm or the simulation."""
        await self.agent.stop()
        await self.agent.close()
        try:
            await asyncio.to_thread(self.robot.motors_off, park)
        finally:
            await asyncio.to_thread(self.backend.close)

    async def switch(self, mode: str) -> None:
        """Go to the simulation or the real arm (or connect again in the same mode) with the settings as config.toml has them now.

        The arm is never moved for this: on the real arm the motors must already be off. If the new connection
        fails, the app goes back to where it was, or to the simulation if that fails too, and the error is raised.
        """
        if self.switching:
            raise RobotError("The app is already switching.")
        if self.agent.running:
            raise RobotError("Claude is controlling the arm right now. Press STOP first or wait for the task to finish.")
        if self.cfg.mode == "real" and self.backend.torque_on:
            raise RobotError("The motors of the real arm are on. Switch them off first; the arm parks itself and can then be left.")
        if self.robot.busy:
            raise RobotError("The arm is moving. Wait until it has stopped.")
        new = load_config(self.cfg.path, **{**self.cfg.overrides, "mode": mode})
        check_reachable(new)  # an unplugged arm is noticed here, before anything is given up
        old = self.cfg
        self.switching = True
        try:
            await self.shutdown(park=False)
            # Connecting happens here on the main thread, as at start-up, although it holds up the web server for
            # a few seconds: macOS lets a program ask for camera access from its main thread only.
            try:
                self._adopt(new, *self._open(new))
            except BaseException as e:
                problem = e if isinstance(e, Exception) else RuntimeError(str(e) or type(e).__name__)
                log.warning("switching to %s failed: %s", new.mode, problem)
                # back to where the app was; the simulation with default settings always works
                for cfg in (old, Config(mode="sim", path=old.path, overrides=old.overrides, data_dir=old.data_dir)):
                    try:
                        self._adopt(cfg, *self._open(cfg))
                        break
                    except Exception:  # noqa: BLE001 - try the next one
                        log.exception("going back to %s failed", cfg.mode)
                raise problem from None
        finally:
            self.switching = False
            self.backlog.clear()
            self.broadcast({"type": "mode", "mode": self.cfg.mode})
            now = "the simulation" if self.cfg.mode == "sim" else f"the real arm on {self.cfg.serial_port}"
            failed = "" if self.cfg is new else f"Switching to {'the simulation' if mode == 'sim' else 'the real arm'} did not work. "
            self.broadcast({"type": "info", "text": f"{failed}Now running {now}. The motors are off.", "t": time.time()})

    def _sim_calibration(self) -> None:
        if isinstance(self.backend, SimBackend):  # simulated cameras are known exactly
            for cam in ("top", "side"):
                self.calibration.set_projection(cam, self.backend.camera_projection(cam), self.cfg.limits.table_z)

    def apply_scene(self) -> None:
        """With a chess board in front of the base, the arm folds away to its left instead of forwards."""
        self.robot.park_pan = -90.0 if self.chess_available else 0.0

    @property
    def chess_available(self) -> bool:
        """In the simulation the chess scene must be loaded; on the real arm chess is switched on in config.toml."""
        if isinstance(self.backend, SimBackend):
            return self.backend.scene == "chess"
        return bool(self.cfg.chess.get("enabled"))

    @property
    def ui_cameras(self) -> list[str]:
        extra = [] if self.cfg.mode == "sim" else ["twin"]
        return self.backend.camera_names + extra

    def broadcast(self, event: dict) -> None:
        if event.get("type") == "reset":
            self.backlog.clear()
        elif event.get("type") not in ("state", "mode"):
            self.backlog.append(event)
            del self.backlog[:-600]
        for ws in list(self.sockets):
            asyncio.ensure_future(self._send(ws, event))

    async def _send(self, ws: WebSocket, event: dict) -> None:
        try:
            await ws.send_json(event)
        except Exception:  # noqa: BLE001 - the browser tab is gone
            self.sockets.discard(ws)

    def snapshot(self) -> dict:
        try:
            robot = self.robot.state()
        except Exception as e:  # noqa: BLE001 - e.g. serial read error: show it instead of failing
            robot = {"error": f"{type(e).__name__}: {e}"}
        return {
            "type": "state",
            "robot": robot,
            "busy": self.robot.busy,
            "agent": {"running": self.agent.running, "turns": self.agent.turns, "cost_usd": round(self.agent.total_cost, 4)},
            "scene": getattr(self.backend, "scene", None),
            "chess": {"available": True, **self.chess.state()} if self.chess_available else {"available": False},
        }


def _short(e: Exception) -> str:
    text = " ".join(str(e).split()) or type(e).__name__
    text = text if len(text) <= 300 else text[:300] + " …"
    return text if text.endswith((".", "!", "?", "…")) else text + "."


def create_app(cfg: Config) -> FastAPI:
    ctx = App(cfg)
    host = cfg.host  # the address the web server listens on cannot change while it runs

    async def ticker() -> None:
        last_park = time.monotonic()
        while True:
            await asyncio.sleep(0.33)
            if ctx.switching:
                continue
            if ctx.sockets:
                ctx.broadcast(await asyncio.to_thread(ctx.snapshot))
            if ctx.cfg.auto_park_s > 0 and time.monotonic() - last_park > 2.0:
                last_park = time.monotonic()
                if await asyncio.to_thread(ctx.robot.auto_park, ctx.cfg.auto_park_s):
                    ctx.broadcast({"type": "info", "text": "The arm was idle for a while and has been moved to the home position to protect the motors.", "t": time.time()})

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        try:
            ctx.start()
        except ConfigError as e:
            raise SystemExit(str(e)) from None
        task = asyncio.create_task(ticker())
        yield
        task.cancel()
        await ctx.shutdown(park=True)

    app = FastAPI(title="SO-101 Claude Agent", lifespan=lifespan)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # The app can move a robot and run code, so other websites must not be able to call it:
        # reject requests whose Host/Origin is not this server itself.
        if host in LOCAL_HOSTS:
            client = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
            origin = request.headers.get("origin")
            if client not in LOCAL_HOSTS or (origin and urlparse(origin).hostname not in LOCAL_HOSTS):
                return JSONResponse({"detail": "forbidden"}, status_code=403)
        if ctx.switching and request.url.path.startswith("/api/") and request.url.path != "/api/info":
            return JSONResponse({"detail": "The app is switching between the simulation and the real arm. One moment …"}, status_code=503)
        return await call_next(request)

    def robot_call(fn, *args):
        async def run():
            try:
                return await asyncio.to_thread(fn, *args)
            except RobotError as e:
                raise HTTPException(409, str(e)) from None

        return run()

    def require_idle() -> None:
        if ctx.agent.running:
            raise HTTPException(409, "Claude is controlling the arm right now. Press STOP first or wait for the task to finish.")

    # ------------------------------------------------------------------ pages
    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/api/info")
    async def info():
        return {
            "mode": ctx.cfg.mode,
            "cameras": ctx.ui_cameras,
            "agent_cameras": ctx.backend.camera_names,
            "calibrated": [c for c in ctx.backend.camera_names if ctx.calibration.has(c)],
            "models": MODELS,
            "efforts": EFFORTS,
            "model": ctx.cfg.model,
            "effort": ctx.cfg.effort,
            "scenes": {k: v["title"] for k, v in SCENES.items()} if ctx.cfg.mode == "sim" else {},
            "scene": getattr(ctx.backend, "scene", None),
            "switching": ctx.switching,
        }

    # ------------------------------------------------------------------ simulation <-> real arm, configuration
    @app.post("/api/mode")
    async def set_mode(body: dict):
        """Switch to the simulation or the real arm; the same mode again connects anew with the saved settings."""
        mode = body.get("mode")
        if mode not in ("sim", "real"):
            raise HTTPException(400, "mode must be 'sim' or 'real'")
        try:
            await ctx.switch(mode)
        except RobotError as e:  # nothing was changed
            raise HTTPException(409, str(e)) from None
        except Exception as e:  # noqa: BLE001 - e.g. the arm does not answer on that port
            where = "the simulation" if ctx.cfg.mode == "sim" else "the real arm"
            if isinstance(e, ConfigError):
                raise HTTPException(400, f"{_short(e)} The app is running {where}.") from None
            what = "The real arm could not be connected" if mode == "real" else "The simulation could not be started"
            raise HTTPException(502, f"{what}: {_short(e)} The app is running {where}.") from None
        return {"ok": True, "mode": ctx.cfg.mode}

    def config_state(values: dict | None = None) -> dict:
        path = ctx.cfg.path
        try:
            values = values or settings.read(path)
            problem = None
        except (ConfigError, ValueError) as e:
            values, problem = None, str(e)
        running = ctx.cfg
        return {
            "file": path.name,
            "folder": str(path.resolve().parent),
            "exists": path.is_file(),
            "problem": problem,
            "values": values,
            "running": {"mode": running.mode, "port": running.serial_port, "motors_on": bool(ctx.backend.torque_on)},
            # what the command line fixed for this run: the page shows it, the file cannot change it
            "overrides": {k: str(v) for k, v in running.overrides.items() if k in ("mode", "serial_port", "scene")},
            "choices": {
                "models": MODELS,
                "efforts": EFFORTS,
                "scenes": {k: v["title"] for k, v in SCENES.items()},
                "joints": settings.ARM_JOINTS,
                "calibrations": settings.calibration_names(),
                "max_grip_force": settings.MAX_GRIP_FORCE,
            },
        }

    @app.get("/api/config")
    async def get_config():
        return config_state()

    @app.put("/api/config")
    async def put_config(body: dict):
        try:
            values = await asyncio.to_thread(settings.save, ctx.cfg.path, body.get("values") or {})
        except ConfigError as e:
            raise HTTPException(400, str(e)) from None
        except OSError as e:
            raise HTTPException(500, f"config.toml could not be written: {e}") from None
        return config_state(values)

    @app.get("/api/config/ports")
    async def config_ports():
        try:
            saved = settings.read(ctx.cfg.path)["real"]["port"]
        except (ConfigError, ValueError):
            saved = ""
        return {"ports": await asyncio.to_thread(settings.list_ports, saved)}

    @app.post("/api/config/cameras")
    async def config_cameras():
        """Look for cameras: opens every camera index of the computer for a moment (the system may ask for permission).

        Runs on the main thread for the sake of that question, so nothing may be moving meanwhile: STOP would be late.
        """
        require_idle()
        if ctx.robot.busy:
            raise HTTPException(409, "The arm is moving. Wait until it has stopped.")
        return {"cameras": settings.detect_cameras(ctx.backend)}

    @app.get("/api/state")
    async def state():
        return await asyncio.to_thread(ctx.snapshot)

    @app.get("/api/camera/{name}.jpg")
    async def camera(name: str, grid: int = 0):
        if name not in ctx.ui_cameras:
            raise HTTPException(404, f"unknown camera {name}")

        def grab() -> bytes:
            img = ctx.backend.capture(name)
            if grid and ctx.calibration.has(name):
                img = ctx.calibration.draw_grid(name, img)
            return to_jpeg(img, quality=75)

        try:
            data = await asyncio.to_thread(grab)
        except Exception as e:  # noqa: BLE001
            raise HTTPException(503, f"{type(e).__name__}: {e}") from None
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store"})

    # ------------------------------------------------------------------ safety and manual control
    @app.post("/api/stop")
    async def stop():
        await ctx.agent.stop()
        ctx.broadcast({"type": "info", "text": "STOP pressed: motion aborted, the arm is holding its position.", "t": time.time()})
        return {"ok": True}

    @app.post("/api/release")
    async def release():
        ctx.robot.clear_stop()
        ctx.broadcast({"type": "info", "text": "STOP released.", "t": time.time()})
        return {"ok": True}

    @app.post("/api/motors")
    async def motors(body: dict):
        if body.get("on"):
            return await robot_call(ctx.robot.motors_on)
        if body.get("park", True):
            require_idle()
        return await robot_call(ctx.robot.motors_off, bool(body.get("park", True)))

    @app.post("/api/pose")
    async def pose(body: dict):
        require_idle()
        speed = min(1.0, max(0.05, float(body.get("speed", 0.8))))
        return await robot_call(ctx.robot.go_pose, str(body.get("name")), speed)

    @app.post("/api/move")
    async def move(body: dict):
        """Manual motion of the gripper point to x, y, z (bring-up and accuracy checks). Same safety checks as every motion."""
        require_idle()
        speed = min(1.0, max(0.05, float(body.get("speed", 0.5))))
        pitch = None if body.get("pitch") is None else float(body["pitch"])
        roll = None if body.get("roll") is None else float(body["roll"])
        return await robot_call(
            ctx.robot.move_to, float(body["x"]), float(body["y"]), float(body["z"]), pitch, roll, speed, bool(body.get("linear", False))
        )

    @app.post("/api/sim/reset")
    async def sim_reset(body: dict):
        require_idle()
        if not isinstance(ctx.backend, SimBackend):
            raise HTTPException(400, "simulation only")
        scene = body.get("scene") or ctx.backend.scene
        was_on = ctx.backend.torque_on
        try:
            await asyncio.to_thread(ctx.backend.reset, scene)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        ctx.robot._target = None
        ctx.robot.holding = False
        ctx.chess.stop()
        ctx.apply_scene()
        ctx._sim_calibration()
        if was_on:
            await asyncio.to_thread(ctx.robot.motors_on)
        return {"ok": True, "scene": scene}

    # ------------------------------------------------------------------ agent
    @app.post("/api/task")
    async def task(body: dict):
        prompt = str(body.get("prompt", "")).strip()
        model, effort = body.get("model") or ctx.cfg.model, body.get("effort") or ctx.cfg.effort
        if not prompt:
            raise HTTPException(400, "Please enter a task.")
        if model not in MODELS or effort not in EFFORTS:
            raise HTTPException(400, "Unknown model or effort.")
        if not ctx.backend.torque_on:
            raise HTTPException(409, "The motors are off. Press “Motors on” first.")
        try:
            ctx.agent.start_task(prompt, model, effort)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None
        return {"ok": True}

    @app.post("/api/new")
    async def new_conversation():
        require_idle()
        ctx.agent.new_conversation()
        return {"ok": True}

    # ------------------------------------------------------------------ chess
    def chess_call(fn, *args):
        async def run():
            try:
                return await asyncio.to_thread(fn, *args)
            except (ChessError, RobotError) as e:
                raise HTTPException(409, str(e)) from None

        return run()

    def require_chess() -> None:
        if not ctx.chess_available:
            hint = "Load the scene “Chess board” first." if ctx.cfg.mode == "sim" else "Set enabled = true under [chess] in config.toml."
            raise HTTPException(409, f"Chess is not set up. {hint}")

    def claude_to_move(body: dict, human_san: str | None) -> None:
        """Start Claude's turn. Raises RuntimeError if it cannot start (STOP active, task running)."""
        model, effort = body.get("model") or ctx.cfg.model, body.get("effort") or ctx.cfg.effort
        if model not in MODELS or effort not in EFFORTS:
            model, effort = ctx.cfg.model, ctx.cfg.effort
        said = f"I played {human_san}." if human_san else "Your move."
        prompt = (
            f"[Chess] {'The human played ' + human_san + '.' if human_san else 'It is your move.'}\n{ctx.chess.describe()}\n"
            "Choose your move and play it with the chess_move tool, then say in one or two sentences what you played and why."
        )
        ctx.agent.start_task(prompt, model, effort, display=f"♟ {said}")

    @app.post("/api/chess/new")
    async def chess_new(body: dict):
        require_idle()
        require_chess()
        human = str(body.get("human", "white"))
        state = await chess_call(ctx.chess.new_game, human)
        ctx.broadcast({"type": "info", "text": f"New chess game: you play {human}, Claude plays {state['robot_plays']}.", "t": time.time()})
        if state["robots_turn"]:
            try:
                claude_to_move(body, None)
            except RuntimeError as e:
                raise HTTPException(409, str(e)) from None
        return state

    @app.post("/api/chess/move")
    async def chess_move(body: dict):
        """The human's move: given as text (in the simulation a simulated hand then moves the piece), or read from the camera."""
        require_idle()
        require_chess()
        out = await chess_call(ctx.chess.human_move, (str(body["uci"]) if body.get("uci") else None))
        state = ctx.chess.state()
        if state["result"]:
            ctx.broadcast({"type": "info", "text": f"You played {out['played']}. Game over: {state['result']}.", "t": time.time()})
        else:
            try:
                claude_to_move(body, out["played"])
            except RuntimeError as e:  # the move counts; Claude can be started later with "Let Claude move"
                ctx.broadcast({"type": "info", "text": f"You played {out['played']}. Claude could not start: {e}", "t": time.time()})
        return {**out, "state": state}

    @app.post("/api/chess/go")
    async def chess_go(body: dict):
        """Let Claude make its move (after an interruption)."""
        require_idle()
        require_chess()
        if not ctx.chess.state()["robots_turn"]:
            raise HTTPException(409, "It is not Claude's turn.")
        if not ctx.backend.torque_on:
            raise HTTPException(409, "The motors are off. Press “Motors on” first.")
        try:
            claude_to_move(body, None)
        except RuntimeError as e:
            raise HTTPException(409, str(e)) from None
        return {"ok": True}

    # ------------------------------------------------------------------ camera calibration by clicking
    @app.get("/api/calibration/{cam}")
    async def calibration_get(cam: str):
        return {"calibrated": ctx.calibration.has(cam), "points": ctx.calibration.points(cam), "spots": len(CALIBRATION_SPOTS)}

    @app.post("/api/calibration/{cam}/goto")
    async def calibration_goto(cam: str):
        """Move the closed gripper to the next calibration spot, just above the table."""
        require_idle()
        x, y = CALIBRATION_SPOTS[ctx.calibration_step % len(CALIBRATION_SPOTS)]
        ctx.calibration_step += 1

        def go():
            ctx.robot.gripper(0.0)
            z = ctx.cfg.limits.table_z
            ctx.robot.move_to(x, y, z + 0.07, pitch=90, roll=0, speed=0.8)
            ctx.robot.move_to(x, y, z + 0.022, pitch=90, roll=0, speed=0.5, linear=True)
            return ctx.robot.kin.tip(ctx.robot.joints())

        tip = await robot_call(go)
        return {"tip": [round(float(v), 4) for v in tip]}

    @app.post("/api/calibration/{cam}/point")
    async def calibration_point(cam: str, body: dict):
        """The user clicked the gripper tip in the image at pixel (u, v)."""
        if cam not in ctx.backend.camera_names:
            raise HTTPException(404, f"unknown camera {cam}")
        tip = await asyncio.to_thread(lambda: ctx.robot.kin.tip(ctx.robot.joints()))
        n = ctx.calibration.add_point(cam, float(body["u"]), float(body["v"]), float(tip[0]), float(tip[1]))
        return {"points": n, "tip": [round(float(v), 4) for v in tip]}

    @app.post("/api/calibration/{cam}/projection")
    async def calibration_projection(cam: str, body: dict):
        """Calibrate from points in space [u, v, x, y, z] (e.g. gripper-tip positions at several heights)."""
        if cam not in ctx.backend.camera_names:
            raise HTTPException(404, f"unknown camera {cam}")
        try:
            return ctx.calibration.solve_projection(cam, body.get("points", []), ctx.cfg.limits.table_z)
        except (ValueError, np.linalg.LinAlgError) as e:
            raise HTTPException(400, str(e)) from None

    @app.post("/api/calibration/{cam}/solve")
    async def calibration_solve(cam: str):
        try:
            return ctx.calibration.solve(cam)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None

    @app.delete("/api/calibration/{cam}")
    async def calibration_clear(cam: str):
        ctx.calibration.clear(cam)
        ctx.calibration_step = 0
        return {"ok": True}

    # ------------------------------------------------------------------ live events
    @app.websocket("/ws")
    async def ws(socket: WebSocket):
        client = (socket.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
        origin = socket.headers.get("origin")
        if host in LOCAL_HOSTS and (client not in LOCAL_HOSTS or (origin and urlparse(origin).hostname not in LOCAL_HOSTS)):
            await socket.close(code=1008)
            return
        await socket.accept()
        for event in ctx.backlog:
            await socket.send_json(event)
        await socket.send_json({"type": "status", "running": ctx.agent.running})
        ctx.sockets.add(socket)
        try:
            while True:
                await socket.receive_text()
        except WebSocketDisconnect:
            pass
        finally:
            ctx.sockets.discard(socket)

    return app
