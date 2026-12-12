"""Web app: camera views, STOP button, prompt box and the live log of what Claude does."""

from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path
from urllib.parse import urlparse

from fastapi import FastAPI, HTTPException, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, Response
from fastapi.staticfiles import StaticFiles

from .agent import AgentSession
from .backends.base import Backend
from .backends.sim import SimBackend
from .config import EFFORTS, MODELS, Config
from .model import SCENES
from .robot import Robot, RobotError
from .vision import CameraCalibration, to_jpeg

log = logging.getLogger(__name__)
STATIC = Path(__file__).parent / "static"
LOCAL_HOSTS = {"127.0.0.1", "localhost", "::1"}

# table positions (x, y) the arm visits during the click calibration of a camera
CALIBRATION_SPOTS = [(0.14, -0.14), (0.14, 0.14), (0.27, -0.09), (0.27, 0.09), (0.20, 0.0), (0.22, -0.17), (0.22, 0.17), (0.29, 0.0)]


def make_backend(cfg: Config) -> Backend:
    if cfg.mode == "sim":
        return SimBackend(scene=cfg.scene)
    from .backends.real import RealBackend

    if not cfg.serial_port:
        raise SystemExit("Für den echten Arm fehlt der serielle Port: in config.toml unter [real] port = \"/dev/tty...\" eintragen oder --port angeben.")
    return RealBackend(cfg.serial_port, cfg.robot_id, cfg.cameras, cfg.offsets_deg)


class App:
    """Everything the request handlers need."""

    def __init__(self, cfg: Config):
        self.cfg = cfg
        self.backend = make_backend(cfg)
        self.robot: Robot | None = None
        self.calibration = CameraCalibration(cfg.calibration_file)
        self.agent: AgentSession | None = None
        self.sockets: set[WebSocket] = set()
        self.backlog: list[dict] = []
        self.calibration_step = 0

    def start(self) -> None:
        self.backend.connect()
        self.robot = Robot(self.backend, self.cfg.limits)
        self._sim_calibration()
        self.agent = AgentSession(self.cfg, self.robot, self.calibration, self.broadcast)

    def _sim_calibration(self) -> None:
        if isinstance(self.backend, SimBackend):  # simulated cameras are known exactly
            for cam in ("top", "side"):
                self.calibration.set_projection(cam, self.backend.camera_projection(cam), self.cfg.limits.table_z)

    @property
    def ui_cameras(self) -> list[str]:
        extra = [] if self.cfg.mode == "sim" else ["twin"]
        return self.backend.camera_names + extra

    def broadcast(self, event: dict) -> None:
        if event.get("type") == "reset":
            self.backlog.clear()
        elif event.get("type") != "state":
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
        }


def create_app(cfg: Config) -> FastAPI:
    ctx = App(cfg)

    async def ticker() -> None:
        last_park = time.monotonic()
        while True:
            await asyncio.sleep(0.33)
            if ctx.sockets:
                ctx.broadcast(await asyncio.to_thread(ctx.snapshot))
            if cfg.auto_park_s > 0 and time.monotonic() - last_park > 2.0:
                last_park = time.monotonic()
                if await asyncio.to_thread(ctx.robot.auto_park, cfg.auto_park_s):
                    ctx.broadcast({"type": "info", "text": "Arm war länger untätig und wurde zum Schutz der Motoren in die Home-Position gefahren.", "t": time.time()})

    @asynccontextmanager
    async def lifespan(_: FastAPI):
        ctx.start()
        task = asyncio.create_task(ticker())
        yield
        task.cancel()
        await ctx.agent.stop()
        await ctx.agent.close()
        try:
            await asyncio.to_thread(ctx.robot.motors_off, True)
        finally:
            ctx.backend.close()

    app = FastAPI(title="SO-101 Claude Agent", lifespan=lifespan)

    @app.middleware("http")
    async def local_only(request: Request, call_next):
        # The app can move a robot and run code, so other websites must not be able to call it:
        # reject requests whose Host/Origin is not this server itself.
        if cfg.host in LOCAL_HOSTS:
            host = (request.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
            origin = request.headers.get("origin")
            if host not in LOCAL_HOSTS or (origin and urlparse(origin).hostname not in LOCAL_HOSTS):
                return JSONResponse({"detail": "forbidden"}, status_code=403)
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
            raise HTTPException(409, "Claude steuert gerade den Arm. Erst STOP drücken oder das Ende der Aufgabe abwarten.")

    # ------------------------------------------------------------------ pages
    @app.get("/")
    async def index():
        return FileResponse(STATIC / "index.html", headers={"Cache-Control": "no-store"})

    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    @app.get("/api/info")
    async def info():
        return {
            "mode": cfg.mode,
            "cameras": ctx.ui_cameras,
            "agent_cameras": ctx.backend.camera_names,
            "calibrated": [c for c in ctx.backend.camera_names if ctx.calibration.has(c)],
            "models": MODELS,
            "efforts": EFFORTS,
            "model": cfg.model,
            "effort": cfg.effort,
            "scenes": {k: v["title"] for k, v in SCENES.items()} if cfg.mode == "sim" else {},
            "scene": getattr(ctx.backend, "scene", None),
        }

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
        ctx.broadcast({"type": "info", "text": "STOP gedrückt: Bewegung abgebrochen, der Arm hält seine Position.", "t": time.time()})
        return {"ok": True}

    @app.post("/api/release")
    async def release():
        ctx.robot.clear_stop()
        ctx.broadcast({"type": "info", "text": "STOP freigegeben.", "t": time.time()})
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
        return await robot_call(ctx.robot.go_pose, str(body.get("name")), 0.8)

    @app.post("/api/sim/reset")
    async def sim_reset(body: dict):
        require_idle()
        if not isinstance(ctx.backend, SimBackend):
            raise HTTPException(400, "nur in der Simulation")
        scene = body.get("scene") or ctx.backend.scene
        was_on = ctx.backend.torque_on
        try:
            await asyncio.to_thread(ctx.backend.reset, scene)
        except ValueError as e:
            raise HTTPException(400, str(e)) from None
        ctx.robot._target = None
        ctx.robot.holding = False
        ctx._sim_calibration()
        if was_on:
            await asyncio.to_thread(ctx.robot.motors_on)
        return {"ok": True, "scene": scene}

    # ------------------------------------------------------------------ agent
    @app.post("/api/task")
    async def task(body: dict):
        prompt = str(body.get("prompt", "")).strip()
        model, effort = body.get("model") or cfg.model, body.get("effort") or cfg.effort
        if not prompt:
            raise HTTPException(400, "Bitte eine Aufgabe eingeben.")
        if model not in MODELS or effort not in EFFORTS:
            raise HTTPException(400, "Unbekanntes Modell oder Effort.")
        if not ctx.backend.torque_on:
            raise HTTPException(409, "Die Motoren sind aus. Bitte zuerst „Motoren an“ drücken.")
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
            z = cfg.limits.table_z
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
        host = (socket.headers.get("host") or "").rsplit(":", 1)[0].strip("[]")
        origin = socket.headers.get("origin")
        if cfg.host in LOCAL_HOSTS and (host not in LOCAL_HOSTS or (origin and urlparse(origin).hostname not in LOCAL_HOSTS)):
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
