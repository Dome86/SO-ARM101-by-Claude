"""The Claude agent: one conversation that controls the arm through the tools in `tools.py`.

Uses the Claude Agent SDK, i.e. the Claude Code runtime. It authenticates the same way
Claude Code does: with your Claude subscription login (`claude` -> /login) or, if set,
the ANTHROPIC_API_KEY environment variable.
"""

from __future__ import annotations

import asyncio
import logging
import time
from pathlib import Path
from typing import Callable

from claude_agent_sdk import (
    AssistantMessage,
    ClaudeAgentOptions,
    ClaudeSDKClient,
    ResultMessage,
    TextBlock,
    ThinkingBlock,
    ToolUseBlock,
)

from .config import Config
from .prompt import SYSTEM_PROMPT, session_context
from .robot import Robot
from .tools import Toolbox
from .vision import CameraCalibration

log = logging.getLogger(__name__)


class AgentSession:
    def __init__(self, cfg: Config, robot: Robot, calibration: CameraCalibration, emit: Callable[[dict], None], chess=None):
        self.cfg, self.robot, self.calibration, self.chess = cfg, robot, calibration, chess
        self._loop = asyncio.get_running_loop()
        self._emit_now = emit
        self.toolbox = Toolbox(robot, calibration, self.emit, chess)
        self._server, self._tool_names = self.toolbox.build()
        self._client: ClaudeSDKClient | None = None
        self._client_key: tuple | None = None
        self._session_id: str | None = None
        self._queue: asyncio.Queue = asyncio.Queue()
        self.running = False
        self._cancelled = False  # STOP was pressed since the task was handed over
        self.turns = 0
        self.total_cost = 0.0
        self._reported_cost = 0.0  # the running total in Claude's last result message
        self._worker = asyncio.create_task(self._work())

    # ------------------------------------------------------------------ events
    def emit(self, event: dict) -> None:
        """Send an event to the user interface; may be called from any thread."""
        event.setdefault("t", time.time())
        self._loop.call_soon_threadsafe(self._emit_now, event)

    # ------------------------------------------------------------------ public
    def start_task(self, prompt: str, model: str, effort: str, display: str | None = None) -> None:
        """Hand Claude a task. `display` is what the log shows instead of the full prompt."""
        if self.running:
            raise RuntimeError("A task is already running.")
        if self.robot.stop_event.is_set():
            raise RuntimeError("STOP is active. Release it first.")
        self.running, self._cancelled = True, False
        self.emit({"type": "user", "text": display or prompt})
        self.emit({"type": "status", "running": True})
        self._queue.put_nowait(("task", prompt, model, effort))

    async def stop(self) -> None:
        """STOP button: halt the arm immediately and interrupt Claude."""
        self._cancelled = self.running
        try:
            self.robot.stop()
        finally:  # whatever the arm answers, Claude is interrupted
            await self._interrupt()

    async def _interrupt(self) -> None:
        if self.running and self._client is not None:
            try:
                await self._client.interrupt()
            except Exception as e:  # noqa: BLE001
                log.warning("interrupt failed: %s", e)

    def new_conversation(self) -> None:
        self._queue.put_nowait(("reset",))

    async def close(self) -> None:
        self._worker.cancel()
        await self._disconnect()

    # ------------------------------------------------------------------ worker
    async def _work(self) -> None:
        """A single task owns the SDK client for its whole life (connect, queries, disconnect)."""
        while True:
            cmd = await self._queue.get()
            try:
                if cmd[0] == "task":
                    await self._run_task(*cmd[1:])
                elif cmd[0] == "reset":
                    await self._disconnect()
                    self._session_id = None
                    self.turns, self.total_cost, self._reported_cost = 0, 0.0, 0.0
                    self.toolbox.reset_namespace()
                    self.emit({"type": "reset"})
            except asyncio.CancelledError:
                raise
            except Exception as e:  # noqa: BLE001
                log.exception("agent worker")
                self.emit({"type": "error", "text": f"{type(e).__name__}: {e}"})

    def _context(self) -> str:
        """What the system prompt says about this session: cameras and their calibration, the scene, a running chess game."""
        b = self.robot.backend
        chess = None
        if self.chess is not None and self.chess.active:
            g = self.chess.setup
            chess = (
                f"a board with {g.square * 1000:.0f} mm squares lies in front of the arm (nearest edge at x = {g.x0}); "
                f"captured pieces go into the box at x = {g.bin[0]}, y = {g.bin[1]}. The board camera is '{g.camera}'."
            )
        return session_context(
            b.name, b.camera_names, [c for c in b.camera_names if self.calibration.has(c)], getattr(b, "scene", None), self.robot.limits, chess
        )

    def _options(self, model: str, effort: str, context: str) -> ClaudeAgentOptions:
        workdir = Path(self.cfg.data_dir) / "agent"
        workdir.mkdir(parents=True, exist_ok=True)
        return ClaudeAgentOptions(
            system_prompt=SYSTEM_PROMPT + context,
            model=model,
            effort=effort,
            thinking={"type": "adaptive", "display": "summarized"},
            tools=[],  # no built-in tools (no shell, no file access): only the robot tools below
            mcp_servers={"robot": self._server},
            allowed_tools=self._tool_names,
            strict_mcp_config=True,
            setting_sources=[],
            skills=[],
            # Claude Code keeps notes per project ("auto memory") and would load the ones of whoever
            # works on this folder with it. They have no business in the robot's conversation.
            env={"CLAUDE_CODE_DISABLE_AUTO_MEMORY": "1"},
            cwd=str(workdir.resolve()),
            max_turns=400,
            resume=self._session_id,
            stderr=lambda line: log.debug("claude: %s", line),
        )

    async def _connect(self, model: str, effort: str, context: str) -> None:
        await self._disconnect()
        self._client = ClaudeSDKClient(self._options(model, effort, context))
        await self._client.connect()
        self._client_key = (model, effort, context)

    def _cost_of_turn(self, reported: float | None) -> float | None:
        """The cost of the task that just ended, from the running total that Claude reports with every result.

        The total counts up for as long as one connection lasts. A new connection (another model or effort, a
        changed scene, after an error) may start from zero again or carry the old total on: a total that
        has not gone down is taken as carried on.
        """
        if reported is None:
            return None
        cost = reported - self._reported_cost if reported >= self._reported_cost else reported
        self._reported_cost = reported
        self.total_cost += cost
        return cost

    async def _disconnect(self) -> None:
        client, self._client, self._client_key = self._client, None, None
        if client is not None:
            try:
                await client.disconnect()
            except Exception as e:  # noqa: BLE001
                log.debug("disconnect: %s", e)

    async def _run_task(self, prompt: str, model: str, effort: str) -> None:
        started, moving0 = time.monotonic(), self.robot.moving_time
        try:
            # the system prompt describes the session (calibrated cameras, the scene, a chess game): when that
            # has changed, connect anew so that Claude is told; the conversation itself is kept
            context = self._context()
            if self._client is None or self._client_key != (model, effort, context):
                self.emit({"type": "info", "text": f"Connecting to Claude ({model}, effort {effort}) …"})
                await self._connect(model, effort, context)
            if self._cancelled:  # STOP while connecting: there was nothing to interrupt yet
                self.emit({"type": "info", "text": "The task was stopped before Claude started on it."})
                return
            await self._client.query(prompt)
            async for msg in self._client.receive_response():
                if isinstance(msg, AssistantMessage):
                    if msg.error:
                        self.emit({"type": "error", "text": f"Claude reported an error: {msg.error}"})
                    for block in msg.content:
                        if isinstance(block, TextBlock) and block.text.strip():
                            self.emit({"type": "text", "text": block.text})
                        elif isinstance(block, ThinkingBlock) and block.thinking.strip():
                            self.emit({"type": "thinking", "text": block.thinking})
                        elif isinstance(block, ToolUseBlock):
                            self.emit({"type": "tool_use", "name": block.name.split("__")[-1], "input": block.input})
                elif isinstance(msg, ResultMessage):
                    self._session_id = msg.session_id or self._session_id
                    self.turns += 1
                    cost = self._cost_of_turn(msg.total_cost_usd)
                    duration = time.monotonic() - started
                    moving = self.robot.moving_time - moving0
                    self.emit(
                        {
                            "type": "result",
                            "is_error": bool(msg.is_error),
                            "subtype": msg.subtype,
                            "duration_s": round(duration, 1),
                            "moving_s": round(moving, 1),
                            "thinking_s": round(max(0.0, duration - moving), 1),
                            "cost_usd": round(cost, 4) if cost else None,  # of this task; the conversation's total is in the state
                            "steps": msg.num_turns,
                        }
                    )
        except Exception as e:  # noqa: BLE001
            log.exception("task failed")
            self.emit({"type": "error", "text": _explain(e)})
            await self._disconnect()
        finally:
            self.running = False
            self.emit({"type": "status", "running": False})


def _explain(e: Exception) -> str:
    text = f"{type(e).__name__}: {e}"
    low = text.lower()
    if "login" in low or "auth" in low or "api key" in low or "401" in low:
        text += " – Claude is not signed in. Run `claude` in a terminal and enter `/login` (or set ANTHROPIC_API_KEY)."
    return text
