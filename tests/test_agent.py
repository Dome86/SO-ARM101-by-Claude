"""The agent session: what it reports about a task."""

import asyncio

from so101_agent.agent import AgentSession
from so101_agent.config import Config
from so101_agent.robot import Robot
from so101_agent.vision import CameraCalibration
from test_safety import FakeArm


def test_the_cost_of_a_task_is_taken_from_the_running_total():
    session = AgentSession.__new__(AgentSession)  # only the bookkeeping, no connection to Claude
    session.total_cost, session._reported_cost = 0.0, 0.0
    # Claude reports a total that counts up over the tasks of one connection
    assert session._cost_of_turn(0.05) == 0.05
    assert round(session._cost_of_turn(0.08), 4) == 0.03
    assert session._cost_of_turn(None) is None  # nothing reported: nothing changes
    # a new connection (another model, say) starts from zero again
    assert session._cost_of_turn(0.02) == 0.02
    assert round(session.total_cost, 4) == 0.10


class SlowClaude:
    """Stands in for the connection to Claude: connecting takes a moment, and everything asked of it is noted."""

    def __init__(self):
        self.asked, self.interrupts = [], 0

    async def query(self, prompt):
        self.asked.append(prompt)

    async def receive_response(self):
        return
        yield

    async def interrupt(self):
        self.interrupts += 1

    async def disconnect(self): ...


def test_a_stop_while_connecting_keeps_the_task_from_starting():
    async def scenario():
        events = []
        robot = Robot(FakeArm())
        session = AgentSession(Config(), robot, CameraCalibration(), events.append)
        claude = SlowClaude()

        async def connect(model, effort, context):
            await asyncio.sleep(0.3)
            session._client, session._client_key = claude, (model, effort, context)

        session._connect = connect
        session.start_task("Pick up the cube.", "claude-opus-5-5", "medium")
        await asyncio.sleep(0.1)
        await session.stop()  # nothing to interrupt yet: Claude is not connected
        await asyncio.sleep(0.5)
        assert claude.asked == [] and not session.running
        assert any("stopped before Claude started" in e.get("text", "") for e in events)

        robot.clear_stop()  # the next task runs as usual
        session.start_task("Pick up the cube.", "claude-opus-5-5", "medium")
        await asyncio.sleep(0.2)
        assert claude.asked == ["Pick up the cube."]
        await session.close()

    asyncio.run(scenario())


def test_claude_is_interrupted_even_if_the_arm_does_not_answer_the_stop():
    async def scenario():
        robot = Robot(FakeArm())
        session = AgentSession(Config(), robot, CameraCalibration(), lambda event: None)
        session._client, session.running = SlowClaude(), True

        def unplugged():
            robot.stop_event.set()
            raise ConnectionError("no status packet")

        robot.stop = unplugged
        try:
            await session.stop()
        except ConnectionError:
            pass
        assert session._client.interrupts == 1 and robot.stop_event.is_set()
        session.running = False
        await session.close()

    asyncio.run(scenario())
