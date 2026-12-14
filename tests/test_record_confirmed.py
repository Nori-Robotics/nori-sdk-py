"""record_confirmed() and the reply routing around it (code review, 2026-12-14).

Three failure modes, each reproduced before the fix:
  * a builder ValueError left a waiter queued, so the NEXT record() / policy_stream() call
    timed out while its own reply resolved the orphan;
  * on a robot that does not echo request_id, record_confirmed() resent the verb every
    0.75 s for its whole timeout (on L2 each discard_last destroys another session);
  * a correlated reply that arrived after its call gave up was dropped, so record_state and
    subscribers never saw a take that had in fact started.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from nori_sdk import TeleopError
from nori_sdk.mock import MockRobot, mock_session


class NoEcho(MockRobot):
    """A robot that answers record verbs but never echoes request_id (L2, older A3)."""

    def handle(self, raw: str | dict[str, Any]) -> list[str]:
        message = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if message.get("type") == "record":
            message = {k: v for k, v in message.items() if k != "request_id"}
        return super().handle(message)  # the base records every frame in `received`


class Slow(MockRobot):
    """Withholds its record replies; the test releases them late."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.held: list[str] = []

    def handle(self, raw: str | dict[str, Any]) -> list[str]:
        message = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if message.get("type") == "record":
            self.held.extend(super().handle(message))
            return []
        return super().handle(raw)


async def test_a_rejected_argument_does_not_break_the_next_call():
    bot = MockRobot()
    bot.capabilities.append("policy_stream")
    async with mock_session(bot) as robot:
        await robot.wait_ready()
        with pytest.raises(ValueError):
            await robot.record("episode_start", tags=["x"] * 9)
        state = await robot.record("session_start", timeout=2)
        assert state.ok
        with pytest.raises(ValueError):
            await robot.policy_stream("teleport")
        reply = await robot.policy_stream("status", timeout=2)
        assert reply.ok


async def test_a_robot_that_does_not_echo_runs_the_verb_once_and_is_then_refused():
    bot = NoEcho()
    async with mock_session(bot) as robot:
        await robot.wait_ready()
        with pytest.raises(TeleopError, match="does not echo request ids"):
            await robot.record_confirmed("session_start", timeout=5)
        assert len([m for m in bot.received if m.get("action") == "session_start"]) == 1
        with pytest.raises(TeleopError, match="use record"):
            await robot.record_confirmed("status")
        # The legacy path still works on that robot.
        assert (await robot.record("status", timeout=2)).ok


async def test_a_correlated_reply_teaches_the_client_that_resends_are_safe():
    bot = MockRobot()
    async with mock_session(bot) as robot:
        await robot.wait_ready()
        assert robot._record_correlates is None
        await robot.record_confirmed("session_start")
        assert robot._record_correlates is True


async def test_a_late_correlated_reply_still_updates_state_and_subscribers():
    bot = Slow()
    async with mock_session(bot) as robot:
        await robot.wait_ready()
        seen: list[Any] = []
        robot.on("record_status", seen.append)
        with pytest.raises(Exception, match="no correlated reply"):
            await robot.record_confirmed("episode_start", "pick", timeout=0.2)
        assert bot.held, "the robot never produced the reply"
        for frame in bot.held:
            robot._handle_frame(frame)
        assert robot.record_state is not None and robot.record_state.recording is True
        assert seen and seen[-1].recording is True
