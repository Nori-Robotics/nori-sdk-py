"""play_sound: one sound-library clip on the robot speaker (capability `play_sound`).

Mirrors the gateway (nori_ws nori_gateway protocol.py _handle_play_sound) and the TS SDK's
playSound(): a single reply when the clip finishes, retries under one request_id, and a
refusal returned rather than raised.
"""

from __future__ import annotations

import json
from typing import Any

import pytest

from nori_sdk import RobotUnreachable, SoundStatus, TeleopError, protocol
from nori_sdk.mock import MockRobot, mock_session

CLIP = (
    "https://nori-job-artifacts-test-553490164170-us-east-2-an.s3.us-east-2.amazonaws.com"
    "/sounds/c0ffee00/5f2e9a1c/clip.wav?X-Amz-Signature=abc"
)
REQUEST = "6f1c2b0e-3d4a-4c5b-9e8f-7a6b5c4d3e2f"


class SilentSpeaker(MockRobot):
    """Receives play_sound and never answers: a dropped reply."""

    def handle(self, raw: str | dict[str, Any]) -> list[str]:
        message = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if message.get("type") == "play_sound":
            self.received.append(message)
            return []
        return super().handle(raw)


async def test_a_clip_plays_and_reports_how_long():
    bot = MockRobot()
    bot.sound_duration_s = 2.5
    async with mock_session(bot) as robot:
        await robot.wait_ready()
        status = await robot.play_sound(CLIP, "5f2e9a1c", gain=0.8)
    assert isinstance(status, SoundStatus)
    assert status.ok and status.error is None and status.duration_s == 2.5
    assert bot.sounds_played == [CLIP]


async def test_a_refusal_is_returned_not_raised():
    bot = MockRobot()
    bot._play_sound = lambda message: {  # type: ignore[method-assign]
        "type": "sound_status", "request_id": message["request_id"], "ok": False,
        "error": "sound playback requires an authorized private session", "duration_s": 0.0}
    async with mock_session(bot) as robot:
        await robot.wait_ready()
        status = await robot.play_sound(CLIP)
    assert not status.ok and status.error == "sound playback requires an authorized private session"


@pytest.mark.parametrize("url, gain", [("", 1.0), ("http://x/sounds/a.wav", 1.0),
                                       (CLIP, 1.5), (CLIP, -0.1), (CLIP, float("nan"))])
async def test_an_invalid_link_or_gain_never_reaches_the_wire(url, gain):
    bot = MockRobot()
    async with mock_session(bot) as robot:
        await robot.wait_ready()
        with pytest.raises(ValueError):
            await robot.play_sound(url, gain=gain)
    assert bot.sounds_played == []


async def test_a_robot_without_the_capability_is_refused_before_the_wire():
    bot = MockRobot(capabilities=["task_jog"])
    async with mock_session(bot) as robot:
        await robot.wait_ready()
        with pytest.raises(TeleopError, match="play_sound"):
            await robot.play_sound(CLIP)
    assert bot.sounds_played == []


async def test_an_unanswered_clip_is_retried_under_one_request_id_then_raises():
    """The robot ignores a retry while the clip plays and replays its reply afterwards, so
    resending the SAME id is what makes a dropped frame safe -- a fresh id would play twice."""
    bot = SilentSpeaker()
    async with mock_session(bot) as robot:
        await robot.wait_ready()
        with pytest.raises(RobotUnreachable, match="no reply within"):
            await robot.play_sound(CLIP, timeout=2.0)
    sent = [f for f in bot.received if f.get("type") == "play_sound"]
    assert len(sent) > 1, "the request was never retried"
    assert len({f["request_id"] for f in sent}) == 1


def test_the_double_replays_a_retry_and_drops_a_non_uuid_id():
    bot = MockRobot()
    frame = protocol.play_sound(REQUEST, CLIP)
    first = json.loads(bot.handle(frame)[0])
    second = json.loads(bot.handle(frame)[0])
    assert second == first and bot.sounds_played == [CLIP], "a retry must not play twice"
    assert bot.handle(protocol.play_sound("not-a-uuid", CLIP)) == []


def test_frame_and_reply_shapes():
    assert protocol.play_sound(REQUEST, CLIP, sound_id="s1", gain=0.5) == {
        "type": "play_sound", "request_id": REQUEST, "url": CLIP, "sound_id": "s1", "gain": 0.5,
    }
    kind, parsed, _ = protocol.decode(json.dumps(
        {"type": "sound_status", "request_id": REQUEST, "ok": False,
         "error": "preempted", "duration_s": 1.1}))
    assert kind == "sound_status"
    assert parsed == SoundStatus(ok=False, request_id=REQUEST, error="preempted", duration_s=1.1)
