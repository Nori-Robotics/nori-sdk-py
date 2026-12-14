"""Every frame the mock robot emits conforms to the spec, in every configuration.

The mock is what SDK users and these tests rehearse against, and it claims to mirror the A3
gateway. A frame it emits that no robot could send (an empty camera layout, a link mode of
"mock") teaches a client the wrong thing and hides real bugs, so its output is held to the
same schemas as the gateway's.
"""

from __future__ import annotations

import json
import uuid

import pytest

from _spec import SPEC_DIR, load_schema
from nori_sdk import protocol
from nori_sdk.mock import MockRobot

jsonschema = pytest.importorskip("jsonschema")

pytestmark = pytest.mark.skipif(
    SPEC_DIR is None,
    reason="nori-protocol spec not found; set NORI_PROTOCOL_DIR or init the submodule",
)

CONFIGURATIONS = {
    "default": {},
    "offline": {"online": False},
    "no_descriptor": {"descriptor": None},
    "no_cameras": {"cameras": False},
    "no_capabilities": {"capabilities": []},
    "l2_streamer": {"capabilities": ["task_jog", "record", "policy_stream"]},
}


def _rid() -> str:
    return str(uuid.uuid4())


def _drive(bot: MockRobot) -> None:
    """Every verb the mock answers, plus its unsolicited frames."""
    bot.on_channel_open()
    bot.repeat_layout()
    bot.telemetry(with_status=True)
    bot.telemetry(with_status=False)
    for name in ("arm", "disarm", "estop", "reset_latch"):
        bot.handle(protocol.command(name))
    bot.handle(protocol.control_jog(1, {"left_arm": {"shoulder_pan": 0.5}}))
    bot.handle(protocol.control_action(2, {"left_arm_gripper.pos": 10.0}))
    for verb in ("session_start", "episode_start", "episode_stop", "status", "session_end",
                 "start", "stop", "discard_last"):
        bot.handle(protocol.record(verb, "task"))
    started = bot.handle(protocol.record("episode_start", "pick", request_id=_rid(),
                                         review_required=True))
    episode_id = json.loads(started[0]).get("episode_id") if started else None
    bot.handle(protocol.record("episode_stop", request_id=_rid()))
    bot.handle(protocol.record("review_status", request_id=_rid()))
    if episode_id:
        bot.handle(protocol.record("episode_keep", request_id=_rid(), episode_id=episode_id))
    for action in ("start", "status", "stop"):
        bot.handle(protocol.policy_stream(action, dest="laptop") if action == "start"
                   else protocol.policy_stream(action))
    bot.handle(protocol.navigation("remember_waypoint", _rid(), name="Dock"))
    bot.handle(protocol.navigation("list_waypoints", _rid()))
    bot.handle(protocol.navigation("start", _rid(), name="Dock", goal_id=_rid()))
    bot.handle(protocol.navigation("status", _rid()))
    bot.handle(protocol.sensor_stream("configure", _rid(), lidar_hz=5, imu_hz=10, pose_hz=1))
    bot.handle(protocol.sensor_stream("status", _rid()))
    bot.handle(protocol.play_sound(_rid(), "https://example.s3.amazonaws.com/sounds/a/b.wav"))
    for _ in range(40):
        bot.step(0.1)
        bot.drain_events()
    bot.perception([{"label": "cup", "confidence": 0.9}])


@pytest.mark.parametrize("config", sorted(CONFIGURATIONS))
def test_every_frame_the_mock_emits_conforms(config):
    sent: list[str] = []
    bot = MockRobot(on_send=sent.append, **CONFIGURATIONS[config])
    _drive(bot)
    assert sent, "the mock emitted nothing: the script did not reach it"
    problems = []
    for raw in sent:
        frame = json.loads(raw)
        kind = frame.get("type")
        if kind not in protocol.INBOUND_KINDS:
            problems.append(f"{kind!r} is not a kind the SDK receives")
            continue
        validator = jsonschema.Draft202012Validator(
            load_schema(kind), format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
        )
        for error in validator.iter_errors(frame):
            path = "/".join(map(str, error.path)) or "<root>"
            problems.append(f"{kind} {path}: {error.message}")
    unique = list(dict.fromkeys(problems))
    assert not unique, f"{config}: the mock emitted frames the spec rejects:\n  " + "\n  ".join(
        unique[:20]
    )


def test_an_unadvertised_verb_gets_no_answer_or_a_refusal_like_the_gateway():
    bot = MockRobot(capabilities=[])
    assert bot.handle(protocol.policy_stream("status")) == []
    refused = [json.loads(f) for f in bot.handle(
        protocol.play_sound(_rid(), "https://example.s3.amazonaws.com/sounds/a/b.wav"))]
    assert refused and refused[0]["ok"] is False
    assert refused[0]["error"] == "sound playback is unavailable"
    record = [json.loads(f) for f in bot.handle(protocol.record("status"))]
    assert record and record[0]["ok"] is False and record[0]["error"] == "recorder unreachable"


def test_arming_is_reported_on_daemon_status():
    bot = MockRobot()
    armed = [json.loads(f) for f in bot.handle(protocol.command("arm"))]
    assert armed[-1] == {"type": "daemon_status", "state": "online",
                         "arm_requested": True, "armed": True}
    disarmed = [json.loads(f) for f in bot.handle(protocol.command("disarm"))]
    assert disarmed[-1]["armed"] is False and disarmed[-1]["arm_requested"] is False


def test_no_descriptor_means_no_empty_layout():
    sent: list[str] = []
    MockRobot(on_send=sent.append, descriptor=None).on_channel_open()
    assert "camera_layout" not in {json.loads(f)["type"] for f in sent}
