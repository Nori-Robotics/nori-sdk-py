"""The SDK covers the spec, in the direction test_conformance.py does not check.

test_conformance proves that what the SDK builds validates and that golden frames decode.
It cannot see the SDK falling BEHIND the spec: a new message type, a new field on a reply,
or a new enum value would pass it silently. These tests fail on exactly that, so the nightly
run against spec `main` (ci.yml) flags a spec addition until the SDK mirrors it or records
why it does not. Allowlists carry their reason and fail once they are no longer needed.
"""

from __future__ import annotations

import dataclasses
import json
import typing

import pytest

from _spec import SPEC_DIR, load_fixtures, load_schema
from nori_sdk import protocol

jsonschema = pytest.importorskip("jsonschema")

pytestmark = pytest.mark.skipif(
    SPEC_DIR is None,
    reason="nori-protocol spec not found; set NORI_PROTOCOL_DIR or init the submodule",
)

# Spec types this SDK deliberately does not model.
SPEC_IGNORED = {
    "hello": "the bridge-originated daemon handshake; a session client never sends it",
    "camera_calibration": "a gateway verb this SDK does not expose yet; read raw frames via on()",
}

# Schema properties a parsed type deliberately does not carry as a field of the same name.
UNMODELLED = {
    "telemetry": {"status": "flattened into safety / watchdog / latch_reason / motor_faults"},
}


def _spec_types() -> set[str]:
    if SPEC_DIR is None:
        return set()
    return {
        path.stem
        for layer in ("session", "daemon")
        for path in (SPEC_DIR / "schema" / layer).glob("*.json")
        if not path.name.startswith("_")
    }


SPEC_TYPES = _spec_types()
SDK_KINDS = protocol.INBOUND_KINDS | protocol.OUTBOUND_KINDS


def _validator(message_type: str):
    schema = load_schema(message_type)
    assert schema is not None, f"no schema for type={message_type!r}"
    return jsonschema.Draft202012Validator(
        schema, format_checker=jsonschema.Draft202012Validator.FORMAT_CHECKER
    )


def _assert_valid(frame: dict) -> None:
    errors = [e.message for e in _validator(frame["type"]).iter_errors(frame)]
    assert not errors, f"{frame} does not match the spec: {errors}"


def _parsed_classes() -> dict[str, type]:
    """{inbound kind: the dataclass decode() produces}, from the golden fixtures."""
    out: dict[str, type] = {}
    for _name, frame in load_fixtures():
        kind = frame["type"]
        if kind in protocol.INBOUND_KINDS and kind not in out:
            _, parsed, _ = protocol.decode(json.dumps(frame))
            if parsed is not None:
                out[kind] = type(parsed)
    return out


# --- message types, both ways ------------------------------------------------------------


def test_every_spec_type_is_modelled_or_explained():
    missing = SPEC_TYPES - SDK_KINDS - set(SPEC_IGNORED)
    assert not missing, (
        f"the spec defines {sorted(missing)}, which this SDK neither sends nor receives: "
        "mirror them, or add them to SPEC_IGNORED with the reason"
    )


def test_every_sdk_kind_has_a_schema():
    unspecced = SDK_KINDS - SPEC_TYPES
    assert not unspecced, (
        f"the SDK speaks {sorted(unspecced)}, which the spec does not define: "
        "specify them in Nori-Protocol first"
    )


def test_the_allowlists_are_still_needed():
    stale = {k for k in SPEC_IGNORED if k in SDK_KINDS or k not in SPEC_TYPES}
    parsed = _parsed_classes()
    for kind, fields in UNMODELLED.items():
        cls = parsed.get(kind)
        names = {f.name for f in dataclasses.fields(cls)} if cls else set()
        stale |= {f"{kind}.{f}" for f in fields if f in names}
    assert not stale, f"allowlist entries no longer needed: {sorted(stale)}"


# --- reply fields ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", sorted(_parsed_classes()) if SPEC_DIR else [])
def test_every_schema_field_is_modelled(kind):
    """A field the robot sends that the dataclass lacks is unreachable through the session
    API (the RecordState / Telemetry / Alert / DaemonStatus gaps of 2026-12)."""
    cls = _parsed_classes()[kind]
    props = set(load_schema(kind)["properties"]) - {"type"}
    fields = {f.name for f in dataclasses.fields(cls)}
    missing = props - fields - set(UNMODELLED.get(kind, {}))
    assert not missing, (
        f"{cls.__name__} does not model {sorted(missing)} from the {kind} schema: add the "
        "fields, or list them in UNMODELLED with the reason"
    )


# --- every outbound enum value ----------------------------------------------------------------


def _enum(message_type: str, prop: str) -> list:
    return list(load_schema(message_type)["properties"][prop]["enum"])


def test_every_command_name_is_a_spec_command():
    names = set(typing.get_args(protocol.CommandName))
    assert names <= set(_enum("command", "name"))
    for name in sorted(names):
        _assert_valid(protocol.command(name))


def test_every_video_link_and_call_value_builds_a_valid_frame():
    for quality in _enum("video", "quality"):
        _assert_valid(protocol.video_quality(quality))
    for mode in _enum("link", "mode"):
        _assert_valid(protocol.link(mode))
    for state in _enum("call", "state"):
        _assert_valid(protocol.call(state=state))
    _assert_valid(protocol.call(mic_muted=True))


def test_every_policy_stream_action_and_dest_builds_a_valid_frame():
    for action in _enum("policy_stream", "action"):
        _assert_valid(protocol.policy_stream(action))
    for dest in _enum("policy_stream", "dest"):
        _assert_valid(protocol.policy_stream("start", dest=dest, token="t"))


def test_the_review_verbs_build_valid_frames():
    episode = "8d9f1a2b-3c4d-4e5f-8a9b-0c1d2e3f4a5b"
    request = "1f2e3d4c-5b6a-4978-8a9b-0c1d2e3f4a5b"
    _assert_valid(protocol.record("episode_start", "pick", request_id=request,
                                  review_required=True, stereo=True))
    for verb in ("episode_keep", "episode_reject"):
        _assert_valid(protocol.record(verb, request_id=request, episode_id=episode))
        with pytest.raises(ValueError, match="episode_id"):
            protocol.record(verb)


# --- client-side bounds equal the spec's ------------------------------------------------------


def test_the_sdk_bounds_are_the_spec_bounds():
    record = load_schema("record")["properties"]
    assert protocol.RECORD_MAX_TAGS == record["tags"]["maxItems"]
    assert protocol.RECORD_TAG_MAX_CHARS == record["tags"]["items"]["maxLength"]
    assert protocol.RECORD_NOTES_MAX_CHARS == record["notes"]["maxLength"]
    navigation = load_schema("navigation")["properties"]
    assert protocol.NAVIGATION_NAME_MAX_CHARS == navigation["name"]["maxLength"]
    assert protocol.NAVIGATION_NAME_MAX_CHARS == navigation["new_name"]["maxLength"]
    sound = load_schema("play_sound")["properties"]
    assert (sound["gain"]["minimum"], sound["gain"]["maximum"]) == (0, 1)
    assert sound["url"]["pattern"] == "^https://"


REQUEST = "6f1c2b0e-3d4a-4c5b-9e8f-7a6b5c4d3e2f"
CLIP = "https://example.s3.amazonaws.com/sounds/a/b/clip.wav"


@pytest.mark.parametrize(
    "build",
    [
        lambda: protocol.record("episode_start", tags=["t"] * (protocol.RECORD_MAX_TAGS + 1)),
        lambda: protocol.record("episode_start", tags=["x" * (protocol.RECORD_TAG_MAX_CHARS + 1)]),
        lambda: protocol.record("episode_start", tags=[""]),
        lambda: protocol.record("episode_stop", notes="n" * (protocol.RECORD_NOTES_MAX_CHARS + 1)),
        lambda: protocol.navigation("remember_waypoint", REQUEST, name=""),
        lambda: protocol.navigation(
            "remember_waypoint", REQUEST, name="n" * (protocol.NAVIGATION_NAME_MAX_CHARS + 1)),
        lambda: protocol.play_sound(REQUEST, CLIP, gain=1.5),
        lambda: protocol.play_sound(REQUEST, "http://example.com/sounds/a.wav"),
        lambda: protocol.video_bitrate(0),
        lambda: protocol.video_quality("ultra"),
        lambda: protocol.link("satellite"),
        lambda: protocol.call(),
        lambda: protocol.call(state="hold"),
        lambda: protocol.policy_stream("teleport"),
        lambda: protocol.policy_stream("start", dest="mars"),
    ],
)
def test_out_of_bounds_input_never_reaches_the_wire(build):
    with pytest.raises(ValueError):
        build()
