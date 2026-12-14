"""The nori-protocol wire vocabulary, operator side. Pure functions, zero dependencies.

This module is the Python counterpart of the message literals scattered through @nori/sdk's
teleop.ts, and the mirror image of the robot's nori_gateway/protocol.py: what that module
`handle()`s, this module builds, and what it emits, this module parses.

Keeping it separate from the session (teleop.py) is the point — the vocabulary is the part
that must stay byte-identical across three implementations (TS SDK, this SDK, the robot
gateway), so it lives somewhere it can be tested against shared conformance vectors with no
WebRTC stack in the room. See tests/vectors/ and README "Staying in sync".

SAFETY: nothing here can make a robot unsafe. Clamping, the watchdog, E-STOP and the torque
lifecycle all live on the robot, which defends itself against any client — a malformed or
hostile frame can at worst be ignored.
"""

from __future__ import annotations

import json
from typing import Any, Literal

from .types import (
    ActionStatus,
    Alert,
    CameraLayout,
    DaemonStatus,
    ImuSample,
    LidarScan,
    MapPose,
    NavigationStatus,
    Perception,
    PolicyStreamStatus,
    RecordState,
    RobotError,
    RobotInfo,
    SensorStreamStatus,
    SoundStatus,
    Telemetry,
)

# Frames the robot may send us. Anything outside this set is ignored (forward compat).
INBOUND_KINDS = frozenset(
    {
        "ack",
        "telemetry",
        "camera_layout",
        "daemon_status",
        "action_status",
        "record_status",
        "policy_stream_status",
        "navigation_status",
        "sensor_stream_status",
        "sound_status",
        "lidar_scan",
        "imu",
        "navigation_map",
        "frame",
        "map_pose",
        "perception",
        "error",
        "alert",
    }
)

# Frames we may send. The robot ignores what it doesn't know, and so must we.
OUTBOUND_KINDS = frozenset(
    {
        "control",
        "command",
        "video",
        "link",
        "frame",
        "record",
        "policy_stream",
        "call",
        "navigation",
        "sensor_stream",
        "play_sound",
    }
)

# A `jog` payload: normalized rates in [-1, 1] per DOF. The robot scales by its own per-tick
# step, so these are intent, not units. Nested per group:
#   {"left_arm": {"shoulder_pan": 0.5}, "base": {"linear": 1.0}, "left_lift": -0.3}
# NOTE the base keys: "linear"/"angular", NOT the descriptor's "x.vel"/"theta.vel".
# A robot reads linear/angular as absent -- i.e. STOP -- from an x/theta payload.
Jog = dict[str, Any]

# An `action` payload: ABSOLUTE targets, flat "<motor>.pos" -> value, in the units named by
# RobotInfo.norm_mode (normally "range_m100_100"; grippers are [0, 100]).
Action = dict[str, float]

# Recording verbs. Grouped by what they do to DATA, because that is the axis that matters and
# the names do not reliably signal it.
#
#   KEEPS DATA
#     session_start    open a collection
#     episode_start    open an episode (opens a session too, if none is open)
#     episode_stop     finalise and KEEP the open episode
#     session_end      close the session and keep it for shipping
#     status           read-only
#
#   DESTROYS DATA -- irreversibly, on disk
#     episode_discard  finalise and DROP the open episode
#     session_discard  drop the ENTIRE open session (or, straight after session_end, the most
#                      recent one). NOT a synonym for session_end -- they are opposites, and
#                      despite sitting beside the aliases below this one is canonical.
#
#   LEGACY ALIASES -- deployed clients still send these and robots still accept them, so this
#   SDK must be able to name them. Prefer the canonical verbs above in new code.
#     start            open a session AND an episode
#     stop             finalise the episode -- and on L2 ALSO END THE SESSION. A client using
#                      `stop` between episodes on an L2 silently gets a different session
#                      than it expects.
#     discard          DESTROYS on L2 (alias for session_discard); KEEPS on A3/L3 (folded into
#                      session_end). The same verb means opposite things per stack. This
#                      divergence is real and unresolved upstream -- do not build a UI on it.
#     discard_last     alias for session_discard on L2, targeting the most recent session.
RecordOutcome = Literal["success", "failure", "aborted"]

RecordVerb = Literal[
    "session_start",
    "episode_start",
    "episode_stop",
    "episode_discard",
    "session_end",
    "session_discard",
    "status",
    "start",
    "stop",
    "discard",
    "discard_last",
    # Opt-in L3 review; Keep/Reject require an episode_id.
    "review_status",
    "episode_keep",
    "episode_reject",
]

# The verbs that delete recorded data. `discard` is deliberately absent: it destroys on L2 and
# keeps on A3, so it belongs to neither set and a caller must resolve it per robot.
DESTRUCTIVE_RECORD_VERBS = frozenset({"episode_discard", "session_discard", "discard_last"})

CommandName = Literal["estop", "reset_latch", "arm", "disarm"]

# Named navigation. Every request carries a UUID `request_id` the robot treats as IDEMPOTENT,
# so a transport retry of the SAME id can never start a duplicate physical goal. `start` also
# carries a client-generated UUID `goal_id` that correlates the lifecycle snapshots.
NavigationAction = Literal[
    "list_waypoints",
    "remember_waypoint",
    "delete_waypoint",
    "start",
    "cancel",
    "status",
    # Capability `navigation_map`: the saved map image and waypoint edits by pose.
    "get_map",
    "remember_waypoint_at",
    "move_waypoint",
    "rename_waypoint",
    # Capability `navigation_goal_pose`: a trip to a point on the saved map.
    "start_pose",
]

# The navigation actions that mutate stored destinations. Neither moves the robot.
DESTRUCTIVE_NAVIGATION_ACTIONS = frozenset({"delete_waypoint"})

# The navigation actions that MOVE THE ROBOT.
MOVING_NAVIGATION_ACTIONS = frozenset({"start", "start_pose"})

SensorStreamAction = Literal["configure", "status"]


# --- outbound builders ---------------------------------------------------------------------
# Each returns a plain dict; the session serializes. Split this way so tests can assert on
# structure without a transport, and so a caller can inspect/log a frame before it flies.


def control_jog(seq: int, jog: Jog) -> dict[str, Any]:
    """The continuous velocity stream. Send it at ~20 Hz while the operator is holding an
    input: the robot's watchdog ramps to a stop if frames stop arriving inside
    WatchdogProfile.t_warn_ms, which is the intended dead-man behavior, not a bug to work
    around. Send an all-zero jog to stop cleanly."""
    return {"type": "control", "seq": seq, "jog": jog}


def control_action(seq: int, action: Action, action_id: str = "") -> dict[str, Any]:
    """An absolute move. With an action_id the robot replies `action_status` (accepted or
    blocked); without one it is fire-and-forget."""
    frame: dict[str, Any] = {"type": "control", "seq": seq, "action": action}
    if action_id:
        frame["action_id"] = action_id
    return frame


POSE_FRAME = "base_footprint"


def control_pose(
    seq: int,
    side: str,
    position_m: list[float] | tuple[float, ...],
    orientation_xyzw: list[float] | tuple[float, ...] | None = None,
    action_id: str = "",
) -> dict[str, Any]:
    """An absolute Cartesian pose target for one arm's gripper TCP, solved to joints ON THE
    ROBOT (spec control.json `pose`; gate on the "pose_targets" capability).

    The frame is named in every message and is always base_footprint today: fixed to the
    robot, stable across lift travel. Metres, REP-103 (+x forward, +y left, +z up), and the
    orientation — when you send one — is a ROS-order quaternion [x, y, z, w]. Omit it for
    "get the gripper to this point, any wrist angle": the robot solves at its current
    wrist, and forcing a full pose turns those tasks into avoidable IK failures.

    ONE arm per frame: a control frame carries one action_id and arms fail independently,
    so a dual-arm pose is two calls. Malformed vectors raise here rather than flying —
    the robot would refuse them as `bad_pose` after a round trip."""
    if side not in ("left", "right"):
        raise ValueError(f"side must be 'left' or 'right', got {side!r}")
    if len(position_m) != 3:
        raise ValueError(f"position_m needs [x, y, z] metres, got {position_m!r}")
    if orientation_xyzw is not None and len(orientation_xyzw) != 4:
        raise ValueError(
            f"orientation_xyzw needs [x, y, z, w], got {orientation_xyzw!r}")
    target: dict[str, Any] = {
        "frame": POSE_FRAME,
        "position_m": [float(v) for v in position_m],
    }
    if orientation_xyzw is not None:
        target["orientation_xyzw"] = [float(v) for v in orientation_xyzw]
    frame: dict[str, Any] = {
        "type": "control", "seq": seq, "pose": {f"{side}_arm": target}}
    if action_id:
        frame["action_id"] = action_id
    return frame


def control_leader(seq: int, leader_action_deg: dict[str, float]) -> dict[str, Any]:
    """Absolute pose from a physical leader arm. Keys are flat "<side>_arm_<joint>.pos";
    body joints are DEGREES around the calibrated leader zero, grippers normalized [0, 100].
    The robot does calibration-normalize + IK + a server-side slew clamp.

    Note: L2 leader keys are not mappable to a 7-DOF A3 arm — the A3 gateway logs and
    ignores them. Check RobotInfo.descriptor (or capabilities["leader_action_deg"]) before
    driving a robot this way."""
    return {"type": "control", "seq": seq, "leader_action_deg": leader_action_deg}


def control_reset(arm: str) -> dict[str, Any]:
    """Clear the per-arm latch/target state. Note this rides `control`, not `command`."""
    return {"type": "control", "reset": {arm: True}}


def command(name: CommandName) -> dict[str, Any]:
    """E-STOP or latch reset. Wire shape is a flag, not a name: {"estop": true}."""
    return {"type": "command", name: True}


def video_state(paused: bool) -> dict[str, Any]:
    """Pause/resume the inbound video encoder on the robot (power saving). The robot
    defaults to flowing, so only send this when you want it paused."""
    return {"type": "video", "state": "pause" if paused else "resume"}


def video_bitrate(kbps: int) -> dict[str, Any]:
    """Target encoder bitrate. Intercepted by the robot's WebRTC bridge — it never reaches
    the motion daemon. The robot applies its own thermal/load ceiling on top."""
    bitrate = int(kbps)
    if bitrate <= 0:
        raise ValueError("video bitrate must be a positive number of kbps")
    return {"type": "video", "bitrate": bitrate}


def video_quality(quality: str) -> dict[str, Any]:
    """Named quality preset ("low" | "normal")."""
    if quality not in ("low", "normal"):
        raise ValueError(f"video quality must be 'low' or 'normal', not {quality!r}")
    return {"type": "video", "quality": quality}


def link(mode: str) -> dict[str, Any]:
    """Tell the robot which network path we resolved to. This SELECTS ITS WATCHDOG PROFILE
    (LAN 150/500 ms vs WAN 300/1000 ms), so reporting "lan" on a WAN link gives you a
    tighter dead-man window than your latency can hold. RemoteTeleop derives it from the
    selected ICE candidate pair; only override if you know better."""
    if mode not in ("lan", "wan"):
        raise ValueError(f"link mode must be 'lan' or 'wan', not {mode!r}")
    return {"type": "link", "mode": mode}


def frame(camera: str, request_id: str, want: list[int] | None = None) -> dict[str, Any]:
    """Ask for one full-resolution camera still (the robot's newest raw JPEG for `camera`), served as
    chunked `frame` replies keyed by request_id; `want` re-requests only the chunk indices missed."""
    out: dict[str, Any] = {"type": "frame", "camera": camera, "request_id": request_id}
    if want is not None:
        out["want"] = [int(i) for i in want]
    return out


# The spec's bounds (schema/session/record.json); the robot revalidates them.
RECORD_MAX_TAGS = 8
RECORD_TAG_MAX_CHARS = 64
RECORD_NOTES_MAX_CHARS = 2000


def record(action: RecordVerb, task: str = "", **extra: Any) -> dict[str, Any]:
    """Dataset recording verbs. Every verb draws exactly one `record_status` reply, so a
    client can await each one. Order is session_start -> episode_start -> episode_stop
    (or episode_discard) -> ... -> session_end. Raises ValueError for tags or notes the
    robot would refuse."""
    tags = extra.get("tags")
    if tags is not None:
        if len(tags) > RECORD_MAX_TAGS:
            raise ValueError(f"at most {RECORD_MAX_TAGS} record tags")
        if any(not isinstance(t, str) or not 1 <= len(t) <= RECORD_TAG_MAX_CHARS for t in tags):
            raise ValueError(f"each record tag must be 1-{RECORD_TAG_MAX_CHARS} characters")
    notes = extra.get("notes")
    if notes is not None and len(notes) > RECORD_NOTES_MAX_CHARS:
        raise ValueError(f"record notes are at most {RECORD_NOTES_MAX_CHARS} characters")
    if action in ("episode_keep", "episode_reject") and not extra.get("episode_id"):
        raise ValueError(f"record {action!r} needs an episode_id")
    frame: dict[str, Any] = {"type": "record", "action": action}
    if task:
        frame["task"] = task
    frame.update(extra)
    return frame


def policy_stream(action: str, **extra: Any) -> dict[str, Any]:
    """Drive the robot's policy streamer (start/stop/status)."""
    if action not in ("start", "stop", "status"):
        raise ValueError(f"policy_stream action must be start, stop or status, not {action!r}")
    dest = extra.get("dest")
    if dest is not None and dest not in ("laptop", "cloud"):
        raise ValueError(f"policy_stream dest must be 'laptop' or 'cloud', not {dest!r}")
    frame: dict[str, Any] = {"type": "policy_stream", "action": action}
    frame.update(extra)
    return frame


# The spec's bound on a waypoint name (schema/session/navigation.json).
NAVIGATION_NAME_MAX_CHARS = 100


def navigation(
    action: NavigationAction,
    request_id: str,
    *,
    name: str | None = None,
    goal_id: str | None = None,
    new_name: str | None = None,
    x: float | None = None,
    y: float | None = None,
    yaw: float | None = None,
    map_sha256: str | None = None,
    expected_saved_at_unix: float | None = None,
) -> dict[str, Any]:
    """One navigation request. `request_id` must be a UUID -- the gateway drops a request
    whose id is not one, and remembers the reply so a retry of the same id replays it instead
    of re-running the action.

    `x`, `y` and `yaw` are metres and radians in the saved map's frame; `map_sha256` is the
    fingerprint of the map they were placed on (the robot refuses a pose placed on a map that
    is no longer active). `expected_saved_at_unix` makes an edit conditional on the waypoint
    being unchanged since the caller last saw it."""
    for label, value in (("name", name), ("new_name", new_name)):
        if value is not None and not 1 <= len(value) <= NAVIGATION_NAME_MAX_CHARS:
            raise ValueError(
                f"navigation {label} must be 1-{NAVIGATION_NAME_MAX_CHARS} characters"
            )
    frame: dict[str, Any] = {
        "type": "navigation",
        "request_id": request_id,
        "action": action,
    }
    if name is not None:
        frame["name"] = name
    if goal_id is not None:
        frame["goal_id"] = goal_id
    if new_name is not None:
        frame["new_name"] = new_name
    if x is not None:
        frame["x"] = float(x)
    if y is not None:
        frame["y"] = float(y)
    if yaw is not None:
        frame["yaw"] = float(yaw)
    if map_sha256 is not None:
        frame["map_sha256"] = map_sha256
    if expected_saved_at_unix is not None:
        frame["expected_saved_at_unix"] = float(expected_saved_at_unix)
    return frame


def sensor_stream(
    action: SensorStreamAction,
    request_id: str,
    *,
    lidar_hz: float | None = None,
    imu_hz: float | None = None,
    lidar_max_points: int | None = None,
    pose_hz: float | None = None,
) -> dict[str, Any]:
    """Configure or query the opt-in LiDAR/IMU/map-pose streams. Omitted settings keep their
    current robot-side value; a rate of zero disables that feed. `pose_hz` needs the
    `navigation_map` capability."""
    frame: dict[str, Any] = {
        "type": "sensor_stream",
        "request_id": request_id,
        "action": action,
    }
    if lidar_hz is not None:
        frame["lidar_hz"] = lidar_hz
    if imu_hz is not None:
        frame["imu_hz"] = imu_hz
    if lidar_max_points is not None:
        frame["lidar_max_points"] = lidar_max_points
    if pose_hz is not None:
        frame["pose_hz"] = pose_hz
    return frame


def play_sound(
    request_id: str, url: str, *, sound_id: str = "", gain: float = 1.0
) -> dict[str, Any]:
    """Play one sound-library clip on the robot speaker (capability `play_sound`). `url` is
    the backend's short-lived presigned link (GET /sounds/{id}/url); the robot downloads and
    plays it. `gain` is 0 to 1; the robot clamps it either way. Raises ValueError for a
    link the robot would refuse or a gain outside 0-1."""
    if not url.startswith("https://"):
        raise ValueError("play_sound needs an https:// link (the backend's presigned clip URL)")
    if not 0.0 <= gain <= 1.0:  # also false for NaN
        raise ValueError(f"play_sound gain must be between 0 and 1, not {gain!r}")
    return {
        "type": "play_sound",
        "request_id": request_id,
        "url": url,
        "sound_id": sound_id,
        "gain": gain,
    }


def call(
    state: str | None = None, mic_muted: bool | None = None, clip: bool = False
) -> dict[str, Any]:
    """Two-way audio call control. Intercepted by the robot's bridge like `video`. Needs a
    `state` or `mic_muted`: `clip` alone is not a call frame."""
    if state is not None and state not in ("join", "leave"):
        raise ValueError(f"call state must be 'join' or 'leave', not {state!r}")
    if state is None and mic_muted is None:
        raise ValueError("a call frame needs a state or mic_muted")
    frame: dict[str, Any] = {"type": "call"}
    if state is not None:
        frame["state"] = state
    if mic_muted is not None:
        frame["mic_muted"] = mic_muted
    if clip:
        frame["clip"] = True
    return frame


def encode(frame: dict[str, Any]) -> str:
    """Serialize one outbound frame. Compact separators because the control channel is
    per-message and we send it at 20 Hz."""
    return json.dumps(frame, separators=(",", ":"))


# --- inbound parsing -----------------------------------------------------------------------

Inbound = (
    RobotInfo
    | Telemetry
    | Alert
    | CameraLayout
    | DaemonStatus
    | ActionStatus
    | RecordState
    | PolicyStreamStatus
    | NavigationStatus
    | SensorStreamStatus
    | SoundStatus
    | LidarScan
    | ImuSample
    | MapPose
    | Perception
    | RobotError
)


def decode(raw: str | bytes) -> tuple[str, Inbound | None, dict[str, Any]]:
    """Parse one inbound datachannel message.

    Returns (kind, parsed, raw_dict). `parsed` is None for a frame kind this SDK version
    doesn't model — the raw dict is still handed back so a caller can act on a newer robot's
    vocabulary without waiting for an SDK release. Unparseable JSON yields ("", None, {}):
    the channel is unreliable and lossy by design, so garbage is dropped, never raised.
    """
    try:
        obj = json.loads(raw)
    except (ValueError, TypeError):
        return "", None, {}
    if not isinstance(obj, dict):
        return "", None, {}
    kind = obj.get("type")
    if not isinstance(kind, str):
        return "", None, obj

    parsed: Inbound | None
    if kind == "ack":
        parsed = RobotInfo.from_wire(obj)
    elif kind == "telemetry":
        parsed = Telemetry.from_wire(obj)
    elif kind == "alert":
        parsed = Alert.from_wire(obj)
    elif kind == "camera_layout":
        parsed = CameraLayout.from_wire(obj)
    elif kind == "daemon_status":
        parsed = DaemonStatus.from_wire(obj)
    elif kind == "action_status":
        parsed = ActionStatus.from_wire(obj)
    elif kind == "record_status":
        parsed = RecordState.from_wire(obj)
    elif kind == "policy_stream_status":
        parsed = PolicyStreamStatus.from_wire(obj)
    elif kind == "navigation_status":
        parsed = NavigationStatus.from_wire(obj)
    elif kind == "sensor_stream_status":
        parsed = SensorStreamStatus.from_wire(obj)
    elif kind == "sound_status":
        parsed = SoundStatus.from_wire(obj)
    elif kind == "lidar_scan":
        parsed = LidarScan.from_wire(obj)
    elif kind == "imu":
        parsed = ImuSample.from_wire(obj)
    elif kind == "map_pose":
        parsed = MapPose.from_wire(obj)
    elif kind == "perception":
        parsed = Perception.from_wire(obj)
    elif kind == "error":
        parsed = RobotError.from_wire(obj)
    else:
        parsed = None
    return kind, parsed, obj


__all__ = [
    "DESTRUCTIVE_NAVIGATION_ACTIONS",
    "DESTRUCTIVE_RECORD_VERBS",
    "INBOUND_KINDS",
    "MOVING_NAVIGATION_ACTIONS",
    "NAVIGATION_NAME_MAX_CHARS",
    "OUTBOUND_KINDS",
    "POSE_FRAME",
    "RECORD_MAX_TAGS",
    "RECORD_NOTES_MAX_CHARS",
    "RECORD_TAG_MAX_CHARS",
    "Action",
    "CommandName",
    "Inbound",
    "Jog",
    "NavigationAction",
    "RecordOutcome",
    "RecordVerb",
    "SensorStreamAction",
    "call",
    "command",
    "control_action",
    "control_jog",
    "control_leader",
    "control_pose",
    "control_reset",
    "decode",
    "encode",
    "frame",
    "link",
    "navigation",
    "play_sound",
    "policy_stream",
    "record",
    "sensor_stream",
    "video_bitrate",
    "video_quality",
    "video_state",
]
