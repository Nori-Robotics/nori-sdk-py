"""Wire types: the robot -> operator half of nori-protocol, as dataclasses.

Every class here is a pure, dependency-free parser for one inbound frame kind. They are
deliberately TOLERANT: a field the robot omits becomes None/default rather than an error,
because the fleet runs mixed firmware and a newer robot may add keys this SDK has never
heard of. The rule, in both SDKs, is "ignore what you don't understand" — never raise on an
unknown or missing field, only on structurally invalid JSON.

These mirror the TypeScript interfaces in @nori/sdk (src/teleop.ts). Where the wire uses
snake_case the dataclass field keeps snake_case; the TS side camel-cases at its boundary and
that difference is cosmetic, not protocol.

REACHING FIELDS THIS SDK DOES NOT MODEL. Three classes carry a `raw` dict — Perception,
PolicyStreamStatus and RobotError — and the others do not. That is a rule, not an oversight:
`raw` is for frames whose shape is robot-defined and still evolving, where a caller is
expected to read something this version has never heard of. For the rest, the escape hatch is
`protocol.decode()`, which always returns the untouched dict as its third element.

The gap worth knowing: `RemoteTeleop.on()` and `.stream()` hand you the PARSED object, so a
field this SDK does not model is not reachable through the session API. If a robot starts
sending a telemetry key you need before this SDK models it, read it off the channel with
`protocol.decode()` rather than waiting for a release.

A "parses to None" return is never a parse failure to paper over — it is a decision the spec
requires. DaemonStatus.from_wire and CameraLayout.from_wire both use it to mean DROP THIS
FRAME AND KEEP WHAT YOU HAD, because in both cases adopting the malformed frame would
manufacture a state the robot never reported.
"""

from __future__ import annotations

import math
import struct
import zlib
from dataclasses import dataclass, field
from typing import Any, Literal

from .version import NORI_PROTOCOL_VERSION

# The daemon's externally visible safety states. Kept as a plain str (not an enum) on the
# dataclasses so a newer robot's unknown value renders instead of crashing.
#   "ok"        — normal
#   "safe_hold" — motion refused, no latch: the robot is protecting itself (thermal hold, or
#                 control-frame silence past the watchdog stop threshold). Self-clears.
#   "latched"   — E-STOP latched. Motion blocked until command("reset_latch").
SafetyState = Literal["ok", "safe_hold", "latched"]

ArmSide = Literal["left", "right"]
# The wire value for task-space control stays "cylindrical" for compatibility; UIs display
# it as "cartesian" on robots that advertise descriptor.jog_scale.task (verbs x/y/z/pitch/
# yaw, with "shoulder_pan" as the deprecated alias of "yaw"). Only the label changed.
ControlMode = Literal["cylindrical", "joint"]
LinkMode = Literal["lan", "wan"]

# The `action_status` states that end an action. "accepted" and "active" are explicitly NOT
# here: they are progress reports. See ActionStatus.done.
TERMINAL_ACTION_STATES = frozenset({"done", "blocked", "clamped", "timeout"})


def _f(obj: dict[str, Any], key: str) -> float | None:
    v = obj.get(key)
    return float(v) if isinstance(v, (int, float)) and not isinstance(v, bool) else None


def _s(obj: dict[str, Any], key: str) -> str | None:
    v = obj.get(key)
    return v if isinstance(v, str) else None


def _i(obj: dict[str, Any], key: str, default: int = 0) -> int:
    v = obj.get(key)
    return v if isinstance(v, int) and not isinstance(v, bool) else default


def _fd(obj: dict[str, Any], key: str, default: float = 0.0) -> float:
    v = _f(obj, key)
    return default if v is None else v


def _int_or_none(obj: dict[str, Any], key: str) -> int | None:
    v = obj.get(key)
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _int_map(obj: dict[str, Any], key: str) -> dict[str, int]:
    v = obj.get(key)
    if not isinstance(v, dict):
        return {}
    return {k: n for k, n in v.items()
            if isinstance(k, str) and isinstance(n, int) and not isinstance(n, bool)}


def _ob(obj: dict[str, Any], key: str) -> bool | None:
    v = obj.get(key)
    return v if isinstance(v, bool) else None


def _oi(obj: dict[str, Any], key: str) -> int | None:
    v = obj.get(key)
    return v if isinstance(v, int) and not isinstance(v, bool) else None


def _opt_nums(
    obj: dict[str, Any], key: str, length: int | None = None
) -> tuple[float | None, ...]:
    """A ROS numeric array as floats, with every non-finite reading as None.

    JSON has no NaN/Infinity, but Python's json.loads accepts both, and a ROS scan uses them
    for "no reading". None is therefore a MEASUREMENT GAP, never a distance -- collapsing it
    to 0.0 would invent an obstacle at the sensor origin. When `length` is given the result is
    padded/truncated to it, so a fixed-size covariance is always indexable."""
    raw = obj.get(key)
    items = raw if isinstance(raw, list) else []
    out: list[float | None] = []
    for item in items:
        if isinstance(item, (int, float)) and not isinstance(item, bool):
            value = float(item)
            out.append(value if math.isfinite(value) else None)
        else:
            out.append(None)
    if length is not None:
        out = out[:length] + [None] * max(0, length - len(out))
    return tuple(out)


def _num_map(obj: dict[str, Any], key: str) -> dict[str, float]:
    v = obj.get(key)
    if not isinstance(v, dict):
        return {}
    return {
        k: float(x)
        for k, x in v.items()
        if isinstance(x, (int, float)) and not isinstance(x, bool)
    }


# --- handshake ---------------------------------------------------------------------------


@dataclass(frozen=True)
class WatchdogProfile:
    """How long the robot tolerates control-frame silence. The robot picks the profile from
    the link mode we report (LAN 150/500 ms vs WAN 300/1000 ms) — see RemoteTeleop.send_link.
    A client streaming jog must resend inside t_warn_ms or the robot ramps to a stop."""

    t_warn_ms: float
    t_stop_ms: float

    @classmethod
    def from_wire(cls, obj: Any) -> WatchdogProfile | None:
        if not isinstance(obj, dict):
            return None
        warn, stop = _f(obj, "t_warn_ms"), _f(obj, "t_stop_ms")
        if warn is None or stop is None:
            return None
        return cls(t_warn_ms=warn, t_stop_ms=stop)


@dataclass(frozen=True)
class JogScale:
    """The multiplier from a normalized jog rate to real motion, per namespace.

    NOMINAL COMMANDED scale, not achieved velocity. Three things routinely make the real rate
    lower and a caller must expect all three: the watchdog's `warn` state scales all motion to
    ZERO until control frames resume (watch `telemetry.watchdog`), an acceleration limit means
    a short jog never reaches the rate, and stacks running MoveIt Servo scale it down near
    singularities and collisions.

    UNITS ARE PER NAMESPACE, each matching the thing it addresses so you can verify what you
    got against telemetry:

        joints  norm_mode units/s  — matches telemetry `state` and descriptor `ranges`
        lift    mm/s               — matches the mm of `<side>_lift.pos` targets
        task    m/s (x, y, z), rad/s (pitch, yaw). "yaw" is the canonical angular-z verb;
                "shoulder_pan" is its DEPRECATED alias and may appear alongside it.
                L2 descriptors never carry `task` at all.
        base    m/s (linear), rad/s (angular)

    Joints are deliberately NOT rad/s: telemetry reports normalized positions, so a rad/s rate
    could not be checked against anything you can see. Expect per-joint values to differ even
    where the robot uses one internal constant — the normalized-to-physical scale is per joint.

    An empty mapping means the robot advertised that namespace but named no keys; a MISSING
    key means unknown. Neither ever means zero."""

    joints: dict[str, float] = field(default_factory=dict)
    task: dict[str, float] = field(default_factory=dict)
    base: dict[str, float] = field(default_factory=dict)
    lift: float | None = None

    @classmethod
    def from_wire(cls, obj: Any) -> JogScale | None:
        if not isinstance(obj, dict):
            return None

        def rates(key: str) -> dict[str, float]:
            v = obj.get(key)
            if not isinstance(v, dict):
                return {}
            # A non-positive rate is invalid per the schema: "cannot be jogged" is expressed
            # by omitting the key, so a 0 here is a broken robot, not a slow one. Dropping it
            # keeps "missing means unknown" true rather than handing back a zero that would
            # silently scale every command to nothing.
            return {
                k: float(x)
                for k, x in v.items()
                if isinstance(x, (int, float)) and not isinstance(x, bool) and x > 0
            }

        lift = obj.get("lift")
        return cls(
            joints=rates("joints"),
            task=rates("task"),
            base=rates("base"),
            lift=(
                float(lift)
                if isinstance(lift, (int, float)) and not isinstance(lift, bool) and lift > 0
                else None
            ),
        )


@dataclass(frozen=True)
class RobotDescriptor:
    """What the robot physically is, straight from the robot. This is what makes the SDK
    model-agnostic: never hard-code a joint list, read it from here.

    `ranges` is the authoritative [min, max] per "<name>.pos" key. Values outside it are
    CLAMPED robot-side (never rejected), so use it to scale your own inputs rather than to
    pre-validate."""

    buses: list[str] = field(default_factory=list)
    joints: list[str] = field(default_factory=list)  # every drivable "<motor>.pos" key
    base: list[str] = field(default_factory=list)  # base DOFs ("x.vel", "theta.vel")
    aux: list[str] = field(default_factory=list)  # extra actuators (e.g. "left_lift")
    cameras: list[str] = field(default_factory=list)  # roles; match the CameraLayout tiles
    ranges: dict[str, tuple[float, float]] = field(default_factory=dict)

    # The same bounds as `ranges`, in SI units (radians for revolute, metres for prismatic).
    # Empty when the robot does not publish them -- the L-series fleet never will. These are
    # the robot's own CALIBRATED bounds, not nominal URDF limits, which is what makes a
    # normalized->radian conversion exact rather than approximate. See motion.to_si().
    #
    # Only keys whose `ranges` entry is NORMALIZED appear here. The A-series lift is absent on
    # purpose: ranges["lift.pos"] is already millimetres, so an entry would mean converting a
    # value that is already physical.
    ranges_si: dict[str, tuple[float, float]] = field(default_factory=dict)

    # How a normalized jog rate converts to real motion on THIS robot. None means the robot
    # did not advertise it — the L2 fleet is frozen and never will, so None is the common
    # case. See motion.jog_rate()/normalized_for(). NOT achieved velocity: the watchdog's
    # warn state scales motion to zero, acceleration limits mean short jogs never reach the
    # rate, and Servo scales near singularities.
    jog_scale: JogScale | None = None

    @classmethod
    def from_wire(cls, obj: Any) -> RobotDescriptor | None:
        if not isinstance(obj, dict):
            return None

        def strs(key: str) -> list[str]:
            v = obj.get(key)
            return [x for x in v if isinstance(x, str)] if isinstance(v, list) else []

        def spans(key: str) -> dict[str, tuple[float, float]]:
            out: dict[str, tuple[float, float]] = {}
            raw = obj.get(key)
            if not isinstance(raw, dict):
                return out
            for k, pair in raw.items():
                if isinstance(pair, (list, tuple)) and len(pair) == 2:
                    lo, hi = pair
                    if isinstance(lo, (int, float)) and isinstance(hi, (int, float)):
                        # NOT sorted: an inverted span means the calibration reverses that
                        # axis, and normalizing the order away would flip the joint.
                        out[k] = (float(lo), float(hi))
            return out

        ranges = spans("ranges")
        return cls(
            buses=strs("buses"),
            joints=strs("joints"),
            base=strs("base"),
            aux=strs("aux"),
            cameras=strs("cameras"),
            ranges=ranges,
            ranges_si=spans("ranges_si"),
            jog_scale=JogScale.from_wire(obj.get("jog_scale")),
        )


@dataclass(frozen=True)
class RobotInfo:
    """The parsed `ack` handshake.

    accepted=False means the robot refused the session (`error` says why) — the connection
    stays up but control frames are ignored. version_mismatch is advisory only."""

    accepted: bool = True
    protocol_version: int | None = None
    norm_mode: str | None = None  # "range_m100_100" | "degrees" — units of all .pos values
    watchdog_profile: WatchdogProfile | None = None
    descriptor: RobotDescriptor | None = None
    initial_state: dict[str, float] = field(default_factory=dict)
    error: str | None = None
    version_mismatch: bool = False

    # ADVISORY ONLY: a label for logs, dataset provenance and bug reports ("L2", "A3"). Never
    # branch behaviour on it — branch on `descriptor` and `capabilities`, so a model this SDK
    # has never heard of works against an unmodified client. Absent on older robots.
    model: str | None = None

    # None means the robot did not tell us — NOT "supports nothing". The distinction is load-
    # bearing: an empty list is a robot explicitly declaring no optional verbs, while None is
    # a robot predating the field, which must be probed or assumed legacy. Collapsing the two
    # would make every legacy robot look like it supports nothing at all.
    capabilities: list[str] | None = None

    @classmethod
    def from_wire(
        cls, obj: dict[str, Any], sdk_protocol_version: int = NORI_PROTOCOL_VERSION
    ) -> RobotInfo:
        # Tolerant of old robots that send a bare {"type":"ack"}: an absent `accepted`
        # counts as accepted, everything else is optional.
        pv = obj.get("protocol_version")
        protocol_version = int(pv) if isinstance(pv, int) and not isinstance(pv, bool) else None
        raw_caps = obj.get("capabilities")
        capabilities = (
            [c for c in raw_caps if isinstance(c, str)] if isinstance(raw_caps, list) else None
        )
        return cls(
            accepted=obj.get("accepted") is not False,
            protocol_version=protocol_version,
            norm_mode=_s(obj, "norm_mode"),
            watchdog_profile=WatchdogProfile.from_wire(obj.get("watchdog_profile")),
            descriptor=RobotDescriptor.from_wire(obj.get("descriptor")),
            initial_state=_num_map(obj, "initial_state"),
            error=_s(obj, "error"),
            version_mismatch=(
                protocol_version is not None and protocol_version != sdk_protocol_version
            ),
            model=_s(obj, "model"),
            capabilities=capabilities,
        )

    def supports(self, capability: str) -> bool | None:
        """Does this robot honour an optional verb? True / False / None for "it didn't say".

        Three-valued on purpose. A robot predating the capabilities field reports None, and a
        caller must decide whether to probe or assume legacy — folding that into False would
        silently disable working features on every older robot in the fleet. An unrecognised
        capability name is not an error; treat it as one this SDK does not model.

        Known values: task_jog, pose_targets, leader_action_deg, lift_targets, record,
        policy_stream, call, perception. The list is a UNION built along the path — a daemon
        lists what it honours
        and a bridge appends what it adds on top — so never infer WHICH component provides a
        capability from the fact that it is present."""
        if self.capabilities is None:
            return None
        return capability in self.capabilities


# --- periodic state ----------------------------------------------------------------------


@dataclass(frozen=True)
class Telemetry:
    """One `telemetry` frame (~15 Hz). `state` is the lerobot-native dict: every
    "<motor>.pos" plus base "x.vel"/"theta.vel".

    The robot sends the `status` block at a lower rate than the frame itself, so a frame
    without it leaves the previous safety reading standing — RemoteTeleop merges that for
    you and hands out the merged view; this dataclass is the raw frame."""

    ts_ns: int = 0
    state: dict[str, float] = field(default_factory=dict)
    safety: str | None = None
    watchdog: str | None = None
    latch_reason: str | None = None
    motor_faults: dict[str, str] = field(default_factory=dict)
    servo_temps: dict[str, float] = field(default_factory=dict)
    # Raw Present_Current per motor, from the servo driver via the gateway (~10 Hz). A servo
    # straining against something that is not a joint limit shows here and nowhere else.
    currents: dict[str, float] = field(default_factory=dict)
    loop_hz: float | None = None
    pi_temp_c: float | None = None
    # Joints the robot parked at a calibrated endpoint with high effort and no motion (the
    # gateway's limit-stall detector). Per frame: absent on the wire means none this frame.
    stalled: list[str] = field(default_factory=list)
    # Battery state of charge, 0-100; None when the robot has no reading (or sends null).
    battery_percent: float | None = None
    # Cumulative motor-bus error count since the daemon started.
    errors: int | None = None
    # The robot's view of the control link: rx_gap_max_ms (worst gap between control
    # frames), and on A3 seq_seen / seq_missed. {} when not sent.
    link_stats: dict[str, int] = field(default_factory=dict)
    # Raspberry Pi throttling bit field (vcgencmd get_throttled); None when not sent.
    throttle_flags: int | None = None
    robot_mic_live: bool | None = None
    robot_local_mic_muted: bool | None = None
    # The whole frame as received, for fields newer than this SDK.
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> Telemetry:
        status = obj.get("status") if isinstance(obj.get("status"), dict) else {}
        faults = status.get("motor_faults") if isinstance(status, dict) else None
        temp = _f(obj, "pi_temp_c")
        ts = obj.get("ts_ns")
        return cls(
            ts_ns=int(ts) if isinstance(ts, int) and not isinstance(ts, bool) else 0,
            state=_num_map(obj, "state"),
            safety=_s(status, "safety") if isinstance(status, dict) else None,
            watchdog=_s(status, "watchdog") if isinstance(status, dict) else None,
            latch_reason=_s(status, "latch_reason") if isinstance(status, dict) else None,
            motor_faults=(
                {k: str(v) for k, v in faults.items()} if isinstance(faults, dict) else {}
            ),
            servo_temps=_num_map(obj, "servo_temps"),
            currents=_num_map(obj, "currents"),
            loop_hz=_f(obj, "loop_hz"),
            # A 0 reading means "no sensor", not "freezing" — drop it like the TS SDK does.
            pi_temp_c=temp if temp and temp > 0 else None,
            stalled=[x for x in (obj.get("stalled") or []) if isinstance(x, str)]
            if isinstance(obj.get("stalled"), list) else [],
            battery_percent=_f(obj, "battery_percent"),
            errors=_int_or_none(obj, "errors"),
            link_stats=_int_map(obj, "link_stats"),
            throttle_flags=_int_or_none(obj, "throttle_flags"),
            robot_mic_live=_ob(obj, "robot_mic_live"),
            robot_local_mic_muted=_ob(obj, "robot_local_mic_muted"),
            raw=dict(obj),
        )


@dataclass(frozen=True)
class Alert:
    """One operator `alert` frame: a named condition (`code`) that is `active` or cleared.
    State, not a toast: the robot emits it on transition. RemoteTeleop keeps the latest per
    code in `alerts`. The one a script steers by is `task_jog_limit`: active with the message
    naming the arm when a Cartesian jog has no IK solution at the held orientation (the arm
    stops short with every joint inside its range and no servo straining), cleared when the
    jog solves again."""

    code: str = ""
    severity: str = "info"
    active: bool = False
    message: str = ""
    latched: bool | None = None
    joint: str | None = None
    ts_ns: int = 0
    # Thermal alerts: the hottest servo's temperature, in degrees C.
    hottest_c: float | None = None

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> Alert | None:
        code = obj.get("code")
        if not isinstance(code, str) or not code:
            return None
        ts = obj.get("ts_ns")
        return cls(
            code=code,
            severity=str(obj.get("severity") or "info"),
            active=bool(obj.get("active")),
            message=str(obj.get("message") or ""),
            latched=obj.get("latched") if isinstance(obj.get("latched"), bool) else None,
            joint=_s(obj, "joint"),
            ts_ns=int(ts) if isinstance(ts, int) and not isinstance(ts, bool) else 0,
            hottest_c=_f(obj, "hottest_c"),
        )


@dataclass(frozen=True)
class CameraLayout:
    """The composite video tiling. One H.264 track carries every camera as tiles of a grid;
    this says how to slice it. Sent repeatedly on connect because the control channel is
    unreliable — treat repeats as idempotent.

    Single-camera robots send NO layout at all; absence means "the whole frame is the one
    camera"."""

    cols: int
    rows: int
    tiles: list[str] = field(default_factory=list)

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> CameraLayout | None:
        """None means REJECT this frame and keep whatever layout you already had.

        A layout with no tiles is invalid per the schema, and adopting one would blank the
        grid for the rest of the session — the robot repeats the layout several times on
        open, so a single malformed repeat must not be able to poison a good one. Note this
        is the opposite of an ABSENT layout, which is how a single-camera robot says "the
        whole frame is the one camera"."""
        cols, rows = obj.get("cols"), obj.get("rows")
        if not isinstance(cols, int) or not isinstance(rows, int) or cols < 1 or rows < 1:
            return None
        raw_tiles = obj.get("tiles")
        if not isinstance(raw_tiles, list):
            return None
        tiles = [t for t in raw_tiles if isinstance(t, str)]
        if not tiles:
            return None
        return cls(cols=cols, rows=rows, tiles=tiles)

    def rect(self, role: str) -> tuple[float, float, float, float] | None:
        """Normalized (x, y, w, h) of one camera's tile within the composite frame, or None
        if this robot has no such role. Multiply by the decoded frame size to crop."""
        if role not in self.tiles:
            return None
        i = self.tiles.index(role)
        w, h = 1.0 / self.cols, 1.0 / self.rows
        return ((i % self.cols) * w, (i // self.cols) * h, w, h)


@dataclass(frozen=True)
class DaemonStatus:
    """Robot-side motion health, as distinct from transport health. "offline" with reason
    "unauthorized" means the motion stack refused this gateway authority; "unreachable"
    means motion is disabled or the daemon is down. Control frames are dropped while
    offline — check this before blaming your jog values."""

    state: str  # "online" | "offline"
    reason: str | None = None
    detail: str | None = None
    robot_local_mic_muted: bool | None = None
    # Whether the arm buses are armed (arbiter ownership held by the keeper).
    # THE TRUTHFUL ARMED STATE ARRIVES HERE, never from the set_armed() call:
    # arming is fire-and-forget and takes tens of seconds on an A3, so a client
    # that treats its own request as the state is wrong for that whole window.
    # None means this robot does not report arming at all — which is not the
    # same as disarmed, and must not be rendered as such.
    #
    # Note the gateway sets this False during a physical fault even while
    # ownership is held, because torque is gone with the components: "armed"
    # would be a lie. Believe the flag, not the request.
    armed: bool | None = None
    # A3: an operator asked to arm and has not since disarmed. True with armed False means
    # arming is in progress or blocked; see activation / activation_detail.
    arm_requested: bool | None = None
    # A3: the motion stack's activation state ("arming", "active", "disarming",
    # "inactive"; open set) and, when not active, why -- in operator words.
    activation: str | None = None
    activation_detail: str | None = None
    # A3: "hardware" during a hardware E-STOP or a dropped component (armed is then False:
    # release, then arm), with the operator-readable reason.
    estop: str | None = None
    estop_detail: str | None = None

    @property
    def online(self) -> bool:
        return self.state == "online"

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> DaemonStatus | None:
        """None means DROP THIS FRAME and keep the health you already had.

        A frame with a missing or empty `state` used to be coerced to "offline", which
        invents an outage: the bridge rebroadcasts while offline, so one malformed repeat
        would flip a healthy robot to offline in every UI and log watching this. The spec
        makes the drop mandatory. Callers must handle None — that is the whole point of the
        signal, and the reason this returns an optional at all."""
        state = _s(obj, "state")
        if not state:
            return None
        mic = obj.get("robot_local_mic_muted")
        armed = obj.get("armed")
        return cls(
            state=state,
            reason=_s(obj, "reason"),
            detail=_s(obj, "detail"),
            robot_local_mic_muted=mic if isinstance(mic, bool) else None,
            armed=armed if isinstance(armed, bool) else None,
            arm_requested=_ob(obj, "arm_requested"),
            activation=_s(obj, "activation"),
            activation_detail=_s(obj, "activation_detail"),
            estop=_s(obj, "estop"),
            estop_detail=_s(obj, "estop_detail"),
        )


# --- request/response ---------------------------------------------------------------------


@dataclass(frozen=True)
class ActionStatus:
    """Reply to an absolute-pose `action` that carried an action_id.

    The lifecycle is accepted -> active -> done | blocked | clamped | timeout. Only those
    last four are TERMINAL: "accepted" means the robot received and validated the target, not
    that anything moved, and "active" means it is still moving. Treating "accepted" as the
    end is how a client returns success before the motion has happened and never sees the
    real verdict — which is exactly what this SDK used to do.

      done     settled within tolerance
      clamped  the target saturated a range or soft limit; the robot moved somewhere else
      blocked  refused — `reason` names it, e.g. "stall:<joint>", "estop:button". A stall is
               soft: torque drops on that one joint and clears when you jog off the obstruction
      timeout  no terminal state within the robot's own per-action deadline
    """

    action_id: str
    state: str
    reason: str | None = None
    ts_ns: int = 0

    @property
    def done(self) -> bool:
        """True once the robot has finished with this action, however it ended.

        An unrecognised state counts as NOT done, deliberately: a caller then falls through
        to its own timeout instead of being told a move completed that this SDK cannot
        actually interpret."""
        return self.state in TERMINAL_ACTION_STATES

    @property
    def succeeded(self) -> bool:
        """Terminal AND the robot reached the target. `clamped` is a completed move to a
        DIFFERENT pose than you asked for, so it is done but not successful."""
        return self.state == "done"

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> ActionStatus:
        ts = obj.get("ts_ns")
        return cls(
            action_id=_s(obj, "action_id") or "",
            state=_s(obj, "state") or "",
            reason=_s(obj, "reason"),
            ts_ns=int(ts) if isinstance(ts, int) and not isinstance(ts, bool) else 0,
        )


# `error` codes that are NOT failures: the robot telling you a previous fault has cleared.
# Surprising enough to be worth a constant -- an "error" frame saying arm_recovered arriving
# as a red banner is a bug that ships easily.
RECOVERY_ERROR_CODES = frozenset(
    {"obstruction_cleared", "arm_recovered", "motor_recovered"}
)


@dataclass(frozen=True)
class RobotError:
    """An `error` frame. `fatal=True` ends the session; everything else is a notice.

    `code` is an OPEN set — newer robots add codes freely, so never switch exhaustively on it
    and never gate display on recognising it. Show `msg`, which is written for an operator.

    Not every error is a failure. `obstruction` is a soft stall: torque drops on one joint and
    clears when you jog away from whatever it hit. And three codes are recoveries — see
    RECOVERY_ERROR_CODES — so a client that renders every `error` frame as a fault will show a
    red banner for the news that the fault went away."""

    code: str = ""
    msg: str = ""
    fatal: bool = False
    raw: dict[str, Any] = field(default_factory=dict)

    @property
    def recovered(self) -> bool:
        """This frame reports a fault CLEARING, not a new one."""
        return self.code in RECOVERY_ERROR_CODES

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> RobotError:
        return cls(
            code=_s(obj, "code") or "",
            msg=_s(obj, "msg") or "",
            # Absent means false, per the schema default.
            fatal=obj.get("fatal") is True,
            raw=dict(obj),
        )


@dataclass(frozen=True)
class RawFrame:
    """One full-resolution camera still (`RemoteTeleop.snapshot_raw_frame`). All three times are
    the ROBOT's wall clock in ns, so `served_ns - received_ns` is the frame's age with no clock
    sync and no link latency in it. `stamp_ns` is the camera message's header stamp, `received_ns`
    when the robot's gateway got it. On some cameras the header stamp lags arrival, so a client
    aligning frames must pick one clock per robot. Each is None when the robot did not report it."""

    jpeg: bytes
    camera: str
    stamp_ns: int | None = None
    received_ns: int | None = None
    served_ns: int | None = None


@dataclass(frozen=True)
class PendingReview:
    """An A3 take held for an explicit Keep or Reject (`RecordState.pending_reviews`).
    `decision` is set when a decision was started and interrupted: retry it as-is."""

    episode_id: str
    task: str
    decision: str | None = None


@dataclass(frozen=True)
class RecordState:
    """Reply to every `record` verb.

    `episode` is the robot's DISPLAY id ("episode-0001"). `episode_id` is the stable id of the
    started / stopped / resolved episode on A3, which the review verbs (`episode_keep`,
    `episode_reject`) need. `request_id` is echoed by A3 gateways for a correlated request
    (`record_confirmed`); legacy replies have none."""

    ok: bool = False
    recording: bool = False
    session_open: bool = False
    episodes_kept: int = 0
    episode: str | None = None
    free_gb: float = 0.0
    error: str | None = None
    request_id: str | None = None
    episode_id: str | None = None
    # True only when the robot's review service is up; None (absent) means do not assume it.
    review_supported: bool | None = None
    # Owned active capture restored by review_status; None if none.
    active_review_episode_id: str | None = None
    pending_reviews: tuple[PendingReview, ...] = ()
    # A review-mode Stop with no payload removed the empty episode: do not offer Keep/Reject.
    episode_removed: bool = False
    # A3: echoed while a session opened with stereo capture is open, and only then.
    stereo: bool | None = None
    # L2: the session directory name. Absent on A3.
    session: str | None = None
    dropped_frames_est: dict[str, int] = field(default_factory=dict)
    queue_drops: int | None = None

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> RecordState:
        kept = obj.get("episodes_kept")
        pending = obj.get("pending_reviews")
        reviews = tuple(
            PendingReview(
                episode_id=p["episode_id"],
                task=p["task"],
                decision=p["decision"] if p.get("decision") in ("keep", "reject") else None,
            )
            for p in (pending if isinstance(pending, list) else [])
            if isinstance(p, dict) and isinstance(p.get("episode_id"), str)
            and isinstance(p.get("task"), str)
        )
        drops = obj.get("dropped_frames_est")
        queue = obj.get("queue_drops")
        return cls(
            ok=bool(obj.get("ok")),
            recording=bool(obj.get("recording")),
            session_open=bool(obj.get("session_open")),
            episodes_kept=int(kept) if isinstance(kept, int) and not isinstance(kept, bool) else 0,
            episode=_s(obj, "episode"),
            free_gb=_f(obj, "free_gb") or 0.0,
            error=_s(obj, "error"),
            request_id=_s(obj, "request_id") or None,
            episode_id=_s(obj, "episode_id") or None,
            review_supported=_ob(obj, "review_supported"),
            active_review_episode_id=_s(obj, "active_review_episode_id") or None,
            pending_reviews=reviews,
            episode_removed=obj.get("episode_removed") is True,
            stereo=_ob(obj, "stereo"),
            session=_s(obj, "session"),
            dropped_frames_est={
                k: v for k, v in (drops.items() if isinstance(drops, dict) else [])
                if isinstance(k, str) and isinstance(v, int) and not isinstance(v, bool)
            },
            queue_drops=queue if isinstance(queue, int) and not isinstance(queue, bool) else None,
        )


@dataclass(frozen=True)
class PolicyStreamStatus:
    """Reply to `policy_stream` verbs (the robot's always-on policy streamer).

    `ok` and `streaming` default to FALSE when absent, which is the opposite of this SDK's
    usual tolerance and is deliberate: a partial or malformed reply must not read as success.

    LIVENESS: there is no unsolicited death notification. The L2 streamer is a ZMQ REP socket
    — it can only answer a request — and its end-of-run result is discarded rather than
    pushed. A stream that dies mid-run (sink timeout, camera silence) is observable ONLY by
    POLLING with action "status". Do not wait for a failure frame that never arrives."""

    ok: bool = False
    streaming: bool = False
    dest: str | None = None
    fps_out: float | None = None
    frames_sent: int = 0
    dropped: int = 0
    error: str | None = None
    raw: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> PolicyStreamStatus:
        return cls(
            ok=obj.get("ok") is True,
            streaming=obj.get("streaming") is True,
            dest=_s(obj, "dest"),
            fps_out=_f(obj, "fps_out"),
            frames_sent=_i(obj, "frames_sent"),
            dropped=_i(obj, "dropped"),
            error=_s(obj, "error"),
            raw=dict(obj),
        )


@dataclass(frozen=True)
class Perception:
    """A `perception` frame: what the robot's vision stack currently believes is in front of
    it. Shape is robot-defined and evolving, so the raw dict is preserved verbatim
    alongside the fields this SDK version knows."""

    ts_ns: int = 0
    objects: list[dict[str, Any]] = field(default_factory=list)
    raw: dict[str, Any] = field(default_factory=dict)
    # Which camera / composite tile produced the detections, e.g. "front".
    source: str | None = None

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> Perception:
        objs = obj.get("objects")
        ts = obj.get("ts_ns")
        return cls(
            ts_ns=int(ts) if isinstance(ts, int) and not isinstance(ts, bool) else 0,
            objects=[o for o in objs if isinstance(o, dict)] if isinstance(objs, list) else [],
            source=_s(obj, "source"),
            raw=dict(obj),
        )


# --- session-level state (SDK-side, not a wire frame) --------------------------------------

ConnectPhase = Literal[
    "idle", "joining", "waiting", "negotiating", "connected", "failed", "closed"
]


@dataclass(frozen=True)
class ConnectStatus:
    """Where the connection attempt actually is, and why it stopped if it did. Failures name
    a cause so a script can tell "my network is broken" from "the robot is off":

      signaling_unreachable — can't reach the signaling room at all
      robot_absent          — room is live, robot never announced itself
      session_rejected      — the robot refused us (see detail)
      negotiation_failed    — SDP/ICE exchange broke
      ice_failed            — no working network path (NAT/firewall/TURN)
    """

    phase: ConnectPhase = "idle"
    failure: str | None = None
    detail: str | None = None


# --- named navigation ------------------------------------------------------------------------

# The robot's navigation lifecycle. `unavailable` means the robot cannot navigate at all right
# now (no map, not localized, Nav2 down, software E-stop unknown or active) -- distinct from
# `failed`, which is a goal that was attempted and did not finish.
NavigationState = Literal[
    "idle",
    # Accepted, and the robot is starting navigation or finding itself on the map before
    # it moves. Not terminal.
    "preparing",
    "starting",
    "navigating",
    "canceling",
    "succeeded",
    "canceled",
    "aborted",
    "failed",
    "unavailable",
]

# States a goal never leaves. await_navigation() resolves on exactly these.
TERMINAL_NAVIGATION_STATES: frozenset[str] = frozenset(
    {"succeeded", "canceled", "aborted", "failed", "unavailable"}
)


# How the robot marks a pose it accepted but moved (nori_navigation ADJUSTED_SAVE_PREFIX).
_ADJUSTED_PREFIX = "adjusted: "

# The three values of a saved map's image (NavigationMap.rows()).
MAP_OCCUPIED = 0
MAP_UNKNOWN = 128
MAP_FREE = 255


@dataclass(frozen=True)
class MapPoint:
    """A pose on the robot's saved map: metres and radians in the map's frame. x runs to the
    right and y UP on the map image; yaw is counter-clockwise from +x."""

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    @classmethod
    def from_wire(cls, obj: Any) -> MapPoint | None:
        if not isinstance(obj, dict):
            return None
        x, y, yaw = _f(obj, "x"), _f(obj, "y"), _f(obj, "yaw")
        if x is None or y is None or yaw is None:
            return None
        return cls(x=x, y=y, yaw=yaw)


@dataclass(frozen=True)
class WaypointSummary:
    """One saved destination on the robot's active map.

    `pose`, `source` and `verified` are present on robots that advertise the
    `navigation_map` capability and None otherwise. `source` says how the pose was captured:
    "driven" (the robot stood there), "exploration" (labelled while mapping) or "placed" (set
    on the map by a client). `verified` turns True once the robot has reached it."""

    name: str = ""
    saved_at_unix: float = 0.0
    pose: MapPoint | None = None
    source: str | None = None
    verified: bool | None = None

    @classmethod
    def from_wire(cls, obj: Any) -> WaypointSummary | None:
        if not isinstance(obj, dict):
            return None
        name, saved = _s(obj, "name"), _f(obj, "saved_at_unix")
        if not name or saved is None:
            return None
        return cls(
            name=name,
            saved_at_unix=saved,
            pose=MapPoint.from_wire(obj),
            source=_s(obj, "source") or None,
            verified=_ob(obj, "verified"),
        )


@dataclass(frozen=True)
class NavigationMap:
    """The robot's saved map, as fetched by `RemoteTeleop.get_navigation_map()`.

    `png` is an 8-bit greyscale PNG with exactly three values: MAP_OCCUPIED (0), MAP_FREE
    (255) and MAP_UNKNOWN (128). Row 0 of the image is the TOP of the map (largest y).
    (`origin_x`, `origin_y`) is the map-frame position of the image's bottom-left corner.
    Waypoints, goal poses and the robot's map pose are all in this same frame."""

    map_sha256: str = ""
    width: int = 0
    height: int = 0
    resolution: float = 0.0
    origin_x: float = 0.0
    origin_y: float = 0.0
    # Kept out of the repr: printing a map would otherwise dump the whole image.
    png: bytes = field(default=b"", repr=False)

    def to_pixel(self, x: float, y: float) -> tuple[float, float]:
        """Where a map-frame point falls on the image, for DRAWING: fractional (column,
        row) from the image's top-left corner, row increasing DOWNWARD. To ask which cell
        a point is in, use to_cell(): flooring this is wrong for a point exactly on a grid
        line."""
        return (
            (x - self.origin_x) / self.resolution,
            self.height - (y - self.origin_y) / self.resolution,
        )

    def to_map(self, px: float, py: float) -> tuple[float, float]:
        """The map-frame point under a fractional image pixel (the inverse of to_pixel)."""
        return (
            self.origin_x + px * self.resolution,
            self.origin_y + (self.height - py) * self.resolution,
        )

    def to_cell(self, x: float, y: float) -> tuple[int, int] | None:
        """The image cell (column, row) a map-frame point is in, or None off the image.

        This is the ROBOT's rule: a point exactly on a grid line belongs to the cell above
        and to the right of it, so the bottom and left edges of the map are on it and the
        top and right edges are not."""
        if self.resolution <= 0.0 or not (math.isfinite(x) and math.isfinite(y)):
            return None
        column = math.floor((x - self.origin_x) / self.resolution)
        up = math.floor((y - self.origin_y) / self.resolution)
        if not (0 <= column < self.width and 0 <= up < self.height):
            return None
        return column, self.height - 1 - up

    def contains(self, x: float, y: float) -> bool:
        """True when a map-frame point lies on the image (by the robot's rule, to_cell)."""
        return self.to_cell(x, y) is not None

    def rows(self) -> tuple[bytes, ...]:
        """The image as `height` rows of `width` bytes, top row first.

        Stdlib only. It reads 8-bit greyscale, non-interlaced PNGs of exactly this map's
        size (what robots send) and raises ValueError on anything else, including a
        truncated or oversized image, rather than guessing. It never inflates more than
        the declared size needs."""
        data = self.png
        if data[:8] != b"\x89PNG\r\n\x1a\n":
            raise ValueError("not a PNG")
        position, header, parts = 8, b"", []
        while position + 12 <= len(data):
            (length,) = struct.unpack(">I", data[position : position + 4])
            kind = data[position + 4 : position + 8]
            if position + 12 + length > len(data):
                raise ValueError("PNG is truncated")
            chunk = data[position + 8 : position + 8 + length]
            if kind == b"IHDR":
                header = chunk
            elif kind == b"IDAT":
                parts.append(chunk)
            elif kind == b"IEND":
                break
            position += 12 + length
        if len(header) < 13:
            raise ValueError("PNG has no header")
        width, height, depth, colour, _, _, interlace = struct.unpack(">IIBBBBB", header[:13])
        if (depth, colour, interlace) != (8, 0, 0):
            raise ValueError("only 8-bit greyscale, non-interlaced PNGs are supported")
        if (width, height) != (self.width, self.height) or width < 1 or height < 1:
            raise ValueError(
                f"PNG is {width}x{height}, but the map says {self.width}x{self.height}"
            )
        stride = width + 1
        expected = stride * height
        # Bounded: an image that claims to be small cannot make this allocate more than
        # one byte past what that size needs.
        inflater = zlib.decompressobj()
        try:
            raw = inflater.decompress(b"".join(parts), expected + 1)
        except zlib.error as error:
            raise ValueError(f"PNG data is corrupt: {error}") from None
        if len(raw) != expected or inflater.unconsumed_tail:
            raise ValueError("PNG data does not match its size")
        rows: list[bytes] = []
        previous = bytes(width)
        for row in range(height):
            kind = raw[row * stride]
            line = bytearray(raw[row * stride + 1 : (row + 1) * stride])
            # The five PNG scanline filters, for one byte per pixel.
            if kind == 1:
                for i in range(1, width):
                    line[i] = (line[i] + line[i - 1]) & 0xFF
            elif kind == 2:
                for i in range(width):
                    line[i] = (line[i] + previous[i]) & 0xFF
            elif kind == 3:
                for i in range(width):
                    left = line[i - 1] if i else 0
                    line[i] = (line[i] + ((left + previous[i]) >> 1)) & 0xFF
            elif kind == 4:
                for i in range(width):
                    left = line[i - 1] if i else 0
                    up = previous[i]
                    corner = previous[i - 1] if i else 0
                    estimate = left + up - corner
                    nearest = min(
                        (abs(estimate - left), 0, left),
                        (abs(estimate - up), 1, up),
                        (abs(estimate - corner), 2, corner),
                    )[2]
                    line[i] = (line[i] + nearest) & 0xFF
            elif kind != 0:
                raise ValueError(f"PNG scanline filter {kind} is not valid")
            previous = bytes(line)
            rows.append(previous)
        return tuple(rows)

    def value_at(self, x: float, y: float) -> int:
        """MAP_OCCUPIED, MAP_FREE or MAP_UNKNOWN at a map-frame point (unknown off the
        image), by the robot's cell rule. Decodes the image each call: keep `rows()` and
        index it with `to_cell()` if you ask repeatedly."""
        cell = self.to_cell(x, y)
        if cell is None:
            return MAP_UNKNOWN
        return self.rows()[cell[1]][cell[0]]


@dataclass(frozen=True)
class NavigationStatus:
    """A `navigation_status` frame: either the correlated reply to one request, or an
    unsolicited lifecycle snapshot.

    Snapshots are SELF-CONTAINED and keyed by `goal_id`, so loss, duplication and reordering
    are all tolerable -- act on the latest one for a goal rather than accumulating deltas.
    `request_id` is present on a direct reply and absent on an unsolicited update.

    Unlike the TypeScript SDK this class is never synthesized by the client: when the robot
    does not answer, this SDK raises `RobotUnreachable` instead of returning a status, so a
    transport failure can never be misread as the robot reporting that it stopped."""

    ok: bool = False
    # A plain string at runtime: a newer robot's unfamiliar state renders as itself rather
    # than being forced onto one this build knows. Test `terminal`, not equality, to ask
    # whether a goal is over.
    state: NavigationState = "unavailable"
    active: bool = False
    request_id: str | None = None
    goal_id: str | None = None
    name: str | None = None
    map_sha256: str | None = None
    distance_remaining_m: float | None = None
    estimated_time_remaining_s: float | None = None
    number_of_recoveries: int | None = None
    error_code: int | None = None
    error: str | None = None
    replaced: bool | None = None
    deleted: bool | None = None
    waypoints: tuple[WaypointSummary, ...] | None = None
    # The waypoint as the robot STORED it, on the reply to remember_waypoint_at(),
    # move_waypoint() and rename_waypoint(). Its pose can differ slightly from the one
    # requested when the robot moved it clear of an obstacle: see `adjusted`.
    waypoint: WaypointSummary | None = None
    # True when the robot ACCEPTED a pose (`ok` is True) but moved it a short distance to
    # keep clear of obstacles. `note` says how far ("moved 0.08 m to keep clear of
    # obstacles") and `waypoint` or `goal_pose` carries the pose it used. `error` is None
    # then: on these replies it means a failure and nothing else.
    adjusted: bool = False
    note: str | None = None
    # Where the current or last trip is headed on the saved map, after the robot placed it.
    # For a trip to a point (navigate_to_pose) `name` is None.
    goal_pose: MapPoint | None = None

    @property
    def terminal(self) -> bool:
        """True once this goal can no longer change state."""
        return self.state in TERMINAL_NAVIGATION_STATES

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> NavigationStatus:
        # A state this build has never heard of is kept VERBATIM, like SafetyState — never
        # coerced onto a known one. Coercing to "failed" would make it terminal, and
        # await_navigation() would then report a finished goal while the robot drove on: the
        # unknown state is exactly the case where we must not claim the robot stopped.
        # Terminality is membership in the known terminal set, so an unrecognised state is
        # simply not terminal, which is the safe default and needs no invention.
        state: NavigationState = _s(obj, "state") or "unavailable"  # type: ignore[assignment]
        waypoints: tuple[WaypointSummary, ...] | None = None
        listed = obj.get("waypoints")
        if isinstance(listed, list):
            found: list[WaypointSummary] = []
            for item in listed:
                summary = WaypointSummary.from_wire(item)
                if summary is not None:
                    found.append(summary)
            waypoints = tuple(found)
        ok = obj.get("ok") is True
        error = _s(obj, "error") or None
        # On an accepted request the robot uses the error text for one thing only: to say
        # it moved a pose clear of an obstacle. Lift that out, so `error` always means a
        # failure and a caller never has to match on its wording.
        adjusted = bool(ok and error and error.startswith(_ADJUSTED_PREFIX))
        note = error[len(_ADJUSTED_PREFIX):] if adjusted and error else None
        return cls(
            ok=ok,
            state=state,
            active=obj.get("active") is True,
            adjusted=adjusted,
            note=note,
            request_id=_s(obj, "request_id"),
            goal_id=_s(obj, "goal_id"),
            name=_s(obj, "name") or None,
            map_sha256=_s(obj, "map_sha256") or None,
            distance_remaining_m=_f(obj, "distance_remaining_m"),
            estimated_time_remaining_s=_f(obj, "estimated_time_remaining_s"),
            number_of_recoveries=_oi(obj, "number_of_recoveries"),
            error_code=_oi(obj, "error_code"),
            error=None if adjusted else error,
            replaced=_ob(obj, "replaced"),
            deleted=_ob(obj, "deleted"),
            waypoints=waypoints,
            waypoint=WaypointSummary.from_wire(obj.get("waypoint")),
            goal_pose=MapPoint.from_wire(obj.get("goal_pose")),
        )


# --- LiDAR and IMU ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RosStamp:
    """A ROS header stamp, preserved as-is so a caller can align frames against other ROS
    data. It is the ROBOT's clock, not the client's -- do not compare it to local time."""

    sec: int = 0
    nanosec: int = 0

    @classmethod
    def from_wire(cls, obj: Any) -> RosStamp:
        stamp = obj if isinstance(obj, dict) else {}
        return cls(sec=_i(stamp, "sec"), nanosec=_i(stamp, "nanosec"))


@dataclass(frozen=True)
class SensorStreamStatus:
    """Reply to a `sensor_stream` request: the EFFECTIVE settings after the robot clamped
    them, plus whether ROS currently sees a publisher on each topic.

    `lidar_available` / `imu_available` are a point-in-time publisher check. Receipt of a
    fresh sample is the authoritative liveness signal -- a topic can have a publisher that
    has stopped producing."""

    ok: bool = False
    request_id: str = ""
    lidar_hz: float = 0.0
    imu_hz: float = 0.0
    lidar_max_points: int = 360
    lidar_available: bool = False
    imu_available: bool = False
    # Present on robots that advertise `navigation_map`. `pose_available` is True when a map
    # pose arrived from the robot's navigation in the last two seconds; it is always False
    # while pose_hz is 0, because the robot works its pose out only while a client asks.
    pose_hz: float | None = None
    pose_available: bool | None = None
    error: str | None = None

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> SensorStreamStatus:
        return cls(
            ok=obj.get("ok") is True,
            request_id=_s(obj, "request_id") or "",
            lidar_hz=_fd(obj, "lidar_hz"),
            imu_hz=_fd(obj, "imu_hz"),
            lidar_max_points=_i(obj, "lidar_max_points", 360),
            lidar_available=obj.get("lidar_available") is True,
            imu_available=obj.get("imu_available") is True,
            pose_hz=_f(obj, "pose_hz"),
            pose_available=_ob(obj, "pose_available"),
            error=_s(obj, "error") or None,
        )


@dataclass(frozen=True)
class SoundStatus:
    """Reply to `play_sound`: the robot's outcome for one clip, sent when the clip finished,
    was preempted by a newer `play_sound`, or was refused.

    `ok` is True only when the whole clip played. `duration_s` is the audio actually played
    (0 when nothing did; less than the clip when preempted). `error` is a plain-words reason
    on refusal, e.g. "preempted" -- show it, do not match on its text."""

    ok: bool = False
    request_id: str = ""
    error: str | None = None
    duration_s: float = 0.0

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> SoundStatus:
        return cls(
            ok=obj.get("ok") is True,
            request_id=_s(obj, "request_id") or "",
            error=_s(obj, "error") or None,
            duration_s=_fd(obj, "duration_s"),
        )


@dataclass(frozen=True)
class MapPose:
    """A `map_pose` frame: the robot's pose on its saved map.

    Sent only while the robot is localized on that map, at the rate asked for with
    `configure_sensor_streams(pose_hz=...)`. Silence means "not localized now" (navigation
    is not running, or the robot is building a new map), not "standing still". Draw it only
    on the map whose fingerprint is `map_sha256`."""

    stamp: RosStamp = field(default_factory=RosStamp)
    map_sha256: str = ""
    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> MapPose | None:
        """None for a frame missing its pose or its map: a pose defaulted to (0, 0, 0)
        would draw the robot at the map's origin."""
        x, y, yaw, sha = _f(obj, "x"), _f(obj, "y"), _f(obj, "yaw"), _s(obj, "map_sha256")
        if x is None or y is None or yaw is None or not sha:
            return None
        if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(yaw)):
            return None
        return cls(
            stamp=RosStamp.from_wire(obj.get("stamp")), map_sha256=sha, x=x, y=y, yaw=yaw
        )


@dataclass(frozen=True)
class LidarScan:
    """One sampled frame of the filtered `/scan` topic.

    The angle for `ranges_m[i]` is `angle_min_rad + i * angle_increment_rad`, where the
    increment ALREADY accounts for the robot's sampling stride -- do not re-derive it from
    `source_points`. `source_points` is how many readings the source scan had before
    sampling, so `len(ranges_m) < source_points` means you asked for fewer points, not that
    readings were lost.

    A `None` in `ranges_m` is a non-finite ROS reading (no return), NOT a distance."""

    stamp: RosStamp = field(default_factory=RosStamp)
    frame_id: str = ""
    angle_min_rad: float = 0.0
    angle_max_rad: float = 0.0
    angle_increment_rad: float = 0.0
    time_increment_s: float = 0.0
    scan_time_s: float = 0.0
    range_min_m: float = 0.0
    range_max_m: float = 0.0
    source_points: int = 0
    ranges_m: tuple[float | None, ...] = ()
    intensities: tuple[float | None, ...] | None = None

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> LidarScan:
        ranges = _opt_nums(obj, "ranges_m")
        return cls(
            stamp=RosStamp.from_wire(obj.get("stamp")),
            frame_id=_s(obj, "frame_id") or "",
            angle_min_rad=_fd(obj, "angle_min_rad"),
            angle_max_rad=_fd(obj, "angle_max_rad"),
            angle_increment_rad=_fd(obj, "angle_increment_rad"),
            time_increment_s=_fd(obj, "time_increment_s"),
            scan_time_s=_fd(obj, "scan_time_s"),
            range_min_m=_fd(obj, "range_min_m"),
            range_max_m=_fd(obj, "range_max_m"),
            source_points=_i(obj, "source_points", len(ranges)),
            ranges_m=ranges,
            intensities=(
                _opt_nums(obj, "intensities")
                if isinstance(obj.get("intensities"), list)
                else None
            ),
        )


@dataclass(frozen=True)
class ImuSample:
    """One `/imu/data` sample, with ROS covariance arrays preserved.

    Every vector keeps its ROS length (4 for the quaternion, 3 for the vectors, 9 for each
    covariance) so indexing is always safe; a missing or non-finite component is None. ROS
    signals "this quantity is not provided" with a leading covariance of -1."""

    stamp: RosStamp = field(default_factory=RosStamp)
    frame_id: str = ""
    orientation_xyzw: tuple[float | None, ...] = (None, None, None, None)
    orientation_covariance: tuple[float | None, ...] = (None,) * 9
    angular_velocity_rad_s: tuple[float | None, ...] = (None, None, None)
    angular_velocity_covariance: tuple[float | None, ...] = (None,) * 9
    linear_acceleration_m_s2: tuple[float | None, ...] = (None, None, None)
    linear_acceleration_covariance: tuple[float | None, ...] = (None,) * 9

    @classmethod
    def from_wire(cls, obj: dict[str, Any]) -> ImuSample:
        return cls(
            stamp=RosStamp.from_wire(obj.get("stamp")),
            frame_id=_s(obj, "frame_id") or "",
            orientation_xyzw=_opt_nums(obj, "orientation_xyzw", 4),
            orientation_covariance=_opt_nums(obj, "orientation_covariance", 9),
            angular_velocity_rad_s=_opt_nums(obj, "angular_velocity_rad_s", 3),
            angular_velocity_covariance=_opt_nums(obj, "angular_velocity_covariance", 9),
            linear_acceleration_m_s2=_opt_nums(obj, "linear_acceleration_m_s2", 3),
            linear_acceleration_covariance=_opt_nums(obj, "linear_acceleration_covariance", 9),
        )


__all__ = [
    "MAP_FREE",
    "MAP_OCCUPIED",
    "MAP_UNKNOWN",
    "RECOVERY_ERROR_CODES",
    "TERMINAL_ACTION_STATES",
    "TERMINAL_NAVIGATION_STATES",
    "ActionStatus",
    "Alert",
    "ArmSide",
    "CameraLayout",
    "ConnectPhase",
    "ConnectStatus",
    "ControlMode",
    "DaemonStatus",
    "ImuSample",
    "JogScale",
    "LidarScan",
    "LinkMode",
    "MapPoint",
    "MapPose",
    "NavigationMap",
    "NavigationState",
    "NavigationStatus",
    "PendingReview",
    "Perception",
    "PolicyStreamStatus",
    "RawFrame",
    "RecordState",
    "RobotDescriptor",
    "RobotError",
    "RobotInfo",
    "RosStamp",
    "SafetyState",
    "SensorStreamStatus",
    "SoundStatus",
    "Telemetry",
    "WatchdogProfile",
    "WaypointSummary",
]
