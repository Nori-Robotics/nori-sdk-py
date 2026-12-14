"""RemoteTeleop — the operator session: signaling handshake, WebRTC peer, control channel.

The Python counterpart of @nori/sdk's RemoteTeleop. Same protocol, same role (we are always
the ANSWERER), same defensive posture; different concurrency model — this is asyncio-native
because aiortc is. (No synchronous facade yet — see README "Not built yet".)

    from nori_sdk import RemoteTeleop, SupabaseSignaling, UserAuth

    auth = UserAuth(URL, ANON, "me@example.com", "pw")
    sig = SupabaseSignaling(URL, ANON, room="NORI-A3-0001", token_provider=auth.token)

    async with RemoteTeleop(sig) as robot:
        await robot.wait_ready()
        print(robot.info.descriptor.joints)
        await robot.jog({"base": {"linear": 0.5}}, duration=1.0)
        await robot.action({"left_arm_gripper.pos": 30}, wait=True)

TWO DIVERGENCES FROM THE BROWSER SDK, both forced by aiortc and both load-bearing:

 1. ICE is NOT trickled outbound. aiortc completes gathering inside setLocalDescription, so
    our candidates ride inside the answer SDP and send_ice() is never called on the way out.
    We still accept trickled candidates FROM the robot (GStreamer's webrtcbin trickles), so
    the transport must still deliver on_ice. Connection setup is therefore a touch slower
    than the browser's but functionally identical.
 2. There is no ABR loop yet. The browser adapts the robot's encoder bitrate from live
    getStats; a script usually wants a fixed quality, so set_video_bitrate() is manual. See
    README "Not built yet".

SAFETY: nothing this class sends can make a robot unsafe. Clamping, the watchdog, E-STOP and
the torque lifecycle are all robot-side. Note the corollary: the watchdog means a jog stream
that stops IS a stop command — see jog() and stream_jog().
"""

from __future__ import annotations

import asyncio
import base64
import contextlib
import importlib.util
import logging
import math
import numbers
import time
import uuid
from collections import OrderedDict
from collections.abc import AsyncIterator, Callable, Iterable
from decimal import Decimal
from typing import Any, Self, TypeVar

from . import protocol, webrtc_compat
from .signaling import (
    IcePayload,
    NackPayload,
    ReadyTurn,
    SdpPayload,
    SignalingHandlers,
    SignalingState,
    SignalingTransport,
)
from .types import (
    ActionStatus,
    Alert,
    CameraLayout,
    ConnectStatus,
    DaemonStatus,
    ImuSample,
    LidarScan,
    MapPose,
    NavigationMap,
    NavigationStatus,
    Perception,
    PolicyStreamStatus,
    RawFrame,
    RecordState,
    RobotInfo,
    SensorStreamStatus,
    SoundStatus,
    Telemetry,
)
from .version import NORI_PROTOCOL_VERSION

log = logging.getLogger("nori_sdk.teleop")

_Reply = TypeVar("_Reply")

# How often a held jog is re-sent. The robot's watchdog warns at 150 ms (LAN) / 300 ms (WAN),
# so 20 Hz leaves ~3 frames of headroom on the tighter profile.
JOG_HZ = 20.0

# How often an unanswered navigation/sensor request is re-sent. Retrying the SAME request_id
# is idempotent by contract -- the gateway replays its remembered reply rather than re-running
# the action -- which is what lets a one-shot command survive a lossy control channel. Minting
# a fresh id on retry would instead start a SECOND goal, so never do that.
REQUEST_RETRY_S = 0.75

# Sensor-stream bounds. These are the SPEC's bounds (schema/session/sensor_stream.json) and
# the gateway revalidates every one of them, so a client-side check is a fast failure, never
# the safety boundary. Named to match nori_gateway/sensor_streams.py so the two read as one
# contract; test_conformance pins them to the schema so they cannot drift apart.
LIDAR_MAX_HZ = 10.0
IMU_MAX_HZ = 50.0
LIDAR_MIN_POINTS = 16
LIDAR_MAX_POINTS = 1440
POSE_MAX_HZ = 5.0

# get_navigation_map(): how long the link may stay silent mid-transfer before the map is
# asked for again, and how many times it is asked for in all.
_MAP_IDLE_S = 5.0
_MAP_TOTAL_S = 60.0
# The spec's bounds on a map transfer (schema/session/navigation_map.json).
_MAP_MAX_CHUNKS = 4096
_MAP_MAX_CHUNK_CHARS = 640
_MAP_MAX_SIDE = 8192
# Pose bounds a navigation request may carry (schema/session/navigation.json).
_POSE_LIMIT_M = 10_000.0
# A start can wait on the robot stopping the trip it replaces, the Nav2 action server and
# the goal itself (up to 2 s each) before it is acknowledged.
START_TIMEOUT_S = 10.0
# Getting ready (starting navigation, finding itself on the map) can take the robot one to
# three minutes before a trip even begins to move.
AWAIT_NAVIGATION_S = 300.0
# How many finished goals await_navigation() can still answer for after the fact.
FINISHED_GOALS = 32

# How many per-action verdicts to remember for action_status(). Bounds memory on a long
# unattended run; nothing needs more than the most recent handful.
ACTION_HISTORY = 256
# How long we wait for the robot to announce itself before calling it absent. The robot
# announces on join and we re-ask every RETRY_S, so this is several missed chances.
ROBOT_WAIT_S = 20.0
RETRY_S = 2.0

# What stop() pushes into every live stream() queue: the consumer's await lives in the
# caller's own task, which stop() cannot cancel, so it must be WOKEN to find out.
_STREAM_CLOSED = object()


class TeleopError(RuntimeError):
    """A session-level failure: refused, unreachable, or torn down mid-call."""


class RobotUnreachable(TeleopError):
    """The robot never answered a correlated request, so its state is UNKNOWN.

    Raised instead of returning a status, deliberately. A lost reply is NOT a lost command:
    a `navigate_to_waypoint()` that raises this may be driving right now. Returning a status
    would mean inventing values for `state` and `active`, and a caller reading `active=False`
    off an invented status would read a transport failure as a halted robot.

    `last_known` is the most recent snapshot the ROBOT actually sent, if any -- stale by
    definition, and never evidence of the current state. If you need the robot stopped and
    cannot confirm delivery, use the physical E-stop."""

    def __init__(
        self,
        message: str,
        last_known: NavigationStatus | None = None,
        goal_id: str | None = None,
    ) -> None:
        super().__init__(message)
        self.last_known = last_known
        # The goal a start request was for, when there was one. The request may have been
        # delivered, so this is the id to cancel or await: `await_navigation(e.goal_id)`.
        self.goal_id = goal_id


class RemoteTeleop:
    def __init__(
        self,
        signaling: SignalingTransport,
        *,
        stun: Iterable[str] = ("stun:stun.l.google.com:19302",),
        turn_urls: Iterable[str] = (),
        turn_user: str = "",
        turn_credential: str = "",
        on_log: Callable[[str], None] | None = None,
        strict: bool = False,
        grant: str | Callable[[], str | None] | None = None,
        certificate: Any = None,
    ) -> None:
        self._signaling = signaling
        # V1 robot-session grant, sent in `ready`: a string, or a provider called at each ready (a
        # long session may outlive one grant). The gateway verifies it against its grant public key;
        # in enforce mode a session without a valid grant is video-only.
        self._grant = grant
        # A fixed aiortc RTCCertificate (see generate_certificate): the DTLS fingerprint is then
        # known BEFORE the peer connection exists, so a grant can be bound to it (`fp` claim) the
        # way the browser app binds its own. None = aiortc generates one per connection (unbound).
        self._certificate = certificate
        self._stun = list(stun)
        self._turn_urls = list(turn_urls)
        self._turn_user = turn_user
        self._turn_credential = turn_credential
        self._log_cb = on_log
        # strict=True makes motion verbs RAISE instead of commanding into the void.
        # Two silent-drop paths exist by default: _send() drops when the channel is
        # closed, and a robot whose motion stack is down drops control frames with no
        # error (daemon_status.online=False). Both defaults are right for interactive
        # drivers (a UI shows the state) and wrong for an unattended policy, which
        # would otherwise "succeed" against a dead robot. Policies/harnesses set it.
        self._strict = strict

        # --- live state (all read-only to callers, via properties) ---
        self._status = ConnectStatus()
        self._info: RobotInfo | None = None
        self._telemetry: Telemetry | None = None
        self._alerts: dict[str, Alert] = {}
        self._daemon: DaemonStatus | None = None
        self._layout: CameraLayout | None = None
        self._link_mode: str = ""
        self._perception: Perception | None = None
        self._perception_at: float = 0.0        # monotonic; staleness is the useful reading
        self._policy: PolicyStreamStatus | None = None
        self._record_state: RecordState | None = None
        # Last status per action_id, so a fire-and-forget caller can poll instead of awaiting.
        # BOUNDED: a policy issuing thousands of actions must not grow this without limit, and
        # nothing needs the history -- only the most recent verdict per id.
        self._action_states: OrderedDict[str, ActionStatus] = OrderedDict()

        # --- plumbing ---
        self._pc: Any = None  # RTCPeerConnection; typed Any so the core stays import-free
        self._control: Any = None  # RTCDataChannel opened BY THE ROBOT
        self._video_track: Any = None
        self._pending_ice: list[Any] = []
        self._remote_set = False
        # The robot's per-session token from its offer, echoed on our answer / ICE / bye.
        self._session_token: str | None = None
        self._seq = 0
        self._stopped = False
        self._loop: asyncio.AbstractEventLoop | None = None

        self._ready = asyncio.Event()  # `ack` seen
        self._connected = asyncio.Event()  # peer connection up
        self._listeners: dict[str, list[Callable[[Any], Any]]] = {}
        self._pending_actions: dict[str, asyncio.Future[ActionStatus]] = {}
        self._record_waiters: list[asyncio.Future[RecordState]] = []
        # request_id -> the record_confirmed() call awaiting exactly that echo.
        self._record_confirmed: dict[str, asyncio.Future[RecordState]] = {}
        # Whether this robot echoes request_id on record_status: None until a reply shows
        # it. Resending a record verb is safe ONLY on a robot that dedupes by id; on one that
        # does not (L2, older A3) every resend runs the verb again (discard_last destroys
        # another session each time), so record_confirmed() resends only once this is True.
        self._record_correlates: bool | None = None
        self._policy_waiters: list[asyncio.Future[PolicyStreamStatus]] = []
        self._navigation: NavigationStatus | None = None
        self._navigation_waiters: dict[str, asyncio.Future[NavigationStatus]] = {}
        self._navigation_goal_waiters: dict[str, asyncio.Future[NavigationStatus]] = {}
        # goal_id -> its terminal status, newest last. The one-slot `_navigation` cache is
        # overwritten by the next trip, so a goal that was REPLACED would otherwise be
        # forgotten before anyone asked how it ended.
        self._navigation_finished: OrderedDict[str, NavigationStatus] = OrderedDict()
        self._sensors: SensorStreamStatus | None = None
        self._sensor_waiters: dict[str, asyncio.Future[SensorStreamStatus]] = {}
        self._sound_waiters: dict[str, asyncio.Future[SoundStatus]] = {}
        self._frame_waiters: dict[str, dict[str, Any]] = {}   # request_id -> {"chunks", "n", "error", "event"}
        self._lidar: LidarScan | None = None
        self._imu: ImuSample | None = None
        self._map_pose: MapPose | None = None
        self._navigation_map: NavigationMap | None = None
        # request_id -> {"chunks": {i: data}, "n", "meta", "error", "event", "first"}
        self._map_waiters: dict[str, dict[str, Any]] = {}
        self._stream_queues: set[asyncio.Queue[Any]] = set()
        self._tasks: set[asyncio.Task[Any]] = set()
        self._jog_payload: dict[str, Any] | None = None
        self._jog_task: asyncio.Task[Any] | None = None

    # --- lifecycle -------------------------------------------------------------------------

    async def __aenter__(self) -> Self:
        await self.start()
        return self

    async def __aexit__(self, *exc: object) -> None:
        await self.stop()

    @staticmethod
    def generate_certificate() -> tuple[Any, str]:
        """A fresh DTLS certificate and its fingerprint, `(RTCCertificate, "sha-256:<lower hex>")`.

        Pass the certificate to the constructor and the fingerprint to whoever mints the session
        grant, so the grant is bound to THIS connection (anti-replay): the gateway compares the
        grant's `fp` claim with the DTLS fingerprint it sees in the SDP answer. The fingerprint
        format matches the browser app's (`sha-256:` + hex, no colons); the gateway normalizes both."""
        from aiortc import RTCCertificate

        cert = RTCCertificate.generateCertificate()
        fps = cert.getFingerprints()
        fp = next((f for f in fps if f.algorithm.lower() == "sha-256"), fps[0])
        return cert, f"{fp.algorithm.lower()}:{fp.value.replace(':', '').lower()}"

    async def start(self) -> None:
        """Join the signaling room and begin handshaking. Returns as soon as the room is
        wired — await wait_connected() or wait_ready() for an actually usable session."""
        # Checked HERE, not in __init__: building frames and running the mock needs no
        # WebRTC stack (that's what keeps the test suite hardware-free), but starting a
        # session without one would otherwise fail ~20 s later, mid-negotiation, as a raw
        # ModuleNotFoundError inside a transport callback.
        if importlib.util.find_spec("aiortc") is None:
            raise ImportError(
                'a live session needs the "webrtc" extra: pip install "nori-sdk[webrtc]"'
            )
        self._stopped = False
        self._loop = asyncio.get_running_loop()
        self._set_phase("joining")
        await self._signaling.connect(
            SignalingHandlers(
                on_sdp=self._on_sdp,
                on_ice=self._on_ice,
                on_robot_here=self._on_robot_here,
                on_open=self._on_signaling_open,
                on_nack=self._on_nack,
                on_state=self._on_signaling_state,
            )
        )

    async def stop(self) -> None:
        """Tear everything down. Idempotent, and safe to call from a failure path."""
        if self._stopped:
            return
        self._stopped = True
        await self.stop_jog()
        for task in list(self._tasks):
            task.cancel()
        # Wake every stream() consumer: their awaits live in CALLER tasks, which the
        # cancellations above cannot reach. _put_drop_oldest guarantees the sentinel
        # lands even in a full queue a slow consumer may never drain.
        for queue in list(self._stream_queues):
            _put_drop_oldest(queue, _STREAM_CLOSED)
        # Fail every in-flight correlated request now rather than leaving its caller parked
        # until its own timeout -- await_navigation() defaults to two minutes. The gateway
        # cancels this session's goal on disconnect, but that is best-effort and cannot be
        # confirmed from here, so this is RobotUnreachable, never a "stopped" result.
        for waiter in list(self._navigation_waiters.values()) + list(
            self._navigation_goal_waiters.values()
        ):
            if not waiter.done():
                waiter.set_exception(
                    RobotUnreachable("navigation session closed", self._navigation)
                )
        self._navigation_waiters.clear()
        self._navigation_goal_waiters.clear()
        for sensor_waiter in list(self._sensor_waiters.values()):
            if not sensor_waiter.done():
                sensor_waiter.set_exception(RobotUnreachable("sensor stream session closed"))
        self._sensor_waiters.clear()
        for sound_waiter in list(self._sound_waiters.values()):
            if not sound_waiter.done():
                sound_waiter.set_exception(RobotUnreachable("sound playback session closed"))
        self._sound_waiters.clear()
        for record_waiter in list(self._record_confirmed.values()):
            if not record_waiter.done():
                record_waiter.set_exception(
                    RobotUnreachable("recording session closed; query review_status to "
                                     "recover the result")
                )
        self._record_confirmed.clear()
        for map_waiter in list(self._map_waiters.values()):
            map_waiter["closed"] = True
            map_waiter["event"].set()
        self._map_waiters.clear()
        with contextlib.suppress(Exception):
            self._signaling.send_bye(self._session_token)
        with contextlib.suppress(Exception):
            await self._signaling.close()
        if self._pc is not None:
            with contextlib.suppress(Exception):
                await self._pc.close()
            self._pc = None
        self._control = None
        self._connected.clear()
        self._ready.clear()
        self._set_phase("closed")

    async def wait_connected(self, timeout: float = ROBOT_WAIT_S + 15.0) -> None:
        """Block until the peer connection is up. Raises TeleopError with a NAMED cause on
        failure — a script should be able to log "robot_absent" vs "ice_failed" without
        parsing prose."""
        await self._wait_or_fail(self._connected, timeout, "connection")

    async def wait_ready(self, timeout: float = ROBOT_WAIT_S + 20.0) -> RobotInfo:
        """Block until the robot's `ack` arrives, i.e. until we know what robot this is.
        Every descriptor-driven helper needs this first."""
        await self._wait_or_fail(self._ready, timeout, "handshake")
        assert self._info is not None
        if not self._info.accepted:
            raise TeleopError(f"robot refused the session: {self._info.error or 'no reason given'}")
        if self._info.version_mismatch:
            self._log(
                f"protocol version mismatch: robot speaks {self._info.protocol_version}, "
                f"this SDK targets {NORI_PROTOCOL_VERSION} - "
                "proceeding; expect vocabulary gaps, not danger"
            )
        return self._info

    async def _wait_or_fail(self, event: asyncio.Event, timeout: float, what: str) -> None:
        try:
            await asyncio.wait_for(event.wait(), timeout)
        except TimeoutError:
            status = self._status
            if status.failure:
                raise TeleopError(
                    f"{what} failed: {status.failure}"
                    + (f" ({status.detail})" if status.detail else "")
                ) from None
            raise TeleopError(
                f"{what} timed out after {timeout:.0f}s in phase {status.phase!r} — "
                "the robot never completed it"
            ) from None
        if self._status.failure:
            raise TeleopError(f"{what} failed: {self._status.failure}")

    # --- read-only state -------------------------------------------------------------------

    @property
    def status(self) -> ConnectStatus:
        """Where the connection attempt is, and why it stopped if it did. `failure` names a
        cause — signaling_unreachable / robot_absent / session_rejected / negotiation_failed /
        ice_failed — so a script can log "my network is broken" separately from "the robot is
        off" without parsing prose."""
        return self._status

    @property
    def info(self) -> RobotInfo | None:
        """The `ack` handshake: descriptor, ranges, watchdog profile. None until ready."""
        return self._info

    @property
    def alerts(self) -> dict[str, Alert]:
        """The latest operator alert per code (state, kept until the robot clears it). A script
        reads `alerts.get("task_jog_limit")`: active means the named arm's Cartesian jog has no
        IK solution at the held orientation, which is why it stopped short."""
        return dict(self._alerts)

    @property
    def telemetry(self) -> Telemetry | None:
        """The most recent telemetry frame, with the safety block merged forward (the robot
        sends `status` less often than the frame itself, so a bare frame must not read as
        "safety unknown")."""
        return self._telemetry

    @property
    def daemon_status(self) -> DaemonStatus | None:
        """Robot-side motion health. If this is offline, your control frames are being
        dropped and no amount of jogging will move anything."""
        return self._daemon

    @property
    def camera_layout(self) -> CameraLayout | None:
        """How to slice the single composited video track into per-camera tiles.

        None has TWO meanings and they are not interchangeable: the robot has one camera (so
        the whole frame is that camera), or no valid layout has arrived yet. A malformed
        layout is rejected rather than adopted, so this never goes from good to blank."""
        return self._layout

    def perceive(self) -> Perception | None:
        """The robot's latest world-state from its vision stack, or None if none has arrived.

        None is the common case and does NOT mean "nothing is in front of the robot": the
        detector may simply not be running. Use perception_age to tell a fresh read from a
        stale one — a policy that acts on a 30-second-old detection is acting on fiction."""
        return self._perception

    @property
    def perception_age(self) -> float | None:
        """Seconds since the last `perception` frame, or None if none has arrived.

        Measured on the monotonic clock, not the frame's ts_ns: that timestamp is the ROBOT's
        clock, so differencing it against ours would fold in clock skew."""
        if self._perception is None:
            return None
        return time.monotonic() - self._perception_at

    @property
    def policy_stream_status(self) -> PolicyStreamStatus | None:
        """The last `policy_stream_status` seen, or None if none has arrived.

        POLLING IS THE ONLY WAY to notice a dead stream. There is no unsolicited death
        notification — the robot's streamer can only answer a request, and its end-of-run
        result is discarded rather than pushed. A stream that dies mid-run (sink timeout,
        camera silence) is visible only by calling policy_stream("status")."""
        return self._policy

    @property
    def record_state(self) -> RecordState | None:
        """The last `record_status` seen, or None if no record verb has been issued yet.

        Every reply carries the WHOLE recording state rather than a delta, so this is a
        complete snapshot and a client that missed one frame is not left inconsistent."""
        return self._record_state

    def action_status(self, action_id: str) -> ActionStatus | None:
        """The latest verdict for one action_id, or None if none has arrived yet.

        For the fire-and-forget-then-poll shape: `action(..., wait=False)` with your own id,
        then poll. `action(wait=True)` is simpler when you can block. Only the most recent
        ACTION_HISTORY ids are retained, so poll while the action is live rather than
        auditing an old run from this."""
        return self._action_states.get(action_id)

    @staticmethod
    def next_action_id() -> str:
        """A fresh action_id for correlating a fire-and-forget `action` with its status."""
        return uuid.uuid4().hex[:12]

    @property
    def is_connected(self) -> bool:
        """The peer connection is up. NOT the same as "the robot will move": motion can be
        offline behind a perfectly healthy transport — check `daemon_status` for that."""
        return self._connected.is_set()

    # --- outbound: motion ------------------------------------------------------------------

    async def jog(self, payload: dict[str, Any], duration: float = 0.0, hz: float = JOG_HZ) -> None:
        """Send a velocity jog. With `duration`, streams it at `hz` for that long and then
        sends an explicit zero — the shape a script wants. With duration=0 it sends ONE
        frame, which the robot will act on for one watchdog window and then ramp down.

        Streaming is not an optimization: the robot treats silence as "the operator is
        gone" and stops. That is the dead-man behavior, so never try to hold a motion by
        sending a single frame and sleeping."""
        self._require_live("jog")
        if duration <= 0:
            self._send(protocol.control_jog(self._next_seq(), payload))
            return
        deadline = time.monotonic() + duration
        interval = 1.0 / max(1.0, hz)
        while time.monotonic() < deadline and not self._stopped:
            self._send(protocol.control_jog(self._next_seq(), payload))
            await asyncio.sleep(min(interval, max(0.0, deadline - time.monotonic())))
        self._send(protocol.control_jog(self._next_seq(), _zeroed(payload)))

    async def hold(self, ms: float) -> None:
        """Hold position for `ms` milliseconds while keeping the watchdog fed.

        This is the pause primitive a policy needs between commands. Plain
        `asyncio.sleep` is WRONG here: control-frame silence past the watchdog's
        t_stop_ms (500 ms LAN / 1000 ms WAN) puts the robot in safe_hold and DROPS
        all commanded intent — a stale target never self-resumes, so the move you
        commanded before the sleep quietly dies. hold() streams an empty jog at
        JOG_HZ instead: an explicit all-stop for rate motion that leaves latched
        `action` targets in place (the robot pins that: a zero jog must not cancel
        an action), so the arm keeps holding pose while the dead-man clock is fed.

        Like jog(), this owns the repetition for its duration — do not run it
        concurrently with set_jog()."""
        await self.jog({}, duration=ms / 1000.0)

    def _require_live(self, verb: str) -> None:
        """strict-mode gate: motion must never command into the void undetected.

        Raises only in strict mode, and only on the two KNOWN-dead states: the
        session is not connected (frames would be silently dropped client-side) or
        the robot has said its motion stack is down (daemon_status.online=False —
        frames arrive and are silently dropped robot-side). A daemon_status that
        simply hasn't arrived yet (None) passes: the first commands of a session
        race the first status frame, and "unknown" is not "known dead"."""
        if not self._strict:
            return
        if self._stopped or not self.is_connected:
            raise TeleopError(f"{verb}: session is not connected (strict mode)")
        daemon = self._daemon
        if daemon is not None and not daemon.online:
            raise TeleopError(
                f"{verb}: robot motion stack is offline (strict mode): "
                f"{getattr(daemon, 'detail', '') or 'daemon_status.online=false'}"
            )

    def _require_connected(self, verb: str) -> None:
        """strict-mode gate for the BRIDGE-side verbs: policy_stream, record, video, call.

        Connection only — deliberately NOT daemon_status. Those verbs are served by the
        bridge in front of the motion daemon, so they work perfectly well while motion is
        offline: you can poll a running policy stream on a robot whose arms are disabled.
        Gating them on motion health would make strict mode refuse valid operations, which is
        worse than not having the gate."""
        if not self._strict:
            return
        if self._stopped or not self.is_connected:
            raise TeleopError(f"{verb}: session is not connected (strict mode)")

    def set_jog(self, payload: dict[str, Any] | None) -> None:
        """Set the continuously streamed jog — the keyboard-held model.

        THIS SDK DOES THE RESENDING FOR YOU. A background task repeats the payload at JOG_HZ
        until you change it or clear it with set_jog(None), which sends one explicit zero
        frame. You do not need to run your own timer to keep the watchdog fed, and you should
        not: two loops racing means the robot sees whichever won.

        That is worth stating plainly because the rule elsewhere in these docs — "resend
        inside t_warn_ms or the robot stops" — describes the WIRE, not this method. It applies
        to you only if you drive the channel yourself via protocol.control_jog().

        Three entry points, and the difference is who owns the repetition:
            jog(payload, duration=…)  this SDK repeats, for a fixed time, then zeroes
            set_jog(payload)          this SDK repeats, indefinitely, until you clear it
            protocol.control_jog(…)   YOU repeat, inside t_warn_ms, or the robot stops

        Use set_jog for interactive drivers, jog() for scripts."""
        if payload is not None:
            self._require_live("set_jog")
        self._jog_payload = payload
        if payload is None:
            return
        if self._jog_task is None or self._jog_task.done():
            self._jog_task = self._spawn(self._jog_loop())

    async def stop_jog(self) -> None:
        """Stop the streaming jog and send a zero frame."""
        last = self._jog_payload
        self._jog_payload = None
        if self._jog_task is not None:
            self._jog_task.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await self._jog_task
            self._jog_task = None
        if last is not None and self._control is not None:
            with contextlib.suppress(Exception):
                self._send(protocol.control_jog(self._next_seq(), _zeroed(last)))

    async def _jog_loop(self) -> None:
        interval = 1.0 / JOG_HZ
        while not self._stopped:
            payload = self._jog_payload
            if payload is None:
                return
            self._send(protocol.control_jog(self._next_seq(), payload))
            await asyncio.sleep(interval)

    async def action(
        self, targets: dict[str, float], wait: bool = False, timeout: float = 10.0
    ) -> ActionStatus | None:
        """Command absolute joint targets ("<motor>.pos" -> value in norm_mode units).

        With wait=True this attaches an action_id and awaits a TERMINAL verdict — done,
        clamped, blocked or timeout. The intermediate "accepted" and "active" frames are not
        it: "accepted" only means the robot validated the target. Check `.succeeded` for
        "reached what I asked for"; `.done` is true for clamped and blocked too.
        In strict mode this raises up front when the session is disconnected or the robot's
        motion stack is offline, instead of timing out against a robot that never heard you.

        The timeout here is the CLIENT's patience. The robot runs its own per-action deadline
        and answers "timeout" when it expires, so a TeleopError from this call means no reply
        arrived at all — a dead channel or an offline motion stack — not a slow move."""
        self._require_live("action")
        if not wait:
            self._send(protocol.control_action(self._next_seq(), targets))
            return None
        action_id = uuid.uuid4().hex[:12]
        future: asyncio.Future[ActionStatus] = asyncio.get_running_loop().create_future()
        self._pending_actions[action_id] = future
        self._send(protocol.control_action(self._next_seq(), targets, action_id))

        # Feed the watchdog while the arm PHYSICALLY TRAVELS. One frame then
        # silence starves the robot's dead-man past t_stop (500 ms LAN / 1 s
        # WAN): it drops the latched target mid-flight and answers "timeout"
        # for any move slower than that — which is MOST real arm moves.
        # Hardware-found 2026-08-22, first live agent0 run: the first slow
        # untuck move died at exactly the WAN t_stop. An empty jog is the
        # robot-pinned keep-alive that cancels nothing (same one hold() uses).
        async def _feed() -> None:
            interval = 1.0 / JOG_HZ
            while True:
                await asyncio.sleep(interval)
                self._send(protocol.control_jog(self._next_seq(), {}))

        feeder = self._spawn(_feed())
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            raise TeleopError(
                f"no action_status for {action_id} within {timeout:.0f}s "
                f"(daemon status: {self._daemon.state if self._daemon else 'unknown'})"
            ) from None
        finally:
            feeder.cancel()
            self._pending_actions.pop(action_id, None)

    async def goto_pose(self, side: str, position_m: list[float],
                        orientation_xyzw: list[float] | None = None,
                        wait: bool = True,
                        timeout: float = 15.0) -> ActionStatus | None:
        """Alias for pose() with await-the-move defaults (wait=True, a
        patience sized for real arm travel). Kept for callers written against
        the pre-0b52e81 name; new code calls pose() directly."""
        return await self.pose(side, position_m, orientation_xyzw,
                               wait=wait, timeout=timeout)

    async def pose(
        self,
        side: str,
        position_m: list[float] | tuple[float, ...],
        orientation_xyzw: list[float] | tuple[float, ...] | None = None,
        wait: bool = False,
        timeout: float = 10.0,
    ) -> ActionStatus | None:
        """Command an absolute Cartesian pose for one arm's gripper TCP (metres, in
        base_footprint). The robot solves IK on-board — the wire never carries joint
        solutions — and tracks the result through the same latch `action` uses: a zero jog
        does not cancel it, the watchdog drops it on control silence.

        Capability-gated: this raises TeleopError when the robot EXPLICITLY does not
        advertise `pose_targets` — a robot without it silently ignores the payload, and
        silently accepting reads as a hung move. An ack predating capabilities entirely
        (supports() is None) is allowed through: probe-and-see is the legacy contract.

        Failure is a modelled reply on the awaited status, not an exception: `blocked`
        with reason "no_ik_solution" (for a FULL pose, not retriable at this lift
        height; position-only failures are wrist-dependent — retry with an explicit
        orientation), "ik_timeout" (worth retrying), "limit:<joint>", "singularity",
        "collision", "lift_moved" (the lift moved — re-send to re-solve at the new
        height), "frame:<name>", "config_jump" (a numerical-IK configuration flip;
        split the move into waypoints), "superseded" (a newer pose or an operator jog
        took the arm), or `timeout` with "ik_no_reply" (solver never answered; retry).
        `reason` is an OPEN string — render unknown values verbatim, never fail on one.
        The intermediate "active" frame means solved-and-tracking; `.done` stays False
        until a terminal state, and `.succeeded` is the "reached it" check.

        With wait=True the empty-jog keep-alive streams for the whole await —
        see the comment in action(); a pose move is exactly the shape that
        starves the dead-man (one frame, then seconds of physical travel)."""
        self._require_live("pose")
        info = self._info
        if info is not None and info.supports("pose_targets") is False:
            raise TeleopError(
                "this robot does not advertise the pose_targets capability — "
                "a pose frame would be silently ignored")
        if not wait:
            self._send(protocol.control_pose(
                self._next_seq(), side, position_m, orientation_xyzw))
            return None
        action_id = uuid.uuid4().hex[:12]
        future: asyncio.Future[ActionStatus] = asyncio.get_running_loop().create_future()
        self._pending_actions[action_id] = future
        self._send(protocol.control_pose(
            self._next_seq(), side, position_m, orientation_xyzw, action_id))

        # Same dead-man arithmetic as action(wait=True): the single pose frame
        # latches a target the arm then takes SECONDS to reach, and silence
        # past t_stop (500 ms LAN / 1 s WAN) makes the watchdog drop it
        # mid-flight — the move dies as a phantom "timeout". The empty jog is
        # the robot-pinned keep-alive that commands nothing and, per the
        # gateway contract, does not cancel a pose latch.
        async def _feed() -> None:
            interval = 1.0 / JOG_HZ
            while True:
                await asyncio.sleep(interval)
                self._send(protocol.control_jog(self._next_seq(), {}))

        feeder = self._spawn(_feed())
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            raise TeleopError(
                f"no action_status for pose {action_id} within {timeout:.0f}s "
                f"(daemon status: {self._daemon.state if self._daemon else 'unknown'})"
            ) from None
        finally:
            feeder.cancel()
            self._pending_actions.pop(action_id, None)

    def estop(self) -> None:
        """Latch E-STOP. Motion stays blocked until reset_latch(). Deliberately synchronous
        and un-awaited: it must not be able to block behind anything.

        Raises TeleopError in EVERY mode — not just strict — when the frame could not be
        handed to an open channel. Ordinary verbs drop silently on a dead channel because
        the watchdog makes the drop meaningless; an E-STOP that went nowhere is the one
        drop a caller must not be able to mistake for success — they need to reach for
        the physical button instead. The check is a local readyState read, so this still
        cannot block. Delivery is not execution: the channel is lossy and the robot drops
        command frames without reply while its motion stack is down — an unattended caller
        should use estop_confirmed()."""
        if not self._send(protocol.command("estop")):
            raise TeleopError(
                "estop: control channel is not open — the frame went NOWHERE. This session "
                "cannot stop the robot; use the physical E-STOP or the robot's face button."
            )

    async def estop_confirmed(self, timeout: float = 5.0) -> None:
        """estop(), then await the robot REPORTING the latch in telemetry.

        Closes the two drop paths estop() cannot see: the channel is unreliable by design
        (a sent frame can still vanish in flight) and the robot drops command frames with
        no reply while its motion stack is down. Confirmation is OBSERVED STATE, not an
        ack — the safety block rides telemetry at ~5 Hz, so a real latch is visible well
        inside the default timeout. Raises TeleopError when no latch is seen in time, and
        the only safe reading of that is "the robot is NOT stopped".

        Only a report observed AFTER the send counts. The cached merged frame is
        deliberately not consulted: _merge_telemetry carries the safety block forward, so
        a stale "latched" from minutes ago — telemetry stalled, latch since cleared at the
        robot — would confirm an estop that went nowhere."""
        latched: asyncio.Future[None] = asyncio.get_running_loop().create_future()

        def _check(frame: Any) -> None:
            if getattr(frame, "safety", None) == "latched" and not latched.done():
                latched.set_result(None)

        # Subscribed BEFORE the send, so a fast robot cannot reply into the gap.
        unsubscribe = self.on("telemetry", _check)
        try:
            self.estop()
            await asyncio.wait_for(latched, timeout)
        except TimeoutError:
            raise TeleopError(
                f"estop sent but the robot never reported the latch within {timeout:.1f}s — "
                "assume it is NOT stopped (motion stack down, or the frame was lost)"
            ) from None
        finally:
            unsubscribe()

    def reset_latch(self) -> None:
        """Clear a latched E-STOP, re-enabling motion. The counterpart to estop().

        Only a LATCH needs this. `safe_hold` — the watchdog's response to control-frame
        silence — clears itself the moment frames resume, so calling this for a safe_hold is
        unnecessary. Check `telemetry.safety` to tell them apart."""
        self._send(protocol.command("reset_latch"))

    def set_armed(self, on: bool) -> None:
        """Arm or disarm the arm buses. Parity with @nori/sdk's setArmed.

        FIRE-AND-FORGET, AND THE REQUEST IS NOT THE STATE. Arming spawns the
        gateway's ownership keeper and walks the arm buses inactive -> active,
        which takes TENS OF SECONDS on an A3. The truthful answer comes back on
        `daemon_status.armed`; wait for that rather than assuming this call
        worked. A robot without arming support ignores the verb and never
        reports `armed` at all.

        ONE SESSION AT A TIME. The gateway serves a single WebRTC session and
        the keeper it spawns lives with the session that armed. So a robot
        cannot be armed by one client and driven by another — whoever drives
        must arm. Discovered the hard way: an app session holding the room made
        an SDK session fail its handshake with `robot_absent` while the robot
        was neither absent nor offline, merely occupied.
        """
        self._send(protocol.command("arm" if on else "disarm"))

    def reset_arm(self, arm: str) -> None:
        """Clear one arm's latch/target state ("left_arm" / "right_arm").

        Narrower than reset_latch(): this clears a per-arm stall or target, not a session-wide
        E-STOP. Note it rides the `control` frame rather than `command`."""
        self._send(protocol.control_reset(arm))

    # --- outbound: video / recording -------------------------------------------------------

    def set_video_bitrate(self, kbps: int) -> None:
        """Ask the robot's encoder for a target bitrate. It applies its own thermal/load
        ceiling on top, so this is a request, not a setting."""
        self._send(protocol.video_bitrate(kbps))

    def set_video_paused(self, paused: bool) -> None:
        """Pause or resume the robot's video encoder, to save power and bandwidth.

        The robot defaults to flowing, so only send this when you want it paused. Video is
        independent of control: pausing it does not affect motion, telemetry or the watchdog."""
        self._send(protocol.video_state(paused))

    async def record(
        self,
        action: protocol.RecordVerb,
        task: str = "",
        timeout: float = 10.0,
        *,
        tags: Iterable[str] | None = None,
        outcome: protocol.RecordOutcome | None = None,
        notes: str | None = None,
    ) -> RecordState:
        """Issue one dataset-recording verb and await its `record_status`.

        `tags` (episode_start) are stored with the episode and can select recorder behaviour:
        "aspire" gives an agent take the long action-silence window. `outcome` and `notes`
        (episode_stop) label the take; with no `outcome` the robot stores success, so a client
        that keeps failed takes must say so. A robot older than these fields ignores them.

        This is the LEGACY, uncorrelated path that every robot understands: it sends no
        request_id and resolves the NEXT uncorrelated status frame, so do not issue record
        verbs concurrently from two tasks. On an A3 robot prefer `record_confirmed()`, which
        correlates and retries; the review verbs (episode_keep / episode_reject) need it."""
        if action in ("episode_keep", "episode_reject"):
            raise TeleopError(
                f"record {action!r} needs the episode_id and a correlated request: "
                "use record_confirmed(action, episode_id=...)"
            )
        extra: dict[str, Any] = {}
        if tags is not None:
            extra["tags"] = list(tags)
        if outcome is not None:
            extra["outcome"] = outcome
        if notes is not None:
            extra["notes"] = notes
        # Build first: a ValueError must not leave a waiter behind to steal the next reply.
        frame = protocol.record(action, task, **extra)
        future: asyncio.Future[RecordState] = asyncio.get_running_loop().create_future()
        self._record_waiters.append(future)
        self._send(frame)
        try:
            state = await asyncio.wait_for(future, timeout)
        except TimeoutError:
            with contextlib.suppress(ValueError):
                self._record_waiters.remove(future)
            raise TeleopError(f"no record_status for {action!r} within {timeout:.0f}s") from None
        if not state.ok:
            raise TeleopError(f"record {action!r} refused: {state.error or 'no reason given'}")
        return state

    async def record_confirmed(
        self,
        action: protocol.RecordVerb,
        task: str = "",
        timeout: float = 10.0,
        *,
        episode_id: str | None = None,
        review_required: bool | None = None,
        stereo: bool | None = None,
        tags: Iterable[str] | None = None,
        outcome: protocol.RecordOutcome | None = None,
        notes: str | None = None,
    ) -> RecordState:
        """A correlated recording verb (A3 gateways): sent with a fresh request_id, resent with
        the SAME id until the robot answers, and completed only by a reply that echoes it.

        Use this for the opt-in review flow: `episode_start(review_required=True)` holds the
        stopped take; `episode_keep` / `episode_reject` resolve it and need the `episode_id`
        the robot returned. Check `review_supported` (from `review_status`) first. A robot
        that does not echo request_ids (L2, older A3) never completes this: use `record()`.

        Raises RobotUnreachable when no correlated reply arrives within `timeout` (query
        review_status after reconnecting to recover the outcome) and TeleopError when the
        robot refuses."""
        if action in ("episode_keep", "episode_reject") and not episode_id:
            raise TeleopError(f"record {action!r} needs the episode_id of the take")
        if self._record_correlates is False:
            raise TeleopError(
                f"record_confirmed({action!r}): this robot does not echo request ids on "
                "record_status; use record()"
            )
        self._require_connected(f"record_confirmed({action!r})")
        extra: dict[str, Any] = {}
        if episode_id is not None:
            extra["episode_id"] = episode_id
        if review_required is not None:
            extra["review_required"] = review_required
        if stereo is not None:
            extra["stereo"] = stereo
        if tags is not None:
            extra["tags"] = list(tags)
        if outcome is not None:
            extra["outcome"] = outcome
        if notes is not None:
            extra["notes"] = notes
        request_id = str(uuid.uuid4())
        frame = protocol.record(action, task, request_id=request_id, **extra)
        future: asyncio.Future[RecordState] = asyncio.get_running_loop().create_future()
        self._record_confirmed[request_id] = future
        try:
            if not self._send(frame):
                raise RobotUnreachable(f"record {action!r}: control channel is not open")
            try:
                if self._record_correlates:
                    # Known to dedupe by id: resend the same frame until it is answered.
                    state = await self._await_reply(future, frame, timeout)
                else:
                    # Not yet known: send once. A resend could run the verb twice.
                    state = await asyncio.wait_for(asyncio.shield(future), timeout)
            except TimeoutError:
                raise RobotUnreachable(
                    f"record {action!r}: no correlated reply within {timeout:.0f}s"
                ) from None
        finally:
            self._record_confirmed.pop(request_id, None)
        if not state.ok:
            raise TeleopError(f"record {action!r} refused: {state.error or 'no reason given'}")
        return state

    # --- raw camera stills -------------------------------------------------------------------

    def _ingest_frame_chunk(self, obj: dict[str, Any]) -> None:
        w = self._frame_waiters.get(str(obj.get("request_id") or ""))
        if w is None:
            return  # a late chunk for a request that already finished
        if obj.get("ok") is False:
            w["error"] = str(obj.get("error") or "frame refused")
        else:
            i, n, data = obj.get("i"), obj.get("n"), obj.get("data")
            if isinstance(i, int) and isinstance(n, int) and isinstance(data, str) and 0 <= i < n:
                w["n"] = n
                w["chunks"][i] = data
                w["camera"] = obj.get("camera")
                for key in ("stamp_ns", "received_ns", "served_ns"):
                    value = obj.get(key)
                    if isinstance(value, int) and not isinstance(value, bool) and value > 0:
                        w["times"][key] = value
        w["event"].set()

    async def snapshot_raw(self, camera: str = "overhead", *, timeout: float = 10.0, rounds: int = 4) -> bytes:
        """The JPEG bytes of `snapshot_raw_frame`, for a caller that does not need its capture times."""
        return (await self.snapshot_raw_frame(camera, timeout=timeout, rounds=rounds)).jpeg

    async def snapshot_raw_frame(self, camera: str = "overhead", *, timeout: float = 10.0, rounds: int = 4) -> RawFrame:
        """One FULL-resolution still of `camera`: the robot's newest raw camera JPEG and its capture times, over the
        control channel (robot verb `frame`, 2026-11-02). Unlike snapshot(), this is not a tile of the
        H.264 composite -- it is what the camera produced (1005's overhead: the 1280x480 side-by-side
        stereo pair). The reply comes in small chunks because the channel is unreliable and unordered;
        chunks still missing after each round are re-requested by index (the robot serves the SAME
        frame for the request_id). Raises TeleopError when the robot refuses or the chunks never all
        arrive within `timeout`."""
        import base64
        import uuid

        rid = str(uuid.uuid4())
        w: dict[str, Any] = {"chunks": {}, "n": None, "error": None, "event": asyncio.Event(), "camera": camera,
                             "times": {}}
        self._frame_waiters[rid] = w
        deadline = time.monotonic() + timeout
        per_round = max(0.5, timeout / max(1, rounds))
        try:
            if not self._send(protocol.frame(camera, rid)):
                raise TeleopError("no control channel: cannot request a frame")
            while True:
                round_end = min(deadline, time.monotonic() + per_round)
                while time.monotonic() < round_end:
                    if w["error"]:
                        raise TeleopError(f"frame {camera!r} refused: {w['error']}")
                    if w["n"] is not None and len(w["chunks"]) == w["n"]:
                        b64 = "".join(w["chunks"][i] for i in range(w["n"]))
                        return RawFrame(base64.b64decode(b64), camera, **w["times"])
                    w["event"].clear()
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(w["event"].wait(), max(0.01, round_end - time.monotonic()))
                if time.monotonic() >= deadline:
                    got = len(w["chunks"]); n = w["n"]
                    raise TeleopError(f"frame {camera!r}: {got}/{n if n is not None else '?'} chunks within {timeout:.0f}s")
                # re-request what is missing (or everything, if not even one chunk arrived)
                want = None if w["n"] is None else [i for i in range(w["n"]) if i not in w["chunks"]]
                self._send(protocol.frame(camera, rid, want))
        finally:
            self._frame_waiters.pop(rid, None)

    # --- outbound: policy stream / leader / call --------------------------------------------

    async def policy_stream(
        self, action: str, timeout: float = 10.0, **extra: Any
    ) -> PolicyStreamStatus:
        """Drive the robot's policy streamer and await its reply.

            await robot.policy_stream("start", dest="laptop")
            status = await robot.policy_stream("status")     # the ONLY way to check liveness

        Replies carry no correlation id, so this resolves the NEXT status frame — do not issue
        policy_stream verbs concurrently from two tasks.

        There is NO unsolicited death notification: the streamer can only answer a request and
        its end-of-run result is discarded rather than pushed. A stream that dies mid-run (sink
        timeout, camera silence) is observable only by polling "status". Do not build a loop
        that waits for a failure frame — it never arrives.

        Unlike record(), an `ok: false` reply is RETURNED rather than raised: for this verb a
        refusal is ordinary state a caller inspects (a stream that is not running answers
        ok:false to "status" routinely), not an error.

        Needs capability `policy_stream`. The A3 gateway does not implement the verb and does
        not advertise it, so on A3 this raises TeleopError at once instead of waiting out the
        timeout."""
        info = self._info
        if info is not None and info.supports("policy_stream") is False:
            raise TeleopError(
                f"policy_stream {action!r}: this robot does not advertise the policy_stream "
                "capability"
            )
        self._require_connected(f"policy_stream({action!r})")
        # Build first: a ValueError must not leave a waiter behind to steal the next reply.
        frame = protocol.policy_stream(action, **extra)
        future: asyncio.Future[PolicyStreamStatus] = (
            asyncio.get_running_loop().create_future()
        )
        self._policy_waiters.append(future)
        self._send(frame)
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            with contextlib.suppress(ValueError):
                self._policy_waiters.remove(future)
            raise TeleopError(
                f"no policy_stream_status for {action!r} within {timeout:.0f}s"
            ) from None

    # --- outbound: named navigation ---------------------------------------------------------

    async def _navigation_request(
        self,
        action: protocol.NavigationAction,
        *,
        name: str | None = None,
        goal_id: str | None = None,
        timeout: float = 5.0,
        capability: str = "named_navigation",
        **fields: Any,
    ) -> NavigationStatus:
        self._require_capability(capability, f"navigation {action!r}")
        self._require_connected(f"navigation({action!r})")
        request_id = str(uuid.uuid4())
        frame = protocol.navigation(
            action, request_id, name=name, goal_id=goal_id, **fields
        )
        future: asyncio.Future[NavigationStatus] = asyncio.get_running_loop().create_future()
        self._navigation_waiters[request_id] = future
        try:
            if not self._send(frame):
                raise RobotUnreachable(
                    f"navigation {action!r}: control channel is not open", self._navigation
                )
            try:
                return await self._await_reply(future, frame, timeout)
            except TimeoutError:
                raise RobotUnreachable(
                    f"navigation {action!r}: no reply within {timeout:.0f}s",
                    self._navigation,
                    goal_id=goal_id,
                ) from None
        finally:
            self._navigation_waiters.pop(request_id, None)

    def _require_capability(self, capability: str, what: str) -> None:
        info = self._info
        if info is not None and info.supports(capability) is False:
            raise TeleopError(
                f"{what}: this robot does not advertise the {capability} capability"
            )

    async def _await_reply(
        self, future: asyncio.Future[_Reply], frame: dict[str, Any], timeout: float
    ) -> _Reply:
        """Await a correlated reply, re-sending the SAME frame until it lands.

        See REQUEST_RETRY_S: the retry is what makes a one-shot command survive a dropped
        frame, and it is safe only because the request_id never changes."""
        deadline = time.monotonic() + timeout
        while True:
            remaining = deadline - time.monotonic()
            if remaining <= 0.0:
                if future.done():
                    return future.result()
                raise TimeoutError
            try:
                return await asyncio.wait_for(
                    asyncio.shield(future), min(REQUEST_RETRY_S, remaining)
                )
            except TimeoutError:
                if future.done():
                    return future.result()
                self._send(frame)

    async def list_waypoints(self, timeout: float = 5.0) -> NavigationStatus:
        """List the destinations saved against the robot's ACTIVE map."""
        return await self._navigation_request("list_waypoints", timeout=timeout)

    async def remember_waypoint(self, name: str, timeout: float = 5.0) -> NavigationStatus:
        """Save the robot's current localized pose under `name`. Reusing a name replaces it
        (the reply's `replaced` says which happened). Refused while a goal is active."""
        return await self._navigation_request("remember_waypoint", name=name, timeout=timeout)

    async def delete_waypoint(
        self,
        name: str,
        timeout: float = 5.0,
        *,
        expected_saved_at_unix: float | None = None,
    ) -> NavigationStatus:
        """Delete a saved destination. Refused while a goal is active.

        `expected_saved_at_unix`: the `saved_at_unix` you last saw for it. The robot then
        refuses the delete if someone changed the waypoint since."""
        return await self._navigation_request(
            "delete_waypoint",
            name=name,
            timeout=timeout,
            expected_saved_at_unix=expected_saved_at_unix,
        )

    # --- outbound: the saved map, waypoints by pose, trips to a point -----------------------
    #
    # Capability `navigation_map` (the map, waypoint poses and edits) and
    # `navigation_goal_pose` (navigate_to_pose). Poses are metres and radians in the saved
    # map's frame (types.MapPoint). The robot validates every pose against its map: it keeps
    # it, moves it a short distance to keep clear of obstacles (the reply carries the pose it
    # used, `ok` stays True and `.adjusted` is True), or refuses it (`ok=False`).
    # `map_sha256` is the fingerprint of the map the pose was placed on; the robot refuses it
    # once that is no longer its active map, so fetch the map again and re-place.

    @staticmethod
    def _pose_fields(
        what: str, x: float, y: float, yaw: float | None, map_sha256: str
    ) -> dict[str, Any]:
        """Validated pose fields for a navigation frame.

        Fails HERE, before anything is sent, on what the robot would refuse anyway: a
        value that is not a real number (bools are not), NaN or infinity, a point beyond
        the protocol's bounds, or a map fingerprint that is not 64 hex characters. The yaw
        is wrapped into (-pi, pi]."""
        fields: dict[str, Any] = {}
        for key, value in (("x", x), ("y", y), ("yaw", yaw)):
            if value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, (numbers.Real, Decimal)):
                raise TypeError(f"{what}: {key} must be a number")
            number = float(value)
            if not math.isfinite(number):
                raise ValueError(f"{what}: {key} must be finite")
            if key == "yaw":
                number = math.atan2(math.sin(number), math.cos(number))
            elif abs(number) > _POSE_LIMIT_M:
                raise ValueError(f"{what}: {key} is beyond {_POSE_LIMIT_M:g} m")
            fields[key] = number
        if (
            not isinstance(map_sha256, str)
            or len(map_sha256) != 64
            or any(character not in "0123456789abcdef" for character in map_sha256)
        ):
            raise ValueError(
                f"{what}: map_sha256 must be the 64-character fingerprint of the map the "
                "pose was placed on (NavigationMap.map_sha256)"
            )
        fields["map_sha256"] = map_sha256
        return fields

    async def remember_waypoint_at(
        self,
        name: str,
        x: float,
        y: float,
        yaw: float,
        map_sha256: str,
        *,
        timeout: float = 5.0,
    ) -> NavigationStatus:
        """Save a waypoint at a pose on the map (not where the robot stands). It is stored
        as "placed" and unverified until the robot reaches it. Reusing a name replaces that
        waypoint (the reply's `replaced` says so). Does not move the robot."""
        fields = self._pose_fields("remember_waypoint_at", x, y, yaw, map_sha256)
        return await self._navigation_request(
            "remember_waypoint_at",
            name=name,
            timeout=timeout,
            capability="navigation_map",
            **fields,
        )

    async def move_waypoint(
        self,
        name: str,
        x: float,
        y: float,
        yaw: float,
        map_sha256: str,
        *,
        timeout: float = 5.0,
        expected_saved_at_unix: float | None = None,
    ) -> NavigationStatus:
        """Move a waypoint to a pose on the map. It becomes "placed" and unverified. Refused
        for the waypoint a running trip is heading to. Does not move the robot."""
        fields = self._pose_fields("move_waypoint", x, y, yaw, map_sha256)
        return await self._navigation_request(
            "move_waypoint",
            name=name,
            timeout=timeout,
            capability="navigation_map",
            expected_saved_at_unix=expected_saved_at_unix,
            **fields,
        )

    async def rename_waypoint(
        self,
        name: str,
        new_name: str,
        map_sha256: str,
        *,
        timeout: float = 5.0,
        expected_saved_at_unix: float | None = None,
    ) -> NavigationStatus:
        """Rename a waypoint. Refused when another waypoint on the map has the new name
        (names match case-insensitively)."""
        fields = self._pose_fields("rename_waypoint", 0.0, 0.0, None, map_sha256)
        return await self._navigation_request(
            "rename_waypoint",
            name=name,
            timeout=timeout,
            capability="navigation_map",
            new_name=new_name,
            map_sha256=fields["map_sha256"],
            expected_saved_at_unix=expected_saved_at_unix,
        )

    async def navigate_to_pose(
        self,
        x: float,
        y: float,
        map_sha256: str,
        *,
        yaw: float | None = None,
        timeout: float = START_TIMEOUT_S,
    ) -> NavigationStatus:
        """Start ONE Nav2 goal to a point on the saved map. **This moves the robot.**

        The same trip as navigate_to_waypoint() in every other respect: it returns when the
        robot ACKNOWLEDGES the request, the reply's `goal_id` goes to await_navigation(), and
        cancel_navigation() stops it. The reply's `state` is usually "starting" or
        "preparing", and a robot whose navigation was not running can stay in "preparing"
        for one to three minutes before it moves.

        `yaw` is keyword-only. Without it the robot ends facing the way it travelled, and
        the reply's `goal_pose.yaw` is a placeholder until the goal is actually sent. The
        reply's `goal_pose` position is where the robot will go, which can be up to 0.30 m
        from the point asked for when that was too close to an obstacle (`.adjusted`).

        Calling this (or navigate_to_waypoint) again while YOUR trip is running replaces it:
        the old goal ends "canceled" with error "replaced by a new goal". The robot can also
        refuse the replacement ("try again in a moment") while the earlier trip is still
        starting or being canceled: check `ok`. Another session's trip is never replaced;
        that request is refused.

        If this raises RobotUnreachable the request may still have been delivered: the
        exception's `goal_id` is the goal to cancel or await.

        Keep the robot in sight and its path clear."""
        fields = self._pose_fields("navigate_to_pose", x, y, yaw, map_sha256)
        return await self._navigation_request(
            "start_pose",
            goal_id=str(uuid.uuid4()),
            timeout=timeout,
            capability="navigation_goal_pose",
            **fields,
        )

    async def get_navigation_map(
        self,
        *,
        map_sha256: str | None = None,
        timeout: float = _MAP_TOTAL_S,
        idle_timeout: float = _MAP_IDLE_S,
    ) -> NavigationMap:
        """Fetch the robot's active saved map.

        It arrives as many small frames and is rebuilt here. The last map fetched is kept:
        pass `map_sha256` (every NavigationStatus carries the active map's) to get it back
        without asking the robot, or even being connected, when it is still that map.

        `timeout` bounds the whole call. `idle_timeout` is how long the link may stay silent
        (no NEW chunk) before the map is asked for once more; an earlier request that then
        comes back to life still counts.

        Raises TeleopError when the robot refuses (no map saved, unreadable) or sends a map
        that cannot be rebuilt, and RobotUnreachable when the transfer does not complete in
        time. RobotUnreachable is a TeleopError: catch it first. Never returns a partial
        map."""
        self._require_capability("navigation_map", "navigation 'get_map'")
        cached = self._navigation_map
        if map_sha256 and cached is not None and cached.map_sha256 == map_sha256:
            return cached
        self._require_connected("navigation('get_map')")
        fetch: dict[str, Any] = {
            "event": asyncio.Event(), "error": None, "closed": False,
            "transfers": {}, "done": None, "progress": 0,
        }
        deadline = time.monotonic() + timeout
        frames: list[dict[str, Any]] = []
        try:
            for attempt in range(2):
                request_id = str(uuid.uuid4())
                frame = protocol.navigation("get_map", request_id)
                frames.append(frame)
                fetch["transfers"][request_id] = {"chunks": {}, "n": None, "meta": None}
                self._map_waiters[request_id] = fetch
                if not self._send(frame):
                    raise RobotUnreachable(
                        "navigation 'get_map': control channel is not open", self._navigation
                    )
                quiet_until = time.monotonic() + idle_timeout
                while True:
                    if fetch["closed"]:
                        raise RobotUnreachable("navigation session closed", self._navigation)
                    if fetch["error"] is not None:
                        raise TeleopError(f"navigation 'get_map': {fetch['error']}")
                    if fetch["done"] is not None:
                        built = self._build_map(fetch["transfers"][fetch["done"]])
                        self._navigation_map = built
                        return built
                    now = time.monotonic()
                    if now >= deadline:
                        raise RobotUnreachable(
                            f"navigation 'get_map': not complete after {timeout:.0f}s",
                            self._navigation,
                        )
                    if now >= quiet_until:
                        break  # silent for too long: ask once more, or give up
                    seen = fetch["progress"]
                    fetch["event"].clear()
                    # Re-checked after clear(): a chunk that landed just before it is
                    # not lost.
                    if fetch["progress"] == seen and fetch["done"] is None and not (
                        fetch["closed"] or fetch["error"]
                    ):
                        with contextlib.suppress(TimeoutError):
                            await asyncio.wait_for(
                                fetch["event"].wait(),
                                min(REQUEST_RETRY_S, quiet_until - now, deadline - now),
                            )
                    if fetch["progress"] != seen:
                        quiet_until = time.monotonic() + idle_timeout
                    elif fetch["transfers"][request_id]["n"] is None:
                        # Nothing of this request has landed yet: re-send the SAME
                        # frame (the robot answers each id once).
                        self._send(frame)
                if attempt == 1:
                    break
            raise RobotUnreachable(
                f"navigation 'get_map': nothing new arrived for {idle_timeout:.0f}s, twice",
                self._navigation,
            )
        finally:
            for sent in frames:
                self._map_waiters.pop(sent["request_id"], None)

    @staticmethod
    def _build_map(waiter: dict[str, Any]) -> NavigationMap:
        meta = waiter["meta"]
        if meta is None:
            raise TeleopError("navigation 'get_map': the map's size and origin never arrived")
        try:
            png = base64.b64decode(
                "".join(waiter["chunks"][i] for i in range(waiter["n"])), validate=True
            )
        except (ValueError, KeyError) as error:
            raise TeleopError(f"navigation 'get_map': the map did not rebuild: {error}") from None
        expected = meta.get("bytes")
        if isinstance(expected, int) and expected and len(png) != expected:
            raise TeleopError(
                f"navigation 'get_map': rebuilt {len(png)} bytes, expected {expected}"
            )
        return NavigationMap(
            map_sha256=meta["map_sha256"],
            width=meta["width"],
            height=meta["height"],
            resolution=meta["resolution"],
            origin_x=meta["origin_x"],
            origin_y=meta["origin_y"],
            png=png,
        )

    def _ingest_map_chunk(self, obj: dict[str, Any]) -> None:
        request_id = str(obj.get("request_id") or "")
        fetch = self._map_waiters.get(request_id)
        if fetch is None:
            return  # a request this client gave up on
        transfer = fetch["transfers"][request_id]

        def fail(reason: str) -> None:
            fetch["error"] = reason
            fetch["event"].set()

        def whole(value: Any, low: int, high: int) -> bool:
            return isinstance(value, int) and not isinstance(value, bool) and low <= value <= high

        i, n, data = obj.get("i"), obj.get("n"), obj.get("data")
        if (
            not isinstance(n, int)
            or not isinstance(i, int)
            or not whole(n, 1, _MAP_MAX_CHUNKS)
            or not whole(i, 0, n - 1)
            or not isinstance(data, str)
            or not 1 <= len(data) <= _MAP_MAX_CHUNK_CHARS
            or (transfer["n"] is not None and transfer["n"] != n)
        ):
            fail("malformed navigation_map chunk")
            return
        transfer["n"] = n
        if i == 0:
            origin = obj.get("origin")
            sha, resolution = obj.get("map_sha256"), obj.get("resolution")
            width, height = obj.get("width"), obj.get("height")
            if (
                not isinstance(sha, str) or len(sha) != 64
                or not whole(width, 1, _MAP_MAX_SIDE)
                or not whole(height, 1, _MAP_MAX_SIDE)
                or not isinstance(resolution, (int, float))
                or isinstance(resolution, bool) or not resolution > 0
                or not isinstance(origin, dict)
                or not all(
                    isinstance(origin.get(axis), (int, float))
                    and not isinstance(origin.get(axis), bool)
                    for axis in ("x", "y")
                )
                or obj.get("format", "png") != "png"
            ):
                fail("navigation_map chunk 0 lacks the map's size or origin")
                return
            transfer["meta"] = {
                "map_sha256": sha, "width": width, "height": height,
                "resolution": float(resolution), "origin_x": float(origin["x"]),
                "origin_y": float(origin["y"]), "bytes": obj.get("bytes"),
            }
        if i in transfer["chunks"]:
            return  # a repeat is not progress: it must not keep a stalled fetch alive
        transfer["chunks"][i] = data
        fetch["progress"] += 1
        if len(transfer["chunks"]) == n:
            fetch["done"] = request_id
        fetch["event"].set()

    @property
    def navigation_map(self) -> NavigationMap | None:
        """The last map get_navigation_map() rebuilt, or None."""
        return self._navigation_map

    @property
    def map_pose(self) -> MapPose | None:
        """The last map pose received, or None (see configure_sensor_streams(pose_hz=))."""
        return self._map_pose

    async def navigate_to_waypoint(
        self, name: str, timeout: float = START_TIMEOUT_S
    ) -> NavigationStatus:
        """Start ONE Nav2 goal to a saved destination. **This moves the robot.**

        Returns as soon as the robot ACKNOWLEDGES the request -- not when the goal finishes.
        Pass the reply's `goal_id` to await_navigation() to wait for the outcome. An `ok=False`
        reply is returned, not raised: "no place named ...", another session owning the trip, and
        "software E-stop is active" are ordinary answers a caller inspects.

        The robot owns localization, active-map matching, motion safety and the single-goal
        rule. Keep the robot in sight and its path clear."""
        return await self._navigation_request(
            "start", name=name, goal_id=str(uuid.uuid4()), timeout=timeout
        )

    async def cancel_navigation(
        self, goal_id: str | None = None, timeout: float = 5.0
    ) -> NavigationStatus:
        """Cancel this session's active goal, optionally only if it matches `goal_id`.

        The robot refuses to cancel a goal owned by somebody else (a voice or local goal)."""
        return await self._navigation_request("cancel", goal_id=goal_id, timeout=timeout)

    async def get_navigation_status(self, timeout: float = 5.0) -> NavigationStatus:
        """Ask the robot for a fresh navigation snapshot."""
        return await self._navigation_request("status", timeout=timeout)

    @property
    def navigation_status(self) -> NavigationStatus | None:
        """The last navigation snapshot seen, or None if none has arrived.

        A late non-terminal snapshot for a goal already seen finishing is IGNORED for this
        cache, so a finished goal never appears to resume. Raw frames still reach `.on()` and
        `.stream()` subscribers in arrival order -- snapshots are self-contained and keyed by
        goal_id, so a subscriber that cares can order them itself."""
        return self._navigation

    async def await_navigation(
        self, goal_id: str, timeout: float = AWAIT_NAVIGATION_S
    ) -> NavigationStatus:
        """Wait for `goal_id` to reach a terminal state, without polling.

        Answers at once for a goal that already finished, including one that was replaced
        by a newer start before this was called (the last few finished goals are kept).
        The default allows for the one to three minutes a robot can spend getting ready.

        Raises RobotUnreachable if the timeout expires first -- which does NOT mean the goal
        stopped, only that it had not finished and reported so in time. The exception carries
        the robot's last snapshot on `.last_known`."""
        finished = self._navigation_finished.get(goal_id)
        if finished is not None:
            return finished
        current = self._navigation
        if current is not None and current.goal_id == goal_id and current.terminal:
            return current
        future: asyncio.Future[NavigationStatus] = asyncio.get_running_loop().create_future()
        previous = self._navigation_goal_waiters.get(goal_id)
        if previous is not None and not previous.done():
            previous.set_exception(
                RobotUnreachable(
                    f"await_navigation({goal_id!r}) replaced by a newer waiter",
                    self._navigation,
                )
            )
        self._navigation_goal_waiters[goal_id] = future
        try:
            return await asyncio.wait_for(future, timeout)
        except TimeoutError:
            raise RobotUnreachable(
                f"navigation goal {goal_id!r} did not finish within {timeout:.0f}s",
                self._navigation,
            ) from None
        finally:
            if self._navigation_goal_waiters.get(goal_id) is future:
                del self._navigation_goal_waiters[goal_id]

    # --- outbound: LiDAR / IMU streams ------------------------------------------------------

    async def configure_sensor_streams(
        self,
        *,
        lidar_hz: float | None = None,
        imu_hz: float | None = None,
        lidar_max_points: int | None = None,
        pose_hz: float | None = None,
        timeout: float = 5.0,
    ) -> SensorStreamStatus:
        """Turn the opt-in LiDAR/IMU/map-pose feeds on, off, or up. At least one setting is
        required.

        `pose_hz` (0-5, capability `navigation_map`) is the robot's pose on its saved map,
        delivered via `.on("map_pose")` or the `map_pose` property, only while the robot is
        localized on that map.

        Omitted settings keep their current robot-side value; a rate of 0 stops that feed.
        Bounds (revalidated on the robot): lidar_hz 0-10, imu_hz 0-50, lidar_max_points
        16-1440. Samples then arrive via `.on("lidar_scan")` / `.on("imu")` or the
        latest_* accessors. Keep rates only as high as the application needs -- these share
        the control channel with navigation and motion."""
        if lidar_hz is None and imu_hz is None and lidar_max_points is None and pose_hz is None:
            raise ValueError("configure_sensor_streams requires at least one setting")
        if pose_hz is not None:
            if not 0.0 <= pose_hz <= POSE_MAX_HZ:
                raise ValueError(f"pose_hz must be between 0 and {POSE_MAX_HZ:g}")
            self._require_capability("navigation_map", "sensor_stream pose_hz")
        if lidar_hz is not None and not 0.0 <= lidar_hz <= LIDAR_MAX_HZ:
            raise ValueError(f"lidar_hz must be between 0 and {LIDAR_MAX_HZ:g}")
        if imu_hz is not None and not 0.0 <= imu_hz <= IMU_MAX_HZ:
            raise ValueError(f"imu_hz must be between 0 and {IMU_MAX_HZ:g}")
        if lidar_max_points is not None and (
            isinstance(lidar_max_points, bool)
            or not isinstance(lidar_max_points, int)
            or not LIDAR_MIN_POINTS <= lidar_max_points <= LIDAR_MAX_POINTS
        ):
            raise ValueError(
                "lidar_max_points must be an integer between "
                f"{LIDAR_MIN_POINTS} and {LIDAR_MAX_POINTS}"
            )
        return await self._sensor_request(
            "configure",
            lidar_hz=lidar_hz,
            imu_hz=imu_hz,
            lidar_max_points=lidar_max_points,
            pose_hz=pose_hz,
            timeout=timeout,
        )

    async def get_sensor_stream_status(self, timeout: float = 5.0) -> SensorStreamStatus:
        """The effective stream settings and whether ROS currently sees a publisher on each
        topic. A fresh sample, not this reply, is the authoritative liveness signal."""
        return await self._sensor_request("status", timeout=timeout)

    async def _sensor_request(
        self,
        action: protocol.SensorStreamAction,
        *,
        lidar_hz: float | None = None,
        imu_hz: float | None = None,
        lidar_max_points: int | None = None,
        pose_hz: float | None = None,
        timeout: float = 5.0,
    ) -> SensorStreamStatus:
        info = self._info
        if info is not None and info.supports("sensor_streams") is False:
            raise TeleopError(
                f"sensor_stream {action!r}: this robot does not advertise the "
                "sensor_streams capability"
            )
        self._require_connected(f"sensor_stream({action!r})")
        request_id = str(uuid.uuid4())
        frame = protocol.sensor_stream(
            action,
            request_id,
            lidar_hz=lidar_hz,
            imu_hz=imu_hz,
            lidar_max_points=lidar_max_points,
            pose_hz=pose_hz,
        )
        future: asyncio.Future[SensorStreamStatus] = asyncio.get_running_loop().create_future()
        self._sensor_waiters[request_id] = future
        try:
            if not self._send(frame):
                raise RobotUnreachable(f"sensor_stream {action!r}: control channel is not open")
            try:
                return await self._await_reply(future, frame, timeout)
            except TimeoutError:
                raise RobotUnreachable(
                    f"sensor_stream {action!r}: no reply within {timeout:.0f}s"
                ) from None
        finally:
            self._sensor_waiters.pop(request_id, None)

    async def play_sound(
        self, url: str, sound_id: str = "", gain: float = 1.0, timeout: float = 40.0
    ) -> SoundStatus:
        """Play one clip from the operator's sound library on the robot speaker.

        Get `url` from the backend first (GET /sounds/{id}/url, the normalised clip -- not
        original=true): the robot downloads and plays it itself, from the backend's sounds
        bucket only. Needs capability `play_sound` and an authorized private session.

        Returns when the clip FINISHES, not when it starts, so `timeout` covers the robot's
        30 s clip cap plus the download. One clip plays at a time: a newer play_sound
        preempts this one, which then returns ok=False, error="preempted". A refusal also
        returns ok=False with `error`; only a missing reply raises RobotUnreachable. Retries
        reuse the request_id, so the robot never plays the clip twice."""
        info = self._info
        if info is not None and info.supports("play_sound") is False:
            raise TeleopError("play_sound: this robot does not advertise the play_sound capability")
        self._require_connected("play_sound()")
        request_id = str(uuid.uuid4())
        frame = protocol.play_sound(request_id, url, sound_id=sound_id, gain=gain)
        future: asyncio.Future[SoundStatus] = asyncio.get_running_loop().create_future()
        self._sound_waiters[request_id] = future
        try:
            if not self._send(frame):
                raise RobotUnreachable("play_sound: control channel is not open")
            try:
                return await self._await_reply(future, frame, timeout)
            except TimeoutError:
                raise RobotUnreachable(
                    f"play_sound: no reply within {timeout:.0f}s"
                ) from None
        finally:
            self._sound_waiters.pop(request_id, None)

    @property
    def sensor_stream_status(self) -> SensorStreamStatus | None:
        """The last `sensor_stream_status` seen, or None if none has arrived."""
        return self._sensors

    @property
    def lidar_scan(self) -> LidarScan | None:
        """The most recent `/scan` sample, or None if the feed is off or silent."""
        return self._lidar

    @property
    def imu_sample(self) -> ImuSample | None:
        """The most recent `/imu/data` sample, or None if the feed is off or silent."""
        return self._imu

    def set_leader_action(self, targets: dict[str, float]) -> None:
        """Absolute pose from a physical leader arm — ONE frame, not a stream.

        Keys are flat "<side>_arm_<joint>.pos"; body joints are DEGREES around the calibrated
        leader zero, grippers normalized [0, 100]. The robot calibration-normalizes, runs IK
        and applies its own slew clamp.

        Gated on the `leader_action_deg` capability: a robot that does not advertise it drops
        these frames silently, and the 5-DOF L-series key set does not map onto a 7-DOF arm at
        all. Check `info.supports("leader_action_deg")` first.

        Like a jog this is level-triggered — the robot acts on the latest frame and the
        watchdog still applies, so send it at your control rate, not once."""
        self._require_live("set_leader_action")
        self._send(protocol.control_leader(self._next_seq(), targets))

    def set_video_quality(self, quality: str) -> None:
        """Named encoder preset ("low" | "normal"). Coarser than set_video_bitrate and
        intercepted by the robot's bridge before it reaches the motion daemon."""
        self._send(protocol.video_quality(quality))

    def call(self, *, state: str | None = None, mic_muted: bool | None = None) -> None:
        """Two-way audio control: join/leave the call, and mute/unmute our microphone.

        This SDK sends the verb and nothing more. Unlike the browser client there is no local
        audio device handling here — no capture, no playback, no echo cancellation — so on its
        own this changes the robot's view of the call without giving you an audio path. Wire
        your own aiortc audio track if you need one."""
        self._send(protocol.call(state=state, mic_muted=mic_muted))

    # --- video frames ----------------------------------------------------------------------

    async def frames(self, track_timeout: float = ROBOT_WAIT_S) -> AsyncIterator[Any]:
        """Yield decoded video frames (av.VideoFrame) from the composite track.

        One H.264 track carries every camera as tiles; use camera_layout.rect(role) to crop
        one. Await wait_connected() first. Raises TeleopError when no track arrives within
        `track_timeout`: a session is perfectly healthy with video down (control and
        telemetry are independent of it), and an unattended caller needs that as a NAMED
        failure, not an infinite poll — snapshot()/snapshot_png() inherit the same raise."""
        deadline = time.monotonic() + track_timeout
        while self._video_track is None and not self._stopped:
            if time.monotonic() >= deadline:
                raise TeleopError(
                    f"no video track within {track_timeout:.0f}s — is the robot's video "
                    "pipeline up? (motion and telemetry work without it)"
                )
            await asyncio.sleep(0.1)
        track = self._video_track
        while track is not None and not self._stopped:
            try:
                yield await track.recv()
            except Exception:  # track ended (robot restart / teardown)
                return

    async def snapshot(
        self, role: str | None = None, settle: float = 0.3,
        track_timeout: float = ROBOT_WAIT_S,
    ) -> Any:
        """One frame, optionally cropped to a camera role. `settle` discards frames first so
        an auto-exposing camera isn't captured mid-adjust. `track_timeout` bounds the wait
        for the video track itself and raises the named no-track error — see frames()."""
        deadline = time.monotonic() + settle
        frame = None
        async for frame in self.frames(track_timeout=track_timeout):
            if time.monotonic() >= deadline:
                break
        if frame is None:
            raise TeleopError("no video frame available")
        if role is None or self._layout is None:
            return frame
        rect = self._layout.rect(role)
        if rect is None:
            raise TeleopError(f"this robot has no camera {role!r}")
        image = frame.to_ndarray(format="rgb24")
        height, width = image.shape[:2]
        x, y, w, h = rect
        return image[
            int(y * height) : int((y + h) * height), int(x * width) : int((x + w) * width)
        ]

    async def snapshot_png(
        self, role: str | None = None, settle: float = 0.3,
        track_timeout: float = ROBOT_WAIT_S,
    ) -> bytes:
        """One frame as PNG file bytes — the shape a trial-artifact writer wants.

        Same semantics as snapshot(); the whole composite is encoded when `role`
        is None or the robot has no layout. Save with a lowercase `.png` suffix —
        downstream consumers map media type from the extension. Prefer per-role
        crops for VLM consumption (a full composite is bigger than any judgment
        needs; API-side image caps are per-image)."""
        from . import _png

        frame = await self.snapshot(role=role, settle=settle, track_timeout=track_timeout)
        image = frame if hasattr(frame, "shape") else frame.to_ndarray(format="rgb24")
        return _png.encode_rgb24(image)

    # --- events ----------------------------------------------------------------------------

    def on(self, kind: str, callback: Callable[[Any], Any]) -> Callable[[], None]:
        """Subscribe to an inbound frame kind ("telemetry", "daemon_status", "perception",
        ...). Returns an unsubscribe callable. Callbacks may be sync or async; an exception
        in one is logged and swallowed so a bad listener can't kill the session."""
        self._listeners.setdefault(kind, []).append(callback)

        def unsubscribe() -> None:
            with contextlib.suppress(ValueError):
                self._listeners[kind].remove(callback)

        return unsubscribe

    async def stream(self, kind: str, maxsize: int = 16) -> AsyncIterator[Any]:
        """Async-iterate one frame kind. The queue drops the OLDEST frame when a slow
        consumer falls behind — for telemetry, stale data is worse than missing data.

        Ends when the session stops. That needs a sentinel rather than a flag check:
        the consumer's `await` lives in the CALLER's task, which stop() cannot cancel,
        so without the wake-up a loop parked on an idle stream would sleep forever."""
        queue: asyncio.Queue[Any] = asyncio.Queue(maxsize=maxsize)
        unsubscribe = self.on(kind, lambda value: _put_drop_oldest(queue, value))
        self._stream_queues.add(queue)
        try:
            while not self._stopped:
                value = await queue.get()
                if value is _STREAM_CLOSED:
                    return
                yield value
        finally:
            self._stream_queues.discard(queue)
            unsubscribe()

    def _emit(self, kind: str, value: Any) -> None:
        for callback in list(self._listeners.get(kind, ())):
            try:
                result = callback(value)
                if asyncio.iscoroutine(result):
                    self._spawn(result)
            except Exception:
                log.exception("listener for %s raised", kind)

    # --- signaling handlers ----------------------------------------------------------------

    def _on_signaling_open(self) -> None:
        self._log("signaling room open — announcing 'ready'")
        self._send_ready()
        # Only (re)enter `waiting` from a pre-connection phase: on_open also fires on a
        # mid-session signaling reconnect, and that must not knock a live session back.
        if self._status.phase in ("joining", "failed"):
            self._set_phase("waiting")
            self._spawn(self._wait_deadline())
        self._spawn(self._ready_retry_loop())

    def _on_signaling_state(self, state: SignalingState) -> None:
        if state in ("error", "timeout"):
            if self._connected.is_set():
                return  # a live session rides out a signaling blip; media is peer-to-peer
            self._set_phase("failed", "signaling_unreachable", state)

    def _on_robot_here(self, _payload: dict[str, Any]) -> None:
        # Do NOT clear _connected here. The gateway broadcasts robot_here on EVERY room
        # join — including its own signaling auto-reconnect mid-session — and it ignores
        # re-readys while a session exists, so clearing would mark a healthy peer
        # connection disconnected FOREVER (strict mode then refuses every verb — fatal
        # to an unattended run). Like the two handlers above, a live session rides it
        # out: _connected is owned by the connection-state callback alone.
        #
        # The ready is still sent, and unconditionally on purpose — NOT the sibling
        # early-return-when-connected guard: a gateway that already has us ignores
        # re-readys, and a gateway that RESTARTED (no session) needs one to offer. Its
        # robot_here usually beats aiortc noticing the dead peer, and nothing else
        # re-sends ready after that (_ready_retry_loop exits for good on first connect),
        # so gating the send on !connected would stall restart recovery indefinitely.
        self._log("robot announced — sending 'ready'")
        self._send_ready()

    def _on_nack(self, payload: NackPayload) -> None:
        if self._connected.is_set():
            return  # a live session ignores late/stray nacks
        if payload.reason and payload.reason != "unauthorized":
            self._log(f"robot refused the session: {payload.reason}")
            self._set_phase("failed", "session_rejected", payload.reason)
            return
        # Room-token auth is retired (the robot gates access via RLS), so a reasonless or
        # "unauthorized" nack is a stray/forged artifact rather than a wrong access code.
        # Keep retrying: an authorized operator in the room gets an offer regardless.
        self._log("ignoring unauthorized nack (room-token auth is retired)")

    async def _on_sdp(self, payload: SdpPayload) -> None:
        if payload.type != "offer":
            return  # we are the answerer; an answer arriving here is someone else's traffic
        self._set_phase("negotiating")
        try:
            from aiortc import RTCSessionDescription

            self._log("offer received; building fresh peer and answering")
            self._session_token = payload.session
            pc = await self._fresh_peer()
            # webrtcbin interop: a fresh gateway can offer H264 without its fmtp
            # line, which aiortc mis-defaults to packetization-mode=0 and then
            # rejects outright (hardware-confirmed 2026-08-21; see webrtc_compat).
            await pc.setRemoteDescription(
                RTCSessionDescription(
                    sdp=webrtc_compat.ensure_h264_fmtp(payload.sdp), type="offer"
                )
            )
            self._remote_set = True
            for candidate in self._pending_ice:
                with contextlib.suppress(Exception):
                    await pc.addIceCandidate(candidate)
            self._pending_ice.clear()
            answer = await pc.createAnswer()
            # aiortc completes ICE gathering inside setLocalDescription, so by the time
            # this returns our candidates are already in the SDP...
            await pc.setLocalDescription(answer)
            self._signaling.send_sdp(
                SdpPayload(type="answer", sdp=pc.localDescription.sdp, session=self._session_token)
            )
            # ...but webrtcbin IGNORES in-SDP candidates — it only consumes ones
            # delivered via the signaling `ice` event. Without this trickle the
            # robot never learns a single operator candidate and ICE fails
            # (hardware-confirmed 2026-08-21).
            for mline, cand in webrtc_compat.local_candidates(pc.localDescription.sdp):
                self._signaling.send_ice(
                    IcePayload(candidate=cand, sdp_mline_index=mline, session=self._session_token)
                )
            self._log("answer sent")
        except Exception as e:
            # This runs inside a transport callback, where a raise would become an
            # unhandled task exception and the session would just silently stop.
            self._log(f"negotiation failed: {e}")
            self._set_phase("failed", "negotiation_failed", str(e))

    async def _on_ice(self, payload: IcePayload) -> None:
        try:
            from aiortc.sdp import candidate_from_sdp

            candidate = candidate_from_sdp(payload.candidate.replace("candidate:", "", 1))
            candidate.sdpMLineIndex = payload.sdp_mline_index
            candidate.sdpMid = payload.sdp_mid
        except Exception as e:
            self._log(f"ignoring unparseable ICE candidate: {e}")
            return
        if self._pc is not None and self._remote_set:
            with contextlib.suppress(Exception):
                await self._pc.addIceCandidate(candidate)
        else:
            # Candidates can beat the offer; hold them until there's a remote description.
            self._pending_ice.append(candidate)

    def _send_ready(self) -> None:
        # Forward this session's TURN creds so the ROBOT can gather relay candidates too.
        # Without them a host-only robot is unreachable through a relay: the relay can't
        # route to LAN addresses, and coturn drops the robot's inbound checks because its
        # public address was never signaled, so no permission exists.
        turn = (
            ReadyTurn(
                urls=self._turn_urls, username=self._turn_user, credential=self._turn_credential
            )
            if self._turn_urls
            else None
        )
        grant = self._grant() if callable(self._grant) else self._grant
        with contextlib.suppress(Exception):
            self._signaling.send_ready(turn, grant)

    async def _ready_retry_loop(self) -> None:
        while not self._stopped and not self._connected.is_set():
            await asyncio.sleep(RETRY_S)
            if self._stopped or self._connected.is_set():
                return
            self._send_ready()

    async def _wait_deadline(self) -> None:
        await asyncio.sleep(ROBOT_WAIT_S)
        if not self._stopped and not self._connected.is_set() and self._status.phase == "waiting":
            self._set_phase(
                "failed",
                "robot_absent",
                f"no offer within {ROBOT_WAIT_S:.0f}s — the room is live but the robot "
                "never answered (is it powered and online?)",
            )

    # --- peer connection -------------------------------------------------------------------

    async def _fresh_peer(self) -> Any:
        """A NEW RTCPeerConnection per offer. The robot restarts its pipeline on every
        session, so reusing a peer across offers leaves stale transceivers behind."""
        from aiortc import RTCConfiguration, RTCIceServer, RTCPeerConnection

        # webrtcbin interop: GStreamer's dtls cert is RSA; aiortc's default cipher
        # list is ECDSA-only and the handshake dies instantly without this
        # (hardware-confirmed 2026-08-21; see webrtc_compat). Idempotent.
        webrtc_compat.widen_dtls_ciphers()

        if self._pc is not None:
            with contextlib.suppress(Exception):
                await self._pc.close()
        servers = [RTCIceServer(urls=list(self._stun))] if self._stun else []
        if self._turn_urls:
            servers.append(
                RTCIceServer(
                    urls=list(self._turn_urls),
                    username=self._turn_user,
                    credential=self._turn_credential,
                )
            )
        pc = RTCPeerConnection(RTCConfiguration(iceServers=servers))
        if self._certificate is not None:
            # aiortc (1.15) generates a certificate per RTCPeerConnection in __init__ and offers no
            # configuration hook; the list is only READ when the DTLS transport is created (on the
            # remote description), so replacing it here makes every answer carry our fingerprint.
            pc._RTCPeerConnection__certificates = [self._certificate]  # type: ignore[attr-defined]
        self._pc = pc
        self._remote_set = False

        @pc.on("datachannel")
        def _on_datachannel(channel: Any) -> None:
            # The ROBOT opens the control channel; we never create it.
            self._setup_control(channel)

        @pc.on("track")
        def _on_track(track: Any) -> None:
            self._log(f"{track.kind} track received")
            if track.kind == "video":
                self._video_track = track

        @pc.on("connectionstatechange")
        def _on_state() -> None:
            self._spawn(self._handle_conn_state(pc.connectionState))

        return pc

    async def _handle_conn_state(self, state: str) -> None:
        self._log(f"connection: {state}")
        if state == "connected":
            self._connected.set()
            self._set_phase("connected")
            await self._detect_link_mode()
        elif state in ("failed", "closed"):
            self._connected.clear()
            if not self._stopped and state == "failed":
                # "failed" = ICE found no working path (NAT/firewall/TURN): a real fault,
                # unlike "disconnected", which is often a blip that heals itself.
                self._set_phase("failed", "ice_failed")

    async def _detect_link_mode(self) -> None:
        """Report the resolved network path so the robot picks its watchdog profile. Both
        nominated candidates 'host' on non-tunnel addresses means a direct LAN link;
        anything else (STUN srflx, TURN relay, a VPN/overlay address) is WAN, which buys
        a looser dead-man window — the safe direction.

        Read from aioice's nominated pairs, NOT getStats: aiortc implements no
        candidate-pair stats at all, so the standards-shaped getStats loop this replaces
        matched nothing and answered "wan" unconditionally (hardware-found 2026-08-26,
        SDK 1.0 bench). The walk touches private attributes and is wrapped accordingly:
        an aiortc upgrade that breaks it degrades to "wan", never to a false "lan"."""
        mode = "wan"
        try:
            ice = self._pc.sctp.transport.transport  # sctp -> dtls -> ice transport
            for pair in ice._connection._nominated.values():  # aioice internals
                local, remote = pair.local_candidate, pair.remote_candidate
                types = {getattr(local, "type", ""), getattr(remote, "type", "")}
                hosts = (getattr(local, "host", ""), getattr(remote, "host", ""))
                if types == {"host"} and not any(_tunnel_address(h) for h in hosts):
                    mode = "lan"
                break
        except Exception:
            pass  # best-effort; defaulting to "wan" is the safe direction
        self._link_mode = mode
        if self._send(protocol.link(mode)):
            self._log(f"link -> {mode}")
        else:
            # Connection state can beat the datachannel event; the stored mode is
            # re-sent by _setup_control the moment the robot's channel arrives.
            self._log(f"link resolved -> {mode} (channel not up yet; sent on channel open)")

    def _setup_control(self, channel: Any) -> None:
        self._control = channel

        def _announce_open() -> None:
            self._log("control channel open")
            if self._link_mode:
                self._send(protocol.link(self._link_mode))

        @channel.on("open")
        def _on_open() -> None:
            _announce_open()

        @channel.on("close")
        def _on_close() -> None:
            if self._control is channel:
                self._control = None

        @channel.on("message")
        def _on_message(raw: Any) -> None:
            self._handle_frame(raw)

        # The ROBOT opens this channel, so aiortc hands it to us already open — its "open"
        # event fired before we could subscribe and will never fire again. Run the open
        # logic now, or the link-mode resend above is dead code: when _detect_link_mode
        # raced ahead of the channel its send dropped silently, and this is the only retry.
        if getattr(channel, "readyState", "") == "open":
            _announce_open()

    # --- inbound ---------------------------------------------------------------------------

    def _handle_frame(self, raw: str | bytes) -> None:
        kind, parsed, obj = protocol.decode(raw)
        if not kind:
            return
        if kind == "ack" and isinstance(parsed, RobotInfo):
            self._info = parsed
            self._ready.set()
            joints = len(parsed.descriptor.joints) if parsed.descriptor else 0
            self._log(f"ack: accepted={parsed.accepted} joints={joints}")
        elif kind == "telemetry" and isinstance(parsed, Telemetry):
            self._telemetry = _merge_telemetry(self._telemetry, parsed)
            parsed = self._telemetry
        elif kind == "alert":
            if not isinstance(parsed, Alert):
                return
            self._alerts[parsed.code] = parsed
        elif kind == "camera_layout" and isinstance(parsed, CameraLayout):
            # Sent repeatedly because the channel is unreliable; treat repeats as idempotent.
            self._layout = parsed
        elif kind == "daemon_status":
            if not isinstance(parsed, DaemonStatus):
                # Stateless frame: the spec says drop it and keep the health we have. Return
                # rather than fall through, so subscribers see no event at all instead of an
                # untyped raw dict where every other daemon_status hands them a DaemonStatus.
                return
            if self._daemon is None or self._daemon.state != parsed.state:
                self._log(f"daemon: {parsed.state}" + (f" ({parsed.detail})" if parsed.detail else ""))
            self._daemon = parsed
        elif kind == "action_status" and isinstance(parsed, ActionStatus):
            # Resolve ONLY on a terminal state. "accepted"/"active" are progress reports, and
            # completing the future on the first of them is what made action(wait=True) return
            # before the robot had moved -- reporting success while the watchdog was still
            # free to abort the move. Non-terminal frames still reach subscribers via _emit.
            # Remembered so a fire-and-forget caller can poll action_status(id) instead of
            # awaiting. Bounded LRU: a policy issuing thousands of actions must not grow this
            # forever, and only the latest verdict per id is ever useful.
            self._action_states[parsed.action_id] = parsed
            self._action_states.move_to_end(parsed.action_id)
            while len(self._action_states) > ACTION_HISTORY:
                self._action_states.popitem(last=False)
            action_future = self._pending_actions.get(parsed.action_id)
            if action_future is not None and parsed.done and not action_future.done():
                action_future.set_result(parsed)
        elif kind == "record_status" and isinstance(parsed, RecordState):
            self._record_state = parsed
            if parsed.request_id:
                self._record_correlates = True
                # A correlated reply completes only the request that sent its id. One with no
                # waiter is this connection's own late reply (the call gave up first): it is
                # still the robot's state and still reaches subscribers, it completes nothing.
                confirmed = self._record_confirmed.pop(parsed.request_id, None)
                if confirmed is not None and not confirmed.done():
                    confirmed.set_result(parsed)
            elif self._record_waiters:
                record_future = self._record_waiters.pop(0)
                if not record_future.done():
                    record_future.set_result(parsed)
            elif self._record_confirmed:
                # An uncorrelated answer while only correlated requests are pending: this
                # robot does not echo request ids, so those requests can never complete.
                # Fail them now (the verb ran once) and refuse record_confirmed() from here on.
                self._record_correlates = False
                for pending in list(self._record_confirmed.values()):
                    if not pending.done():
                        pending.set_exception(TeleopError(
                            "this robot does not echo request ids on record_status; the "
                            "verb ran once -- check record_state, and use record()"
                        ))
                self._record_confirmed.clear()
        elif kind == "perception" and isinstance(parsed, Perception):
            # Monotonic, not the frame's ts_ns: that is the ROBOT's clock, so differencing it
            # against ours would fold in clock skew and report nonsense staleness.
            self._perception = parsed
            self._perception_at = time.monotonic()
        elif kind == "policy_stream_status" and isinstance(parsed, PolicyStreamStatus):
            self._policy = parsed
            if self._policy_waiters:
                policy_future = self._policy_waiters.pop(0)
                if not policy_future.done():
                    policy_future.set_result(parsed)
        elif kind == "navigation_status" and isinstance(parsed, NavigationStatus):
            if parsed.request_id and parsed.request_id in self._map_waiters:
                # A get_map the robot refused answers with a status, not chunks. It is the
                # reply to that request, not a navigation event.
                map_fetch = self._map_waiters[parsed.request_id]
                map_fetch["error"] = parsed.error or "the map is unavailable"
                map_fetch["event"].set()
                return
            if parsed.request_id:
                nav_future = self._navigation_waiters.pop(parsed.request_id, None)
                if nav_future is not None and not nav_future.done():
                    nav_future.set_result(parsed)
            # Snapshots tolerate reordering, so a late non-terminal frame for a goal already
            # seen finishing must not un-finish it in the cache.
            previous = self._navigation
            regressed = (
                previous is not None
                and previous.goal_id is not None
                and previous.goal_id == parsed.goal_id
                and previous.terminal
                and not parsed.terminal
            )
            if not regressed:
                self._navigation = parsed
            if parsed.goal_id and parsed.terminal:
                self._navigation_finished[parsed.goal_id] = parsed
                self._navigation_finished.move_to_end(parsed.goal_id)
                while len(self._navigation_finished) > FINISHED_GOALS:
                    self._navigation_finished.popitem(last=False)
                goal_future = self._navigation_goal_waiters.pop(parsed.goal_id, None)
                if goal_future is not None and not goal_future.done():
                    goal_future.set_result(parsed)
        elif kind == "sensor_stream_status" and isinstance(parsed, SensorStreamStatus):
            self._sensors = parsed
            sensor_future = self._sensor_waiters.pop(parsed.request_id, None)
            if sensor_future is not None and not sensor_future.done():
                sensor_future.set_result(parsed)
        elif kind == "sound_status" and isinstance(parsed, SoundStatus):
            sound_future = self._sound_waiters.pop(parsed.request_id, None)
            if sound_future is not None and not sound_future.done():
                sound_future.set_result(parsed)
        elif kind == "frame":
            self._ingest_frame_chunk(obj)
        elif kind == "lidar_scan" and isinstance(parsed, LidarScan):
            self._lidar = parsed
        elif kind == "imu" and isinstance(parsed, ImuSample):
            self._imu = parsed
        elif kind == "navigation_map":
            self._ingest_map_chunk(obj)
            return  # transport detail of get_navigation_map(), not an event
        elif kind == "map_pose":
            if not isinstance(parsed, MapPose):
                return  # malformed: never hand a listener a pose the robot did not send
            self._map_pose = parsed
        self._emit(kind, parsed if parsed is not None else obj)

    # --- internals -------------------------------------------------------------------------

    def _send(self, frame: dict[str, Any]) -> bool:
        """True when the frame was handed to an open channel, False when it was dropped.

        Dropping is correct: the control channel is unreliable by design and the robot is
        watchdogged, so a frame sent into a dead channel has no meaning to preserve. But a
        caller must not claim delivery it didn't get — log on the return value, not on
        having called this."""
        channel = self._control
        if channel is None or getattr(channel, "readyState", "") != "open":
            return False
        try:
            channel.send(protocol.encode(frame))
        except Exception:
            return False
        return True

    def _next_seq(self) -> int:
        self._seq += 1
        return self._seq

    def _set_phase(self, phase: Any, failure: str | None = None, detail: str | None = None) -> None:
        self._status = ConnectStatus(phase=phase, failure=failure, detail=detail)
        if failure:
            self._log(f"phase {phase}: {failure}" + (f" ({detail})" if detail else ""))
        self._emit("status", self._status)

    def _spawn(self, coro: Any) -> asyncio.Task[Any]:
        task: asyncio.Task[Any] = asyncio.ensure_future(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)
        return task

    def _log(self, message: str) -> None:
        log.info("%s", message)
        if self._log_cb is not None:
            with contextlib.suppress(Exception):
                self._log_cb(message)


def _tunnel_address(host: str) -> bool:
    """True for addresses that mean a VPN/overlay carried the candidate even though its
    ICE type is "host". A "lan" verdict over a tunnel hands the robot the tight watchdog
    profile on a path with tunnel latency and a 1280-byte MTU — the exact pairing that
    silently ate every fragmented frame on the 2026-08-26 bench (Tailscale: its CGNAT
    IPv4 range and IPv6 ULA prefix). Not a general tunnel detector — it names the
    overlay networks we have actually been bitten by."""
    import ipaddress

    try:
        ip = ipaddress.ip_address(host)
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv4Address):
        return ip in ipaddress.ip_network("100.64.0.0/10")  # RFC 6598 CGNAT (Tailscale)
    return ip in ipaddress.ip_network("fd7a:115c:a1e0::/48")  # Tailscale ULA


def _put_drop_oldest(queue: asyncio.Queue[Any], value: Any) -> None:
    """Insert unconditionally: a full queue sheds its OLDEST entry first. One definition,
    shared by stream()'s push path and stop()'s sentinel, so the overflow policy cannot
    diverge between the path that fills a queue and the one that must always wake it."""
    if queue.full():
        with contextlib.suppress(asyncio.QueueEmpty):
            queue.get_nowait()
    queue.put_nowait(value)


def _zeroed(payload: dict[str, Any]) -> dict[str, Any]:
    """The same jog shape with every rate at 0 — an explicit stop for exactly the DOFs that
    were moving, rather than a blanket zero that would fight another controller."""
    out: dict[str, Any] = {}
    for key, value in payload.items():
        out[key] = {dof: 0.0 for dof in value} if isinstance(value, dict) else 0.0
    return out


def _merge_telemetry(previous: Telemetry | None, incoming: Telemetry) -> Telemetry:
    """Carry the safety block forward across frames that omit it.

    The robot sends `status` at ~5 Hz inside a ~15 Hz telemetry stream, so two frames in
    three have no safety fields. Reading those as "safety unknown" would make a latched
    E-STOP banner flicker off twice a second."""
    if previous is None:
        return incoming
    if incoming.safety is not None:
        return incoming
    from dataclasses import replace

    return replace(
        incoming,
        safety=previous.safety,
        watchdog=previous.watchdog,
        latch_reason=previous.latch_reason,
        motor_faults=previous.motor_faults,
        servo_temps=incoming.servo_temps or previous.servo_temps,
    )


# JOG_HZ, ROBOT_WAIT_S and RETRY_S are exported because they are already reachable and a
# caller legitimately needs to reason about them -- JOG_HZ to size its own control loop,
# ROBOT_WAIT_S to set a sensible wait_ready() timeout. Reachable-but-undeclared is the
# worst of both: people depend on it anyway, and nothing stops it changing.
__all__ = [
    "ACTION_HISTORY",
    "AWAIT_NAVIGATION_S",
    "FINISHED_GOALS",
    "IMU_MAX_HZ",
    "JOG_HZ",
    "LIDAR_MAX_HZ",
    "LIDAR_MAX_POINTS",
    "LIDAR_MIN_POINTS",
    "POSE_MAX_HZ",
    "REQUEST_RETRY_S",
    "RETRY_S",
    "ROBOT_WAIT_S",
    "START_TIMEOUT_S",
    "RemoteTeleop",
    "RobotUnreachable",
    "TeleopError",
]
