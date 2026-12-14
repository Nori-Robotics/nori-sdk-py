"""A robot that speaks nori-protocol into a list, with no WebRTC and no hardware.

Mirrors nori_gateway/protocol.py's observable behavior — the same frames, in the same order,
with the same tolerances. Where the two disagree, the GATEWAY is right and this is a bug:
this exists to catch client regressions, not to define new semantics.
"""

from __future__ import annotations

import base64
import json
import math
import time
import uuid
from collections import OrderedDict
from collections.abc import Callable
from typing import Any

from ..version import NORI_PROTOCOL_VERSION
from . import sim_map

# A small two-arm robot with L2-SHAPED arms (5 DOF a side). The descriptor a client sees
# drives everything it can do, so tests using this are testing descriptor-driven behaviour
# for real. L2 rather than A3 on purpose: the 5-DOF arm is the legacy shape still in the
# field, and a client that works against the smaller descriptor works against the larger.
# Pass your own `descriptor=` to model an A3 (7 DOF a side, one central lift).
DEFAULT_DESCRIPTOR: dict[str, Any] = {
    "buses": ["left", "right"],
    "joints": [
        f"{side}_arm_{joint}.pos"
        for side in ("left", "right")
        for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "gripper")
    ],
    "base": ["x.vel", "theta.vel"],
    "aux": ["left_lift", "right_lift"],
    "cameras": ["left_wrist", "right_wrist", "overhead", "front"],
    "ranges": {
        f"{side}_arm_{joint}.pos": [-100.0, 100.0]
        for side in ("left", "right")
        for joint in ("shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex")
    },
}

# The A3: 7-DoF arms + gripper per side, ONE central telescoping lift (bare "lift" jog key,
# "lift.pos" telemetry in MILLIMETERS). This is not a guess at the shape — it is transcribed
# from the LIVE descriptor an A3 gateway (NORI-A3-0000, nori_ws 7805a46) served over the
# wire on 2026-08-21, the same session that first drove the hardware through this SDK.
_A3_ARM_JOINTS = (
    "shoulder_pitch",
    "shoulder_roll",
    "bicep_yaw",
    "elbow_pitch",
    "forearm_yaw",
    "wrist_pitch",
    "wrist_roll",
    "gripper",
)
A3_DESCRIPTOR: dict[str, Any] = {
    "buses": ["left", "right"],
    "joints": [
        f"{side}_arm_{joint}.pos" for side in ("left", "right") for joint in _A3_ARM_JOINTS
    ],
    "base": ["x.vel", "theta.vel"],
    "aux": ["lift"],
    "cameras": ["left_wrist", "right_wrist", "overhead", "front"],
    "ranges": {
        **{
            f"{side}_arm_{joint}.pos": (
                [0.0, 100.0] if joint == "gripper" else [-100.0, 100.0]
            )
            for side in ("left", "right")
            for joint in _A3_ARM_JOINTS
        },
        "lift.pos": [0.0, 720.0],  # millimeters; the 0-0.72 m prismatic column
    },
}

LAYOUT_REPEATS = 5  # the control channel is unreliable, so one-shot metadata is repeated

# Normalized-units per second at full jog rate. A round number chosen so a 1 s full-rate jog
# moves a visible 40 units on a [-100, 100] joint; the real per-tick step is robot-side and
# model-specific, and nothing should depend on this matching it.
JOG_SCALE = 40.0

# Central-lift advance at full rate, in mm/s — "lift.pos" telemetry is millimeters, so it
# cannot ride JOG_SCALE's normalized units. 50 mm/s matches the real column's normal-PWM
# speed (~0.05 m/s), but as with JOG_SCALE, nothing should depend on the match.
CENTRAL_LIFT_MM_PER_S = 50.0

# Task-space arm jog verbs the gateway accepts alongside joint shorts (nori_ws motion.py
# TASK_SHORTS). Integrated under their own name -- see step() -- because resolving them into
# joints would be inventing kinematics this SDK has no business claiming to know.
TASK_SHORTS = ("x", "y", "z", "pitch", "shoulder_pan")

# (t_warn_ms, t_stop_ms) per link mode. The ROBOT owns these -- the client only reports which
# network it is on, via `link`, and the robot picks. Hard-coded in both real stacks too.
WATCHDOG_PROFILES = {"lan": (150.0, 500.0), "wan": (300.0, 1000.0)}
# What a robot assumes before any `link` frame arrives: the more forgiving profile, because
# guessing LAN on a WAN client would stop a healthy session.
DEFAULT_LINK_MODE = "wan"


class MockRobot:
    """Feed it outbound client frames; read back what a robot would say.

        robot = MockRobot()
        for frame in robot.on_channel_open():
            client._handle_frame(frame)
        replies = robot.handle(sent_frame)
    """

    def __init__(
        self,
        *,
        descriptor: dict[str, Any] | None = DEFAULT_DESCRIPTOR,
        online: bool = True,
        cameras: bool = True,
        accepted: bool = True,
        protocol_version: int = NORI_PROTOCOL_VERSION,
        on_send: Callable[[str], None] | None = None,
        action_outcome: str = "done",
        capabilities: list[str] | None = None,
        tiles: list[str] | None = None,
        navigation_prepare_s: float = 0.0,
        has_map: bool = True,
    ) -> None:
        self.descriptor = descriptor
        # Seconds a trip spends in "preparing" before it moves, as a robot whose navigation
        # was not running does (one to three minutes on hardware). 0: the trip goes from
        # "starting" to "navigating" on the next step().
        self.navigation_prepare_s = max(0.0, navigation_prepare_s)
        # False: the robot has no readable saved map, and get_map is refused.
        self.has_map = has_map
        # False: the robot is not localized on its saved map (navigation is not running, or
        # it is mapping), so no map_pose frames are sent. Set it to rehearse a stale pose.
        self.localized = True
        # The composite video tiling this robot will ANNOUNCE. Defaults to the descriptor's
        # camera list because that is the common case, but it is a separate input on purpose
        # -- see _layout(). Pass it explicitly to rehearse a layout that disagrees with the
        # descriptor, which is a real thing robots do and a client must not assume away.
        self.tiles = (
            list(tiles)
            if tiles is not None
            else list((descriptor or {}).get("cameras", []) if descriptor else [])
        )
        self.online = online
        # Arming (command arm / disarm): None until a client uses it, then reported on
        # daemon_status like the A3 gateway.
        self.armed: bool | None = None
        self.arm_requested: bool | None = None
        self.cameras = cameras
        self.accepted = accepted
        self.protocol_version = protocol_version
        # How an accepted action ENDS: "done", "clamped" or "timeout". Set it to rehearse the
        # outcomes a script has to handle but a bench robot rarely produces on demand.
        self.action_outcome = action_outcome
        # The optional verbs this double HONOURS -- and it honours exactly these, no more:
        # handle() checks this list before acting, so the double can never quietly serve a
        # verb it did not advertise. The default is what a healthy A3 gateway sends with
        # motion and the recorder up (nori_ws protocol.py on_channel_open: task_jog,
        # pose_targets, record, named_navigation) -- the mock used to omit
        # pose_targets on the claim that the gateway advertised nothing,
        # which stopped being true and made pose() raise here while working
        # on hardware. Trim the list to rehearse the capability gate:
        #     MockRobot(capabilities=["task_jog", "record"])   # pose() refuses pre-flight
        self.capabilities = (
            [
                "task_jog", "pose_targets", "record", "named_navigation",
                "sensor_streams", "navigation_map", "navigation_goal_pose",
                "play_sound",
            ]
            if capabilities is None
            else list(capabilities)
        )
        self._on_send = on_send
        self.received: list[dict[str, Any]] = []
        self.link_mode = ""
        self.estopped = False
        self.jog: dict[str, Any] = {}
        self.action: dict[str, float] = {}
        # Integrated by step(); what telemetry() reports. Seeded with every joint
        # the descriptor advertises (at 0.0, mid-range by norm convention) plus a
        # mid-travel central lift when one is advertised — because that is what a
        # REAL gateway does: it reports every calibrated joint from the first
        # telemetry frame, commanded or not. The unseeded mock taught a policy
        # exactly the wrong lesson (hardware-found 2026-08-22: a policy's
        # telemetry-ready poll passed on the base keys alone, then KeyError'd on
        # an arm joint the real robot would always have sent).
        self.pose: dict[str, float] = {}
        for key in (descriptor or {}).get("joints", []) or []:
            self.pose[key] = 0.0
        if "lift" in ((descriptor or {}).get("aux", []) or []):
            low, high = (descriptor or {}).get("ranges", {}).get("lift.pos", (0.0, 720.0))
            self.pose["lift.pos"] = round((float(low) + float(high)) / 2.0, 1)
        self.streaming = False            # policy streamer state
        self.stream_dest: str | None = None
        self._frames_sent = 0
        self.watchdog = "ok"  # "ok" | "warn" | "stop", driven by control-frame silence
        self._elapsed = 0.0  # seconds accumulated via step(); the double's whole clock
        self._last_control_at = 0.0
        self.dropped_motion_frames = 0
        self.dropped_pose_frames = 0
        self._layout_sends = 0
        self._session_open = False
        self._episode_counter = 0
        self._episodes_kept = 0
        self._open_episode = ""
        # A3 review (record_confirmed): the open take's stable id, whether it was started
        # with review_required, and the stopped takes awaiting Keep/Reject (id -> task).
        self._open_episode_id = ""
        self._open_review = False
        self._task = ""
        self._pending_reviews: OrderedDict[str, str] = OrderedDict()
        # Correlated record replies, replayed for a retried request_id. The gateway keeps
        # its last 128 successful ones and never caches a refusal.
        self._record_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._navigation_waypoints: dict[str, dict[str, Any]] = {}
        self._navigation_active: dict[str, Any] | None = None
        self._navigation_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self._navigation_events: list[str] = []
        self._navigation_map_sha = "a" * 64
        self._navigation_maps_sent: set[str] = set()
        self._navigation_goal_pose: dict[str, float] | None = None
        # How the last trip ended; what `status` reports while idle, as the robot does.
        self._navigation_last: dict[str, Any] | None = None
        self._sensor_pose_sent = False
        # Where the mock stands on its saved map (mock/sim_map.py).
        self._navigation_pose = {"x": 0.0, "y": 0.0, "yaw": 0.0}
        self._sensor_pose_hz = 0.0
        self._sensor_last_pose = -1.0
        self._sensor_lidar_hz = 0.0
        self._sensor_imu_hz = 0.0
        self._sensor_lidar_max_points = 360
        self._sensor_last_lidar = -1.0
        self._sensor_last_imu = -1.0
        self._sensor_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        # play_sound: every clip URL the double was asked to play, and how long each "plays".
        # A clip finishes the instant it is asked for -- there is no speaker to wait on.
        self._sound_cache: OrderedDict[str, dict[str, Any]] = OrderedDict()
        self.sounds_played: list[str] = []
        self.sound_duration_s = 1.0

    # --- outbound ---------------------------------------------------------------------------

    def on_channel_open(self) -> list[str]:
        """ack -> camera_layout -> daemon_status, the gateway's order. A single-camera robot
        sends NO layout at all, which is why `cameras=False` is worth testing against."""
        frames = [self._ack()]
        # No tiles, no layout: the gateway never announces an empty grid (the spec needs
        # at least one tile).
        if self.cameras and self.tiles:
            frames.append(self._layout())
            self._layout_sends = 1
        frames.append(self._daemon_status())
        return [self._emit(f) for f in frames]

    @property
    def watchdog_profile(self) -> tuple[float, float]:
        """(t_warn_ms, t_stop_ms) for the link mode the client selected. The robot picks the
        profile — the client only reports which network it is on."""
        return WATCHDOG_PROFILES.get(self.link_mode, WATCHDOG_PROFILES[DEFAULT_LINK_MODE])

    def step(self, dt: float) -> None:
        """Advance `dt` seconds: run the watchdog, then integrate whatever jog is held.

        Enough to make telemetry respond to commands — a script can drive and watch numbers
        move — and no more. This is NOT a simulator: no dynamics, no collision, no IK. Task-
        space arm keys ("x", "y", "pitch") are integrated as-is under their own name rather
        than resolved into joints, because resolving them would be inventing kinematics this
        SDK has no business claiming to know.

        The clock is `dt` accumulated here, NOT wall time, so a test can advance two seconds
        instantly and deterministically."""
        self._elapsed += dt
        if self._navigation_active is not None and self.estopped:
            # Latching mid-goal cancels it, the same way the manager cancels on the E-stop
            # topic going true. This is the one navigation behaviour worth rehearsing most.
            active = self._navigation_active
            self._navigation_last = {
                "state": "canceled", "goal_id": active["goal_id"], "name": active["name"],
                "error": "software E-stop activated",
            }
            self._navigation_active = None
            ended: dict[str, Any] = {
                "type": "navigation_status",
                "ok": True,
                "state": "canceled",
                "active": False,
                "goal_id": active["goal_id"],
                "map_sha256": self._navigation_map_sha,
                "error": "software E-stop activated",
            }
            if active["name"]:
                ended["name"] = active["name"]
            self._navigation_events.append(self._emit(ended))
        if self._navigation_active is not None:
            active = self._navigation_active
            frame: dict[str, Any] = {
                "type": "navigation_status",
                "ok": True,
                "goal_id": active["goal_id"],
                "map_sha256": self._navigation_map_sha,
            }
            if active["name"]:
                frame["name"] = active["name"]
            if active["phase"] == "preparing" and self._elapsed < active["ready_at"]:
                frame.update(
                    state="preparing", active=True,
                    goal_pose=dict(self._navigation_goal_pose or active["goal"]),
                )
            else:
                start, goal = active["from"], active["goal"]
                if active["phase"] != "navigating":
                    # The goal goes to Nav2 now: the trip is timed and headed from here.
                    active["phase"] = "navigating"
                    active["started_at"] = self._elapsed
                    start = active["from"] = dict(self._navigation_pose)
                    if active["face_travel"]:
                        dx, dy = goal["x"] - start["x"], goal["y"] - start["y"]
                        goal["yaw"] = (
                            math.atan2(dy, dx) if math.hypot(dx, dy) > 0.05 else start["yaw"]
                        )
                    self._navigation_goal_pose = dict(goal)
                remaining = max(0.0, 1.5 - (self._elapsed - float(active["started_at"])))
                progress = 1.0 - remaining / 1.5
                span = math.hypot(goal["x"] - start["x"], goal["y"] - start["y"])
                frame.update(
                    state="succeeded" if remaining == 0.0 else "navigating",
                    active=remaining > 0.0,
                    goal_pose=dict(goal),
                    distance_remaining_m=span * (1.0 - progress),
                    estimated_time_remaining_s=remaining,
                    number_of_recoveries=0,
                )
                if remaining == 0.0:
                    self._navigation_pose = dict(goal)
                    reached = self._navigation_waypoints.get(str(active["name"]).casefold())
                    if reached is not None:
                        reached["verified"] = True
                    self._navigation_last = {
                        "state": "succeeded", "goal_id": active["goal_id"],
                        "name": active["name"],
                    }
                    self._navigation_active = None
                else:
                    self._navigation_pose = {
                        "x": start["x"] + (goal["x"] - start["x"]) * progress,
                        "y": start["y"] + (goal["y"] - start["y"]) * progress,
                        "yaw": (
                            math.atan2(goal["y"] - start["y"], goal["x"] - start["x"])
                            if span > 0.01 else goal["yaw"]
                        ),
                    }
            self._navigation_events.append(self._emit(frame))

        if self._sensor_pose_hz > 0 and self.localized and (
            self._sensor_last_pose < 0
            or self._elapsed - self._sensor_last_pose >= 1.0 / self._sensor_pose_hz
        ):
            self._sensor_last_pose = self._elapsed
            self._sensor_pose_sent = True
            self._navigation_events.append(self._emit({
                "type": "map_pose",
                "stamp": self._mock_stamp(),
                "map_sha256": self._navigation_map_sha,
                **self._navigation_pose,
            }))

        if (
            self._sensor_lidar_hz > 0
            and (
                self._sensor_last_lidar < 0
                or self._elapsed - self._sensor_last_lidar
                >= 1.0 / self._sensor_lidar_hz
            )
        ):
            self._sensor_last_lidar = self._elapsed
            self._navigation_events.append(self._emit(self._mock_lidar()))
        if (
            self._sensor_imu_hz > 0
            and (
                self._sensor_last_imu < 0
                or self._elapsed - self._sensor_last_imu
                >= 1.0 / self._sensor_imu_hz
            )
        ):
            self._sensor_last_imu = self._elapsed
            self._navigation_events.append(self._emit(self._mock_imu()))

        # THE WATCHDOG. The single most important behaviour this double can teach, because it
        # is the one a script gets wrong in a way that works locally and fails on hardware:
        # the robot treats control-frame SILENCE as an absent operator and stops. Without this
        # a mock happily holds a jog forever, so "send one frame and sleep" passes here and
        # dies on a real robot. Any control frame resets it -- safe_hold self-clears, it does
        # not latch.
        silence_ms = (self._elapsed - self._last_control_at) * 1000.0
        t_warn, t_stop = self.watchdog_profile
        if silence_ms > t_stop:
            self.watchdog = "stop"
            self.jog = {}  # motion ceases; the robot has decided nobody is driving
        elif silence_ms > t_warn:
            self.watchdog = "warn"
        else:
            self.watchdog = "ok"

        if self.estopped or not self.online:
            self._set_base_velocity(None)
            return

        # The base reports VELOCITY, not an accumulated position, so it is SET from the
        # current jog every tick rather than integrated. Read outside the loop below on
        # purpose: an ABSENT `base` object means STOP, not "hold the last velocity" (see
        # control.json). Deriving it only from keys that are present would leave a base
        # coasting forever after any later jog that omitted it -- which is what this mock did
        # on its first draft, and it would have taught a script exactly the wrong lesson.
        self._set_base_velocity(self.jog.get("base"))

        # Unknown jog vocabulary is dropped in SILENCE, exactly as the gateway drops it:
        # apply_jog only ever reads the groups its model has, and _integrate_arm_jog skips
        # any short its keymap lacks (jog has no reply channel, so there is nothing louder
        # to do). The mock used to integrate ANY group and invent telemetry keys for it,
        # which let a typo'd group read as working motion. No descriptor = no vocabulary
        # to check, so the legacy-robot mock stays permissive.
        joints = self._joint_vocab()
        aux = self.descriptor.get("aux", []) if self.descriptor else None
        for group, value in self.jog.items():
            if group in ("left_lift", "right_lift", "lift"):
                if aux is not None and group not in aux:
                    continue  # a rail this robot doesn't have: the gateway never reads it
                # Bare-scalar lifts. "lift" is the A-series central column and its
                # telemetry unit is MILLIMETERS, so it advances on its own scale —
                # 50 mm/s at full rate, matching the real Pico's normal-PWM speed —
                # while the per-arm rails stay on the normalized JOG_SCALE.
                if isinstance(value, (int, float)) and not isinstance(value, bool):
                    scale = CENTRAL_LIFT_MM_PER_S if group == "lift" else JOG_SCALE
                    self._advance(f"{group}.pos", float(value) * dt * scale)
            elif group != "base" and isinstance(value, dict):
                if joints is not None and not any(
                    key.startswith(group + "_") for key in joints
                ):
                    continue  # not an arm group on this robot: never read, no motion
                for dof, rate in value.items():
                    if joints is not None and (
                        f"{group}_{dof}.pos" not in joints and dof not in TASK_SHORTS
                    ):
                        continue  # unknown short: skipped in silence, like the keymap miss
                    if isinstance(rate, (int, float)) and not isinstance(rate, bool):
                        self._advance(f"{group}_{dof}.pos", float(rate) * dt * JOG_SCALE)

    def _set_base_velocity(self, base: Any) -> None:
        rates = base if isinstance(base, dict) else {}
        self.pose["x.vel"] = float(rates.get("linear", 0.0) or 0.0)
        self.pose["theta.vel"] = float(rates.get("angular", 0.0) or 0.0)

    def _advance(self, key: str, delta: float) -> None:
        ranges = self.descriptor.get("ranges", {}) if self.descriptor else {}
        low, high = ranges.get(key, (-100.0, 100.0))
        # Clamped, never rejected -- the same contract the real robot offers.
        self.pose[key] = min(max(self.pose.get(key, 0.0) + delta, low), high)

    def _joint_vocab(self) -> list[str] | None:
        """The joint keys motion vocabulary is validated against; None means "no vocabulary".

        None ONLY when there is no descriptor at all (the legacy-robot mock): the client was
        told nothing, so both motion paths stay permissive, honestly. A descriptor WITHOUT a
        "joints" key is a vocabulary — an empty one — and is strict. One definition for the
        jog, action and pose paths: reading it three different ways once left the same robot
        permissive about an action and strict about a jog for the same missing key."""
        if self.descriptor is None:
            return None
        return self.descriptor.get("joints") or []

    def telemetry(self, state: dict[str, float] | None = None, with_status: bool = True) -> str:
        """One telemetry frame. Defaults to the integrated pose; pass `state` to force it."""
        frame: dict[str, Any] = {
            "type": "telemetry",
            "ts_ns": time.time_ns(),
            "state": dict(self.pose if state is None else state),
        }
        if with_status:
            if self.estopped:
                safety, reason = "latched", "operator estop"
            elif self.watchdog == "stop":
                # Motion refused, but NO latch: safe_hold clears itself the moment control
                # frames resume. Only an E-STOP needs reset_latch().
                safety, reason = "safe_hold", "control silence"
            else:
                safety, reason = "ok", None
            frame["status"] = {
                "safety": safety,
                "watchdog": self.watchdog,
                "latch_reason": reason,
            }
        return self._emit(frame)

    def repeat_layout(self) -> str | None:
        """The gateway repeats the layout LAYOUT_REPEATS times, then stops."""
        if not self.cameras or not self.tiles or self._layout_sends >= LAYOUT_REPEATS:
            return None
        self._layout_sends += 1
        return self._emit(self._layout())

    def _ack(self) -> dict[str, Any]:
        ack: dict[str, Any] = {
            "type": "ack",
            "accepted": self.accepted,
            "protocol_version": self.protocol_version,
            # Advisory label so logs name the double honestly (never branch on it).
            "model": "MOCK",
            # The TRUTHFUL set of optional verbs this double honours (spec ack.json), and
            # handle() enforces it -- advertise and it is served, omit and it is dropped, so
            # the two can never disagree.
            "capabilities": list(self.capabilities),
        }
        if self.descriptor is not None:
            ack["norm_mode"] = "range_m100_100"
            ack["descriptor"] = self.descriptor
            t_warn, t_stop = self.watchdog_profile
            ack["watchdog_profile"] = {"t_warn_ms": t_warn, "t_stop_ms": t_stop}
        return ack

    def _layout(self) -> dict[str, Any]:
        """The composite tiling.

        Derived from `self.tiles`, NOT from descriptor.cameras. The schema calls this out
        directly: the layout frame is the only authoritative description of the tiling, and
        descriptor.cameras is diagnostic metadata that may legitimately differ. A mock that
        generates one from the other can never fail the way a real robot does, so it hides
        exactly the layout bugs it exists to catch. Set `tiles` to rehearse a disagreement."""
        cols = 2 if len(self.tiles) > 1 else 1
        rows = max(1, -(-len(self.tiles) // cols))  # ceil, so no tile falls off the grid
        return {"type": "camera_layout", "cols": cols, "rows": rows, "tiles": list(self.tiles)}

    def _daemon_status(self) -> dict[str, Any]:
        intent = {} if self.arm_requested is None else {"arm_requested": self.arm_requested}
        if self.online:
            frame: dict[str, Any] = {"type": "daemon_status", "state": "online", **intent}
            if self.armed is not None:  # only once arming has been used, like a backend
                frame["armed"] = self.armed  # without arming support omits it
            return frame
        # The gateway's code for motion switched off in its configuration (administrative,
        # not a fault); older clients render detail for a reason they do not know.
        return {
            "type": "daemon_status",
            "state": "offline",
            "reason": "motion_disabled",
            "detail": "gateway: motion disabled (enable_motion: false)",
            **intent,
        }

    def _emit(self, frame: dict[str, Any]) -> str:
        raw = json.dumps(frame)
        if self._on_send is not None:
            self._on_send(raw)
        return raw

    # --- inbound ------------------------------------------------------------------------------

    def handle(self, raw: str | dict[str, Any]) -> list[str]:
        """Apply one client frame; return whatever the robot would say back."""
        message = json.loads(raw) if isinstance(raw, str) else dict(raw)
        self.received.append(message)
        kind = message.get("type")

        if kind == "control":
            # Feeds the dead-man clock BEFORE the online check: the operator demonstrably sent
            # a frame, whether or not the motion stack was up to act on it.
            self._last_control_at = self._elapsed
            if not self.online:
                self.dropped_motion_frames += 1
                return []
            if isinstance(message.get("jog"), dict):
                self.jog = message["jog"]
            replies = []
            pose = message.get("pose")
            # Dropped in SILENCE when unadvertised -- which is what a real robot does with a
            # verb it does not implement, and the behaviour the ack above promises. Serving it
            # anyway would make the double MORE capable than it claims, so a client that
            # ignored the capability gate would pass here and fail on hardware.
            if "pose_targets" not in self.capabilities:
                self.dropped_pose_frames += 1
                pose = None
            if isinstance(pose, dict):
                # pose (capability pose_targets): the double has no IK — it
                # accepts the shape and teleports the arm's telemetry a
                # plausible step so scripts see motion, then runs the same
                # action lifecycle. Geometry truth lives in the SIM stage;
                # this stage rehearses PROTOCOL flow only.
                action_id = message.get("action_id")
                sides = [k[:-4] for k in pose if k.endswith("_arm")]
                if self.estopped:
                    # The gateway refuses a latched pose with ONE terminal frame
                    # (apply_pose: refuse("estop_latched")). Dropping it in silence
                    # stranded a wait=True client into its own 10-15 s timeout — the
                    # wrong estop shape to teach.
                    if action_id:
                        replies.append(self._emit({
                            "type": "action_status", "action_id": action_id,
                            "state": "blocked", "reason": "estop_latched",
                            "ts_ns": time.time_ns()}))
                elif action_id and sides:
                    side = sides[0]
                    # The joints this robot actually HAS for that side. Teleporting a
                    # hard-coded shoulder_pitch invented a telemetry key for an absent
                    # arm -- the same class of lie the vocabulary checks exist to stop.
                    side_joints = [
                        key
                        for key in (self._joint_vocab() or [])
                        if key.startswith(f"{side}_arm_")
                    ]
                    target = pose.get(f"{side}_arm") or {}
                    ok = (target.get("frame") == "base_footprint"
                          and isinstance(target.get("position_m"), list)
                          and len(target["position_m"]) == 3)
                    if self.descriptor is not None and not side_joints:
                        # The gateway draws sides from the arms it has and refuses a
                        # pose for one it doesn't (apply_pose: refuse("empty_pose")).
                        replies.append(self._emit({
                            "type": "action_status", "action_id": action_id,
                            "state": "blocked", "reason": "empty_pose",
                            "ts_ns": time.time_ns()}))
                    elif not ok:
                        replies.append(self._emit({
                            "type": "action_status", "action_id": action_id,
                            "state": "blocked", "reason": "bad_pose",
                            "ts_ns": time.time_ns()}))
                    else:
                        # No descriptor = no vocabulary: the legacy-robot mock stays
                        # permissive and nudges the conventional first joint.
                        self._advance(
                            side_joints[0] if side_joints
                            else f"{side}_arm_shoulder_pitch.pos",
                            -5.0,
                        )
                        for state in self._action_lifecycle():
                            pose_frame: dict[str, Any] = {
                                "type": "action_status",
                                "action_id": action_id, "state": state,
                                "ts_ns": time.time_ns()}
                            if state == "blocked":
                                pose_frame["reason"] = "no_ik:-31"
                            replies.append(self._emit(pose_frame))
            if isinstance(message.get("action"), dict):
                # The gateway checks every key against its keymap -- the calibrated arm
                # joints -- and applies the ones it knows; keys it doesn't (or non-numeric
                # values) collect into `unknown` (nori_ws motion.py apply_action). The mock
                # used to accept ANY spelling and invent a range for it, so a client speaking
                # a different robot's vocabulary stayed green here and failed on hardware.
                # The vocabulary is the descriptor's joint list, the same thing the keymap
                # represents on the wire — see _joint_vocab() for the no-descriptor case.
                joints = self._joint_vocab()
                applied: dict[str, float] = {}
                unknown: list[str] = []
                for key, target in message["action"].items():
                    if (joints is not None and key not in joints) or not isinstance(
                        target, (int, float)
                    ):
                        unknown.append(str(key))
                    else:
                        applied[key] = float(target)
                if not self.estopped:
                    self.action.update(applied)
                    # An absolute target lands in the pose, clamped. Without this a script
                    # that commands a position and then reads telemetry sees nothing move.
                    for key, target in applied.items():
                        self._advance(key, target - self.pose.get(key, 0.0))
                action_id = message.get("action_id")
                if action_id and not self.estopped and not applied:
                    # Nothing matched this robot's key space: refuse loudly, ONE terminal
                    # frame, same reason string as the gateway. Silently accepting used to
                    # strand a real client in a 12 s await-done no-op whenever it spoke a
                    # different robot's vocabulary -- the mock must refuse the same way.
                    refusal: dict[str, Any] = {
                        "type": "action_status",
                        "action_id": action_id,
                        "state": "blocked",
                        "reason": (
                            "unknown_joint:" + ",".join(sorted(unknown))
                            if unknown
                            else "empty_action"
                        ),
                        "ts_ns": time.time_ns(),
                    }
                    replies.append(self._emit(refusal))
                elif action_id:
                    # The full lifecycle, not just the first frame. A real robot answers
                    # accepted -> active -> done; emitting only "accepted" made this double
                    # agree with a client that treated acceptance as completion, so the two
                    # bugs cancelled and the suite stayed green. A test double that models
                    # the bug cannot catch it.
                    for state in self._action_lifecycle():
                        frame: dict[str, Any] = {
                            "type": "action_status",
                            "action_id": action_id,
                            "state": state,
                            "ts_ns": time.time_ns(),
                        }
                        if state == "blocked":
                            # The gateway's string (apply_action: "estop_latched"), not
                            # the telemetry safety STATE "latched" — two vocabularies.
                            frame["reason"] = "estop_latched"
                        replies.append(self._emit(frame))
            return replies
        if kind == "command":
            name = message.get("name")
            if message.get("estop") or name == "estop":
                self.estopped = True
            elif message.get("reset_latch") or name == "reset_latch":
                self.estopped = False
            elif message.get("arm") or name == "arm":
                # The gateway answers an arm/disarm with daemon_status: the truthful armed
                # state, never the button's. This double arms at once while online.
                self.arm_requested = True
                self.armed = self.online
                return [self._emit(self._daemon_status())]
            elif message.get("disarm") or name == "disarm":
                self.arm_requested = False
                self.armed = False
                return [self._emit(self._daemon_status())]
            return []
        if kind == "link":
            mode = message.get("mode")
            if mode in ("lan", "wan"):
                self.link_mode = mode
            return []
        if kind == "record":
            if "record" not in self.capabilities:
                # The gateway with no recorder answers rather than going silent.
                unreachable: dict[str, Any] = {"type": "record_status", "ok": False,
                                               "error": "recorder unreachable"}
                if isinstance(message.get("request_id"), str) and message["request_id"]:
                    unreachable["request_id"] = message["request_id"]
                return [self._emit(unreachable)]
            return [self._emit(self._record(message))]
        if kind == "policy_stream":
            # The A3 gateway ignores this verb and does not advertise it; only a robot that
            # advertises policy_stream (an L2 bridge) answers.
            if "policy_stream" not in self.capabilities:
                return []
            return [self._emit(self._policy_stream(message))]
        if kind == "navigation":
            if "named_navigation" not in self.capabilities:
                return []
            return [self._emit(reply) for reply in self._navigation(message)]
        if kind == "sensor_stream":
            if "sensor_streams" not in self.capabilities:
                return []
            sensor_reply = self._sensor_stream(message)
            return [] if sensor_reply is None else [self._emit(sensor_reply)]
        if kind == "play_sound":
            if "play_sound" not in self.capabilities:
                # The gateway answers "unavailable" when its sound player is down.
                if not self._is_uuid(message.get("request_id")):
                    return []
                return [self._emit({"type": "sound_status",
                                    "request_id": message["request_id"], "ok": False,
                                    "error": "sound playback is unavailable",
                                    "duration_s": 0.0})]
            sound_reply = self._play_sound(message)
            return [] if sound_reply is None else [self._emit(sound_reply)]
        return []  # video/call are bridge-intercepted; no audio device in a double

    def drain_events(self) -> list[str]:
        """Unsolicited lifecycle frames produced by the last step()."""
        events = self._navigation_events
        self._navigation_events = []
        return events

    # The gateway remembers only its last REQUEST_HISTORY replies per session and evicts
    # oldest-WRITTEN first (nori_gateway protocol.py). It is a fixed window, not a true LRU:
    # a cache hit replays the reply but does NOT refresh its position. Matched here exactly,
    # because an unbounded cache would make every retry look idempotent forever and hide what
    # a real robot does when a retry lands after its reply aged out.
    REQUEST_HISTORY = 256

    @staticmethod
    def _is_uuid(value: Any) -> bool:
        """The gateway DROPS a request whose id is not a UUID -- silently, no reply. Enforced
        here so code that mints its own ids fails against the double, not on hardware."""
        if not isinstance(value, str):
            return False
        try:
            uuid.UUID(value)
        except ValueError:
            return False
        return True

    def _remember(
        self,
        cache: OrderedDict[str, dict[str, Any]],
        request_id: str,
        reply: dict[str, Any],
    ) -> None:
        cache[request_id] = dict(reply)
        cache.move_to_end(request_id)
        while len(cache) > self.REQUEST_HISTORY:
            cache.popitem(last=False)

    # The gateway sends the map 640 base64 characters a frame. The mock's room is tiny, so
    # it uses a smaller slice to make a client rebuild it from several chunks, as a real map
    # always is.
    MAP_CHUNK = 64
    PLACE_CLEARANCE_M = 0.3
    PLACE_SNAP_M = 0.3

    @staticmethod
    def _map_cell(x: float, y: float) -> tuple[int, int]:
        return (
            math.floor((x - sim_map.ORIGIN_X) / sim_map.RESOLUTION),
            sim_map.HEIGHT - 1 - math.floor((y - sim_map.ORIGIN_Y) / sim_map.RESOLUTION),
        )

    @classmethod
    def _map_clearance(cls, column: int, row: int) -> float:
        """Metres from a cell's centre to the nearest occupied cell's edge, as the robot's
        place_label measures it."""
        reach = math.ceil(cls.PLACE_CLEARANCE_M / sim_map.RESOLUTION) + 1
        nearest = math.inf
        for dr in range(-reach, reach + 1):
            for dc in range(-reach, reach + 1):
                if sim_map.cell(column + dc, row + dr) == 0:
                    nearest = min(
                        nearest, max(0.0, math.hypot(dc, dr) - 0.5) * sim_map.RESOLUTION
                    )
        return nearest

    def _place_pose(self, x: float, y: float) -> tuple[float, float, str] | str:
        """The robot's placement rule: keep a pose on a free cell with 0.30 m clearance,
        else move it to the nearest such cell within 0.30 m, else refuse (a str)."""
        column, row = self._map_cell(x, y)
        if not (0 <= column < sim_map.WIDTH and 0 <= row < sim_map.HEIGHT):
            return "that point is outside the map"

        def fits(c: int, r: int) -> bool:
            return (
                sim_map.cell(c, r) == 255
                and self._map_clearance(c, r) >= self.PLACE_CLEARANCE_M
            )

        if fits(column, row):
            return x, y, ""
        cells = math.ceil(self.PLACE_SNAP_M / sim_map.RESOLUTION)
        best: tuple[float, float, float] | None = None
        for dr in range(-cells, cells + 1):
            for dc in range(-cells, cells + 1):
                c, r = column + dc, row + dr
                if not fits(c, r):
                    continue
                cx = sim_map.ORIGIN_X + (c + 0.5) * sim_map.RESOLUTION
                cy = sim_map.ORIGIN_Y + (sim_map.HEIGHT - 1 - r + 0.5) * sim_map.RESOLUTION
                moved = math.hypot(cx - x, cy - y)
                if moved <= self.PLACE_SNAP_M and (best is None or moved < best[0]):
                    best = (moved, cx, cy)
        if best is None:
            return (
                "that point is too close to an obstacle or outside the mapped area; "
                "pick a spot in open space"
            )
        return best[1], best[2], f"adjusted: moved {best[0]:.2f} m to keep clear of obstacles"

    @staticmethod
    def _waypoint_frame(waypoint: dict[str, Any]) -> dict[str, Any]:
        return {
            key: waypoint[key]
            for key in ("name", "saved_at_unix", "x", "y", "yaw", "source", "verified")
        }

    def _map_frames(self, request_id: str) -> list[dict[str, Any]]:
        text = sim_map.PNG_BASE64
        total = math.ceil(len(text) / self.MAP_CHUNK)
        frames: list[dict[str, Any]] = []
        for index in range(total):
            frame: dict[str, Any] = {
                "type": "navigation_map",
                "request_id": request_id,
                "map_sha256": self._navigation_map_sha,
                "i": index,
                "n": total,
                "data": text[index * self.MAP_CHUNK : (index + 1) * self.MAP_CHUNK],
            }
            if index == 0:
                frame.update(
                    format="png",
                    bytes=len(base64.b64decode(text)),
                    width=sim_map.WIDTH,
                    height=sim_map.HEIGHT,
                    resolution=sim_map.RESOLUTION,
                    origin={"x": sim_map.ORIGIN_X, "y": sim_map.ORIGIN_Y},
                )
            frames.append(frame)
        return frames

    @staticmethod
    def _wire_number(value: Any) -> float | None:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            return None
        return float(value) if math.isfinite(value) else None

    @staticmethod
    def _is_map_sha(value: Any) -> bool:
        return (
            isinstance(value, str) and len(value) == 64
            and all(character in "0123456789abcdef" for character in value)
        )

    def _navigation(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        request_id = message.get("request_id")
        if not self._is_uuid(request_id):
            return []  # dropped with no reply, exactly as the gateway drops it
        assert isinstance(request_id, str)
        cached = self._navigation_cache.get(request_id)
        if cached is not None:
            return [dict(cached)]
        if request_id in self._navigation_maps_sent:
            return []  # a map is answered once per request id

        def status(with_error: bool = False) -> dict[str, Any]:
            """The trip as it stands. Only a `status` request reports the last trip's
            error; list and edit replies never inherit it."""
            active, last = self._navigation_active, self._navigation_last
            frame: dict[str, Any] = {
                "type": "navigation_status",
                "request_id": request_id,
                "ok": True,
                "state": active["phase"] if active else last["state"] if last else "idle",
                "active": active is not None,
                "map_sha256": self._navigation_map_sha,
            }
            source = active or last
            if source:
                frame["goal_id"] = source["goal_id"]
                if source["name"]:
                    frame["name"] = source["name"]
            if not active and last and with_error and last.get("error"):
                frame["error"] = last["error"]
            if self._navigation_goal_pose is not None:
                frame["goal_pose"] = dict(self._navigation_goal_pose)
            return frame

        def refuse(error: str, **more: Any) -> dict[str, Any]:
            return {**status(), "ok": False, "error": error, **more}

        action = message.get("action")
        raw_name = message.get("name")
        name = " ".join(str(raw_name if raw_name is not None else "").split())
        key = name.casefold()
        expected = self._wire_number(message.get("expected_saved_at_unix"))
        sha = message.get("map_sha256")

        def bad_map(what: str) -> str:
            # The gateway refuses a fingerprint that is not 64 hex characters; the
            # navigation manager refuses one that is not the active map.
            if not self._is_map_sha(sha):
                return f"navigation {action} requires the map_sha256 {what}"
            if sha != self._navigation_map_sha:
                return "the robot's map has changed since this was placed; load the map again"
            return ""

        heading_there = bool(
            name and self._navigation_active
            and str(self._navigation_active["name"]).casefold() == key
        )
        no_place = f"no place named {name!r} exists on the active map"

        def changed(waypoint: dict[str, Any]) -> str:
            if expected is not None and waypoint["saved_at_unix"] != expected:
                return (
                    f"{waypoint['name']!r} was changed by someone else; reload the "
                    "places and try again"
                )
            return ""

        extra: list[dict[str, Any]] = []

        def fail_start(goal_id: str, goal_name: str, error: str) -> dict[str, Any]:
            """A start the robot cannot carry out. From idle the trip is RECORDED as
            failed under its goal id (and that is the reply); with a trip running, that
            trip is left alone and the reply describes it."""
            if self._navigation_active is not None:
                return refuse(error)
            self._navigation_last = {
                "state": "failed", "goal_id": goal_id, "name": goal_name, "error": error,
            }
            self._navigation_goal_pose = None
            return {**status(), "ok": False, "error": error}

        def begin(
            goal_id: str, goal_name: str, goal: dict[str, float], face_travel: bool,
            note: str = "",
        ) -> dict[str, Any]:
            old = self._navigation_active
            if old is not None and old["phase"] == "starting":
                # Its goal is on its way to Nav2: the robot will not replace it yet.
                return refuse("the previous trip is just starting; try again in a moment")
            if old is not None:
                # One client owns every trip here, so a new start replaces a running one,
                # as the robot does for the trip's owner: the old goal ends "canceled".
                ended: dict[str, Any] = {
                    "type": "navigation_status", "ok": True, "state": "canceled",
                    "active": False, "goal_id": old["goal_id"],
                    "map_sha256": self._navigation_map_sha,
                    "error": "replaced by a new goal",
                }
                if old["name"]:
                    ended["name"] = old["name"]
                extra.append(ended)
            # A trip that replaces one already getting ready inherits the wait.
            if old is not None and old["phase"] == "preparing":
                ready_at = old["ready_at"]
            elif self.navigation_prepare_s > 0:
                ready_at = self._elapsed + self.navigation_prepare_s
            else:
                ready_at = 0.0
            self._navigation_active = {
                "goal_id": goal_id, "name": goal_name, "started_at": self._elapsed,
                "phase": "preparing" if ready_at else "starting", "ready_at": ready_at,
                "face_travel": face_travel,
                "from": dict(self._navigation_pose), "goal": dict(goal),
            }
            self._navigation_last = None
            # Without a heading the robot works one out only when the goal is sent: until
            # then the reported yaw is a placeholder.
            self._navigation_goal_pose = {**goal, **({"yaw": 0.0} if face_travel else {})}
            reply = status()
            if note:
                reply["error"] = note
            return reply

        map_verb = action in (
            "get_map", "remember_waypoint_at", "move_waypoint", "rename_waypoint"
        )
        if (map_verb and "navigation_map" not in self.capabilities) or (
            action == "start_pose" and "navigation_goal_pose" not in self.capabilities
        ):
            base = refuse(f"unknown navigation action {action!r}")
        elif action == "get_map":
            if not self.has_map:
                base = refuse("could not read active map")
            else:
                self._navigation_maps_sent.add(request_id)
                return self._map_frames(request_id)
        elif action == "list_waypoints":
            base = status()
            base["waypoints"] = [
                self._waypoint_frame(waypoint)
                for waypoint in sorted(
                    self._navigation_waypoints.values(),
                    key=lambda item: str(item["name"]).casefold(),
                )
            ]
        elif action == "remember_waypoint":
            if not name or self._navigation_active:
                base = refuse(
                    "waypoint name must not be empty" if not name
                    else "cannot remember a waypoint while navigation is active"
                )
            else:
                replaced = key in self._navigation_waypoints
                self._navigation_waypoints[key] = {
                    "name": name, "saved_at_unix": self._elapsed,
                    **self._navigation_pose, "source": "driven", "verified": True,
                }
                base = {**status(), "name": name, "replaced": replaced}
        elif action in ("remember_waypoint_at", "move_waypoint"):
            existing = self._navigation_waypoints.get(key)
            x, y = self._wire_number(message.get("x")), self._wire_number(message.get("y"))
            yaw = self._wire_number(message.get("yaw"))
            if not isinstance(raw_name, str):
                problem = f"navigation {action} requires a name"
            elif x is None or y is None:
                problem = f"navigation {action} requires numeric x and y"
            elif yaw is None:
                problem = f"navigation {action} requires a numeric yaw"
            elif bad_map("the pose was placed on"):
                problem = bad_map("the pose was placed on")
            elif not name:
                problem = "waypoint name must not be empty"
            elif heading_there:
                problem = "the robot is on its way to that place; wait or cancel"
            elif action == "move_waypoint" and existing is None:
                problem = no_place
            elif action == "move_waypoint" and existing is not None and changed(existing):
                problem = changed(existing)
            else:
                problem = ""
            placed = None if problem or x is None or y is None else self._place_pose(x, y)
            if problem or placed is None or isinstance(placed, str) or yaw is None:
                base = refuse(problem or (placed if isinstance(placed, str) else ""), name=name)
            else:
                waypoint = {
                    "name": existing["name"] if action == "move_waypoint" and existing else name,
                    "saved_at_unix": self._elapsed, "x": placed[0], "y": placed[1],
                    "yaw": math.atan2(math.sin(yaw), math.cos(yaw)),
                    "source": "placed", "verified": False,
                }
                self._navigation_waypoints[key] = waypoint
                base = {
                    **status(), "name": waypoint["name"],
                    "waypoint": self._waypoint_frame(waypoint),
                }
                if action == "remember_waypoint_at":
                    base["replaced"] = existing is not None
                if placed[2]:
                    base["error"] = placed[2]
        elif action == "rename_waypoint":
            existing = self._navigation_waypoints.get(key)
            raw_new = message.get("new_name")
            new_name = " ".join(raw_new.split()) if isinstance(raw_new, str) else ""
            new_key = new_name.casefold()
            clash = self._navigation_waypoints.get(new_key) if new_key != key else None
            if not isinstance(raw_name, str):
                problem = "navigation rename_waypoint requires a name"
            elif bad_map("it was made on"):
                problem = bad_map("it was made on")
            elif not new_name:
                problem = "navigation rename_waypoint requires a new_name"
            elif heading_there:
                problem = "the robot is on its way to that place; wait or cancel"
            elif existing is None:
                problem = no_place
            elif changed(existing):
                problem = changed(existing)
            elif clash is not None:
                problem = f"a place named {clash['name']!r} already exists on this map"
            else:
                problem = ""
            if problem or existing is None:
                base = refuse(problem, name=name)
            else:
                renamed = {**existing, "name": new_name, "saved_at_unix": self._elapsed}
                del self._navigation_waypoints[key]
                self._navigation_waypoints[new_key] = renamed
                # `name` is the waypoint as it is now called.
                base = {
                    **status(), "name": new_name,
                    "waypoint": self._waypoint_frame(renamed),
                }
        elif action == "delete_waypoint":
            existing = self._navigation_waypoints.get(key)
            if self._navigation_active:
                problem = "cannot delete a waypoint while navigation is active"
            elif existing is None:
                problem = no_place
            elif expected is not None and existing["saved_at_unix"] != expected:
                problem = "waypoint changed after deletion was prepared; prepare it again"
            else:
                problem = ""
            deleted = not problem
            if deleted:
                del self._navigation_waypoints[key]
            base = {**status(), "ok": deleted, "name": name, "deleted": deleted}
            if not deleted:
                base["error"] = problem
        elif action in ("start", "start_pose") and self.estopped:
            # The robot refuses the goal outright while the software E-stop is latched
            # (nori_navigation manager_node: it will not even submit to Nav2). A double
            # that started driving here would let a client "verify" a path the robot
            # never takes.
            base = refuse("software E-stop is active", state="unavailable")
        elif action == "start":
            goal_id = str(message.get("goal_id", ""))
            target = self._navigation_waypoints.get(key)
            if not self._is_uuid(goal_id):
                base = refuse("navigation start requires a UUID goal_id")
            elif target is None:
                base = fail_start(goal_id, name, no_place)
            else:
                base = begin(
                    goal_id, str(target["name"]),
                    {"x": target["x"], "y": target["y"], "yaw": target["yaw"]}, False,
                )
        elif action == "start_pose":
            goal_id = str(message.get("goal_id", ""))
            x, y = self._wire_number(message.get("x")), self._wire_number(message.get("y"))
            yaw = self._wire_number(message.get("yaw"))
            if not self._is_uuid(goal_id):
                base = refuse("navigation start_pose requires a UUID goal_id")
            elif x is None or y is None:
                base = refuse("navigation start_pose requires numeric x and y")
            elif "yaw" in message and yaw is None:
                base = refuse("navigation start_pose requires a numeric yaw")
            elif not self._is_map_sha(sha):
                base = refuse(bad_map("the pose was placed on"))   # the gateway's answer
            elif bad_map(""):
                base = fail_start(goal_id, "", bad_map(""))
            else:
                placed = self._place_pose(x, y)
                if isinstance(placed, str):
                    base = fail_start(goal_id, "", placed)
                else:
                    face_travel = yaw is None
                    base = begin(
                        goal_id, "",
                        {
                            "x": placed[0], "y": placed[1],
                            "yaw": 0.0 if yaw is None else math.atan2(
                                math.sin(yaw), math.cos(yaw)
                            ),
                        },
                        face_travel, placed[2],
                    )
        elif action == "cancel":
            goal_id = str(message.get("goal_id", ""))
            active = self._navigation_active
            if active and (not goal_id or goal_id == active["goal_id"]):
                self._navigation_last = {
                    "state": "canceled", "goal_id": active["goal_id"],
                    "name": active["name"],
                }
                self._navigation_active = None
                base = status()
            elif not active:
                base = status(with_error=True)   # nothing to cancel: ok, as on the robot
            else:
                base = refuse("navigation goal_id does not match")
        elif action == "status":
            base = status(with_error=True)
        else:
            base = refuse(f"unknown navigation action {action!r}")
        self._remember(self._navigation_cache, request_id, base)
        return [*extra, base]

    def _sensor_status(
        self, request_id: str, *, ok: bool = True, error: str = ""
    ) -> dict[str, Any]:
        result: dict[str, Any] = {
            "type": "sensor_stream_status",
            "request_id": request_id,
            "ok": ok,
            "lidar_hz": self._sensor_lidar_hz,
            "imu_hz": self._sensor_imu_hz,
            "lidar_max_points": self._sensor_lidar_max_points,
            "lidar_available": True,
            "imu_available": True,
        }
        if "navigation_map" in self.capabilities:
            result["pose_hz"] = self._sensor_pose_hz
            # True only once a pose has actually gone out: the reply that turns the
            # stream on always says False, as on the robot.
            result["pose_available"] = (
                self._sensor_pose_hz > 0 and self._sensor_pose_sent and self.localized
            )
        if error:
            result["error"] = error
        return result

    def _sensor_stream(self, message: dict[str, Any]) -> dict[str, Any] | None:
        request_id = message.get("request_id")
        if not self._is_uuid(request_id):
            return None
        assert isinstance(request_id, str)
        cached = self._sensor_cache.get(request_id)
        if cached is not None:
            return dict(cached)
        action = message.get("action")
        if action == "configure":
            # The robot revalidates every bound the client also checks -- a client-side check
            # is a fast failure, never the boundary. Refusing here is what lets a caller that
            # skips the SDK helpers meet the same answer the gateway would give.
            error = ""
            lidar_hz = message.get("lidar_hz")
            imu_hz = message.get("imu_hz")
            points = message.get("lidar_max_points")
            pose_hz = message.get("pose_hz")
            if pose_hz is not None and "navigation_map" not in self.capabilities:
                pose_hz = None  # an older robot ignores a setting it has never heard of
            if pose_hz is not None and not 0.0 <= float(pose_hz) <= 5.0:
                error = "pose_hz must be between 0 and 5"
            elif lidar_hz is not None and not 0.0 <= float(lidar_hz) <= 10.0:
                error = "lidar_hz must be between 0 and 10"
            elif imu_hz is not None and not 0.0 <= float(imu_hz) <= 50.0:
                error = "imu_hz must be between 0 and 50"
            elif points is not None and not 16 <= int(points) <= 1440:
                error = "lidar_max_points must be an integer between 16 and 1440"
            if error:
                result = self._sensor_status(request_id, ok=False, error=error)
            else:
                if lidar_hz is not None:
                    self._sensor_lidar_hz = float(lidar_hz)
                if imu_hz is not None:
                    self._sensor_imu_hz = float(imu_hz)
                if points is not None:
                    self._sensor_lidar_max_points = int(points)
                if pose_hz is not None:
                    if self._sensor_pose_hz == 0 or float(pose_hz) == 0:
                        self._sensor_pose_sent = False
                    self._sensor_pose_hz = float(pose_hz)
                result = self._sensor_status(request_id)
        elif action == "status":
            result = self._sensor_status(request_id)
        else:
            result = self._sensor_status(
                request_id,
                ok=False,
                error=f"unknown sensor stream action {action!r}",
            )
        self._remember(self._sensor_cache, request_id, result)
        return result

    def _play_sound(self, message: dict[str, Any]) -> dict[str, Any] | None:
        """Mirror nori_gateway protocol.py _handle_play_sound: a non-UUID id is dropped, a
        retry replays the remembered reply, and a missing url is refused."""
        request_id = message.get("request_id")
        if not self._is_uuid(request_id):
            return None
        assert isinstance(request_id, str)
        cached = self._sound_cache.get(request_id)
        if cached is not None:
            return dict(cached)
        url = message.get("url")
        if not isinstance(url, str) or not url:
            result = {"type": "sound_status", "request_id": request_id, "ok": False,
                      "error": "play_sound requires a url", "duration_s": 0.0}
        else:
            self.sounds_played.append(url)
            result = {"type": "sound_status", "request_id": request_id, "ok": True,
                      "error": "", "duration_s": float(self.sound_duration_s)}
        self._remember(self._sound_cache, request_id, result)
        return result

    def _mock_stamp(self) -> dict[str, int]:
        sec = int(self._elapsed)
        return {
            "sec": sec,
            "nanosec": int((self._elapsed - sec) * 1_000_000_000),
        }

    def _mock_lidar(self) -> dict[str, Any]:
        points = min(360, self._sensor_lidar_max_points)
        increment = 2.0 * math.pi / max(1, points)
        return {
            "type": "lidar_scan",
            "stamp": self._mock_stamp(),
            "frame_id": "laser",
            "angle_min_rad": -math.pi,
            "angle_max_rad": -math.pi + increment * max(0, points - 1),
            "angle_increment_rad": increment,
            "time_increment_s": 0.1 / max(1, points),
            "scan_time_s": 0.1,
            "range_min_m": 0.05,
            "range_max_m": 12.0,
            "source_points": 360,
            "ranges_m": [
                round(2.0 + 0.25 * math.sin(index * increment), 4)
                for index in range(points)
            ],
            "intensities": [10.0] * points,
        }

    def _mock_imu(self) -> dict[str, Any]:
        return {
            "type": "imu",
            "stamp": self._mock_stamp(),
            "frame_id": "imu_link",
            "orientation_xyzw": [0.0, 0.0, 0.0, 1.0],
            "orientation_covariance": [0.01] * 9,
            "angular_velocity_rad_s": [0.0, 0.0, 0.0],
            "angular_velocity_covariance": [0.01] * 9,
            "linear_acceleration_m_s2": [0.0, 0.0, 9.81],
            "linear_acceleration_covariance": [0.04] * 9,
        }

    def _action_lifecycle(self) -> list[str]:
        """The action_status states this robot would emit, in order.

        A latched robot refuses outright — one terminal frame, no progress. Otherwise it
        acknowledges, moves, and settles, and only that last frame is terminal."""
        if self.estopped:
            return ["blocked"]
        return ["accepted", "active", self.action_outcome]

    def _policy_stream(self, message: dict[str, Any]) -> dict[str, Any]:
        """Answer a policy_stream verb.

        Modelled as REQUEST/REPLY only, deliberately: the real streamer is a ZMQ REP socket
        that cannot push, so it never announces its own death. A double that helpfully emitted
        a failure frame would teach a client to wait for something no robot sends."""
        action = message.get("action")
        if action == "start":
            self.streaming = True
            self.stream_dest = message.get("dest")
            self._frames_sent = 0
        elif action == "stop":
            self.streaming = False
        elif action != "status":
            # Unknown verb: ok:false is ordinary state for this reply, not an error.
            return {"type": "policy_stream_status", "ok": False,
                    "error": f"unknown action {action!r}"}
        if self.streaming:
            self._frames_sent += 30
        return {
            "type": "policy_stream_status",
            "ok": True,
            "streaming": self.streaming,
            "dest": self.stream_dest,
            "fps_out": 14.8 if self.streaming else 0.0,
            "frames_sent": self._frames_sent,
            "dropped": 0,
        }

    def die_mid_stream(self) -> None:
        """Rehearse the failure mode that has no notification: the stream stops and the robot
        says NOTHING. The only way a client finds out is by polling "status"."""
        self.streaming = False

    def perception(self, objects: list[dict[str, Any]] | None = None) -> str:
        """One `perception` frame. Not emitted on a timer -- a robot with no detector running
        sends none at all, which is the common case a client must handle."""
        return self._emit({
            "type": "perception",
            "ts_ns": time.time_ns(),
            "objects": list(objects or []),
        })

    def _record(self, message: dict[str, Any]) -> dict[str, Any]:
        raw_id = message.get("request_id")
        request_id = raw_id if isinstance(raw_id, str) else ""
        correlated = bool(request_id)
        if correlated and request_id in self._record_cache:
            return dict(self._record_cache[request_id])
        action = message.get("action")
        error = ""
        extra: dict[str, Any] = {}
        if action in ("session_start", "start"):
            self._session_open = True
            self._episodes_kept = 0
        elif action == "episode_start":
            if self._open_episode:
                error = "already recording an episode"
            else:
                self._session_open = True
                self._episode_counter += 1
                self._open_episode = f"episode-{self._episode_counter:04d}"
                self._open_episode_id = str(uuid.uuid4())
                self._open_review = message.get("review_required") is True
                self._task = str(message.get("task") or self._task)
                extra["episode_id"] = self._open_episode_id
        elif action in ("episode_stop", "stop", "episode_discard"):
            if not self._open_episode:
                error = "not recording"
            else:
                extra["episode_id"] = self._open_episode_id
                if action != "episode_discard":
                    if self._open_review:
                        # Held for an explicit Keep or Reject; not kept until then.
                        self._pending_reviews[self._open_episode_id] = self._task
                    else:
                        self._episodes_kept += 1
                self._open_episode = ""
                self._open_episode_id = ""
                self._open_review = False
        elif action in ("episode_keep", "episode_reject"):
            episode_id = message.get("episode_id")
            if not isinstance(episode_id, str) or episode_id not in self._pending_reviews:
                error = "no take awaiting review with that episode_id"
            else:
                del self._pending_reviews[episode_id]
                if action == "episode_keep":
                    self._episodes_kept += 1
                extra["episode_id"] = episode_id
        elif action == "review_status":
            extra["review_supported"] = True
            extra["pending_reviews"] = [
                {"episode_id": e, "task": t} for e, t in self._pending_reviews.items()
            ]
            if self._open_review:
                extra["active_review_episode_id"] = self._open_episode_id
        elif action in ("session_end", "session_discard", "discard", "discard_last"):
            # All four just close the session, ok:true — gateway-verbatim. Episode-as-unit
            # means each finalized episode already shipped independently, so "discard" here
            # deletes nothing on this stack (it DOES destroy data on the L2 stack, which is
            # why DESTRUCTIVE_RECORD_VERBS cannot classify it statically).
            self._session_open = False
        elif action != "status":
            error = f"unknown action {action}"
        frame: dict[str, Any] = {
            "type": "record_status",
            "ok": not error,
            "recording": bool(self._open_episode),
            "session_open": self._session_open,
            "episodes_kept": self._episodes_kept,
            "episode": self._open_episode or None,
            "free_gb": 42.0,
        }
        frame.update(extra)
        if error:
            frame["error"] = error
        if correlated:
            frame["request_id"] = request_id
            if not error:
                self._remember_record(request_id, frame)
        return frame

    def _remember_record(self, request_id: str, reply: dict[str, Any]) -> None:
        self._record_cache[request_id] = dict(reply)
        self._record_cache.move_to_end(request_id)
        while len(self._record_cache) > 128:
            self._record_cache.popitem(last=False)


__all__ = [
    "A3_DESCRIPTOR",
    "CENTRAL_LIFT_MM_PER_S",
    "DEFAULT_DESCRIPTOR",
    "DEFAULT_LINK_MODE",
    "JOG_SCALE",
    "LAYOUT_REPEATS",
    "TASK_SHORTS",
    "WATCHDOG_PROFILES",
    "MockRobot",
]
