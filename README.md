# nori-sdk (Python)

Python operator client for Nori robots. Speaks **nori-protocol** over a WebRTC data channel —
the same wire dialect as the TypeScript `@nori/sdk` the web app uses, and the same one the
robot's ROS 2 gateway implements.

It exists for the clients a browser SDK can't serve: headless scripts, policy and agent
drivers, dataset tooling, CI that drives a robot (or a mock) without a browser.

> **Status: stable (v1, on PyPI).** The protocol, types, motion helpers and mock are
> complete, tested and spec-conformant, and `RemoteTeleop` has driven A3 hardware. See
> [Status](#status) for what is and isn't hardware-verified.

## Install

```bash
pip install "nori-sdk[all]"        # session + Supabase signaling
pip install nori-sdk               # protocol only, zero dependencies
```

## Start here: no hardware, no credentials

```bash
pip install -e .            # no extras needed — there is no peer connection
python examples/mock_pick_place.py
```

That drives a `MockRobot` through a real session: discover the descriptor, check motion
health, jog the base, command an absolute move and wait for the verdict, record an episode,
read telemetry, E-STOP. Every line runs unchanged against a real robot — **one line differs**:

```python
async with mock_session() as robot:                          # development
async with RemoteTeleop(SupabaseSignaling(...)) as robot:    # hardware
```

`mock_session()` is the supported way to develop against the double; don't reach for
`teleop._control` or `_handle_frame`, which the test suite uses and which carry no
compatibility promise. Pass a configured robot to rehearse what hardware won't produce on
demand — `MockRobot(online=False)` (motion stack down), `accepted=False` (session refused),
`descriptor=None` (legacy robot, no descriptor), `cameras=False` (no camera layout),
`action_outcome="clamped"` (a move that lands somewhere other than commanded).

The mock **enforces the watchdog**: control-frame silence past `t_stop_ms` stops the motion
and reports `safe_hold`, and `link("lan"|"wan")` selects which profile it enforces. That is
deliberate — it is the one rule a script can violate and still appear to work locally, so the
double has to punish it here rather than let hardware do it. It also integrates a pose, so
telemetry responds to what you commanded.

**What a green mock run does not prove:** ICE, TURN, bandwidth, video, or real timing. It
means your logic is right, not that your network is. Also not produced by the mock:
`perception` and `error` frames (both are modelled and parse — the double just never
emits them), motor faults, thermals, and a daemon that goes offline mid-session.

## Quickstart (against a robot)

```python
import asyncio
from nori_sdk import RemoteTeleop, SupabaseSignaling, UserAuth
from nori_sdk.motion import JogBuilder

async def main():
    auth = UserAuth(SUPABASE_URL, ANON_KEY, "me@example.com", "password")
    signaling = SupabaseSignaling(
        SUPABASE_URL, ANON_KEY, room=ROBOT_SERIAL, token_provider=auth.token
    )

    async with RemoteTeleop(signaling) as robot:
        info = await robot.wait_ready()
        print(info.descriptor.joints)          # never hard-code a joint list

        jog = JogBuilder(info.descriptor).base(linear=0.4).build()
        await robot.jog(jog, duration=1.5)     # streams at 20 Hz, then stops cleanly

        await robot.action({"left_arm_gripper.pos": 30}, wait=True)

        async for telemetry in robot.stream("telemetry"):
            print(telemetry.state)
            break

asyncio.run(main())
```

**The one thing to internalize:** the robot's watchdog treats silence as an absent operator.
A jog stream that stops *is* a stop command. `jog(payload, duration=...)` handles the
repetition for you; if you drive the stream yourself, resend inside
`info.watchdog_profile.t_warn_ms` (150 ms on LAN, 300 ms on WAN).

## Layering

Mirrors the TypeScript package's subpath exports, so you only pay for what you use. The heavy
imports are lazy — `import nori_sdk` never pulls in aiortc.

| Module | Needs | What it is |
|---|---|---|
| `nori_sdk.protocol`, `.types`, `.motion` | nothing | Build and parse every frame; descriptor-driven jog/action helpers |
| `nori_sdk.signaling` | nothing | The transport contract — bring your own |
| `nori_sdk.teleop` | `aiortc` | The live session (`RemoteTeleop`) |
| `nori_sdk.signaling_supabase` | `websocket-client` | Reference Supabase Realtime transport |
| `nori_sdk.mock` | nothing | `mock_session()`, `MockRobot`, loopback signaling — hardware-free development and CI |

## API reference

Everything below is public and covered by `tests/test_public_api.py`, which pins the surface
so it cannot drift by accident. Anything with a leading underscore is internal and may change
in a patch release — including `teleop._control` and `teleop._handle_frame`, which the test
suite uses and `mock_session()` exists to replace.

### The session — `RemoteTeleop`

| | |
|---|---|
| **Lifecycle** | `start()` · `stop()` · `async with` · `wait_connected()` · `wait_ready() -> RobotInfo` |
| **State** (properties) | `status` · `info` · `telemetry` · `daemon_status` · `camera_layout` · `is_connected` |
| **Motion** | `jog(payload, duration=)` · `set_jog(payload)` · `stop_jog()` · `action(targets, wait=)` · `pose(side, position_m, orientation_xyzw=, wait=)` |
| **Safety** | `estop()` · `estop_confirmed(timeout=)` · `reset_latch()` · `reset_arm(arm)` |
| **Recording** | `record(verb, task=)` · `record_confirmed(verb, task=, episode_id=, review_required=)` (A3, correlated) |
| **Navigation** | `list_waypoints()` · `remember_waypoint(name)` · `delete_waypoint(name)` · `navigate_to_waypoint(name)` · `navigate_to_pose(x, y, map_sha256, yaw=)` · `cancel_navigation()` · `await_navigation(goal_id)` · `get_navigation_status()` |
| **Map** | `get_navigation_map()` · `remember_waypoint_at()` · `move_waypoint()` · `rename_waypoint()` |
| **Sensors** | `configure_sensor_streams(lidar_hz=, imu_hz=, pose_hz=)` · `get_sensor_stream_status()` |
| **Sound** | `play_sound(url, sound_id=, gain=) -> SoundStatus` (capability `play_sound`) |
| **Video** | `set_video_bitrate(kbps)` · `set_video_paused(bool)` · `frames()` · `snapshot(role=)` |
| **Events** | `on(kind, cb) -> unsubscribe` · `stream(kind)` |

Three ways to jog, and the difference is **who owns the repetition** — the thing worth
getting right, because the robot stops when frames stop:

| Call | Who resends | Use for |
|---|---|---|
| `jog(payload, duration=…)` | the SDK, for a fixed time, then zeroes | scripts |
| `set_jog(payload)` | the SDK, until you clear it | interactive drivers |
| `protocol.control_jog(…)` | **you**, inside `t_warn_ms` | your own transport |

`estop()` is the one verb that **raises** on a dead control channel — in every mode, not just
strict — because an E-STOP that silently went nowhere must not read as success (every other
verb drops silently there, correctly: the watchdog makes the drop meaningless). Delivery is
still not execution, so unattended runs use `estop_confirmed()`, which awaits the robot
*reporting* the latch in telemetry and raises if it never does.

`frames()` and `snapshot()` return `Any` because their type comes from `av`, an optional
dependency — they yield `av.VideoFrame` when the `webrtc` extra is installed. Both raise a
named `TeleopError` when no video track arrives within `track_timeout`: a session is
perfectly healthy with video down, and an unattended caller needs an error, not a hang.

#### Cartesian pose targets — `pose()`

`pose(side, position_m, orientation_xyzw=None, wait=False)` commands an absolute
gripper-TCP pose and the **robot solves the IK on-board** — the wire never carries joint
solutions, so every client shares one IK implementation instead of each shipping its
own. Metres in `base_footprint` (fixed to the
robot, stable across lift travel), REP-103 axes, optional ROS-order quaternion — omit it
for "get the gripper to this point, any wrist angle" (v1 solves at the current wrist, so a
position-only failure is worth retrying with an explicit orientation).

```python
if robot.info.supports("pose_targets"):
    status = await robot.pose("right", [0.42, -0.18, 0.95], wait=True)
    print(status.state, status.reason)   # e.g. "done" "" — or "blocked" "no_ik_solution"
```

Three things distinguish it from `action()`:

- **Capability-gated.** Gate on `info.supports("pose_targets")` — a robot without it
  ignores the frame silently, so `pose()` raises on an *explicit* absence rather than
  letting a script hang to its timeout. A legacy ack (no capabilities field) passes
  through, per the probe-or-assume-legacy contract.
- **Failure is a modelled reply, not an exception.** The awaited status ends `blocked`
  with a reason that tells you what to do next: `no_ik_solution` (full pose: don't retry
  at this lift height), `ik_timeout` / `ik_no_reply` (retry), `config_jump` (waypoint the
  move), `lift_moved` (re-send to re-solve), `limit:<joint>`, `singularity`, `collision`,
  `frame:<name>`. The set is open — render unknown reasons, never fail on one.
- **Terminal states are driven by observed motion**, never by the solver returning: the
  intermediate `active` means solved-and-tracking, and a pose that stops progressing ends
  `blocked` with the live Servo status named — there is no accepted-then-nothing state.

One arm per call (arms fail independently); the gripper stays on `action()`; the lift
never moves implicitly — a pose out of reach at the current lift height is a refusal.

### Wire types — `nori_sdk.types`

`RobotInfo` · `RobotDescriptor` · `WatchdogProfile` · `Telemetry` · `CameraLayout` ·
`DaemonStatus` · `ActionStatus` · `RecordState` · `PolicyStreamStatus` · `Perception` ·
`RobotError` · `ConnectStatus`, plus `TERMINAL_ACTION_STATES` and `RECOVERY_ERROR_CODES`.

Four have sharp edges worth knowing before you use them:

- **`DaemonStatus.from_wire` and `CameraLayout.from_wire` can return `None`**, meaning *drop
  this frame and keep what you had*. Adopting the malformed frame would invent a state the
  robot never reported — a fake outage, or a blanked camera grid.
- **`ActionStatus.done` is not success.** Terminal is `done | blocked | clamped | timeout`;
  `clamped` finished somewhere other than you asked. Check `.succeeded`.
- **`RobotInfo.capabilities` is three-valued.** `None` means the robot did not say, which is
  not "supports nothing" — use `.supports(verb)`, which returns `True`/`False`/`None`.
- **`RobotInfo.model` is advisory.** Branch on `descriptor` and `capabilities` so a model this
  SDK has never heard of still works.

#### Navigation and the map

`navigate_to_waypoint()` and `navigate_to_pose()` **move the robot**. Both return when the
robot acknowledges the request; pass the reply's `goal_id` to `await_navigation()` for the
outcome. A refusal comes back as `ok=False`. A reply that never arrives raises
`RobotUnreachable`, and the robot may still be acting on the request.

On robots that advertise `navigation_map` and `navigation_goal_pose`:

```python
status = await robot.get_navigation_status()
room = await robot.get_navigation_map(map_sha256=status.map_sha256)   # a NavigationMap

for place in (await robot.list_waypoints()).waypoints or ():
    print(place.name, place.pose, place.source, place.verified)

started = await robot.navigate_to_pose(1.0, 0.5, room.map_sha256)     # MOVES THE ROBOT
if not started.ok:
    raise SystemExit(started.error)
print((await robot.await_navigation(started.goal_id)).state)
```

- **Poses** are metres and radians in the saved map's frame: x to the right and y up on the
  image, yaw counter-clockwise from +x. `NavigationMap.to_pixel()` / `to_map()` convert for
  drawing; `to_cell()` and `value_at()` say which cell a point is in.
- **The robot checks every pose against its map.** It keeps it, moves it up to 0.30 m to
  stay clear of obstacles (`adjusted` is true and `note` says how far), or refuses it.
- **`map_sha256`** names the map a pose was placed on. The robot refuses a pose placed on a
  map that is no longer active; every `NavigationStatus` carries the active one.
- **A new start replaces your own running trip.** The old goal ends `canceled` with
  `error == "replaced by a new goal"`. Another session's trip is never replaced.
- **A start is acknowledged as `starting` or `preparing`.** A robot whose navigation was
  not running can spend one to three minutes in `preparing` before it moves.
- **The robot's pose**: `configure_sensor_streams(pose_hz=2)` turns on `map_pose` frames
  (`robot.on("map_pose", ...)` or the `map_pose` property). They arrive only while the
  robot is localized on its saved map.

### Frame vocabulary — `nori_sdk.protocol`

Builders (`control_jog`, `control_action`, `control_leader`, `control_reset`, `command`,
`video_*`, `link`, `record`, `policy_stream`, `call`) plus `encode` / `decode`,
`INBOUND_KINDS` / `OUTBOUND_KINDS`, `RecordVerb` and `DESTRUCTIVE_RECORD_VERBS`.

Reach for this to drive your own transport, or to read a field this SDK does not model yet:
`decode()` always returns the untouched dict as its third element, whereas `on()` and
`stream()` hand you the parsed object.

`DESTRUCTIVE_RECORD_VERBS` deliberately omits `discard`, which **destroys data on L2 and
keeps it on A3** — no static set can classify a verb whose meaning inverts per stack.

### Motion helpers — `nori_sdk.motion`

`JogBuilder` · `joints_by_group` · `joint_group` · `joint_short` · `scale_to_range` · `clamp`.
All descriptor-driven: pass `info.descriptor` and a DOF the robot lacks raises instead of
being silently dropped robot-side. Robots that advertise `jog_scale.task` also take
task-space verbs (`x`/`y`/`z`/`pitch`/`yaw` — `shoulder_pan` is the deprecated alias of
`yaw`) through the same `arm()` call.

### Mock — `nori_sdk.mock`

`mock_session()` · `MockRobot` · `LoopbackSignaling` · `loopback_pair`, plus
`WATCHDOG_PROFILES`, `JOG_SCALE` and `DEFAULT_DESCRIPTOR` for tests that need the numbers.
`nori_sdk.mock.sim_map` is the double's saved map: a 4 m x 3 m room with walls, a cabinet
and an unseen corner.

For navigation the double follows the robot where client code most easily goes wrong. A
start is acknowledged as `starting`, or `preparing` with `navigation_prepare_s=`. A redirect
sent before the earlier trip is under way is refused. `robot_double.localized = False`
stops the pose stream, and `has_map=False` refuses `get_map`.

### Auth — `nori_sdk.auth`

`UserAuth` · `DeviceAuth` · `AuthError`. Both are token providers for `SupabaseSignaling`.

## Design decisions

**Asyncio-native.** aiortc is asyncio, so the core is too. Callbacks may be sync or async;
`session.on(kind, cb)` and `async for x in session.stream(kind)` both work.

**The operator is always the answerer.** The robot offers, we answer, and a fresh peer
connection is built per offer because the robot restarts its pipeline each session. This is
protocol, not implementation detail.

**Nothing is hard-coded per robot model.** Joints, base DOFs, lifts, cameras and ranges all
come from the `ack` descriptor.

**Failures are named.** `ConnectStatus.failure` distinguishes `signaling_unreachable`,
`robot_absent`, `session_rejected`, `negotiation_failed` and `ice_failed`, so a script can log
"my network is broken" separately from "the robot is off" without parsing prose.

**Two divergences from the browser SDK**, both forced by aiortc:

1. **Outbound ICE is not trickled.** aiortc completes gathering inside
   `setLocalDescription`, so our candidates ride in the answer SDP and `send_ice()` is never
   called outbound. Inbound trickled candidates from the robot are still accepted. Setup is
   slightly slower; the result is identical.
2. **No adaptive bitrate loop.** The browser adapts the robot's encoder from live `getStats`.
   A script usually wants a fixed quality, so `set_video_bitrate()` is manual.

## Staying in sync with the TypeScript SDK

Three hand-written implementations speak one protocol: `@nori/sdk` (TypeScript), this
package, and the robot's gateway. The wire contract between them is not hand-verified. It
lives in [`Nori-Robotics/Nori-Protocol`](https://github.com/Nori-Robotics/Nori-Protocol) as
JSON Schema plus golden fixtures, in two layers: `daemon/` (what a motion daemon speaks over
its control port) and `session/` (what a client speaks over the data channel, this SDK's
layer).

`tests/test_conformance.py` runs this SDK against those files in both directions: every
golden frame a robot can send must decode, and every frame this SDK builds must validate
against the schema.

### Mounting the spec

```bash
git submodule add git@github.com:Nori-Robotics/Nori-Protocol.git spec/nori-protocol
```

Or point the suite at a local checkout, which is also how to test a spec change before
pushing it:

```bash
NORI_PROTOCOL_DIR=/path/to/nori-protocol pytest
```

With neither, the conformance tests skip rather than fail.

### The xfail policy

A known divergence from the spec is marked `xfail(strict=True)` with a reason naming its
consequence. The suite stays green, the gap is documented where it will be found, and the
test fails the build the moment somebody fixes it, forcing the marker off. The list is
currently empty. A fix is not done until a mutation reverting it fails exactly one named
test; `tools/mutate.py` runs them.

## Status

The whole suite runs with no hardware, no network and no WebRTC stack.

Verified against the spec:

- Every frame-building function in `protocol.py` validates against `nori-protocol`, and
  every golden fixture from both spec layers decodes.
- `MockRobot` is pinned against the real gateway's frame order, record lifecycle,
  request-id idempotency window and UUID-only request ids.

Verified on A3 hardware, end to end through this SDK:

- `RemoteTeleop`'s WebRTC path against the robot's GStreamer stack, the control channel,
  and live jog and action driving, including the watchdog keep-alives inside
  `action(wait=True)` and `pose(wait=True)`.
- `SupabaseSignaling` against the live Realtime service.
- Link-mode `lan` detection, which never calls a VPN or tunnel path "lan".
- `estop_confirmed()`: fast confirmation on a healthy channel, and a raise when the latch
  report cannot make it back.
- `pose()` to a terminal verdict.
- The base sign convention: +angular turns the robot left.

Not yet verified on hardware:

- `frames(track_timeout=)` and the stream shutdown wake-up.
- Named navigation, the LiDAR and IMU streams, the map, places by pose and
  `navigate_to_pose()`. All are conformance-validated and exercised against `MockRobot`,
  but no goal has been driven on a robot through this SDK. Keep a physical E-stop within
  reach.

Planned:

- A Gym-style environment wrapper built from the descriptor.
- A policy runner that owns keepalives, health checks, clean stop and E-stop on exception.
- A small CLI for connection diagnostics.
- Auto-reconnecting sessions.

Not built:

- Adaptive bitrate, and per-camera decode helpers beyond `snapshot(role=...)`.
- Two-way audio (`call` verbs are in the vocabulary, not in the session).
- A synchronous facade.
- VR mapping, the agent-tool manifest and the 3D model helpers, which are TypeScript-only.
- Robot nicknames, robot lists and REST calls, which live in the app and backend.

## Development

```bash
python -m venv .venv && .venv/bin/pip install -e ".[dev]"
.venv/bin/pytest -q
```

Every test runs without a robot, a network or a WebRTC stack. That is a deliberate property —
keep it.
