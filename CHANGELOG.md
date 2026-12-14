# Changelog

Newest first. Every release so far targets **nori-protocol v1**. See the Status section of
`README.md` for what is and isn't hardware-verified.

## 1.2.0 — unreleased

Additive, plus the three behaviour changes at the end.

**The saved map, places by pose, and driving to a point.** Gated on the robot advertising
`navigation_map` and `navigation_goal_pose`.

- `get_navigation_map()` returns a `NavigationMap`: the saved map as a PNG with its size,
  resolution and origin. `to_pixel()` / `to_map()` are for drawing; `to_cell()`,
  `contains()` and `value_at()` use the robot's own rule for which cell a point is in.
  `rows()` decodes the image with the standard library alone. The last map is cached by
  fingerprint.
- `list_waypoints()` carries each place's `pose`, `source` and `verified`.
  `remember_waypoint_at()`, `move_waypoint()` and `rename_waypoint()` edit places;
  `expected_saved_at_unix` makes an edit or a delete conditional on the place being
  unchanged.
- `navigate_to_pose(x, y, map_sha256, *, yaw=None)` **moves the robot** to a point on the
  map. Otherwise it is the same trip as `navigate_to_waypoint()`.
- `configure_sensor_streams(pose_hz=...)` turns on `map_pose` frames: the robot's pose on
  its saved map, sent only while it is localized there.
- `NavigationStatus` gains `goal_pose`, the stored `waypoint`, `adjusted`, `note` and the
  `preparing` state. `map_sha256` is the robot's active map on every status.
- `RobotUnreachable` gains `goal_id`, the goal to cancel or await when a start's reply is
  lost.

The robot checks every pose against its saved map. It keeps the pose, moves it up to 0.30 m
to stay clear of obstacles (`ok` stays true, `adjusted` is true and `note` says how far), or
refuses it. A pose placed on a map that is no longer active is refused, which is why every
pose travels with a `map_sha256`. Values the robot would refuse outright raise before
anything is sent. `yaw` and `timeout` are keyword-only on the new verbs.

A map the robot refuses raises `TeleopError`; a transfer that does not complete raises
`RobotUnreachable`. A partial map is never returned.

**`MockRobot`** has a saved map (`nori_sdk.mock.sim_map`) and the robot's placement rule,
and follows the robot where client code most easily goes wrong: a start is acknowledged as
`starting` or `preparing`, a redirect sent too early is refused, a start that cannot be
carried out is recorded as `failed`, and refusals use the robot's wording.

**Playing a sound-library clip.** Gated on the robot advertising `play_sound`. Matches the
TypeScript SDK's `playSound()` (1.3.0).

- `play_sound(url, sound_id="", gain=1.0)` plays one clip on the robot speaker from the
  backend's presigned link (`GET /sounds/{id}/url`). It returns a `SoundStatus` (`ok`,
  `error`, `duration_s`) when the clip finishes, not when it starts; the default timeout is
  40 s. A newer `play_sound` preempts the clip, which then returns `ok=False`,
  `error="preempted"`. Retries reuse the request id, so a clip never plays twice.
- The mock robot advertises `play_sound`, records `sounds_played` and "plays" each clip for
  `sound_duration_s`.

**Conformance with the spec and the A3 gateway.** A review against nori-protocol and the
gateway (2026-12-14) found requests the robot would refuse and replies whose fields were
dropped.

- `record_confirmed(action, ..., episode_id=, review_required=, stereo=)`: a correlated
  recording verb, sent with a request id, resent with the same id until answered, and
  completed only by the reply that echoes it. The A3 review flow (`episode_keep` /
  `episode_reject`) needs it; they used to be impossible to send correctly.
  It resends only once this connection has seen the robot echo a request id (the gateway
  dedupes by id); until then it sends once. On a robot that never echoes (L2, older A3) the
  first call fails after the verb has run once, and later calls are refused: use `record()`.
- `RecordState` gains `request_id`, `episode_id`, `review_supported`,
  `active_review_episode_id`, `pending_reviews` (`PendingReview`), `episode_removed`,
  `stereo`, `session`, `dropped_frames_est` and `queue_drops`.
- `Telemetry` gains `battery_percent`, `errors`, `link_stats`, `throttle_flags`,
  `robot_mic_live`, `robot_local_mic_muted` and `raw`. `Alert` gains `hottest_c`;
  `DaemonStatus` gains `arm_requested`, `activation`, `activation_detail`, `estop`,
  `estop_detail`; `Perception` gains `source`.
- The mock robot reports arming on `daemon_status`, supports the review verbs and
  correlated record replies, answers `play_sound` / `record` like the gateway when the
  capability is off, ignores `policy_stream` unless advertised, never sends an empty camera
  layout, and uses the gateway's `motion_disabled` reason.
- New tests hold the SDK to the spec in both directions (`test_spec_coverage.py`) and
  validate every frame the mock emits (`test_mock_frames_validate.py`).

**Behaviour changes**

- Frame builders raise `ValueError` for input the robot would refuse, instead of sending it:
  `play_sound` gain outside 0-1 or a non-https link; video bitrate <= 0, an unknown video
  quality or link mode; `call()` with neither state nor mic_muted; an unknown
  `policy_stream` action or dest; record tags or notes over the spec's limits; waypoint names
  outside 1-100 characters; `episode_keep` / `episode_reject` without an episode_id.
- `policy_stream()` raises `TeleopError` at once on a robot that does not advertise
  `policy_stream` (every A3), instead of waiting out its timeout.
- `record()` refuses `episode_keep` / `episode_reject` (use `record_confirmed`), and a
  `record_status` echoing another client's request id no longer completes `record()`.

- A start from the session that owns a running trip now replaces it. The old goal ends
  `canceled` with `error == "replaced by a new goal"`. It used to be refused with
  "navigation is active". The robot can still refuse ("try again in a moment") while the
  earlier trip is starting or being canceled.
- `await_navigation()` waits 300 s by default (was 120 s), because a robot can spend one to
  three minutes in `preparing`. It also answers at once for any of the last 32 finished
  goals.
- `navigate_to_waypoint()` waits 10 s for its acknowledgement by default (was 5 s).

## 1.1.0 — 2026-08-31

Additive.

- **Named navigation**, gated on `named_navigation`: `remember_waypoint()`,
  `list_waypoints()`, `delete_waypoint()`, `navigate_to_waypoint()`, `cancel_navigation()`,
  `get_navigation_status()`, `await_navigation()` and the `navigation_status` property. A
  refusal (`ok=False`) is returned, not raised.
- **`RobotUnreachable`**: when the robot does not answer a correlated request, the SDK
  raises instead of inventing a status. A lost reply is not a lost command, so the robot
  may still be acting. `.last_known` is the robot's last real snapshot. Requests are retried
  under the same `request_id`, which the robot treats as idempotent.
- **Unknown lifecycle states are kept verbatim** and are never terminal, so
  `await_navigation()` cannot report a goal finished while the robot drives on.
- **LiDAR and IMU streams**, gated on `sensor_streams`: `configure_sensor_streams()`,
  `get_sensor_stream_status()` and the `lidar_scan`, `imu_sample` and
  `sensor_stream_status` properties. Both are off until asked for. A non-finite reading
  parses to `None`.
- **`MockRobot`** simulates waypoints, a goal lifecycle driven from `step()`, the software
  E-stop gate on navigation, and the robot's 256-reply idempotency window.

## 1.0.1 — 2026-08-26

- `JogBuilder.arm()` accepts task-space verbs (`x`, `y`, `z`, `pitch`, `yaw`) in strict
  mode on robots that advertise `descriptor.jog_scale.task`. `shoulder_pan` is the
  deprecated alias of `yaw`.
- The mock accepts the `session_discard`, `discard` and `discard_last` record verbs.

## 1.0.0 — 2026-08-25

First public release.

- **`estop()` raises `TeleopError` on a dead control channel**, in every mode. A bare
  `finally: robot.estop()` should catch it, or the raise masks the original exception.
- **`estop_confirmed()`** sends the E-stop and awaits the robot reporting the latch in
  telemetry. It raises when no latch is seen, and the only safe reading of that is "not
  stopped".
- **Base sign convention**: raw REP-103, +angular turns left, pinned against the spec
  fixture by a conformance test.
- **Link mode**: LAN detection reads the nominated ICE pair and never calls a VPN or tunnel
  path "lan".
- **Unattended runs**: a mid-session `robot_here` no longer marks a healthy session
  disconnected; `frames()` and `snapshot()` raise a named error when no video track
  arrives; `stream()` consumers are woken when the session stops.
- **The mock refuses what the robot refuses**: unknown action keys, a pose for an arm the
  robot lacks, and motion while latched. Its default capabilities match a healthy A3.
- Removed the inert `RemoteTeleop(protocol_version=...)` argument.

Earlier pre-release history is in the git log.
