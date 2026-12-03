"""The saved map, waypoints by pose and trips to a point, end to end against the double.

`navigate_to_pose` is the second verb in this SDK that makes the robot drive itself, so the
refusals and the replace rule carry the weight: a point the robot cannot place must not move
it, and a trip that is replaced must say so to whoever is waiting on it.
"""

from __future__ import annotations

import asyncio
import base64
import json
import math
from typing import Any

import pytest

from nori_sdk import (
    MAP_FREE,
    MAP_OCCUPIED,
    MAP_UNKNOWN,
    MapPose,
    NavigationMap,
    RobotUnreachable,
    TeleopError,
)
from nori_sdk.mock import MockRobot, mock_session, sim_map

SHA = "a" * 64


async def under_way(robot: Any, goal_id: str | None) -> None:
    """Wait until the trip is actually moving. A robot refuses to replace a trip whose
    goal is still on its way to Nav2 ("try again in a moment"), so a redirect waits."""
    for _ in range(200):
        status = robot.navigation_status
        if status is not None and status.goal_id == goal_id and status.state == "navigating":
            return
        await asyncio.sleep(0.01)
    raise AssertionError("the trip never got under way")


class NoMap(MockRobot):
    """Refuses get_map the way a robot with no saved map does."""

    def _navigation(self, message: dict[str, Any]) -> list[dict[str, Any]]:
        if message.get("action") == "get_map":
            return [{
                "type": "navigation_status", "request_id": message["request_id"],
                "ok": False, "state": "idle", "active": False,
                "error": "could not read active map",
            }]
        return super()._navigation(message)


class SilentMap(MockRobot):
    """Never answers get_map: a lost request, or a link that died mid-transfer."""

    def __init__(self, after_chunks: int = 0, **kwargs: Any) -> None:
        super().__init__(**kwargs)
        self.after_chunks = after_chunks
        self.requests: list[dict[str, Any]] = []

    def handle(self, raw: str | dict[str, Any]) -> list[str]:
        message = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if message.get("type") == "navigation" and message.get("action") == "get_map":
            self.requests.append(message)
            return super().handle(raw)[: self.after_chunks]
        return super().handle(raw)


# --- map arithmetic --------------------------------------------------------------------------


def a_map() -> NavigationMap:
    return NavigationMap(
        map_sha256=SHA, width=sim_map.WIDTH, height=sim_map.HEIGHT,
        resolution=sim_map.RESOLUTION, origin_x=sim_map.ORIGIN_X, origin_y=sim_map.ORIGIN_Y,
        png=base64.b64decode(sim_map.PNG_BASE64),
    )


def test_the_origin_is_the_bottom_left_and_y_runs_up():
    room = a_map()
    assert room.to_pixel(-1.0, -0.5) == (0.0, 60.0)
    assert room.to_pixel(3.0, 2.5) == pytest.approx((80.0, 0.0))
    x, y = room.to_map(*room.to_pixel(1.234, 0.777))
    assert (x, y) == pytest.approx((1.234, 0.777))
    assert room.contains(0.0, 0.0) and not room.contains(-1.01, 0.0)
    assert not room.contains(0.0, 2.51)


def test_a_point_on_an_edge_or_a_grid_line_is_in_the_cell_the_robot_puts_it_in():
    """The robot floors (y - origin) / resolution, so a point on a grid line belongs to the
    cell ABOVE it: the map's bottom and left edges are on the map, its top and right edges
    are not. Flooring the drawing transform gets every one of these wrong."""
    room = a_map()
    assert room.to_cell(-1.0, -0.5) == (0, 59)               # the bottom-left corner
    assert room.contains(0.0, -0.5) and room.value_at(0.0, -0.5) == MAP_OCCUPIED
    assert room.to_cell(0.0, 2.5) is None                    # the top edge: outside
    assert room.to_cell(3.0, 0.0) is None                    # the right edge: outside
    assert room.to_cell(2.999, 2.499) == (79, 0)
    # The cabinet's bottom edge is the grid line y = 0.5: occupied starts ON the line.
    assert room.value_at(1.05, 0.5) == MAP_OCCUPIED
    assert room.value_at(1.05, 0.499) == MAP_FREE
    assert room.to_cell(math.nan, 0.0) is None and not NavigationMap().contains(0.0, 0.0)
    # Every cell, sampled at its corner and its centre, by the robot's own formula.
    rows = room.rows()
    for row in range(-1, sim_map.HEIGHT + 1):
        for column in range(-1, sim_map.WIDTH + 1):
            for offset in (0.0, 0.025):
                x = sim_map.ORIGIN_X + column * 0.05 + offset
                y = sim_map.ORIGIN_Y + (sim_map.HEIGHT - 1 - row) * 0.05 + offset
                c = math.floor((x - sim_map.ORIGIN_X) / 0.05)
                up = math.floor((y - sim_map.ORIGIN_Y) / 0.05)
                on = 0 <= c < sim_map.WIDTH and 0 <= up < sim_map.HEIGHT
                cell = room.to_cell(x, y)
                assert (cell is not None) == on
                if cell is not None:
                    assert rows[cell[1]][cell[0]] == sim_map.cell(c, sim_map.HEIGHT - 1 - up)


def test_the_image_decodes_to_the_room_the_double_checks_against():
    room = a_map()
    rows = room.rows()
    assert (len(rows), len(rows[0])) == (sim_map.HEIGHT, sim_map.WIDTH)
    for row in range(sim_map.HEIGHT):
        for column in range(sim_map.WIDTH):
            assert rows[row][column] == sim_map.cell(column, row)
    assert {value for line in rows for value in line} == {MAP_OCCUPIED, MAP_UNKNOWN, MAP_FREE}
    assert room.value_at(0.0, 0.0) == MAP_FREE
    assert room.value_at(0.0, sim_map.ORIGIN_Y + 0.01) == MAP_OCCUPIED     # the bottom wall
    assert room.value_at(2.9, 2.4) == MAP_UNKNOWN                          # the unseen corner
    assert room.value_at(50.0, 50.0) == MAP_UNKNOWN                        # off the image


def test_an_image_this_cannot_read_is_an_error_not_a_guess():
    with pytest.raises(ValueError):
        NavigationMap(png=b"not a png").rows()


def png(width: int, height: int, scanlines: bytes, *, declared: tuple[int, int] | None = None) -> bytes:
    import struct
    import zlib

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    w, h = declared or (width, height)
    return (
        b"\x89PNG\r\n\x1a\n"
        + chunk(b"IHDR", struct.pack(">IIBBBBB", w, h, 8, 0, 0, 0, 0))
        + chunk(b"IDAT", zlib.compress(scanlines, 9))
        + chunk(b"IEND", b"")
    )


def test_every_png_scanline_filter_is_read():
    """Today's robot writes unfiltered scanlines, but the contract is "a PNG": an encoder
    that filters must not break every SDK already released."""
    # Four rows of 3 pixels, one per filter 1..4, hand-filtered from this image:
    image = [bytes([10, 20, 40]), bytes([15, 20, 30]), bytes([200, 100, 0]), bytes([255, 128, 0])]
    sub = bytes([1, 10, 10, 20])                                   # left differences
    up = bytes([2, 5, 0, 246])                                     # minus the row above
    avg = bytes([3, (200 - 7) & 255, (100 - 110) & 255, (0 - 65) & 255])
    paeth = bytes([4, 55, (128 - 200) & 255, 0])            # predictors: up, corner, up
    room = NavigationMap(width=3, height=4, resolution=1.0, png=png(3, 4, sub + up + avg + paeth))
    assert list(room.rows()) == image


def test_a_hostile_or_broken_image_is_refused_without_being_inflated():
    import zlib

    bomb = png(8192, 8192, bytes(300_000_000 // 1000), declared=(4, 4))   # claims 4x4
    with pytest.raises(ValueError, match="does not match"):
        NavigationMap(width=4, height=4, resolution=1.0, png=bomb).rows()
    wrong_size = png(4, 4, (b"\x00" + bytes(4)) * 4)
    with pytest.raises(ValueError, match="map says"):
        NavigationMap(width=8, height=8, resolution=1.0, png=wrong_size).rows()
    good = png(4, 4, (b"\x00" + bytes(4)) * 4)
    for broken in (good[:-20], good[:40], good.replace(zlib.compress((b"\x00" + bytes(4)) * 4, 9), b"junkjunkjunk")):
        with pytest.raises(ValueError):
            NavigationMap(width=4, height=4, resolution=1.0, png=broken).rows()
    with pytest.raises(ValueError, match="filter"):
        NavigationMap(width=4, height=4, resolution=1.0, png=png(4, 4, (b"\x09" + bytes(4)) * 4)).rows()


def test_printing_a_map_does_not_dump_its_image():
    assert "png" not in repr(a_map()) and len(repr(a_map())) < 300


# --- fetching the map ------------------------------------------------------------------------


async def test_the_map_is_rebuilt_from_its_chunks():
    async with mock_session() as robot:
        await robot.wait_ready()
        room = await robot.get_navigation_map()
        assert room == a_map()
        assert robot.navigation_map is room


async def test_the_cached_map_is_reused_while_the_fingerprint_matches():
    double = SilentMap(after_chunks=999)
    async with mock_session(double) as robot:
        await robot.wait_ready()
        first = await robot.get_navigation_map()
        assert await robot.get_navigation_map(map_sha256=SHA) is first
        assert len(double.requests) == 1
        await robot.get_navigation_map(map_sha256="b" * 64)      # a different map: ask
        assert len(double.requests) == 2


async def test_a_refused_map_raises_with_the_robots_reason_and_is_not_an_event():
    async with mock_session(NoMap()) as robot:
        await robot.wait_ready()
        seen: list[Any] = []
        robot.on("navigation_status", seen.append)
        with pytest.raises(TeleopError, match="could not read active map"):
            await robot.get_navigation_map()
        assert seen == []


async def test_silence_retries_the_same_id_then_asks_once_more_then_is_unreachable():
    double = SilentMap()
    async with mock_session(double) as robot:
        await robot.wait_ready()
        with pytest.raises(RobotUnreachable, match="nothing new arrived"):
            await robot.get_navigation_map(idle_timeout=1.0)
    ids = [request["request_id"] for request in double.requests]
    assert len(set(ids)) == 2                       # one fresh request after the silence
    assert ids.count(ids[0]) >= 2                   # the first was re-sent under its own id


async def test_a_transfer_that_stops_part_way_is_unreachable_not_a_partial_map():
    double = SilentMap(after_chunks=1)
    async with mock_session(double) as robot:
        await robot.wait_ready()
        with pytest.raises(RobotUnreachable):
            await robot.get_navigation_map(idle_timeout=0.4)
        assert robot.navigation_map is None
    # Once chunks are flowing the request is not re-sent: two attempts, two frames.
    assert len(double.requests) == 2


async def test_a_robot_without_the_capability_is_refused_before_anything_is_sent():
    double = MockRobot(capabilities=["named_navigation", "sensor_streams"])
    async with mock_session(double) as robot:
        await robot.wait_ready()
        with pytest.raises(TeleopError, match="navigation_map"):
            await robot.get_navigation_map()
        with pytest.raises(TeleopError, match="navigation_map"):
            await robot.remember_waypoint_at("Sofa", 0.0, 0.0, 0.0, SHA)
        with pytest.raises(TeleopError, match="navigation_goal_pose"):
            await robot.navigate_to_pose(0.0, 0.0, SHA)
        with pytest.raises(TeleopError, match="navigation_map"):
            await robot.configure_sensor_streams(pose_hz=1)
        assert (await robot.configure_sensor_streams(lidar_hz=1)).ok      # untouched


# --- waypoints by pose -----------------------------------------------------------------------


async def test_places_can_be_set_listed_with_poses_moved_and_renamed():
    async with mock_session() as robot:
        await robot.wait_ready()
        placed = await robot.remember_waypoint_at("Sofa", 0.0, 0.0, 1.5, SHA)
        assert placed.ok and placed.replaced is False and not placed.adjusted
        sofa = placed.waypoint
        assert sofa is not None and sofa.pose is not None
        assert (sofa.name, sofa.pose.x, sofa.pose.y, sofa.pose.yaw) == ("Sofa", 0.0, 0.0, 1.5)
        assert sofa.source == "placed" and sofa.verified is False
        assert placed.error is None and placed.note is None

        assert (await robot.list_waypoints()).waypoints == (sofa,)

        moved = await robot.move_waypoint(
            "sofa", 0.5, 0.2, 0.0, SHA, expected_saved_at_unix=sofa.saved_at_unix
        )
        assert moved.ok and moved.waypoint is not None and moved.waypoint.pose is not None
        assert moved.waypoint.name == "Sofa"
        assert (moved.waypoint.pose.x, moved.waypoint.pose.y) == (0.5, 0.2)

        renamed = await robot.rename_waypoint("Sofa", "Couch", SHA)
        assert renamed.ok and renamed.waypoint is not None and renamed.waypoint.pose
        assert renamed.name == "Couch"                 # the waypoint as it is now called
        assert renamed.waypoint.name == "Couch" and renamed.waypoint.pose.x == 0.5
        assert [w.name for w in (await robot.list_waypoints()).waypoints or ()] == ["Couch"]


async def test_a_pose_by_a_wall_is_moved_clear_and_one_in_furniture_is_refused():
    async with mock_session() as robot:
        await robot.wait_ready()
        near = await robot.remember_waypoint_at("By the wall", sim_map.ORIGIN_X + 0.2, 0.0, 0.0, SHA)
        # Accepted, moved, and said so in fields: `error` is for failures only.
        assert near.ok and near.adjusted and near.error is None
        assert near.note is not None and near.note.startswith("moved 0.")
        assert near.note.endswith("to keep clear of obstacles")
        assert near.waypoint is not None and near.waypoint.pose is not None
        assert near.waypoint.pose.x > sim_map.ORIGIN_X + 0.3

        inside = await robot.remember_waypoint_at("Cabinet", 1.05, 1.0, 0.0, SHA)
        assert not inside.ok and "too close to an obstacle" in (inside.error or "")
        assert not inside.adjusted
        off = await robot.remember_waypoint_at("Outside", 9.0, 9.0, 0.0, SHA)
        assert "outside the map" in (off.error or "")
        assert [w.name for w in (await robot.list_waypoints()).waypoints or ()] == ["By the wall"]


async def test_edits_from_a_stale_view_are_refused():
    async with mock_session() as robot:
        await robot.wait_ready()
        placed = await robot.remember_waypoint_at("Sofa", 0.0, 0.0, 0.0, SHA)
        assert placed.waypoint is not None
        seen = placed.waypoint.saved_at_unix
        old_map = await robot.move_waypoint("Sofa", 0.5, 0.0, 0.0, "b" * 64)
        assert "map has changed" in (old_map.error or "")
        stale = await robot.move_waypoint("Sofa", 0.5, 0.0, 0.0, SHA, expected_saved_at_unix=seen + 1)
        assert "changed by someone else" in (stale.error or "")
        stale_delete = await robot.delete_waypoint("Sofa", expected_saved_at_unix=seen + 1)
        assert not stale_delete.ok and stale_delete.deleted is False
        assert stale_delete.error == (
            "waypoint changed after deletion was prepared; prepare it again"
        )
        await robot.remember_waypoint_at("Desk", 0.5, 0.5, 0.0, SHA)
        assert "already exists" in ((await robot.rename_waypoint("Sofa", "DESK", SHA)).error or "")
        assert "no place named" in ((await robot.rename_waypoint("Nope", "X", SHA)).error or "")
        assert (await robot.delete_waypoint("Sofa", expected_saved_at_unix=seen)).deleted


async def test_a_pose_that_is_not_a_number_never_leaves_the_client():
    double = MockRobot()
    async with mock_session(double) as robot:
        await robot.wait_ready()
        before = len(double.received)
        with pytest.raises(ValueError, match="finite"):
            await robot.remember_waypoint_at("Sofa", math.nan, 0.0, 0.0, SHA)
        with pytest.raises(ValueError, match="finite"):
            await robot.navigate_to_pose(0.0, math.inf, SHA)
        with pytest.raises(TypeError, match="number"):
            await robot.navigate_to_pose("1", 0.0, SHA)  # type: ignore[arg-type]
        assert [m for m in double.received[before:] if m.get("type") == "navigation"] == []


# --- a trip to a point -----------------------------------------------------------------------


async def test_a_trip_to_a_point_arrives_and_reports_where_it_went():
    double = MockRobot()
    async with mock_session(double) as robot:
        await robot.wait_ready()
        started = await robot.navigate_to_pose(1.5, 0.0, SHA)
        # Acknowledged, not yet moving: the robot says "starting" (or "preparing").
        assert started.ok and started.goal_id and started.state == "starting"
        assert started.active and started.name is None
        assert started.goal_pose is not None
        assert (started.goal_pose.x, started.goal_pose.y) == (1.5, 0.0)
        sent = next(m for m in double.received if m.get("action") == "start_pose")
        assert sent["map_sha256"] == SHA and "yaw" not in sent

        finished = await robot.await_navigation(started.goal_id, timeout=3.0)
        assert finished.state == "succeeded" and finished.goal_pose is not None
        assert (finished.goal_pose.x, finished.goal_pose.y) == (1.5, 0.0)


async def test_without_a_heading_the_yaw_is_a_placeholder_until_the_trip_is_under_way():
    async with mock_session() as robot:
        await robot.wait_ready()
        started = await robot.navigate_to_pose(0.0, 1.0, SHA)     # straight "up" the map
        assert started.goal_pose is not None and started.goal_pose.yaw == 0.0
        await under_way(robot, started.goal_id)
        moving = robot.navigation_status
        assert moving is not None and moving.goal_pose is not None
        assert moving.goal_pose.yaw == pytest.approx(math.pi / 2)  # the way it travels


async def test_a_trip_can_spend_a_long_time_getting_ready_before_it_moves():
    double = MockRobot(navigation_prepare_s=90.0)
    async with mock_session(double, telemetry_hz=0) as robot:
        await robot.wait_ready()
        started = await robot.navigate_to_pose(1.5, 0.0, SHA)
        assert started.ok and started.state == "preparing" and started.active

        async def advance(seconds: float, step: float) -> None:
            for _ in range(int(seconds / step)):
                double.step(step)
                for raw in double.drain_events():
                    robot._handle_frame(raw)

        await advance(60.0, 1.0)
        assert robot.navigation_status is not None
        assert robot.navigation_status.state == "preparing"
        # A new point while it is still getting ready swaps the goal and keeps the wait.
        redirected = await robot.navigate_to_pose(0.5, 0.5, SHA)
        assert redirected.ok and redirected.state == "preparing" and redirected.goal_id
        assert (await robot.await_navigation(started.goal_id or "", timeout=1.0)).state == "canceled"
        await advance(35.0, 0.5)
        assert (await robot.await_navigation(redirected.goal_id, timeout=1.0)).state == "succeeded"


async def test_a_heading_is_kept_when_given():
    async with mock_session() as robot:
        await robot.wait_ready()
        started = await robot.navigate_to_pose(1.5, 0.0, SHA, yaw=1.0)
        assert started.goal_pose is not None and started.goal_pose.yaw == 1.0


async def test_a_new_point_replaces_your_trip_and_the_old_goal_ends_canceled():
    async with mock_session() as robot:
        await robot.wait_ready()
        first = await robot.navigate_to_pose(1.5, 0.0, SHA)
        assert first.goal_id
        waiting = asyncio.ensure_future(robot.await_navigation(first.goal_id, timeout=3.0))
        await under_way(robot, first.goal_id)
        second = await robot.navigate_to_pose(0.2, 1.0, SHA)
        assert second.ok and second.goal_id and second.goal_id != first.goal_id
        ended = await waiting
        assert ended.state == "canceled" and ended.error == "replaced by a new goal"
        finished = await robot.await_navigation(second.goal_id, timeout=3.0)
        assert finished.state == "succeeded"
        assert finished.goal_pose is not None and finished.goal_pose.x == 0.2


async def test_a_point_the_robot_cannot_place_is_refused_without_moving():
    async with mock_session() as robot:
        await robot.wait_ready()
        refused = await robot.navigate_to_pose(1.05, 1.0, SHA)
        # From idle the robot records the trip as failed under its goal id: never active.
        assert not refused.ok and not refused.active and refused.state == "failed"
        assert refused.goal_id and "too close to an obstacle" in (refused.error or "")
        assert (await robot.await_navigation(refused.goal_id, timeout=1.0)).state == "failed"
        stale = await robot.navigate_to_pose(0.0, 0.0, "b" * 64)
        assert stale.state == "failed" and "map has changed" in (stale.error or "")


async def test_a_redirect_sent_before_the_trip_is_under_way_is_refused_try_again():
    async with mock_session(telemetry_hz=0) as robot:
        await robot.wait_ready()
        first = await robot.navigate_to_pose(1.5, 0.0, SHA)
        # Nothing has ticked: the first goal is still on its way to Nav2.
        too_soon = await robot.navigate_to_pose(0.2, 1.0, SHA)
        assert not too_soon.ok and "just starting; try again" in (too_soon.error or "")
        # The reply describes the EARLIER trip, which carries on.
        assert too_soon.active and too_soon.goal_id == first.goal_id


async def test_a_bad_redirect_leaves_the_running_trip_alone():
    async with mock_session() as robot:
        await robot.wait_ready()
        first = await robot.navigate_to_pose(1.5, 0.0, SHA)
        await under_way(robot, first.goal_id)
        refused = await robot.navigate_to_pose(1.05, 1.0, SHA)
        assert not refused.ok and refused.active and refused.goal_id == first.goal_id
        assert first.goal_id
        assert (await robot.await_navigation(first.goal_id, timeout=3.0)).state == "succeeded"


async def test_an_estop_mid_trip_cancels_it():
    async with mock_session() as robot:
        await robot.wait_ready()
        started = await robot.navigate_to_pose(1.5, 0.0, SHA)
        await under_way(robot, started.goal_id)
        robot.estop()
        assert started.goal_id
        ended = await robot.await_navigation(started.goal_id, timeout=2.0)
        assert ended.state == "canceled" and ended.error == "software E-stop activated"


async def test_a_robot_with_no_map_refuses_get_map():
    async with mock_session(MockRobot(has_map=False)) as robot:
        await robot.wait_ready()
        with pytest.raises(TeleopError, match="could not read active map"):
            await robot.get_navigation_map()


async def test_a_trip_to_a_point_is_refused_while_estopped():
    async with mock_session() as robot:
        await robot.wait_ready()
        robot.estop()
        await asyncio.sleep(0.05)
        refused = await robot.navigate_to_pose(1.5, 0.0, SHA)
        assert not refused.ok and refused.state == "unavailable"
        assert "E-stop" in (refused.error or "")


async def test_reaching_a_placed_waypoint_verifies_it():
    async with mock_session() as robot:
        await robot.wait_ready()
        await robot.remember_waypoint_at("Sofa", 0.5, 0.5, 0.0, SHA)
        started = await robot.navigate_to_waypoint("Sofa")
        assert started.goal_pose is not None
        assert (started.goal_pose.x, started.goal_pose.y) == (0.5, 0.5)
        assert started.goal_id
        await robot.await_navigation(started.goal_id, timeout=3.0)
        (sofa,) = (await robot.list_waypoints()).waypoints or ()
        assert sofa.verified is True


# --- the map-pose stream ---------------------------------------------------------------------


async def test_the_robots_pose_follows_a_trip_across_the_map():
    async with mock_session() as robot:
        await robot.wait_ready()
        poses: list[MapPose] = []
        robot.on("map_pose", poses.append)
        status = await robot.configure_sensor_streams(pose_hz=5)
        # The reply that turns the stream on cannot have seen a pose yet.
        assert status.ok and status.pose_hz == 5 and status.pose_available is False
        started = await robot.navigate_to_pose(1.5, 0.0, SHA, yaw=1.0)
        assert started.goal_id
        await robot.await_navigation(started.goal_id, timeout=3.0)
        await asyncio.sleep(0.5)                 # let a pose from after arrival land
        await robot.configure_sensor_streams(pose_hz=0)
        assert len(poses) > 3 and poses[0].map_sha256 == SHA
        assert poses[0].x < 1.0
        assert robot.map_pose is not None and robot.map_pose.x == pytest.approx(1.5)


async def test_the_pose_goes_quiet_while_the_robot_is_not_localized():
    double = MockRobot()
    async with mock_session(double) as robot:
        await robot.wait_ready()
        poses: list[MapPose] = []
        robot.on("map_pose", poses.append)
        await robot.configure_sensor_streams(pose_hz=5)
        await asyncio.sleep(0.5)
        assert poses and (await robot.get_sensor_stream_status()).pose_available is True
        double.localized = False                        # navigation stopped
        await asyncio.sleep(0.1)
        count = len(poses)
        await asyncio.sleep(0.5)
        assert len(poses) == count
        assert (await robot.get_sensor_stream_status()).pose_available is False


async def test_the_pose_rate_is_bounded_on_the_client():
    async with mock_session() as robot:
        await robot.wait_ready()
        with pytest.raises(ValueError, match="pose_hz"):
            await robot.configure_sensor_streams(pose_hz=6)



# --- review of 2026-12-03 --------------------------------------------------------------------


class Repeats(MockRobot):
    """Answers get_map with its first chunk, then that same chunk again on every retry: a
    stream of frames that is never progress."""

    def handle(self, raw: str | dict[str, Any]) -> list[str]:
        message = json.loads(raw) if isinstance(raw, str) else dict(raw)
        if message.get("type") == "navigation" and message.get("action") == "get_map":
            frames = self._map_frames(message["request_id"])
            return [self._emit(frames[0])]
        return super().handle(raw)


async def test_a_repeated_chunk_is_not_progress_and_cannot_keep_a_fetch_alive():
    async with mock_session(Repeats()) as robot:
        await robot.wait_ready()
        started = asyncio.get_running_loop().time()
        with pytest.raises(RobotUnreachable):
            await robot.get_navigation_map(idle_timeout=0.5, timeout=30.0)
        assert asyncio.get_running_loop().time() - started < 5.0


async def test_the_whole_fetch_is_bounded_however_slowly_chunks_trickle():
    class Trickle(MockRobot):
        """One new chunk per retry of the request: always progress, never complete in time."""

        sent = 0

        def handle(self, raw: str | dict[str, Any]) -> list[str]:
            message = json.loads(raw) if isinstance(raw, str) else dict(raw)
            if message.get("type") == "navigation" and message.get("action") == "get_map":
                frames = self._map_frames(message["request_id"])
                Trickle.sent = min(Trickle.sent + 1, len(frames) - 1)
                return [self._emit(frames[Trickle.sent - 1])] if Trickle.sent == 1 else []
            return super().handle(raw)

    async with mock_session(Trickle()) as robot:
        await robot.wait_ready()
        with pytest.raises(RobotUnreachable, match="not complete after|nothing new"):
            await robot.get_navigation_map(idle_timeout=5.0, timeout=1.5)


async def test_a_first_request_that_comes_back_to_life_still_completes_the_fetch():
    class Stalls(MockRobot):
        """Sends the first chunk, stalls, and delivers the rest of the FIRST request only
        after the client has asked a second time."""

        def __init__(self) -> None:
            super().__init__()
            self.held: list[str] | None = None

        def handle(self, raw: str | dict[str, Any]) -> list[str]:
            message = json.loads(raw) if isinstance(raw, str) else dict(raw)
            if message.get("type") == "navigation" and message.get("action") == "get_map":
                if self.held is None:
                    frames = [self._emit(f) for f in self._map_frames(message["request_id"])]
                    self.held = frames[1:]
                    return frames[:1]
                rest, self.held = self.held, []
                return rest
            return super().handle(raw)

    async with mock_session(Stalls()) as robot:
        await robot.wait_ready()
        room = await robot.get_navigation_map(idle_timeout=0.4)
        assert room == a_map()


async def test_two_fetches_at_once_and_a_fetch_cut_short_by_stop():
    async with mock_session() as robot:
        await robot.wait_ready()
        first, second = await asyncio.gather(
            robot.get_navigation_map(), robot.get_navigation_map()
        )
        assert first == second == a_map()
    async with mock_session(SilentMap()) as robot:
        await robot.wait_ready()
        pending = asyncio.ensure_future(robot.get_navigation_map(idle_timeout=30.0))
        await asyncio.sleep(0.1)
        await robot.stop()
        with pytest.raises(RobotUnreachable, match="session closed"):
            await pending


async def test_a_chunk_outside_the_protocols_bounds_fails_the_fetch():
    class Oversized(MockRobot):
        def _map_frames(self, request_id: str) -> list[dict[str, Any]]:
            frames = super()._map_frames(request_id)
            frames[0]["width"] = 100_000
            return frames

    async with mock_session(Oversized()) as robot:
        await robot.wait_ready()
        with pytest.raises(TeleopError, match="size or origin"):
            await robot.get_navigation_map()


async def test_a_goal_replaced_before_anyone_waited_on_it_still_answers():
    async with mock_session() as robot:
        await robot.wait_ready()
        first = await robot.navigate_to_pose(1.5, 0.0, SHA)
        await under_way(robot, first.goal_id)
        second = await robot.navigate_to_pose(0.2, 1.0, SHA)
        assert first.goal_id and second.goal_id
        # Asked only now, after the new trip's reply overwrote the one-slot cache.
        ended = await robot.await_navigation(first.goal_id, timeout=1.0)
        assert ended.state == "canceled" and ended.error == "replaced by a new goal"
        assert (await robot.await_navigation(second.goal_id, timeout=3.0)).state == "succeeded"
        assert (await robot.await_navigation(first.goal_id, timeout=1.0)).state == "canceled"


async def test_the_heading_and_the_timeout_cannot_be_passed_by_position():
    async with mock_session() as robot:
        await robot.wait_ready()
        with pytest.raises(TypeError):
            await robot.navigate_to_pose(1.5, 0.0, SHA, 5.0)  # type: ignore[misc]
        with pytest.raises(TypeError):
            await robot.remember_waypoint_at("Sofa", 0.0, 0.0, 0.0, SHA, 5.0)  # type: ignore[misc]
        with pytest.raises(TypeError):
            await robot.get_navigation_map(SHA)  # type: ignore[misc]


async def test_what_the_robot_would_refuse_is_refused_before_it_is_sent():
    from decimal import Decimal
    from fractions import Fraction

    double = MockRobot()
    async with mock_session(double) as robot:
        await robot.wait_ready()
        before = len(double.received)
        with pytest.raises(ValueError, match="map_sha256"):
            await robot.navigate_to_pose(0.0, 0.0, "abc")
        with pytest.raises(ValueError, match="beyond"):
            await robot.navigate_to_pose(20_000.0, 0.0, SHA)
        with pytest.raises(TypeError):
            await robot.navigate_to_pose(True, 0.0, SHA)
        assert [m for m in double.received[before:] if m.get("type") == "navigation"] == []
        # Real numbers of any kind are fine, and a heading is wrapped into (-pi, pi].
        started = await robot.navigate_to_pose(Decimal("1.5"), Fraction(0), SHA, yaw=7.0)
        assert started.ok
        sent = next(m for m in double.received if m.get("action") == "start_pose")
        assert sent["x"] == 1.5 and sent["yaw"] == pytest.approx(7.0 - 2 * math.pi)


async def test_a_lost_start_still_tells_the_caller_which_goal_it_was():
    from tests.test_navigation_sensors import SilentNavigation

    double = SilentNavigation()
    async with mock_session(double) as robot:
        await robot.wait_ready()
        with pytest.raises(RobotUnreachable) as caught:
            await robot.navigate_to_pose(1.5, 0.0, SHA, timeout=1.0)
        sent = next(m for m in double.received if m.get("action") == "start_pose")
        assert caught.value.goal_id == sent["goal_id"]


async def test_a_malformed_map_pose_is_dropped_not_drawn_at_the_origin():
    async with mock_session() as robot:
        await robot.wait_ready()
        poses: list[Any] = []
        robot.on("map_pose", poses.append)
        robot._handle_frame(json.dumps({"type": "map_pose"}))
        robot._handle_frame(json.dumps({"type": "map_pose", "x": 1.0, "y": 2.0, "yaw": 0.0}))
        assert poses == [] and robot.map_pose is None
        robot._handle_frame(json.dumps({
            "type": "map_pose", "map_sha256": SHA, "x": 1.0, "y": 2.0, "yaw": 0.0,
            "stamp": {"sec": 1, "nanosec": 2},
        }))
        assert len(poses) == 1 and robot.map_pose is not None and robot.map_pose.x == 1.0
