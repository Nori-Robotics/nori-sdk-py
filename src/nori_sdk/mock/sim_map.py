"""The mock robot's saved map: a 4 m x 3 m room at 5 cm per pixel, with outer walls, a
cabinet in the middle and a corner the robot never saw.

The PNG is exactly what `cell()` describes (0 occupied, 255 free, 128 unknown; row 0 is the
top), so the double checks placements against the same room a client draws. It is the same
room, byte for byte, as the TypeScript SDK's mock (mock/sim-map.ts): keep the two in step.
"""

from __future__ import annotations

__all__ = ["HEIGHT", "ORIGIN_X", "ORIGIN_Y", "PNG_BASE64", "RESOLUTION", "WIDTH", "cell"]

WIDTH = 80
HEIGHT = 60
RESOLUTION = 0.05
ORIGIN_X = -1.0
ORIGIN_Y = -0.5
PNG_BASE64 = (
    "iVBORw0KGgoAAAANSUhEUgAAAFAAAAA8CAAAAADUTGJQAAAAPUlEQVR42u3VoQ0AIBAEwSudzkHgPkE9BDNbwNhNmo1SMnsBgcAvYClA4Dtw/wMIBAKBQBsFAoFA4OEVN1trrt9iARWNgwAAAABJRU5ErkJggg=="
)


def cell(column: int, row: int) -> int:
    """The value of image pixel (column, row); row 0 is the top. Off the image: unknown."""
    if column < 0 or row < 0 or column >= WIDTH or row >= HEIGHT:
        return 128
    if column >= 64 and row < 12:
        return 128
    if column in (0, WIDTH - 1) or row in (0, HEIGHT - 1):
        return 0
    if 38 <= column <= 43 and 20 <= row <= 39:
        return 0
    return 255
