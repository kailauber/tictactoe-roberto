"""The board as the reference frame for everything the camera sees.

The board frame is the one `board_find` solves from the four corner markers:
origin at the centre cell on the board surface, x from cell 0 toward cell 2,
y from cell 6 toward cell 0, z up. Cell i is row-major from the corner nearest
marker 0.

Two sources give the board in the robot's pendant `base` frame:

* touch-offs of cells 0, 2 and 6 (`from_touchoffs`), accurate to the jogging;
* the camera through hand-eye (`from_camera`), as accurate as hand-eye.

Once the touch-off pose is known, the camera only has to measure the board
relative to itself. A board that slides by `delta` in the camera image slid by
the same `delta` in its own frame, so `moved` applies it to the touched-off
pose without using hand-eye at all, and `register_camera` recovers where the
camera is from the board alone if its mount was knocked.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

from core import rigid

Mat = rigid.Mat
Vec = rigid.Vec

PITCH = 0.06
CUBE = 0.04

# Where the robot's cubes wait, in the board frame (m): six squares printed on
# the A3 sheet right of the grid (make_board_a3.py), two columns of three,
# 65 mm apart, shifted toward the robot so the far ones stay in reach.
STAGING: tuple[tuple[float, float], ...] = (
    (0.175, 0.095),
    (0.175, 0.030),
    (0.175, -0.035),
    (0.240, 0.095),
    (0.240, 0.030),
    (0.240, -0.035),
)

# The pendant frame is ROS base_link turned 180 degrees about z (core/frames.py).
PENDANT_FROM_BASE_LINK: Mat = rigid.rot_z(math.pi)


def cell_in_board(i: int, pitch: float = PITCH) -> Vec:
    if not 0 <= i <= 8:
        raise ValueError(f"cell {i} out of range")
    r, c = divmod(i, 3)
    return ((c - 1) * pitch, (1 - r) * pitch, 0.0)


def from_touchoffs(
    c0: Sequence[float], c2: Sequence[float], c6: Sequence[float]
) -> Mat:
    """Board pose in the pendant frame from touched-off cells 0, 2 and 6.

    The board lies on the table, so its z axis is taken as vertical and its
    surface height as the mean of the three touches. Raises when the three
    points are numbered so that the board would face down.
    """
    x = rigid.unit((c2[0] - c0[0], c2[1] - c0[1], 0.0))
    y_raw = (c0[0] - c6[0], c0[1] - c6[1], 0.0)
    y = rigid.unit(rigid.sub(y_raw, tuple(rigid.dot(y_raw, x) * v for v in x)))
    z = rigid.cross(x, y)
    if z[2] < 0.5:
        raise ValueError(
            "cells 0, 2 and 6 are mirrored: the board would face down. "
            "Check the numbering (cell 0 is nearest marker 0)."
        )
    centre = ((c2[0] + c6[0]) / 2, (c2[1] + c6[1]) / 2, (c0[2] + c2[2] + c6[2]) / 3)
    return rigid.from_axes(x, y, z, centre)


def from_camera(
    t_base_link_cam: Sequence[Sequence[float]], t_cam_board: Sequence[Sequence[float]]
) -> Mat:
    """Board pose in the pendant frame through hand-eye (camera in base_link)."""
    return rigid.mul(PENDANT_FROM_BASE_LINK, rigid.mul(t_base_link_cam, t_cam_board))


def register_camera(
    t_pendant_board: Sequence[Sequence[float]], t_cam_board: Sequence[Sequence[float]]
) -> Mat:
    """Where the camera is (pendant frame), from a board whose pose is known."""
    return rigid.mul(t_pendant_board, rigid.inv(t_cam_board))


def cells(
    t_pendant_board: Sequence[Sequence[float]], pitch: float = PITCH
) -> list[Vec]:
    """The nine cell centres on the board surface, pendant frame."""
    return [rigid.apply(t_pendant_board, cell_in_board(i, pitch)) for i in range(9)]


def staging(t_pendant_board: Sequence[Sequence[float]], table_z: float) -> list[Vec]:
    """Staging spots on the table (tip-on-table height), pendant frame."""
    out = []
    for sx, sy in STAGING:
        p = rigid.apply(t_pendant_board, (sx, sy, 0.0))
        out.append((p[0], p[1], table_z))
    return out


@dataclass(frozen=True)
class Shift:
    """How far the board moved, in its own earlier frame."""

    dx: float
    dy: float
    dyaw: float  # rad
    tilt: float  # rad between the two z axes; a real board stays flat

    @property
    def distance(self) -> float:
        return math.hypot(self.dx, self.dy)


def shift(
    t_cam_board_ref: Sequence[Sequence[float]],
    t_cam_board_now: Sequence[Sequence[float]],
) -> Shift:
    d = rigid.mul(rigid.inv(t_cam_board_ref), t_cam_board_now)
    tilt = math.acos(max(-1.0, min(1.0, d[2][2])))
    return Shift(d[0][3], d[1][3], rigid.yaw_of(d), tilt)


def moved(t_pendant_board: Sequence[Sequence[float]], s: Shift) -> Mat:
    """The touched-off pose carried along a measured shift, kept flat."""
    delta = rigid.rot_z(s.dyaw)
    delta[0][3], delta[1][3] = s.dx, s.dy
    return rigid.mul(t_pendant_board, delta)


class ShiftKind:
    STILL = "still"  # jitter
    MOVED = "moved"  # slid on the table: follow it, but never mid-motion
    LOST = "lost"  # too far, or tilted: not a board on a table, do not trust it


@dataclass(frozen=True)
class ShiftLimits:
    # Board pose from 4 markers at 0.6 m jitters by a few mm; a 40 mm cube
    # in a 60 mm cell has 10 mm.
    jitter_m: float = 0.004
    jitter_rad: float = math.radians(1.5)
    follow_m: float = 0.08
    follow_rad: float = math.radians(25.0)
    max_tilt_rad: float = math.radians(8.0)


def classify(s: Shift, lim: ShiftLimits | None = None) -> str:
    lim = lim or ShiftLimits()
    if s.tilt > lim.max_tilt_rad:
        return ShiftKind.LOST
    yaw = abs(rigid.wrap_yaw(s.dyaw))
    if s.distance > lim.follow_m or yaw > lim.follow_rad:
        return ShiftKind.LOST
    if s.distance > lim.jitter_m or yaw > lim.jitter_rad:
        return ShiftKind.MOVED
    return ShiftKind.STILL


def disagreement(
    a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]
) -> tuple[float, float]:
    """(worst cell distance in m, yaw difference in rad) between two board poses.

    Compare the camera pose with the taught pose at the cell centres.
    """
    worst = max(math.dist(p, q) for p, q in zip(cells(a), cells(b), strict=True))
    yaw = abs(rigid.wrap_yaw(rigid.yaw_of(a) - rigid.yaw_of(b)))
    return worst, yaw


def inner_neighbour(cell: int) -> int:
    """Adjacent cell toward the middle column from an outer column."""
    return cell + 1 if cell % 3 == 0 else cell - 1


def knock_axis() -> tuple[float, tuple[int, ...]]:
    """Push away from the staging squares along the board's X axis."""
    xs = [sx for sx, _ in STAGING]
    if min(xs) > 0:
        return -1.0, (0, 3, 6)
    if max(xs) < 0:
        return 1.0, (2, 5, 8)
    raise ValueError("the staging squares lie on both sides of the board")
