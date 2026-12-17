"""Frame conventions. Read this before typing any coordinate.

A UR robot has TWO base frames that differ by a 180 degree rotation about Z:

  `base`       the UR controller's own frame. This is what the teach pendant
               shows, what URScript `p[x,y,z,...]` uses, and what the realtime
               interface on port 30003 reports.

  `base_link`  the ROS-Industrial convention, and MoveIt's planning frame.
               X and Y are both negated relative to `base`. Z is unchanged.

Verified on URSim at the home pose, same instant:

    pendant / URScript :  (0.000, -0.223, 0.694)
    ROS base_link      :  (0.000, +0.223, 0.694)
    ROS base           :  (0.000, -0.223, 0.694)

WHY THIS MATTERS HERE
---------------------
Every measurement taken in the lab so far came from the teach pendant or from
a port-30003 reader — i.e. all of it is in **`base`**. In particular:

    "+Y is the wall / door 007"     <- that was `base`
    so in `base_link` the wall is at  -Y

Handing those numbers to MoveIt without converting would mirror the workspace
through the robot's axis and drive the arm at the wall. Always convert, or state
the frame explicitly.

Rule of thumb: numbers you READ OFF THE PENDANT are `base`. Numbers you give to
MoveIt / tf are `base_link`.
"""

from __future__ import annotations

from collections.abc import Sequence

XY = tuple[float, float]


def pendant_to_base_link(x: float, y: float) -> XY:
    """Convert a pendant / URScript XY into MoveIt's base_link frame."""
    return (-x, -y)


def base_link_to_pendant(x: float, y: float) -> XY:
    """Convert a base_link XY into pendant / URScript coordinates."""
    return (-x, -y)


def pendant_xyz(p: Sequence[float]) -> list[float]:
    """Convert a base_link point to the pendant frame; Z is shared."""
    x, y = base_link_to_pendant(float(p[0]), float(p[1]))
    return [x, y, float(p[2])]


def pose_pendant_to_base_link(x: float, y: float, z: float) -> tuple[float, float, float]:
    bx, by = pendant_to_base_link(x, y)
    return (bx, by, z)


# Known lab facts, expressed once, in both frames, so nobody has to re-derive them.
# Source: probes on the real UR3e, 2026-09-25.
WALL_DIRECTION_PENDANT = "+Y"
WALL_DIRECTION_BASE_LINK = "-Y"
MAT_DIRECTION_PENDANT = "-Y"
MAT_DIRECTION_BASE_LINK = "+Y"
