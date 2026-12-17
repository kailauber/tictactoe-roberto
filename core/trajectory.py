"""Timing for joint waypoints, so a trajectory controller can follow them.

The controller is given positions, velocities and times. Each segment takes as
long as its largest joint change needs at the speed cap, stretched at the start
and end so the arm accelerates and stops gently. Velocities come from the
neighbouring segments and are zero at both ends.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

Joints = tuple[float, ...]

# UR3e joint speed limits are 180 deg/s (base, shoulder, elbow) and 360 deg/s
# (wrists). The project may use all of the slower one.
MAX_JOINT_SPEED = math.radians(180.0)
SPEED_FRACTION = 1.0
EASE = 2.0  # first and last segment take this much longer
# The controller interpolates each segment with a cubic. Between two points at
# rest a cubic peaks at 1.5 times the average speed, so plan with that margin.
CUBIC_PEAK = 1.5


@dataclass(frozen=True)
class Point:
    positions: Joints  # radians
    velocities: Joints  # rad/s
    time: float  # s from the start


def cap(fraction: float = SPEED_FRACTION) -> float:
    if not 0 < fraction <= SPEED_FRACTION:
        raise ValueError(f"speed fraction {fraction} outside (0, {SPEED_FRACTION}]")
    return MAX_JOINT_SPEED * fraction


def timed(
    start: Joints,
    waypoints: list[Joints],
    fraction: float = SPEED_FRACTION,
    min_segment: float = 0.05,
) -> list[Point]:
    """Waypoints in degrees, from `start`, to timed points in radians."""
    v = cap(fraction) / CUBIC_PEAK
    path = [tuple(math.radians(a) for a in q) for q in (start, *waypoints)]
    n = len(path) - 1
    if n < 1:
        return []
    durations = []
    for i in range(n):
        d = max(abs(b - a) for a, b in zip(path[i], path[i + 1], strict=True))
        t = max(min_segment, d / v)
        if i == 0 or i == n - 1:
            t *= EASE
        durations.append(t)
    points = []
    t = 0.0
    for i in range(1, n + 1):
        t += durations[i - 1]
        if i == n:
            vel: Joints = tuple(0.0 for _ in path[i])
        else:
            vel = tuple(
                _mean_rate(
                    path[i - 1][j],
                    path[i][j],
                    path[i + 1][j],
                    durations[i - 1],
                    durations[i],
                )
                for j in range(len(path[i]))
            )
        points.append(Point(path[i], vel, t))
    return points


def _mean_rate(a: float, b: float, c: float, t1: float, t2: float) -> float:
    """Velocity through b, zero where the motion reverses."""
    r1, r2 = (b - a) / t1, (c - b) / t2
    if r1 * r2 <= 0:
        return 0.0
    return (r1 + r2) / 2


def peak_speed(start: Joints, points: list[Point]) -> float:
    """Largest joint speed implied by consecutive points, rad/s."""
    prev_q = tuple(math.radians(a) for a in start)
    prev_t = 0.0
    peak = 0.0
    for p in points:
        dt = p.time - prev_t
        peak = max(
            peak, *(abs(b - a) / dt for a, b in zip(prev_q, p.positions, strict=True))
        )
        peak = max(peak, *(abs(x) for x in p.velocities))
        prev_q, prev_t = p.positions, p.time
    return peak
