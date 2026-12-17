"""Trajectory timing: the speed cap is a safety promise, so it is checked."""

import math

import pytest

from core import trajectory as tr
from core import ur3e


def test_nothing_exceeds_the_speed_cap() -> None:
    waypoints = [
        (10.0, -90.0, 0.0, -90.0, 0.0, 0.0),
        (10.0, -80.0, -20.0, -90.0, 0.0, 45.0),
        (-20.0, -95.0, 10.0, -70.0, 15.0, -45.0),
        ur3e.HOME_DEG,
    ]
    pts = tr.timed(ur3e.HOME_DEG, waypoints)
    assert tr.peak_speed(ur3e.HOME_DEG, pts) <= tr.cap() + 1e-9


def hermite_peak(start: tuple[float, ...], pts: list[tr.Point]) -> float:
    """Peak joint speed of the cubic the controller fits between points."""
    prev = tr.Point(tuple(math.radians(a) for a in start), (0.0,) * 6, 0.0)
    peak = 0.0
    for p in pts:
        h = p.time - prev.time
        for j in range(6):
            p0, p1, v0, v1 = (
                prev.positions[j],
                p.positions[j],
                prev.velocities[j],
                p.velocities[j],
            )
            for k in range(101):
                s = k / 100
                dh00, dh10, dh01, dh11 = (
                    6 * s * s - 6 * s,
                    3 * s * s - 4 * s + 1,
                    -6 * s * s + 6 * s,
                    3 * s * s - 2 * s,
                )
                vel = (dh00 * p0 + dh01 * p1) / h + dh10 * v0 + dh11 * v1
                peak = max(peak, abs(vel))
        prev = p
    return peak


def test_the_interpolated_motion_stays_under_the_cap() -> None:
    waypoints = [(0.0, -90.0, 0.0, -90.0, 0.0, float(a)) for a in (40, -40, 40, -40, 0)]
    waypoints += [(25.0, -80.0, -15.0, -90.0, 0.0, 0.0), ur3e.HOME_DEG]
    pts = tr.timed(ur3e.HOME_DEG, waypoints)
    assert hermite_peak(ur3e.HOME_DEG, pts) <= tr.cap() + 1e-9


def test_ends_at_rest_and_times_increase() -> None:
    pts = tr.timed(ur3e.HOME_DEG, [(5.0, -90.0, 0.0, -90.0, 0.0, 0.0), ur3e.HOME_DEG])
    assert all(v == 0.0 for v in pts[-1].velocities)
    assert all(b.time > a.time for a, b in zip(pts, pts[1:], strict=False))


def test_velocity_is_zero_where_a_joint_reverses() -> None:
    pts = tr.timed(
        ur3e.HOME_DEG,
        [(10.0, -90.0, 0.0, -90.0, 0.0, 0.0), (-10.0, -90.0, 0.0, -90.0, 0.0, 0.0)],
    )
    assert pts[0].velocities[0] == 0.0


def test_positions_are_radians_of_the_waypoints() -> None:
    q = (30.0, -100.0, 20.0, -90.0, 10.0, 0.0)
    pts = tr.timed(ur3e.HOME_DEG, [q])
    assert pts[0].positions == pytest.approx(tuple(math.radians(a) for a in q))


def test_a_faster_fraction_than_the_project_cap_is_refused() -> None:
    with pytest.raises(ValueError):
        tr.timed(ur3e.HOME_DEG, [ur3e.HOME_DEG], fraction=tr.SPEED_FRACTION * 1.01)


def test_no_waypoints_gives_no_points() -> None:
    assert tr.timed(ur3e.HOME_DEG, []) == []
