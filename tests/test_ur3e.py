"""Kinematics and the hand-eye pose set. These guard the arm, so they are strict."""

import math

import pytest

from core import ur3e


def test_forward_kinematics_matches_the_real_home_pose() -> None:
    # Measured on the real UR3e: TCP 0.1, -223.8, 692.9 mm. Nominal differs by <1 mm.
    x, y, z = ur3e.flange(ur3e.HOME_DEG)
    assert abs(x) < 0.002 and abs(y + 0.2238) < 0.002 and abs(z - 0.6929) < 0.002


def test_ik_round_trip() -> None:
    q = (-30.0, -100.0, -70.0, -100.0, 90.0, 20.0)
    t = ur3e.fk(tuple(math.radians(v) for v in q))
    sol = ur3e.ik(
        (t[0][3], t[1][3], t[2][3]),
        (t[0][2], t[1][2], t[2][2]),
        (-20.0, -90.0, -80.0, -90.0, 90.0, 0.0),
        20.0,
    )
    assert sol is not None
    assert max(abs(a - b) for a, b in zip(sol, q, strict=True)) < 1.0


def test_unreachable_target_returns_none() -> None:
    assert ur3e.ik((0.0, -0.9, 0.3), (0.0, 0.0, -1.0), ur3e.HOME_DEG) is None


@pytest.fixture(scope="module")
def poses():
    return ur3e.lookdown_poses()


def test_lookdown_poses_are_safe_and_connected(poses) -> None:
    assert len(poses) >= 12
    prev = ur3e.HOME_DEG
    for label, q in poses:
        assert not ur3e.violations(q), label
        assert not ur3e.path_violations(prev, q), label
        assert (
            max(abs(a - b) for a, b in zip(q, prev, strict=True)) <= ur3e.MAX_JUMP_DEG
        ), label
        assert ur3e.tip(q)[1] < -0.05, f"{label} reaches toward the wall"
        prev = q


def test_poses_vary_orientation_not_only_position(poses) -> None:
    wrist3 = {round(q[5]) for _, q in poses}
    assert len(wrist3) >= 3


def test_wall_side_pose_is_rejected() -> None:
    assert ur3e.violations((0.0, -90.0, 0.0, -90.0, 0.0, 0.0)) == []
    assert ur3e.violations((180.0, -90.0, 0.0, -90.0, 0.0, 0.0))  # swung to +Y


def test_low_pose_is_rejected() -> None:
    assert any(
        "low" in v for v in ur3e.violations((0.0, -20.0, 40.0, -60.0, 90.0, 0.0))
    )
