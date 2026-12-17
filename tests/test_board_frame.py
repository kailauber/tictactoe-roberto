"""core/rigid.py and core/board_frame.py: the board as the camera's reference."""

from __future__ import annotations

import math

import pytest

from core import board_frame as bf
from core import place, rigid, ur3e

TABLE = -0.016
# The lab layout of the tool tests (conftest): board centre at pendant (0, -0.32).
C0, C2, C6 = (-0.06, -0.26, TABLE), (0.06, -0.26, TABLE), (-0.06, -0.38, TABLE)


def test_inverse_and_apply_round_trip() -> None:
    t = rigid.mul(rigid.rot_z(0.7), rigid.identity())
    t[0][3], t[1][3], t[2][3] = 0.1, -0.2, 0.3
    p = (0.05, 0.02, -0.01)
    back = rigid.apply(rigid.inv(t), rigid.apply(t, p))
    assert back == pytest.approx(p, abs=1e-12)
    assert rigid.is_rigid(t)


def test_touchoffs_give_the_cells_the_planner_uses() -> None:
    t = bf.from_touchoffs(C0, C2, C6)
    assert rigid.is_rigid(t)
    for got, want in zip(bf.cells(t), place.board_cells(C0, C2, C6), strict=True):
        assert got == pytest.approx(want, abs=1e-9)


def test_mirrored_touchoffs_are_refused() -> None:
    with pytest.raises(ValueError, match="mirrored"):
        bf.from_touchoffs(C0, C6, C2)


def test_camera_and_touchoffs_agree_on_a_rendered_board() -> None:
    from hri_tictactoe.board_find import find_board
    from test_board_find import CAM, DIST, K, board_pose, render, truth_cells

    from core.frames import base_link_to_pendant

    pose = board_pose(0.03, 0.31, 20.0)
    fix = find_board(render(pose), K, DIST)
    assert fix is not None
    cam = bf.from_camera(CAM.tolist(), fix.t_cam_board.tolist())
    tc = [(*base_link_to_pendant(p[0], p[1]), p[2]) for p in truth_cells(pose)]
    touch = bf.from_touchoffs(tc[0], tc[2], tc[6])
    worst, yaw = bf.disagreement(cam, touch)
    assert worst < 0.002 and yaw < math.radians(0.5)
    # The camera's own pose, recovered from the board alone, without hand-eye.
    reg = bf.register_camera(touch, fix.t_cam_board.tolist())
    truth = rigid.mul(bf.PENDANT_FROM_BASE_LINK, CAM.tolist())
    assert (
        max(
            abs(a - b)
            for ra, rb in zip(reg, truth, strict=True)
            for a, b in zip(ra, rb, strict=True)
        )
        < 0.005
    )


def test_a_shift_seen_by_the_camera_moves_the_touched_off_pose() -> None:
    touch = bf.from_touchoffs(C0, C2, C6)
    cam_board = rigid.mul(rigid.rot_z(0.3), rigid.identity())
    cam_board[2][3] = 0.6
    slide = rigid.rot_z(math.radians(5))
    slide[0][3], slide[1][3] = 0.02, -0.01
    now = rigid.mul(cam_board, slide)
    s = bf.shift(cam_board, now)
    assert (s.dx, s.dy, s.dyaw) == pytest.approx(
        (0.02, -0.01, math.radians(5)), abs=1e-9
    )
    assert bf.classify(s) == bf.ShiftKind.MOVED
    moved = bf.moved(touch, s)
    assert bf.cells(moved)[4] == pytest.approx(
        rigid.apply(touch, (0.02, -0.01, 0.0)), abs=1e-9
    )


@pytest.mark.parametrize(
    ("dx", "yaw_deg", "tilt_deg", "kind"),
    [
        (0.002, 0.5, 0.0, bf.ShiftKind.STILL),
        (0.01, 0.0, 0.0, bf.ShiftKind.MOVED),
        (0.0, 4.0, 0.0, bf.ShiftKind.MOVED),
        (0.12, 0.0, 0.0, bf.ShiftKind.LOST),
        (0.0, 40.0, 0.0, bf.ShiftKind.LOST),
        (0.0, 0.0, 15.0, bf.ShiftKind.LOST),
    ],
)
def test_shift_classes(dx: float, yaw_deg: float, tilt_deg: float, kind: str) -> None:
    s = bf.Shift(dx, 0.0, math.radians(yaw_deg), math.radians(tilt_deg))
    assert bf.classify(s) == kind


@pytest.mark.parametrize("spot", range(len(bf.STAGING)))
def test_every_staging_spot_reaches_every_cell(spot: int) -> None:
    """The six staging spots are planned in the lab layout, tool 0.25 m."""
    t = bf.from_touchoffs(C0, C2, C6)
    env = place.Envelope(floor_z=TABLE + 0.003)
    supply = bf.staging(t, TABLE)[spot]
    for cell in bf.cells(t):
        steps = place.pick_and_place(ur3e.HOME_DEG, supply, cell, env)
        assert steps[-1].label == "home"


def test_staging_spots_stay_off_the_wall_side() -> None:
    t = bf.from_touchoffs(C0, C2, C6)
    assert all(p[1] < -0.2 for p in bf.staging(t, TABLE))
