"""cell_read.py and core/occlusion.py on scenes rendered by infra/sim/scene.py."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
from hri_tictactoe import cell_read
from hri_tictactoe.board_find import BoardConfig, find_board, markers_agree
from sim import harness, scene

from core import board_frame, occlusion, place, rigid, ur3e

ROOT = Path(__file__).resolve().parents[1]


E = ""


@pytest.fixture(scope="module")
def model():
    return harness.train_tokens(seed=5, n=60)


def reader_for(world: scene.World, model=None) -> cell_read.CellReader:
    empty = scene.World(board=world.board.copy())
    frame = empty.micro()
    fix = find_board(frame, scene.K, scene.DIST)
    assert fix is not None
    return cell_read.CellReader.from_frame(
        frame, scene.K, scene.DIST, fix.t_cam_board, model
    )


def read(world: scene.World, reader: cell_read.CellReader) -> cell_read.CellRead:
    frame = world.micro()
    fix = find_board(frame, scene.K, scene.DIST, BoardConfig(min_markers=2))
    assert fix is not None
    return reader.read(frame, scene.K, scene.DIST, fix.t_cam_board)


def test_the_sim_camera_looks_down_steeply_enough() -> None:
    fix = find_board(scene.World().micro(), scene.K, scene.DIST)
    assert fix is not None and fix.markers == (0, 1, 2, 3)
    assert cell_read.parallax(fix.t_cam_board) < cell_read.MAX_PARALLAX


def test_tokens_and_their_marks(model) -> None:
    w = scene.World(seed=2)
    r0 = reader_for(w, model)
    w.put(4, "X")
    w.put(0, "O")
    w.put(8, "X")
    r = read(w, r0)
    assert r.occupied == [True, False, False, False, True, False, False, False, True]
    assert [m for m in r.marks if m] == ["O", "X", "X"]
    assert not r.occluded


def test_a_slid_board_reads_against_the_same_reference(model) -> None:
    w = scene.World(seed=3)
    r0 = reader_for(w, model)
    w.put(2, "O")
    w.put(6, "X")
    w.shift_board(0.03, -0.015, 7.0)
    r = read(w, r0)
    assert [i for i, o in enumerate(r.occupied) if o] == [2, 6]
    assert r.marks[2] == "O" and r.marks[6] == "X"


def test_a_hand_over_one_cell_is_not_a_token() -> None:
    w = scene.World(seed=4)
    r0 = reader_for(w)
    w.hand = (0.0, 0.0)
    r = read(w, r0)
    assert r.occluded


def test_staging_cubes_are_found_where_they_are() -> None:
    w = scene.World(seed=6)
    r0 = reader_for(w)
    w.stage(4)
    r = read(w, r0)
    assert [s is not None for s in r.staging] == [True] * 4 + [False] * 2
    inv = np.linalg.inv(w.board)
    for got, cube in zip(r.staging[:4], w.cubes, strict=True):
        local = (inv @ np.append(cube.pos, 1.0))[:2]
        assert np.hypot(*(np.array(got) - local)) < 0.004


def test_corner_tokens_leave_the_220_mm_cards_readable() -> None:
    """60 mm cards 220 mm apart sit outside the corner cells: tokens on all
    four corners still leave the board findable (the 80 mm / 200 mm cards
    lost every card then)."""
    w = scene.World(seed=7)
    for cell, mark in ((0, "X"), (8, "O"), (2, "X"), (6, "O")):
        w.put(cell, mark)
    fix = find_board(w.micro(), scene.K, scene.DIST, BoardConfig(min_markers=2))
    assert fix is not None and len(fix.markers) >= 2


def test_cards_in_view_confirm_an_unchanged_pose_and_catch_a_moved_one() -> None:
    w = scene.World(seed=8)
    frame = w.micro()
    fix = find_board(frame, scene.K, scene.DIST)
    assert fix is not None
    assert markers_agree(frame, scene.K, scene.DIST, fix.t_cam_board) == (4, 0)
    w.shift_board(0.03, 0.0, 0.0)
    good, bad = markers_agree(w.micro(), scene.K, scene.DIST, fix.t_cam_board)
    assert good == 0 and bad == 4


def registered(w: scene.World) -> tuple[rigid.Mat, rigid.Mat]:
    fix = find_board(w.micro(), scene.K, scene.DIST)
    assert fix is not None
    b = w.board
    pts = [
        harness.pendant(w.on_board(*board_frame.cell_in_board(i)[:2]))
        for i in (0, 2, 6)
    ]
    t_pb = board_frame.from_touchoffs(*pts)
    _ = b
    return t_pb, board_frame.register_camera(t_pb, fix.t_cam_board.tolist())


def test_the_arm_at_home_hides_no_cell() -> None:
    t_pb, t_pc = registered(scene.World())
    assert (
        occlusion.hidden_cells(ur3e.HOME_DEG, ur3e.GRIPPER_LENGTH, t_pc, t_pb) == set()
    )
    assert not occlusion.over_board(ur3e.HOME_DEG, ur3e.GRIPPER_LENGTH, t_pb)


def test_the_arm_over_the_centre_hides_it() -> None:
    w = scene.World()
    t_pb, t_pc = registered(w)
    centre = board_frame.cells(t_pb)[4]
    q = place.solve(
        (centre[0], centre[1], centre[2] + 0.09),
        place.SEED,
        place.Envelope(floor_z=-0.1),
    )
    hidden = occlusion.hidden_cells(q, ur3e.GRIPPER_LENGTH, t_pc, t_pb)
    assert 4 in hidden and len(hidden) < 9
    assert occlusion.over_board(q, ur3e.GRIPPER_LENGTH, t_pb)


def test_joint_origins_end_at_the_flange() -> None:
    q = place.SEED
    assert ur3e.joint_origins(q)[-1] == pytest.approx(ur3e.flange(q), abs=1e-12)


def test_the_arm_mask_covers_the_arm_and_not_the_far_board() -> None:
    w = scene.World()
    t_pb, _ = registered(w)
    fix = find_board(w.micro(), scene.K, scene.DIST)
    assert fix is not None
    centre = board_frame.cells(t_pb)[4]
    q = place.solve(
        (centre[0], centre[1], centre[2] + 0.09),
        place.SEED,
        place.Envelope(floor_z=-0.1),
    )
    to_board = rigid.inv(t_pb)
    segs = [
        (rigid.apply(to_board, a), rigid.apply(to_board, b), r)
        for a, b, r in occlusion.skeleton(q, ur3e.GRIPPER_LENGTH)
    ]
    m = cell_read.arm_mask(fix.t_cam_board, segs)
    u, v = cell_read.to_px(0.0, 0.0)
    assert m[round(v), round(u)] == 255
    assert 0.02 < m.mean() / 255 < 0.6


def test_a_new_token_changes_only_its_cell_and_a_hand_more() -> None:
    w = scene.World(seed=9)
    frame = w.micro()
    fix = find_board(frame, scene.K, scene.DIST)
    assert fix is not None
    h = cell_read.homography(scene.K, scene.DIST, fix.t_cam_board, board_frame.CUBE)
    before = cell_read.grey(cell_read.warp(frame, h))
    none = np.zeros_like(before)
    w.put(3, "X")
    after = cell_read.grey(cell_read.warp(w.micro(), h))
    assert not cell_read.change_outside_cells(before, after, none)
    w.hand = (0.2, 0.0)  # resting on the staging row
    hand = cell_read.grey(cell_read.warp(w.micro(), h))
    assert cell_read.change_outside_cells(before, hand, none)


def test_an_oblique_lab_frame_reads_its_two_cubes() -> None:
    # D435 1.07 m off a corner at ~46 deg down (2026-11-17): cube tops lean
    # ~45 mm, and the frame is darker than the reference.
    import cv2

    data = ROOT / "tests/data"
    ref = cv2.imread(str(data / "lab_ref_empty.png"))
    img = cv2.imread(str(data / "lab_cubes_cell1_cell5.png"))
    k = np.array([[918.239, 0, 637.673], [0, 916.401, 365.800], [0, 0, 1.0]])
    dist = np.zeros(5)
    v1 = BoardConfig(marker_size=0.08, spacing=0.20)  # the board printed then
    ref_fix = find_board(ref, k, dist, v1)
    fix = find_board(
        img, k, dist, BoardConfig(marker_size=0.08, spacing=0.20, min_markers=2)
    )
    assert ref_fix is not None and fix is not None
    par = cell_read.parallax(fix.t_cam_board)
    assert par > cell_read.MAX_PARALLAX
    assert cell_read.axis_lean(fix.t_cam_board) <= cell_read.MAX_OBLIQUE_LEAN
    r0 = cell_read.CellReader.from_frame(ref, k, dist, ref_fix.t_cam_board)
    r = r0.read(img, k, dist, fix.t_cam_board)
    assert r.occupied == [False, True, False, False, False, True, False, False, False]
    assert not r.occluded and not r.hand
    assert r.confidence > 0.5


def test_a_spot_mask_covers_the_cube_sides_leaning_toward_the_camera() -> None:
    # Only the camera centre matters: board (0.3, 0.4, 0.8), as in the lab.
    t = np.eye(4)
    t[:3, 3] = -np.array([0.3, 0.4, 0.8])
    x, y = board_frame.STAGING[0]
    lx, ly = cell_read.lean_at(t, x, y)
    assert lx > 0.005 and ly > 0.005  # toward the camera
    side = cell_read.STAGE_BOX
    edge = side / 2 + 0.6 * min(lx, ly)  # past the square, on the camera's side
    toward = cell_read.to_px(x + edge, y + edge)
    away = cell_read.to_px(x - edge, y - edge)
    plain = cell_read.spot_mask([(x, y)])
    leaning = cell_read.spot_mask([(x, y)], t_cam_board=t)
    at = lambda m, p: m[round(p[1]), round(p[0])]  # noqa: E731
    assert at(plain, toward) == 0
    assert at(leaning, toward) == 255
    assert at(leaning, away) == 0


def low_gripper_over_centre() -> tuple[scene.World, rigid.Mat, list]:
    w = scene.World(seed=9)
    t_pb, _ = registered(w)
    centre = board_frame.cells(t_pb)[4]
    q = place.solve(
        (centre[0], centre[1], centre[2] + 0.09),
        place.SEED,
        place.Envelope(floor_z=-0.1),
    )
    to_board = rigid.inv(t_pb)
    segs = [
        (rigid.apply(to_board, a), rigid.apply(to_board, b), r)
        for a, b, r in occlusion.skeleton(q, ur3e.GRIPPER_LENGTH)
    ]
    return w, t_pb, segs


def test_the_shadow_mask_covers_the_paper_below_a_low_gripper_only() -> None:
    w, _, segs = low_gripper_over_centre()
    fix = find_board(w.micro(), scene.K, scene.DIST)
    assert fix is not None
    m = cell_read.shadow_mask(fix.t_cam_board, segs)
    assert m.shape == (cell_read.SIZE[1], cell_read.SIZE[0]) and m.dtype == np.uint8

    def at(x: float, y: float) -> int:
        u, v = cell_read.to_px(x, y)
        return int(m[round(v), round(u)])

    assert at(0.0, 0.0) == 255  # straight below the gripper
    assert at(-0.25, -0.1) == 0 and at(0.2, 0.0) == 0  # the far board
    # A raised arm casts no shadow it masks: every point above SHADOW_MAX_H.
    high = [((0.0, 0.0, 0.5), (0.1, 0.0, 0.6), 0.06)]
    assert not cell_read.shadow_mask(fix.t_cam_board, high).any()


def test_a_darkening_in_the_shadow_zone_passes_and_a_brightening_does_not() -> None:
    h, w = cell_read.SIZE[1], cell_read.SIZE[0]
    before = np.full((h, w), 150, np.uint8)
    none = np.zeros_like(before)
    zone = np.zeros_like(before)
    zone[50:150, 100:250] = 255
    dark = before.copy()
    dark[60:140, 110:240] = 90  # the arm's shadow
    bright = before.copy()
    bright[60:140, 110:240] = 210
    assert cell_read.intrusion(before, dark, none)[0]  # unmasked it counts
    assert not cell_read.intrusion(before, dark, none, darker_ok=zone)[0]
    assert cell_read.intrusion(before, bright, none, darker_ok=zone)[0]
    # The zone where the shadow lay at the start: the reverse.
    assert not cell_read.intrusion(before, bright, none, brighter_ok=zone)[0]
    assert cell_read.intrusion(before, dark, none, brighter_ok=zone)[0]
    # The rebaseline check uses the same rule.
    assert not cell_read.change_outside_cells(before, dark, none, darker_ok=zone)
    assert cell_read.change_outside_cells(before, bright, none, darker_ok=zone)


def test_a_hand_outside_the_arm_and_shadow_masks_still_halts() -> None:
    w, _, segs = low_gripper_over_centre()
    frame = w.micro()
    fix = find_board(frame, scene.K, scene.DIST)
    assert fix is not None
    t = fix.t_cam_board
    h = cell_read.homography(scene.K, scene.DIST, t, board_frame.CUBE)
    before = cell_read.grey(cell_read.warp(frame, h))
    excl = cell_read.arm_mask(t, segs)
    shade = cell_read.shadow_mask(t, segs)
    assert excl.shape == shade.shape == before.shape
    still = cell_read.grey(cell_read.warp(w.micro(), h))
    assert not cell_read.intrusion(
        before, still, excl, darker_ok=shade, brighter_ok=shade
    )[0]
    w.hand = (0.2, 0.0)  # on the staging row, clear of both masks
    hand = cell_read.grey(cell_read.warp(w.micro(), h))
    intr, share = cell_read.intrusion(
        before, hand, excl, darker_ok=shade, brighter_ok=shade
    )
    assert intr, share


def test_the_sweep_runs_from_the_last_pose_past_the_current_one() -> None:
    import play

    prev, now = (0.0, -90.0, 0.0, -90.0, 0.0, 0.0), (0.0, -90.0, 0.0, -50.0, 0.0, 8.0)
    poses = play.swept(prev, now)
    assert len(poses) == play.SWEEP_STEPS + 2
    assert poses[0] == prev and poses[play.SWEEP_STEPS] == now
    assert poses[-1] == pytest.approx(
        (0, -90, 0, -50 + 40 * play.LEAD, 0, 8 + 8 * play.LEAD)
    )
    assert all(len(p) == 6 for p in poses)
    assert play.swept(now, now) == [now] * (play.SWEEP_STEPS + 2)  # standing still


def test_a_hand_left_beside_the_grid_is_stray_and_tokens_are_not() -> None:
    # Lab 2026-11-18 13:05: a hand still resting on the token it put on a
    # corner cell went into the motion baseline; its leaving halted the nod.
    w = scene.World(seed=4)
    reader = reader_for(w)
    w.put(8, "X")
    w.put(4, "O")
    w.stage(2)
    frame = w.micro()
    fix = find_board(frame, scene.K, scene.DIST)
    assert fix is not None
    clear = reader.read(frame, scene.K, scene.DIST, fix.t_cam_board)
    assert clear.stray <= cell_read.STRAY_LIMIT
    cx, cy, _ = board_frame.cell_in_board(8)
    w.hand = (cx + 0.035, cy)  # over the token's edge, the wrist off the grid
    frame = w.micro()
    hand = reader.read(frame, scene.K, scene.DIST, fix.t_cam_board)
    assert hand.stray > cell_read.STRAY_LIMIT


def test_stray_ignores_the_mat_beyond_the_sheet() -> None:
    # Lab 14:09: the sheet sat elsewhere on the mat than in board_ref.png, and
    # the mat beyond it read 4-7 % changed on an empty board.
    w = scene.World(seed=4)
    reader = reader_for(w)
    frame = w.micro()
    fix = find_board(frame, scene.K, scene.DIST)
    assert fix is not None
    ch, _, g = reader.changed(frame, scene.K, scene.DIST, fix.t_cam_board, 0.04)
    paper = reader.paper(scene.K, scene.DIST, fix.t_cam_board)
    assert paper.any() and not paper.all()
    ch[paper == 0] = 1  # everything off the sheet "changed"
    assert cell_read.stray_share(ch, g, fix.t_cam_board, paper=paper) == 0.0
    assert cell_read.stray_share(ch, g, fix.t_cam_board) > cell_read.STRAY_LIMIT
