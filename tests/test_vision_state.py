"""infra/game/vision_state.py on synthetic frames: a pinhole D435 looking down
at about 45 degrees and rendered 40 mm cubes (red X, black O; the mark comes
from the colour, else from the board of record and the mover).
These check the logic; the thresholds still need tuning on lab frames."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from game.vision_state import (
    EMPTY,
    Anomaly,
    BoardVision,
    HriEvent,
    O,
    X,
    cube_colour,
    diff_board,
    render_debug,
)

from core import board_frame

K = np.array([[918.239, 0, 637.673], [0, 916.401, 365.800], [0, 0, 1.0]])
DIST = np.zeros(5)
SIZE = (1280, 720)
TEX = 2000  # px per metre of the synthetic paper
HALF = (0.32, 0.18)


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """t_cam_board for a camera at `eye` (board frame) looking at `target`."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, y, z])
    t[:3, 3] = eye
    return np.linalg.inv(t)


# Low and oblique on the player's side, about 45 degrees down.
T_CAM_BOARD = look_at(np.array([0.03, -0.50, 0.48]), np.array([0.06, 0.0, 0.0]))


def px(x: float, y: float) -> tuple[int, int]:
    return round((x + HALF[0]) * TEX), round((HALF[1] - y) * TEX)


def paper() -> np.ndarray:
    """Top view of the empty sheet: white paper, grid, staging squares."""
    w, h = round(2 * HALF[0] * TEX), round(2 * HALF[1] * TEX)
    img = np.full((h, w, 3), 75, np.uint8)
    cv2.rectangle(img, px(-0.15, 0.1485), px(0.27, -0.1485), (232, 232, 232), -1)
    p = board_frame.PITCH
    for k in (-1.5, -0.5, 0.5, 1.5):
        cv2.line(img, px(k * p, 1.5 * p), px(k * p, -1.5 * p), (25, 25, 25), 4)
        cv2.line(img, px(-1.5 * p, k * p), px(1.5 * p, k * p), (25, 25, 25), 4)
    for sx, sy in board_frame.STAGING:
        cv2.rectangle(
            img, px(sx - 0.023, sy + 0.023), px(sx + 0.023, sy - 0.023), (25, 25, 25), 2
        )
    return img


def draw_crosses(
    top: np.ndarray, width_mm: float = 0.9, arm_mm: float = 6.0, shift: tuple[float, float] = (0.0, 0.0)
) -> None:
    """The touch-off cross printed on every cell (make_board_a3.py: 0.9 mm
    lines, 6 mm each way from the centre), moved by `shift` (m)."""
    w = max(1, round(width_mm / 1000 * TEX))
    a = arm_mm / 1000
    for i in range(9):
        cx, cy, _ = board_frame.cell_in_board(i)
        cx, cy = cx + shift[0], cy + shift[1]
        cv2.line(top, px(cx - a, cy), px(cx + a, cy), (25, 25, 25), w)
        cv2.line(top, px(cx, cy - a), px(cx, cy + a), (25, 25, 25), w)


def draw_x(top: np.ndarray, cell: int, card: bool = False) -> None:
    """A flat X token: dark strokes, optionally on a light grey card."""
    cx, cy, _ = board_frame.cell_in_board(cell)
    if card:
        cv2.rectangle(
            top, px(cx - 0.02, cy + 0.02), px(cx + 0.02, cy - 0.02), (190, 190, 190), -1
        )
    d = 0.016
    cv2.line(top, px(cx - d, cy + d), px(cx + d, cy - d), (30, 30, 30), 12)
    cv2.line(top, px(cx - d, cy - d), px(cx + d, cy + d), (30, 30, 30), 12)


def to_camera(top: np.ndarray, pose: np.ndarray | None = None) -> np.ndarray:
    pose = T_CAM_BOARD if pose is None else pose
    corners = [
        (-HALF[0], HALF[1]),
        (HALF[0], HALF[1]),
        (HALF[0], -HALF[1]),
        (-HALF[0], -HALF[1]),
    ]
    rvec, _ = cv2.Rodrigues(pose[:3, :3])
    img, _ = cv2.projectPoints(
        np.array([(x, y, 0.0) for x, y in corners]), rvec, pose[:3, 3], K, DIST
    )
    w, h = top.shape[1] - 1, top.shape[0] - 1
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    hm = cv2.getPerspectiveTransform(src, img.reshape(4, 2).astype(np.float32))
    return cv2.warpPerspective(top, hm, SIZE, borderValue=(75, 75, 75))


def draw_cube(
    img: np.ndarray,
    x: float,
    y: float,
    colour: tuple[int, int, int] = (45, 45, 45),
    pose: np.ndarray | None = None,
) -> None:
    """A 40 mm cube standing on the board at (x, y), painter's order."""
    pose = T_CAM_BOARD if pose is None else pose
    s, h = board_frame.CUBE / 2, board_frame.CUBE
    base = [(x - s, y - s), (x + s, y - s), (x + s, y + s), (x - s, y + s)]
    pts = np.array([(a, b, z) for z in (0.0, h) for a, b in base])
    rvec, _ = cv2.Rodrigues(pose[:3, :3])
    img_pts, _ = cv2.projectPoints(pts, rvec, pose[:3, 3], K, DIST)
    p = img_pts.reshape(-1, 2)
    cam = -pose[:3, :3].T @ pose[:3, 3]
    faces = []
    for i in range(4):
        j = (i + 1) % 4
        quad = p[[i, j, 4 + j, 4 + i]]
        mid = pts[[i, j, 4 + i, 4 + j]].mean(axis=0)
        faces.append((np.linalg.norm(mid - cam), quad, 0.6 + 0.1 * i))
    for _, quad, shade in sorted(faces, key=lambda f: -f[0]):
        c = tuple(int(v * shade) for v in colour)
        cv2.fillConvexPoly(img, np.round(quad).astype(np.int32), c)
    cv2.fillConvexPoly(img, np.round(p[4:]).astype(np.int32), colour)


RED, BLACK, GREY = (40, 40, 200), (45, 45, 45), (130, 130, 130)  # BGR


def frame(
    xs: tuple[int, ...] = (),
    os_: tuple[int, ...] = (),
    staged: tuple[int, ...] = (),
    cards: tuple[int, ...] = (),
    hand: bool = False,
    seed: int = 0,
    grey: tuple[int, ...] = (),
    red_staged: tuple[int, ...] = (),
    pose: np.ndarray | None = None,
    markers: tuple[int, ...] = (),
    crosses: bool = False,
) -> np.ndarray:
    """Red cubes on the `xs` cells, black on `os_`, grey (no clear colour) on
    `grey`; black cubes on the `staged` squares, red on `red_staged`; the
    board cards `markers` (ArUco 0-3). `pose`: where the board lies (it and
    everything on it moved together), default T_CAM_BOARD."""
    pose = T_CAM_BOARD if pose is None else pose
    top = paper()
    if crosses:
        draw_crosses(top)
    for c in cards:
        draw_x(top, c, card=True)
    img = to_camera(top, pose)
    for mid in markers:
        draw_card(img, mid, pose)
    cam = -pose[:3, :3].T @ pose[:3, 3]
    cell = lambda c: board_frame.cell_in_board(c)[:2]  # noqa: E731
    spots = [(cell(c), RED) for c in xs] + [(cell(c), BLACK) for c in os_]
    spots += [(cell(c), GREY) for c in grey]
    spots += [(board_frame.STAGING[s], BLACK) for s in staged]
    spots += [(board_frame.STAGING[s], RED) for s in red_staged]
    # Far cubes first: nearer ones hide them.
    for (x, y), colour in sorted(spots, key=lambda q: -np.hypot(q[0][0] - cam[0], q[0][1] - cam[1])):
        draw_cube(img, x, y, colour, pose)
    if hand:
        cv2.ellipse(img, (560, 380), (190, 110), 15, 0, 360, (120, 150, 205), -1)
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


BASELINE = frame(seed=99)


def vision(staging: int = 1, debounce: int = 3) -> BoardVision:
    return BoardVision(K, DIST, T_CAM_BOARD, BASELINE, staging, debounce)


def settle(bv: BoardVision, img: np.ndarray, n: int = 3):
    vf = None
    for _ in range(n):
        vf = bv.observe(img)
    return vf


# classify


def test_empty_board_reads_empty_and_stable() -> None:
    bv = vision()
    vf = bv.observe(frame(seed=1))
    assert vf.board == [EMPTY] * 9 and not vf.stable
    vf = settle(bv, frame(seed=2), 2)
    assert vf.board == [EMPTY] * 9 and vf.stable
    assert all(c.confidence > 0.5 for c in vf.cells)
    assert bv.last is vf


def test_cubes_take_the_mark_of_the_mover_including_neighbours() -> None:
    # A cube in every row, behind and in front of others. Put down one at a
    # time, as in a game (many at once is a sweep); the board of record and
    # the mover are handed over before each, as the runner does.
    bv = vision()
    xs: tuple[int, ...] = ()
    os_: tuple[int, ...] = ()
    known = [EMPTY] * 9
    for c in (4, 1, 0, 3, 8, 7):
        mover = X if c in (0, 4, 8) else O
        bv.set_expected(known, mover)
        if mover == X:
            xs += (c,)
        else:
            os_ += (c,)
        vf = settle(bv, frame(xs=xs, os_=os_))
        assert vf.board[c] == mover, c
        known = list(vf.board)
    expect = [X, O, EMPTY, O, X, EMPTY, EMPTY, O, X]
    assert [c.raw for c in vf.cells] == expect
    assert vf.board == expect
    assert vf.stable


def test_a_flat_mark_is_not_a_piece() -> None:
    vf = settle(vision(), frame(cards=(4,)))
    assert vf.board == [EMPTY] * 9


def vs_gone() -> int:
    import game.vision_state as vs

    return vs.GONE_FRAMES


def test_known_marks_stay_and_a_vanished_cube_reads_empty() -> None:
    bv = vision()
    bv.set_expected([O] + [EMPTY] * 8, X)
    vf = settle(bv, frame(os_=(0,)))
    assert vf.board[0] == O  # on the board of record: keeps its mark
    vf = settle(bv, frame(), 4)
    assert vf.board[0] == O  # 4 empty frames: a flicker on the felt, not a theft (GONE_FRAMES)
    vf = settle(bv, frame(), vs_gone())
    assert vf.board[0] == EMPTY
    assert diff_board([O] + [EMPTY] * 8, vf.board).kind is Anomaly.STOLE_ROBOT_PIECE


def test_a_recorded_cube_the_cube_rule_misses_but_the_cell_still_shows_stays() -> None:
    # Lab 2026-12-05 (casino, 52°): frames where the leaning cube top missed the
    # top box read empty although the cell plainly differed; now kept.
    bv = vision()
    bv.set_expected([O] + [EMPTY] * 8, X)
    vf = settle(bv, frame(os_=(0,)))
    assert vf.board[0] == O
    vf = settle(bv, frame(cards=(0,)), vs_gone() + 6)  # changed, but no cube shape
    assert vf.board[0] == O
    vf = settle(bv, frame(), vs_gone() + 1)  # looks like the empty board again: gone
    assert vf.board[0] == EMPTY


def test_a_residue_over_a_taken_cube_hides_the_theft_only_for_a_while() -> None:
    import game.vision_state as vs

    bv = vision()
    bv.set_expected([O] + [EMPTY] * 8, X)
    settle(bv, frame(os_=(0,)))
    vf = settle(bv, frame(cards=(0,)), vs.KEEP_MAX_FRAMES - 1)
    assert vf.board[0] == O
    vf = settle(bv, frame(cards=(0,)), vs.GONE_FRAMES + 1)  # the residue stays: no longer kept
    assert vf.board[0] == EMPTY


def test_set_expected_checks_its_input() -> None:
    with pytest.raises(ValueError):
        vision().set_expected([EMPTY] * 8, X)
    with pytest.raises(ValueError):
        vision().set_expected([EMPTY] * 9, "?")


def test_full_board_of_cubes() -> None:
    bv = vision()
    vf = settle(bv, frame(os_=(0, 1, 2)))
    vf = settle(bv, frame(os_=(0, 1, 2, 3, 4, 5)))
    vf = settle(bv, frame(os_=tuple(range(9))))
    assert vf.board == [O] * 9  # black cubes: O by colour, whatever the mover


# debounce


def test_three_frame_debounce_ignores_short_transients() -> None:
    bv = vision()
    empty, one = frame(seed=3), frame(xs=(4,), seed=4)
    settle(bv, empty)
    for _ in range(2):  # a two-frame flicker
        vf = bv.observe(one)
        assert vf.board[4] == EMPTY and vf.cells[4].raw == X and not vf.stable
    vf = bv.observe(empty)
    assert vf.board[4] == EMPTY
    vf = bv.observe(one)
    vf = bv.observe(one)
    assert vf.board[4] == EMPTY
    vf = bv.observe(one)
    assert vf.board[4] == X and vf.stable


def test_hand_sweep_does_not_count() -> None:
    bv = vision()
    settle(bv, frame(xs=(0,)))
    hand = frame(xs=(0,), hand=True)
    for _ in range(6):
        vf = bv.observe(hand)
        assert sum(c.raw != c.mark for c in vf.cells) >= 4
        assert vf.board == [X] + [EMPTY] * 8 and not vf.stable
    vf = settle(bv, frame(xs=(0,)), 3)
    assert vf.board == [X] + [EMPTY] * 8 and vf.stable


def test_clearing_the_board_is_not_a_sweep() -> None:
    bv = vision()
    settle(bv, frame(xs=(0, 4, 8), os_=(1, 3, 7)))
    vf = settle(bv, frame(), 4)
    assert vf.board == [EMPTY] * 9 and vf.stable


# staging


def test_staged_cube_gate() -> None:
    bv = vision()
    settle(bv, frame())
    assert not bv.has_staged_cube()
    img = frame(staged=(0,))
    vf = bv.observe(img)
    vf = bv.observe(img)
    assert not bv.has_staged_cube() and vf.staged == [False]
    vf = bv.observe(img)
    assert bv.has_staged_cube(0) and vf.staged == [True]
    assert vf.board == [EMPTY] * 9
    settle(bv, frame())
    assert not bv.has_staged_cube()
    with pytest.raises(IndexError):
        bv.has_staged_cube(1)


def test_second_staging_square_when_configured() -> None:
    bv = vision(staging=2)
    vf = settle(bv, frame(staged=(1,)))
    assert vf.staged == [False, True]
    assert bv.has_staged_cube(1) and not bv.has_staged_cube(0)


def test_other_staging_squares_are_ignored() -> None:
    bv = vision(staging=2)
    settle(bv, frame())
    vf = settle(bv, frame(staged=(2, 3, 4, 5)), 4)
    assert vf.staged == [False, False]
    assert vf.board == [EMPTY] * 9 and vf.stable


# diff_board

E = EMPTY


@pytest.mark.parametrize(
    ("expected", "observed", "event"),
    [
        ([E] * 9, [E] * 9, HriEvent(Anomaly.NO_CHANGE)),
        ([E] * 9, [X] + [E] * 8, HriEvent(Anomaly.VALID_MOVE, 0, (0,))),
        (
            [O, E, E, E, E, E, E, E, E],
            [O, E, E, E, X, E, E, E, E],
            HriEvent(Anomaly.VALID_MOVE, 4, (4,)),
        ),
        ([E] * 9, [X, X] + [E] * 7, HriEvent(Anomaly.DOUBLE_MOVE, 0, (0, 1))),
        ([O] + [E] * 8, [E] * 9, HriEvent(Anomaly.STOLE_ROBOT_PIECE, 0, (0,))),
        (
            [O] + [E] * 8,
            [E, E, O] + [E] * 6,
            HriEvent(Anomaly.STOLE_ROBOT_PIECE, 0, (0, 2)),
        ),
        (
            [O] + [E] * 8,
            [X] + [E] * 8,
            HriEvent(Anomaly.OVERWROTE_ROBOT_PIECE, 0, (0,)),
        ),
        ([X] + [E] * 8, [E] * 9, HriEvent(Anomaly.REMOVED_OWN_PIECE, 0, (0,))),
        ([E] * 9, [E, E, E, O] + [E] * 5, HriEvent(Anomaly.ROBOT_PIECE_ADDED, 3, (3,))),
        # An O put on the X's cell: nothing was emptied, an O was added.
        ([X] + [E] * 8, [O] + [E] * 8, HriEvent(Anomaly.ROBOT_PIECE_ADDED, 0, (0,))),
    ],
)
def test_diff_board_cases(expected, observed, event) -> None:
    assert diff_board(expected, observed) == event


def test_diff_board_priorities() -> None:
    exp = [O, O, X, E, E, E, E, E, E]
    # Overwrite beats theft, removal and double move.
    obs = [X, E, E, X, X, O, E, E, E]
    assert diff_board(exp, obs).kind is Anomaly.OVERWROTE_ROBOT_PIECE
    # Theft beats removal and double move.
    obs = [O, E, E, X, X, E, E, E, E]
    assert diff_board(exp, obs) == HriEvent(Anomaly.STOLE_ROBOT_PIECE, 1, (1,))
    # Removal beats a double move.
    obs = [O, O, E, X, X, E, E, E, E]
    assert diff_board(exp, obs).kind is Anomaly.REMOVED_OWN_PIECE
    # A double move beats an added O.
    obs = [O, O, X, X, X, O, E, E, E]
    assert diff_board(exp, obs).kind is Anomaly.DOUBLE_MOVE
    # An added O beats a single valid X.
    obs = [O, O, X, X, E, O, E, E, E]
    assert diff_board(exp, obs) == HriEvent(Anomaly.ROBOT_PIECE_ADDED, 5, (5,))
    # A moved O is a theft listing both cells.
    obs = [E, O, X, E, E, E, E, E, O]
    assert diff_board(exp, obs) == HriEvent(Anomaly.STOLE_ROBOT_PIECE, 0, (0, 8))
    with pytest.raises(ValueError):
        diff_board(exp, obs[:8])


def test_diff_board_swapped_roles() -> None:
    ev = diff_board([E] * 9, [O] + [E] * 8, human=O, robot=X)
    assert ev == HriEvent(Anomaly.VALID_MOVE, 0, (0,))


# debug


def test_render_debug_copies_and_annotates() -> None:
    img = frame(xs=(4,), staged=(0,))
    before = img.copy()
    bv = vision()
    vf = settle(bv, img)
    for v in (None, vf):
        out = render_debug(img, v, K, DIST, T_CAM_BOARD)
        assert out.shape == img.shape and out.dtype == img.dtype
        assert out is not img and not np.array_equal(out, img)
    assert np.array_equal(img, before)
    out2 = render_debug(img, vf, K, DIST, T_CAM_BOARD, staging_squares=1)
    assert np.array_equal(img, before) and out2.shape == img.shape


# piece markers


def draw_marker(img: np.ndarray, mid: int, cell: int, z: float) -> None:
    """A 35 mm ArUco sticker (white margin) at board height z on `cell`."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    n = 240
    pad = np.full((n + 40, n + 40), 255, np.uint8)
    pad[20:-20, 20:-20] = cv2.aruco.generateImageMarker(d, mid, n)
    cx, cy, _ = board_frame.cell_in_board(cell)
    h = 0.0175 * (n + 40) / n
    world = np.array(
        [
            [cx - h, cy + h, z],
            [cx + h, cy + h, z],
            [cx + h, cy - h, z],
            [cx - h, cy - h, z],
        ]
    )
    rvec, _ = cv2.Rodrigues(T_CAM_BOARD[:3, :3])
    p, _ = cv2.projectPoints(world, rvec, T_CAM_BOARD[:3, 3], K, DIST)
    m = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [n + 40, 0], [n + 40, n + 40], [0, n + 40]]),
        p.reshape(4, 2).astype(np.float32),
    )
    warped = cv2.warpPerspective(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), m, SIZE)
    mask = cv2.warpPerspective(np.full_like(pad, 255), m, SIZE) > 0
    img[mask] = warped[mask]


def test_marker_on_a_cube_gives_its_mark_and_shows_a_swap() -> None:
    bv = vision()
    known = [EMPTY] * 4 + [O] + [EMPTY] * 4
    bv.set_expected(known, X)
    img = frame(os_=(4,))
    draw_marker(img, 10, 4, board_frame.CUBE)  # the O cube
    vf = settle(bv, img)
    assert vf.board[4] == O and vf.stable
    swapped = frame(os_=(4,), seed=3)
    draw_marker(swapped, 20, 4, board_frame.CUBE)  # the X cube in its place
    vf = settle(bv, swapped)
    assert vf.board[4] == X
    assert diff_board(known, vf.board).kind == Anomaly.OVERWROTE_ROBOT_PIECE


def test_a_marked_flat_token_is_a_piece_and_survives_a_missed_frame() -> None:
    bv = vision()
    bv.set_expected([EMPTY] * 9, O)  # the mover is O, the marker says X
    img = frame(cards=(2,))
    draw_marker(img, 21, 2, 0.0015)
    vf = settle(bv, img)
    assert vf.board[2] == X
    vf = bv.observe(frame(cards=(2,), seed=5))  # marker missed: the card stays
    assert vf.board[2] == X


# re-taking the reference


def lamp(img: np.ndarray, gain: int = 90) -> np.ndarray:
    """A light change over the near half of the frame (cells 6-8 side)."""
    out = img.astype(np.int16)
    out[img.shape[0] // 2 :] += gain
    return np.clip(out, 0, 255).astype(np.uint8)


def test_reset_reference_clears_a_stale_light_change() -> None:
    bv = vision()
    lit = lamp(frame(seed=5))
    assert bv.reset_reference(lit) and bv.reset_refused == ""
    vf = settle(bv, lamp(frame(seed=6)), 4)
    assert vf.board == [EMPTY] * 9 and vf.stable
    bv.set_expected([EMPTY] * 9, X)
    vf = settle(bv, lamp(frame(xs=(7,), seed=7)))
    assert vf.board[7] == X  # a cube is still seen in the new light


def test_reset_reference_refuses_a_cube_or_a_marker_on_a_cell() -> None:
    bv = vision()
    assert not bv.reset_reference(frame(os_=(4,)))
    assert "4" in bv.reset_refused
    img = frame()
    draw_marker(img, 10, 2, board_frame.CUBE)
    assert not bv.reset_reference(img)
    assert "marker" in bv.reset_refused


def shade(img: np.ndarray, cell: int, gain: float = 0.5) -> np.ndarray:
    """A shadow (or a light drift) over `cell`: the image darkened where a
    cube on it would stand, at both heights; the paper's texture stays."""
    cx, cy, _ = board_frame.cell_in_board(cell)
    s = board_frame.CUBE / 2 + 0.006
    pts = np.array([(cx + a, cy + b, z) for z in (0.0, board_frame.CUBE) for a in (-s, s) for b in (-s, s)])
    rvec, _ = cv2.Rodrigues(T_CAM_BOARD[:3, :3])
    p, _ = cv2.projectPoints(pts, rvec, T_CAM_BOARD[:3, 3], K, DIST)
    mask = np.zeros(img.shape[:2], np.uint8)
    cv2.fillConvexPoly(mask, cv2.convexHull(np.round(p.reshape(-1, 2)).astype(np.int32)), 1)
    out = img.astype(np.float32)
    out[mask > 0] *= gain
    return np.clip(out, 0, 255).astype(np.uint8)


def test_a_shadow_that_looks_like_a_cube_goes_into_the_reference() -> None:
    # Kai's live run: light drift made a cell read "a cube" on an empty board,
    # and New Game asked to clear the board forever.
    from game.vision_state import classify

    bv = vision()
    dim = shade(frame(seed=5), 1)
    f = bv.features(dim)[0][1]
    assert classify(f)[0] == O  # a cube by shape
    assert f.colour == EMPTY  # but no cube colour
    assert bv.reset_reference(dim) and bv.reset_refused == "" and bv.reset_occupied == []
    vf = settle(bv, shade(frame(seed=6), 1), 4)
    assert vf.board == [EMPTY] * 9 and vf.stable


def test_reset_reference_refuses_a_black_cube() -> None:
    bv = vision()
    assert not bv.reset_reference(frame(os_=(4,)))
    assert bv.reset_occupied == [4]
    assert "4" in bv.reset_refused and "black" in bv.reset_refused


def test_reset_reference_refuses_a_red_cube() -> None:
    bv = vision()
    assert not bv.reset_reference(frame(xs=(2,), os_=(6,)))
    assert bv.reset_occupied == [2, 6]
    assert "red" in bv.reset_refused and "2" in bv.reset_refused


def test_a_forced_reset_still_refuses_a_sure_cube_or_a_marker() -> None:
    # F4: "the board is clear" takes a ghost (no colour), never a red or black cube.
    bv = vision()
    assert not bv.reset_reference(frame(os_=(4,)), force=True)
    assert bv.reset_occupied == [4] and "black" in bv.reset_refused
    img = frame(seed=2)
    draw_marker(img, 10, 2, board_frame.CUBE)
    assert not bv.reset_reference(img, force=True) and bv.reset_occupied == [2]
    assert bv.reset_reference(shade(frame(seed=5), 1), force=True)  # the ghost: taken
    assert bv.reset_refused == ""


def test_forced_reset_still_needs_a_good_frame() -> None:
    bv = vision()
    assert not bv.reset_reference(np.zeros((720, 1280, 3), np.uint8), force=True)
    assert "good camera frame" in bv.reset_refused


def test_staging_keeps_the_start_up_baseline_after_a_reset() -> None:
    bv = vision()
    assert bv.reset_reference(frame(staged=(0,), seed=8))
    settle(bv, frame(staged=(0,), seed=9), 4)
    assert bv.has_staged_cube(0)


# start-up and dark frames


def test_dark_frames_are_not_read_and_not_counted() -> None:
    from game.vision_state import frame_ok

    bv = vision()
    settle(bv, frame(), 3)
    dark = np.zeros_like(BASELINE)
    assert not frame_ok(dark) and not frame_ok(None) and frame_ok(BASELINE)
    for _ in range(5):
        vf = bv.observe(dark)
        assert vf.board == [EMPTY] * 9 and not vf.stable
    assert settle(bv, frame(), 3).stable


def test_wait_valid_frames_needs_five_good_ones_in_a_row() -> None:
    from game.vision_state import wait_valid_frames

    dark = np.zeros_like(BASELINE)
    seq = [dark, dark, frame(seed=1), frame(seed=2), dark] + [frame(seed=s) for s in range(10, 16)]
    it = iter(seq)
    t = [0.0]

    def clock() -> float:
        t[0] += 0.1
        return t[0]

    got = wait_valid_frames(lambda: next(it), clock=clock, sleep=lambda s: None)
    assert got is seq[9]  # the fifth good one after the last dark frame
    never = wait_valid_frames(lambda: dark.copy(), timeout=1.0, clock=clock, sleep=lambda s: None)
    assert never is None


def test_without_a_rise_box_a_flat_shadow_is_not_a_cube() -> None:
    from game.vision_state import Features, classify

    shadow = Features(fill=0.9, solid=0.9, edges=0.01, top_solid=0.7, rise=None, visible=1.0)
    assert classify(shadow)[0] == EMPTY
    cube = Features(fill=0.95, solid=0.95, edges=0.05, top_solid=0.9, rise=None, visible=1.0)
    assert classify(cube)[0] == O


# the Social mirror switched the D435 to another size


def test_frame_ok_checks_the_size_when_given() -> None:
    from game.vision_state import frame_ok

    h, w = BASELINE.shape[:2]
    small = cv2.resize(BASELINE, (640, 480))
    assert frame_ok(BASELINE, (w, h)) and frame_ok(small)  # no size given: as before
    assert not frame_ok(small, (w, h))


def test_a_wrong_size_frame_is_invalid_not_a_hand_over_the_board() -> None:
    bv = vision()
    settle(bv, frame(), 3)
    assert bv.frame_size == (BASELINE.shape[1], BASELINE.shape[0])
    small = cv2.resize(frame(), (640, 480))
    for _ in range(5):
        vf = bv.observe(small)
        assert not vf.valid and not vf.occluded and vf.board == [EMPTY] * 9
    assert settle(bv, frame(), 3).stable  # the right size again: settles at once
    assert not bv.reset_reference(small) and "wrong size" in bv.reset_refused


def test_wait_valid_frames_skips_wrong_size_frames() -> None:
    from game.vision_state import wait_valid_frames

    small = cv2.resize(BASELINE, (640, 480))
    frames = iter([small.copy() for _ in range(10)])
    t = [0.0]

    def clock() -> float:
        t[0] += 0.1
        return t[0]

    size = (BASELINE.shape[1], BASELINE.shape[0])
    got = wait_valid_frames(lambda: next(frames, None), n=2, timeout=2.0,
                            clock=clock, sleep=lambda s: None, size=size)  # fmt: skip
    assert got is None


def test_the_d435_infrared_stream_is_recognised() -> None:
    import vision

    grey = np.full((720, 1280), 120, np.uint8)
    ir = cv2.cvtColor(grey, cv2.COLOR_GRAY2BGR)  # what OpenCV delivers for the IR stream
    assert vision.looks_infrared(ir) and vision.looks_infrared(grey)
    colour = ir.copy()
    colour[..., 2] = 160  # any real colour frame has channels that differ
    assert not vision.looks_infrared(colour)
    assert "camcheck.py cameras" in vision.IR_HINT


# the D435's colour settles for seconds after opening


def _tinted(level: float) -> np.ndarray:
    """A frame whose green tint fades with `level` (1 = the first second)."""
    f = np.full((720, 1280, 3), 150, np.uint8)
    f[..., 1] = np.clip(150 + 60 * level, 0, 255)
    f[..., 0] = np.clip(150 - 50 * level, 0, 255)
    return f


def test_no_reference_until_the_colour_holds_still() -> None:
    import vision

    t = [0.0]
    frames = [_tinted(max(0.0, 1 - k / 60)) for k in range(200)]  # 2 s of drift at 30 fps
    it = iter(frames)

    def latest() -> np.ndarray | None:
        return next(it, frames[-1])

    def clock() -> float:
        return t[0]

    def sleep(s: float) -> None:
        t[0] += 1 / 30

    f, took = vision.wait_settled(latest, clock=clock, sleep=sleep)
    assert f is not None
    assert took >= vision.SETTLE_MIN_S and took >= 2.0 + vision.SETTLE_HOLD_S * 0.8
    assert abs(float(f[..., 1].mean()) - 150) < 3  # the settled colour, not the tint


def test_a_camera_that_never_settles_gives_up() -> None:
    import vision

    t = [0.0]
    k = [0]

    def latest() -> np.ndarray:
        k[0] += 1
        return _tinted(0.5 + 0.5 * ((k[0] // 3) % 2))  # flickers forever

    def sleep(s: float) -> None:
        t[0] += 1 / 30

    f, took = vision.wait_settled(latest, timeout=5.0, clock=lambda: t[0], sleep=sleep)
    assert took == 5.0


def test_all_six_staging_squares_are_read() -> None:
    bv = BoardVision(K, DIST, T_CAM_BOARD, BASELINE, 6, 3)
    vf = settle(bv, frame(staged=(1, 4)), 3)
    assert [bv.has_staged_cube(i) for i in range(6)] == [False, True, False, False, True, False]
    assert len(vf.staged) == 6
    with pytest.raises(ValueError, match="1..6"):
        BoardVision(K, DIST, T_CAM_BOARD, BASELINE, 7, 3)


# board moved


def board_cards(t_cam_board: np.ndarray, ids=(0, 1, 2, 3), jitter: float = 0.0):
    """(corners, ids) as detectMarkers gives them for the board cards `ids`
    seen from `t_cam_board` (a pose the board moved to, for a shifted board)."""
    from hri_tictactoe.board_find import BoardConfig, marker_centres

    cfg = BoardConfig()
    h = cfg.marker_size / 2
    local = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    rvec, _ = cv2.Rodrigues(t_cam_board[:3, :3])
    rng = np.random.default_rng(3)
    corners = []
    for mid in ids:
        p, _ = cv2.projectPoints(local + marker_centres(cfg)[mid], rvec, t_cam_board[:3, 3], K, DIST)
        p = p.reshape(1, 4, 2) + rng.uniform(-jitter, jitter, (1, 4, 2))
        corners.append(p.astype(np.float32))
    return tuple(corners), (np.array(ids, np.int32).reshape(-1, 1) if ids else None)


def shifted(dx: float, dy: float = 0.0, yaw_deg: float = 0.0) -> np.ndarray:
    """T_CAM_BOARD after the paper slid by (dx, dy) m and turned by yaw."""
    a = np.radians(yaw_deg)
    m = np.eye(4)
    m[:2, :2] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    m[:2, 3] = (dx, dy)
    return T_CAM_BOARD @ m


def watch():
    from game.vision_state import BoardWatch

    return BoardWatch(K, DIST, T_CAM_BOARD)


def run_watch(w, found, t0: float, seconds: float, hz: float = 5.0) -> float:
    t = t0
    while t < t0 + seconds:
        w.check(found, t)
        t += 1 / hz
    return t


def test_board_in_place_with_jitter_is_not_moved() -> None:
    w = watch()
    run_watch(w, board_cards(T_CAM_BOARD, jitter=1.5), 0.0, 3.0)
    assert not w.moved and w.last == (4, 0)


def test_a_slid_board_reads_moved_only_after_the_debounce() -> None:
    from game.vision_state import MOVED_S

    w = watch()
    moved = board_cards(shifted(0.015))
    w.check(moved, 0.0)
    w.check(moved, MOVED_S / 2)
    assert not w.moved and w.last == (0, 4)
    w.check(moved, MOVED_S)
    assert w.moved


def test_a_turned_board_reads_moved() -> None:
    w = watch()
    run_watch(w, board_cards(shifted(0.0, yaw_deg=4.0)), 0.0, 1.5)
    assert w.moved


def test_a_hand_hiding_three_cards_is_not_moved() -> None:
    w = watch()
    run_watch(w, board_cards(shifted(0.02), ids=(2,)), 0.0, 3.0)  # one card, displaced
    run_watch(w, board_cards(T_CAM_BOARD, ids=()), 3.0, 3.0)  # all hidden
    assert not w.moved


def test_two_cards_in_view_are_enough_to_decide() -> None:
    w = watch()
    run_watch(w, board_cards(shifted(0.02), ids=(0, 3)), 0.0, 1.5)
    assert w.moved
    run_watch(w, board_cards(T_CAM_BOARD, ids=(1, 2)), 1.5, 1.5)
    assert not w.moved


def test_back_in_place_clears_after_the_debounce() -> None:
    from game.vision_state import MOVED_S

    w = watch()
    run_watch(w, board_cards(shifted(0.0, 0.012)), 0.0, 1.5)
    assert w.moved
    t = 2.0
    back = board_cards(T_CAM_BOARD, jitter=1.0)
    w.check(back, t)
    w.check(back, t + MOVED_S / 2)
    assert w.moved
    w.check(back, t + MOVED_S)
    assert not w.moved


def test_occlusion_keeps_a_streak_and_an_opposite_check_breaks_it() -> None:
    w = watch()
    moved, hidden, home = board_cards(shifted(0.02)), board_cards(T_CAM_BOARD, ids=(1,)), board_cards(T_CAM_BOARD)
    w.check(moved, 0.0)
    w.check(hidden, 0.5)  # a hand: decides nothing
    w.check(moved, 1.0)
    assert w.moved
    w.check(home, 2.0)
    w.check(moved, 2.5)  # breaks the streak back to in place
    w.check(home, 3.0)
    assert w.moved
    w.check(home, 4.0)
    assert not w.moved


def draw_card(img: np.ndarray, mid: int, t_cam_board: np.ndarray) -> None:
    """A 60 mm board card (white margin) where `t_cam_board` puts it."""
    from hri_tictactoe.board_find import BoardConfig, marker_centres

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    n = 240
    pad = np.full((n + 80, n + 80), 255, np.uint8)
    pad[40:-40, 40:-40] = cv2.aruco.generateImageMarker(d, mid, n)
    cx, cy, _ = marker_centres(BoardConfig())[mid]
    h = 0.03 * (n + 80) / n
    world = np.array([[cx - h, cy + h, 0], [cx + h, cy + h, 0], [cx + h, cy - h, 0], [cx - h, cy - h, 0]])
    rvec, _ = cv2.Rodrigues(t_cam_board[:3, :3])
    p, _ = cv2.projectPoints(world, rvec, t_cam_board[:3, 3], K, DIST)
    m = cv2.getPerspectiveTransform(
        np.float32([[0, 0], [n + 80, 0], [n + 80, n + 80], [0, n + 80]]),
        p.reshape(4, 2).astype(np.float32),
    )
    warped = cv2.warpPerspective(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), m, SIZE)
    mask = cv2.warpPerspective(np.full_like(pad, 255), m, SIZE) > 0
    img[mask] = warped[mask]


def test_board_vision_flags_a_moved_board_and_counts_nothing(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import game.vision_state as vs

    t = [0.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])

    def look(pose: np.ndarray, xs: tuple[int, ...] = ()):
        img = frame(xs=xs)
        for mid in range(4):
            draw_card(img, mid, pose)
        t[0] += 0.2
        return bv.observe(img)

    bv = vision()
    for _ in range(3):
        vf = look(T_CAM_BOARD)
    assert not vf.board_moved and bv.watch.last[1] == 0 and bv.watch.last[0] >= 2
    for _ in range(7):
        vf = look(shifted(0.02))
    assert vf.board_moved
    for _ in range(4):  # a cube put down while the board is off: not counted
        vf = look(shifted(0.02), xs=(4,))
    assert vf.board_moved and not vf.stable and vf.board[4] == EMPTY
    assert not bv.reset_reference(frame())
    assert "moved" in bv.reset_refused
    assert not bv.reset_reference(frame(), force=True)  # not even when told the board is clear
    assert "moved" in bv.reset_refused
    for _ in range(7):
        vf = look(T_CAM_BOARD)
    assert not vf.board_moved and not vf.stable  # fresh frames first
    for _ in range(3):
        vf = look(T_CAM_BOARD)
    assert vf.stable and vf.board == [EMPTY] * 9


# a nudged board is followed

ALL_CARDS = (0, 1, 2, 3)
# Roberto's black cube on 1, a red X on 4: clear of the cards (a cube on a
# corner cell can hide the card behind it from this camera).
KNOWN = [EMPTY, O, EMPTY, EMPTY, X] + [EMPTY] * 4


def follow_vision(monkeypatch: pytest.MonkeyPatch, follow: bool = True):
    """BoardVision on a clock of our own, the empty board with its four cards
    as the reference, the arm idle (set_follow_ok), the two cubes of KNOWN
    read and stable at the start-up pose."""
    import game.vision_state as vs

    t = [0.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    bv = BoardVision(
        K, DIST, T_CAM_BOARD, frame(seed=99, markers=ALL_CARDS), 1, 3,
        follow=follow, follow_check=(lambda s: "") if follow else None,
    )  # fmt: skip
    bv.set_follow_ok(True)
    bv.set_expected(KNOWN, X)
    vfs = look(bv, t, T_CAM_BOARD, 4)
    assert vfs[-1].stable and vfs[-1].board == KNOWN and vfs[-1].reanchored is None
    return bv, t


def look(bv: BoardVision, t: list, pose: np.ndarray, n: int, cards=ALL_CARDS, **kw) -> list:
    """`n` frames 0.2 s apart (5 Hz, as the runner), the KNOWN cubes on the
    board at `pose` unless `xs` / `os_` say otherwise."""
    kw.setdefault("xs", (4,))
    kw.setdefault("os_", (1,))
    out = []
    for i in range(n):
        t[0] += 0.2
        out.append(bv.observe(frame(pose=pose, markers=cards, seed=int(t[0] * 10) + i, **kw)))
    return out


def tilted(pose: np.ndarray, deg: float) -> np.ndarray:
    a = np.radians(deg)
    m = np.eye(4)
    m[1:3, 1:3] = [[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]]
    return pose @ m


def test_board_vision_does_not_follow_unless_asked_with_a_follow_check(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert not vision().follow_on  # the default (lab_start.py): the strict board
    with pytest.raises(ValueError, match="follow_check"):
        BoardVision(K, DIST, T_CAM_BOARD, BASELINE, 1, 3, follow=True)
    import game.vision_state as vs

    t = [0.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    bv = BoardVision(K, DIST, T_CAM_BOARD, frame(seed=99, markers=ALL_CARDS), 1, 3)
    bv.set_follow_ok(True)
    bv.set_expected(KNOWN, X)
    look(bv, t, T_CAM_BOARD, 4)
    vfs = look(bv, t, shifted(0.03), 15)
    assert all(v.reanchored is None for v in vfs) and vfs[-1].board_moved


def test_a_30mm_nudge_is_followed_after_it_settles_and_the_cubes_still_read(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from game.vision_state import FOLLOW_SETTLE_S

    bv, t = follow_vision(monkeypatch)
    start = bv.t_cam_board.copy()
    t0 = t[0] + 0.2  # the first frame of the nudged board
    vfs = []
    for i in range(12):  # +-0.5 mm of pose jitter, as on the D435
        vfs += look(bv, t, shifted(0.03 + 0.0005 * (-1) ** i), 1)
    hits = [(k, v) for k, v in enumerate(vfs) if v.reanchored is not None]
    assert len(hits) == 1
    k, hit = hits[0]
    assert t0 + k * 0.2 >= t0 + FOLLOW_SETTLE_S - 1e-6  # not before 1.5 s settled
    assert k <= 9  # and soon after
    r = hit.reanchored
    assert r.step.distance == pytest.approx(0.03, abs=0.0015)
    assert r.total.distance == pytest.approx(0.03, abs=0.0015)
    assert abs(np.degrees(r.step.dyaw)) < 0.3 and np.degrees(r.step.tilt) < 0.5
    assert bv.board_shift().distance == pytest.approx(0.03, abs=0.0015)
    assert np.linalg.norm(bv.t_cam_board[:3, 3] - shifted(0.03)[:3, 3]) < 0.002
    assert not np.allclose(bv.t_cam_board, start)
    # Nothing was counted while the board was off, and nothing changed.
    assert all(v.board == KNOWN for v in vfs)
    assert not any(v.board_moved for v in vfs)  # followed: never "you moved the board"
    assert not any(v.stable for v in vfs[: k + 1])
    vfs = look(bv, t, shifted(0.03), 4)
    assert vfs[-1].stable and vfs[-1].board == KNOWN and not vfs[-1].board_moved
    assert diff_board(KNOWN, vfs[-1].board).kind == Anomaly.NO_CHANGE  # no cheat, no ghost
    assert not vfs[-1].occluded and bv.watch.last == (4, 0)  # the cards read in place again
    # The reference lines up: a new red cube reads on its own cell only.
    vfs = look(bv, t, shifted(0.03), 4, xs=(4, 8))
    assert vfs[-1].stable and vfs[-1].board == KNOWN[:8] + [X]
    assert diff_board(KNOWN, vfs[-1].board).kind == Anomaly.VALID_MOVE


def test_an_empty_board_nudged_and_turned_reads_empty_and_takes_a_cube(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bv, t = follow_vision(monkeypatch)
    bv.set_expected([EMPTY] * 9, X)
    look(bv, t, T_CAM_BOARD, 4, xs=(), os_=())  # the cubes taken off
    nudge = shifted(-0.02, 0.025, yaw_deg=2.0)
    vfs = look(bv, t, nudge, 3, xs=(), os_=())
    assert vfs[-1].board_shifting and not vfs[-1].board_moved
    # Not yet followed: no reference from a board off its pose, even if told it is clear.
    empty = frame(pose=nudge, markers=ALL_CARDS, seed=7)
    assert not bv.reset_reference(empty) and "moved" in bv.reset_refused
    assert not bv.reset_reference(empty, force=True) and "moved" in bv.reset_refused
    vfs = look(bv, t, nudge, 7, xs=(), os_=())
    assert sum(v.reanchored is not None for v in vfs) == 1
    assert np.degrees(bv.board_shift().dyaw) == pytest.approx(2.0, abs=0.3)
    vfs = look(bv, t, nudge, 4, xs=(), os_=())
    assert vfs[-1].stable and vfs[-1].board == [EMPTY] * 9
    vfs = look(bv, t, nudge, 4, xs=(), os_=(2,))
    assert vfs[-1].board == [EMPTY, EMPTY, O] + [EMPTY] * 6


@pytest.mark.parametrize(
    ("pose", "why"),
    [
        (shifted(0.07), "70 mm"),  # too far (FOLLOW_MAX_M 60 mm without the far follow)
        (shifted(0.0, yaw_deg=4.0), "turned 4.0"),  # turned too much
        (tilted(shifted(0.03), 3.0), "tilted"),  # lifted on one side
    ],
)
def test_a_nudge_too_far_turned_or_tilted_is_not_followed(
    pose: np.ndarray, why: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    bv, t = follow_vision(monkeypatch)
    vfs = look(bv, t, pose, 15)  # 3 s, settled the whole time
    assert all(v.reanchored is None for v in vfs)
    assert vfs[-1].board_moved and np.array_equal(bv.t_cam_board, T_CAM_BOARD)
    assert why in bv.follow_why
    assert all(v.board == KNOWN for v in vfs) and not any(v.stable for v in vfs)


def test_a_shift_of_eighty_mm_is_followed_only_with_the_far_follow(monkeypatch: pytest.MonkeyPatch) -> None:
    import game.vision_state as vs

    bv, t = follow_vision(monkeypatch)
    vfs = look(bv, t, shifted(0.08), 15)
    assert all(v.reanchored is None for v in vfs) and "limit 60 mm" in bv.follow_why
    bv, t = follow_vision(monkeypatch)
    bv.follow.max_m = vs.FOLLOW_FAR_M  # --follow-board-far
    vfs = look(bv, t, shifted(0.08), 15)
    assert sum(v.reanchored is not None for v in vfs) == 1
    assert bv.board_shift().distance == pytest.approx(0.08, abs=0.003)
    assert vfs[-1].board == KNOWN


def test_a_nudge_while_a_cube_is_put_down_is_followed_and_the_cube_judged_after(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # The reviewer's repro: the person puts a red cube on cell 8 and slides
    # the board 20 mm doing it.
    bv, t = follow_vision(monkeypatch)
    vfs = look(bv, t, shifted(0.02), 12, xs=(4, 8))
    hits = [k for k, v in enumerate(vfs) if v.reanchored is not None]
    assert len(hits) == 1, bv.follow_why
    assert all(v.board == KNOWN for v in vfs[: hits[0] + 1])  # not counted while it settled
    vfs = look(bv, t, shifted(0.02), 4, xs=(4, 8))
    assert vfs[-1].stable and vfs[-1].board == KNOWN[:8] + [X]
    assert diff_board(KNOWN, vfs[-1].board).kind == Anomaly.VALID_MOVE  # a normal move


@pytest.mark.parametrize(
    ("kw", "cells"),
    [
        ({"xs": (4, 7, 8)}, "7, 8"),  # two new cubes
        ({"xs": ()}, "4"),  # the red X taken off
        ({"grey": (8,)}, "8"),  # a new blob of no sure colour
    ],
)
def test_a_nudge_with_the_board_not_as_recorded_is_not_followed(
    kw: dict, cells: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    bv, t = follow_vision(monkeypatch)
    vfs = look(bv, t, shifted(0.02), 15, **kw)
    assert all(v.reanchored is None for v in vfs) and vfs[-1].board_moved
    assert "record" in bv.follow_why and cells in bv.follow_why
    assert "hand" not in bv.follow_why  # not a sweep: no hand blamed


def test_a_hand_over_the_nudged_board_is_named(monkeypatch: pytest.MonkeyPatch) -> None:
    bv, t = follow_vision(monkeypatch)
    vfs = look(bv, t, shifted(0.02), 10, hand=True)
    assert all(v.reanchored is None for v in vfs)
    assert "hand" in bv.follow_why or "four" in bv.follow_why


def test_a_restored_offset_counts_from_the_lab_pose(monkeypatch: pytest.MonkeyPatch) -> None:
    # After a restart with the board where it was last followed (C1): the
    # camera reads from that pose, the caps and board_shift from lab.json's.
    import game.vision_state as vs

    t = [0.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    now = shifted(0.04)
    bv = BoardVision(
        K, DIST, now, frame(seed=99, markers=ALL_CARDS, pose=now), 1, 3,
        follow=True, follow_check=lambda s: "", t_start=T_CAM_BOARD,
    )  # fmt: skip
    assert bv.board_shift().distance == pytest.approx(0.04, abs=1e-9)
    s_lab, s_now = bv.board_poses()
    assert np.allclose(s_lab, T_CAM_BOARD) and np.allclose(s_now, now)
    bv.set_follow_ok(True)
    bv.set_expected(KNOWN, X)
    vfs = look(bv, t, now, 4)
    assert vfs[-1].stable and vfs[-1].board == KNOWN and not vfs[-1].board_moved
    vfs = look(bv, t, shifted(0.075), 12)  # 35 mm on, 75 mm from lab.json (cap 60)
    assert all(v.reanchored is None for v in vfs) and "start-up" in bv.follow_why


def test_a_nudge_with_a_card_hidden_is_not_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    bv, t = follow_vision(monkeypatch)
    vfs = look(bv, t, shifted(0.03), 15, cards=(0, 1, 2))
    assert all(v.reanchored is None for v in vfs) and vfs[-1].board_moved
    assert "four" in bv.follow_why


def test_a_hand_in_view_restarts_the_settle_time(monkeypatch: pytest.MonkeyPatch) -> None:
    from game.vision_state import FOLLOW_SETTLE_S

    bv, t = follow_vision(monkeypatch)
    nudge = shifted(0.03)
    vfs = look(bv, t, nudge, 6, hand=True)  # the hand that pushed it, still over the board
    assert all(v.reanchored is None for v in vfs)
    clear_from = t[0] + 0.2
    vfs = look(bv, t, nudge, 12)
    times = [clear_from + 0.2 * k for k, v in enumerate(vfs) if v.reanchored is not None]
    assert len(times) == 1 and times[0] >= clear_from + FOLLOW_SETTLE_S - 1e-6
    assert all(v.board == KNOWN for v in vfs)


def test_a_busy_arm_makes_the_follow_wait_and_the_board_reads_moved_meanwhile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from game.vision_state import FOLLOW_SETTLE_S

    bv, t = follow_vision(monkeypatch)
    nudge = shifted(0.03)
    bv.set_follow_ok(False)  # a job, a settle, a fault or the guard: as today
    vfs = look(bv, t, nudge, 10)
    assert all(v.reanchored is None for v in vfs) and vfs[-1].board_moved
    assert "arm" in bv.follow_why
    bv.set_follow_ok(True)
    idle_from = t[0] + 0.2
    vfs = look(bv, t, nudge, 12)
    times = [idle_from + 0.2 * k for k, v in enumerate(vfs) if v.reanchored is not None]
    assert len(times) == 1 and times[0] >= idle_from + FOLLOW_SETTLE_S - 1e-6
    assert not vfs[-1].board_moved  # followed: the board reads in place again


def test_a_start_offset_past_sixty_mm_still_follows_a_small_nudge_with_the_far_cap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # --board-where-seen 80 mm off: the runner passes the far cap, so the next
    # 10 mm nudge is followed, not refused as "90 mm from the start-up place".
    import game.vision_state as vs

    t = [0.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    now = shifted(0.08)
    bv = BoardVision(
        K, DIST, now, frame(seed=99, markers=ALL_CARDS, pose=now), 1, 3,
        follow=True, follow_check=lambda s: "", t_start=T_CAM_BOARD, follow_max_m=vs.FOLLOW_FAR_M,
    )  # fmt: skip
    bv.set_follow_ok(True)
    bv.set_expected(KNOWN, X)
    look(bv, t, now, 4)
    vfs = look(bv, t, shifted(0.09), 15)
    assert sum(v.reanchored is not None for v in vfs) == 1
    assert bv.board_shift().distance == pytest.approx(0.09, abs=0.003)


def test_repeated_nudges_cannot_walk_the_board_past_the_cap(monkeypatch: pytest.MonkeyPatch) -> None:
    bv, t = follow_vision(monkeypatch)
    vfs = look(bv, t, shifted(0.04), 10)
    assert sum(v.reanchored is not None for v in vfs) == 1
    vfs = look(bv, t, shifted(0.08), 15)  # 40 mm on from the last place, 80 from the start
    assert all(v.reanchored is None for v in vfs) and vfs[-1].board_moved
    assert "start-up" in bv.follow_why and "80 mm" in bv.follow_why
    assert bv.board_shift().distance == pytest.approx(0.04, abs=0.0015)
    vfs = look(bv, t, shifted(0.02), 10)  # back toward the start: followed again
    assert sum(v.reanchored is not None for v in vfs) == 1
    assert bv.board_shift().distance == pytest.approx(0.02, abs=0.0015)


def test_a_board_still_sliding_is_not_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    bv, t = follow_vision(monkeypatch)
    vfs = []
    for i in range(20):  # 15 mm/s: 3 mm between frames, never settled
        vfs += look(bv, t, shifted(0.003 * (i + 1)), 1)
    assert all(v.reanchored is None for v in vfs) and vfs[-1].board_moved
    assert "settl" in bv.follow_why


def test_no_follow_keeps_the_strict_board(monkeypatch: pytest.MonkeyPatch) -> None:
    bv, t = follow_vision(monkeypatch, follow=False)
    vfs = look(bv, t, shifted(0.03), 15)
    assert all(v.reanchored is None for v in vfs) and vfs[-1].board_moved
    assert np.array_equal(bv.t_cam_board, T_CAM_BOARD)


def test_a_refused_arm_offset_keeps_the_camera_where_it_was(monkeypatch: pytest.MonkeyPatch) -> None:
    bv, t = follow_vision(monkeypatch)
    asked = []
    bv.follow_check = lambda s: asked.append(s) or "the arm said no"
    vfs = look(bv, t, shifted(0.03), 15)
    assert asked and all(v.reanchored is None for v in vfs) and vfs[-1].board_moved
    assert np.array_equal(bv.t_cam_board, T_CAM_BOARD) and "the arm said no" in bv.follow_why
    bv.follow_check = lambda s: ""
    vfs = look(bv, t, shifted(0.03), 10)
    assert sum(v.reanchored is not None for v in vfs) == 1


# noisy poses: averaged, and too noisy refused (I3, 2026-11-30)


def noisy(dx: float, sigma_m: float, sigma_deg: float, n: int, seed: int = 0) -> list:
    """`n` poses of a board slid by dx, with Gaussian noise in plane."""
    rng = np.random.default_rng(seed)
    return [
        shifted(dx + rng.normal(0, sigma_m), rng.normal(0, sigma_m), yaw_deg=rng.normal(0, sigma_deg))
        for _ in range(n)
    ]


def far_error(pose: np.ndarray, truth: np.ndarray) -> float:
    """How far (m) `pose` puts the farthest staging square from where `truth` does."""
    q = np.array([*board_frame.STAGING[3], 0.0, 1.0])
    return float(np.linalg.norm((pose @ q)[:3] - (truth @ q)[:3]))


def test_average_pose_beats_the_single_poses() -> None:
    from game.vision_state import average_pose

    truth = shifted(0.03)
    means, singles = [], []
    for seed in range(20):
        poses = noisy(0.03, 0.0008, 0.15, 9, seed=seed)
        mean = average_pose(poses)
        assert np.allclose(mean[:3, :3] @ mean[:3, :3].T, np.eye(3), atol=1e-9)  # still a rotation
        means.append(far_error(mean, truth))
        singles += [far_error(p, truth) for p in poses]
    assert np.mean(means) < 0.5 * np.mean(singles)  # ~1/3 for 9 frames
    assert np.allclose(average_pose([truth]), truth)


def test_a_followed_pose_is_the_window_average() -> None:
    from game.vision_state import FOLLOW_SETTLE_S, BoardFollow, average_pose

    f = BoardFollow(T_CAM_BOARD)
    truth = shifted(0.03)
    poses = noisy(0.03, 0.0005, 0.08, 12, seed=2)
    taken, k = None, 0
    for k, pose in enumerate(poses):
        taken = f.settle(pose, 0.2 * k)
        if taken is not None:
            break
    assert taken is not None and 0.2 * k >= FOLLOW_SETTLE_S - 1e-9
    assert np.allclose(taken, average_pose(poses[: k + 1]))  # every pose of the window
    assert far_error(taken, truth) < 0.0008


def test_a_pose_too_noisy_at_the_far_square_is_not_followed() -> None:
    from game.vision_state import FOLLOW_JITTER_DEG, BoardFollow

    assert FOLLOW_JITTER_DEG == 0.3
    f = BoardFollow(T_CAM_BOARD)
    taken = []
    for k in range(20):
        # Every pose within 2 mm and 0.3 deg of the first (settled by the
        # jitter rule), but the farthest square swings ~1.5 mm RMS.
        pose = shifted(0.03, 0.0019 * (k % 2), yaw_deg=0.29 * (k % 2))
        taken.append(f.settle(pose, 0.2 * k))
    assert all(p is None for p in taken)
    assert "too noisy" in f.why


def test_a_turn_jitter_over_0_3_deg_restarts_the_settle_time() -> None:
    from game.vision_state import BoardFollow

    f = BoardFollow(T_CAM_BOARD)
    out = [f.settle(shifted(0.03, yaw_deg=0.35 * (k % 2)), 0.2 * k) for k in range(15)]
    assert all(p is None for p in out) and "settling" in f.why


def test_the_start_up_pose_is_the_average_of_settled_frames() -> None:
    from game.vision_state import settled_board_pose

    truth = T_CAM_BOARD
    rng = np.random.default_rng(4)
    frames = []
    for i in range(12):  # the cards drawn at slightly noisy poses, as the D435 sees them
        p = shifted(rng.normal(0, 0.0006), rng.normal(0, 0.0006), yaw_deg=rng.normal(0, 0.1))
        frames.append(frame(markers=ALL_CARDS, pose=p, seed=i))
    it = iter(frames)
    t = [0.0]

    def latest():
        return next(it, frames[-1])

    def sleep(dt: float) -> None:
        t[0] += dt

    got = settled_board_pose(latest, K, DIST, n=10, clock=lambda: t[0], sleep=sleep)
    assert got is not None
    pose, spread, used = got
    assert used == 10 and spread < 0.002
    assert far_error(pose, truth) < 0.0008
    assert settled_board_pose(lambda: frame(), K, DIST, n=5, timeout=1.0, clock=lambda: t[0], sleep=sleep) is None


# the printed touch-off crosses (2026-11-30)


def camera_view(top: np.ndarray, seed: int, blur: float = 0.0) -> np.ndarray:
    img = to_camera(top).astype(float)
    if blur:
        img = cv2.GaussianBlur(img, (0, 0), blur)  # a soft focus
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def crossed(width_mm: float = 0.9, arm_mm: float = 6.0, shift: tuple[float, float] = (0.0, 0.0)) -> np.ndarray:
    top = paper()
    draw_crosses(top, width_mm, arm_mm, shift)
    return top


@pytest.mark.parametrize(
    ("base", "img"),
    [
        # A reference without the crosses (an older sheet, or ~/.hri/board_ref.png).
        (BASELINE, camera_view(crossed(), 1)),
        # Crosses in both, 2 mm apart: a reference a little off the pose.
        (camera_view(crossed(), 99), camera_view(crossed(shift=(0.002, -0.002)), 1)),
        # Printed bolder and longer, out of focus, the reference without them.
        (BASELINE, camera_view(crossed(2.0, 10.0), 1, blur=2.0)),
    ],
)
def test_the_printed_crosses_never_read_as_a_cube(
    base: np.ndarray, img: np.ndarray, monkeypatch: pytest.MonkeyPatch
) -> None:

    from game import vision_state as vs
    from game.vision_state import classify

    t = [0.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    bv = BoardVision(K, DIST, T_CAM_BOARD, base, 1, 3)
    feats, _, _ = bv.features(img)
    assert all(classify(f)[0] != O for f in feats)  # thin lines: no solid footprint
    assert all(f.solid == 0.0 and f.top_solid == 0.0 and f.colour == EMPTY for f in feats)
    for _ in range(7):  # 2.1 s of a still board
        t[0] += 0.3
        vf = bv.observe(img)
    assert vf.board == [EMPTY] * 9 and vf.stable and not vf.occluded
    assert all(c.raw == EMPTY for c in vf.cells)
    assert bv.reset_reference(img) and bv.reset_occupied == []


def test_cubes_on_the_crosses_read_with_their_colour_or_the_record() -> None:
    bv = BoardVision(K, DIST, T_CAM_BOARD, frame(seed=99, crosses=True), 1, 3)
    bv.set_expected([EMPTY] * 9, O)  # Roberto to move: an unsure cube is his
    vf = settle(bv, frame(xs=(4,), os_=(1,), grey=(7,), crosses=True), 4)
    assert vf.board == [EMPTY, O, EMPTY, EMPTY, X, EMPTY, EMPTY, O, EMPTY] and vf.stable
    assert [c.raw for c in vf.cells] == vf.board
    vf = settle(bv, frame(seed=5, crosses=True), 4)  # taken off again: the crosses stay empty
    assert vf.board == [EMPTY] * 9


def test_a_nudged_board_with_its_crosses_is_followed_and_still_reads_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import game.vision_state as vs

    t = [0.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    bv = BoardVision(
        K, DIST, T_CAM_BOARD, frame(seed=99, markers=ALL_CARDS, crosses=True), 1, 3,
        follow=True, follow_check=lambda s: "",
    )  # fmt: skip
    bv.set_follow_ok(True)
    vfs = look(bv, t, T_CAM_BOARD, 4, xs=(), os_=(), crosses=True)
    assert vfs[-1].stable and vfs[-1].board == [EMPTY] * 9
    nudge = shifted(0.025, -0.015, yaw_deg=-1.5)
    vfs = look(bv, t, nudge, 10, xs=(), os_=(), crosses=True)
    assert sum(v.reanchored is not None for v in vfs) == 1  # the crosses moved with it
    vfs = look(bv, t, nudge, 4, xs=(), os_=(), crosses=True)
    assert vfs[-1].stable and vfs[-1].board == [EMPTY] * 9
    assert all(c.raw == EMPTY for c in vfs[-1].cells)


# red X, black O (2026-11-27)


def test_red_cube_reads_x_black_reads_o() -> None:
    bv = vision()
    bv.set_expected([X] + [EMPTY] * 3 + [O] + [EMPTY] * 4, X)  # the record says the opposite
    vf = settle(bv, frame(xs=(4,), os_=(0,)))
    assert vf.board[4] == X and vf.board[0] == O and vf.stable


def test_colour_swap_is_a_cheat() -> None:
    bv = vision()
    known = [O] + [EMPTY] * 8
    bv.set_expected(known, X)
    vf = settle(bv, frame(os_=(0,)))
    assert vf.board[0] == O
    vf = settle(bv, frame(xs=(0,), seed=3), 4)  # Roberto's black cube swapped for a red one
    assert vf.board[0] == X
    assert diff_board(known, vf.board).kind == Anomaly.OVERWROTE_ROBOT_PIECE


def test_red_cube_on_staging_is_not_staged() -> None:
    bv = vision()
    settle(bv, frame(red_staged=(0,)), 4)
    assert not bv.has_staged_cube(0)  # the person's cube: not Roberto's to pick
    settle(bv, frame(staged=(0,), seed=2), 4)
    assert bv.has_staged_cube(0)


def test_unsure_colour_falls_back_to_record() -> None:
    assert cube_colour(np.full((20, 20, 3), 128, np.uint8)) == EMPTY
    assert cube_colour(np.full((20, 20, 3), (40, 40, 200), np.uint8)) == X
    assert cube_colour(np.full((20, 20, 3), 30, np.uint8)) == O
    bv = vision()
    bv.set_expected([O] + [EMPTY] * 8, X)
    vf = settle(bv, frame(grey=(0, 4)))
    assert vf.board[0] == O and vf.board[4] == X  # the record, then the mover


def test_red_reads_across_the_hue_wrap() -> None:
    patch = np.zeros((20, 20, 3), np.uint8)
    patch[:, :10] = cv2.cvtColor(np.full((20, 10, 3), (178, 220, 200), np.uint8), cv2.COLOR_HSV2BGR)
    patch[:, 10:] = cv2.cvtColor(np.full((20, 10, 3), (2, 220, 200), np.uint8), cv2.COLOR_HSV2BGR)
    assert cube_colour(patch) == X  # hues 178 and 2 are both red (a median would say 90)


# any cube on a staging square (2026-11-30)


def test_square_state_reads_a_red_a_black_and_an_empty_square() -> None:
    bv = vision(staging=3)
    img = frame(staged=(1,), red_staged=(0,))
    bv.observe(img)
    assert [bv.square_state(i) for i in range(3)] == [EMPTY] * 3  # debounced
    settle(bv, img, 3)
    assert [bv.square_state(i) for i in range(3)] == [X, O, EMPTY]
    assert bv.free_squares() == [2]
    assert not bv.has_staged_cube(0) and bv.has_staged_cube(1)  # still only a black cube


def test_a_cube_of_unsure_colour_on_a_square_is_not_free() -> None:
    bv = vision(staging=2)
    top = paper()
    img = to_camera(top)
    sx, sy = board_frame.STAGING[1]
    draw_cube(img, sx, sy, GREY)
    settle(bv, img, 4)
    assert bv.square_state(1) == "?" and bv.square_state(0) == EMPTY
    assert bv.free_squares() == [0]
    assert not bv.has_staged_cube(1)


def test_square_state_empties_again_and_checks_the_square() -> None:
    bv = vision(staging=6)
    settle(bv, frame(staged=(0, 4), red_staged=(2,)), 4)
    assert [bv.square_state(i) for i in range(6)] == [O, EMPTY, X, EMPTY, O, EMPTY]
    assert bv.free_squares() == [1, 3, 5]
    settle(bv, frame(seed=4), 4)
    assert bv.free_squares() == list(range(6))
    with pytest.raises(IndexError):
        bv.square_state(6)
    with pytest.raises(IndexError):
        vision().square_state(1)


def test_a_plain_reset_refuses_a_hand_over_the_board() -> None:
    # F3: no colour on the cells, but a hand: never the empty board.
    bv = vision()
    assert not bv.reset_reference(frame(hand=True, seed=3))
    assert "hand" in bv.reset_refused
    assert not bv.reset_reference(frame(hand=True, seed=3), force=True)  # nor when told it is clear
    assert bv.reset_reference(frame(seed=3)) and bv.reset_refused == ""
    assert bv.reset_reference(shade(frame(seed=5), 1))  # one shadow ghost still goes in


def test_a_reset_right_after_a_sweep_is_refused() -> None:
    bv = vision()
    settle(bv, frame(xs=(0,)))
    bv.observe(frame(xs=(0,), hand=True))  # the guard's sweep signal
    assert not bv.reset_reference(frame(seed=4)) and "hand" in bv.reset_refused


def test_camera_arm_delta_and_saved_pose_all_use_the_window_average(monkeypatch: pytest.MonkeyPatch) -> None:
    import game.vision_state as vs
    from game.vision_state import average_pose

    t = [0.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    asked: list = []
    bv = BoardVision(
        K, DIST, T_CAM_BOARD, frame(seed=99, markers=ALL_CARDS), 1, 3,
        follow=True, follow_check=lambda s: asked.append(s) or "",
    )  # fmt: skip
    bv.set_follow_ok(True)
    bv.set_expected(KNOWN, X)
    look(bv, t, T_CAM_BOARD, 4)
    poses = noisy(0.03, 0.0005, 0.08, 14, seed=2)
    seen: list = []
    monkeypatch.setattr(bv, "_fit", lambda found: seen.append(poses[len(seen)]) or seen[-1])
    hits = []
    for _ in poses:
        v = look(bv, t, shifted(0.03), 1)[0]
        if v.reanchored is not None:
            hits.append(v.reanchored)
            break
    assert len(hits) == 1
    mean = average_pose(seen)
    assert not np.allclose(seen[-1], mean, atol=1e-6)  # the last single pose is not the mean
    lab, now = bv.board_poses()
    assert np.allclose(bv.t_cam_board, mean) and np.allclose(now, mean)
    assert np.allclose(bv.follow.t_ref, mean) and np.allclose(bv._geo.t, mean)
    want = vs._shift(lab, mean)
    for got in (hits[0].total, asked[-1], bv.board_shift()):
        assert (got.dx, got.dy, got.dyaw) == pytest.approx((want.dx, want.dy, want.dyaw), abs=1e-9)


def test_a_nudge_with_the_recorded_cube_replaced_by_a_flat_card_is_not_followed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    bv, t = follow_vision(monkeypatch)
    for i in range(15):  # cell 1's black cube gone, a flat card left there
        t[0] += 0.2
        vf = bv.observe(frame(pose=shifted(0.02), markers=ALL_CARDS, xs=(4,), cards=(1,), seed=i))
        assert vf.reanchored is None
    assert "record" in bv.follow_why and "1" in bv.follow_why


def test_a_candidate_pose_read_leaves_the_kept_counters_alone(monkeypatch: pytest.MonkeyPatch) -> None:
    bv, t = follow_vision(monkeypatch)
    before = list(bv._kept)
    found = tuple(bv._det.detectMarkers(frame(pose=shifted(0.02), markers=ALL_CARDS))[:2])
    for _ in range(3):
        bv._read_at(frame(pose=shifted(0.02), markers=ALL_CARDS, xs=(4,), cards=(1,)), found, shifted(0.02))
    assert bv._kept == before


def draw_marker_at(img: np.ndarray, mid: int, xy: tuple[float, float], z: float) -> None:
    """A 35 mm ArUco sticker (white margin) at board (x, y) and height z."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    n = 240
    pad = np.full((n + 40, n + 40), 255, np.uint8)
    pad[20:-20, 20:-20] = cv2.aruco.generateImageMarker(d, mid, n)
    h = 0.0175 * (n + 40) / n
    (cx, cy), w = xy, np.float32
    world = np.array([[cx - h, cy + h, z], [cx + h, cy + h, z], [cx + h, cy - h, z], [cx - h, cy - h, z]])
    rvec, _ = cv2.Rodrigues(T_CAM_BOARD[:3, :3])
    p, _ = cv2.projectPoints(world, rvec, T_CAM_BOARD[:3, 3], K, DIST)
    m = cv2.getPerspectiveTransform(w([[0, 0], [n + 40, 0], [n + 40, n + 40], [0, n + 40]]), p.reshape(4, 2).astype(w))
    warped = cv2.warpPerspective(cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), m, SIZE)
    mask = cv2.warpPerspective(np.full_like(pad, 255), m, SIZE) > 0
    img[mask] = warped[mask]


@pytest.mark.parametrize(
    ("mid", "counts"),
    [(10, True), (20, False), (40, False), (11, False)],
    ids=["O cube", "X cube", "unknown id", "flat O token"],
)
def test_only_a_marked_o_cube_makes_a_staging_square_pickable(mid: int, counts: bool) -> None:
    from hri_tictactoe import piece_markers as pm

    img = frame()
    draw_marker_at(img, mid, board_frame.STAGING[0], pm.top_of(mid))
    bv = vision()
    vf = settle(bv, img, 4)
    assert bv.has_staged_cube(0) is counts and vf.staged == [counts]
def test_a_candidate_read_does_not_count_a_gone_marker_as_held_by_a_flat_residue() -> None:
    from hri_tictactoe import piece_markers as pm
    img = frame()
    draw_marker_at(img, 10, board_frame.cell_in_board(1)[:2], pm.top_of(10))
    bv = vision()
    settle(bv, img, 4)
    assert bv._tags[1].mark is not None
    found = tuple(bv._det.detectMarkers(frame(cards=(1,)))[:2])
    raw = bv._read_at(frame(cards=(1,)), found, T_CAM_BOARD)[2]
    assert raw[1] == EMPTY
def test_a_marked_o_with_a_black_solid_marker_x_is_not_pickable_as_o() -> None:
    from hri_tictactoe import piece_markers as pm
    img = frame(staged=(0,))
    draw_marker_at(img, 20, board_frame.STAGING[0], pm.top_of(20))
    bv = vision()
    vf = settle(bv, img, 4)
    assert bv.has_staged_cube(0) is False and vf.staged == [False]


# a cube over a cell line (2026-12-08)


def _off_centre(cell: int, dx: float, dy: float, seed: int = 0) -> np.ndarray:
    """A red cube on `cell`, its centre moved (dx, dy) m in the board frame."""
    img = to_camera(paper())
    x, y, _ = board_frame.cell_in_board(cell)
    draw_cube(img, x + dx, y + dy, RED)
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


@pytest.mark.parametrize(("cell", "dx", "dy"), [(4, 0.020, 0.0), (4, 0.0141, 0.0141), (0, 0.025, 0.0), (8, -0.0141, -0.0141)])
def test_a_cube_over_a_cell_line_reads_no_move_but_is_named_as_stray(cell: int, dx: float, dy: float) -> None:
    from game.vision_state import STRAY_SOLID

    bv = vision()
    bv.set_expected([EMPTY] * 9, X)
    settle(bv, BASELINE, 4)
    vf = settle(bv, _off_centre(cell, dx, dy), 6)
    assert vf.board == [EMPTY] * 9  # never a guess at the wrong cell
    assert vf.stray and cell in vf.stray, (vf.stray, STRAY_SOLID)


def test_a_cube_slightly_off_centre_is_read_and_its_spill_is_never_stray() -> None:
    bv = vision()
    bv.set_expected([EMPTY] * 9, X)
    settle(bv, BASELINE, 4)
    vf = settle(bv, _off_centre(4, 0.0, 0.010), 6)  # 10 mm toward cell 1: read, cell 1 part-filled
    assert vf.board[4] == X and vf.stray == ()
    for seed in range(1, 4):  # later frames, the same cube: the spill was there at the move
        assert bv.observe(_off_centre(4, 0.0, 0.010, seed)).stray == ()


def test_no_stray_on_an_empty_board_or_beside_centred_cubes() -> None:
    bv = vision()
    for seed in range(3):
        assert bv.observe(frame(seed=seed)).stray == ()
    bv.set_expected([EMPTY] * 9, X)
    vf = settle(bv, frame(xs=(0, 4), os_=(2, 6), staged=(0,)), 6)
    assert vf.stray == ()


def test_a_move_committed_while_occluded_still_retakes_the_spill() -> None:
    """the spill is compared with the board it was taken
    for, not the last frame's (an occluded frame does not refresh it)."""
    bv = vision()
    bv.set_expected([EMPTY] * 9, X)
    settle(bv, BASELINE, 4)
    vf = settle(bv, _off_centre(4, 0.0, 0.010), 6)
    assert vf.board[4] == X
    bv._spill_board = [EMPTY] * 9
    assert bv.observe(_off_centre(4, 0.0, 0.010, 5)).stray == ()


def test_stray_names_the_most_covered_cell_first() -> None:
    bv = vision()
    bv.set_expected([EMPTY] * 9, X)
    settle(bv, BASELINE, 4)
    vf = settle(bv, _off_centre(4, 0.0141, 0.0141), 6)
    assert len(vf.stray) == 2
    feats, _, _ = bv.features(_off_centre(4, 0.0141, 0.0141))
    assert feats[vf.stray[0]].solid >= feats[vf.stray[1]].solid


def _ramped(bv: BoardVision, monkeypatch: pytest.MonkeyPatch, solids: list[float], dt: float) -> list:
    """Cell 1's solid share set frame by frame (the rest the empty board's),
    `dt` s apart: what light drift or a cube put down looks like to stray."""
    import dataclasses

    from game import vision_state as vs

    t = [1000.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    real = bv.features
    base = real(BASELINE)
    out = []
    for sol in solids:
        feats = [dataclasses.replace(f, solid=sol, fill=sol) if j == 1 else f for j, f in enumerate(base[0])]
        monkeypatch.setattr(bv, "features", lambda img, *a, feats=feats, **k: (feats, base[1], base[2]))
        t[0] += dt
        out.append(bv.observe(BASELINE).stray)
    monkeypatch.setattr(bv, "features", real)
    return out


def test_a_slow_creep_of_change_is_no_stray_but_a_step_is(monkeypatch: pytest.MonkeyPatch) -> None:
    """light drift over a long turn must not ask for a cube."""
    bv = vision()
    settle(bv, BASELINE, 4)
    creep = _ramped(bv, monkeypatch, [0.01 * i for i in range(60)], dt=1.0)  # 0 to 0.59 over a minute
    assert all(s == () for s in creep)
    bv2 = vision()
    settle(bv2, BASELINE, 4)
    step = _ramped(bv2, monkeypatch, [0.0, 0.0, 0.45, 0.45, 0.45], dt=0.5)  # a cube put down
    assert step[2:] == [(1,), (1,), (1,)]


def test_a_cube_put_down_under_a_long_hand_still_reads_as_a_step(monkeypatch: pytest.MonkeyPatch) -> None:
    """the hand hides the board for 5 s;
    the baseline waits for it, the cube is still a stray."""
    from game import vision_state as vs

    bv = vision()
    bv.set_expected([EMPTY] * 9, X)
    t = [2000.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    for _ in range(4):
        t[0] += 0.2
        bv.observe(BASELINE)
    for _ in range(25):  # 5 s of a sweep (four cells and more): occluded, nothing counted
        t[0] += 0.2
        assert bv.observe(frame(hand=True, seed=3)).stray == ()
    out = []
    for i in range(6):
        t[0] += 0.2
        out.append(bv.observe(_off_centre(4, 0.020, 0.0, i)).stray)
    assert out[-1] and 4 in out[-1], out


def test_a_cube_after_light_drift_is_still_a_stray(monkeypatch: pytest.MonkeyPatch) -> None:
    """drift into 0.15-0.30 first, then a cube on top of it."""
    bv = vision()
    settle(bv, BASELINE, 4)
    seq = [0.005 * i for i in range(41)] + [0.55, 0.55, 0.55]  # 0.2 over 40 s, then +0.35 at once
    out = _ramped(bv, monkeypatch, seq, dt=1.0)
    assert all(s == () for s in out[:41]) and out[-1] == (1,)


def test_the_automatic_reference_waits_for_a_still_board(monkeypatch: pytest.MonkeyPatch) -> None:
    """Lab 2026-12-09: the last red cube lifted off cell 7, the reference was
    taken with the hand still there, and its absence read as an X. A hand
    moving (or anything changing frame to frame) holds the automatic
    reference until the cells stand still REF_STILL_S; "the board is clear"
    (force) is not held."""
    from game import vision_state as vs

    t = [500.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    bv = vision()
    for seed in range(12):  # 2.4 s still with the cube on cell 7
        t[0] += 0.2
        bv.observe(frame(xs=(7,), seed=seed))
    assert bv.still_for() >= vs.REF_STILL_S
    t[0] += 0.2
    bv.observe(frame(seed=10))  # the cube just lifted: a change from the last frame
    assert bv.still_for() == 0.0  # the lift reset the stillness
    assert not bv.reset_reference(frame(seed=11)) and "not still" in bv.reset_refused
    assert bv.reset_reference(frame(seed=11), force=True)  # the person's word is not held
    bv2 = vision()
    for seed in range(3):
        t[0] += 0.2
        bv2.observe(frame(xs=(7,), seed=seed))
    for seed in range(10):  # 2 s of an empty, still board
        t[0] += 0.2
        bv2.observe(frame(seed=20 + seed))
    assert bv2.still_for() >= vs.REF_STILL_S and bv2.reset_reference(frame(seed=40))


def test_a_stalled_camera_or_a_changed_frame_holds_the_automatic_reference(monkeypatch: pytest.MonkeyPatch) -> None:
    """stillness counts up to the last observed frame only;
    a stale stillness or a frame unlike it is refused."""
    from game import vision_state as vs

    t = [900.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    bv = vision()
    for seed in range(10):
        t[0] += 0.2
        bv.observe(frame(seed=seed))
    t[0] += 2.0  # the camera stalled: no frames for 2 s
    assert not bv.reset_reference(frame(seed=50)) and "not still" in bv.reset_refused
    t[0] += 0.2
    bv.observe(frame(seed=51))
    for seed in range(10):
        t[0] += 0.2
        bv.observe(frame(seed=60 + seed))
    assert not bv.reset_reference(frame(grey=(7,), seed=70))  # this frame is not the still board
    assert "not still" in bv.reset_refused
    assert bv.reset_reference(frame(seed=71))


def test_a_start_up_reference_from_another_board_place_is_carried_to_it() -> None:
    """Lab 2026-12-09: board_ref.png from before the sheet slid 57 mm; the
    staging squares compared with it at the old place read an empty Square 1
    as staged. Carried to the board's place now, they read right."""
    from game.vision_state import carry_reference, reference_pose

    old = shifted(0.057)  # uncarried, the staged cube below reads as no cube
    stale = frame(seed=98, pose=old, markers=(0, 1, 2, 3))
    t_ref = reference_pose(stale, K, DIST)
    assert t_ref is not None and np.abs(t_ref[:3, 3] - old[:3, 3]).max() < 0.003
    bv = BoardVision(K, DIST, T_CAM_BOARD, carry_reference(stale, K, DIST, t_ref, T_CAM_BOARD), 1, 3)
    vf = settle(bv, frame(markers=(0, 1, 2, 3)))
    assert vf.staged == [False] and vf.board == [EMPTY] * 9
    vf = settle(bv, frame(staged=(0,), markers=(0, 1, 2, 3)))
    assert vf.staged == [True] and vf.board == [EMPTY] * 9


def test_four_cubes_at_start_up_read_as_cubes_once_seeded() -> None:
    """Lab 2026-12-11: his four black cubes at start-up read as a sweep for good."""
    bv = vision()
    img = frame(os_=(4, 6, 7), xs=(8,), seed=11)
    assert not bv.reset_reference(img) and "hand or the arm" in bv.reset_refused
    seeded = bv.seed_cubes()
    assert seeded == {4: O, 6: O, 7: O, 8: X}
    bv.set_expected([EMPTY] * 9, X)
    vf = settle(bv, frame(os_=(4, 6, 7), xs=(8,), seed=12), 4)
    assert not vf.occluded and vf.stable
    assert [vf.board[j] for j in (4, 6, 7, 8)] == [O, O, O, X]


# The lab's board camera of 2026-12-11 (board_follow.json, ~46 deg): beyond
# cells 0/3/6, so the cubes on cells 2/5/8 lean their tops away from it and
# cell 2's top over board card 1.
LAB_POSE = look_at(np.array([-0.52, -0.33, 0.75]), np.array([0.05, 0.0, 0.0]))


def lab_frame(seed: int = 0, hand: bool = False, **kw) -> np.ndarray:
    img = frame(seed=seed, pose=LAB_POSE, markers=ALL_CARDS, **kw)
    if hand:
        rvec, _ = cv2.Rodrigues(LAB_POSE[:3, :3])
        p, _ = cv2.projectPoints(np.array([[0.02, 0.02, 0.0]]), rvec, LAB_POSE[:3, 3], K, DIST)
        c = tuple(int(v) for v in np.round(p.reshape(2)))
        cv2.ellipse(img, c, (190, 110), -30, 0, 360, (120, 150, 205), -1)
    return img


def lab_vision() -> BoardVision:
    return BoardVision(K, DIST, LAB_POSE, lab_frame(seed=99), 1, 3)


def test_a_black_cube_leaning_over_a_board_card_reads_o() -> None:
    """Lab 2026-12-11: a black cube on cell 2 (the corner by card 1) read
    empty, its top box half on the black card (no change there), so it was
    never tidied. The card is left out of the top and rise boxes."""
    bv = lab_vision()
    assert bv._geo.cardz[bv._rois[2]].mean() > 0.3  # the top box leans over the card
    vf = settle(bv, lab_frame(seed=1))
    assert vf.board == [EMPTY] * 9 and vf.stable  # an empty board reads empty
    vf = settle(bv, lab_frame(os_=(2,), seed=2))
    assert vf.board == [EMPTY, EMPTY, O] + [EMPTY] * 6 and vf.stable
    assert bv._colours[2].mark == O  # by its black top, not only the record
    # The start-up of 2026-12-11 but cell 0 (this synthetic grid line, 2 mm at
    # 25 grey, splits its top box; the printed one reads ~160 and does not).
    settle(bv, lab_frame(os_=(1, 2), seed=3))  # under SWEEP_CELLS new at a time
    vf = settle(bv, lab_frame(os_=(1, 2), xs=(4, 5, 8), seed=3))
    assert vf.board == [EMPTY, O, O, EMPTY, X, X, EMPTY, EMPTY, X]
    vf = settle(bv, lab_frame(os_=(1,), xs=(4, 5, 8), seed=4), 10)  # cell 2's cube taken
    assert vf.board == [EMPTY, O, EMPTY, EMPTY, X, X, EMPTY, EMPTY, X]


def test_a_red_cube_by_a_board_card_reads_x_and_a_neighbour_leaves_it_empty() -> None:
    bv = lab_vision()
    vf = settle(bv, lab_frame(xs=(2,), seed=5))
    assert vf.board == [EMPTY, EMPTY, X] + [EMPTY] * 6
    bv = lab_vision()
    vf = settle(bv, lab_frame(os_=(1, 5), seed=6))
    assert vf.board == [EMPTY, O, EMPTY, EMPTY, EMPTY, O, EMPTY, EMPTY, EMPTY]


def test_a_reset_by_a_board_card_refuses_the_black_cube_there() -> None:
    # Missed, the cube went into a re-taken reference and stayed invisible.
    bv = lab_vision()
    assert not bv.reset_reference(lab_frame(os_=(2,), seed=7))
    assert bv.reset_occupied == [2] and "2 black" in bv.reset_refused


def test_a_hand_over_the_cells_by_the_card_is_still_a_sweep() -> None:
    bv = lab_vision()
    settle(bv, lab_frame(seed=8))
    hand = lab_frame(hand=True, seed=9)
    for _ in range(4):
        vf = bv.observe(hand)
        changed = [i for i, c in enumerate(vf.cells) if c.raw != c.mark]
        assert len(changed) >= 4 and 2 in changed and vf.occluded and not vf.stable
    vf = settle(bv, lab_frame(seed=10), 4)
    assert vf.board == [EMPTY] * 9 and vf.stable


def test_a_nudge_with_every_cube_taken_off_is_followed(monkeypatch: pytest.MonkeyPatch) -> None:
    # Lab 2026-12-12: both cubes off while the board slid 41 mm; refused, the
    # tidy-up waited forever on his missing cube.
    bv, t = follow_vision(monkeypatch)
    vfs = look(bv, t, shifted(0.03), 15, xs=(), os_=())
    assert any(v.reanchored is not None for v in vfs), bv.follow_why
