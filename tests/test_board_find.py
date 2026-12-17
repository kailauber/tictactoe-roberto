"""Board finder on scenes rendered through a known camera pose."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from hri_tictactoe.board_find import (
    BoardConfig,
    cells_in_base,
    find_board,
    marker_centres,
)
from hri_tictactoe.cube_find import project

# D435 colour at 1280x720 (factory values).
K = np.array([[918.239, 0, 637.673], [0, 916.401, 365.800], [0, 0, 1.0]])
DIST = np.zeros(5)
TABLE = -0.016


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Camera pose in base_link: optical z toward target, image y roughly down."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, y, z])
    t[:3, 3] = eye
    return t


CAM = look_at(np.array([0.45, 0.75, 0.40]), np.array([0.0, 0.32, TABLE]))


def board_pose(cx: float, cy: float, yaw_deg: float) -> np.ndarray:
    a = math.radians(yaw_deg)
    t = np.eye(4)
    t[:3, :3] = [
        [math.cos(a), -math.sin(a), 0],
        [math.sin(a), math.cos(a), 0],
        [0, 0, 1],
    ]
    t[:3, 3] = (cx, cy, TABLE)
    return t


def render(
    t_base_board: np.ndarray, drop: tuple[int, ...] = (), seed: int = 0
) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((720, 1280, 3), 30, np.uint8)
    img[::30, :] = 120
    img[:, ::30] = 120
    cfg = BoardConfig()
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    for mid, centre in marker_centres(cfg).items():
        if mid in drop:
            continue
        tag = cv2.aruco.generateImageMarker(aruco, mid, 240)
        card = cv2.copyMakeBorder(tag, 40, 40, 40, 40, cv2.BORDER_CONSTANT, value=255)
        h = cfg.marker_size / 2 * 320 / 240  # card including the white margin
        quad = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]]) + centre
        base = (t_base_board[:3, :3] @ quad.T).T + t_base_board[:3, 3]
        dst = project(base, K, DIST, CAM).astype(np.float32)
        src = np.array([[0, 0], [319, 0], [319, 319], [0, 319]], np.float32)
        warp = cv2.warpPerspective(
            cv2.cvtColor(card, cv2.COLOR_GRAY2BGR),
            cv2.getPerspectiveTransform(src, dst),
            (1280, 720),
            flags=cv2.INTER_LINEAR,
            borderValue=(0, 0, 0),
        )
        mask = cv2.warpPerspective(
            np.full((320, 320), 255, np.uint8),
            cv2.getPerspectiveTransform(src, dst),
            (1280, 720),
        )
        img[mask > 0] = warp[mask > 0]
    noise = rng.normal(0, 2, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def truth_cells(t_base_board: np.ndarray) -> np.ndarray:
    pts = np.array(
        [
            [(c - 1) * 0.06, (1 - r) * 0.06, 0.0]
            for r, c in (divmod(i, 3) for i in range(9))
        ]
    )
    return (t_base_board[:3, :3] @ pts.T).T + t_base_board[:3, 3]


@pytest.mark.parametrize(("cx", "cy", "yaw"), [(0.0, 0.32, 0.0), (0.05, 0.30, 25.0)])
def test_cells_come_out_where_the_board_is(cx: float, cy: float, yaw: float) -> None:
    pose = board_pose(cx, cy, yaw)
    fix = find_board(render(pose), K, DIST)
    assert fix is not None and fix.markers == (0, 1, 2, 3)
    got = cells_in_base(CAM, fix)
    assert np.abs(got - truth_cells(pose)).max() < 0.003


def test_three_markers_are_enough() -> None:
    pose = board_pose(0.0, 0.32, 10.0)
    fix = find_board(render(pose, drop=(2,)), K, DIST)
    assert fix is not None and fix.markers == (0, 1, 3)
    assert np.abs(cells_in_base(CAM, fix) - truth_cells(pose)).max() < 0.005


def test_two_markers_are_not() -> None:
    img = render(board_pose(0.0, 0.32, 0.0), drop=(1, 2))
    assert find_board(img, K, DIST) is None


# board profile (HRI_BOARD)


def test_the_board_profile_defaults_to_the_v2_sheet(monkeypatch: pytest.MonkeyPatch) -> None:
    from hri_tictactoe import board_find as bf

    monkeypatch.delenv("HRI_BOARD", raising=False)
    assert bf.board_profile().name == "v2"
    assert bf.board_profile().marker_size == 0.06
    assert BoardConfig().marker_size == 0.06
    monkeypatch.setenv("HRI_BOARD", "v2")
    assert BoardConfig().marker_size == 0.06


def test_hri_board_casino_gives_27_mm_markers_through_the_default(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    from hri_tictactoe import board_find as bf

    monkeypatch.setenv("HRI_BOARD", "casino")
    assert bf.board_profile().name == "casino"
    cfg = BoardConfig(min_markers=4)  # every caller's BoardConfig(...) picks it up
    assert cfg.marker_size == 0.027
    assert cfg.spacing == 0.22 and cfg.pitch == 0.06  # the same centres
    assert BoardConfig(marker_size=0.05).marker_size == 0.05  # explicit still wins


def test_an_unknown_hri_board_raises_with_the_choices(monkeypatch: pytest.MonkeyPatch) -> None:
    from hri_tictactoe import board_find as bf

    monkeypatch.setenv("HRI_BOARD", "casion")
    with pytest.raises(ValueError, match=r"HRI_BOARD='casion'.*v2.*casino"):
        bf.board_profile()
    with pytest.raises(ValueError, match="HRI_BOARD"):
        BoardConfig()


def test_the_casino_sheet_is_found_with_its_27_mm_cards(monkeypatch: pytest.MonkeyPatch) -> None:
    """A board of 27 mm cards at the same centres: fitted only as the casino
    profile (the v2 size puts it 2.2 times too far away)."""
    monkeypatch.setenv("HRI_BOARD", "casino")
    cam = look_at(np.array([0.0, -0.45, 0.55]), np.array([0.0, 0.0, 0.0]))
    t_cam_board = np.linalg.inv(cam)
    img = np.full((720, 1280, 3), 235, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    n = 120
    for mid, c in marker_centres(BoardConfig()).items():
        h = 0.0135
        world = np.array([[c[0] - h, c[1] + h, 0], [c[0] + h, c[1] + h, 0], [c[0] + h, c[1] - h, 0], [c[0] - h, c[1] - h, 0]])
        rvec, _ = cv2.Rodrigues(t_cam_board[:3, :3])
        p, _ = cv2.projectPoints(world, rvec, t_cam_board[:3, 3], K, DIST)
        m = cv2.getPerspectiveTransform(
            np.float32([[0, 0], [n, 0], [n, n], [0, n]]), p.reshape(4, 2).astype(np.float32)
        )
        mark = cv2.cvtColor(cv2.aruco.generateImageMarker(d, mid, n), cv2.COLOR_GRAY2BGR)
        warped = cv2.warpPerspective(mark, m, (1280, 720), flags=cv2.INTER_AREA)
        inside = cv2.warpPerspective(np.full((n, n), 255, np.uint8), m, (1280, 720)) > 0
        img[inside] = warped[inside]
    fix = find_board(img, K, DIST)
    assert fix is not None and fix.markers == (0, 1, 2, 3)
    assert np.allclose(fix.t_cam_board[:3, 3], t_cam_board[:3, 3], atol=0.003)
    monkeypatch.setenv("HRI_BOARD", "v2")
    wrong = find_board(img, K, DIST)
    assert wrong is None or wrong.t_cam_board[2, 3] > 1.5 * t_cam_board[2, 3]


def test_the_detector_refines_corners_for_the_sheet_in_use(monkeypatch: pytest.MonkeyPatch) -> None:
    """v2 keeps the lab-searched subpixel refinement; the casino sheet's 27 mm
    cards (about 3 px per module at the lab's 1.1 m) refine on the contour:
    subpixel snaps a corner half a module off there (test_casino_board)."""
    from hri_tictactoe import board_find as bf

    assert bf.detector().getDetectorParameters().cornerRefinementMethod == cv2.aruco.CORNER_REFINE_SUBPIX
    monkeypatch.setenv("HRI_BOARD", "casino")
    p = bf.detector().getDetectorParameters()
    assert p.cornerRefinementMethod == cv2.aruco.CORNER_REFINE_CONTOUR
    assert p.errorCorrectionRate == 1.0 and p.perspectiveRemovePixelPerCell == 8  # the rest as v2


def test_each_sheet_says_how_many_staging_spots_it_prints() -> None:
    from hri_tictactoe import board_find as bf

    from core import board_frame

    assert bf.PROFILES["v2"].spots == len(board_frame.STAGING) == 6
    assert bf.PROFILES["casino"].spots == 5


def test_profile_or_exit_says_one_line_and_exits_2(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from hri_tictactoe import board_find as bf

    assert bf.profile_or_exit().name == "v2"
    monkeypatch.setenv("HRI_BOARD", "felt")
    with pytest.raises(SystemExit) as e:
        bf.profile_or_exit()
    assert e.value.code == 2
    assert capsys.readouterr().err == "HRI_BOARD='felt' is not a board sheet: use one of v2, casino (default v2)\n"
