"""ArUco markers on cube tops: id to mark, pose on the cube-top plane, cells."""

from __future__ import annotations

import math

import cv2
import numpy as np
import pytest
from hri_tictactoe import piece_markers as pm

K = np.array([[918.239, 0, 637.673], [0, 916.401, 365.800], [0, 0, 1.0]])
DIST = np.zeros(5)


def cam_board(tilt_deg: float = 40.0, dist: float = 0.55) -> np.ndarray:
    """Camera looking at the board centre from the -y side, `tilt_deg` from
    straight down."""
    a = math.radians(tilt_deg)
    eye = np.array([0.0, -dist * math.sin(a), dist * math.cos(a)])
    z = -eye / np.linalg.norm(eye)
    x = np.array([1.0, 0.0, 0.0])
    y = np.cross(z, x)
    r_board_cam = np.column_stack([x, y, z])
    t = np.eye(4)
    t[:3, :3] = r_board_cam.T
    t[:3, 3] = -r_board_cam.T @ eye
    return t


def render(
    pieces: list[tuple[int, float, float, float]],
    t: np.ndarray,
    side: float = 0.035,
    z: float | None = None,
) -> np.ndarray:
    img = np.full((720, 1280, 3), 200, np.uint8)
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    rvec, _ = cv2.Rodrigues(t[:3, :3])
    for mid, x, y, yaw in pieces:
        n = 240
        tag = cv2.aruco.generateImageMarker(d, mid, n)
        pad = np.full((n + 60, n + 60), 255, np.uint8)
        pad[30:-30, 30:-30] = tag
        h = side / 2 * (n + 60) / n
        a = math.radians(yaw)
        ca, sa = math.cos(a), math.sin(a)
        local = [(-h, h), (h, h), (h, -h), (-h, -h)]
        world = np.array(
            [
                [
                    x + ca * u - sa * v,
                    y + sa * u + ca * v,
                    pm.top_of(mid) if z is None else z,
                ]
                for u, v in local
            ]
        )
        px, _ = cv2.projectPoints(world, rvec, t[:3, 3], K, DIST)
        src = np.float32([[0, 0], [n + 60, 0], [n + 60, n + 60], [0, n + 60]])
        m = cv2.getPerspectiveTransform(src, px.reshape(4, 2).astype(np.float32))
        warped = cv2.warpPerspective(
            cv2.cvtColor(pad, cv2.COLOR_GRAY2BGR), m, (1280, 720)
        )
        mask = cv2.warpPerspective(np.full_like(pad, 255), m, (1280, 720)) > 0
        img[mask] = warped[mask]
    return img


def test_parse_ids() -> None:
    assert pm.parse_ids("10-12, 15") == {10, 11, 12, 15}
    assert pm.mark_of(10) == "O"
    assert pm.mark_of(25) == "X"
    assert pm.mark_of(40) is None


@pytest.mark.parametrize("tilt", [20.0, 45.0])
def test_pose_on_cube_top_plane(tilt: float) -> None:
    t = cam_board(tilt)
    img = render([(10, 0.0, 0.0, 17.0), (20, -0.06, 0.06, -30.0)], t)
    found = {p.marker_id: p for p in pm.detect(img, K, DIST, t)}
    assert set(found) == {10, 20}
    o, x = found[10], found[20]
    assert not o.flat and not x.flat
    assert abs(o.x) < 0.0015 and abs(o.y) < 0.0015
    assert abs(o.yaw_deg - 17.0) < 1.5
    assert abs(x.x + 0.06) < 0.0015 and abs(x.y - 0.06) < 0.0015
    assert abs(x.square_yaw_deg - (-30.0)) < 1.5
    assert (o.mark, o.cell()) == ("O", 4)
    assert (x.mark, x.cell()) == ("X", 0)
    marks = pm.cell_marks(list(found.values()))
    assert marks[4] == "O" and marks[0] == "X" and marks.count(None) == 7
    assert pm.merge([False] * 9, marks)[4] is True


def test_flat_token_posed_on_the_paper() -> None:
    t = cam_board(45.0)
    img = render([(21, 0.06, -0.06, 0.0), (11, -0.06, 0.0, 10.0)], t)
    found = {p.marker_id: p for p in pm.detect(img, K, DIST, t)}
    assert found[21].flat and (found[21].mark, found[21].cell()) == ("X", 8)
    assert (found[11].mark, found[11].cell()) == ("O", 3)
    # Posed on the cube-top plane instead, it lands toward the camera.
    wrong = {p.marker_id: p for p in pm.detect(img, K, DIST, t, top_z=pm.CUBE)}
    assert abs(wrong[21].y - (-0.06)) > 0.02


def test_board_ids_skipped_and_staging_radius() -> None:
    t = cam_board(30.0)
    img = render([(0, 0.0, 0.0, 0.0), (12, 0.175 + 0.010, 0.095, 5.0)], t)
    pieces = pm.detect(img, K, DIST, t)
    assert [p.marker_id for p in pieces] == [12]
    assert pm.at_spot(pieces, (0.175, 0.095)) is pieces[0]
    assert pm.at_spot(pieces, (0.175, 0.095), radius=0.005) is None
    assert pieces[0].cell() is None


# unmarked cubes: the top face


def face(shape: str, n: int = 400) -> np.ndarray:
    """A 40 mm black cube top (n px), the recess darker: 'X', 'O' or ''."""
    img = np.full((n, n), 70, np.uint8)
    mm = n / 40
    if shape == "X":
        cv2.line(
            img,
            (int(5 * mm), int(5 * mm)),
            (int(35 * mm), int(35 * mm)),
            25,
            int(5 * mm),
        )
        cv2.line(
            img,
            (int(35 * mm), int(5 * mm)),
            (int(5 * mm), int(35 * mm)),
            25,
            int(5 * mm),
        )
    elif shape == "O":
        cv2.circle(img, (n // 2, n // 2), int(10.5 * mm), 25, int(4 * mm))
    return img


def render_top(shape: str, x: float, y: float, t: np.ndarray) -> np.ndarray:
    img = np.full((720, 1280, 3), 200, np.uint8)
    top = cv2.cvtColor(face(shape), cv2.COLOR_GRAY2BGR)
    n = top.shape[0]
    h = pm.CUBE / 2
    world = np.array(
        [
            [x - h, y + h, pm.CUBE],
            [x + h, y + h, pm.CUBE],
            [x + h, y - h, pm.CUBE],
            [x - h, y - h, pm.CUBE],
        ]
    )
    rvec, _ = cv2.Rodrigues(t[:3, :3])
    px, _ = cv2.projectPoints(world, rvec, t[:3, 3], K, DIST)
    src = np.float32([[0, 0], [n, 0], [n, n], [0, n]])
    m = cv2.getPerspectiveTransform(src, px.reshape(4, 2).astype(np.float32))
    warped = cv2.warpPerspective(top, m, (1280, 720))
    mask = cv2.warpPerspective(np.full((n, n), 255, np.uint8), m, (1280, 720)) > 0
    img[mask] = warped[mask]
    return img


@pytest.mark.parametrize("shape", ["X", "O"])
@pytest.mark.parametrize("tilt", [0.0, 40.0])
def test_top_mark_reads_the_recessed_shape(shape: str, tilt: float) -> None:
    t = cam_board(tilt)
    img = render_top(shape, 0.06, 0.0, t)
    assert pm.top_mark(img, K, DIST, t, 0.06, 0.0) == shape


def test_top_mark_unsure_on_a_plain_face_or_off_the_frame() -> None:
    t = cam_board()
    assert pm.top_mark(render_top("", 0.0, 0.0, t), K, DIST, t, 0.0, 0.0) is None
    assert pm.top_mark(render_top("X", 0.0, 0.0, t), K, DIST, t, 5.0, 0.0) is None


def test_cell_top_marks_is_off_by_default(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("HRI_TOP_MARK", raising=False)
    t = cam_board()
    img = render_top("O", 0.06, 0.0, t)
    occ = [False] * 9
    occ[5] = True
    assert pm.cell_top_marks(img, K, DIST, t, occ, [None] * 9) == [None] * 9


def test_cell_top_marks_only_fills_occupied_unmarked_cells(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv("HRI_TOP_MARK", "1")
    t = cam_board()
    img = render_top("O", 0.06, 0.0, t)  # cell 5
    occ = [False] * 9
    occ[5] = occ[3] = True
    marks: list[str | None] = [None] * 9
    marks[3] = "X"  # from a piece marker: kept
    out = pm.cell_top_marks(img, K, DIST, t, occ, marks)
    assert out[5] == "O" and out[3] == "X"
    assert all(out[i] is None for i in range(9) if i not in (3, 5))
    assert pm.cell_top_marks(img, K, DIST, t, occ, marks, skip={5})[5] is None
