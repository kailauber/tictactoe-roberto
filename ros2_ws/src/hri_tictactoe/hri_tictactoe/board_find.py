"""Board pose from its four corner markers, and the nine cells in base_link.

Board geometry from the ArUco markers, without ROS, so the Mac can run it on
the D435 directly and the tests can render scenes for it. Markers are ArUco
DICT_4X4_50 ids 0..3, clockwise from top-left, `spacing` centre to centre.
Cell i is row-major from the cell nearest marker 0.

Which sheet is on the table (`board_profile`, env HRI_BOARD) sets the printed
marker edge the pose fit uses: "v2" (default, make_board_a3.py, 60 mm) or
"casino" (make_board_casino.py, 27 mm). The centres, cells and staging
squares are the same on both.
"""

from __future__ import annotations

import os
import sys
from collections.abc import Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

Mat = np.ndarray

BOARD_ENV = "HRI_BOARD"


@dataclass(frozen=True)
class BoardProfile:
    """A printed board sheet: its name and the black edge of its markers (m)."""

    name: str
    marker_size: float
    sheet: str  # the generator, for messages
    quiet: float  # m of white round each marker's black border
    # The smallest marker edge (px) camcheck passes, and below `warn_marker_px`
    # it warns (0: no warning band).
    min_marker_px: float
    warn_marker_px: float = 0.0
    spots: int = 6  # staging squares printed: board_frame.STAGING[:spots]
    # cv2.aruco corner refinement for its cards (detector)
    corner_refine: int = cv2.aruco.CORNER_REFINE_SUBPIX
    # Green baize felt round the slots (vision_state.FELT_*): the felt is
    # table, never a cube, even where it reads as dark as a black O.
    felt: bool = False


PROFILES = {
    # 40 px (~7 px per module) was the v1 cards' floor; the 60 mm cards read
    # ~37-39 px at the lab's 1.1 m and played whole games there (2026-11-25,
    # 2026-11-30), so under 40 px warns and the floor is 30.
    "v2": BoardProfile("v2", 0.06, "infra/tools/make_board_a3.py", 0.004, 30.0, 40.0),
    # 27 mm cards are about 3 px per module at the lab's 1.1 m: subpixel
    # refinement snaps a corner half a module off there (2 mm pose error in
    # tests/test_casino_board.py renders), the contour fit does not. The 16 px
    # floor and the 22 px warning come from those rendered D435 frames only
    # (all four cards read at 16.5-23 px), not from a real frame.
    "casino": BoardProfile(
        "casino", 0.027, "infra/tools/make_board_casino.py", 0.008, 16.0, 22.0, 5,
        cv2.aruco.CORNER_REFINE_CONTOUR, True,
    ),  # fmt: skip
}
DEFAULT_PROFILE = "v2"


def board_profile() -> BoardProfile:
    """The sheet named by HRI_BOARD (unset or empty: v2); anything else raises."""
    name = os.environ.get(BOARD_ENV, "").strip().lower() or DEFAULT_PROFILE
    if name not in PROFILES:
        raise ValueError(
            f"{BOARD_ENV}={name!r} is not a board sheet: use one of "
            f"{', '.join(PROFILES)} (default {DEFAULT_PROFILE})"
        )
    return PROFILES[name]


def profile_or_exit() -> BoardProfile:
    """board_profile() for a program's main: a bad HRI_BOARD is one line on
    stderr and exit code 2, not a traceback."""
    try:
        return board_profile()
    except ValueError as e:
        print(e, file=sys.stderr)
        raise SystemExit(2) from None


def _marker_size() -> float:
    return board_profile().marker_size


@dataclass(frozen=True)
class BoardConfig:
    ids: tuple[int, int, int, int] = (0, 1, 2, 3)
    # The printed marker edge: from the sheet in use (board_profile), read
    # when the config is made.
    marker_size: float = field(default_factory=_marker_size)
    spacing: float = 0.22
    pitch: float = 0.06
    min_markers: int = 3
    max_reproj_px: float = 3.0


@dataclass(frozen=True)
class BoardFix:
    t_cam_board: Mat
    markers: tuple[int, ...]
    reproj_px: float


def detector() -> cv2.aruco.ArucoDetector:
    p = cv2.aruco.DetectorParameters()
    # Searched on the lab frames of 2026-11-12 (oblique view, two of three cards
    # readable): full error correction and 8 px per cell read both every time,
    # the defaults only one. Refined corners for the pose: subpixel for v2,
    # as the sheet in use says (board_profile).
    p.errorCorrectionRate = 1.0
    p.perspectiveRemovePixelPerCell = 8
    p.adaptiveThreshWinSizeMax = 23
    p.cornerRefinementMethod = board_profile().corner_refine
    return cv2.aruco.ArucoDetector(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), p
    )


def marker_centres(cfg: BoardConfig) -> dict[int, Mat]:
    h = cfg.spacing / 2
    a, b, c, d = cfg.ids
    return {
        a: np.array([-h, h, 0.0]),
        b: np.array([h, h, 0.0]),
        c: np.array([h, -h, 0.0]),
        d: np.array([-h, -h, 0.0]),
    }


def find_board(
    frame: Mat,
    k: Mat,
    dist: Mat,
    cfg: BoardConfig | None = None,
    det: cv2.aruco.ArucoDetector | None = None,
) -> BoardFix | None:
    """Camera-to-board transform, or None with too few markers or a poor fit."""
    corners, ids, _ = (det or detector()).detectMarkers(frame)
    return fit_board(corners, ids, k, dist, cfg)


def fit_board(
    corners: Sequence[Mat],
    ids: Mat | None,
    k: Mat,
    dist: Mat,
    cfg: BoardConfig | None = None,
) -> BoardFix | None:
    """`find_board` on markers already detected (`corners`, `ids` as
    detectMarkers gives them): None with fewer than `cfg.min_markers` board
    cards or a fit worse than `cfg.max_reproj_px`."""
    cfg = cfg or BoardConfig()
    if ids is None:
        return None
    found = {
        int(i): np.asarray(c, float).reshape(4, 2)
        for i, c in zip(np.asarray(ids).flatten(), corners, strict=True)
    }
    h = cfg.marker_size / 2
    local = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    obj, img, used = [], [], []
    for mid, centre in marker_centres(cfg).items():
        if mid in found:
            obj.append(local + centre)
            img.append(found[mid])
            used.append(mid)
    if len(used) < cfg.min_markers:
        return None
    obj_a = np.vstack(obj).astype(np.float64)
    img_a = np.vstack(img).astype(np.float64)
    ok, rvec, tvec = cv2.solvePnP(obj_a, img_a, k, dist, flags=cv2.SOLVEPNP_ITERATIVE)
    if not ok or not 0.05 < float(tvec.reshape(3)[2]) < 3.0:
        return None
    back, _ = cv2.projectPoints(obj_a, rvec, tvec, k, dist)
    err = float(np.mean(np.linalg.norm(back.reshape(-1, 2) - img_a, axis=1)))
    if err > cfg.max_reproj_px:
        return None
    t = np.eye(4)
    t[:3, :3] = cv2.Rodrigues(rvec)[0]
    t[:3, 3] = tvec.reshape(3)
    return BoardFix(t, tuple(sorted(used)), err)


def cells_in_board(cfg: BoardConfig | None = None) -> Mat:
    cfg = cfg or BoardConfig()
    return np.array(
        [
            [(c - 1) * cfg.pitch, (1 - r) * cfg.pitch, 0.0]
            for r, c in (divmod(i, 3) for i in range(9))
        ],
        float,
    )


def cells_in_base(
    t_base_cam: Mat, fix: BoardFix, cfg: BoardConfig | None = None
) -> Mat:
    """(9, 3) cell centres in base_link."""
    t = t_base_cam @ fix.t_cam_board
    pts = cells_in_board(cfg)
    return (t[:3, :3] @ pts.T).T + t[:3, 3]


def marker_errors(
    corners: Sequence[Mat],
    ids: Mat | None,
    k: Mat,
    dist: Mat,
    t_cam_board: Mat,
    cfg: BoardConfig | None = None,
) -> dict[int, float]:
    """Per board marker found by detectMarkers (`corners`, `ids`): the mean
    distance (px) of its corners from where the pose `t_cam_board` puts them."""
    cfg = cfg or BoardConfig()
    if ids is None:
        return {}
    h = cfg.marker_size / 2
    local = np.array([[-h, h, 0], [h, h, 0], [h, -h, 0], [-h, -h, 0]], float)
    rvec, _ = cv2.Rodrigues(np.asarray(t_cam_board, float)[:3, :3])
    tvec = np.asarray(t_cam_board, float)[:3, 3]
    centres = marker_centres(cfg)
    out: dict[int, float] = {}
    for mid, c in zip(np.asarray(ids).flatten(), corners, strict=True):
        if int(mid) not in centres:
            continue
        exp, _ = cv2.projectPoints(local + centres[int(mid)], rvec, tvec, k, dist)
        px = np.asarray(c, float).reshape(4, 2)
        out[int(mid)] = float(np.mean(np.linalg.norm(exp.reshape(-1, 2) - px, axis=1)))
    return out


def markers_agree(
    frame: Mat,
    k: Mat,
    dist: Mat,
    t_cam_board: Mat,
    cfg: BoardConfig | None = None,
    det: cv2.aruco.ArucoDetector | None = None,
    tol_px: float = 4.0,
) -> tuple[int, int]:
    """(agreeing, disagreeing) board markers in `frame` against a known pose.

    When tokens or the arm hide all but one or two cards, the pose cannot be
    solved again, but the cards still in view can confirm it has not changed.
    """
    corners, ids, _ = (det or detector()).detectMarkers(frame)
    errs = marker_errors(corners, ids, k, dist, t_cam_board, cfg)
    good = sum(e <= tol_px for e in errs.values())
    return good, len(errs) - good
