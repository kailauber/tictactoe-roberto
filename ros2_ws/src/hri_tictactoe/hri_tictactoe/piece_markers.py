"""ArUco markers stuck on top of the cubes: which mark a piece is, and where.

The board's own cards are DICT_4X4_50 ids 0..3 (board_find). Any other id of
the same dictionary is read as a piece marker on a cube top, and its id range
says the mark: by default 10..19 are the robot's O cubes and 20..29 the
person's X tokens. Override with HRI_ARUCO_O / HRI_ARUCO_X ("10-19", or
"10,11,12"). With markers on the pieces the X/O call no longer depends on the
occupancy diff and who moved last; unmarked tokens fall back to that.

The pose comes from the board fix, not from the marker's own size: each marker
corner's camera ray is cut with the plane of the cube tops (board z = TOP_Z,
HRI_PIECE_TOP_MM, default the 40 mm cube), so a small marker seen obliquely
still gives the centre without parallax, and the printed marker size does not
need to be known. Yaw is the marker's top edge (corner 0 to 1) against the
board's x axis.

Flat tokens (paper or card, for the extra X and O of a full game) carry their
marker at FLAT_Z (HRI_FLAT_TOP_MM, default 1.5 mm) instead: only the ids in
CUBE_IDS (HRI_ARUCO_CUBES, default 10 and 20, the two printed cubes) sit at
TOP_Z. Posed on the wrong plane, a marker lands up to ~40 mm off toward the
camera, on the wrong cell.
"""

from __future__ import annotations

import math
import os
from dataclasses import dataclass

import cv2
import numpy as np

from hri_tictactoe.board_find import BoardConfig, detector

Mat = np.ndarray

PITCH = 0.06
CUBE = 0.04
CELL_RADIUS = 0.020  # m: a piece centre this close to a cell centre is on it
STAGING_RADIUS = 0.015  # m: within this of a staging square, the cube is on it


def parse_ids(text: str) -> frozenset[int]:
    """ "10-19" or "10,11,15-17" to a set of ids."""
    out: set[int] = set()
    for part in text.replace(" ", "").split(","):
        if not part:
            continue
        if "-" in part:
            a, b = part.split("-", 1)
            out.update(range(int(a), int(b) + 1))
        else:
            out.add(int(part))
    return frozenset(out)


O_IDS = parse_ids(os.environ.get("HRI_ARUCO_O", "10-19"))
X_IDS = parse_ids(os.environ.get("HRI_ARUCO_X", "20-29"))
TOP_Z = float(os.environ.get("HRI_PIECE_TOP_MM", str(CUBE * 1000))) / 1000
CUBE_IDS = parse_ids(os.environ.get("HRI_ARUCO_CUBES", "10,20"))
FLAT_Z = float(os.environ.get("HRI_FLAT_TOP_MM", "1.5")) / 1000


def top_of(marker_id: int) -> float:
    """Board z of the marker: a cube top for CUBE_IDS, else a flat token."""
    return TOP_Z if marker_id in CUBE_IDS else FLAT_Z


def mark_of(marker_id: int) -> str | None:
    """'O', 'X', or None for an id in neither range."""
    if marker_id in O_IDS and marker_id in X_IDS:
        raise ValueError(f"id {marker_id} is in both HRI_ARUCO_O and HRI_ARUCO_X")
    if marker_id in O_IDS:
        return "O"
    if marker_id in X_IDS:
        return "X"
    return None


@dataclass(frozen=True)
class Piece:
    marker_id: int
    mark: str | None  # 'O', 'X', or None (an id in neither range)
    x: float  # board frame, m, at the cube top
    y: float
    yaw_deg: float  # marker top edge against the board x axis, (-180, 180]
    corners_px: Mat  # (4, 2) image corners, for drawing
    top_z: float = TOP_Z  # board z of the marker plane it was posed on

    @property
    def flat(self) -> bool:
        return self.top_z < CUBE / 2

    @property
    def square_yaw_deg(self) -> float:
        """Yaw folded to [-45, 45): a square cube looks the same every 90 deg."""
        return (self.yaw_deg + 45.0) % 90.0 - 45.0

    def cell(self, pitch: float = PITCH, radius: float = CELL_RADIUS) -> int | None:
        """The cell (0..8, row-major from cell 0) the piece sits on, else None."""
        c = round(self.x / pitch) + 1
        r = 1 - round(self.y / pitch)
        if not (0 <= c <= 2 and 0 <= r <= 2):
            return None
        cx, cy = (c - 1) * pitch, (1 - r) * pitch
        return 3 * r + c if math.hypot(self.x - cx, self.y - cy) <= radius else None


def to_plane(px: Mat, k: Mat, dist: Mat, t_cam_board: Mat, z: float) -> Mat:
    """(n, 2) image points to (n, 2) board xy on the plane board z = `z`."""
    rays = cv2.undistortPoints(px.reshape(-1, 1, 2).astype(np.float64), k, dist)
    rays = np.hstack([rays.reshape(-1, 2), np.ones((len(px), 1))])
    r, t = t_cam_board[:3, :3], t_cam_board[:3, 3]
    origin = -r.T @ t  # camera centre in the board frame
    dirs = rays @ r  # = (r.T @ ray.T).T
    s = (z - origin[2]) / dirs[:, 2]
    return (origin[None, :] + s[:, None] * dirs)[:, :2]


def detect(
    frame: Mat,
    k: Mat,
    dist: Mat,
    t_cam_board: Mat,
    cfg: BoardConfig | None = None,
    det: cv2.aruco.ArucoDetector | None = None,
    top_z: float | None = None,
    found: tuple | None = None,
) -> list[Piece]:
    """Every non-board marker in `frame`, posed on its plane: `top_z` for all,
    or by default `top_of(id)` (cube top or flat token).

    `found`: (corners, ids) from an earlier detectMarkers on the same frame,
    to detect only once."""
    cfg = cfg or BoardConfig()
    corners, ids = (
        found if found is not None else (det or detector()).detectMarkers(frame)[:2]
    )
    if ids is None:
        return []
    out = []
    for mid, c in zip(np.asarray(ids).flatten(), corners, strict=True):
        mid = int(mid)
        if mid in cfg.ids:
            continue
        px = np.asarray(c, float).reshape(4, 2)
        z = top_of(mid) if top_z is None else top_z
        xy = to_plane(px, k, dist, t_cam_board, z)
        if not np.all(np.isfinite(xy)):
            continue
        cx, cy = xy.mean(axis=0)
        # Mean of the two edges along the marker's x (0->1 and 3->2).
        ex = (xy[1] - xy[0]) + (xy[2] - xy[3])
        yaw = math.degrees(math.atan2(ex[1], ex[0]))
        out.append(Piece(mid, mark_of(mid), float(cx), float(cy), yaw, px, z))
    return out


def cell_marks(pieces: list[Piece]) -> list[str | None]:
    """Per cell: the mark of the marked piece on it, else None. Two pieces of
    different marks on one cell (cannot be) leave it None."""
    out: list[str | None] = [None] * 9
    clash: set[int] = set()
    for p in pieces:
        i = p.cell()
        if i is None or p.mark is None:
            continue
        if out[i] not in (None, p.mark):
            clash.add(i)
        out[i] = p.mark
    for i in clash:
        out[i] = None
    return out


def merge(occupied: list[bool | None], marks: list[str | None]) -> list[bool | None]:
    """Occupancy with every marker-read cell set occupied."""
    return [True if m else o for o, m in zip(occupied, marks, strict=True)]


def at_spot(
    pieces: list[Piece], spot: tuple[float, float], radius: float = STAGING_RADIUS
) -> Piece | None:
    """The piece nearest a staging spot (board xy), if within `radius`."""
    best = None
    for p in pieces:
        d = math.hypot(p.x - spot[0], p.y - spot[1])
        if d <= radius and (best is None or d < best[0]):
            best = (d, p)
    return best[1] if best else None


# ------------------------------------------- unmarked cubes: the top face

# An unmarked cube has its X or O recessed into the top face. Seen from above,
# the recess is darker than the flat face: an X's centre (where its strokes
# cross) is dark; an O's centre is flat face, bright, inside a dark ring.
TOP_DELTA = float(os.environ.get("HRI_PIECE_TOP_DELTA", "12"))  # grey levels
TOP_MM = 0.5e-3  # m per pixel of the top-face patch
TOP_HALF = 0.018  # m: half side of the patch (the face is 40 mm)
CENTRE_R = 0.004  # m: the centre patch
RING_R = (0.008, 0.013)  # m: where an O's recessed ring lies
FACE_HALF = 0.016  # m: the face, inside its bevelled edges


def top_patch(
    frame: Mat,
    k: Mat,
    dist: Mat,
    t_cam_board: Mat,
    x: float,
    y: float,
    z: float = TOP_Z,
) -> Mat | None:
    """Grey top view (TOP_MM per px) of the plane z around board (x, y), or
    None when it is not wholly in the frame."""
    h = TOP_HALF
    corners = np.array(
        [[x - h, y + h, z], [x + h, y + h, z], [x + h, y - h, z], [x - h, y - h, z]]
    )
    rvec, _ = cv2.Rodrigues(np.asarray(t_cam_board, float)[:3, :3])
    img, _ = cv2.projectPoints(
        corners, rvec, np.asarray(t_cam_board, float)[:3, 3], k, dist
    )
    img = img.reshape(4, 2)
    hh, ww = frame.shape[:2]
    if not np.all(np.isfinite(img)) or (
        img.min() < 0 or img[:, 0].max() >= ww or img[:, 1].max() >= hh
    ):
        return None
    n = round(2 * h / TOP_MM)
    dst = np.array([[0, 0], [n - 1, 0], [n - 1, n - 1], [0, n - 1]], np.float32)
    m = cv2.getPerspectiveTransform(img.astype(np.float32), dst)
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return cv2.GaussianBlur(cv2.warpPerspective(g, m, (n, n)), (5, 5), 0)


def top_mark(
    frame: Mat,
    k: Mat,
    dist: Mat,
    t_cam_board: Mat,
    x: float,
    y: float,
    z: float = TOP_Z,
    delta: float = TOP_DELTA,
) -> str | None:
    """'X' or 'O' from the recessed shape on the top face of an unmarked cube
    at board (x, y), or None (unsure: fall back to the turn).

    X: the centre is darker than the face by `delta`. O: the centre is
    brighter than the ring around it by `delta` and about as bright as the
    face."""
    patch = top_patch(frame, k, dist, t_cam_board, x, y, z)
    if patch is None:
        return None
    n = patch.shape[0]
    yy, xx = np.mgrid[0:n, 0:n]
    r = np.hypot(xx - (n - 1) / 2, yy - (n - 1) / 2) * TOP_MM
    p = patch.astype(float)
    face = float(
        np.median(
            p[
                np.maximum(abs(xx - (n - 1) / 2), abs(yy - (n - 1) / 2)) * TOP_MM
                <= FACE_HALF
            ]
        )
    )
    centre = float(p[r <= CENTRE_R].mean())
    ring = float(p[(r >= RING_R[0]) & (r <= RING_R[1])].mean())
    if centre <= face - delta:
        return "X"
    if centre >= ring + delta and centre >= face - delta / 2:
        return "O"
    return None


def top_mark_on() -> bool:
    """HRI_TOP_MARK=1 turns the top-face read on. Off by default: unverified
    on the real cubes, and a misread on a cube already on the board reads as
    a swapped piece (audit, 2026-11-18)."""
    return os.environ.get("HRI_TOP_MARK", "0") == "1"


def cell_top_marks(
    frame: Mat,
    k: Mat,
    dist: Mat,
    t_cam_board: Mat,
    occupied: list[bool | None],
    marks: list[str | None],
    skip: frozenset[int] | set[int] = frozenset(),
    pitch: float = PITCH,
) -> list[str | None]:
    """`marks` with each occupied, unmarked cell (not in `skip`) read from its
    cube's top face where that is clear; the rest left as they are."""
    if not top_mark_on():
        return list(marks)
    out = list(marks)
    for i, (o, m) in enumerate(zip(occupied, marks, strict=True)):
        if o and m is None and i not in skip:
            r, c = divmod(i, 3)
            out[i] = top_mark(
                frame, k, dist, t_cam_board, (c - 1) * pitch, (1 - r) * pitch
            )
    return out
