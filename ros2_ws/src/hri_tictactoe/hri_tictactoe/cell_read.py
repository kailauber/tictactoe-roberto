"""Read the board in its own frame: which cells hold a cube, X or O, and where
the staging cubes are.

Frames are warped to top views of the board, 1 mm per pixel, through the board
pose from the markers, so every cell and staging spot is a fixed box whatever
the board's position. No hand-eye calibration is involved.

The empty-board reference is kept as a top view of the board plane itself
(z = 0). For a reading it is re-projected, through the current camera pose, to
the plane being measured: the cube tops (z = 40 mm) for cells, mid-height for
staging cubes, whose outline is then centred on the cube (as in cube_find).
So the reference stays valid when the board slides, and the printed grid does
not show up as change.

A cell is occupied when most of a 30 mm box at its centre differs from the
expected empty board. Its neighbours' side faces stay out of that box while
the camera looks down steeply enough (`parallax` <= MAX_PARALLAX). From
further off the side faces of the cell beyond (seen from the camera) smear in
from the far side; the box then shrinks to 20 mm and moves toward the camera,
inside the cell's own cube top (`cell_box`, up to MAX_OBLIQUE_LEAN per axis;
lab_smoke.py checks both). The frame is scaled to the reference's brightness
first, so a change of exposure or light is not read as change.
X and O come from the shape classifier (token_shape.py) when one is trained,
else from whose turn it is (core.reconcile.fill_marks).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import cv2
import numpy as np

from core import board_frame
from hri_tictactoe.token_shape import TokenModel

Mat = np.ndarray

MM = 0.001
HALF_X = 0.28  # m: the printed staging squares reach x = 0.263
HALF_Y = 0.13
SIZE = (round(2 * HALF_X / MM), round(2 * HALF_Y / MM))  # (w, h) px
CELL_BOX = 0.030  # m, side of the box measured inside each cell
CROP = 0.044  # m, side of the crop handed to the token classifier
STAGE_BOX = 0.060  # m, search square around a staging spot (65 mm apart)
MAX_PARALLAX = 0.025  # m a cube top may lean over its base for CELL_BOX
OBLIQUE_BOX = 0.020  # m, the cell box when the tops lean further
BOX_MARGIN = 0.002  # m kept clear of the far neighbour's side faces
# Extra clearance from the far neighbour on the oblique camera: the centre
# cube's leaning side read as top middle on the low D435 (lab, 2026-11-18), so
# each box sits further on the front (camera) side of its own cube top.
FRONT_BIAS = 0.004  # m
MIN_SPAN = 0.006  # m, the narrowest box side kept
# Lean along a board axis up to which the oblique box clears the far neighbour
# while staying on its own cube top.
MAX_OBLIQUE_LEAN = board_frame.PITCH - OBLIQUE_BOX - 2 * BOX_MARGIN


def to_px(x: float, y: float) -> tuple[float, float]:
    """Board metres to top-view pixels (x right; y up becomes v down)."""
    return (x + HALF_X) / MM, (HALF_Y - y) / MM


def to_board(u: float, v: float) -> tuple[float, float]:
    return u * MM - HALF_X, HALF_Y - v * MM


def homography(k: Mat, dist: Mat, t_cam_board: Mat, z: float) -> Mat:
    """Image pixels to top-view pixels, for the board plane lifted to `z`."""
    corners = np.array(
        [
            [-HALF_X, HALF_Y, z],
            [HALF_X, HALF_Y, z],
            [HALF_X, -HALF_Y, z],
            [-HALF_X, -HALF_Y, z],
        ]
    )
    rvec, _ = cv2.Rodrigues(t_cam_board[:3, :3])
    img, _ = cv2.projectPoints(corners, rvec, t_cam_board[:3, 3], k, dist)
    top = np.array([to_px(x, y) for x, y, _ in corners], np.float32)
    return cv2.getPerspectiveTransform(img.reshape(4, 2).astype(np.float32), top)


def warp(img: Mat, h: Mat) -> Mat:
    return cv2.warpPerspective(img, h, SIZE, flags=cv2.INTER_LINEAR, borderValue=0)


def grey(img: Mat) -> Mat:
    g = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY) if img.ndim == 3 else img
    return cv2.GaussianBlur(g, (5, 5), 0)


def box(cx: float, cy: float, side: float) -> tuple[slice, slice]:
    u, v = to_px(cx, cy)
    r = side / MM / 2
    return (
        slice(max(0, round(v - r)), round(v + r)),
        slice(max(0, round(u - r)), round(u + r)),
    )


def lean(t_cam_board: Mat, i: int) -> tuple[float, float]:
    """Board xy (m) by which cell i's cube base appears shifted from its top, in
    the cube-top view: toward the camera."""
    cx, cy, _ = board_frame.cell_in_board(i)
    return lean_at(t_cam_board, cx, cy)


def lean_at(t_cam_board: Mat, cx: float, cy: float) -> tuple[float, float]:
    """`lean` for a cube standing at board (cx, cy)."""
    cam = -t_cam_board[:3, :3].T @ t_cam_board[:3, 3]  # camera centre, board frame
    height = float(cam[2]) - board_frame.CUBE
    if height <= 0:
        return float("inf"), float("inf")
    s = board_frame.CUBE / height
    return s * (float(cam[0]) - cx), s * (float(cam[1]) - cy)


def parallax(t_cam_board: Mat) -> float:
    """How far (m) a cube top appears shifted from its base, at the worst cell."""
    return max(float(np.hypot(*lean(t_cam_board, i))) for i in range(9))


def axis_lean(t_cam_board: Mat) -> float:
    """The worst lean along one board axis, for MAX_OBLIQUE_LEAN."""
    return max(max(map(abs, lean(t_cam_board, i))) for i in range(9))


def cell_box(t_cam_board: Mat, i: int) -> tuple[slice, slice]:
    """The box measured in cell i: CELL_BOX at the centre for a steep camera,
    else a box on the camera side of the cell's own cube top, per axis
    FRONT_BIAS clear of the far neighbour's leaning side faces (`_front_span`)."""
    cx, cy, _ = board_frame.cell_in_board(i)
    lx, ly = lean(t_cam_board, i)
    if np.hypot(lx, ly) <= MAX_PARALLAX:
        return box(cx, cy, CELL_BOX)
    lo_hi = [_front_span(a) for a in (lx, ly)]
    (x0, x1), (y0, y1) = ((c + a, c + b) for c, (a, b) in zip((cx, cy), lo_hi, strict=True))
    u0, v0 = to_px(x0, y1)
    u1, v1 = to_px(x1, y0)
    return (
        slice(max(0, round(v0)), round(v1)),
        slice(max(0, round(u0)), round(u1)),
    )


def _front_span(a: float) -> tuple[float, float]:
    """Box extent (lo, hi) about the cell centre along one board axis with
    lean `a` (> 0: the camera lies toward +): on the cell's own cube top, its
    far end FRONT_BIAS clear of the far neighbour's leaning side faces, at most
    OBLIQUE_BOX long and pushed to the camera side."""
    half = OBLIQUE_BOX / 2
    if a == 0:
        return -half, half
    near = board_frame.CUBE / 2 - BOX_MARGIN  # own top edge, camera side
    gap = board_frame.PITCH - board_frame.CUBE / 2 - abs(a)  # neighbour spill
    far = min(board_frame.CUBE / 2, gap) - BOX_MARGIN - FRONT_BIAS
    lo = max(-far, near - OBLIQUE_BOX)
    lo = min(lo, near - MIN_SPAN)
    return (lo, near) if a > 0 else (-near, -lo)


@dataclass(frozen=True)
class CellRead:
    occupied: list[bool | None]  # None: unsure
    marks: list[str | None]  # the classifier's mark per occupied cell, else None
    confidence: float  # weakest cell
    occluded: bool
    hidden: frozenset[int]  # cells the arm hides
    staging: list[tuple[float, float] | None]  # board xy of the cube at each spot
    # Several unsure cells at once, or a bright one, outside the arm: a hand.
    hand: bool = False
    # Share of the board area outside the cells and the staging squares (with
    # room for leaning cube sides) that differs from the empty reference: a
    # hand or sleeve still in view. Above STRAY_LIMIT no motion may start.
    stray: float = 0.0


@dataclass
class CellReader:
    reference: Mat  # grey top view of the empty board plane (z = 0)
    model: TokenModel | None = None
    threshold: int = 30  # grey-level change that counts
    full: float = 0.55  # changed share of a cell box: occupied
    empty: float = 0.15  # changed share at or below: empty
    # The tokens are black. A changed cell brighter than this is a hand or a
    # sleeve over it, not a token: the reading is then occluded.
    max_token_grey: int = 110
    outline_threshold: int = 15  # staging cubes: black on the dark mat

    @classmethod
    def from_frame(
        cls,
        frame: Mat,
        k: Mat,
        dist: Mat,
        t_cam_board: Mat,
        model: TokenModel | None = None,
    ) -> CellReader:
        """From a frame of the empty board with the staging rows clear."""
        return cls(grey(warp(frame, homography(k, dist, t_cam_board, 0.0))), model)

    def expected(
        self, k: Mat, dist: Mat, t_cam_board: Mat, z: float
    ) -> tuple[Mat, Mat]:
        """The empty board as it would look in the top view at height `z`, and
        where that is known."""
        h0 = homography(k, dist, t_cam_board, 0.0)
        hz = homography(k, dist, t_cam_board, z)
        m = hz @ np.linalg.inv(h0)
        exp = warp(self.reference, m)
        valid = warp(np.full_like(self.reference, 255), m) > 0
        return exp, valid

    def changed(
        self, frame: Mat, k: Mat, dist: Mat, t_cam_board: Mat, z: float
    ) -> tuple[Mat, Mat, Mat]:
        """(change mask, the top view of the frame, its grey at the
        reference's brightness) at height z."""
        top = warp(frame, homography(k, dist, t_cam_board, z))
        exp, valid = self.expected(k, dist, t_cam_board, z)
        g = matched(grey(top), exp, valid, self.max_token_grey)
        ch = (cv2.absdiff(g, exp) > self.threshold) & valid
        return ch.astype(np.uint8), top, g

    def paper(self, k: Mat, dist: Mat, t_cam_board: Mat) -> Mat:
        """Where the reference shows bare paper at cube-top height, a few mm in
        from every edge: the sheet moves with the board, the mat around it
        does not, so only the paper can be compared after a slide."""
        exp, valid = self.expected(k, dist, t_cam_board, board_frame.CUBE)
        sheet = ((exp > self.max_token_grey) & valid).astype(np.uint8)
        return cv2.erode(sheet, np.ones((9, 9), np.uint8)) > 0

    def outline(self, frame: Mat, k: Mat, dist: Mat, t_cam_board: Mat) -> Mat:
        """Change at mid-cube height with a lower threshold: the whole outline
        of a black cube on the dark mat, so its centroid is the cube's centre.
        Opened, so pixel noise does not pull the centroid."""
        top = warp(frame, homography(k, dist, t_cam_board, board_frame.CUBE / 2))
        exp, valid = self.expected(k, dist, t_cam_board, board_frame.CUBE / 2)
        g = matched(grey(top), exp, valid, self.max_token_grey)
        ch = ((cv2.absdiff(g, exp) > self.outline_threshold) & valid).astype(np.uint8)
        return cv2.morphologyEx(ch, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8))

    def read(
        self,
        frame: Mat,
        k: Mat,
        dist: Mat,
        t_cam_board: Mat,
        hidden: frozenset[int] = frozenset(),
        spots: list[tuple[float, float]] | None = None,
    ) -> CellRead:
        """`spots`: the staging spots in the board frame now (default STAGING)."""
        ch, top, top_grey = self.changed(frame, k, dist, t_cam_board, board_frame.CUBE)
        occupied: list[bool | None] = []
        marks: list[str | None] = []
        worst = 1.0
        bright = False
        for i in range(9):
            cx, cy, _ = board_frame.cell_in_board(i)
            b = cell_box(t_cam_board, i)
            f = float(ch[b].mean())
            occ: bool | None
            if f >= self.full and float(np.median(top_grey[b])) > self.max_token_grey:
                occ, conf = None, 0.0
                bright = bright or i not in hidden  # the arm is bright too
            elif f >= self.full:
                occ, conf = True, min(1.0, 0.5 + (f - self.full) / (1 - self.full))
            elif f <= self.empty:
                occ, conf = False, 1.0 - f
            else:
                occ, conf = None, 0.2
            mark = None
            if occ and self.model is not None:
                mark, p = self.model.predict(top[box(cx, cy, CROP)])
                conf = min(conf, p)
            occupied.append(occ)
            marks.append(mark)
            worst = min(worst, conf)
        unsure = sum(o is None for i, o in enumerate(occupied) if i not in hidden)
        hand = unsure >= 2 or bright
        mid = self.outline(frame, k, dist, t_cam_board)
        return CellRead(
            occupied,
            marks,
            round(worst, 3),
            occluded=hand or bool(hidden),
            hidden=hidden,
            hand=hand,
            staging=self.staging(mid, spots),
            stray=stray_share(
                ch, top_grey, t_cam_board, spots, paper=self.paper(k, dist, t_cam_board)
            ),
        )

    def staging(
        self, ch: Mat, spots: list[tuple[float, float]] | None = None
    ) -> list[tuple[float, float] | None]:
        """Board xy of the cube at each staging spot, from its outline at
        mid-height, which is centred on the cube."""
        out: list[tuple[float, float] | None] = []
        cube_px = (board_frame.CUBE / MM) ** 2
        for sx, sy in spots or list(board_frame.STAGING):
            rows, cols = box(sx, sy, STAGE_BOX)
            patch = ch[rows, cols]
            if patch.sum() < 0.5 * cube_px:
                out.append(None)
                continue
            vs, us = np.nonzero(patch)
            x, y = to_board(
                float(us.mean()) + cols.start, float(vs.mean()) + rows.start
            )
            out.append((x, y) if np.hypot(x - sx, y - sy) < 0.025 else None)
        return out


def matched(g: Mat, exp: Mat, valid: Mat, paper: int = 110, limit: float = 2.0) -> Mat:
    """`g` scaled to the reference's brightness: by the median ratio over what
    is paper in the reference (brighter than `paper`). Tokens and a hand cover
    little of it, so they barely move the median."""
    keep = valid & (g > 0) & (exp > paper)
    if not keep.any():
        return g
    gain = float(np.median(exp[keep].astype(np.float32) / g[keep]))
    gain = min(limit, max(1 / limit, gain))
    return np.clip(g.astype(np.float32) * gain, 0, 255).astype(np.uint8)


def crop(top: Mat, cell: int) -> Mat:
    """The classifier's crop of a cell from a cube-top view."""
    cx, cy, _ = board_frame.cell_in_board(cell)
    return top[box(cx, cy, CROP)]


def intrusion(
    before: Mat,
    now: Mat,
    exclude: Mat,
    threshold: int = 30,
    limit: float = 0.01,
    darker_ok: Mat | None = None,
    brighter_ok: Mat | None = None,
) -> tuple[bool, float]:
    """Change between two grey top views taken during one motion, outside
    `exclude` (the arm, and the spots it picks from and places on). `now` is
    first scaled to `before`'s brightness: the dark arm entering the view makes
    the camera's auto exposure brighten the whole frame (lab, 2026-11-18).

    Inside `darker_ok` only a brightening counts (where the arm's shadow may
    fall now), inside `brighter_ok` only a darkening (where its shadow lay
    when `before` was taken): a shadow only ever darkens."""
    valid = (exclude == 0) & (before > 0)
    # The gain from paper the shadow cannot reach, while enough of it is left.
    lit = valid & ~_zone(darker_ok) & ~_zone(brighter_ok)
    now = matched(now, before, lit if lit.sum() > 0.1 * valid.sum() else valid)
    ch = _changed(before, now, threshold, darker_ok, brighter_ok)
    keep = (exclude == 0) & (before > 0) & (now > 0)
    share = float(ch[keep].mean()) if keep.any() else 0.0
    return share > limit, share


def _zone(m: Mat | None) -> Mat:
    return np.False_ if m is None else m > 0


def _changed(
    before: Mat,
    now: Mat,
    threshold: int,
    darker_ok: Mat | None = None,
    brighter_ok: Mat | None = None,
) -> Mat:
    """Pixels changed by more than `threshold`, without a darkening inside
    `darker_ok` or a brightening inside `brighter_ok`, opened against flicker."""
    diff = now.astype(np.int16) - before.astype(np.int16)
    big = (np.abs(diff) > threshold) & ~(_zone(darker_ok) & (diff < 0))
    big &= ~(_zone(brighter_ok) & (diff > 0))
    # Edges flicker by a pixel between frames; a hand is not that thin.
    return (
        cv2.morphologyEx(
            big.astype(np.uint8), cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)
        )
        > 0
    )


STRAY_LIMIT = 0.01  # share of the off-cell board area: a hand is ~5 %


def stray_share(
    ch: Mat,
    top_grey: Mat,
    t_cam_board: Mat,
    spots: list[tuple[float, float]] | None = None,
    paper: Mat | None = None,
) -> float:
    """Share of the cube-top view outside the cells and staging squares (each
    with its cube's leaning sides) that `ch` marks as changed. A hand resting
    on a token it just put down changes little inside the cells, but its wrist
    and sleeve lie outside them: taken into the motion baseline, the hand's
    leaving then halted the arm for good (lab, 2026-11-18 13:05)."""
    cells = [board_frame.cell_in_board(i)[:2] for i in range(9)]
    mask = np.maximum(
        spot_mask(cells, board_frame.PITCH, t_cam_board=t_cam_board),
        spot_mask(
            list(spots or board_frame.STAGING), STAGE_BOX, t_cam_board=t_cam_board
        ),
    )
    c = cv2.morphologyEx(ch, cv2.MORPH_OPEN, np.ones((5, 5), np.uint8)) > 0
    keep = (mask == 0) & (top_grey > 0)
    if paper is not None:
        # Only the sheet: the mat beyond it shifts whenever the sheet does,
        # and read 4-7 % changed on an empty board (lab, 2026-11-18 14:09).
        keep &= paper
    return float(c[keep].mean()) if keep.any() else 0.0


def change_outside_cells(
    before: Mat,
    now: Mat,
    exclude: Mat,
    threshold: int = 30,
    limit: float = 0.002,
    darker_ok: Mat | None = None,
    brighter_ok: Mat | None = None,
) -> bool:
    """Whether anything changed outside the grid (with room for a cube's
    leaning sides) and `exclude`: a token put down changes only the grid.
    `darker_ok` and `brighter_ok` as in `intrusion`."""
    ch = _changed(before, now, threshold, darker_ok, brighter_ok)
    cells = spot_mask([(0.0, 0.0)], 2 * (1.5 * board_frame.PITCH + MAX_PARALLAX))
    keep = (exclude == 0) & (cells == 0) & (before > 0) & (now > 0)
    return bool(keep.any()) and float(ch[keep].mean()) > limit


def arm_mask(
    t_cam_board: Mat,
    segments: list[tuple[tuple[float, ...], tuple[float, ...], float]],
    z: float = board_frame.CUBE,
    grow: float = 1.5,
    samples: int = 10,
) -> Mat:
    """Top-view mask (plane at `z`) of what the arm hides from the camera.

    `segments` are (start, end, radius) in the board frame. Each sample point
    is carried along its camera ray down to the plane; the radius scales with
    it. Points level with the camera or above it hide nothing there. Done in
    board space, not by warping an image mask: a warp folds image points
    beyond the plane's horizon back onto the board.
    """
    cam = -t_cam_board[:3, :3].T @ t_cam_board[:3, 3]
    m = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    for a, b, r in segments:
        prev = None
        for k in range(samples + 1):
            p = np.array(a) + (np.array(b) - np.array(a)) * k / samples
            if p[2] >= cam[2] - 1e-3:
                prev = None
                continue
            s = (z - cam[2]) / (p[2] - cam[2])
            if s <= 0:
                prev = None
                continue
            x = cam + s * (p - cam)
            u, v = to_px(float(x[0]), float(x[1]))
            rad = max(1, round(r * s * grow / MM))
            here = (round(u), round(v))
            if abs(here[0]) > 4 * SIZE[0] or abs(here[1]) > 4 * SIZE[1]:
                prev = None
                continue
            cv2.circle(m, here, rad, 255, -1)
            if prev is not None:
                cv2.line(m, prev, here, 255, 2 * rad)
            prev = here
    return m


SHADOW_SPREAD = 0.3  # m of shadow halo per m of height: room lights are not overhead
SHADOW_MAX_H = 0.35  # m; higher parts cast shadows too faint to pass the threshold


def shadow_mask(
    t_cam_board: Mat,
    segments: list[tuple[tuple[float, ...], tuple[float, ...], float]],
    z: float = board_frame.CUBE,
    spread: float = SHADOW_SPREAD,
    max_h: float = SHADOW_MAX_H,
    samples: int = 10,
) -> Mat:
    """Top-view mask (plane at `z`) of where the arm's shadow can fall on the
    sheet: each sample point of `segments` (board frame) straight down onto
    the paper, widened by `spread` times its height, then along the camera ray
    to the plane. On the low board camera the shadow lies far from the arm's
    image, so arm_mask misses it and the nod halted the game (lab, 2026-11-18).
    """
    cam = -t_cam_board[:3, :3].T @ t_cam_board[:3, 3]
    m = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    if cam[2] <= z:
        return m
    s = (z - cam[2]) / (0.0 - cam[2])  # paper (z = 0) to the plane, along the ray
    for a, b, r in segments:
        for k in range(samples + 1):
            p = np.array(a) + (np.array(b) - np.array(a)) * k / samples
            h = float(p[2])
            if h > max_h:
                continue
            g = np.array([p[0], p[1], 0.0])
            x = cam + s * (g - cam)
            u, v = to_px(float(x[0]), float(x[1]))
            if abs(u) > 4 * SIZE[0] or abs(v) > 4 * SIZE[1]:
                continue
            rad = max(1, round((r + spread * max(h, 0.0)) * s / MM))
            cv2.circle(m, (round(u), round(v)), rad, 255, -1)
    return m


def spot_mask(
    spots: list[tuple[float, float]],
    side: float = STAGE_BOX,
    t_cam_board: Mat | None = None,
) -> Mat:
    """Top-view mask of board-frame spots. With `t_cam_board`, each also covers
    the side faces of a cube standing there, which lean toward the camera in
    the cube-top view: a cube lifted off a staging square left them behind as
    a change and halted the game (lab, 2026-11-18)."""
    m = np.zeros((SIZE[1], SIZE[0]), np.uint8)
    r = side / 2
    for x, y in spots:
        lx, ly = (0.0, 0.0) if t_cam_board is None else lean_at(t_cam_board, x, y)
        if not (math.isfinite(lx) and math.isfinite(ly)):
            lx = ly = 0.0
        pts = [
            to_px(x + dx + ox, y + dy + oy)
            for ox, oy in ((0.0, 0.0), (lx, ly))
            for dx in (-r, r)
            for dy in (-r, r)
        ]
        hull = cv2.convexHull(np.round(np.array(pts)).astype(np.int32))
        cv2.fillConvexPoly(m, hull, 255)
    return m
