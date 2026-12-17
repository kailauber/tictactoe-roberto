"""The board as the game sees it: X, O or empty per cell, a cube on the staging
square, and what the person did since the robot's last look.

The person plays red 40 mm cubes (X), Roberto black ones (O).
The camera reads OCCUPANCY (a cube or not) and, from the colour
of a cube's top face (`cube_colour`, debounced per cell), its mark: so an O
cube swapped for an X cube (OVERWROTE_ROBOT_PIECE) shows, as a moved or
removed cube, or two new ones, do. A piece marker, if any, beats the colour;
a colour that is neither clearly red nor clearly black leaves the mark to the
game: a cell on the board of record (`set_expected`) keeps its mark, a newly
occupied cell gets the mark of whoever is due to move (as
core.reconcile.fill_marks). A staging square counts only a black cube as
staged (Roberto's to pick); `square_state` reads any cube on it. The board
pose (`t_cam_board`) is the one given at construction, moved only to follow
a small nudge (BoardFollow, below). Two top views of the board are built from
it (cell_read's homography, 1 mm per pixel): the paper plane (z = 0), where an
X lies, and the
cube-top plane (z = CUBE), where a cube's top face lands on its own cell.
Every frame is compared, region by region, with the same views of the empty
board image given at construction (`baseline_bgr`). Only the nine cell boxes
(inner 70 % of a cell, off the grid lines) and the first `staging_squares`
staging squares (1 to 6, in board_frame.STAGING order) are inspected.

Per cell (see `BoardVision.features` and `classify`):

* change: grey or saturation differs from the baseline; `solid` is the change
  left after an opening with a 13 mm kernel (blobs, not X strokes);
* O: solid at the cube-top plane AND at the paper plane AND, when the camera
  is oblique enough, on the paper just beyond the cell where the top of a
  40 mm cube shows (`rise`). A flat token passes the first two only partly
  and never the third;
* a flat change (`fill` and edges without the cube rule) is NOT a piece: a
  smudge, a shadow or a sheet of paper; it reads EMPTY;
* EMPTY: otherwise.

A cube smears over the paper of the cell behind it (seen from the camera).
That shadow is computed from the geometry and masked out of the other cells'
paper views; a cell mostly hidden by it keeps its previous mark. From a
camera about 45 degrees down a cube hides most of the cell behind it, so an X
there is read from the far part of its cell only.

A staging square holds a cube when its paper box is solid AND so is the
cube's camera-facing side face in the cube-top view. A cube on a nearer square
smears over the paper box only, one on a farther square over neither.

Debounce: a cell's mark changes only after `debounce` consecutive frames of
the same new raw class. A frame where SWEEP_CELLS or more cells changed raw
class since the previous frame, or disagree with their marks (other than all
going empty, as when the board is cleared), is a hand or the arm sweeping
over the board: it is counted as occluded and moves no counter.

Board moved (BoardWatch): the four board cards are compared every frame with
where the start-up pose projects them. Two or more displaced past MOVED_PX
for MOVED_S is a moved board (`board_moved`): nothing is counted and the
runner starts no placement until the cards are back. Too few cards in view
(a hand, the arm, a cube on a corner) decides nothing.

Following a nudge (BoardFollow, FOLLOW_*; off with
`follow=False`, the runner's --no-follow-board): from the first frame the
cards are off (`board_shifting`) nothing is counted. When the pose fitted
from all four cards stays within the caps and still for FOLLOW_SETTLE_S, with
the arm idle (set_follow_ok) and every cell reading at that pose as before,
and the runner has moved the arm's targets (follow_check), the board pose,
the cube geometry and the references follow it (`reanchor`; `reanchored` in
that frame). The references are carried along the paper's image homography
between the two poses: the board is flat, so the empty board as the camera
now sees it, the grid and crosses in place. Anything else reads moved, as
before.

The thresholds are named constants below. They are checked on synthetic
frames only (tests/test_vision_state.py: a pinhole camera, drawn X strokes and
rendered red and black cubes). Real-lab tuning (light, shadows, the cube
colours, the D435's noise and auto exposure) is still to do.
"""

from __future__ import annotations

import math
import sys
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "ros2_ws/src/hri_tictactoe"):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

from hri_tictactoe import board_find, cell_read  # noqa: E402
from hri_tictactoe import piece_markers as pm  # noqa: E402

from core import board_diff, board_frame, rigid  # noqa: E402

Anomaly = board_diff.Anomaly
HriEvent = board_diff.HriEvent
diff_board = board_diff.diff_board

EMPTY, X, O = "", "X", "O"  # noqa: E741 (the marks, as core.game)
UNSURE = "?"  # square_state: something on the square, colour neither red nor black
OCCUPIED = "#"  # internal: a cube, mark not yet given (see BoardVision._mark)

Mat = np.ndarray

# --- regions (m) ---------------------------------------------------------
ROI = 0.7 * board_frame.PITCH  # side of the box inspected inside each cell
STAGE_ROI = 0.030  # side of the box inspected on a staging square
STAGE_SQUARE = 0.046  # printed staging square, for the debug outline
RISE_BOX = 0.020  # box on the paper where a cube's top shows beyond its cell
# The rise test needs the top's image clear of a cube-sized flat token.
RISE_MIN_LEAN = board_frame.CUBE / 2 + RISE_BOX / 2
FRONT_MARGIN = 0.003  # m between a cube's near edge and its front-face box
SHADOW_MARGIN = 0.004  # m grown around a cube's shadow: placement jitter
COLOUR_BOX = 0.024  # box read for a cube's colour, on its 40 mm top (8 mm off-centre still inside)
# Where a box sees a board card's black square, a black cube's top changes
# nothing (card ~48 grey, cube top 20-35, GREY_DIFF 50): lab 2026-12-11, a
# black cube on cell 2 leans its top over card 1 at the 46 deg view (top box
# 0.59, rise 0.53 on the real board_ref.png) and read empty. Those pixels are
# left out of the top and rise shares, grown by CARD_MARGIN for pose error.
CARD_MARGIN = 0.002
CARD_MIN_SEEN = 0.25  # a rise box seen less than this off the cards: no rise box

# --- colour: red X (the person), black O (Roberto) -------------------------
# OpenCV HSV (hue 0-179), per pixel; to be checked on the Thu 3 Dec lab frames.
RED_HUE_MAX = 10  # red: hue <= RED_HUE_MAX ...
RED_HUE_WRAP = 170  # ... or >= RED_HUE_WRAP (red wraps around 180)
RED_SAT_MIN = 120
BLACK_VALUE_MAX = 70

# --- change per pixel ----------------------------------------------------
# Raised from 35 / 60 after the 2026-11-18 --no-arm run: light flicker on the
# white A3 paper read cells 7 and 8 as occupied. A black cube on the paper
# differs by 100+ grey levels, so 50 keeps every cube and drops the flicker;
# the cubes are black, so saturation only needs to catch a strong change.
GREY_DIFF = 50  # grey levels (after exposure matching) that count as change
SAT_DIFF = 90  # HSV saturation change that counts
# The casino sheet's green baize (board_find profile `felt`): a pixel of
# green hue and real saturation is felt in any light. Where the empty board
# showed felt and the frame does not, something stands on it: a red cube
# (grey close to the felt's) and a black one (as dark as dimmed felt) both
# change it, light drift does not. Felt never votes black in cube_colour.
FELT_HUE = (35, 95)  # OpenCV hue (0-180): green, the felt is about 76
FELT_SAT_MIN = 50  # the felt about 190 in every light, its blurred edges lower; a dim black cube's top under 40
FELT_VAL_MIN = 15  # darker than this the hue is noise
# The cube rule (classify O) reads only this opened change, so a cell is
# occupied only with a solid footprint at both heights: the printed touch-off
# crosses (0.9 mm lines, 12 mm across) and grid lines never pass it, even
# against a reference without them or 2 mm off (tests: the printed crosses).
SOLID_KERNEL = 13  # px (mm): opening that removes X strokes, keeps blobs
CANNY = (50, 150)

# --- classes (shares of a box) -------------------------------------------
O_TOP_SOLID = 0.65  # solid change at cube-top height (top face ~0.9)
O_BASE_SOLID = 0.50  # solid change on the paper (the cube hides it)
O_RISE = 0.50  # change where the cube's top shows on the paper
# A cell whose camera ray gives no rise box (the cube's top would not show
# beyond it) needs more change at cube-top height: a flat shadow (the arm's,
# at home, over cell 6) fills the paper box and much of the top box too.
O_TOP_SOLID_NO_RISE = 0.80
# Frames darker than this mean grey (or nearly flat) are the D435 still
# auto-exposing: not read, and not taken as a reference.
DARK_MEAN = 25.0
FLAT_STD = 3.0
WARM_FRAMES = 5  # valid frames in a row before the start-up reference
X_FILL = 0.06  # changed share of the paper box: something is there
X_EDGE = 0.02  # new edge-pixel share: strokes, not a smooth shadow
HIDDEN = 0.20  # visible share of a cell box below which it keeps its mark
STAGE_SOLID = 0.60  # staging: solid change on the paper and of the front face
# A cube put down off-centre (15 mm or more: over a cell line) reads as no
# move at all (rendered frames, 2026-12-08): the cells it straddles show part
# of the change. A cell that reads empty but has STRAY_SOLID more solid change
# than at the last committed move is a "stray" cube, for the runner to ask the
# person to push it into a cell. Against the last move, so the spill of a
# slightly off-centre cube already on the board never counts.
STRAY_SOLID = 0.30
# The automatic empty-board reference (New Game waiting for a clear board)
# only from a board that has stood still REF_STILL_S: no cell box with more
# than STILL_SHARE of its pixels changed from one frame to the next (lab
# 2026-12-09: taken while a hand lifted the last red cube off cell 7, the
# hand went into the reference and its absence then read as an X).
REF_STILL_S = 1.5
STILL_SHARE = 0.02
STILL_FRESH_S = 1.0  # the last observed frame may be this old (and frames this far apart)
# The baseline follows a cell's change with STRAY_TAU_S while it is below
# STRAY_SOLID, so light creeping over a long turn is absorbed (0.01 a second
# stays ~0.1 behind) and a cube put down is not; a stray stays one until it
# falls below half of STRAY_SOLID.
STRAY_TAU_S = 10.0

# --- debounce ------------------------------------------------------------
SWEEP_CELLS = 4  # cells changing at once: a hand or the arm, not a move
# A piece on record reading empty needs GONE_FRAMES in a row, not `debounce`
# (lab 2026-12-05, casino felt: a black cube on the dark green at the oblique
# view flickered empty for a few frames on light drift, and Roberto said his
# cube was stolen). ~1.6 s at 5 Hz; with the runner's MISSING_HOLD_S a real
# theft is still called within ~4 s. New pieces keep the short debounce.
GONE_FRAMES = 8
# Lab 2026-12-05 again (52°, 37 mm parallax, horizontal banding): cubes still
# dropped out because a frame that missed the cube rule (top box half off the
# leaning cube top) counted as empty although the cell plainly differed from
# the empty board. A piece on record is kept while its cell's change share
# (`fill`) is at least KEEP_FILL; only a cell that looks like the empty board
# counts toward GONE_FRAMES. Staging squares keep the short debounce: a cube
# taken from one must read gone before his next pick.
KEEP_FILL = X_FILL
# ...but not forever: a residue (a shadow, banding) over a cube really taken
# would hide the theft. After KEEP_MAX_FRAMES kept frames in a row (~5 s at
# 5 Hz) the cell counts as read again, and GONE_FRAMES decides.
KEEP_MAX_FRAMES = 25


def debounce_need(raw: object, mark: object, known: str, debounce: int) -> int:
    """Frames in a row `raw` must hold to become the cell's mark: GONE_FRAMES
    when an occupied cell with a piece on record (`known`) reads empty."""
    return max(debounce, GONE_FRAMES) if raw == EMPTY and mark == OCCUPIED and known in (X, O) else debounce

# --- board moved (BoardWatch) ----------------------------------------------
# A board card counts as displaced when its corners lie more than MOVED_PX
# (mean, 1280x720) from where the start-up pose projects them. Image pixels,
# not a re-fitted pose: two cards are enough (find_board needs three), and no
# pose is solved per frame. The start-up fit is within 3 px (max_reproj_px)
# and markers_agree calls 4 px agreeing; at the lab's ~0.7 m (fx ~ 918 px)
# 8 px is about 6 mm across the view (more along the oblique depth), inside
# the 10 mm a 40 mm cube has in a 60 mm cell and far above corner jitter.
MOVED_PX = 8.0
MOVED_MARKERS = 2  # displaced (or agreeing) cards needed for any decision
MOVED_S = 1.0  # s a decision must hold before it flips (5 frames at 5 Hz)

# --- following a nudged board (BoardFollow) ------------------
# A board slid a little on the table is followed: the camera's board pose
# (cells, staging squares, the reference) moves with it, and the runner moves
# the arm's cell and staging targets by the same shift (follow_check). Only
# when ALL hold, else the board reads moved as before: the four board cards
# 0-3 in view and fitted; in its own plane within FOLLOW_MAX_M and
# FOLLOW_MAX_YAW_DEG of the last accepted pose AND of the start-up pose (so
# repeated nudges cannot walk it away); tilted less than FOLLOW_MAX_TILT_DEG
# and raised or lowered less than FOLLOW_MAX_DZ_M from both; every pose for
# FOLLOW_SETTLE_S within FOLLOW_JITTER_M and FOLLOW_JITTER_DEG of the first;
# the runner saying the arm is idle at home and the guard clear
# (set_follow_ok) that whole time; and every cell reading, against the new
# pose, as it did before or as the board of record, plus at most one cube of
# a sure colour put down meanwhile (no hand, the cubes went with the board).
FOLLOW_MAX_M = 0.060  # in-plane shift (centre of the board), followed without asking
# Opt-in (the runner's --follow-board-far): up to FOLLOW_FAR_M. A bumped camera
# looks exactly like a nudged board, so the far follow is only for a camera
# that cannot be knocked (judged 2026-12-05); the arm checks reach either way.
FOLLOW_FAR_M = 0.100
FOLLOW_MAX_YAW_DEG = 3.0  # turn about the board normal
FOLLOW_MAX_TILT_DEG = 2.0  # between the board normals: a board on a table stays flat
FOLLOW_MAX_DZ_M = 0.005  # along the board normal: not lifted onto something
FOLLOW_JITTER_M = 0.002  # settled: every pose this close to the window's first
FOLLOW_JITTER_DEG = 0.3
FOLLOW_SETTLE_S = 1.5  # s the settled pose must hold, all the rest clear
# The pose taken is the window's average (average_pose). Refused when the
# poses in the window put the farthest board point (a staging square, ~0.26 m
# from the centre) more than this far (RMS) from their mean: the staging
# squares leave the open fingers ~2 mm, and the averaged pose's own error is
# smaller again by about the square root of the frames.
FOLLOW_MAX_SPREAD_M = 0.001
START_POSE_FRAMES = 10  # settled frames averaged for the start-up pose
# While a follow window is open the "moved" verdict waits, at most this much
# longer than MOVED_S (a board still sliding then reads moved).
FOLLOW_HOLD_S = 2.0


@dataclass(frozen=True)
class Reanchor:
    """A followed nudge (board_frame.shift, in the board's own frame)."""

    step: board_frame.Shift  # from the last accepted pose
    total: board_frame.Shift  # from the start-up pose: what the arm adds to lab.json


@dataclass(frozen=True)
class CellObs:
    mark: str  # EMPTY | X | O  (debounced)
    confidence: float  # 0..1
    raw: str  # this frame's undebounced class


@dataclass(frozen=True)
class VisionFrame:
    board: list[str]  # 9 debounced marks, index 0..8 as core.game
    cells: list[CellObs]  # 9
    staged: list[bool]  # one per configured staging square
    stable: bool  # True when all 9 cells have agreed for `debounce` frames
    t: float  # time.monotonic() of the frame
    # A hand or arm sweeping over the cells (SWEEP_CELLS changing at once): the
    # runner's spatial guard does not start a motion while it is seen.
    occluded: bool = False
    valid: bool = True  # False: a dark or flat frame, nothing read
    # The board cards are off their start-up place (BoardWatch): the cells
    # read against a stale pose and the runner starts no placement.
    board_moved: bool = False
    # Following on: the cards are off the current pose in this frame (before
    # BoardWatch's debounce): nothing is counted and the runner starts nothing.
    board_shifting: bool = False
    # The board was followed in this frame (BoardFollow): the shift, for the
    # runner to move the arm's targets (it already agreed: follow_check).
    reanchored: Reanchor | None = None
    # Cells reading empty with a part of a cube's change (STRAY_SOLID against a
    # baseline that absorbs slow light drift, STRAY_TAU_S), the two most covered
    # first: a cube put down over a cell line. Empty when occluded, held or invalid.
    stray: tuple[int, ...] = ()


@dataclass(frozen=True)
class Features:
    fill: float  # changed share of the visible paper box
    solid: float  # solid share of the visible paper box
    edges: float  # new edge-pixel share in the paper box
    top_solid: float  # solid share of the cube-top box
    rise: float | None  # changed share where a cube's top would show; None: n/a
    visible: float  # share of the paper box not in another cube's shadow
    colour: str = ""  # the cube-top colour box: X red, O black, "" neither (cube_colour)


def frame_ok(frame: Mat | None, size: tuple[int, int] | None = None) -> bool:
    """A usable camera frame: there, not black, not flat (the D435's first
    frames while it auto-exposes are both), and `size` (w, h) when given. A
    frame of another size is invalid, not a board change: the browser's
    Social mirror can switch the D435 to 640x480 under OpenCV (2026-11-24),
    and those frames warped with the 1280x720 intrinsics read as a hand."""
    if frame is None or getattr(frame, "ndim", 0) not in (2, 3) or frame.size == 0:
        return False
    if size is not None and (frame.shape[1], frame.shape[0]) != tuple(size):
        return False
    g = frame if frame.ndim == 2 else cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    return float(g.mean()) >= DARK_MEAN and float(g.std()) >= FLAT_STD


def wait_valid_frames(
    grab: Callable[[], Mat | None],
    n: int = WARM_FRAMES,
    timeout: float = 10.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
    size: tuple[int, int] | None = None,
) -> Mat | None:
    """The n-th new valid frame in a row from `grab` (a camera thread's
    latest()), or None after `timeout` s. A bad frame starts the count again."""
    end = clock() + timeout
    good, last = 0, None
    while clock() < end:
        f = grab()
        if f is not None and f is not last:
            last = f
            good = good + 1 if frame_ok(f, size) else 0
            if good >= n:
                return f
        sleep(0.03)
    return None


def _clip01(v: float) -> float:
    return float(min(1.0, max(0.0, v)))


def _margin(v: float, thr: float) -> float:
    """0 at the threshold, 1 at twice its distance from the far end."""
    return _clip01((v - thr) / max(1e-6, 1.0 - thr))


def classify(f: Features) -> tuple[str, float]:
    """A cell's raw class and confidence from its features."""
    rise_ok = f.rise is None or f.rise >= O_RISE
    top_min = O_TOP_SOLID_NO_RISE if f.rise is None else O_TOP_SOLID
    if f.top_solid >= top_min and f.solid >= O_BASE_SOLID and rise_ok:
        m = min(_margin(f.top_solid, O_TOP_SOLID), _margin(f.solid, O_BASE_SOLID))
        if f.rise is not None:
            m = min(m, _margin(f.rise, O_RISE))
        return O, 0.5 + 0.5 * m
    if f.fill >= X_FILL and f.edges >= X_EDGE:
        m = min(_clip01(f.fill / X_FILL - 1), _clip01(f.edges / X_EDGE - 1))
        # Close to an O: less sure.
        near_o = max(f.top_solid / O_TOP_SOLID, f.solid / O_BASE_SOLID)
        return X, 0.5 + 0.5 * m * _clip01(1.5 - near_o)
    m = min(_clip01(1 - f.fill / X_FILL), _clip01(1 - f.top_solid / O_TOP_SOLID))
    return EMPTY, 0.5 + 0.5 * m


@dataclass
class _Debounce:
    mark: object
    debounce: int
    pending: object = None
    count: int = 0
    agree: int = 0  # consecutive frames raw == mark

    def step(self, raw: object, need: int | None = None) -> None:
        """`need`: frames in a row this time (default `debounce`)."""
        if raw == self.mark:
            self.pending, self.count = None, 0
            self.agree += 1
            return
        self.agree = 0
        if raw == self.pending:
            self.count += 1
        else:
            self.pending, self.count = raw, 1
        if self.count >= (need or self.debounce):
            self.mark, self.pending, self.count = raw, None, 0
            self.agree = self.debounce


def _box(x: float, y: float, side: float) -> tuple[slice, slice]:
    return cell_read.box(x, y, side)


def _camera_centre(t_cam_board: Mat) -> Mat:
    return -t_cam_board[:3, :3].T @ t_cam_board[:3, 3]


def _front(t_cam_board: Mat, x: float, y: float) -> tuple[slice, slice]:
    """Box, in the cube-top view, on the camera-facing side face of a cube at
    (x, y): there the cube stands against paper in the baseline, wherever the
    paper behind the top face is (dark mat beyond the sheet, for the staging
    squares). The top face itself when the camera is too steep for a face."""
    cam = _camera_centre(t_cam_board)
    lx, ly = cam[0] - x, cam[1] - y
    d = float(np.hypot(lx, ly))
    lean = board_frame.CUBE * d / max(1e-6, float(cam[2]) - board_frame.CUBE)
    if d < 1e-6 or lean < RISE_BOX + 2 * FRONT_MARGIN:
        return _box(x, y, STAGE_ROI)
    # Right in front of the cube: clear of the top of a cube on the next
    # square toward the camera (65 mm apart).
    off = board_frame.CUBE / 2 + FRONT_MARGIN + RISE_BOX / 2
    return _box(x + lx / d * off, y + ly / d * off, RISE_BOX)


def _shadow(t_cam_board: Mat, x: float, y: float) -> Mat:
    """Top-view mask of the paper a cube at board (x, y) hides from the camera."""
    cam = _camera_centre(t_cam_board)
    s = board_frame.CUBE / 2
    pts = []
    for z in (0.0, board_frame.CUBE):
        for dx, dy in ((-s, -s), (s, -s), (s, s), (-s, s)):
            p = np.array([x + dx, y + dy, z])
            p0 = cam + (p - cam) * (cam[2] / (cam[2] - z))
            pts.append(cell_read.to_px(float(p0[0]), float(p0[1])))
    m = np.zeros((cell_read.SIZE[1], cell_read.SIZE[0]), np.uint8)
    hull = cv2.convexHull(np.round(np.array(pts)).astype(np.int32))
    cv2.fillConvexPoly(m, hull, 255)
    k = 2 * round(SHADOW_MARGIN / cell_read.MM) + 1
    return cv2.dilate(m, np.ones((k, k), np.uint8)) > 0


def _cards(t_cam_board: Mat, z: float) -> Mat:
    """Mask, in the top view at height z, of the pixels whose camera ray meets
    a board card's black square on the paper (CARD_MARGIN grown)."""
    cam = _camera_centre(t_cam_board)
    f = (float(cam[2]) - z) / float(cam[2])  # paper point -> where its ray crosses z
    size = board_find.board_profile().marker_size
    h = size / 2 + CARD_MARGIN
    m = np.zeros((cell_read.SIZE[1], cell_read.SIZE[0]), np.uint8)
    for c in board_find.marker_centres(board_find.BoardConfig(marker_size=size)).values():
        pts = []
        for dx, dy in ((-h, -h), (h, -h), (h, h), (-h, h)):
            q = cam[:2] + (np.array([c[0] + dx, c[1] + dy]) - cam[:2]) * f
            pts.append(cell_read.to_px(float(q[0]), float(q[1])))
        cv2.fillConvexPoly(m, np.round(np.array(pts)).astype(np.int32), 255)
    return m > 0


class _Views:
    """Grey, saturation, felt and edges of one image in both top views."""

    def __init__(self, img: Mat, h0: Mat, hz: Mat, ref: _Views | None = None):
        self.topz = cell_read.warp(img, hz)  # colour at cube-top height
        self.grey0, self.sat0, self.felt0 = self._planes(cell_read.warp(img, h0), ref, 0)
        self.greyz, self.satz, self.feltz = self._planes(self.topz, ref, 1)
        self.edges0 = cv2.Canny(self.grey0, *CANNY) > 0

    @staticmethod
    def _planes(top: Mat, ref: _Views | None, which: int) -> tuple[Mat, Mat, Mat]:
        g = cell_read.grey(top)
        if ref is not None:
            exp = ref.grey0 if which == 0 else ref.greyz
            g = cell_read.matched(g, exp, exp > 0)
        hsv = cv2.cvtColor(cv2.GaussianBlur(top, (5, 5), 0), cv2.COLOR_BGR2HSV)
        return g, hsv[:, :, 1], felt_mask(hsv)


def felt_mask(hsv: Mat) -> Mat:
    """Pixels of the casino sheet's green felt (FELT_*), from HSV."""
    hue, sat, val = hsv[..., 0], hsv[..., 1], hsv[..., 2]
    return (hue >= FELT_HUE[0]) & (hue <= FELT_HUE[1]) & (sat >= FELT_SAT_MIN) & (val >= FELT_VAL_MIN)


class _Geometry:
    """What BoardVision reads through the board pose `t` (t_cam_board): the
    two top-view homographies, the rise boxes, the cube shadows and the
    staging squares' front-face boxes. Built again for a followed board."""

    def __init__(
        self,
        k: Mat,
        dist: Mat,
        t: Mat,
        rois: Sequence[tuple[slice, slice]],
        staging_squares: int,
    ) -> None:
        self.t = np.asarray(t, float).copy()
        self.h0 = cell_read.homography(k, dist, self.t, 0.0)
        self.hz = cell_read.homography(k, dist, self.t, board_frame.CUBE)
        # The board cards' black squares (CARD_MARGIN) in both top views.
        self.card0 = _cards(self.t, 0.0)
        self.cardz = _cards(self.t, board_frame.CUBE)
        self.rise: list[tuple[slice, slice] | None] = []
        for i in range(9):
            lx, ly = cell_read.lean(self.t, i)
            cx, cy, _ = board_frame.cell_in_board(i)
            ok = np.isfinite(lx) and np.hypot(lx, ly) >= RISE_MIN_LEAN
            rb = _box(cx - lx, cy - ly, RISE_BOX) if ok else None
            if rb is not None and 1.0 - float(self.card0[rb].mean()) < CARD_MIN_SEEN:
                rb = None  # nearly all on a card: the stricter top rule instead
            self.rise.append(rb)
        # shadow[i][j]: cell j's paper box pixels hidden by a cube in cell i.
        self.shadow: list[list[Mat]] = []
        for i in range(9):
            m = _shadow(self.t, *board_frame.cell_in_board(i)[:2])
            self.shadow.append([m[rois[j]] for j in range(9)])
        self.stage_rois = [
            (
                _box(*board_frame.STAGING[s], STAGE_ROI),
                _front(self.t, *board_frame.STAGING[s]),
            )
            for s in range(staging_squares)
        ]


def _change(g: Mat, s: Mat, gb: Mat, sb: Mat, felt: Mat | None = None, felt_b: Mat | None = None) -> Mat:
    ch = (cv2.absdiff(g, gb) > GREY_DIFF) | (cv2.absdiff(s, sb) > SAT_DIFF)
    if felt is not None and felt_b is not None:
        ch |= felt_b & ~felt  # the felt of the empty board is covered (FELT_*)
    ch &= gb > 0  # outside the camera image in the baseline
    return cv2.morphologyEx(ch.astype(np.uint8), cv2.MORPH_OPEN, np.ones((3, 3)))


def _solid(ch: Mat) -> Mat:
    return cv2.morphologyEx(ch, cv2.MORPH_OPEN, np.ones((SOLID_KERNEL,) * 2))


def _share(mask: Mat, keep: Mat | None = None) -> float:
    if keep is None:
        return float(mask.mean()) if mask.size else 0.0
    return float(mask[keep].mean()) if keep.any() else 0.0


def cube_colour(top_bgr: Mat, felt: bool = False) -> str:
    """A cube's mark by the colour of its top face: X red, O black, "" unsure.
    A vote per pixel, not a median hue (red wraps: hues 178 and 2 have a
    median of 90): over half the pixels black, or over half red. `felt` (the
    casino sheet): green felt pixels never vote black, however dark."""
    px = np.asarray(top_bgr, np.uint8).reshape(-1, 1, 3)
    if not len(px):
        return EMPTY
    hsv = cv2.cvtColor(px, cv2.COLOR_BGR2HSV).reshape(-1, 3).astype(int)
    hue, sat, val = hsv[:, 0], hsv[:, 1], hsv[:, 2]
    black = val <= BLACK_VALUE_MAX
    if felt:
        black &= ~felt_mask(hsv)
    red = ~black & (sat >= RED_SAT_MIN) & ((hue <= RED_HUE_MAX) | (hue >= RED_HUE_WRAP))
    if black.mean() > 0.5:
        return O
    if red.mean() > 0.5:
        return X
    return EMPTY


def _square_class(solid: float, colour: str, piece: pm.Piece | None) -> str:
    """A staging square's raw square_state: a marked piece by its marker,
    else a solid cube by its top colour (UNSURE when neither red nor black)."""
    if piece is not None:
        return piece.mark or UNSURE
    if solid >= STAGE_SOLID:
        return colour or UNSURE
    return EMPTY


class BoardWatch:
    """Whether the paper board still lies where the start-up pose put it.

    Moved: MOVED_MARKERS or more board cards displaced past `tol_px`. In place:
    as many cards within it and none displaced. Anything else (a hand or the
    arm over the cards, cubes on the corner cells) decides nothing and does
    not break a streak. A decision flips `moved` once the opposite one has
    held for `debounce_s`. Never re-anchors: it only says the board moved.
    """

    def __init__(
        self,
        k: Mat,
        dist: Mat,
        t_cam_board: Mat,
        tol_px: float = MOVED_PX,
        min_markers: int = MOVED_MARKERS,
        debounce_s: float = MOVED_S,
    ) -> None:
        self.k, self.dist = np.asarray(k, float), np.asarray(dist, float)
        self.t_cam_board = np.asarray(t_cam_board, float)
        self.tol_px, self.min_markers, self.debounce_s = tol_px, min_markers, debounce_s
        self.moved = False
        self.last: tuple[int, int] = (0, 0)  # (in place, displaced) last check
        self.errs: dict[int, float] = {}
        self._since: float | None = None  # first check of an opposite streak

    def decide(self, errs: dict[int, float]) -> bool | None:
        """True moved, False in place, None no decision."""
        bad = sum(e > self.tol_px for e in errs.values())
        good = len(errs) - bad
        self.last = (good, bad)
        self.errs = dict(errs)  # per card, for the runner's stillness check
        if bad >= self.min_markers:
            return True
        if good >= self.min_markers and bad == 0:
            return False
        return None

    def update(self, errs: dict[int, float], t: float, hold: bool = False) -> bool:
        """Per-card errors (px, board_find.marker_errors) at time `t`. `hold`
        (a follow window is open): "moved" waits, at most FOLLOW_HOLD_S longer."""
        d = self.decide(errs)
        if d is None:
            return self.moved
        if d == self.moved:
            self._since = None
            return self.moved
        if self._since is None:
            self._since = t
        wait = self.debounce_s + (FOLLOW_HOLD_S if hold and d else 0.0)
        if t - self._since >= wait:
            self.moved, self._since = d, None
        return self.moved

    def check(self, found: tuple, t: float) -> bool:
        """`found`: (corners, ids) from detectMarkers on this frame."""
        corners, ids = found
        return self.update(
            board_find.marker_errors(corners, ids, self.k, self.dist, self.t_cam_board), t
        )


def _shift(a: Mat, b: Mat) -> board_frame.Shift:
    """board_frame.shift from pose `a` to pose `b` (t_cam_board), in floats."""
    return board_frame.shift(np.asarray(a, float).tolist(), np.asarray(b, float).tolist())


def _dz(a: Mat, b: Mat) -> float:
    """How far pose `b` lies along pose `a`'s board normal (m)."""
    return float((np.linalg.inv(np.asarray(a, float)) @ np.asarray(b, float))[2, 3])


# Board points (x, y) whose position the arm needs: the cells and squares.
_FAR_POINTS = np.array(
    [(*board_frame.cell_in_board(i)[:2], 0.0, 1.0) for i in range(9)]
    + [(x, y, 0.0, 1.0) for x, y in board_frame.STAGING]
)


def average_pose(poses: Sequence[Mat]) -> Mat:
    """The mean of rigid poses (t_cam_board): translations averaged, the
    rotation as the mean of the rotation vectors relative to the first pose
    (the poses lie within a fraction of a degree of each other)."""
    ps = [np.asarray(p, float) for p in poses]
    r0 = ps[0][:3, :3]
    w = np.mean([cv2.Rodrigues(r0.T @ p[:3, :3])[0].ravel() for p in ps], axis=0)
    out = np.eye(4)
    out[:3, :3] = r0 @ cv2.Rodrigues(w)[0]
    out[:3, 3] = np.mean([p[:3, 3] for p in ps], axis=0)
    return out


def pose_spread(poses: Sequence[Mat]) -> float:
    """How far (m, RMS about their mean) the poses put the cell or staging
    square that moves most between them, in the first pose's board plane."""
    ref = np.linalg.inv(np.asarray(poses[0], float))
    pts = np.array([(ref @ np.asarray(p, float) @ _FAR_POINTS.T)[:2].T for p in poses])  # (n, k, 2)
    dev = pts - pts.mean(axis=0)
    return float(np.sqrt((dev**2).sum(axis=2).mean(axis=0)).max())


def settled_board_pose(
    latest: Callable[[], Mat | None],
    k: Mat,
    dist: Mat,
    n: int = START_POSE_FRAMES,
    timeout: float = 5.0,
    clock: Callable[[], float] = time.monotonic,
    sleep: Callable[[float], None] = time.sleep,
) -> tuple[Mat, float, int] | None:
    """The board pose averaged over `n` new frames from `latest` (a camera
    thread's, after its colour has settled) that each fit the board (three
    cards or more, board_find), with its spread (pose_spread) and the frames
    used; None if `n` fits did not come within `timeout` s."""
    det = board_find.detector()
    end, last, poses = clock() + timeout, None, []
    while clock() < end and len(poses) < n:
        f = latest()
        if f is not None and f is not last:
            last = f
            corners, ids, _ = det.detectMarkers(f)
            fix = board_find.fit_board(corners, ids, k, dist)
            if fix is not None:
                poses.append(fix.t_cam_board)
        sleep(0.05)
    if len(poses) < n:
        return None
    return average_pose(poses), pose_spread(poses), len(poses)


def reference_pose(img: Mat, k: Mat, dist: Mat) -> Mat | None:
    """The board pose in a reference image (three cards or more, as at start-up), else None."""
    corners, ids, _ = board_find.detector().detectMarkers(img)
    fix = board_find.fit_board(corners, ids, k, dist)
    return None if fix is None else fix.t_cam_board


def carry_reference(img: Mat, k: Mat, dist: Mat, t_from: Mat, t_to: Mat) -> Mat:
    """`img` (the empty board seen at pose `t_from`) as the camera would see
    it at `t_to`, carried along the paper's image homography (the board is
    flat): a start-up board_ref.png taken before the sheet slid or the camera
    moved, so the staging squares (never re-taken live: their cubes wait on
    them) compare with the paper at its current place (lab 2026-12-09)."""
    h = np.linalg.inv(cell_read.homography(k, dist, t_to, 0.0)) @ cell_read.homography(k, dist, t_from, 0.0)
    size = (int(img.shape[1]), int(img.shape[0]))
    return cv2.warpPerspective(img, h, size, flags=cv2.INTER_LINEAR, borderValue=0)


ARM_NOT_IDLE = "the arm is not idle at home, or the guard holds"
NOT_FOUR = "not all four board cards in view"


class BoardFollow:
    """Whether a nudged board may be followed (FOLLOW_*): fed the pose fitted
    from all four cards on each frame where the cards are off, it gives the
    pose to take once it has held still for FOLLOW_SETTLE_S. `why` says why
    the board was last not followed ("" once followed, or with the cards in
    place)."""

    def __init__(self, t_start: Mat, t_ref: Mat | None = None, max_m: float = FOLLOW_MAX_M) -> None:
        self.max_m = max_m  # FOLLOW_MAX_M, or FOLLOW_FAR_M opted in
        self.t_start = np.asarray(t_start, float).copy()  # the board at lab.json
        # The last accepted pose (a restored offset: where it was last followed).
        self.t_ref = self.t_start.copy() if t_ref is None else np.asarray(t_ref, float).copy()
        self.why = ""
        self._t0: float | None = None
        self._first: Mat | None = None
        self._poses: list[Mat] = []  # the window's poses, averaged when taken

    @property
    def open(self) -> bool:
        """A settle window is running."""
        return self._t0 is not None

    def reset(self, why: str) -> None:
        self._t0, self._first, self.why = None, None, why
        self._poses = []

    def limits(self, pose: Mat) -> str:
        """Why `pose` is too far from the last accepted and the start-up pose
        ("" within every FOLLOW_MAX_*)."""
        for ref, name in ((self.t_ref, "the last place"), (self.t_start, "the start-up place")):
            sh, dz = _shift(ref, pose), _dz(ref, pose)
            yaw = rigid.yaw_error_deg(sh.dyaw)
            if sh.distance > self.max_m:
                return f"moved {sh.distance * 1000:.0f} mm from {name} (limit {self.max_m * 1000:.0f} mm)"
            if yaw > FOLLOW_MAX_YAW_DEG:
                return f"turned {yaw:.1f} deg from {name} (limit {FOLLOW_MAX_YAW_DEG:.1f})"
            if math.degrees(sh.tilt) > FOLLOW_MAX_TILT_DEG:
                return (
                    f"tilted {math.degrees(sh.tilt):.1f} deg from {name} "
                    f"(limit {FOLLOW_MAX_TILT_DEG:.1f}): not flat on the table"
                )
            if abs(dz) > FOLLOW_MAX_DZ_M:
                return f"raised {dz * 1000:+.0f} mm from {name} (limit {FOLLOW_MAX_DZ_M * 1000:.0f} mm)"
        return ""

    def settle(self, pose: Mat, t: float) -> Mat | None:
        """`pose` (within the limits, everything else clear) at time `t`: the
        average pose of the window (average_pose) once every pose since the
        window's first stayed within FOLLOW_JITTER_* of it for
        FOLLOW_SETTLE_S, else None. A window whose poses spread more than
        FOLLOW_MAX_SPREAD_M at the farthest square is refused, too noisy."""
        pose = np.asarray(pose, float)
        if self._first is not None:
            sh = _shift(self._first, pose)
            yaw = rigid.yaw_error_deg(sh.dyaw)
            if sh.distance > FOLLOW_JITTER_M or yaw > FOLLOW_JITTER_DEG:
                self._t0, self._first, self._poses = t, pose, [pose]
                self.why = f"the board is still settling ({sh.distance * 1000:.1f} mm, {yaw:.2f} deg in one frame)"
                return None
        if self._t0 is None:
            # `why` keeps the last refusal until this window ends either way.
            self._t0, self._first, self._poses = t, pose, [pose]
            return None
        self._poses.append(pose)
        if t - self._t0 < FOLLOW_SETTLE_S - 1e-9:
            return None
        spread = pose_spread(self._poses)
        if spread > FOLLOW_MAX_SPREAD_M:
            self.reset(
                f"the board pose is too noisy to follow ({spread * 1000:.1f} mm at the farthest "
                f"square, limit {FOLLOW_MAX_SPREAD_M * 1000:.1f} mm)"
            )
            return None
        taken = average_pose(self._poses)
        self.reset("")
        return taken


class BoardVision:
    def __init__(
        self,
        k: Mat,
        dist: Mat,
        t_cam_board: Mat,
        baseline_bgr: Mat,
        staging_squares: int = 1,
        debounce: int = 3,
        follow: bool = False,
        follow_check: Callable[[board_frame.Shift], str] | None = None,
        t_start: Mat | None = None,
        follow_max_m: float = FOLLOW_MAX_M,
    ) -> None:
        if not 1 <= staging_squares <= len(board_frame.STAGING):
            raise ValueError(f"staging_squares must be 1..{len(board_frame.STAGING)}")
        if debounce < 1:
            raise ValueError("debounce must be >= 1")
        if follow and follow_check is None:
            # Never a camera that follows the board without the arm's targets.
            raise ValueError("follow=True needs a follow_check (the arm's targets move first)")
        self.k = np.asarray(k, float)
        self.dist = np.asarray(dist, float)
        # The sheet's felt (HRI_BOARD=casino): read the change and the colour
        # against green felt as well (FELT_*); v2's paper path is unchanged.
        self._felt = board_find.board_profile().felt
        self.staging_squares = staging_squares
        self.debounce = debounce
        self._rois = [_box(*board_frame.cell_in_board(i)[:2], ROI) for i in range(9)]
        self._geo = _Geometry(self.k, self.dist, t_cam_board, self._rois, staging_squares)
        # Every frame must have the reference's size (1280x720 in the lab).
        self.frame_size = (int(baseline_bgr.shape[1]), int(baseline_bgr.shape[0]))
        # The reference images themselves, for a followed board (reanchor).
        self._base_img = baseline_bgr
        self._stage_img = baseline_bgr
        self._base = _Views(baseline_bgr, self._h0, self._hz)
        # The staging squares always compare with the start-up baseline: a
        # cube waiting on square 1 must not become background at a new game.
        self._stage_base = self._base
        self.reset_refused = ""  # why the last reset_reference said no
        self.reset_occupied: list[int] = []  # cells that looked occupied to it
        self._reset_cubes: dict[int, str] = {}  # its cube-shaped cells with a sure red or black top
        # Following a nudged board (FOLLOW_*): off by default, the strict
        # board (lab_start.py, the runner's --no-follow-board). Only while the
        # runner says the arm is idle at home and the guard clear
        # (set_follow_ok, every frame), and only if `follow_check` (the runner
        # moving the arm's targets by the shift from the start-up pose)
        # returns "".
        self.follow_on = follow
        # `t_start`: the board's pose at its lab.json place when the camera
        # starts where it was last followed (a restored offset); the caps and
        # board_shift count from it. Default: `t_cam_board` itself.
        self.follow = BoardFollow(t_cam_board if t_start is None else t_start, t_cam_board, follow_max_m)
        self.follow_check = follow_check
        self._follow_ok = False
        self._colour_rois = [_box(*board_frame.cell_in_board(i)[:2], COLOUR_BOX) for i in range(9)]
        self._stage_colour_rois = [_box(*board_frame.STAGING[s], COLOUR_BOX) for s in range(staging_squares)]
        self._cells = [_Debounce(EMPTY, debounce) for _ in range(9)]
        self._staged = [_Debounce(False, debounce) for _ in range(staging_squares)]
        # Per staging square, any cube on it (square_state): O black, X red,
        # UNSURE another colour, EMPTY none. Where Roberto may put a cube down.
        self._squares = [_Debounce(EMPTY, debounce) for _ in range(staging_squares)]
        self._prev_raw: list[str] | None = None
        self._last: VisionFrame | None = None
        self._spill: list[float] | None = None  # per-cell solid at the last committed move (STRAY_SOLID)
        self._still_prev: _Views | None = None  # the last frame's views (REF_STILL_S)
        self._still_since: float | None = None  # since when the cells have not changed frame to frame
        self._still_last: float | None = None  # the last observed frame's time (the stillness clock)
        self._spill_board: list[str] | None = None  # the board that baseline was taken for
        self._stray_on: set[int] = set()  # cells read as part of a cube (STRAY_SOLID)
        self._stray_t: float | None = None  # the last frame the baseline followed
        self._known: list[str] = [EMPTY] * 9
        self._kept = [0] * 9  # frames in a row a recorded cube was kept by KEEP_FILL
        self._mover: str = X
        # Per cell, the mark its piece's ArUco marker says (piece_markers),
        # debounced over the frames where a marker is read and kept while the
        # cell stays occupied: a marker missed in one frame changes nothing.
        self._tags = [_Debounce(None, debounce) for _ in range(9)]
        # Per cell, the colour of its cube's top (cube_colour), debounced the
        # same way; a frame with an unsure colour changes nothing.
        self._colours = [_Debounce(None, debounce) for _ in range(9)]
        self.pieces: list[pm.Piece] = []  # this frame's piece markers
        self._det = board_find.detector()
        self.watch = BoardWatch(self.k, self.dist, self.t_cam_board)

    # The pose-dependent parts (_Geometry), under their old names.
    @property
    def t_cam_board(self) -> Mat:
        return self._geo.t

    @property
    def _h0(self) -> Mat:
        return self._geo.h0

    @property
    def _hz(self) -> Mat:
        return self._geo.hz

    def _cards_off(self) -> bool:
        """Following on, the last frame saw the board cards off the pose."""
        return self.follow_on and self.watch.last[1] >= self.watch.min_markers

    def set_follow_ok(self, ok: bool) -> None:
        """The runner, every frame: the arm idle at home (no job, settle,
        fault or halt) and the guard clear. A nudge is followed only after
        FOLLOW_SETTLE_S of frames with this True."""
        self._follow_ok = bool(ok)

    @property
    def follow_why(self) -> str:
        """Why a moved board is not followed ("" when nothing stands in the way)."""
        return self.follow.why

    def board_shift(self) -> board_frame.Shift:
        """Where the board lies now against its start-up pose, its own frame."""
        return _shift(self.follow.t_start, self.t_cam_board)

    def board_poses(self) -> tuple[Mat, Mat]:
        """(the board's pose at its lab.json place, the pose read from now)."""
        return self.follow.t_start.copy(), self.t_cam_board.copy()

    def set_expected(self, known: Sequence[str], mover: str) -> None:
        """The board of record and whose move it is: the marks given to the
        cubes whose colour the camera cannot tell (no marker either)."""
        if len(known) != 9 or mover not in (X, O):
            raise ValueError("known needs 9 cells and mover X or O")
        self._known = [str(m) for m in known]
        self._mover = mover

    def _mark(self, j: int, occupied: object) -> str:
        if occupied != OCCUPIED:
            return EMPTY
        tag = self._tags[j].mark
        if tag in (X, O):
            return str(tag)  # the marker beats the board of record: a swap shows
        colour = self._colours[j].mark
        if colour in (X, O):
            return str(colour)  # red X, black O: a swap shows too
        return self._known[j] or self._mover

    # ---------------------------------------------------------------- read

    def _colour(self, v: _Views, box: tuple[slice, slice], base: _Views | None = None) -> str:
        inside = (base or self._base).greyz[box] > 0  # not beyond the camera image
        return cube_colour(v.topz[box][inside], self._felt)

    def _change(self, v: _Views, b: _Views, which: int) -> Mat:
        """_change of `v` against the reference `b` at paper (0) or cube-top
        (1) height; with the casino felt, felt covered counts too."""
        if which == 0:
            return _change(v.grey0, v.sat0, b.grey0, b.sat0, *((v.felt0, b.felt0) if self._felt else ()))
        return _change(v.greyz, v.satz, b.greyz, b.satz, *((v.feltz, b.feltz) if self._felt else ()))

    def features(
        self,
        frame_bgr: Mat,
        geo: _Geometry | None = None,
        refs: tuple[_Views, _Views] | None = None,
        views_out: list[_Views] | None = None,
    ) -> tuple[list[Features], list[float], list[str]]:
        """Per-cell features, per-staging-square solid share (the lower of its
        paper box and its cube's front face) and per-staging-square cube
        colour of one frame, undebounced. `geo` and `refs` (cells, staging
        squares): another board pose and its references (a nudged board).
        `views_out`: the frame's views are appended to it (observe's stillness)."""
        geo = geo or self._geo
        ref, stage_base = refs or (self._base, self._stage_base)
        v = _Views(frame_bgr, geo.h0, geo.hz, ref)
        if views_out is not None:
            views_out.append(v)
        b = ref
        ch0 = self._change(v, b, 0)
        chz = self._change(v, b, 1)
        sol0, solz = _solid(ch0), _solid(chz)
        new_edges = v.edges0 & ~cv2.dilate(
            b.edges0.astype(np.uint8), np.ones((3, 3))
        ).astype(bool)
        # The cube-top box off the cards (CARD_MARGIN): the opening takes a
        # card as changed, so a top leaning over one stays solid next to it.
        top_seen = ~geo.cardz
        solz_cells = _solid(chz | geo.cardz.astype(chz.dtype))
        base: list[dict[str, float]] = []
        for r in self._rois:
            base.append({"top_solid": _share(solz_cells[r], top_seen[r]), "solid_own": _share(sol0[r])})
        # A cube is wherever the cube-top and paper boxes are both solid.
        cubes = [
            f["top_solid"] >= O_TOP_SOLID and f["solid_own"] >= O_BASE_SOLID
            for f in base
        ]
        out: list[Features] = []
        for j, r in enumerate(self._rois):
            keep = np.ones(ch0[r].shape, bool)
            for i in range(9):
                if i != j and cubes[i]:
                    keep &= ~geo.shadow[i][j]
            rb = geo.rise[j]
            out.append(
                Features(
                    fill=_share(ch0[r], keep),
                    solid=_share(sol0[r], keep),
                    edges=_share(new_edges[r], keep),
                    top_solid=base[j]["top_solid"],
                    rise=None if rb is None else _share(ch0[rb], ~geo.card0[rb]),
                    visible=float(keep.mean()),
                    colour=self._colour(v, self._colour_rois[j], ref),
                )
            )
        stage_colours = [self._colour(v, r, ref) for r in self._stage_colour_rois]
        if stage_base is not ref:
            vs, sb = _Views(frame_bgr, geo.h0, geo.hz, stage_base), stage_base
            sol0 = _solid(self._change(vs, sb, 0))
            solz = _solid(self._change(vs, sb, 1))
        staged = [min(_share(sol0[r]), _share(solz[f])) for r, f in geo.stage_rois]
        return out, staged, stage_colours

    def reset_reference(self, frame_bgr: Mat, force: bool = False) -> bool:
        """Take `frame_bgr` as the empty board for the nine cells (New Game,
        Reset arm): the start-up board_ref goes stale with the light. True
        when taken; the cell readings then start again from empty.

        Refused (False, `reset_refused` says why) while a piece marker (ids
        HRI_ARUCO_O / HRI_ARUCO_X) is read on a cell, or a cell reads a cube
        (classify) AND its top reads red X or black O (cube_colour): a cube
        taken into the background would read as a piece once it is lifted. A
        change without a cube colour (light drift, a shadow: the ghost cube,
        2026-11-29) goes into the new reference. Never with a hand or the arm
        over the board (SWEEP_CELLS cube-like cells, or the last frame read a
        sweep), forced or not. `force` (the person says the board is clear)
        ignores the cube shape (a ghost) but still refuses a marker or a cell
        whose top reads a sure red or black. Never a frame that is not good,
        or with the board moved. `reset_occupied` lists the cells that looked
        occupied, taken or not. The staging squares keep the start-up
        baseline."""
        self.reset_occupied, self._reset_cubes = [], {}
        if not frame_ok(frame_bgr, self.frame_size):
            self.reset_refused = "the frame is not a good camera frame (dark, flat or the wrong size)"
            return False
        if self.watch.moved or self._cards_off():
            # Following on, also before BoardWatch's debounce: the cards were
            # off the board's pose in the last frame.
            self.reset_refused = "the board has moved from its start-up place"
            return False
        tagged = pm.cell_marks(pm.detect(frame_bgr, self.k, self.dist, self.t_cam_board))
        feats, _, _ = self.features(frame_bgr)
        # A hand or the arm: SWEEP_CELLS or more cells changed like a cube in
        # this frame, or the last frame read a sweep (the guard's signal).
        shaped = [i for i, f in enumerate(feats) if classify(f)[0] == O]
        if len(shaped) >= SWEEP_CELLS or (self._last is not None and self._last.occluded):
            sure = {i: feats[i].colour for i in shaped if feats[i].colour in (X, O)}
            if shaped and len(sure) == len(shaped):
                # Every cube-shaped cell has a sure red or black top: cubes, not a
                # hand or sleeve (some shape with no sure colour). seed_cubes may use them.
                self._reset_cubes = sure
            self.reset_occupied = sorted(sure)
            self.reset_refused = f"a hand or the arm over the board (cells {shaped})"
            return False
        if not force and self._still_prev is not None:
            # Frames are coming: the cells must have stood still REF_STILL_S up
            # to a fresh observed frame, and this frame must match it (a hand
            # lifting the last cube is no empty board). Without frames
            # (start-up), as before.
            now_v = _Views(frame_bgr, self._h0, self._hz, self._base)  # the frame to be stored
            # observe's t is time.monotonic(): a stalled camera shows here.
            stale = self._still_last is None or time.monotonic() - self._still_last > STILL_FRESH_S
            if stale or self.still_for() < REF_STILL_S or self._cells_moved(now_v, self._still_prev):
                self.reset_refused = f"the board is not still yet ({REF_STILL_S:.1f} s without change)"
                return False
        colours = {i: f.colour for i, f in enumerate(feats) if f.colour in (X, O)}
        cubes = {i: c for i, c in colours.items() if i in shaped}
        if force and not cubes:
            # Forced, the shape does not count (a ghost has one), a sure colour
            # does. Named by the shaped cells when there are any: the colour box
            # behind a black cube reads black too.
            cubes = colours
        on_cells = [i for i, m in enumerate(tagged) if m is not None]
        self.reset_occupied = sorted(set(on_cells) | set(cubes))
        if on_cells:
            self.reset_refused = f"piece markers on cell(s) {on_cells}"
            return False
        if cubes:
            what = ", ".join(f"{i} {'red' if c == X else 'black'}" for i, c in sorted(cubes.items()))
            self.reset_refused = f"a cube on cell(s) {sorted(cubes)} ({what})"
            return False
        self._base_img = frame_bgr.copy()
        self._base = _Views(self._base_img, self._h0, self._hz)
        self._cells = [_Debounce(EMPTY, self.debounce) for _ in range(9)]
        self._tags = [_Debounce(None, self.debounce) for _ in range(9)]
        self._colours = [_Debounce(None, self.debounce) for _ in range(9)]
        self._prev_raw, self._last = None, None
        self._reset_stray()
        self.reset_refused = ""
        return True

    def seed_cubes(self) -> dict[int, str]:
        """Start-up only, after a refused reference: the cubes it saw (a cube's
        shape and a sure red or black top) become those cells' marks, so four
        or more cubes on the board read as cubes, not as a hand sweeping over
        it (SWEEP_CELLS), and the game can see Roberto's black ones (lab
        2026-12-11: his four cubes at start-up read as a sweep for good). Only
        after a sweep refusal where every cube-shaped cell had a sure red or
        black top (a hand or a sleeve leaves some without): else nothing. A seeded cell that
        then reads empty goes empty by the usual debounce. Returns them."""
        for j, colour in self._reset_cubes.items():
            self._cells[j] = _Debounce(OCCUPIED, self.debounce)
            self._colours[j] = _Debounce(colour, self.debounce)
        self._prev_raw = None  # _last stays: a sweep it read still counts
        return dict(self._reset_cubes)

    def _raw(
        self, feats: Sequence[Features], tagged: Sequence[object], retain: bool = True
    ) -> tuple[list[str], list[float]]:
        """Each cell's undebounced class (OCCUPIED or EMPTY) and confidence.
        `retain` False: the evidence alone (no kept cube, a hidden cell reads
        empty) and no state touched, for reading a candidate board pose."""
        raw: list[str] = []
        conf: list[float] = []
        for j, f in enumerate(feats):
            if tagged[j] is not None:
                # A piece marker on the cell: a piece, flat token or cube.
                raw.append(OCCUPIED)
                conf.append(0.95)
                continue
            if f.visible < HIDDEN:
                raw.append(self._cells[j].mark if retain else EMPTY)  # type: ignore[arg-type]
                conf.append(0.3)
                continue
            c, p = classify(f)
            if c == X:
                # Flat change: not a piece, unless a marked flat token was
                # read here and its marker is only missed in this frame.
                held = (
                    retain
                    and self._tags[j].mark is not None
                    and self._cells[j].mark == OCCUPIED
                )
                c, p = (O, 0.6) if held else (EMPTY, 0.5)
            recorded = self._cells[j].mark == OCCUPIED and self._known[j] in (X, O)
            if retain and c != O and recorded and f.fill >= KEEP_FILL and self._kept[j] < KEEP_MAX_FRAMES:
                # A piece on record and the cell still differs from the empty
                # board: a cube the cube rule missed this frame (parallax,
                # banding), not a cube gone. Only a cell that looks empty again
                # (or KEEP_MAX_FRAMES of this) counts toward GONE_FRAMES.
                self._kept[j] += 1
                c, p = O, 0.55
            elif retain and (c == O or not recorded or f.fill < KEEP_FILL):
                self._kept[j] = 0  # in a row only; a residue past the cap stays uncounted until it changes
            raw.append(OCCUPIED if c == O else EMPTY)
            conf.append(p)
        return raw, conf

    def _occluded(self, raw: Sequence[str], prev: Sequence[str] | None) -> bool:
        """A hand or the arm sweeping over the board: SWEEP_CELLS cells changed
        since the previous frame, or disagree with their marks (other than all
        going empty, as when the board is cleared)."""
        marks = [c.mark for c in self._cells]
        moved = sum(a != b for a, b in zip(raw, prev, strict=True)) if prev is not None else 0
        off = [j for j in range(9) if raw[j] != marks[j]]
        cleared = all(raw[j] == EMPTY for j in off)
        return moved >= SWEEP_CELLS or (len(off) >= SWEEP_CELLS and not cleared)

    def _refs_at(self, geo: _Geometry) -> tuple[_Views, _Views]:
        """The references (cells, staging squares) as the camera would see the
        empty board at `geo`'s pose: each reference image carried along the
        paper's own image homography from the current pose (the board is
        flat), then viewed through `geo`."""
        h = np.linalg.inv(geo.h0) @ self._h0  # this pose's image -> geo's image (paper plane)

        def carried(img: Mat) -> Mat:
            return cv2.warpPerspective(img, h, self.frame_size, flags=cv2.INTER_LINEAR, borderValue=0)

        base_img = carried(self._base_img)
        base = _Views(base_img, geo.h0, geo.hz)
        if self._stage_base is self._base:
            return base, base
        return base, _Views(carried(self._stage_img), geo.h0, geo.hz)

    def _read_at(
        self, frame_bgr: Mat, found: tuple, pose: Mat
    ) -> tuple[_Geometry, tuple[_Views, _Views], list[str], list[Features]]:
        """The cells' raw classes and features in `frame_bgr` read at board pose `pose`."""
        geo = _Geometry(self.k, self.dist, pose, self._rois, self.staging_squares)
        refs = self._refs_at(geo)
        feats, _, _ = self.features(frame_bgr, geo, refs)
        tagged = pm.cell_marks(pm.detect(frame_bgr, self.k, self.dist, geo.t, found=found))
        raw, _ = self._raw(feats, tagged, retain=False)
        return geo, refs, raw, feats

    def _not_as_recorded(self, raw: Sequence[str], feats: Sequence[Features]) -> str:
        """Why the board read at a nudged board's new pose does not let it be
        followed ("" when it may): it must read as before (the debounced
        marks), or as the board of record (set_expected: Roberto's cube being
        verified included) with at most ONE more cell holding a solid cube of
        a sure red or black top (a cube put down while the board slid; judged
        as a normal move once followed). A removed cube, two new ones, a blob
        of no sure colour or a hand: not followed."""
        if list(raw) == [d.mark for d in self._cells]:
            return ""
        want = [OCCUPIED if m else EMPTY for m in self._known]
        off = [j for j in range(9) if raw[j] != want[j]]
        if not off:
            return ""
        if sum(want[j] == OCCUPIED for j in range(9)) >= 2 and all(r == EMPTY for r in raw):
            # The whole board cleared (2+ cubes, every one off) while it slid
            # (lab 2026-12-12: the tidy-up then waited forever on his missing
            # cube): followed; one cube gone stays refused (a misread).
            return ""
        if len(off) >= SWEEP_CELLS:
            return f"a hand or the arm over the board (cells {off} at the new place)"
        if len(off) == 1:
            j = off[0]
            f = feats[j]
            if want[j] == EMPTY and f.colour in (X, O) and classify(f)[0] == O:
                return ""
        return f"the board does not read as the record at the new place (cells {', '.join(map(str, off))})"

    def _fit(self, found: tuple) -> Mat | None:
        """The board pose from all four board cards in `found`, else None."""
        fix = board_find.fit_board(*found, self.k, self.dist, board_find.BoardConfig(min_markers=4))
        return None if fix is None else fix.t_cam_board

    def reanchor(self, pose: Mat, geo: _Geometry | None = None, refs: tuple[_Views, _Views] | None = None) -> None:
        """Take `pose` as the board pose: cells, staging squares, the cube
        shadows and the references follow the board (the references carried
        along the paper's image homography: `_refs_at`). The marks stay; the
        cells are `stable` again only after `debounce` fresh frames."""
        geo = geo or _Geometry(self.k, self.dist, pose, self._rois, self.staging_squares)
        h = np.linalg.inv(geo.h0) @ self._h0
        same = self._stage_base is self._base
        refs = refs or self._refs_at(geo)
        self._base_img = cv2.warpPerspective(
            self._base_img, h, self.frame_size, flags=cv2.INTER_LINEAR, borderValue=0
        )
        self._stage_img = self._base_img if same else cv2.warpPerspective(
            self._stage_img, h, self.frame_size, flags=cv2.INTER_LINEAR, borderValue=0
        )
        self._geo = geo
        self._base, self._stage_base = refs
        self.watch = BoardWatch(self.k, self.dist, geo.t)
        self.follow.t_ref = geo.t.copy()
        for d in self._cells:
            d.agree = 0
        self._prev_raw = None
        self._reset_stray()

    def _reset_stray(self) -> None:
        """Forget the stray baseline (a new reference or pose)."""
        self._spill, self._spill_board, self._stray_on, self._stray_t = None, None, set(), None

    def _stray_step(self, solids: list[float], raw: Sequence[str], board: Sequence[str], t: float) -> tuple[int, ...]:
        """Cells with part of a cube (STRAY_SOLID above a baseline that the
        last committed move set and that follows slow change, STRAY_TAU_S),
        the two most covered first. Hidden frames (a hand, the arm) are not
        seen here: the baseline waits for them."""
        if self._spill is None or list(board) != self._spill_board:
            # A committed change (or a fresh start): the spill now is no stray.
            self._spill, self._spill_board, self._stray_on = list(solids), list(board), set()
        # At most half a second of following per frame: after a long hidden
        # stretch (a hand) the baseline does not jump to what is under it now.
        follow = 0.0 if self._stray_t is None else min(0.5, max(0.0, t - self._stray_t)) / STRAY_TAU_S
        self._stray_t = t
        for j in range(9):
            ex = solids[j] - self._spill[j]
            if board[j] != EMPTY:
                self._stray_on.discard(j)
                self._spill[j] = solids[j]
            elif j in self._stray_on:
                if ex < STRAY_SOLID / 2:
                    self._stray_on.discard(j)
            elif ex >= STRAY_SOLID:
                self._stray_on.add(j)
            else:
                self._spill[j] += ex * follow  # light drift, not a cube
        # Not while a move is still debouncing (its spill), nor where the cell reads a cube.
        settled = all((r == EMPTY) == (m == EMPTY) for r, m in zip(raw, board, strict=True))
        if not settled:
            return ()
        on = [j for j in self._stray_on if raw[j] == EMPTY]
        return tuple(sorted(on, key=lambda j: self._spill[j] - solids[j]))[:2]

    def _follow_step(self, frame_bgr: Mat, found: tuple, t: float) -> tuple[Reanchor | None, bool | None]:
        """One frame with the board cards off the current pose: (the nudge
        followed in this frame or None, whether the frame read at the cards'
        new pose shows a hand or the arm; None without all four cards)."""
        f = self.follow
        pose = self._fit(found)
        if pose is None:
            f.reset(NOT_FOUR)
            return None, None
        geo, refs, raw, feats = self._read_at(frame_bgr, found, pose)
        occluded = self._occluded(raw, None)
        if not self._follow_ok:
            f.reset(ARM_NOT_IDLE)
            return None, occluded
        why = f.limits(geo.t)
        if why:
            f.reset(why)
            return None, occluded
        if why := self._not_as_recorded(raw, feats):
            f.reset(why)
            return None, occluded
        take = f.settle(geo.t, t)
        if take is None:
            return None, occluded
        r = Reanchor(_shift(f.t_ref, take), _shift(f.t_start, take))
        refused = self.follow_check(r.total) if self.follow_check is not None else ""
        if refused:
            f.reset(f"the arm's targets were not moved: {refused}")
            return None, occluded
        self.reanchor(take)  # geometry and references at the averaged pose the arm follows
        return r, False

    def observe(self, frame_bgr: Mat) -> VisionFrame:
        t = time.monotonic()
        if not frame_ok(frame_bgr, self.frame_size):
            # Dark, flat (auto-exposure) or the wrong size: nothing read, nothing counted.
            self.follow.reset(self.follow.why)  # a follow window needs every frame
            prev = self._last
            vf = VisionFrame(
                board=list(prev.board) if prev else [EMPTY] * 9,
                cells=list(prev.cells) if prev else [CellObs(EMPTY, 0.0, EMPTY)] * 9,
                staged=list(prev.staged) if prev else [False] * self.staging_squares,
                stable=False,
                t=t,
                valid=False,
                board_moved=self.watch.moved,
                board_shifting=self._cards_off(),
            )
            self._last = vf
            return vf
        views: list[_Views] = []
        feats, staged, stage_colours = self.features(frame_bgr, views_out=views)
        self._note_still(views[0] if views else None, t)
        found = tuple(self._det.detectMarkers(frame_bgr)[:2])
        errs = board_find.marker_errors(found[0], found[1], self.k, self.dist, self.t_cam_board)
        # The cards off the current pose in this frame (BoardWatch's verdict
        # before its debounce): with following on, nothing is counted.
        shifting = self.follow_on and self.watch.decide(errs) is True
        reanchored: Reanchor | None = None
        occluded_there: bool | None = None
        if shifting:
            reanchored, occluded_there = self._follow_step(frame_bgr, found, t)
        else:
            self.follow.reset("")
        if reanchored is not None:
            moved_board = False  # a fresh BoardWatch at the new pose
        else:
            moved_board = self.watch.update(errs, t, hold=self.follow_on and self.follow.open)
        self.pieces = pm.detect(frame_bgr, self.k, self.dist, self.t_cam_board, found=found)
        tagged = pm.cell_marks(self.pieces)
        raw, conf = self._raw(feats, tagged)
        occluded = self._occluded(raw, self._prev_raw)
        if occluded_there is not None:
            # Read against a pose the board has left, the cells say little: a
            # hand or the arm is judged where the cards put the board now.
            occluded = occluded_there
        self._prev_raw = None if reanchored is not None else raw
        # A moved board reads against the old pose: count nothing until it is
        # back, then `stable` again only after `debounce` fresh frames. With
        # following on, the same from the first frame the cards are off.
        hold = moved_board or shifting
        if hold:
            for d in self._cells:
                d.agree = 0
        if not occluded and not hold:
            for j, (d, r) in enumerate(zip(self._cells, raw, strict=True)):
                d.step(r, debounce_need(r, d.mark, self._known[j], self.debounce))
            for j, (d, tag) in enumerate(zip(self._tags, tagged, strict=True)):
                if raw[j] == EMPTY and self._cells[j].mark == EMPTY:
                    self._tags[j] = _Debounce(None, self.debounce)  # piece gone
                elif tag is not None:
                    d.step(tag)
            for j, d in enumerate(self._colours):
                if raw[j] == EMPTY and self._cells[j].mark == EMPTY:
                    self._colours[j] = _Debounce(None, self.debounce)  # cube gone
                elif raw[j] == OCCUPIED:
                    d.step(feats[j].colour or d.mark)  # unsure: no change
            for n, (d, s) in enumerate(zip(self._staged, staged, strict=True)):
                piece = pm.at_spot(self.pieces, board_frame.STAGING[n])
                # Only Roberto's black cube (a marked O cube, not a flat token) is his to pick.
                o_cube = piece is not None and piece.mark == O and not piece.flat
                d.step(o_cube if piece is not None else (s >= STAGE_SOLID and stage_colours[n] == O))
                self._squares[n].step(_square_class(s, stage_colours[n], piece))
        cells = []
        for j, (d, r, p) in enumerate(zip(self._cells, raw, conf, strict=True)):
            # Confidence in the reported mark: this frame's evidence for it, or
            # against the raw class that is pending.
            sure = p if r == d.mark else 1.0 - p
            cells.append(
                CellObs(self._mark(j, d.mark), round(_clip01(sure), 3), self._mark(j, r))
            )
        stable = (
            not occluded
            and not hold
            and all(d.agree >= self.debounce for d in self._cells)
            and all(d.pending is None for d in self._tags)
            and all(d.pending is None for d in self._colours)
        )
        board = [c.mark for c in cells]
        stray: tuple[int, ...] = ()
        if not occluded and not hold and reanchored is None:
            stray = self._stray_step([f.solid for f in feats], raw, board, t)
        vf = VisionFrame(
            board=board,
            cells=cells,
            staged=[bool(d.mark) for d in self._staged],
            stable=stable,
            t=t,
            occluded=occluded,
            board_moved=moved_board,
            board_shifting=shifting and reanchored is None,
            reanchored=reanchored,
            stray=stray,
        )
        self._last = vf
        return vf

    def _cells_moved(self, a: _Views, b: _Views) -> bool:
        ch = cv2.absdiff(a.grey0, b.grey0) > GREY_DIFF
        return any(_share(ch[r]) > STILL_SHARE for r in self._rois)

    def _note_still(self, v: _Views | None, t: float) -> None:
        """Track since when no cell box changed from one frame to the next,
        on the observed frames' own clock."""
        prev, prev_t = self._still_prev, self._still_last
        self._still_prev, self._still_last = v, t
        if v is None or prev is None:
            self._still_since = None
            return
        gap = prev_t is None or t - prev_t > STILL_FRESH_S  # frames missed: nothing seen meanwhile
        if self._still_since is None or gap or self._cells_moved(v, prev):
            self._still_since = t

    def still_for(self) -> float:
        """Seconds the cells stood still up to the last observed frame (0:
        moving, or no frames yet)."""
        if self._still_since is None or self._still_last is None:
            return 0.0
        return max(0.0, self._still_last - self._still_since)

    def has_staged_cube(self, square: int = 0) -> bool:
        if not 0 <= square < self.staging_squares:
            raise IndexError(f"staging square {square} not configured")
        return bool(self._staged[square].mark)

    def square_state(self, i: int) -> str:
        """Staging square `i` (0-based), debounced: O a black cube, X a red
        one, UNSURE ("?") something of neither colour, EMPTY nothing."""
        if not 0 <= i < self.staging_squares:
            raise IndexError(f"staging square {i} not configured")
        return str(self._squares[i].mark)

    def free_squares(self) -> list[int]:
        """The configured staging squares (0-based) that read EMPTY."""
        return [i for i, d in enumerate(self._squares) if d.mark == EMPTY]

    @property
    def last(self) -> VisionFrame | None:
        return self._last


# ------------------------------------------------------------------- debug

_COLOUR = {EMPTY: (0, 200, 0), X: (255, 120, 0), O: (0, 0, 255)}  # BGR


def _project(
    pts: Sequence[tuple[float, float, float]], k: Mat, dist: Mat, t: Mat
) -> Mat:
    rvec, _ = cv2.Rodrigues(t[:3, :3])
    img, _ = cv2.projectPoints(np.array(pts, float), rvec, t[:3, 3], k, dist)
    return img.reshape(-1, 2)


def _square(cx: float, cy: float, side: float) -> list[tuple[float, float, float]]:
    h = side / 2
    return [
        (cx - h, cy + h, 0.0),
        (cx + h, cy + h, 0.0),
        (cx + h, cy - h, 0.0),
        (cx - h, cy - h, 0.0),
    ]


def render_debug(
    frame_bgr: Mat,
    vf: VisionFrame | None,
    k: Mat,
    dist: Mat,
    t_cam_board: Mat,
    staging_squares: int = 1,
) -> np.ndarray:
    """A copy of the frame with the cells (outline, number, mark, confidence)
    and the staging squares drawn on it; geometry only when `vf` is None."""
    out = frame_bgr.copy()
    k = np.asarray(k, float)
    dist = np.asarray(dist, float)
    t = np.asarray(t_cam_board, float)
    font = cv2.FONT_HERSHEY_SIMPLEX
    for i in range(9):
        cx, cy, _ = board_frame.cell_in_board(i)
        poly = _project(_square(cx, cy, board_frame.PITCH), k, dist, t)
        colour = (200, 200, 200) if vf is None else _COLOUR[vf.cells[i].mark]
        cv2.polylines(out, [np.round(poly).astype(np.int32)], True, colour, 2)
        c = _project([(cx, cy, 0.0)], k, dist, t)[0]
        org = (round(c[0]) - 20, round(c[1]))
        cv2.putText(out, str(i), org, font, 0.5, colour, 1, cv2.LINE_AA)
        if vf is not None:
            obs = vf.cells[i]
            text = f"{obs.mark or '-'} {obs.confidence:.2f}"
            cv2.putText(
                out, text, (org[0], org[1] + 18), font, 0.5, colour, 1, cv2.LINE_AA
            )
    for s in range(staging_squares):
        sx, sy = board_frame.STAGING[s]
        poly = _project(_square(sx, sy, STAGE_SQUARE), k, dist, t)
        if vf is None:
            colour, label = (200, 200, 200), f"SQ{s + 1}"
        elif vf.staged[s]:
            colour, label = (0, 200, 0), f"SQ{s + 1} READY"
        else:
            colour, label = (0, 0, 255), f"SQ{s + 1} EMPTY"
        pts = np.round(poly).astype(np.int32)
        cv2.polylines(out, [pts], True, colour, 2)
        org = (int(pts[:, 0].min()), int(pts[:, 1].min()) - 6)
        cv2.putText(out, label, org, font, 0.5, colour, 1, cv2.LINE_AA)
    if vf is not None:
        cv2.putText(
            out,
            "stable" if vf.stable else "settling",
            (10, 24),
            font,
            0.7,
            (0, 200, 0) if vf.stable else (0, 200, 255),
            2,
            cv2.LINE_AA,
        )
    return out
