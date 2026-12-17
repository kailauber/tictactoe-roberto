"""Is each camera where it should be?

Board camera: from the board pose `board_find` solves, how steeply the camera
looks down, whether the board, the slide margin around it and the staging
spots project into the image, how many pixels a marker and a cell get, and
whether ceiling lights saturate the marker cards.

Social camera: horizontal field of view, and per guided station (the person
sits or stands at about 1.0 and 0.6 m) whether a face is found, fully in frame,
at what estimated distance, and whether the shoulders and hips show.

Everything here measures; infra/tools/camcheck.py grabs frames and prints.
"""

from __future__ import annotations

import math
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

import cv2
import numpy as np

from core import board_frame
from mac.safety_eye import FACE_WIDTH_M, distance_from_width

PASS, WARN, FAIL, SKIP = "PASS", "WARN", "FAIL", "SKIP"


@dataclass(frozen=True)
class Verdict:
    check: str
    status: str  # PASS, WARN, FAIL or SKIP
    detail: str
    hint: str = ""

    @property
    def ok(self) -> bool:
        return self.status in (PASS, SKIP)

    def line(self) -> str:
        tail = f"  -> {self.hint}" if self.hint and self.status != PASS else ""
        return f"{self.status}  {self.check:<14} {self.detail}{tail}"


# ------------------------------------------------------------------ board



@dataclass(frozen=True)
class Cards:
    """The board cards of the sheet in use: infra/tools/camcheck.py builds
    them from board_find's profile (HRI_BOARD)."""

    name: str
    marker: float  # m, the black edge
    spacing: float  # m, centre to centre
    quiet: float  # m of white round each marker
    min_px: float  # the smallest marker edge that passes
    warn_px: float = 0.0  # below this a pass is a warning (0: none)
    spots: int = len(board_frame.STAGING)  # staging squares printed, from Square 1

    @property
    def card(self) -> float:
        return self.marker + 2 * self.quiet

    @property
    def board_half(self) -> float:
        """Outer edge of the cards from the board centre."""
        return self.spacing / 2 + self.card / 2


# Elevation of the line of sight to the board centre above the table.
MIN_ELEVATION_DEG = 60.0
WARN_ELEVATION_DEG = 50.0
MAX_PARALLAX = 0.025  # as cell_read.MAX_PARALLAX
# A 4x4 ArUco marker is 6 modules across with its black border; the smallest
# edge that passes is the sheet's (Cards.min_px: 30 px for v2, warning under 40 px, ~7 px a
# module). A cell of 30 px puts the 30 mm occupancy box at 15 px and the X/O
# mark on a 40 mm cube top at ~20 px, the least the shape classifier was
# trained on.
NEAR_LIMIT_HINT = (
    "the {mm:.0f} mm cards are near the camera's limit at this distance: "
    "check `vision.py board` on a real frame"
)
MIN_CELL_PX = 30.0
SATURATED = 250  # grey level counted as blown out
MAX_GLARE = 0.01  # share of saturated pixels in a card before warning
EDGE_PX = 5  # a point must be this far inside the image to count as seen
# Board following (infra/game/vision_state.py): the camera follows a
# nudge on its own up to FOLLOW_MAX_M, FOLLOW_FAR_M with --follow-board-far,
# and a turn up to FOLLOW_TURN_DEG (a corner card moves ~8 mm more than the
# board's centre at 3 deg). Mirrored here so mac/ stays free of infra/.
FOLLOW_MAX_M = 0.060
FOLLOW_FAR_M = 0.100
FOLLOW_TURN_DEG = 3.0
SLIDE_SEARCH_M = 0.150  # the largest slide the follow verdict looks for


def camera_in_board(t_cam_board: np.ndarray) -> np.ndarray:
    return -t_cam_board[:3, :3].T @ t_cam_board[:3, 3]


def elevation_deg(t_cam_board: np.ndarray) -> float:
    """Angle (deg) of the camera above the table, seen from the board centre.
    90 is straight down."""
    c = camera_in_board(t_cam_board)
    return math.degrees(math.atan2(float(c[2]), float(math.hypot(c[0], c[1]))))


def parallax(t_cam_board: np.ndarray) -> float:
    """How far (m) a cube top appears shifted from its base, worst cell
    (the formula of cell_read.parallax)."""
    cam = camera_in_board(t_cam_board)
    height = float(cam[2]) - board_frame.CUBE
    if height <= 0:
        return float("inf")
    worst = 0.0
    for i in range(9):
        cx, cy, _ = board_frame.cell_in_board(i)
        worst = max(worst, float(math.hypot(cam[0] - cx, cam[1] - cy)))
    return board_frame.CUBE * worst / height


def square(cx: float, cy: float, half: float, z: float = 0.0) -> np.ndarray:
    return np.array(
        [
            [cx - half, cy + half, z],
            [cx + half, cy + half, z],
            [cx + half, cy - half, z],
            [cx - half, cy - half, z],
        ]
    )


def project(
    points: np.ndarray, k: np.ndarray, dist: np.ndarray, t_cam_board: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Board-frame points -> pixels (N, 2) and depth (N,)."""
    pc = (t_cam_board[:3, :3] @ points.T).T + t_cam_board[:3, 3]
    rvec = cv2.Rodrigues(t_cam_board[:3, :3])[0]
    px, _ = cv2.projectPoints(
        points.astype(np.float64), rvec, t_cam_board[:3, 3].astype(np.float64), k, dist
    )
    return px.reshape(-1, 2), pc[:, 2]


def _densify(poly: np.ndarray, n: int = 8) -> np.ndarray:
    """Points along the edges of a closed polygon, so a cut edge is seen."""
    out: list[np.ndarray] = []
    for i in range(len(poly)):
        a, b = poly[i], poly[(i + 1) % len(poly)]
        out.extend(a + (b - a) * s for s in np.linspace(0, 1, n, endpoint=False))
    return np.array(out)


def out_of_view(px: np.ndarray, depth: np.ndarray, size: tuple[int, int]) -> set[str]:
    """Which image edges the points cross: left, right, top, bottom, behind."""
    w, h = size
    sides: set[str] = set()
    if (depth <= 0).any():
        sides.add("behind")
    good = depth > 0
    u, v = px[good, 0], px[good, 1]
    if (u < EDGE_PX).any():
        sides.add("left")
    if (u > w - 1 - EDGE_PX).any():
        sides.add("right")
    if (v < EDGE_PX).any():
        sides.add("top")
    if (v > h - 1 - EDGE_PX).any():
        sides.add("bottom")
    return sides


def _aim_hint(sides: set[str], what: str) -> str:
    if "behind" in sides or {"left", "right"} <= sides or {"top", "bottom"} <= sides:
        return f"raise the camera (or move it back) to fit {what}"
    edges = " and ".join(sorted(sides))
    return f"{what} off the {edges} edge of the image: turn the camera toward it, or raise it"


def _edge_px(px: np.ndarray) -> float:
    """Shortest edge (px) of a projected quad."""
    return float(min(np.linalg.norm(px[i] - px[(i + 1) % 4]) for i in range(4)))


def card_quads(cards: Cards) -> dict[int, np.ndarray]:
    h = cards.spacing / 2
    centres = {0: (-h, h), 1: (h, h), 2: (h, -h), 3: (-h, -h)}
    return {i: square(x, y, cards.card / 2) for i, (x, y) in centres.items()}


def card_sweep(cards: Cards, slide_m: float, turn_deg: float = FOLLOW_TURN_DEG) -> np.ndarray:
    """Board-frame points the four cards' outer corners can reach when the
    board slides up to `slide_m` in any direction and turns up to `turn_deg`
    either way (a disc round each turned corner, 24 directions)."""
    corners = np.vstack(list(card_quads(cards).values()))[:, :2]
    out = []
    for deg in (-turn_deg, 0.0, turn_deg):
        c, s = math.cos(math.radians(deg)), math.sin(math.radians(deg))
        turned = corners @ np.array([[c, s], [-s, c]])
        if slide_m <= 0:
            out.append(turned)
            continue
        for phi in np.linspace(0, 2 * math.pi, 24, endpoint=False):
            out.append(turned + slide_m * np.array([math.cos(phi), math.sin(phi)]))
    pts = np.vstack(out)
    return np.hstack([pts, np.zeros((len(pts), 1))])


def sweep_sides(
    cards: Cards, slide_m: float, k: np.ndarray, dist: np.ndarray, t_cam_board: np.ndarray, size: tuple[int, int]
) -> set[str]:
    """The image edges a card would cross somewhere in that slide and turn."""
    px, d = project(card_sweep(cards, slide_m), k, dist, t_cam_board)
    return out_of_view(px, d, size)


def slide_in_view(
    cards: Cards, k: np.ndarray, dist: np.ndarray, t_cam_board: np.ndarray, size: tuple[int, int]
) -> float:
    """The largest slide (m, to 1 mm, at most SLIDE_SEARCH_M) with the 3 deg
    turn that keeps all four cards in view; 0 when they are cut off already."""
    if sweep_sides(cards, 0.0, k, dist, t_cam_board, size):
        return 0.0
    if not sweep_sides(cards, SLIDE_SEARCH_M, k, dist, t_cam_board, size):
        return SLIDE_SEARCH_M
    lo, hi = 0.0, SLIDE_SEARCH_M
    while hi - lo > 0.001:
        mid = (lo + hi) / 2
        lo, hi = (lo, mid) if sweep_sides(cards, mid, k, dist, t_cam_board, size) else (mid, hi)
    return lo


def follow_verdict(
    cards: Cards, k: np.ndarray, dist: np.ndarray, t_cam_board: np.ndarray, size: tuple[int, int]
) -> Verdict:
    """Plainly: does the default 60 mm follow, and a 100 mm one
    (--follow-board-far), keep all four cards in view?"""
    d = slide_in_view(cards, k, dist, t_cam_board, size)
    upto = f"at least {d * 1000:.0f}" if d >= SLIDE_SEARCH_M else f"up to {d * 1000:.0f}"
    head = f"all four cards stay in view for a slide {upto} mm with a {FOLLOW_TURN_DEG:.0f} deg turn: "
    if d <= 0:
        flat = project(card_sweep(cards, 0.0, turn_deg=0.0), k, dist, t_cam_board)
        head = (
            "a card is out of view already: "
            if out_of_view(*flat, size)
            else f"a card leaves the view with a {FOLLOW_TURN_DEG:.0f} deg turn alone: "
        )
    far, near = f"{FOLLOW_FAR_M * 1000:.0f} mm", f"{FOLLOW_MAX_M * 1000:.0f} mm"
    if d >= FOLLOW_FAR_M - 1e-9:
        return Verdict("follow", PASS, head + f"a {far} follow (--follow-board-far) keeps them in view")
    sides = sweep_sides(cards, FOLLOW_FAR_M, k, dist, t_cam_board, size)
    if d >= FOLLOW_MAX_M - 1e-9:
        return Verdict(
            "follow",
            WARN,
            head + f"the default {near} follow keeps them, a {far} follow (--follow-board-far) would not",
            "keep the default follow; " + _aim_hint(sides, f"the {far} slide"),
        )
    return Verdict(
        "follow",
        WARN,
        head + f"even the default {near} follow can lose a card (the follow then holds)",
        _aim_hint(sides, f"the {near} slide"),
    )


def glare_share(grey: np.ndarray, quad_px: np.ndarray) -> float:
    m = np.zeros(grey.shape, np.uint8)
    cv2.fillConvexPoly(m, np.round(quad_px).astype(np.int32), 255)
    inside = m > 0
    return float((grey[inside] >= SATURATED).mean()) if inside.any() else 0.0


@dataclass(frozen=True)
class BoardView:
    """The polygons drawn on the annotated image, in pixels."""

    board: np.ndarray
    margin: np.ndarray
    staging: list[np.ndarray]
    cards: dict[int, np.ndarray]
    glare: dict[int, float]


def board_checks(
    frame: np.ndarray,
    k: np.ndarray,
    dist: np.ndarray,
    t_cam_board: np.ndarray,
    margin_m: float = 0.10,
    *,
    cards: Cards,
) -> tuple[list[Verdict], BoardView]:
    size = (frame.shape[1], frame.shape[0])
    out: list[Verdict] = []

    elev = elevation_deg(t_cam_board)
    if elev >= MIN_ELEVATION_DEG:
        st, hint = PASS, ""
    else:
        st = WARN if elev >= WARN_ELEVATION_DEG else FAIL
        hint = "raise the camera or move it over the board"
    out.append(
        Verdict(
            "view angle",
            st,
            f"{elev:.0f} deg down to the board (want {MIN_ELEVATION_DEG:.0f} to 90)",
            hint,
        )
    )
    par = parallax(t_cam_board)
    out.append(
        Verdict(
            "parallax",
            PASS if par <= MAX_PARALLAX else FAIL,
            f"cube tops lean {par * 1000:.0f} mm (max {MAX_PARALLAX * 1000:.0f})",
            "raise the camera or move it over the board",
        )
    )

    board = square(0, 0, cards.board_half)
    bpx, bd = project(_densify(board), k, dist, t_cam_board)
    sides = out_of_view(bpx, bd, size)
    out.append(
        Verdict(
            "board",
            FAIL if sides else PASS,
            "all four cards in view" if not sides else "cut off",
            _aim_hint(sides, "the board"),
        )
    )

    # Where the cards can go: slid up to margin_m and turned FOLLOW_TURN_DEG,
    # projected once for the check and the drawing.
    margin_px, margin_d = project(card_sweep(cards, margin_m), k, dist, t_cam_board)
    sides = out_of_view(margin_px, margin_d, size)
    out.append(
        Verdict(
            "slide margin",
            WARN if sides else PASS,
            f"{margin_m * 1000:.0f} mm around the board with a {FOLLOW_TURN_DEG:.0f} deg turn "
            + ("in view" if not sides else "cut off"),
            _aim_hint(sides, "the slide margin"),
        )
    )
    out.append(follow_verdict(cards, k, dist, t_cam_board, size))

    s = board_frame.CUBE / 2
    staging_px = []
    missing = []
    seen_sides: set[str] = set()
    for n, (sx, sy) in enumerate(board_frame.STAGING[: cards.spots], start=1):
        cube = np.vstack([square(sx, sy, s), square(sx, sy, s, board_frame.CUBE)])
        px, d = project(cube, k, dist, t_cam_board)
        staging_px.append(px[:4])
        sd = out_of_view(px, d, size)
        if sd:
            missing.append(n)
            seen_sides |= sd
    names = ", ".join(str(n) for n in missing)
    out.append(
        Verdict(
            "staging",
            FAIL if missing else PASS,
            f"all {cards.spots} spots in view"
            if not missing
            else f"spot {names} out of view",
            _aim_hint(seen_sides, f"staging spot {names}"),
        )
    )

    marker_px = []
    for q in card_quads(cards).values():
        centre = q.mean(axis=0)
        mq = square(centre[0], centre[1], cards.marker / 2)
        marker_px.append(_edge_px(project(mq, k, dist, t_cam_board)[0]))
    m_min = min(marker_px)
    band = f", under {cards.warn_px:.0f} near the limit" if cards.warn_px else ""
    if m_min < cards.min_px:
        st, hint = FAIL, "lower the camera or bring it closer to the board"
    elif m_min < cards.warn_px:
        st, hint = WARN, NEAR_LIMIT_HINT.format(mm=cards.marker * 1000)
    else:
        st, hint = PASS, ""
    out.append(
        Verdict(
            "marker size",
            st,
            f"smallest marker edge {m_min:.0f} px (min {cards.min_px:.0f}{band}), {cards.name} sheet",
            hint,
        )
    )
    cell_px = []
    for i in range(9):
        cx, cy, _ = board_frame.cell_in_board(i)
        cq = square(cx, cy, board_frame.PITCH / 2)
        cell_px.append(_edge_px(project(cq, k, dist, t_cam_board)[0]))
    c_min = min(cell_px)
    out.append(
        Verdict(
            "cell size",
            PASS if c_min >= MIN_CELL_PX else FAIL,
            f"smallest cell edge {c_min:.0f} px, "
            f"{c_min / (board_frame.PITCH * 1000):.2f} px/mm (min {MIN_CELL_PX:.0f} px)",
            "lower the camera or bring it closer to the board",
        )
    )

    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    cards_px: dict[int, np.ndarray] = {}
    glare: dict[int, float] = {}
    for i, q in card_quads(cards).items():
        px, d = project(q, k, dist, t_cam_board)
        cards_px[i] = px
        if not out_of_view(px, d, size):
            glare[i] = glare_share(grey, px)
    hot = [i for i, g in glare.items() if g > MAX_GLARE]
    shares = ", ".join(f"{i}: {g:.1%}" for i, g in sorted(glare.items()))
    out.append(
        Verdict(
            "glare",
            WARN if hot else PASS,
            f"saturated share per card {shares} (max {MAX_GLARE:.0%})",
            f"card {', '.join(map(str, hot))} blown out: tilt the camera 3 to 5 deg "
            "to move the light's reflection off it, or lower the exposure",
        )
    )

    view = BoardView(
        board=project(board, k, dist, t_cam_board)[0],
        margin=cv2.convexHull(margin_px.astype(np.float32)).reshape(-1, 2),
        staging=staging_px,
        cards=cards_px,
        glare=glare,
    )
    return out, view


def annotate_board(
    frame: np.ndarray, verdicts: Sequence[Verdict], view: BoardView
) -> np.ndarray:
    img = frame.copy()

    def poly(p: np.ndarray, colour: tuple[int, int, int], t: int = 2) -> None:
        cv2.polylines(img, [np.round(p).astype(np.int32)], True, colour, t)

    poly(view.margin, (0, 200, 255))
    poly(view.board, (0, 255, 0))
    for n, p in enumerate(view.staging, start=1):
        poly(p, (255, 200, 0))
        c = p.mean(axis=0)
        cv2.putText(
            img,
            str(n),
            (int(c[0]) - 5, int(c[1]) + 5),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.5,
            (255, 200, 0),
            2,
        )
    for i, p in view.cards.items():
        hot = view.glare.get(i, 0.0) > MAX_GLARE
        poly(p, (0, 0, 255) if hot else (0, 255, 0), 1)
    _text_block(img, verdicts)
    return img


def _text_block(img: np.ndarray, verdicts: Sequence[Verdict]) -> None:
    colours = {
        PASS: (0, 200, 0),
        WARN: (0, 200, 255),
        FAIL: (0, 0, 255),
        SKIP: (200, 200, 200),
    }
    for n, v in enumerate(verdicts):
        y = 22 + 20 * n
        text = f"{v.status} {v.check}: {v.detail}"
        (tw, _), _ = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(img, (6, y - 15), (14 + tw, y + 5), (0, 0, 0), -1)
        cv2.putText(
            img, text, (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colours[v.status], 1
        )


# ----------------------------------------------------------------- social

# The player sits or stands in front of the laptop, about 0.6 to 1.0 m away.
NEAR, FAR = 0.6, 1.0
STATIONS = (FAR, NEAR)
# YuNet finds faces down to about 10 px; 20 px at the far station leaves room
# for a person turned a little or a dim room.
MIN_FACE_PX = 20.0
# Shoulders plus some room (0.5 m) at the near station must fit across.
TORSO_WIDTH_M = 0.5
DISTANCE_TOLERANCE = 0.35  # estimate within 35 % of where the person stands
MAX_FACE_ABOVE_DEG = 20.0  # face this far above the axis: camera below eye level
MAX_FACE_BELOW_DEG = 30.0  # this far below: camera far above eye level

Box = tuple[float, float, float, float]  # x, y, w, h in px
# Pose: (left shoulder, right shoulder, left hip, right hip) seen, or None
# when no pose model is available.
Torso = tuple[bool, bool, bool, bool] | None


def hfov_deg(fx: float, width: int) -> float:
    return math.degrees(2 * math.atan(width / 2 / fx))


def social_static(fx: float, width: int) -> list[Verdict]:
    fov = hfov_deg(fx, width)
    need = math.degrees(2 * math.atan(TORSO_WIDTH_M / 2 / NEAR))
    far = fx * FACE_WIDTH_M / FAR
    return [
        Verdict(
            "field of view",
            PASS if fov >= need else FAIL,
            f"{fov:.0f} deg across (min {need:.0f} to fit a torso at "
            f"{NEAR} m), fx {fx:.0f} px",
            "use a wider camera, or set it further back from the operator",
        ),
        Verdict(
            "far face",
            PASS if far >= MIN_FACE_PX else FAIL,
            f"a face at {FAR:g} m is {far:.0f} px wide (min {MIN_FACE_PX:.0f})",
            "use a higher resolution or a narrower lens",
        ),
    ]


def station_checks(
    target_m: float,
    boxes: Sequence[Box],
    size: tuple[int, int],
    fx: float,
    torso: Torso = None,
) -> list[Verdict]:
    """One guided station: the person stands about `target_m` from the camera."""
    tag = f"@{target_m:g} m"
    if not boxes:
        return [
            Verdict(
                f"face {tag}",
                FAIL,
                "no face found",
                "face the camera; check the light and that nothing (robot base, "
                "table) is between camera and person",
            )
        ]
    x, y, w, h = max(boxes, key=lambda b: b[2])
    est = distance_from_width(w, fx)
    off = abs(est - target_m) / target_m
    out = [
        Verdict(
            f"face {tag}",
            PASS if off <= DISTANCE_TOLERANCE else WARN,
            f"{w:.0f} px wide, about {est:.2f} m",
            f"if the person really is at {target_m:g} m, set fx in ~/.hri/macro.json "
            f"to {fx * est / target_m:.0f}",
        )
    ]
    sw, sh = size
    cut = [
        side
        for side, bad in (
            ("left", x < 1),
            ("right", x + w > sw - 1),
            ("top", y < 1),
            ("bottom", y + h > sh - 1),
        )
        if bad
    ]
    out.append(
        Verdict(
            f"in frame {tag}",
            FAIL if cut else PASS,
            "whole face in the picture"
            if not cut
            else f"cut at the {' and '.join(cut)}",
            "turn the camera toward the person, or move it back",
        )
    )
    if target_m >= FAR:
        cy = sh / 2
        above = math.degrees(math.atan((cy - (y + h / 2)) / fx))
        st = PASS
        hint = ""
        if above > MAX_FACE_ABOVE_DEG:
            st, hint = WARN, "camera below eye level: raise it or tilt it up"
        elif above < -MAX_FACE_BELOW_DEG:
            st, hint = WARN, "camera far above eye level: lower it or tilt it down"
        out.append(
            Verdict(
                f"eye level {tag}",
                st,
                f"face {abs(above):.0f} deg {'above' if above >= 0 else 'below'} the axis",
                hint,
            )
        )
    if torso is None:
        out.append(Verdict(f"torso {tag}", SKIP, "no pose model (mediapipe)"))
    else:
        shoulders = torso[0] and torso[1]
        hips = torso[2] and torso[3]
        need_hips = target_m >= FAR
        good = shoulders and (hips or not need_hips)
        seen = "shoulders" if shoulders else "no shoulders"
        seen += ", hips" if hips else ", no hips"
        out.append(
            Verdict(
                f"torso {tag}",
                PASS if good else WARN,
                seen,
                "something hides the body (robot base, table edge): raise the "
                "camera or move it to the side",
            )
        )
    return out


def _widest(boxes: Sequence[Box]) -> float:
    return max((b[2] for b in boxes), default=0.0)


@dataclass
class Station:
    target_m: float
    frame: np.ndarray | None
    verdicts: list[Verdict]
    boxes: list[Box] = field(default_factory=list)


def social_session(
    grab: Callable[[], np.ndarray | None],
    ask: Callable[[str], None],
    faces: Callable[[np.ndarray], Sequence[Box]],
    fx: float,
    torso: Callable[[np.ndarray], Torso] | None = None,
    stations: Sequence[float] = STATIONS,
    frames_per_station: int = 5,
) -> list[Station]:
    """Ask the person to each station in turn and check what the camera sees.
    Of several frames, the one with the widest face counts."""
    out = []
    for target in stations:
        ask(f"Stand about {target:g} m from the social camera, facing it.")
        best: tuple[np.ndarray | None, list[Box]] = (None, [])
        for _ in range(frames_per_station):
            f = grab()
            if f is None:
                continue
            b = list(faces(f))
            if best[0] is None or _widest(b) > _widest(best[1]):
                best = (f, b)
        f, b = best
        if f is None:
            out.append(
                Station(
                    target,
                    None,
                    [
                        Verdict(
                            f"frames @{target:g} m", FAIL, "no frames from the camera"
                        )
                    ],
                )
            )
            continue
        size = (f.shape[1], f.shape[0])
        t = torso(f) if torso is not None else None
        out.append(Station(target, f, station_checks(target, b, size, fx, t), b))
    return out


def _cut(box: Box, size: tuple[int, int]) -> bool:
    x, y, w, h = box
    return x < 1 or y < 1 or x + w > size[0] - 1 or y + h > size[1] - 1


def social_results(stations: Sequence[Station], fx: float, width: int) -> dict:
    """What `camcheck social` measured, for ~/.hri/camcheck_social.json.
    Per station: the widest face, the distance it gives with `fx`, and the fx
    that would have given the station distance (fx_est)."""
    rows = []
    for s in stations:
        row: dict = {"target_m": s.target_m, "face_px": None}
        if s.frame is not None and s.boxes:
            box = max(s.boxes, key=lambda b: b[2])
            w = box[2]
            row |= {
                "face_px": round(w, 1),
                "distance_m": round(distance_from_width(w, fx), 3),
                    "fx_est": round(w * s.target_m / FACE_WIDTH_M, 1),
                "cut": _cut(box, (s.frame.shape[1], s.frame.shape[0])),
            }
        rows.append(row)
    return {"fx": fx, "width": width, "face_width_m": FACE_WIDTH_M, "stations": rows}


# Station estimates of fx that disagree with their median by more than this
# are left out: a person not where asked, or a face turned away.
FX_SPREAD = 0.25


def fx_from_results(results: dict) -> tuple[float, list[float]]:
    """Median fx_est over the stations whose face was found whole; and the
    estimates used. SystemExit when none is usable."""
    est = [
        float(r["fx_est"])
        for r in results.get("stations", [])
        if r.get("fx_est") and not r.get("cut")
    ]
    if not est:
        raise SystemExit("no station with a whole face: run camcheck.py social again")
    mid = float(np.median(est))
    used = [e for e in est if abs(e - mid) <= FX_SPREAD * mid]
    return float(np.median(used)), used


def annotate_social(
    stations: Sequence[Station], boxes: Sequence[Sequence[Box]]
) -> np.ndarray:
    tiles: list[np.ndarray] = []
    for st, bs in zip(stations, boxes, strict=True):
        if st.frame is None:
            tiles.append(np.zeros((360, 640, 3), np.uint8))
            continue
        img = st.frame.copy()
        for x, y, w, h in bs:
            cv2.rectangle(
                img, (int(x), int(y)), (int(x + w), int(y + h)), (0, 255, 0), 2
            )
        _text_block(img, st.verdicts)
        tiles.append(cv2.resize(img, (640, round(640 * img.shape[0] / img.shape[1]))))
    hmax = max(t.shape[0] for t in tiles)
    tiles = [
        cv2.copyMakeBorder(t, 0, hmax - t.shape[0], 0, 0, cv2.BORDER_CONSTANT)
        for t in tiles
    ]
    return np.hstack(tiles)
