#!/usr/bin/env python3
"""The casino board: the v2 sheet's geometry (make_board_a3.py) dressed as a
casino table, with 27 mm markers and five staging spots.

    make_board_casino.py                  docs/markers/board_casino_a3.pdf and .png
    make_board_casino.py --paper a2       docs/markers/board_casino_a2.pdf and .png
    make_board_casino.py --pdf PATH --png PATH --dpi 300 --no-png

Read with HRI_BOARD=casino (board_find.board_profile: the 27 mm marker edge).
Print the PDF at 100 %, "actual size", and check a card's 27 mm black edge
with a ruler. The PNG is the same drawing at 300 dpi (its pHYs chunk
says so); its text is OpenCV's Hershey type, the PDF's Times and Helvetica.

Same as v2: the marker centres (ids 0-3 clockwise from top-left, 220 mm apart),
the 60 mm cells, the 46 mm staging squares at board_frame.STAGING (here 1-5
only) and, on A3, the board's place on the page. Every number comes from
board_find, board_frame and make_board_a3.

The Monte Carlo table: full-bleed baize green (#145A3A, pinstriped) inside a
double gold border, a 56 mm rounded ivory slot per cell (4 mm of felt between
them, a double gold frame, gold pips, a 4 mm hairline gold centre tick), the
five staging spots as slim 42 mm ivory slots, each with a 40 mm gold guide
square for the cube, in a "DEALER RESERVE" column behind a double-gold
divider (equal felt both sides of the spots), Roman numerals I-V, the
stacked CASINO / TIC-TAC-ROBERTOE emblem under them, each card on a 43 mm
rounded ivory medallion (8 mm quiet zone) with a gold line, and the top
rim open felt. The board is centred across the page. No ruler and no text
beyond the emblem, the reserve's label and the numerals: check the print with
a ruler on a card's 27 mm black edge (and the 60 mm cell pitch). No red
anywhere, no black inside a slot.

The board camera looks past the far cells and spots onto the felt, where a
red cube's grey is the felt's and a black cube is as dark as dimmed felt:
HRI_BOARD=casino tells vision_state the sheet is felt (board_find profile
`felt`, vision_state.FELT_*), so covered felt counts as change and felt
never votes black (tests/test_casino_board.py: every cell and spot, red and
black, in every light). Vector only: the felt's texture is pinstripes.
"""

from __future__ import annotations

import argparse
import math
import struct
import sys
import zlib
from collections.abc import Iterable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
for _p in (ROOT, ROOT / "ros2_ws/src/hri_tictactoe", Path(__file__).resolve().parent):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))

import cv2  # noqa: E402
import make_board_a3 as mb  # noqa: E402
import numpy as np  # noqa: E402
from hri_tictactoe import board_find  # noqa: E402

from core import board_frame  # noqa: E402

PT = mb.PT
CASINO = board_find.PROFILES["casino"]
MARKER = CASINO.marker_size * 1000  # mm, the black edge (6 modules)
_CFG = board_find.BoardConfig(marker_size=CASINO.marker_size)
MARKER_CENTRES = {i: (c[0] * 1000, c[1] * 1000) for i, c in board_find.marker_centres(_CFG).items()}
PITCH = board_frame.PITCH * 1000
CELL_CENTRES = [tuple(v * 1000 for v in board_frame.cell_in_board(i)[:2]) for i in range(9)]
SPOTS = CASINO.spots  # staging squares 1-5 (Kai has five black cubes)
SPOT_CENTRES = [(x * 1000, y * 1000) for x, y in board_frame.STAGING[:SPOTS]]

# --- layout, board mm ------------------------------------------------------
QUIET = CASINO.quiet * 1000  # ivory round each marker's black border
MEDALLION = MARKER + 2 * QUIET  # the card's ivory medallion, 43 mm
MED_RADIUS = 4.0  # its rounded corners (still QUIET from the black square's corner)
# Its gold line: (offset out, width) mm; 43.8 mm over all. Not slimmer: with a
# 3.5-6 mm quiet zone the board camera lost cards and fitted them over 1 px
# off in noisy light at the lab pose (tests/test_casino_board.py, 2026-12-03).
MED_LINES = ((0.25, 0.3),)
CELL_FRAME = 56.0  # each cell's ivory slot: 4 mm of felt between slots
CELL_RADIUS = 4.0  # its rounded corners
SPOT_IVORY = 40.0  # a staging spot's guide: exactly a 40 mm cube's footprint, a gold hairline
SPOT_W = 0.3  # the guide's line, centred on the 40 mm square
SPOT_SLOT = 42.0  # the ivory slot round it, its gold frame on the edge: 42.8 mm over all
SPOT_RADIUS = 2.0
FRAME_W = 0.8  # a cell's outer gold line, on the slot's edge
INNER_W = 0.4  # its inner gold line, BORDER_IN inside it
BORDER_IN = 2.0
PIP = 2.4  # gold corner pips in each cell slot, mm across
PIP_IN = 4.5  # their centres in from the slot's corner, along each side
TICK = 4.0  # centre ticks, across
TICK_W = 0.25
EDGE = 6.0  # every printed element at least this far inside the page edge
# The table's double gold border, inset from the page edge (centre of each
# line, width), as close to the edge as the printer margin (EDGE) allows.
# The board footprint (the left medallions' gold border to Squares 4 and
# 5's slot frames, 397 mm) is centred on the A3 page (paper_centre).
TABLE_LINES = ((6.3, 0.6), (7.5, 0.3))
CORNER_PIECE = 2.4  # the diamond on each corner of the inner line, mm across
EMBLEM = ("CASINO", "TIC-TAC-ROBERTOE")  # the reserve's stacked emblem, bottom right
EMBLEM_CAP = (3.0, 4.2)  # cap heights, mm
EMBLEM_TRACK = (2.2, 0.5)  # mm between letters
EMBLEM_GAP = 3.2  # mm between the two lines
LABEL_CAP = 3.0  # "DEALER RESERVE" and the numerals
LABEL_TRACK = 0.9
NUMERAL_UP = 5.6  # mm from a spot slot's edge (SPOT_SLOT / 2) to its numeral: clear of a steep view's front box
DIVIDER = ((0.3, -0.6), (0.6, 0.6))  # the arena/reserve divider: (width, offset left of its middle) mm
DECOR_CLEAR = 3.0  # mm between the lab camera's boxes and any decoration

# --- colours (RGB) ----------------------------------------------------------
EMERALD = (0x14, 0x5A, 0x3A)  # baize green: V 90 printed, black by value at the lab's exposure (FELT_*)
STRIPE = (0x17, 0x63, 0x40)  # its pinstripes, a shade lighter
GOLD = (0xC9, 0xA4, 0x5C)
IVORY = (0xF6, 0xF1, 0xE5)  # warm ivory
INK = (0x11, 0x11, 0x11)  # the markers' charcoal black


@dataclass(frozen=True)
class Paper:
    page: tuple[float, float]  # mm, landscape
    centre: tuple[float, float]  # the board centre on the page, mm from the bottom left


def footprint_x() -> tuple[float, float]:
    """The board's printed extent across (board mm): the left medallions'
    outer gold line to the right spots' gold frames."""
    off, w = MED_LINES[-1]
    left = min(x for x, _ in MARKER_CENTRES.values()) - MEDALLION / 2 - off - w / 2
    right = max(x for x, _ in SPOT_CENTRES) + SPOT_SLOT / 2 + FRAME_W / 2
    return left, right


def paper_centre(page: tuple[float, float]) -> tuple[float, float]:
    """The board centre on `page` (mm from the bottom left) that centres
    footprint_x() across it; v2's height (the board is symmetric up-down).
    Not v2's place: the sheet goes down by its cards, not its edges."""
    left, right = footprint_x()
    return (page[0] - (right - left)) / 2 - left, mb.CENTRE[1]


_A3 = Paper(mb.PAGE, paper_centre(mb.PAGE))
PAPERS = {
    "a3": _A3,
    # The A3 sheet's area centred on A2: the same board, more felt round it.
    "a2": Paper(
        (594.0, 420.0),
        ((594.0 - _A3.page[0]) / 2 + _A3.centre[0], (420.0 - _A3.page[1]) / 2 + _A3.centre[1]),
    ),
}

# Type 1 standard fonts: (PDF name, cap height / em, OpenCV Hershey face).
FONTS = {
    "F1": ("Helvetica", 0.718, cv2.FONT_HERSHEY_SIMPLEX),
    "F4": ("Times-Bold", 0.676, cv2.FONT_HERSHEY_TRIPLEX),
    "F5": ("Times-Italic", 0.653, cv2.FONT_HERSHEY_TRIPLEX | cv2.FONT_ITALIC),
}


@dataclass(frozen=True)
class Item:
    """One thing drawn, in board mm. `kind`: felt (the mat and its stripes),
    ivory (the cell and spot slots), marker (the cards on their medallions),
    mark (the slots' gold frames, pips and ticks: inside the camera's boxes
    by design) or decor (everything else: the table border, its corner diamonds,
    the divider, the reserve's label, numerals and emblem)."""

    kind: str
    op: str  # poly (filled), line (stroked), stripe (a felt line), text
    colour: tuple[int, int, int]
    pts: tuple[tuple[float, float], ...] = ()
    width: float = 0.0
    text: str = ""
    cap: float = 0.0  # text cap height, mm
    font: str = "F4"
    name: str = ""
    closed: bool = False

    def text_width(self) -> float:
        """An upper bound of the text's width (mm) in either the PDF or the PNG."""
        if self.font == "F4" and all(c in TIMES_BOLD for c in self.text):
            return times_bold_width(self.text, self.cap)  # the PNG is stretched to it
        em = self.cap / FONTS[self.font][1]
        hershey = _hershey_width(self.text, self.font, self.cap)
        return max(0.8 * em * len(self.text), hershey)

    def bbox(self) -> tuple[float, float, float, float]:
        if self.op == "text":
            (x, y), = self.pts
            return x, y - 0.25 * self.cap, x + self.text_width(), y + 1.05 * self.cap
        xs = [p[0] for p in self.pts]
        ys = [p[1] for p in self.pts]
        h = self.width / 2
        return min(xs) - h, min(ys) - h, max(xs) + h, max(ys) + h

    def boxes(self) -> list[tuple[float, float, float, float]]:
        """Bounding boxes of the ink: one per segment of a line, else bbox()."""
        if self.op not in ("line", "rect", "stripe"):
            return [self.bbox()]
        pts = list(self.pts) + ([self.pts[0]] if self.closed else [])
        h = self.width / 2
        return [
            (min(a[0], b[0]) - h, min(a[1], b[1]) - h, max(a[0], b[0]) + h, max(a[1], b[1]) + h)
            for a, b in zip(pts, pts[1:], strict=False)
        ]


def _hershey_cap(font: str) -> float:
    """Ink height of "H" at OpenCV font scale 1, px."""
    img = np.zeros((80, 80), np.uint8)
    cv2.putText(img, "H", (10, 60), FONTS[font][2], 1.0, 255, 1, cv2.LINE_8)
    rows = np.nonzero(img.any(axis=1))[0]
    return float(rows.max() - rows.min() + 1)


def _hershey_width(text: str, font: str, cap: float) -> float:
    (w, _), _ = cv2.getTextSize(text, FONTS[font][2], 1.0, 1)
    return w * cap / _hershey_cap(font)


# ----------------------------------------------------------------- shapes


def _square(cx: float, cy: float, side: float) -> tuple[tuple[float, float], ...]:
    h = side / 2
    return ((cx - h, cy - h), (cx + h, cy - h), (cx + h, cy + h), (cx - h, cy + h))


def _rect(x0: float, y0: float, x1: float, y1: float) -> tuple[tuple[float, float], ...]:
    return ((x0, y0), (x1, y0), (x1, y1), (x0, y1))


def _rounded(cx: float, cy: float, side: float, r: float, n: int = 8) -> tuple[tuple[float, float], ...]:
    """A square of `side` mm centred on (cx, cy) with corners rounded to `r`."""
    h = side / 2
    return _rounded_box(cx - h, cy - h, cx + h, cy + h, r, n)


def _rounded_box(
    x0: float, y0: float, x1: float, y1: float, r: float | tuple[float, ...], n: int = 8
) -> tuple[tuple[float, float], ...]:
    """The box (x0, y0)-(x1, y1) with corners rounded to `r`, counter-clockwise
    from the bottom-right corner; `r` one radius or one per corner (that order)."""
    rs = (r,) * 4 if isinstance(r, (int, float)) else tuple(r)
    pts = []
    signs = ((1, -1), (1, 1), (-1, 1), (-1, -1))
    for k, ((sx, sy), rr) in enumerate(zip(signs, rs, strict=True)):
        cx = (x1 if sx > 0 else x0) - sx * rr
        cy = (y1 if sy > 0 else y0) - sy * rr
        a0 = -math.pi / 2 + k * math.pi / 2
        for j in range(n + 1):
            a = a0 + (math.pi / 2) * j / n
            pts.append((cx + rr * math.cos(a), cy + rr * math.sin(a)))
    return tuple(pts)


CARD_GAP = 3.0  # felt kept round every card's white square


def slot_radii(i: int) -> tuple[float, float, float, float]:
    """Cell i's corner radii (bottom-right, top-right, top-left, bottom-left):
    CELL_RADIUS, rounded further where a card's medallion lies just beyond
    the corner, so CARD_GAP stays between them."""
    x0, y0, x1, y1 = slot_box(i)
    half = MEDALLION / 2
    out = []
    for sx, sy in ((1, -1), (1, 1), (-1, 1), (-1, -1)):
        px, py = (x1 if sx > 0 else x0), (y1 if sy > 0 else y0)
        r = CELL_RADIUS
        for mx, my in MARKER_CENTRES.values():
            if (mx - px) * sx <= 0 or (my - py) * sy <= 0:
                continue  # not beyond this corner
            qx, qy = mx - sx * half, my - sy * half  # the card's near corner
            while math.hypot(qx - (px - sx * r), qy - (py - sy * r)) - r < CARD_GAP and r < 20:
                r += 0.5
        out.append(r)
    return out[0], out[1], out[2], out[3]


def slot_box(i: int, inset: float = 0.0) -> tuple[float, float, float, float]:
    """Cell i's ivory slot (x0, y0, x1, y1): the CELL_FRAME square, `inset` mm inside its edge."""
    cx, cy = CELL_CENTRES[i]
    h = CELL_FRAME / 2 - inset
    return cx - h, cy - h, cx + h, cy + h

def _circle(cx: float, cy: float, r: float, n: int = 48) -> tuple[tuple[float, float], ...]:
    return tuple((cx + r * math.cos(2 * math.pi * k / n), cy + r * math.sin(2 * math.pi * k / n)) for k in range(n))


def _heart(cx: float, cy: float, size: float, up: bool = False) -> tuple[tuple[float, float], ...]:
    """A heart `size` mm tall centred on (cx, cy); `up`: point up (a spade's blade)."""
    pts = []
    for k in range(72):
        t = 2 * math.pi * k / 72
        x = 16 * math.sin(t) ** 3
        y = 13 * math.cos(t) - 5 * math.cos(2 * t) - 2 * math.cos(3 * t) - math.cos(4 * t)
        pts.append((x, y))
    ys = [p[1] for p in pts]
    s = size / (max(ys) - min(ys))
    mid = (max(ys) + min(ys)) / 2
    sign = -1 if up else 1
    return tuple((cx + x * s, cy + sign * (y - mid) * s) for x, y in pts)


def _stem(cx: float, cy: float, size: float) -> tuple[tuple[float, float], ...]:
    """The flared foot of a spade or club, below (cx, cy)."""
    return ((cx - 0.06 * size, cy), (cx + 0.06 * size, cy), (cx + 0.22 * size, cy - 0.45 * size), (cx - 0.22 * size, cy - 0.45 * size))


def suit(name: str, cx: float, cy: float, size: float, colour: tuple[int, int, int], kind: str = "decor") -> list[Item]:
    """A card suit `size` mm tall as filled polygons (no font needed)."""
    tag = f"suit {name}"
    if name == "heart":
        return [Item(kind, "poly", colour, _heart(cx, cy, size), name=tag)]
    if name == "diamond":
        pts = []
        for k in range(4):
            a0 = math.pi / 2 * k
            for j in range(12):  # slightly concave sides
                t = j / 12
                x0, y0 = math.cos(a0) * 0.38 * size, math.sin(a0) * 0.5 * size
                x1, y1 = math.cos(a0 + math.pi / 2) * 0.38 * size, math.sin(a0 + math.pi / 2) * 0.5 * size
                bow = 0.88 + 0.12 * abs(2 * t - 1)
                pts.append((cx + (x0 + (x1 - x0) * t) * bow, cy + (y0 + (y1 - y0) * t) * bow))
        return [Item(kind, "poly", colour, tuple(pts), name=tag)]
    if name == "spade":
        blade = _heart(cx, cy + 0.12 * size, 0.78 * size, up=True)
        return [Item(kind, "poly", colour, blade, name=tag), Item(kind, "poly", colour, _stem(cx, cy - 0.1 * size, size), name=tag)]
    if name == "club":
        r = 0.2 * size
        return [
            Item(kind, "poly", colour, _circle(cx, cy + 0.24 * size, r), name=tag),
            Item(kind, "poly", colour, _circle(cx - 0.22 * size, cy - 0.06 * size, r), name=tag),
            Item(kind, "poly", colour, _circle(cx + 0.22 * size, cy - 0.06 * size, r), name=tag),
            Item(kind, "poly", colour, _rect(cx - 0.07 * size, cy - 0.15 * size, cx + 0.07 * size, cy + 0.2 * size), name=tag),
            Item(kind, "poly", colour, _stem(cx, cy - 0.08 * size, size), name=tag),
        ]
    raise ValueError(name)


# ------------------------------------------------------------------ scene


def page_box(paper: str) -> tuple[float, float, float, float]:
    """The page in board mm."""
    p = PAPERS[paper]
    return -p.centre[0], -p.centre[1], p.page[0] - p.centre[0], p.page[1] - p.centre[1]


def _marker(mid: int) -> list[Item]:
    """The card's rounded ivory medallion (its QUIET zone) with a double gold
    border, the charcoal square and its ivory modules as runs (touching dark
    rectangles leave seams in print), as make_board_a3."""
    mx, my = MARKER_CENTRES[mid]
    out = []
    for off, w in MED_LINES:
        side = MEDALLION + 2 * off
        out.append(Item("marker", "line", GOLD, _rounded(mx, my, side, MED_RADIUS + off), w, name=f"medallion {mid}", closed=True))
    out.append(Item("marker", "poly", IVORY, _rounded(mx, my, MEDALLION, MED_RADIUS), name=f"quiet {mid}"))
    out.append(Item("marker", "poly", INK, _square(mx, my, MARKER), name=f"marker {mid}"))
    s = MARKER / 6
    x0, top = mx - MARKER / 2, my + MARKER / 2
    for r, row in enumerate(mb.modules(mid, False)):
        c = 0
        while c < 6:
            if row[c]:
                c += 1
                continue
            end = c
            while end < 6 and not row[end]:
                end += 1
            y = top - (r + 1) * s
            out.append(Item("marker", "poly", IVORY, _rect(x0 + c * s, y, x0 + end * s, y + s), name=f"module {mid}"))
            c = end
    return out


def _stripes(paper: str, step: float = 4.0, width: float = 0.25) -> list[Item]:
    """Fine diagonal pinstripes both ways over the whole page (the ivory
    covers them where it lies)."""
    x0, y0, x1, y1 = page_box(paper)
    out = []
    k = math.floor((x0 + y0) / step)
    while k * step <= x1 + y1:
        c = k * step  # x + y = c
        out.append(Item("felt", "stripe", STRIPE, ((c - y0, y0), (c - y1, y1)), width))
        k += 1
    k = math.floor((x0 - y1) / step)
    while k * step <= x1 - y0:
        c = k * step  # x - y = c
        out.append(Item("felt", "stripe", STRIPE, ((c + y0, y0), (c + y1, y1)), width))
        k += 1
    return out


def scene(paper: str = "a3") -> list[Item]:
    """Everything on the sheet, in drawing order, board mm."""
    if paper not in PAPERS:
        raise ValueError(f"paper {paper!r}: one of {', '.join(PAPERS)}")
    px0, py0, px1, py1 = page_box(paper)
    items: list[Item] = [Item("felt", "poly", EMERALD, _rect(px0, py0, px1, py1), name="felt")]
    items += _stripes(paper)
    # The nine cells: an ivory slot each with a double gold frame, gold pips
    # in its corners and thin gold centre ticks for touch-offs.
    for i, (cx, cy) in enumerate(CELL_CENTRES):
        radii = slot_radii(i)
        outline = _rounded_box(*slot_box(i), radii)
        items.append(Item("ivory", "poly", IVORY, outline, name=f"slot {i}"))
        items.append(Item("mark", "line", GOLD, outline, FRAME_W, name=f"cell {i}", closed=True))
        inner = _rounded_box(*slot_box(i, BORDER_IN), tuple(r - BORDER_IN for r in radii))
        items.append(Item("mark", "line", GOLD, inner, INNER_W, name=f"cell {i} in", closed=True))
        bx0, by0, bx1, by1 = slot_box(i)
        for (sx, sy), r in zip(((1, -1), (1, 1), (-1, 1), (-1, -1)), radii, strict=True):
            # The pip PIP_IN in from the corner, or in from a wider rounding.
            d = PIP_IN if r == CELL_RADIUS else r - (r - BORDER_IN - PIP) / math.sqrt(2)
            px_, py_ = (bx1 if sx > 0 else bx0) - sx * d, (by1 if sy > 0 else by0) - sy * d
            items += suit("diamond", px_, py_, PIP, GOLD, kind="mark")
        a = TICK / 2
        items.append(Item("mark", "line", GOLD, ((cx - a, cy), (cx + a, cy)), TICK_W, name=f"tick {i}"))
        items.append(Item("mark", "line", GOLD, ((cx, cy - a), (cx, cy + a)), TICK_W, name=f"tick {i}"))
    # Five staging spots: a slim rounded ivory slot with a gold frame, and
    # inside it the 40 mm guide (a gold hairline square, where the cube goes):
    # the frame and the guide make its double gold line.
    for n, (sx, sy) in enumerate(SPOT_CENTRES, start=1):
        outline = _rounded(sx, sy, SPOT_SLOT, SPOT_RADIUS)
        items.append(Item("ivory", "poly", IVORY, outline, name=f"spot slot {n}"))
        items.append(Item("mark", "line", GOLD, outline, FRAME_W, name=f"spot {n}", closed=True))
        items.append(Item("mark", "line", GOLD, _square(sx, sy, SPOT_IVORY), SPOT_W, name=f"spot {n} guide", closed=True))
    # The cards last, on their medallions.
    for mid in MARKER_CENTRES:
        items += _marker(mid)
    items += _title(paper)
    return items


# Times-Bold advance widths (Adobe AFM, 1/1000 em), so the PDF text is
# placed letter by letter (tracked) and the PNG's stretched to the same width.
TIMES_BOLD = {
    " ": 250, "'": 333, "-": 333, "A": 722, "B": 667, "C": 722, "D": 722, "E": 667,
    "I": 389, "L": 667, "N": 722, "O": 778, "R": 722, "S": 556, "T": 667, "V": 722,
}  # fmt: skip


def times_bold_width(text: str, cap: float) -> float:
    """The PDF width (mm) of `text` in Times-Bold at cap height `cap`."""
    return sum(TIMES_BOLD[c] for c in text) / 1000 * cap / FONTS["F4"][1]


def tracked(text: str, cap: float, track: float) -> float:
    """The width (mm) of `text` set letter by letter `track` mm apart."""
    return sum(times_bold_width(c, cap) for c in text) + track * (len(text) - 1)


def _letters(text: str, x: float, y: float, cap: float, track: float, name: str) -> list[Item]:
    """`text` in gold Times-Bold from (x, y) on its baseline, one Item a
    letter, `track` mm apart (spaces only advance)."""
    out = []
    for c in text:
        if c != " ":
            out.append(Item("decor", "text", GOLD, ((x, y),), text=c, cap=cap, font="F4", name=name))
        x += times_bold_width(c, cap) + track
    return out


NUMERALS = ("I", "II", "III", "IV", "V")


def _diamond_outline(cx: float, cy: float, w: float, h: float, width: float, name: str) -> Item:
    return Item("decor", "line", GOLD, ((cx, cy - h / 2), (cx + w / 2, cy), (cx, cy + h / 2), (cx - w / 2, cy)), width, name=name, closed=True)


def _title(paper: str) -> list[Item]:
    """The table's double gold border with a diamond on each corner, the
    divider to the DEALER RESERVE, its label and numerals, and the emblem
    under it: all gold lines and letters on the felt, no filled shapes (a
    filled shape framed by felt read as a ghost ArUco id), EDGE inside the
    page. The top rim stays open felt."""
    out: list[Item] = []
    x0, y0, x1, y1 = page_box(paper)
    for off, w in TABLE_LINES:
        out.append(Item("decor", "line", GOLD, _rect(x0 + off, y0 + off, x1 - off, y1 - off), w, name="table", closed=True))
    # A diamond on each corner of the inner line.
    off = TABLE_LINES[-1][0]
    for cx, cy in ((x0 + off, y0 + off), (x1 - off, y0 + off), (x0 + off, y1 - off), (x1 - off, y1 - off)):
        out.append(_diamond_outline(cx, cy, CORNER_PIECE, CORNER_PIECE, 0.4, "corner"))
    # The DEALER RESERVE column: as much felt from the divider's ink to
    # Squares 1-3's frames as from Squares 4-5's frames to the inner border
    # line. The divider, a vertical double gold line, runs from the top
    # cards' top edge to the bottom cards' bottom edge, a diamond at each end.
    left_col = min(x for x, _ in SPOT_CENTRES) - SPOT_SLOT / 2 - FRAME_W / 2
    pad = (x1 - TABLE_LINES[-1][0] - TABLE_LINES[-1][1] / 2) - footprint_x()[1]
    reach = max(-d + w / 2 for w, d in DIVIDER)  # the divider's ink right of its middle
    xm = left_col - pad - reach
    top = max(y for _, y in MARKER_CENTRES.values()) + MEDALLION / 2
    for w, d in DIVIDER:
        out.append(Item("decor", "line", GOLD, ((xm - d, -top), (xm - d, top)), w, name="divider"))
    for y in (-top - 2.0, top + 2.0):
        out.append(_diamond_outline(xm, y, 2.4, 3.0, 0.3, "divider"))
    cols = sorted({x for x, _ in SPOT_CENTRES})
    mid = (cols[0] + cols[-1]) / 2  # the reserve's axis, between columns I-III and IV-V
    label = "DEALER RESERVE"
    numeral_top = max(y for _, y in SPOT_CENTRES) + SPOT_SLOT / 2 + NUMERAL_UP + 1.05 * LABEL_CAP
    base = numeral_top + 2.5 + 0.25 * LABEL_CAP  # above the numerals I and IV, under the border
    out += _letters(label, mid - tracked(label, LABEL_CAP, LABEL_TRACK) / 2, base, LABEL_CAP, LABEL_TRACK, "panel label")
    for n, (sx, sy) in zip(NUMERALS, SPOT_CENTRES, strict=True):
        w = tracked(n, LABEL_CAP, 1.0)
        out += _letters(n, sx - w / 2, sy + SPOT_SLOT / 2 + NUMERAL_UP, LABEL_CAP, 1.0, f"numeral {n}")
    # The emblem in the pocket under the reserve, on its axis: CASINO in
    # small tracked capitals between hairline rules with diamond pips, over
    # TIC-TAC-ROBERTOE; centred up-down between Square 3's slot and the
    # bottom cards' edge.
    low = min(y for _, y in SPOT_CENTRES) - SPOT_SLOT / 2 - FRAME_W / 2
    bottom = -top - MED_LINES[-1][0] - MED_LINES[-1][1] / 2
    height = EMBLEM_CAP[0] + EMBLEM_GAP + EMBLEM_CAP[1]
    base0 = (low + bottom) / 2 + height / 2 - EMBLEM_CAP[0]
    base1 = base0 - EMBLEM_GAP - EMBLEM_CAP[1]
    w0 = tracked(EMBLEM[0], EMBLEM_CAP[0], EMBLEM_TRACK[0])
    w1 = tracked(EMBLEM[1], EMBLEM_CAP[1], EMBLEM_TRACK[1])
    out += _letters(EMBLEM[0], mid - w0 / 2, base0, EMBLEM_CAP[0], EMBLEM_TRACK[0], "emblem casino")
    out += _letters(EMBLEM[1], mid - w1 / 2, base1, EMBLEM_CAP[1], EMBLEM_TRACK[1], "emblem title")
    ym = base0 + EMBLEM_CAP[0] / 2
    for sgn in (-1, 1):
        a, b = mid + sgn * (w0 / 2 + 4.0), mid + sgn * (w1 / 2)
        out.append(Item("decor", "line", GOLD, ((a, ym), (b - sgn * 3.0, ym)), 0.25, name="emblem rule"))
        out.append(_diamond_outline(b - sgn * 1.5, ym, 1.8, 2.4, 0.25, "emblem rule"))
    return out


# -------------------------------------------------------------------- PDF


def _rgb(c: tuple[int, int, int]) -> str:
    return " ".join(f"{v / 255:.4f}" for v in c)


def _esc(text: str) -> str:
    return text.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")


def content(paper: str = "a3") -> str:
    """The page's content stream (points from the bottom-left corner)."""
    cx, cy = PAPERS[paper].centre
    ops: list[str] = []

    def f(v: float) -> str:
        return f"{v * PT:.4f}"

    def xy(p: tuple[float, float]) -> str:
        return f"{f(cx + p[0])} {f(cy + p[1])}"

    last_fill: str | None = None
    last_stroke: str | None = None
    for it in scene(paper):
        col = _rgb(it.colour)
        black = it.op == "poly" and it.colour == (0, 0, 0)  # pure black as "0 g"; the cards are INK
        if black:
            last_fill = "black"  # "0 g" goes on the marker's own line
        elif it.op in ("poly", "text"):
            if col != last_fill:
                ops.append(f"{col} rg")
                last_fill = col
        elif col != last_stroke:
            ops.append(f"{col} RG")
            last_stroke = col
        if it.op == "poly":
            if len(it.pts) == 4 and it.pts[0][1] == it.pts[1][1] and it.pts[1][0] == it.pts[2][0]:
                (x0, y0), (x1, _), (_, y1) = it.pts[0], it.pts[1], it.pts[2]
                ops.append(f"{'0 g ' if black else ''}{f(cx + x0)} {f(cy + y0)} {f(x1 - x0)} {f(y1 - y0)} re f")
            else:
                path = " ".join(f"{xy(p)} {'m' if k == 0 else 'l'}" for k, p in enumerate(it.pts))
                ops.append(f"{path} h f")
        elif it.op == "rect":
            (x0, y0), (x1, _), (_, y1) = it.pts[0], it.pts[1], it.pts[2]
            ops.append(f"{f(it.width)} w 0 J 0 j {f(cx + x0)} {f(cy + y0)} {f(x1 - x0)} {f(y1 - y0)} re S")
        elif it.op in ("line", "stripe"):
            path = " ".join(f"{xy(p)} {'m' if k == 0 else 'l'}" for k, p in enumerate(it.pts))
            ops.append(f"{f(it.width)} w 0 J 0 j {path}{' h' if it.closed else ''} S")
        elif it.op == "text":
            (x, y), = it.pts
            size = it.cap / FONTS[it.font][1] * PT
            ops.append(f"BT /{it.font} {size:.3f} Tf {xy((x, y))} Td ({_esc(it.text)}) Tj ET")
    return "\n".join(ops) + "\n"


def pdf_bytes(paper: str = "a3") -> bytes:
    return mb.pdf(content(paper), PAPERS[paper].page, {k: v[0] for k, v in FONTS.items()})


# -------------------------------------------------------------------- PNG


def to_px(paper: str, x: float, y: float, dpi: float = 300) -> tuple[float, float]:
    """Board mm to PNG pixel coordinates (pixel centres at integers)."""
    p = PAPERS[paper]
    s = dpi / 25.4
    return (p.centre[0] + x) * s - 0.5, (p.page[1] - p.centre[1] - y) * s - 0.5


def bgr(c: tuple[int, int, int]) -> tuple[int, int, int]:
    return c[2], c[1], c[0]


def _inset(pts: np.ndarray, d: float) -> np.ndarray:
    """The polygon `pts` (px) moved `d` px inward at every vertex (mitred,
    the mitre capped at 2 d for sharp points)."""
    area = 0.5 * float(np.sum(pts[:, 0] * np.roll(pts[:, 1], -1) - np.roll(pts[:, 0], -1) * pts[:, 1]))
    sign = 1.0 if area > 0 else -1.0
    out = pts.copy()
    n = len(pts)
    for i in range(n):
        normals = []
        for a, b in ((pts[i - 1], pts[i]), (pts[i], pts[(i + 1) % n])):
            e = b - a
            ln = float(np.hypot(*e)) or 1.0
            normals.append(sign * np.array([-e[1], e[0]]) / ln)
        m = normals[0] + normals[1]
        lm = float(np.hypot(*m))
        if lm < 1e-9:
            continue
        cos = float(normals[0] @ m) / lm
        out[i] = pts[i] + m / lm * d / max(cos, 0.5)
    return out


def _fill(img: np.ndarray, pts: Iterable[tuple[float, float]], colour: tuple[int, int, int]) -> None:
    """Fill the pixels whose centres lie inside `pts` (px). OpenCV fills
    from round(x0) to round(x1) inclusive, half a pixel more each side, so
    the polygon goes in half a pixel first; LINE_AA would grow it again."""
    a = _inset(np.array(list(pts), np.float64), 0.5)
    cv2.fillPoly(img, [np.round(a * 16).astype(np.int32)], bgr(colour), lineType=cv2.LINE_8, shift=4)


def _segment(a: tuple[float, float], b: tuple[float, float], w: float, square: bool) -> list[tuple[float, float]]:
    dx, dy = b[0] - a[0], b[1] - a[1]
    n = math.hypot(dx, dy) or 1.0
    ux, uy = dx / n, dy / n
    nx, ny = -uy * w / 2, ux * w / 2
    e = w / 2 if square else 0.0  # a mitred corner's overlap
    a2 = (a[0] - ux * e, a[1] - uy * e)
    b2 = (b[0] + ux * e, b[1] + uy * e)
    return [(a2[0] + nx, a2[1] + ny), (b2[0] + nx, b2[1] + ny), (b2[0] - nx, b2[1] - ny), (a2[0] - nx, a2[1] - ny)]


def png_image(paper: str = "a3", dpi: float = 300) -> np.ndarray:
    """The sheet as a BGR image at `dpi`."""
    p = PAPERS[paper]
    s = dpi / 25.4
    w, h = round(p.page[0] * s), round(p.page[1] * s)
    img = np.zeros((h, w, 3), np.uint8)

    def px(q: tuple[float, float]) -> tuple[float, float]:
        return to_px(paper, q[0], q[1], dpi)

    for it in scene(paper):
        if it.op == "poly":
            _fill(img, map(px, it.pts), it.colour)
        elif it.op in ("line", "stripe", "rect"):
            pts = list(it.pts) + ([it.pts[0]] if it.closed else [])
            joined = it.closed and len(pts) > 2
            for a, b in zip(pts, pts[1:], strict=False):
                _fill(img, map(px, _segment(a, b, it.width, joined)), it.colour)
        elif it.op == "text":
            _text(img, it, px((it.pts[0][0], it.pts[0][1])), s)
    return img


def _text(img: np.ndarray, it: Item, at: tuple[float, float], s: float) -> None:
    """`it` at its baseline-left `at` (px). Times-Bold text the PDF can measure
    is stretched to the PDF's width, so both print alike."""
    face = FONTS[it.font][2]
    scale = it.cap * s / _hershey_cap(it.font)
    thick = max(1, round(scale * (2.2 if it.font == "F4" else 1.3)))
    u, v = round(at[0]), round(at[1])
    if it.font != "F4" or any(c not in TIMES_BOLD for c in it.text):
        cv2.putText(img, it.text, (u, v), face, scale, bgr(it.colour), thick, cv2.LINE_AA)
        return
    (w, h), base = cv2.getTextSize(it.text, face, scale, thick)
    pad = thick + 2
    mask = np.zeros((h + base + 2 * pad, w + 2 * pad), np.uint8)
    cv2.putText(mask, it.text, (pad, pad + h), face, scale, 255, thick, cv2.LINE_AA)
    cols = np.nonzero(mask.any(axis=0))[0]
    mask = mask[:, cols.min() : cols.max() + 1]
    want = max(1, round(times_bold_width(it.text, it.cap) * s))
    mask = cv2.resize(mask, (want, mask.shape[0]), interpolation=cv2.INTER_AREA)
    top = v - (pad + h)
    hh, ww = mask.shape
    roi = img[top : top + hh, u : u + ww]
    a = (mask[: roi.shape[0], : roi.shape[1]].astype(np.float32) / 255)[..., None]
    roi[:] = (roi * (1 - a) + np.array(bgr(it.colour), np.float32) * a).astype(np.uint8)


def write_png(path: Path, img: np.ndarray, dpi: float = 300) -> None:
    """`img` as a PNG whose pHYs chunk gives `dpi`, so it prints at size."""
    ok, enc = cv2.imencode(".png", img, [cv2.IMWRITE_PNG_COMPRESSION, 9])
    if not ok:
        raise RuntimeError("PNG encoding failed")
    data = enc.tobytes()
    ppm = round(dpi / 0.0254)
    body = b"pHYs" + struct.pack(">IIB", ppm, ppm, 1)
    chunk = struct.pack(">I", 9) + body + struct.pack(">I", zlib.crc32(body) & 0xFFFFFFFF)
    end_ihdr = 8 + 8 + 13 + 4  # signature, IHDR length and type, data, CRC
    path.write_bytes(data[:end_ihdr] + chunk + data[end_ihdr:])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--paper", choices=sorted(PAPERS), default="a3")
    ap.add_argument("--pdf", type=Path, help="default docs/markers/board_casino_<paper>.pdf")
    ap.add_argument("--png", type=Path, help="default docs/markers/board_casino_<paper>.png")
    ap.add_argument("--dpi", type=float, default=300.0)
    ap.add_argument("--no-png", action="store_true")
    a = ap.parse_args()
    out = ROOT / "docs" / "markers"
    pdf_path = a.pdf or out / f"board_casino_{a.paper}.pdf"
    pdf_path.write_bytes(pdf_bytes(a.paper))
    w, h = PAPERS[a.paper].page
    print(f"wrote {pdf_path}: {a.paper.upper()} {w:.0f} x {h:.0f} mm, markers {MARKER:.0f} mm, {SPOTS} staging spots")
    if not a.no_png:
        png_path = a.png or out / f"board_casino_{a.paper}.png"
        write_png(png_path, png_image(a.paper, a.dpi), a.dpi)
        print(f"wrote {png_path}: {a.dpi:.0f} dpi")
    print("read it with HRI_BOARD=casino; print at 100 %, check a card's 27 mm black edge and the 60 mm cell pitch with a ruler")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
