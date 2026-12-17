#!/usr/bin/env python3
"""Write the whole board as one A3 landscape PDF: four markers, the grid and
six (with --clean, fewer) staging squares for the robot's cubes.

    make_board_a3.py                 docs/markers/board_a3.pdf (v2 as printed)
    make_board_a3.py --squares 5 --clean
                                     docs/markers/board_a3_clean.pdf: the same
                                     markers, grid, crosses and Squares 1-5,
                                     cleaner type outside every tracked area
    make_board_a3.py --rotate-cw     markers turned 90 degrees clockwise
                                     (board_find does NOT read these; kept
                                     only to reproduce the old card note)
    make_board_a3.py --out PATH

The clean sheet reads as the v2 profile (HRI_BOARD unset): the camera and the
arm see the same geometry. Run it with --staging-squares 5 (the runner's
default is 1; only an explicit 6 would use the unprinted sixth spot).

Vector PDF, written by hand so nothing is resampled: every marker module is a
filled rectangle placed in points (1 mm = 72 / 25.4 pt). Print at 100 %,
"actual size", and check the 100 mm scale bar and a 60 mm marker edge.

Geometry is board_find.BoardConfig: ArUco DICT_4X4_50 ids 0..3 clockwise from
top-left, 60 mm, 220 mm centre to centre, a 3x3 grid of 60 mm cells centred
between them. The grid is not drawn under the markers' quiet zones; every cell has a
touch-off cross.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2
import numpy as np

from core.board_frame import CUBE, STAGING

PT = 72.0 / 25.4  # points per mm
PAGE = (420.0, 297.0)  # A3 landscape, mm; the long edge faces the robot
CENTRE = (150.0, 148.5)  # board centre on the page, mm from the bottom left
SQUARE = 46.0  # mm, a staging square: a 40 mm cube with 3 mm each side
MARKER = 60.0
SPACING = 220.0
PITCH = 60.0
QUIET = 4.0  # mm of white kept around each marker: no grid line closer
NOTE = "A3 at 100 %   markers 60 mm, 220 mm centre to centre   cells 60 mm   staging squares 46 mm"
OUT = Path(__file__).resolve().parents[2] / "docs" / "markers" / "board_a3.pdf"
OUT_CLEAN = OUT.with_name("board_a3_clean.pdf")
# Clockwise from top-left, in board mm (x right, y up).
MARKERS = {
    0: (-SPACING / 2, SPACING / 2),
    1: (SPACING / 2, SPACING / 2),
    2: (SPACING / 2, -SPACING / 2),
    3: (-SPACING / 2, -SPACING / 2),
}


def modules(mid: int, rotate_cw: bool) -> np.ndarray:
    """6x6 modules (border included), True = black, row 0 at the top."""
    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    bits = cv2.aruco.generateImageMarker(d, mid, 6) < 128
    return np.rot90(bits, -1) if rotate_cw else bits


def page_xy(bx: float, by: float) -> tuple[float, float]:
    return CENTRE[0] + bx, CENTRE[1] + by


def clip(
    a: float, b: float, cuts: list[tuple[float, float]]
) -> list[tuple[float, float]]:
    """The parts of [a, b] outside every interval in `cuts`."""
    parts = [(a, b)]
    for lo, hi in cuts:
        out = []
        for p, q in parts:
            if hi <= p or lo >= q:
                out.append((p, q))
                continue
            if lo > p:
                out.append((p, lo))
            if hi < q:
                out.append((hi, q))
        parts = out
    return [(p, q) for p, q in parts if q - p > 0.5]


def grid_segments() -> list[tuple[float, float, float, float]]:
    """Grid lines in board mm, cut where a marker and its quiet zone sit."""
    half = 1.5 * PITCH
    keep_out = MARKER / 2 + QUIET
    segs = []
    for k in (-1.5, -0.5, 0.5, 1.5):
        v = k * PITCH
        for vertical in (True, False):
            cuts = []
            for mx, my in MARKERS.values():
                along, across = (my, mx) if vertical else (mx, my)
                if abs(v - across) < keep_out:
                    cuts.append((along - keep_out, along + keep_out))
            for p, q in clip(-half, half, cuts):
                segs.append((v, p, v, q) if vertical else (p, v, q, v))
    return segs


def pt(v: float) -> str:
    """mm -> PDF points, as the content stream writes them."""
    return f"{v * PT:.4f}"


def content(rotate_cw: bool, squares: int = len(STAGING), clean: bool = False) -> str:
    """The page's content stream. The default is v2 as printed (byte for byte);
    `clean` keeps the markers, grid, crosses and squares' geometry and only
    changes what is drawn outside the tracked areas (clean_layout)."""
    if not 1 <= squares <= len(STAGING):
        raise ValueError(f"squares: 1 to {len(STAGING)}, not {squares}")
    if not clean and squares != len(STAGING):
        raise ValueError("the v2 sheet prints all six squares; fewer only with --clean")
    ops = tracked_ops(rotate_cw, CLEAN_CROSS if clean else None)
    ops += clean_layout(squares) if clean else v2_layout()
    return "\n".join(ops) + "\n"


def tracked_ops(rotate_cw: bool, cross: tuple[float, float] | None = None) -> list[str]:
    """The markers, the grid and the touch-off crosses (the camera's pose, the
    cells and the arm's touch-offs). `cross`: (arm, stroke) mm of a smaller
    cross at the same cell centres (the clean sheet); default v2's 6 mm arms
    in the grid's GRID_STROKE."""
    return marker_and_grid_ops(rotate_cw) + cross_ops(cross)


GRID_STROKE = 0.9  # mm, the grid lines (and v2's crosses)


def marker_and_grid_ops(rotate_cw: bool) -> list[str]:
    """The four markers and the grid: the same on every sheet."""
    ops: list[str] = []

    # Each marker is one black square with its white modules drawn on top as
    # runs: touching black rectangles leave anti-aliased seams in print.
    s = MARKER / 6
    for mid, (mx, my) in MARKERS.items():
        x0, y_top = page_xy(mx - MARKER / 2, my + MARKER / 2)
        ops.append(f"0 g {pt(x0)} {pt(y_top - MARKER)} {pt(MARKER)} {pt(MARKER)} re f 1 g")
        for r, row in enumerate(modules(mid, rotate_cw)):
            c = 0
            while c < 6:
                if row[c]:
                    c += 1
                    continue
                end = c
                while end < 6 and not row[end]:
                    end += 1
                y = y_top - (r + 1) * s
                ops.append(f"{pt(x0 + c * s)} {pt(y)} {pt((end - c) * s)} {pt(s)} re f")
                c = end
    ops.append("0 g")
    # Grid and the touch-off crosses.
    ops.append(f"0 G {pt(GRID_STROKE)} w 1 J")
    for x1, y1, x2, y2 in grid_segments():
        (a, b), (c, d) = page_xy(x1, y1), page_xy(x2, y2)
        ops.append(f"{pt(a)} {pt(b)} m {pt(c)} {pt(d)} l S")
    return ops


def cross_ops(cross: tuple[float, float] | None = None) -> list[str]:
    """A touch-off cross on every cell centre: v2's 6 mm arms in the grid's
    stroke, or `cross` = (arm, stroke) mm."""
    ops: list[str] = []
    # Every cell gets a touch-off cross: the 60 mm cards (220 mm) no longer
    # mark the corner cells' centres.
    arm = 6.0
    if cross is not None:
        arm = cross[0]
        ops.append(f"{pt(cross[1])} w")
    for i in range(9):
        r, c = divmod(i, 3)
        cx, cy = page_xy((c - 1) * PITCH, (1 - r) * PITCH)
        ops.append(f"{pt(cx - arm)} {pt(cy)} m {pt(cx + arm)} {pt(cy)} l S")
        ops.append(f"{pt(cx)} {pt(cy - arm)} m {pt(cx)} {pt(cy + arm)} l S")
    return ops


BAR_Y = 6.0  # mm: the 100 mm scale bar's baseline and left end, both sheets
BAR_X = PAGE[0] - 112


def scale_bar() -> list[str]:
    """The 100 mm scale bar with a tick every 10 mm (the print check)."""
    ops = ["0.45 g 0.45 G", f"{pt(0.3)} w {pt(BAR_X)} {pt(BAR_Y)} m {pt(BAR_X + 100)} {pt(BAR_Y)} l S"]
    for k in range(11):
        tick = 2.5 if k % 5 == 0 else 1.2
        ops.append(f"{pt(BAR_X + 10 * k)} {pt(BAR_Y)} m {pt(BAR_X + 10 * k)} {pt(BAR_Y + tick)} l S")
    return ops


def v2_layout() -> list[str]:
    """v2 as printed: six numbered squares, heading, title block, scale bar."""
    ops: list[str] = []
    # Staging squares, numbered, under a heading.
    ops.append(f"0 G {pt(0.7)} w 0 J")
    h = SQUARE / 2
    for n, (sx, sy) in enumerate(STAGING, start=1):
        cx, cy = page_xy(sx * 1000, sy * 1000)
        ops.append(f"{pt(cx - h)} {pt(cy - h)} {pt(SQUARE)} {pt(SQUARE)} re S")
        ops.append(f"0 g BT /F2 8 Tf {pt(cx - h + 2.5)} {pt(cy + h - 6)} Td ({n}) Tj ET")
    left = page_xy(STAGING[0][0] * 1000 - h, 0)[0]
    top = page_xy(0, max(y for _, y in STAGING) * 1000 + h)[1]
    ops.append(
        f"0 g BT /F2 9 Tf 1.6 Tc {pt(left)} {pt(top + 5)} Td (ROBERTOE'S CUBES) Tj ET 0 Tc"
    )
    # Title block, bottom right: name, an X and an O, a line for the player.
    tx, ty = left, 58.0
    ops.append(f"0 g BT /F2 34 Tf {pt(tx)} {pt(ty)} Td (TicTac-) Tj ET")
    ops.append(f"BT /F2 34 Tf {pt(tx)} {pt(ty - 13)} Td (RoberToe) Tj ET")
    ops.append(f"BT /F3 10 Tf {pt(tx)} {pt(ty - 23)} Td (Your move, human.) Tj ET")
    ix, iy, r = tx + 92, ty + 4, 4.5
    ops.append(f"0 G {pt(1.6)} w 1 J")
    ops.append(f"{pt(ix - r)} {pt(iy - r)} m {pt(ix + r)} {pt(iy + r)} l S")
    ops.append(f"{pt(ix - r)} {pt(iy + r)} m {pt(ix + r)} {pt(iy - r)} l S")
    ox, k = ix, 0.5523 * r
    oy = iy - 13
    ops.append(
        f"{pt(ox + r)} {pt(oy)} m "
        f"{pt(ox + r)} {pt(oy + k)} {pt(ox + k)} {pt(oy + r)} {pt(ox)} {pt(oy + r)} c "
        f"{pt(ox - k)} {pt(oy + r)} {pt(ox - r)} {pt(oy + k)} {pt(ox - r)} {pt(oy)} c "
        f"{pt(ox - r)} {pt(oy - k)} {pt(ox - k)} {pt(oy - r)} {pt(ox)} {pt(oy - r)} c "
        f"{pt(ox + k)} {pt(oy - r)} {pt(ox + r)} {pt(oy - k)} {pt(ox + r)} {pt(oy)} c S"
    )
    # A 100 mm scale bar and one line of dimensions, at the bottom edge.
    ops += scale_bar()
    ops.append(f"BT /F1 6 Tf {pt(12)} {pt(BAR_Y - 1)} Td ({NOTE}) Tj ET")
    ops.append("0 g")
    return ops


# The clean sheet: the five squares, the title, a small tic-tac-toe icon on
# the unprinted sixth spot and the scale bar; nothing inside a cell, a
# square or a marker's quiet zone (tests/test_make_board.py checks each).
TITLE_X = 302.0  # mm from the page's left edge: the title's left end
# The clean sheet's touch-off crosses: 2.5 mm arms (v2: 6 mm), 0.3 mm strokes,
# at the same cell centres: enough to aim place.py check at, quiet to the eye.
CLEAN_CROSS = (2.5, 0.3)
# The staging squares a step back from the board: a light grey hairline.
SQUARE_GREY, SQUARE_STROKE = 0.6, 0.35
# The clean sheet's square is the cube itself: the white inside the hairline
# is exactly CUBE (40 mm), so the path runs half a stroke outside it.
CLEAN_SQUARE_INSIDE = CUBE * 1000
CLEAN_SQUARE_PATH = CLEAN_SQUARE_INSIDE + SQUARE_STROKE
# The title the player sees: two bold lines, as large as the panel under the
# squares allows (48 pt: "RoberToe" about 75 mm wide, 17 mm a line).
TITLE_PT = 48
TITLE_LINES = (("TicTac-", 47.0), ("RoberToe", 28.0))  # (text, baseline mm from the page's bottom)
ICON = 30.0  # mm, the icon's edge (three 10 mm cells), inside the sixth spot's 46 mm


def icon_centre() -> tuple[float, float]:
    """Page mm of the icon: the middle of the unprinted sixth staging spot."""
    sx, sy = STAGING[-1]
    return page_xy(sx * 1000, sy * 1000)


def icon_ops() -> list[str]:
    """A tic-tac-toe icon in light grey: the grid, an X and an O."""
    cx, cy = icon_centre()
    a, c = ICON / 2, ICON / 6  # half edge, half cell
    ops = [f"q 0.65 G {pt(0.8)} w 1 J"]  # q ... Q: the scale bar keeps its own caps and grey
    for k in (-c, c):
        ops.append(f"{pt(cx + k)} {pt(cy - a)} m {pt(cx + k)} {pt(cy + a)} l S")
        ops.append(f"{pt(cx - a)} {pt(cy + k)} m {pt(cx + a)} {pt(cy + k)} l S")
    r = c * 0.55
    xx, xy = cx - 2 * c, cy + 2 * c  # top-left cell: X
    ops.append(f"0.45 G {pt(xx - r)} {pt(xy - r)} m {pt(xx + r)} {pt(xy + r)} l S")
    ops.append(f"{pt(xx - r)} {pt(xy + r)} m {pt(xx + r)} {pt(xy - r)} l S")
    k = 0.5523 * r  # centre cell: O, four Bezier quarters
    ops.append(
        f"{pt(cx + r)} {pt(cy)} m "
        f"{pt(cx + r)} {pt(cy + k)} {pt(cx + k)} {pt(cy + r)} {pt(cx)} {pt(cy + r)} c "
        f"{pt(cx - k)} {pt(cy + r)} {pt(cx - r)} {pt(cy + k)} {pt(cx - r)} {pt(cy)} c "
        f"{pt(cx - r)} {pt(cy - k)} {pt(cx - k)} {pt(cy - r)} {pt(cx)} {pt(cy - r)} c "
        f"{pt(cx + k)} {pt(cy - r)} {pt(cx + r)} {pt(cy - k)} {pt(cx + r)} {pt(cy)} c S"
    )
    ops.append("Q")
    return ops


def clean_layout(squares: int) -> list[str]:
    """Squares 1..`squares` (unnumbered), the title, the icon on the sixth
    spot (only when five squares leave it free) and the scale bar."""
    ops: list[str] = []
    h = CLEAN_SQUARE_PATH / 2
    ops.append(f"{SQUARE_GREY} G {pt(SQUARE_STROKE)} w 0 J")
    for sx, sy in STAGING[:squares]:
        cx, cy = page_xy(sx * 1000, sy * 1000)
        ops.append(f"{pt(cx - h)} {pt(cy - h)} {pt(CLEAN_SQUARE_PATH)} {pt(CLEAN_SQUARE_PATH)} re S")
    if squares < len(STAGING):
        ops += icon_ops()
    for text, y in TITLE_LINES:
        ops.append(f"0.1 g BT /F2 {TITLE_PT} Tf -0.6 Tc {pt(TITLE_X)} {pt(y)} Td ({text}) Tj ET 0 Tc")
    ops += scale_bar()  # exactly as on v2: the print check
    ops.append("0 g")
    return ops


FONTS = {"F1": "Helvetica", "F2": "Helvetica-Bold", "F3": "Helvetica-Oblique"}


def pdf(
    stream: str, page: tuple[float, float] | None = None, fonts: dict[str, str] | None = None
) -> bytes:
    """One-page PDF of `stream`, page size in mm (default this A3 sheet),
    `fonts` the standard Type 1 fonts by resource name (default FONTS)."""
    w, h = ((page or PAGE)[0]) * PT, ((page or PAGE)[1]) * PT
    fonts = fonts or FONTS
    names = " ".join(f"/{k} {5 + i} 0 R" for i, k in enumerate(fonts))
    objs = [
        "<< /Type /Catalog /Pages 2 0 R >>",
        "<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
        f"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 {w:.4f} {h:.4f}] "
        f"/Resources << /Font << {names} >> >> /Contents 4 0 R >>",
        f"<< /Length {len(stream.encode())} >>\nstream\n{stream}endstream",
    ] + [f"<< /Type /Font /Subtype /Type1 /BaseFont /{f} >>" for f in fonts.values()]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, body in enumerate(objs, start=1):
        offsets.append(len(out))
        out += f"{i} 0 obj\n{body}\nendobj\n".encode()
    xref = len(out)
    out += f"xref\n0 {len(objs) + 1}\n0000000000 65535 f \n".encode()
    for off in offsets:
        out += f"{off:010d} 00000 n \n".encode()
    out += f"trailer\n<< /Size {len(objs) + 1} /Root 1 0 R >>\nstartxref\n{xref}\n%%EOF\n".encode()
    return bytes(out)


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--rotate-cw", action="store_true")
    ap.add_argument("--squares", type=int, default=len(STAGING), help="staging squares printed (fewer only with --clean)")
    ap.add_argument("--clean", action="store_true", help="cleaner type outside the tracked areas (board_a3_clean.pdf)")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    out = a.out or (OUT_CLEAN if a.clean else OUT)
    try:
        stream = content(a.rotate_cw, a.squares, a.clean)
    except ValueError as e:
        ap.error(str(e))
    out.write_bytes(pdf(stream))
    print(
        f"wrote {out}: A3 {PAGE[0]:.0f} x {PAGE[1]:.0f} mm, markers {MARKER:.0f} mm, "
        f"{SPACING:.0f} mm apart, {a.squares} staging squares{' (clean)' if a.clean else ''}"
        f"{', ROTATED (not readable)' if a.rotate_cw else ''}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
