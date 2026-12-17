#!/usr/bin/env python3
"""Write the gripper hand-eye marker (ArUco DICT_4X4_50, id 9) to docs/markers/.

The PNGs are committed; to regenerate the gripper marker:
    python3 infra/tools/make_marker.py [edge_mm]    default 80
Print at 100 % scale ("actual size"), then measure the printed edge.

Piece stickers (piece_markers.py), one A4 vector PDF:
    python3 infra/tools/make_marker.py pieces [edge_mm]    default 35
writes docs/markers/markers_pieces_<edge>mm_a4.pdf: the two cube stickers
(id 10 the O cube, id 20 the X cube, two of each) cut to 38 mm, and flat
tokens O 11-13 and X 21-24 cut to 50 mm.
"""

import sys
from pathlib import Path

import cv2
import numpy as np

CUBE_STICKERS = (
    (10, "O cube"),
    (20, "X cube"),
    (10, "O cube spare"),
    (20, "X cube spare"),
)
FLAT_TOKENS = tuple((i, "O") for i in (11, 12, 13)) + tuple(
    (i, "X") for i in (21, 22, 23, 24)
)


def pieces(edge: float) -> Path:
    """A4 portrait: cube stickers with a thin white margin (the cube top is
    40 mm with bevelled edges), flat tokens with a wide one."""
    root = Path(__file__).resolve().parents[2]
    sys.path[:0] = [str(root), str(Path(__file__).resolve().parent)]
    import make_board_a3 as mb

    page = (210.0, 297.0)
    ops: list[str] = []

    def f(v: float) -> str:
        return f"{v * mb.PT:.4f}"

    def sticker(mid: int, x0: float, y0: float, cut: float, label: str) -> None:
        """Cut square `cut` mm with its bottom-left at (x0, y0), marker centred."""
        ops.append(f"0.75 G {f(0.2)} w {f(x0)} {f(y0)} {f(cut)} {f(cut)} re S")
        m0x, m0y = x0 + (cut - edge) / 2, y0 + (cut - edge) / 2
        s = edge / 6
        ops.append(f"0 g {f(m0x)} {f(m0y)} {f(edge)} {f(edge)} re f 1 g")
        for r, row in enumerate(mb.modules(mid, False)):
            c = 0
            while c < 6:
                if row[c]:
                    c += 1
                    continue
                end = c
                while end < 6 and not row[end]:
                    end += 1
                y = m0y + edge - (r + 1) * s
                ops.append(f"{f(m0x + c * s)} {f(y)} {f((end - c) * s)} {f(s)} re f")
                c = end
        ops.append("0 g")
        if label:
            ops.append(
                f"0.55 g BT /F1 5 Tf {f(x0 + 0.8)} {f(y0 + 0.8)} Td ({label}) Tj ET 0 g"
            )

    top = page[1] - 15
    ops.append(f"0 g BT /F2 12 Tf {f(15)} {f(top)} Td (RoberToe piece markers) Tj ET")
    ops.append(
        f"BT /F1 7 Tf {f(15)} {f(top - 6)} Td (ArUco DICT_4X4_50, {edge:g} mm. "
        "Print at 100 %, actual size; check the scale bar. Cut on the grey lines.) Tj ET"
    )
    ops.append(
        f"BT /F1 7 Tf {f(15)} {f(top - 12)} Td (Cube stickers: glue on thin card "
        "first so the recess under them stays flat, marker upright on the top face.) Tj ET"
    )
    cube_cut = edge + 3.0
    y = top - 22 - cube_cut
    ops.append(
        f"BT /F2 8 Tf {f(15)} {f(y + cube_cut + 3)} Td (CUBES, {cube_cut:g} mm) Tj ET"
    )
    for n, (mid, name) in enumerate(CUBE_STICKERS):
        sticker(mid, 15 + n * (cube_cut + 8), y, cube_cut, "")
        ops.append(
            f"0 g BT /F1 7 Tf {f(15 + n * (cube_cut + 8))} {f(y - 5)} Td "
            f"(id {mid}  {name}) Tj ET"
        )
    flat_cut = edge + 15.0
    y -= 18 + flat_cut
    ops.append(
        f"BT /F2 8 Tf {f(15)} {f(y + flat_cut + 3)} Td "
        f"(FLAT TOKENS, {flat_cut:g} mm: glue on card) Tj ET"
    )
    for n, (mid, mark) in enumerate(FLAT_TOKENS):
        r, c = divmod(n, 3)
        sticker(
            mid,
            15 + c * (flat_cut + 8),
            y - r * (flat_cut + 8),
            flat_cut,
            f"{mark} {mid}",
        )
    bar_y = 12.0
    ops.append(f"0.3 G {f(0.3)} w {f(15)} {f(bar_y)} m {f(115)} {f(bar_y)} l S")
    for k in range(11):
        tick = 2.5 if k % 5 == 0 else 1.2
        ops.append(
            f"{f(15 + 10 * k)} {f(bar_y)} m {f(15 + 10 * k)} {f(bar_y + tick)} l S"
        )
    ops.append(f"0.3 g BT /F1 6 Tf {f(120)} {f(bar_y)} Td (100 mm) Tj ET 0 g")
    out = root / "docs" / "markers" / f"markers_pieces_{edge:g}mm_a4.pdf"
    out.write_bytes(mb.pdf("\n".join(ops) + "\n", page))
    return out


if len(sys.argv) > 1 and sys.argv[1] == "pieces":
    e = float(sys.argv[2]) if len(sys.argv) > 2 else 35.0
    print(pieces(e), f"{e:g} mm piece markers on A4")
    sys.exit(0)

mm = float(sys.argv[1]) if len(sys.argv) > 1 else 80.0
px = round(mm / 25.4 * 300)
marker = cv2.aruco.generateImageMarker(
    cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), 9, px
)
q = px // 6
sheet = np.full((px + 2 * q, px + 2 * q), 255, np.uint8)
sheet[q : q + px, q : q + px] = marker
cv2.rectangle(
    sheet, (0, 0), (sheet.shape[1] - 1, sheet.shape[0] - 1), 190, 1
)  # cut line
out = (
    Path(__file__).resolve().parents[2]
    / "docs"
    / "markers"
    / f"marker_gripper_{mm:g}mm.png"
)
cv2.imwrite(str(out), sheet)
print(out, f"{sheet.shape[0] / 300 * 25.4:.0f} mm square at 300 dpi")

# Board corners, ids 0-3, four 80 mm markers on one A4 sheet. Cut them apart and
# place them 180 mm centre to centre, clockwise from top left (0 1 / 3 2).
a4w, a4h = round(210 / 25.4 * 300), round(297 / 25.4 * 300)
cq = round(10 / 25.4 * 300)
cell = px + 2 * cq
page = np.full((a4h, a4w), 255, np.uint8)
x0, y0 = (a4w - 2 * cell) // 2, round(15 / 25.4 * 300)
for i, (r, c) in enumerate([(0, 0), (0, 1), (1, 1), (1, 0)]):
    m = cv2.aruco.generateImageMarker(
        cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50), i, px
    )
    y, x = y0 + r * cell, x0 + c * cell
    page[y + cq : y + cq + px, x + cq : x + cq + px] = m
    cv2.putText(
        page, f"id {i}", (x + cq, y + cell - 12), cv2.FONT_HERSHEY_SIMPLEX, 0.9, 120, 2
    )
for k in range(3):
    cv2.line(page, (x0 + k * cell, y0), (x0 + k * cell, y0 + 2 * cell), 190, 1)
    cv2.line(page, (x0, y0 + k * cell), (x0 + 2 * cell, y0 + k * cell), 190, 1)
out = out.with_name(f"markers_board_{mm:g}mm_a4.png")
cv2.imwrite(str(out), page)
print(out, f"4 markers on A4, {cell / 300 * 25.4:.0f} mm cells")
