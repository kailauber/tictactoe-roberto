"""infra/tools/make_board_a3.py: the A3 board PDF has the geometry board_find uses."""

from __future__ import annotations

import re
import sys
from pathlib import Path

import make_board_a3 as mb
import numpy as np
from hri_tictactoe.board_find import BoardConfig, marker_centres

ROOT = Path(__file__).resolve().parents[1]

PT = 72 / 25.4


def test_page_is_a3_in_points(tmp_path: Path) -> None:
    out = tmp_path / "b.pdf"
    out.write_bytes(mb.pdf(mb.content(rotate_cw=False)))
    box = re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", out.read_bytes())
    assert box is not None
    assert abs(float(box.group(1)) / PT - 420) < 1e-3  # landscape
    assert abs(float(box.group(2)) / PT - 297) < 1e-3


def test_markers_sit_where_board_find_expects_them() -> None:
    cfg = BoardConfig()
    assert cfg.marker_size * 1000 == mb.MARKER and cfg.spacing * 1000 == mb.SPACING
    assert cfg.pitch * 1000 == mb.PITCH
    squares = re.findall(
        r"0 g ([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re f", mb.content(False)
    )
    assert len(squares) == 4
    got = sorted(
        (
            round(float(x) / PT + float(w) / PT / 2 - mb.CENTRE[0], 3),
            round(float(y) / PT + float(h) / PT / 2 - mb.CENTRE[1], 3),
            round(float(w) / PT, 3),
        )
        for x, y, w, h in squares
    )
    want = sorted(
        (round(c[0] * 1000, 3), round(c[1] * 1000, 3), mb.MARKER)
        for c in marker_centres(cfg).values()
    )
    assert got == want


def test_markers_are_upright_unless_asked() -> None:
    import cv2

    d = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    upright = cv2.aruco.generateImageMarker(d, 2, 6) < 128
    assert (mb.modules(2, False) == upright).all()
    assert not (mb.modules(2, True) == upright).all()


def test_the_grid_stays_out_of_every_marker() -> None:
    keep = mb.MARKER / 2 + mb.QUIET - 1e-9
    for x1, y1, x2, y2 in mb.grid_segments():
        for mx, my in mb.MARKERS.values():
            for t in np.linspace(0, 1, 50):
                x, y = x1 + (x2 - x1) * t, y1 + (y2 - y1) * t
                assert not (abs(x - mx) < keep and abs(y - my) < keep)


def test_staging_squares_are_on_the_page_and_clear_of_the_markers() -> None:
    from core.board_frame import STAGING

    h = mb.SQUARE / 2
    for sx, sy in STAGING:
        cx, cy = mb.page_xy(sx * 1000, sy * 1000)
        assert cx - h >= 5 and cx + h <= mb.PAGE[0] - 5
        assert cy - h >= 5 and cy + h <= mb.PAGE[1] - 5
        for mx, my in mb.MARKERS.values():
            assert abs(sx * 1000 - mx) >= h + mb.MARKER / 2 + mb.QUIET or abs(
                sy * 1000 - my
            ) >= h + mb.MARKER / 2 + mb.QUIET


# the clean 5-square sheet


def test_the_committed_sheets_are_what_the_generator_writes() -> None:
    """The printed v2 sheet byte for byte, and the clean one as committed."""
    assert mb.pdf(mb.content(False)) == (ROOT / "docs/markers/board_a3.pdf").read_bytes()
    clean = mb.pdf(mb.content(False, squares=5, clean=True))
    assert clean == (ROOT / "docs/markers/board_a3_clean.pdf").read_bytes()


def _crosses(ops: list[str]) -> list[tuple[float, float, float]]:
    """(centre x, centre y, arm) page mm of each cross stroke pair."""
    lines = [tuple(float(v) / PT for v in m.groups()) for op in ops
             if (m := re.fullmatch(r"([\d.]+) ([\d.]+) m ([\d.]+) ([\d.]+) l S", op))]  # fmt: skip
    return [(round((x1 + x2) / 2, 3), round((y1 + y2) / 2, 3), round(abs(x2 - x1) / 2, 3))
            for x1, y1, x2, y2 in lines if y1 == y2 and abs(x2 - x1) < 20]  # fmt: skip


def test_the_clean_sheet_keeps_every_tracked_drawing() -> None:
    """Markers and grid identical to v2; the crosses at the same centres, smaller."""
    v2, clean = mb.tracked_ops(False), mb.tracked_ops(False, mb.CLEAN_CROSS)
    base = mb.marker_and_grid_ops(False)
    assert v2[: len(base)] == clean[: len(base)] == base
    assert mb.content(False).startswith("\n".join(v2) + "\n")
    a, b = _crosses(mb.cross_ops()), _crosses(mb.cross_ops(mb.CLEAN_CROSS))
    assert len(a) == len(b) == 9
    assert [(x, y) for x, y, _ in a] == [(x, y) for x, y, _ in b]
    assert {r for _, _, r in a} == {6.0} and {r for _, _, r in b} == {mb.CLEAN_CROSS[0]}
    assert mb.content(False, squares=5, clean=True).startswith("\n".join(clean) + "\n")


def _clean_squares() -> list[tuple[float, float, float]]:
    """(centre x, centre y, edge) in board mm of the clean layout's squares."""
    out = []
    for op in mb.clean_layout(5):
        m = re.fullmatch(r"([\d.]+) ([\d.]+) ([\d.]+) ([\d.]+) re S", op)
        if m:
            x, y, w, h = (float(v) / PT for v in m.groups())
            out.append((round(x + w / 2 - mb.CENTRE[0], 3), round(y + h / 2 - mb.CENTRE[1], 3), round(w, 3)))
    return out


def test_the_clean_sheet_prints_squares_1_to_5_where_v2_has_them() -> None:
    from core.board_frame import STAGING

    want = [(round(sx * 1000, 3), round(sy * 1000, 3), round(mb.CLEAN_SQUARE_PATH, 3)) for sx, sy in STAGING[:5]]
    assert _clean_squares() == want


def test_the_clean_squares_are_exactly_the_cube() -> None:
    """the white inside each hairline is the 40 mm cube."""
    from core.board_frame import CUBE

    for _, _, edge in _clean_squares():
        assert abs(edge - mb.SQUARE_STROKE - CUBE * 1000) < 1e-3  # inside edge = path - one stroke
    assert mb.CLEAN_SQUARE_INSIDE == 40.0


def test_the_clean_sheet_has_only_the_title_as_text() -> None:
    texts = re.findall(r"\((.*?)\) Tj", "\n".join(mb.clean_layout(5)))
    assert texts == ["TicTac-", "RoberToe"]
    sizes = {int(v) for v in re.findall(r"/F2 (\d+) Tf", "\n".join(mb.clean_layout(5)))}
    assert sizes == {mb.TITLE_PT} and mb.TITLE_PT >= 40  # the player reads it from across the table


def _keep_out() -> list[tuple[float, float, float, float]]:
    """Page-mm boxes nothing of the clean styling may enter: the cells, the
    five squares' interiors and every marker with its quiet zone (the
    unprinted sixth spot holds the icon: decided 2026-12-09; the camera
    test below shows it never reads as a cube there, even with six squares)."""
    from core.board_frame import STAGING

    boxes = []
    a, b = mb.page_xy(-1.5 * mb.PITCH, -1.5 * mb.PITCH), mb.page_xy(1.5 * mb.PITCH, 1.5 * mb.PITCH)
    boxes.append((a[0], a[1], b[0], b[1]))
    h = (mb.CLEAN_SQUARE_PATH + mb.SQUARE_STROKE) / 2  # the square to the outer edge of its hairline
    for sx, sy in STAGING[:5]:
        cx, cy = mb.page_xy(sx * 1000, sy * 1000)
        boxes.append((cx - h, cy - h, cx + h, cy + h))
    q = mb.MARKER / 2 + mb.QUIET
    for mx, my in mb.MARKERS.values():
        cx, cy = mb.page_xy(mx, my)
        boxes.append((cx - q, cy - q, cx + q, cy + q))
    return boxes


def _clean_marks() -> list[tuple[float, float, float, float]]:
    """Page-mm boxes of the clean layout's text, lines and curves (not the
    squares' own outlines): text as wide as 0.75 em per character (wider than
    any Helvetica capital), 1 em tall; a curve by all its points."""
    marks = []
    for op in mb.clean_layout(5):
        if t := re.search(r"/F\d (\d+) Tf (?:-?[\d.]+ Tc )?(-?[\d.]+) (-?[\d.]+) Td \((.*?)\) Tj", op):
            size, x, y, text = float(t.group(1)), float(t.group(2)) / PT, float(t.group(3)) / PT, t.group(4)
            em = size / PT  # mm
            marks.append((x, y - 0.25 * em, x + 0.75 * em * len(text) + 1.2 * len(text) / PT, y + em))
        for ln in re.finditer(r"(-?[\d.]+) (-?[\d.]+) m (-?[\d.]+) (-?[\d.]+) l S", op):
            x1, y1, x2, y2 = (float(v) / PT for v in ln.groups())
            marks.append((min(x1, x2), min(y1, y2), max(x1, x2), max(y1, y2)))
        if op.endswith(" c S"):
            v = [float(n) / PT for n in re.findall(r"-?[\d.]+", op)]
            xs, ys = v[0::2], v[1::2]
            marks.append((min(xs), min(ys), max(xs), max(ys)))
    return marks


def test_the_clean_styling_stays_out_of_every_tracked_area() -> None:
    marks = _clean_marks()
    assert len(marks) > 10  # the title, the icon's 7 strokes and curve, the bar
    for x1, y1, x2, y2 in marks:
        assert x1 >= 0 and x2 <= mb.PAGE[0] and y1 >= 0 and y2 <= mb.PAGE[1]
        for a1, b1, a2, b2 in _keep_out():
            assert x2 <= a1 or x1 >= a2 or y2 <= b1 or y1 >= b2, ((x1, y1, x2, y2), (a1, b1, a2, b2))


def test_the_clean_sheet_keeps_the_scale_bar_of_v2() -> None:
    bar = mb.scale_bar()
    assert len(bar) == 13
    for layout in (mb.v2_layout(), mb.clean_layout(5)):
        i = layout.index(bar[0])
        assert layout[i : i + len(bar)] == bar


def test_every_text_and_line_of_the_clean_layout_is_checked() -> None:
    ops = mb.clean_layout(5)
    texts = sum(op.count(" Tj") for op in ops)
    lines = sum(op.count(" l S") for op in ops)
    curves = sum(op.endswith(" c S") for op in ops)
    assert len(_clean_marks()) == texts + lines + curves


def test_the_icon_sits_inside_the_unprinted_sixth_spot() -> None:
    cx, cy = mb.icon_centre()
    h = mb.ICON / 2 + 0.8 / PT  # its edge and stroke
    ops = mb.icon_ops()
    assert ops[0].startswith("q ") and ops[-1] == "Q"  # its stroke state stays inside
    icon = [op for op in ops if " m " in op]
    assert len(icon) == 7  # four grid lines, the X's two strokes, the O
    for op in icon:
        v = [float(n) / PT for n in re.findall(r"-?[\d.]+", op.removeprefix("0.45 G "))]
        for x, y in zip(v[0::2], v[1::2], strict=True):
            assert abs(x - cx) <= h and abs(y - cy) <= h
    assert mb.ICON + 2 < mb.CLEAN_SQUARE_INSIDE  # well inside the spot a sixth square would take
    six = mb.clean_layout(6)
    assert not any(op.endswith(" c S") or op.startswith("q ") for op in six)  # no icon with six squares
    assert len(six) == len(mb.clean_layout(5)) - len(mb.icon_ops()) + 1  # one more square


def test_the_cli_choices(tmp_path: Path, monkeypatch) -> None:
    import pytest

    with pytest.raises(ValueError, match="only with --clean"):
        mb.content(False, squares=5)
    with pytest.raises(ValueError, match="1 to 6"):
        mb.content(False, squares=7, clean=True)
    monkeypatch.setattr(mb, "OUT", tmp_path / "board_a3.pdf")
    monkeypatch.setattr(mb, "OUT_CLEAN", tmp_path / "board_a3_clean.pdf")
    monkeypatch.setattr(sys, "argv", ["make_board_a3.py", "--squares", "5", "--clean"])
    assert mb.main() == 0 and (tmp_path / "board_a3_clean.pdf").exists() and not (tmp_path / "board_a3.pdf").exists()
    monkeypatch.setattr(sys, "argv", ["make_board_a3.py", "--squares", "5"])
    with pytest.raises(SystemExit):
        mb.main()


# the clean sheet through the camera (vision_state)


def _clean_top(tmp_path: Path, monkeypatch):
    """The clean PDF rasterised (pdftoppm) into test_vision_state's top view."""
    import shutil
    import subprocess

    import cv2
    import pytest

    if shutil.which("pdftoppm") is None:
        pytest.skip("pdftoppm not installed")
    monkeypatch.syspath_prepend(str(ROOT / "infra"))
    monkeypatch.syspath_prepend(str(ROOT / "tests"))
    import test_vision_state as tv

    pdf = tmp_path / "clean.pdf"
    pdf.write_bytes(mb.pdf(mb.content(False, squares=5, clean=True)))
    subprocess.run(
        ["pdftoppm", "-r", f"{tv.TEX * 0.0254:.4f}", "-gray", "-png", "-singlefile", str(pdf), str(tmp_path / "r")],
        check=True, timeout=30,
    )  # fmt: skip
    page = cv2.cvtColor(cv2.imread(str(tmp_path / "r.png"), cv2.IMREAD_GRAYSCALE), cv2.COLOR_GRAY2BGR)
    w, h = round(2 * tv.HALF[0] * tv.TEX), round(2 * tv.HALF[1] * tv.TEX)
    top = np.full((h, w, 3), 75, np.uint8)
    # page pixel (row, col) -> board metres -> top pixel; s px per mm
    s = tv.TEX / 1000
    du = round((tv.HALF[0] - mb.CENTRE[0] / 1000) * tv.TEX)
    dv = round((tv.HALF[1] + mb.CENTRE[1] / 1000) * tv.TEX - mb.PAGE[1] * s)
    ph, pw = page.shape[:2]
    top[dv : dv + ph, du : du + pw] = page
    return tv, top


def _shot(tv, top, xs=(), os_=(), staged=(), seed=0):
    """A camera frame of the clean sheet with red cubes on `xs`, black on `os_`
    and black on the staging spots `staged` (0-based, the sixth included)."""
    from core import board_frame

    img = tv.to_camera(top)
    cam = -tv.T_CAM_BOARD[:3, :3].T @ tv.T_CAM_BOARD[:3, 3]
    spots = [(board_frame.cell_in_board(c)[:2], tv.RED) for c in xs]
    spots += [(board_frame.cell_in_board(c)[:2], tv.BLACK) for c in os_]
    spots += [(board_frame.STAGING[q], tv.BLACK) for q in staged]
    for (x, y), colour in sorted(spots, key=lambda q: -np.hypot(q[0][0] - cam[0], q[0][1] - cam[1])):
        tv.draw_cube(img, x, y, colour)
    rng = np.random.default_rng(seed)
    return np.clip(img + rng.normal(0, 2, img.shape), 0, 255).astype(np.uint8)


def test_the_clean_sheet_reads_through_the_camera(tmp_path: Path, monkeypatch) -> None:
    """Empty, a red and a black cube on the cells, and a cube on each of the
    five squares, at the lab's oblique view (test_vision_state's camera)."""
    tv, top = _clean_top(tmp_path, monkeypatch)
    bv = tv.BoardVision(tv.K, tv.DIST, tv.T_CAM_BOARD, _shot(tv, top, seed=99), 5, 3)
    vf = tv.settle(bv, _shot(tv, top, seed=1))
    assert vf.board == [tv.EMPTY] * 9 and vf.staged == [False] * 5 and vf.stable
    bv.set_expected([tv.EMPTY] * 9, tv.X)
    vf = tv.settle(bv, _shot(tv, top, xs=(0,), seed=2))
    assert vf.board[0] == tv.X
    bv.set_expected(list(vf.board), tv.O)
    vf = tv.settle(bv, _shot(tv, top, xs=(0,), os_=(4,), seed=3))
    assert vf.board == [tv.X, *[tv.EMPTY] * 3, tv.O, *[tv.EMPTY] * 4]
    vf = tv.settle(bv, _shot(tv, top, xs=(0,), os_=(4,), staged=(0, 1, 2, 3, 4), seed=4))
    assert vf.staged == [True] * 5
    vf = tv.settle(bv, _shot(tv, top, xs=(0,), os_=(4,), staged=(1, 3), seed=5))
    assert vf.staged == [False, True, False, True, False]


def test_the_icon_on_the_sixth_spot_never_reads_as_a_cube(tmp_path: Path, monkeypatch) -> None:
    """Run with all six spots by mistake: the icon is part of the empty-board
    reference, so the sixth spot reads empty, and a cube put there reads."""
    tv, top = _clean_top(tmp_path, monkeypatch)
    bv = tv.BoardVision(tv.K, tv.DIST, tv.T_CAM_BOARD, _shot(tv, top, seed=98), 6, 3)
    assert tv.settle(bv, _shot(tv, top, seed=6)).staged == [False] * 6
    assert tv.settle(bv, _shot(tv, top, staged=(5,), seed=7)).staged == [False] * 5 + [True]


def test_the_title_clears_the_scale_bar() -> None:
    em = mb.TITLE_PT / PT  # mm
    lowest = min(y for _, y in mb.TITLE_LINES) - 0.25 * em  # the lower line's descenders
    assert lowest > mb.BAR_Y + 2.5 + 5  # 5 mm over the bar's tallest tick


def _stroke(ops: list[str], ending: str) -> float:
    """The stroke width (PDF points) of the first state op ending with `ending`."""
    op = next(op for op in ops if op.endswith(ending))
    return float(re.search(r"([\d.]+) w", op).group(1))


def test_the_staging_squares_are_dimmer_than_the_board() -> None:
    grid = _stroke(mb.marker_and_grid_ops(False), "w 1 J")
    v2_squares = _stroke(mb.v2_layout(), "w 0 J")
    clean_squares = _stroke(mb.clean_layout(5), "w 0 J")
    assert clean_squares < v2_squares < grid  # thinner than v2's squares and the grid
    assert next(op for op in mb.clean_layout(5) if op.endswith("w 0 J")).startswith(f"{mb.SQUARE_GREY} G")
    assert 0.4 < mb.SQUARE_GREY < 0.8  # grey, still visible on white
