"""infra/tools/make_board_casino.py: the casino sheet keeps the v2 geometry,
its colours stay out of what the board camera reads as a red or black cube,
and the board camera reads it (a rendered D435 view at the lab pose).

"Vision ROI" here is every box BoardVision samples (vision_state), carried
onto the paper along the camera rays: per cell the paper box (ROI, z = 0),
the cube-top box (ROI at z = CUBE), the rise box and the colour box
(COLOUR_BOX at z = CUBE); per staging square the paper box (STAGE_ROI) and
the front-face box (_front, at z = CUBE). The cube shadows lie inside the
paper boxes. A box at z = CUBE lands on the paper scaled about the camera's
foot point, so these depend on the camera pose: the lab pose (fitted on the
real lab frame tests/data/lab_ref_empty.png) and the pose of
tests/test_vision_state.py (near).
"""

from __future__ import annotations

import math
import re
import struct
from pathlib import Path

import cv2
import make_board_a3 as mb
import make_board_casino as mc
import numpy as np
import pytest
from game import vision_state as vs
from hri_tictactoe import board_find as bf
from hri_tictactoe import cell_read as cr
from test_vision_state import draw_cube

from core import board_frame

ROOT = Path(__file__).resolve().parents[1]

PT = 72 / 25.4
DPI = 300


@pytest.fixture(scope="module")
def a3() -> np.ndarray:
    return mc.png_image("a3", DPI)


# geometry


def test_every_centre_is_the_v2_sheets_exactly() -> None:
    v2 = bf.BoardConfig(marker_size=bf.PROFILES["v2"].marker_size)
    want = {i: (c[0] * 1000, c[1] * 1000) for i, c in bf.marker_centres(v2).items()}
    assert mc.MARKER_CENTRES == want == mb.MARKERS
    assert mc.MARKER == bf.PROFILES["casino"].marker_size * 1000 == 27.0
    assert [
        tuple(v * 1000 for v in board_frame.cell_in_board(i)[:2]) for i in range(9)
    ] == mc.CELL_CENTRES
    assert mc.PITCH == board_frame.PITCH * 1000 == mb.PITCH
    assert [(x * 1000, y * 1000) for x, y in board_frame.STAGING[:5]] == mc.SPOT_CENTRES
    assert len(mc.SPOT_CENTRES) == 5 and mc.SPOT_IVORY == 40.0 == board_frame.CUBE * 1000
    assert mc.PAPERS["a3"].page == mb.PAGE and mc.PAPERS["a3"].centre[1] == mb.CENTRE[1]
    assert mc.QUIET == bf.PROFILES["casino"].quiet * 1000 == 8.0
    assert bf.PROFILES["v2"].quiet * 1000 == mb.QUIET  # camcheck's card edges


def _pdf_rects(stream: str, centre: tuple[float, float], colour: tuple[int, int, int]) -> list[tuple[float, float, float, float]]:
    """(x, y, w, h) in board mm (centre and size) of every rectangle filled
    ("re f") in `colour` in the stream."""
    want = mc._rgb(colour) + " rg"
    fill, out = "", []
    for line in stream.splitlines():
        if line.endswith(" rg"):
            fill = line
        elif line.endswith(" re f") and fill == want:
            x, y, w, h = (float(v) / PT for v in line.split()[:4])
            out.append((round(x + w / 2 - centre[0], 3), round(y + h / 2 - centre[1], 3), round(w, 3), round(h, 3)))
    return sorted(out)


@pytest.mark.parametrize("paper", ["a3", "a2"])
def test_the_pdf_puts_the_markers_and_spots_at_those_centres(paper: str) -> None:
    p = mc.PAPERS[paper]
    stream = mc.content(paper)
    want = sorted((x, y, mc.MARKER, mc.MARKER) for x, y in mc.MARKER_CENTRES.values())
    assert _pdf_rects(stream, p.centre, mc.INK) == want  # the charcoal cards, 27 mm
    # The staging spots: a 40 mm gold guide square on each centre, in the PDF.
    guides = [it for it in mc.scene(paper) if it.name.endswith(" guide")]
    assert len(guides) == 5
    for it, (x, y) in zip(guides, mc.SPOT_CENTRES, strict=True):
        x0, y0, x1, y1 = it.bbox()
        h = it.width / 2
        assert (x0 + x1) / 2 == pytest.approx(x) and (y0 + y1) / 2 == pytest.approx(y)
        assert x1 - x0 - 2 * h == pytest.approx(mc.SPOT_IVORY) and y1 - y0 - 2 * h == pytest.approx(mc.SPOT_IVORY)
        px, py = it.pts[0]
        assert f"{(p.centre[0] + px) * PT:.4f} {(p.centre[1] + py) * PT:.4f} m" in stream


def test_the_cells_are_56_mm_slots_with_4_mm_of_felt_and_no_rails() -> None:
    assert mc.CELL_FRAME == 56.0 and mc.PITCH - mc.CELL_FRAME == 4.0
    ivory = [it.name for it in mc.scene("a3") if it.kind == "ivory"]
    assert sorted(ivory) == sorted([f"slot {i}" for i in range(9)] + [f"spot slot {n}" for n in range(1, 6)])
    for i in range(9):
        x0, y0, x1, y1 = mc.slot_box(i)
        assert (x1 - x0, y1 - y0) == (56.0, 56.0)


def test_no_ruler_or_technical_text_on_the_sheet() -> None:
    """Only the emblem, the reserve's label and the numerals I-V are text:
    no digits, no scale bar, no notes."""
    words = {it.name for it in mc.scene("a3") if it.op == "text"}
    assert words == {"emblem casino", "emblem title", "panel label", *(f"numeral {n}" for n in mc.NUMERALS)}
    text = "".join(it.text for it in mc.scene("a3") if it.op == "text")
    assert not any(c.isdigit() for c in text)
    assert not any("scale" in it.name or "note" in it.name for it in mc.scene("a3"))


def test_every_slot_and_rail_keeps_card_gap_of_felt_from_the_cards() -> None:
    """At least CARD_GAP mm of felt between every ivory area (the cell and
    spot slots, the rails) and every card's white square, corners included."""
    half = mc.MARKER / 2 + mc.QUIET
    worst = (float("inf"), "")
    for item in mc.scene("a3"):
        if item.kind != "ivory":
            continue
        pts = np.array(item.pts)
        for mid, (mx, my) in mc.MARKER_CENTRES.items():
            dx = np.maximum(np.abs(pts[:, 0] - mx) - half, 0.0)
            dy = np.maximum(np.abs(pts[:, 1] - my) - half, 0.0)
            d = float(np.hypot(dx, dy).min())
            worst = min(worst, (d, f"{item.name} card {mid}"))
    assert worst[0] >= mc.CARD_GAP - 1e-6, worst


def test_felt_between_every_slot_and_ivory_inside(a3: np.ndarray) -> None:
    """The felt fills the sheet, also between the cells and the spots; each
    cell's and spot's own slot is ivory; each card sits on its own white square."""
    felt, ivory = np.array(mc.bgr(mc.EMERALD)), np.array(mc.bgr(mc.IVORY))

    def at(x: float, y: float) -> np.ndarray:
        u, v = mc.to_px("a3", x, y, DPI)
        return a3[round(v) - 2 : round(v) + 3, round(u) - 2 : round(u) + 3].reshape(-1, 3).astype(int)

    def near(px: np.ndarray, colour: np.ndarray, tol: int = 14) -> bool:
        return bool((np.abs(px - colour).max(axis=1) <= tol).all())

    for cx, cy in mc.CELL_CENTRES:
        assert near(at(cx + 15, cy - 15), ivory)
    for k in (-0.5, 0.5):  # the felt lines between the rows and the columns
        for x, y in ((k * mc.PITCH, -15.0), (-15.0, k * mc.PITCH), (k * mc.PITCH, 15.0), (15.0, k * mc.PITCH)):
            assert near(at(x, y)[[6, 7, 8, 11, 12, 13, 16, 17, 18]], felt), (k, x, y)
    for sx, sy in mc.SPOT_CENTRES:
        assert near(at(sx, sy), ivory)
        assert near(at(sx, sy - mc.SPOT_SLOT / 2 - 2.0), felt) and near(at(sx - mc.SPOT_SLOT / 2 - 2.0, sy), felt)
    for mx, my in mc.MARKER_CENTRES.values():
        side = mc.MARKER / 2 + mc.QUIET
        assert near(at(mx + side - 1.0, my), ivory, 0)  # its ivory medallion
        d = side + 3.2  # felt all round every card's medallion, past its gold border
        for px_, py_ in ((mx + d, my), (mx - d, my), (mx, my + d), (mx, my - d)):
            assert near(at(px_, py_), felt), (mx, my, px_, py_)


def test_a2_is_the_same_board_centred_with_more_felt() -> None:
    a2, a3p = mc.PAPERS["a2"], mc.PAPERS["a3"]
    assert a2.page == (594.0, 420.0)
    # The A3 sheet's area, centred on A2.
    assert a2.centre[0] - a3p.centre[0] == pytest.approx((594 - 420) / 2)
    assert a2.centre[1] - a3p.centre[1] == pytest.approx((420 - 297) / 2)

    def board_items(paper: str) -> list:
        return [i for i in mc.scene(paper) if i.kind in ("marker", "mark", "ivory")]

    assert board_items("a2") == board_items("a3")


@pytest.mark.parametrize("paper", ["a3", "a2"])
def test_the_pdf_is_vector_only_and_the_right_page(paper: str, tmp_path: Path) -> None:
    out = tmp_path / "b.pdf"
    out.write_bytes(mc.pdf_bytes(paper))
    data = out.read_bytes()
    assert data.startswith(b"%PDF-1.4") and data.rstrip().endswith(b"%%EOF")
    assert b"/Image" not in data and b"/XObject" not in data  # nothing to resample
    box = re.search(rb"/MediaBox \[0 0 ([\d.]+) ([\d.]+)\]", data)
    assert box is not None
    w, h = mc.PAPERS[paper].page
    assert abs(float(box.group(1)) / PT - w) < 1e-3 and abs(float(box.group(2)) / PT - h) < 1e-3
    assert len(data) < 2_000_000


def test_the_png_is_300_dpi_and_says_so(a3: np.ndarray, tmp_path: Path) -> None:
    assert a3.shape == (round(297 / 25.4 * DPI), round(420 / 25.4 * DPI), 3)
    out = tmp_path / "b.png"
    mc.write_png(out, a3, DPI)
    data = out.read_bytes()
    i = data.index(b"pHYs")
    ppx, ppy, unit = struct.unpack(">IIB", data[i + 4 : i + 13])
    assert ppx == ppy == round(DPI / 0.0254) and unit == 1
    assert np.array_equal(cv2.imread(str(out)), a3)


def test_the_png_markers_decode_upright_on_their_ivory_quiet_zone(a3: np.ndarray) -> None:
    ppm = DPI / 25.4
    small = cv2.resize(a3, None, fx=0.25, fy=0.25, interpolation=cv2.INTER_AREA)
    _, ids, _ = bf.detector().detectMarkers(small)
    assert ids is not None and sorted(ids.ravel().tolist()) == [0, 1, 2, 3]
    for mid, (mx, my) in mc.MARKER_CENTRES.items():
        # The modules, sampled at their centres, are make_board_a3's.
        s = mc.MARKER / 6
        got = np.zeros((6, 6), bool)
        for r in range(6):
            for c in range(6):
                u, v = mc.to_px("a3", mx - mc.MARKER / 2 + (c + 0.5) * s, my + mc.MARKER / 2 - (r + 0.5) * s, DPI)
                got[r, c] = a3[round(v), round(u)].mean() < 128
        assert (got == mb.modules(mid, False)).all(), mid
        # A plain ivory ring of QUIET mm round the black border (0.2 mm of
        # anti-aliasing allowed on either edge), its corners rounded but
        # still QUIET mm from the black square's corner.
        u0, v0 = mc.to_px("a3", mx, my, DPI)
        half_in = (mc.MARKER / 2 + 0.2) * ppm
        half_out = (mc.MARKER / 2 + mc.QUIET - 0.2) * ppm
        ys, xs = np.mgrid[round(v0 - half_out) : round(v0 + half_out), round(u0 - half_out) : round(u0 + half_out)]
        ring = (np.maximum(abs(xs - u0), abs(ys - v0)) > half_in) & (np.maximum(abs(xs - u0), abs(ys - v0)) < half_out)
        c = (mc.MEDALLION / 2 - mc.MED_RADIUS) * ppm  # the rounding's centre, from the card's centre
        corner = (abs(xs - u0) > c) & (abs(ys - v0) > c)
        ring &= ~corner | (np.hypot(abs(xs - u0) - c, abs(ys - v0) - c) < (mc.MED_RADIUS - 0.2) * ppm)
        assert (a3[ys[ring], xs[ring]] == mc.bgr(mc.IVORY)).all(), mid
    assert mc.QUIET >= 8.0
    corner_quiet = math.hypot(*(2 * [mc.MEDALLION / 2 - mc.MED_RADIUS - mc.MARKER / 2])) + mc.MED_RADIUS
    assert corner_quiet >= mc.QUIET  # diagonally too


def test_the_cell_ticks_cross_at_the_cell_centres(a3: np.ndarray) -> None:
    """Hairline gold ticks (TICK_W mm, TICK mm across) Kai can touch off on."""
    ppm = DPI / 25.4
    assert mc.TICK_W == 0.25 and mc.TICK == 4.0
    hsv = cv2.cvtColor(a3, cv2.COLOR_BGR2HSV).astype(int)
    for i, (cx, cy) in enumerate(mc.CELL_CENTRES):
        u0, v0 = mc.to_px("a3", cx, cy, DPI)
        r = round(6 * ppm)
        win = (slice(round(v0) - r, round(v0) + r), slice(round(u0) - r, round(u0) + r))
        ink = (np.abs(a3[win].astype(int) - mc.bgr(mc.IVORY)).sum(axis=2) > 60)
        rows, cols = ink.sum(axis=1), ink.sum(axis=0)
        # Horizontal stroke: the rows with ink across the span; vertical likewise.
        hrow = np.nonzero(rows > 0.8 * mc.TICK * ppm)[0]
        vcol = np.nonzero(cols > 0.8 * mc.TICK * ppm)[0]
        assert len(hrow) and len(vcol), i
        v = round(v0) - r + hrow.mean()
        u = round(u0) - r + vcol.mean()
        assert math.hypot(u - u0, v - v0) / ppm < 0.15, i  # within 0.15 mm
        # The stroke's width from its ink across one column, 1 mm off the centre.
        full = np.abs(np.array(mc.bgr(mc.GOLD)) - mc.bgr(mc.IVORY)).sum()
        col = a3[win][:, r + round(1 * ppm)].astype(int)
        width = (np.abs(col - mc.bgr(mc.IVORY)).sum(axis=1) / full).sum() / ppm
        assert width == pytest.approx(mc.TICK_W, abs=0.08)
        assert ink.sum() / ppm**2 < 2 * mc.TICK * mc.TICK_W + 1  # just the cross
        tick = hsv[win][ink]
        assert (tick[:, 2] > 120).all()  # never near black, even dimmed 0.6


# the camera's boxes

K = np.array([[918.239, 0, 637.673], [0, 916.401, 365.800], [0, 0, 1.0]])  # vision.py
DIST = np.zeros(5)


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """t_cam_board for a camera at `eye` (board frame) looking at `target`."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, [0.0, 0.0, 1.0])
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, y, z])
    t[:3, 3] = eye
    return np.linalg.inv(t)


def lab_pose() -> np.ndarray:
    """The board camera's pose of the board in the lab: fitted on the real
    frame tests/data/lab_ref_empty.png (the v1 cards, 80 mm 200 mm apart;
    2026-11-17): 1.11 m from the board centre, 46 degrees down, off the
    corner by cell 6."""
    img = cv2.imread(str(ROOT / "tests/data/lab_ref_empty.png"))
    corners, ids, _ = bf.detector().detectMarkers(img)
    fix = bf.fit_board(corners, ids, K, DIST, bf.BoardConfig(marker_size=0.08, spacing=0.20))
    assert fix is not None and len(fix.markers) == 4
    return fix.t_cam_board


LAB = lab_pose()
# tests/test_vision_state.py's camera: 0.69 m, 44 degrees down, in front.
NEAR = look_at(np.array([0.03, -0.50, 0.48]), np.array([0.06, 0.0, 0.0]))


def _eye(down_deg: float, az_deg: float, dist: float) -> np.ndarray:
    e, a = math.radians(down_deg), math.radians(az_deg)
    return look_at(
        np.array([dist * math.cos(e) * math.cos(a), dist * math.cos(e) * math.sin(a), dist * math.sin(e)]),
        np.array([0.03, 0.0, 0.0]),
    )


def _rect(sl: tuple[slice, slice]) -> tuple[float, float, float, float]:
    """A top-view box (cell_read slices) as (x0, y0, x1, y1), board m."""
    rows, cols = sl
    x0, y1 = cr.to_board(cols.start, rows.start)
    x1, y0 = cr.to_board(cols.stop, rows.stop)
    return x0, y0, x1, y1


def _on_paper(r: tuple[float, float, float, float], z: float, t: np.ndarray) -> tuple[float, float, float, float]:
    """A box in the plane at height z, carried along the camera rays onto the paper."""
    cam = -t[:3, :3].T @ t[:3, 3]
    k = cam[2] / (cam[2] - z)
    x0, y0, x1, y1 = r
    return (cam[0] + (x0 - cam[0]) * k, cam[1] + (y0 - cam[1]) * k, cam[0] + (x1 - cam[0]) * k, cam[1] + (y1 - cam[1]) * k)


def footprints(t: np.ndarray) -> list[tuple[str, int, tuple[float, float, float, float]]]:
    """(what, index, (x0, y0, x1, y1) mm) of every box BoardVision samples
    with five staging squares, on the paper."""
    rois = [vs._box(*board_frame.cell_in_board(i)[:2], vs.ROI) for i in range(9)]
    geo = vs._Geometry(K, DIST, t, rois, 5)
    out: list[tuple[str, int, tuple[float, float, float, float]]] = []
    for i in range(9):
        cx, cy = board_frame.cell_in_board(i)[:2]
        out.append(("cell", i, _rect(rois[i])))
        out.append(("top", i, _on_paper(_rect(rois[i]), board_frame.CUBE, t)))
        if geo.rise[i] is not None:
            out.append(("rise", i, _rect(geo.rise[i])))
        out.append(("colour", i, _on_paper(_rect(vs._box(cx, cy, vs.COLOUR_BOX)), board_frame.CUBE, t)))
    for s, (paper, front) in enumerate(geo.stage_rois):
        out.append(("square", s, _rect(paper)))
        out.append(("front", s, _on_paper(_rect(front), board_frame.CUBE, t)))
    return [(w, i, tuple(v * 1000 for v in r)) for w, i, r in out]  # type: ignore[misc]


def roi_mask(paper: str, boxes: list, grow_mm: float = 0.0, shape: tuple[int, int] | None = None) -> np.ndarray:
    """The page pixels (DPI) inside any of `boxes` (board mm) grown by
    `grow_mm`. A box that leaves the page is an error, not sliced away."""
    w, h = mc.PAPERS[paper].page
    shape = shape or (round(h / 25.4 * DPI), round(w / 25.4 * DPI))
    px0, py0, px1, py1 = mc.page_box(paper)
    m = np.zeros(shape, bool)
    for what, i, (x0, y0, x1, y1) in boxes:
        if x0 - grow_mm < px0 or y0 - grow_mm < py0 or x1 + grow_mm > px1 or y1 + grow_mm > py1:
            raise ValueError(f"{what} {i} ({x0:.1f}, {y0:.1f}, {x1:.1f}, {y1:.1f}) +{grow_mm} mm leaves the {paper} page")
        u0, v1 = mc.to_px(paper, x0 - grow_mm, y0 - grow_mm, DPI)
        u1, v0 = mc.to_px(paper, x1 + grow_mm, y1 + grow_mm, DPI)
        m[math.floor(v0) : math.ceil(v1), math.floor(u0) : math.ceil(u1)] = True
    return m


def marker_mask(paper: str, shape: tuple[int, int], grow_mm: float = 0.2) -> np.ndarray:
    """The four markers' black-bordered squares (the camera's own targets)."""
    h = mc.MARKER / 2
    return roi_mask(paper, [("m", i, (x - h, y - h, x + h, y + h)) for i, (x, y) in mc.MARKER_CENTRES.items()], grow_mm, shape)


# lighting, colours

LIGHTS = ["nominal", "dim", "bright", "gradient", "gamma08", "gamma12", "noisy"]


def light(img: np.ndarray, case: str, seed: int = 0, noise: float = 2.5, blur: float = 0.7) -> np.ndarray:
    """`img` (BGR) under one lighting case: a gain (dim 0.6, bright 1.3 with
    clipping), a left-right gradient with a vignette, a gamma, then a slight
    blur and sensor noise (stronger for "noisy")."""
    f = img.astype(np.float32) / 255.0
    h, w = f.shape[:2]
    if case == "dim":
        f *= 0.6
    elif case == "bright":
        f *= 1.3
    elif case == "gradient":
        ys, xs = np.mgrid[0:h, 0:w].astype(np.float32)
        r2 = ((xs - w / 2) / (w / 2)) ** 2 + ((ys - h / 2) / (h / 2)) ** 2
        f *= ((0.75 + 0.4 * xs / w) * (1.0 - 0.18 * r2))[..., None]
    elif case == "gamma08":
        f = np.clip(f, 0, 1) ** 0.8
    elif case == "gamma12":
        f = np.clip(f, 0, 1) ** 1.2
    elif case == "noisy":
        noise, blur = 6.0, 1.1
    f = np.clip(f, 0, 1) * 255.0
    if blur > 0:
        f = cv2.GaussianBlur(f, (0, 0), blur)
    if noise > 0:
        f += np.random.default_rng(seed).normal(0, noise, f.shape).astype(np.float32)
    return np.clip(f, 0, 255).astype(np.uint8)


def _hsv(img: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Hue, saturation, value of an image or of a list of BGR pixels (n, 3)."""
    flat = img.ndim == 2
    hsv = cv2.cvtColor(img.reshape(-1, 1, 3) if flat else img, cv2.COLOR_BGR2HSV)
    if flat:
        hsv = hsv.reshape(-1, 3)
    return hsv[..., 0].astype(int), hsv[..., 1].astype(int), hsv[..., 2].astype(int)


def red_px(img: np.ndarray) -> np.ndarray:
    """cube_colour's red, per pixel."""
    hue, sat, val = _hsv(img)
    return (val > vs.BLACK_VALUE_MAX) & (sat >= vs.RED_SAT_MIN) & ((hue <= vs.RED_HUE_MAX) | (hue >= vs.RED_HUE_WRAP))


def black_px(img: np.ndarray) -> np.ndarray:
    """cube_colour's black, per pixel."""
    return _hsv(img)[2] <= vs.BLACK_VALUE_MAX


def test_no_pixel_anywhere_on_the_sheet_reads_red_in_any_light(a3: np.ndarray) -> None:
    assert not red_px(a3).any()
    for case in LIGHTS:
        assert not red_px(light(a3[::3, ::3], case, noise=0.0, blur=0.0)).any(), case


def test_cells_and_spots_hold_no_black_red_or_solid_mark_in_any_light(a3: np.ndarray) -> None:
    """Inside every cell's and spot's inner gold frame: no pixel cube_colour calls red or black, in any light;
    the ticks, pips and numbers are thin (nothing survives SOLID_KERNEL)."""
    ppm = DPI / 25.4
    shape = a3.shape[:2]
    inset = mc.BORDER_IN + mc.INNER_W  # inside the inner gold line
    polys = [("cell", i, mc._rounded_box(*mc.slot_box(i, inset), 0.5)) for i in range(9)]
    h = mc.SPOT_IVORY / 2 - 0.3  # inside the 40 mm ivory, clear of its gold frame
    polys += [("spot", i, mc._rounded_box(x - h, y - h, x + h, y + h, 0.5)) for i, (x, y) in enumerate(mc.SPOT_CENTRES)]

    def poly_mask(pts: tuple) -> np.ndarray:
        m = np.zeros(shape, np.uint8)
        px = np.array([mc.to_px("a3", x, y, DPI) for x, y in pts])
        cv2.fillPoly(m, [np.round(px * 16).astype(np.int32)], 1, cv2.LINE_8, 4)
        return m.astype(bool)

    masks = [(what, i, poly_mask(pts)) for what, i, pts in polys]
    for case in LIGHTS:
        lit = light(a3, case, noise=0.0, blur=0.0) if case != "nominal" else a3
        for what, i, m in masks:
            assert not red_px(lit[m]).any(), (case, what, i)
            assert not black_px(lit[m]).any(), (case, what, i)
    # Change against plain ivory as the camera's change rule sees it, opened
    # with the cube kernel: nothing is left (ticks and numbers are strokes).
    g = cv2.cvtColor(a3, cv2.COLOR_BGR2GRAY).astype(int)
    ivory_g = int(cv2.cvtColor(np.uint8([[mc.bgr(mc.IVORY)]]), cv2.COLOR_BGR2GRAY)[0, 0])
    sat = _hsv(a3)[1]
    change = ((np.abs(g - ivory_g) > vs.GREY_DIFF) | (sat > vs.SAT_DIFF)).astype(np.uint8)
    k = round(vs.SOLID_KERNEL * ppm)
    for what, i, m in masks:
        rows, cols = np.nonzero(m)
        win = (change * m)[rows.min() : rows.max() + 1, cols.min() : cols.max() + 1]
        assert win.any() if what == "cell" else True  # the ticks are there
        assert not cv2.morphologyEx(win, cv2.MORPH_OPEN, np.ones((k, k), np.uint8)).any(), (what, i)


def test_no_decoration_lies_in_a_box_the_lab_camera_samples() -> None:
    """The title, the reserve's label, numerals and crest and the corner diamonds
    stay DECOR_CLEAR mm outside every vision ROI at the lab pose. The table
    border and the divider are hairline gold lines (in the
    reference, never red or black) that a steep view crosses by Squares 4
    and 5; the detection tests below show they change no reading."""
    boxes = footprints(LAB)
    for item in mc.scene("a3"):
        if item.kind != "decor":
            continue
        if item.name in ("table", "divider") and item.op == "line":
            assert item.op == "line" and item.width <= 0.6 and item.colour == mc.GOLD
            continue
        for x0, y0, x1, y1 in item.boxes():
            for what, i, (bx0, by0, bx1, by1) in boxes:
                gap = max(bx0 - x1, x0 - bx1, by0 - y1, y0 - by1)
                assert gap >= mc.DECOR_CLEAR, (item.name, what, i, gap)


def test_the_felt_is_table_to_the_camera_not_a_black_cube() -> None:
    """#145A3A (baize) is V 90 printed: dark enough to read black by value
    once dimmed. With the casino profile it is felt in every light
    (vision_state.felt_mask) and never votes black in cube_colour; a black
    cube's top in the same light is no felt and still votes black. v2's
    paper path (felt=False) is unchanged."""
    felt = np.full((20, 20, 3), mc.bgr(mc.EMERALD), np.uint8)
    cube = np.full((20, 20, 3), BLACK_CUBE, np.uint8)
    assert int(_hsv(felt)[2][0, 0]) == 90
    for case in LIGHTS:
        f = light(felt, case, noise=0.0, blur=0.0)
        c = light(cube, case, noise=0.0, blur=0.0)

        def hsv(img: np.ndarray) -> np.ndarray:  # as _Views: blurred 5x5 first
            return cv2.cvtColor(cv2.GaussianBlur(img, (5, 5), 0), cv2.COLOR_BGR2HSV)

        assert vs.felt_mask(hsv(f)).all(), case
        assert not vs.felt_mask(hsv(c)).any(), case
        assert vs.cube_colour(f, felt=True) == vs.EMPTY, case
        assert vs.cube_colour(c, felt=True) == vs.O, case
    assert vs.cube_colour(light(felt, "dim", noise=0.0, blur=0.0)) == vs.O  # without the felt rule: a black O


# the D435's view, rendered
#
# The PNG as a flat texture through vision.py's K at the lab pose (LAB) or
# the near pose, supersampled 3x and averaged down (each pixel integrates the
# paper under it), then the cubes (tests/test_vision_state.draw_cube: a top
# and three shades of side), then the light (LIGHTS), blur and noise.

TEX_PPM = 4.0  # texture px per mm
SS = 3  # supersampling
TABLE = (75, 75, 75)  # the dark table round the sheet (BGR)
RED, BLACK_CUBE = (40, 40, 200), (45, 45, 45)  # BGR, as test_vision_state
_warped: dict = {}


def _texture(page: np.ndarray) -> np.ndarray:
    s = TEX_PPM * 25.4 / DPI
    return cv2.resize(page, None, fx=s, fy=s, interpolation=cv2.INTER_AREA)


def v2_page() -> np.ndarray:
    """The v2 sheet's markers (60 mm, 4 mm quiet zone, make_board_a3) on white
    A3, for the pose comparison: only the markers matter to the pose."""
    ppm = DPI / 25.4
    w, h = mb.PAGE
    img = np.full((round(h * ppm), round(w * ppm), 3), 250, np.uint8)
    for mid, (mx, my) in mb.MARKERS.items():
        x0 = (mb.CENTRE[0] + mx - mb.MARKER / 2) * ppm
        y0 = (h - mb.CENTRE[1] - my - mb.MARKER / 2) * ppm
        s = mb.MARKER / 6 * ppm
        for r, row in enumerate(mb.modules(mid, False)):
            for c, black in enumerate(row):
                if black:
                    img[round(y0 + r * s) : round(y0 + (r + 1) * s), round(x0 + c * s) : round(x0 + (c + 1) * s)] = 0
    return img


def view(page: np.ndarray, pose: np.ndarray, key: str, paper: str = "a3") -> np.ndarray:
    """The flat sheet as the camera at `pose` sees it (no cubes, no light), cached."""
    if (key, id(pose)) in _warped:
        return _warped[(key, id(pose))]
    tex = _texture(page)
    w, h = mc.PAPERS[paper].page
    cx, cy = mc.PAPERS[paper].centre
    corners = np.array([(-cx, h - cy, 0), (w - cx, h - cy, 0), (w - cx, -cy, 0), (-cx, -cy, 0)]) / 1000
    ks = K.copy()
    ks[:2] *= SS
    ks[0, 2], ks[1, 2] = (K[0, 2] + 0.5) * SS - 0.5, (K[1, 2] + 0.5) * SS - 0.5
    rvec, _ = cv2.Rodrigues(pose[:3, :3])
    img, _ = cv2.projectPoints(corners, rvec, pose[:3, 3], ks, DIST)
    th, tw = tex.shape[:2]
    src = np.float32([[-0.5, -0.5], [tw - 0.5, -0.5], [tw - 0.5, th - 0.5], [-0.5, th - 0.5]])
    hm = cv2.getPerspectiveTransform(src, img.reshape(4, 2).astype(np.float32))
    big = cv2.warpPerspective(tex, hm, (1280 * SS, 720 * SS), flags=cv2.INTER_LINEAR, borderValue=TABLE)
    out = cv2.resize(big, (1280, 720), interpolation=cv2.INTER_AREA)
    _warped[(key, id(pose))] = out
    return out


def shot(
    page: np.ndarray,
    pose: np.ndarray,
    case: str = "nominal",
    seed: int = 0,
    cells: dict[int, tuple[int, int, int]] | None = None,
    squares: dict[int, tuple[int, int, int]] | None = None,
    key: str = "casino",
) -> np.ndarray:
    """One camera frame: the sheet, cubes (cell or 0-based square -> BGR
    colour) far to near, then the light, blur and noise."""
    img = view(page, pose, key).copy()
    cam = -pose[:3, :3].T @ pose[:3, 3]
    spots = [(board_frame.cell_in_board(c)[:2], col) for c, col in (cells or {}).items()]
    spots += [(board_frame.STAGING[s], col) for s, col in (squares or {}).items()]
    for (x, y), col in sorted(spots, key=lambda q: -math.hypot(q[0][0] - cam[0], q[0][1] - cam[1])):
        draw_cube(img, x, y, col, pose)
    return light(img, case, seed)


def _pose_error(t: np.ndarray, truth: np.ndarray) -> tuple[float, float]:
    """(mm, deg) between two board poses, in the true board's frame."""
    e = np.linalg.inv(truth) @ t
    angle = math.degrees(math.acos(max(-1.0, min(1.0, (np.trace(e[:3, :3]) - 1) / 2))))
    return float(np.linalg.norm(e[:3, 3]) * 1000), angle


def _fit(frame: np.ndarray) -> tuple[bf.BoardFix | None, list]:
    corners, ids, _ = bf.detector().detectMarkers(frame)
    return bf.fit_board(corners, ids, K, DIST), corners


@pytest.mark.parametrize("pose", ["lab", "near"])
def test_the_board_camera_finds_the_casino_sheet_in_every_light(
    a3: np.ndarray, pose: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HRI_BOARD", "casino")
    truth = {"lab": LAB, "near": NEAR}[pose]
    for n, case in enumerate(LIGHTS):
        fix, corners = _fit(shot(a3, truth, case, seed=n))
        assert fix is not None and fix.markers == (0, 1, 2, 3), case
        assert fix.reproj_px < 1.0, (case, fix.reproj_px)
        mm, deg = _pose_error(fix.t_cam_board, truth)
        assert mm < 2.0 and deg < 0.3, (case, mm, deg)
        sides = [np.linalg.norm(np.diff(np.asarray(c).reshape(4, 2), axis=0, append=np.asarray(c).reshape(4, 2)[:1]), axis=1) for c in corners]
        print(f"{pose} {case}: reprojection {fix.reproj_px:.2f} px, pose {mm:.2f} mm {deg:.3f} deg, "
              f"marker sides {min(map(min, sides)):.1f}-{max(map(max, sides)):.1f} px "
              f"({min(map(min, sides)) / 6:.1f}-{max(map(max, sides)) / 6:.1f} px per module)")
    # The 60 mm size on the 27 mm sheet: never a board at the right place.
    monkeypatch.setenv("HRI_BOARD", "v2")
    wrong, _ = _fit(shot(a3, truth))
    assert wrong is None or _pose_error(wrong.t_cam_board, truth)[0] > 100


def _vision(frame: np.ndarray, pose: np.ndarray) -> vs.BoardVision:
    """BoardVision as the runner makes it: five squares, the fitted pose."""
    fix, _ = _fit(frame)
    assert fix is not None
    return vs.BoardVision(K, DIST, fix.t_cam_board, frame, staging_squares=5, debounce=3)


def test_the_empty_casino_sheet_reads_empty_in_every_light(a3: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> None:
    """No cell or staging square reads a cube, and no cell's colour box reads
    red or black (a forced "the board is clear" is taken), in any light."""
    monkeypatch.setenv("HRI_BOARD", "casino")
    for case in LIGHTS:
        bv = _vision(shot(a3, LAB, case, seed=100), LAB)
        for seed in (1, 2, 3, 4):
            vf = bv.observe(shot(a3, LAB, case, seed=seed))
            assert vf.valid and not vf.occluded and not vf.board_moved, case
            assert vf.board == [vs.EMPTY] * 9, (case, [c.raw for c in vf.cells])
        assert vf.stable, case
        feats, staged, colours = bv.features(shot(a3, LAB, case, seed=5))
        assert [f.colour for f in feats] == [""] * 9, case
        assert all(s < vs.STAGE_SOLID for s in staged), (case, staged)
        assert [bv.square_state(i) for i in range(5)] == [vs.EMPTY] * 5, case
        assert not any(vf.staged), case
        assert bv.reset_reference(shot(a3, LAB, case, seed=6), force=True), (case, bv.reset_refused)


# Cubes go down three cells at a time (SWEEP_CELLS is 4: more at once is a
# hand), each group in both colours, and on all five spots at once.
CELL_GROUPS = ((0, 4, 8), (1, 5, 6), (2, 3, 7))
Margins = dict[tuple[str, int, str], dict[str, float]]  # (cell|spot, i, colour) -> worst margins


def _colour_share(bv: vs.BoardVision, frame: np.ndarray, box: tuple[slice, slice], colour: str) -> float:
    """The share of the colour box that votes `colour` (red or black), as cube_colour counts it."""
    v = vs._Views(frame, bv._h0, bv._hz, bv._base)
    px = v.topz[box][bv._base.greyz[box] > 0]
    return float((red_px(px) if colour == "red" else black_px(px)).mean())


def _note(margins: Margins, key: tuple[str, int, str], **m: float) -> None:
    worst = margins.setdefault(key, {})
    for k, v in m.items():
        worst[k] = min(worst.get(k, v), v)


@pytest.mark.parametrize("case", LIGHTS)
def test_every_cell_and_spot_reads_red_and_black_cubes_in_every_light(
    a3: np.ndarray, case: str, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A red X and a black O cube (40 mm) on each of the nine cells and the
    five spots read as their colour, whoever is due to move (the mover is the
    other mark, so only the colour can give the right one), and the board
    reads empty again once they are lifted. Every reading clears its
    threshold; the worst margins are printed (-s) for the report."""
    monkeypatch.setenv("HRI_BOARD", "casino")
    margins: Margins = {}
    bv = _vision(shot(a3, LAB, case, seed=100), LAB)
    seed = 0
    for group in CELL_GROUPS:
        for colour, mark, mover in (("red", vs.X, vs.O), ("black", vs.O, vs.X)):
            bv.set_expected([vs.EMPTY] * 9, mover)
            cubes = dict.fromkeys(group, RED if colour == "red" else BLACK_CUBE)
            for _ in range(4):
                seed += 1
                frame = shot(a3, LAB, case, seed=seed, cells=cubes)
                vf = bv.observe(frame)
            want = [mark if c in group else vs.EMPTY for c in range(9)]
            assert vf.board == want, (case, colour, group, vf.board, [c.raw for c in vf.cells])
            feats, _, _ = bv.features(frame)
            for c in group:
                f = feats[c]
                _note(
                    margins,
                    ("cell", c, colour),
                    top=f.top_solid - vs.O_TOP_SOLID,
                    paper=f.solid - vs.O_BASE_SOLID,
                    rise=(f.rise - vs.O_RISE) if f.rise is not None else 1.0,
                    vote=_colour_share(bv, frame, bv._colour_rois[c], colour) - 0.5,
                )
            for _ in range(4):
                seed += 1
                vf = bv.observe(shot(a3, LAB, case, seed=seed))
            assert vf.board == [vs.EMPTY] * 9, (case, colour, group, "lifted", [c.raw for c in vf.cells])
    for colour, state in (("black", vs.O), ("red", vs.X)):
        squares = dict.fromkeys(range(5), RED if colour == "red" else BLACK_CUBE)
        for _ in range(4):
            seed += 1
            frame = shot(a3, LAB, case, seed=seed, squares=squares)
            bv.observe(frame)
        assert [bv.square_state(i) for i in range(5)] == [state] * 5, (case, colour)
        assert [bv.has_staged_cube(i) for i in range(5)] == [colour == "black"] * 5, (case, colour)
        _, staged, _ = bv.features(frame)
        for i in range(5):
            _note(
                margins,
                ("spot", i, colour),
                solid=staged[i] - vs.STAGE_SOLID,
                vote=_colour_share(bv, frame, bv._stage_colour_rois[i], colour) - 0.5,
            )
        for _ in range(4):
            seed += 1
            bv.observe(shot(a3, LAB, case, seed=seed))
        assert [bv.square_state(i) for i in range(5)] == [vs.EMPTY] * 5, (case, colour, "lifted")
    worst = min((v, f"{w} {i} {c} {k}") for (w, i, c), m in margins.items() for k, v in m.items())
    print(f"{case}: worst margin {worst[0]:+.2f} ({worst[1]})")
    assert len(margins) == 2 * (9 + 5) and worst[0] > 0, worst


def _spread(page: np.ndarray, pose: np.ndarray, key: str, case: str, n: int = 20) -> tuple[float, float, int]:
    """(pose_spread m, mean reprojection px, frames missing a card) over the
    first `n` noisy renders that fit all four cards (as BoardFollow takes
    them; a frame without all four resets its window)."""
    poses, errs, missed, seed = [], [], 0, 0
    while len(poses) < n:
        fix, _ = _fit(shot(page, pose, case, seed=1000 + seed, key=key))
        seed += 1
        if fix is None or len(fix.markers) < 4:
            missed += 1
            assert missed <= n, (key, case, "the cards are not found")
            continue
        poses.append(fix.t_cam_board)
        errs.append(fix.reproj_px)
    return vs.pose_spread(poses), float(np.mean(errs)), missed


def test_the_casino_pose_is_steady_enough_to_follow(a3: np.ndarray, monkeypatch: pytest.MonkeyPatch) -> None:
    """Over 20 noisy renders the pose's spread at the farthest cell or square
    (vision_state.pose_spread, what the follow code limits) for the casino
    sheet and the v2 sheet: the casino's under FOLLOW_MAX_SPREAD_M. With the
    usual noise no frame misses a card."""
    v2 = v2_page()
    for pose_name, pose in (("lab", LAB), ("near", NEAR)):
        for case in ("nominal", "noisy"):
            monkeypatch.setenv("HRI_BOARD", "casino")
            casino, e_c, m_c = _spread(a3, pose, "casino", case)
            monkeypatch.setenv("HRI_BOARD", "v2")
            old, e_v, m_v = _spread(v2, pose, "v2", case)
            print(
                f"{pose_name} {case}: spread casino {casino * 1000:.3f} mm ({e_c:.2f} px, {m_c} frames missed a card), "
                f"v2 {old * 1000:.3f} mm ({e_v:.2f} px, {m_v} missed)"
            )
            assert casino < vs.FOLLOW_MAX_SPREAD_M, (pose_name, case, casino)
            if case == "nominal":
                assert m_c == 0, (pose_name, m_c)


def test_a_box_off_the_page_is_an_error_not_sliced_away() -> None:
    with pytest.raises(ValueError, match="front 3 .* leaves the a3 page"):
        roi_mask("a3", [("front", 3, (250.0, 90.0, 280.0, 110.0))])


@pytest.mark.parametrize("pose", ["lab", "near"])
def test_no_ghost_marker_anywhere_on_the_empty_sheet(a3: np.ndarray, pose: str) -> None:
    """The detector (error correction 1.0) reads no ArUco id but the four
    cards on the empty sheet: 42 frames a pose (7 lights, 6 seeds), 84 in
    all. Any other id is taken for a piece marker (piece_markers), and on a
    staging spot for a staged cube. A light box framed by felt (an ivory
    label) did read as id 37, a filled suit by the page corner nearest the
    camera as 16, 17 and 38 (one-off sweeps of 1400-2800 frames; the review's
    2520-frame sweep of this sheet found none)."""
    truth = {"lab": LAB, "near": NEAR}[pose]
    det = bf.detector()
    for case in LIGHTS:
        for seed in range(6):
            _, ids, _ = det.detectMarkers(shot(a3, truth, case, seed=200 + seed))
            got = set() if ids is None else {int(i) for i in ids.ravel()}
            assert got <= {0, 1, 2, 3}, (pose, case, seed, sorted(got))


def test_the_board_is_centred_and_the_reserve_balanced() -> None:
    """The left medallions' gold border and Squares 4 and 5's slot frames lie
    equally far from the page's left and right edges; the table's inner gold
    line runs TABLE_LINES[-1] in on all four sides; the reserve's label is
    centred between the columns (the divider: test_the_reserve_is_padded_equally)."""
    scene = mc.scene("a3")
    x0, y0, x1, y1 = mc.page_box("a3")
    left, right = mc.footprint_x()
    assert left - x0 == pytest.approx(x1 - right, abs=1e-6)
    inner = min((it for it in scene if it.name == "table"), key=lambda it: it.width)
    xs, ys = [p[0] for p in inner.pts], [p[1] for p in inner.pts]
    d = mc.TABLE_LINES[-1][0]
    assert (min(xs) - x0, x1 - max(xs), min(ys) - y0, y1 - max(ys)) == pytest.approx((d, d, d, d))
    label = [it for it in scene if it.name == "panel label"]
    lx0 = min(it.pts[0][0] for it in label)
    lx1 = max(it.pts[0][0] + mc.times_bold_width(it.text, it.cap) for it in label)
    cols = sorted({x for x, _ in mc.SPOT_CENTRES})
    assert (lx0 + lx1) / 2 == pytest.approx((cols[0] + cols[-1]) / 2, abs=0.05)


def test_everything_printed_clears_the_printer_margin() -> None:
    """Printers keep up to 1/4 inch of the edge blank: nothing but the felt
    comes closer than EDGE (6 mm) to any edge, and the reserve's label and
    the emblem sit inside the table's inner gold border."""
    x0, y0, x1, y1 = mc.page_box("a3")
    items = [it for it in mc.scene("a3") if it.kind != "felt"]
    inner = mc.TABLE_LINES[-1][0] + mc.TABLE_LINES[-1][1] / 2
    text = [b for it in items if it.op == "text" or it.name == "emblem rule" for b in it.boxes()]
    assert text and max(b[3] for b in text) <= y1 - inner - 2.0 and max(b[2] for b in text) <= x1 - inner - 2.0
    for it in items:
        for bx0, by0, bx1, by1 in it.boxes():
            assert bx0 >= x0 + mc.EDGE - 1e-9 and by0 >= y0 + mc.EDGE - 1e-9, it.name
            assert bx1 <= x1 - mc.EDGE + 1e-9 and by1 <= y1 - mc.EDGE + 1e-9, it.name


# Camera envelope: down angle (deg), distance (m) from the board, and
# bearing offset (deg) from the lab camera's, round the board's middle.
ENVELOPE = {"down": (46.0, 60.0), "dist": (0.9, 1.4), "bearing": (-30.0, 30.0)}


def envelope_poses() -> list[tuple[float, float, float]]:
    """Its eight corners, its centre and the centre lines' ends."""
    (d0, d1), (r0, r1), (b0, b1) = ENVELOPE.values()
    dm, rm = (d0 + d1) / 2, (r0 + r1) / 2
    corners = [(d, r, b) for d in (d0, d1) for r in (r0, r1) for b in (b0, b1)]
    lines = [(d0, rm, 0.0), (d1, rm, 0.0), (dm, r0, 0.0), (dm, r1, 0.0), (dm, rm, b0), (dm, rm, b1)]
    return [*corners, (dm, rm, 0.0), *lines]


def _envelope_check(page: np.ndarray, pose: np.ndarray, case: str, s0: int) -> list[str]:
    """What reads wrong at `pose` in one light (one frame per reading, from
    seed s0): the empty sheet (no cube shape, no colour, no ghost id), and a
    red and a black cube on each cell and on all five spots."""
    base = shot(page, pose, case, seed=s0)
    fix, _ = _fit(base)
    if fix is None:  # the runner's fit: three cards or more
        return ["no board fit"]
    bv = vs.BoardVision(K, DIST, fix.t_cam_board, base, staging_squares=5)
    bad = []
    _, ids, _ = bf.detector().detectMarkers(shot(page, pose, case, seed=s0 + 1))
    if ids is not None and {int(i) for i in ids.ravel()} - {0, 1, 2, 3}:
        bad.append("ghost id")
    feats, staged, _ = bv.features(shot(page, pose, case, seed=s0 + 2))
    bad += [f"empty cell {i}" for i, f in enumerate(feats) if vs.classify(f)[0] != vs.EMPTY or f.colour]
    bad += [f"empty spot {i + 1}" for i, x in enumerate(staged) if x >= vs.STAGE_SOLID]
    for colour, mark, name in ((RED, vs.X, "red"), (BLACK_CUBE, vs.O, "black")):
        for c in range(9):
            f = bv.features(shot(page, pose, case, seed=s0 + 3, cells={c: colour}))[0][c]
            if vs.classify(f)[0] != vs.O or f.colour != mark:
                bad.append(f"{name} cell {c} (top {f.top_solid:.2f}, rise {f.rise}, colour {f.colour!r})")
        _, st, cols = bv.features(shot(page, pose, case, seed=s0 + 4, squares=dict.fromkeys(range(5), colour)))
        bad += [f"{name} spot {i + 1} (solid {st[i]:.2f})" for i in range(5) if st[i] < vs.STAGE_SOLID or cols[i] != mark]
    return bad


@pytest.mark.parametrize("down,dist,bearing", envelope_poses())
def test_every_cell_and_spot_reads_across_the_camera_envelope(
    a3: np.ndarray, down: float, dist: float, bearing: float, monkeypatch: pytest.MonkeyPatch
) -> None:
    """At the envelope's corners, centre and centre lines (ENVELOPE), in
    nominal and dim light, three seeds each: the empty sheet reads empty and
    every cell and spot reads a red X and a black O cube (about 2.5 s a pose)."""
    monkeypatch.setenv("HRI_BOARD", "casino")
    cam = -LAB[:3, :3].T @ LAB[:3, 3]
    lab_bearing = math.degrees(math.atan2(cam[1], cam[0] - 0.03))
    pose = _eye(down, lab_bearing + bearing, dist)
    bad = [
        f"{case}/{s0}: {b}"
        for case in ("nominal", "dim")
        for s0 in (0, 1000, 2000)
        for b in _envelope_check(a3, pose, case, s0)
    ]
    _warped.clear()
    assert not bad, bad


# layout and symmetry (2026-12-03)


def _ink_box(page: np.ndarray, items: list, grow: float = 1.0) -> tuple[float, float]:
    """The x range (board mm) of the gold ink the rendered PNG shows inside
    the items' boxes (grown by `grow` mm): what the eye sees, side bearings
    and all."""
    x0 = min(b[0] for it in items for b in it.boxes()) - grow
    y0 = min(b[1] for it in items for b in it.boxes()) - grow
    x1 = max(b[2] for it in items for b in it.boxes()) + grow
    y1 = max(b[3] for it in items for b in it.boxes()) + grow
    u0, v0 = mc.to_px("a3", x0, y1, DPI)
    u1, v1 = mc.to_px("a3", x1, y0, DPI)
    win = page[round(v0) : round(v1) + 1, round(u0) : round(u1) + 1].astype(int)
    gold = np.abs(win - np.array(mc.bgr(mc.GOLD))).max(axis=2) < 60
    cols = np.nonzero(gold.any(axis=0))[0]
    assert len(cols), [it.name for it in items]
    ppm = DPI / 25.4
    return x0 + (cols.min() + round(u0) - u0) / ppm, x0 + (cols.max() + 1 + round(u0) - u0) / ppm


def _reserve_axis() -> float:
    cols = sorted({x for x, _ in mc.SPOT_CENTRES})
    return (cols[0] + cols[-1]) / 2


def test_slim_medallions_and_spot_slots() -> None:
    """The cards' medallions (ink, gold line included) at most 44 mm (was
    47.1; the 8 mm quiet zone stays: 3.5-6 mm lost cards in noisy light at
    the lab pose), the spots' slots (frame included) at most 43 mm round the
    exact 40 mm guide."""
    med = [b for it in mc.scene("a3") if it.name in ("quiet 0", "medallion 0") for b in it.boxes()]
    assert max(b[2] for b in med) - min(b[0] for b in med) <= 44.0
    spot = [b for it in mc.scene("a3") if it.name in ("spot slot 1", "spot 1") for b in it.boxes()]
    assert max(b[2] for b in spot) - min(b[0] for b in spot) <= 43.0
    guide = next(it for it in mc.scene("a3") if it.name == "spot 1 guide")
    gx = [p[0] for p in guide.pts]
    assert max(gx) - min(gx) == pytest.approx(40.0)


def test_the_top_rim_is_open_felt(a3: np.ndarray) -> None:
    """No text and no ornament above the 3x3 arena (left of the divider)
    between the table's inner border and the top cards' medallions: in the
    scene, and no gold ink in the rendered strip between the top cards. The
    reserve's label, right of the divider, may sit there; it must clear the
    numerals."""
    scene = mc.scene("a3")
    top_med = max(b[3] for it in scene if it.kind == "marker" for b in it.boxes())
    x0, y0, x1, y1 = mc.page_box("a3")
    inner = y1 - mc.TABLE_LINES[-1][0]
    div = min(b[0] for it in scene if it.name == "divider" for b in it.boxes())
    for it in scene:
        if it.kind == "decor" and it.name not in ("table", "corner", "divider"):
            for b in it.boxes():
                assert b[0] >= div or b[3] <= top_med, it.name
    label = min(b[1] for it in scene if it.name == "panel label" for b in it.boxes())
    numerals = max(b[3] for it in scene if it.name.startswith("numeral") for b in it.boxes())
    assert label - numerals >= 2.0
    # The rendered strip between the top cards' medallions, below the border.
    left = max(b[2] for it in mc.scene("a3") if it.name == "quiet 0" for b in it.boxes()) + 2.0
    u0, v0 = mc.to_px("a3", left, inner - 1.5, DPI)
    u1, v1 = mc.to_px("a3", -left, top_med - 2.0, DPI)
    strip = a3[round(v0) : round(v1), round(u0) : round(u1)].astype(int)
    gold = np.abs(strip - np.array(mc.bgr(mc.GOLD))).max(axis=2) < 60
    assert not gold.any()


def test_no_crest_suits_or_top_title() -> None:
    names = {it.name for it in mc.scene("a3")}
    assert not names & {"crest", "ornament", "title"}


def test_the_page_margins_are_equal() -> None:
    x0, _, x1, _ = mc.page_box("a3")
    left, right = mc.footprint_x()
    ink = [b for it in mc.scene("a3") if it.kind in ("marker", "ivory", "mark") for b in it.boxes()]
    assert min(b[0] for b in ink) == pytest.approx(left, abs=0.05)
    assert max(b[2] for b in ink) == pytest.approx(right, abs=0.05)
    assert abs((left - x0) - (x1 - right)) < 0.1


def test_the_reserve_is_padded_equally() -> None:
    """Felt from the divider's ink to Squares 1-3's frames equals the felt
    from Squares 4-5's frames to the inner border line."""
    scene = mc.scene("a3")
    _, _, x1, _ = mc.page_box("a3")
    div = max(b[2] for it in scene if it.name == "divider" and len(it.pts) == 2 for b in it.boxes())
    spots = [b for it in scene if it.name.startswith("spot ") and not it.name.endswith("guide") for b in it.boxes()]
    col1 = min(b[0] for b in spots)
    col2 = max(b[2] for b in spots)
    inner = x1 - mc.TABLE_LINES[-1][0] - mc.TABLE_LINES[-1][1] / 2
    assert abs((col1 - div) - (inner - col2)) < 0.1


def test_the_reserve_text_is_centred_in_the_rendered_png(a3: np.ndarray) -> None:
    """DEALER RESERVE, CASINO and TIC-TAC-ROBERTOE centred on the reserve's
    axis and each numeral on its spot, as rendered, within 0.3 mm."""
    scene = mc.scene("a3")
    for name in ("panel label", "emblem casino", "emblem title"):
        items = [it for it in scene if it.name == name]
        assert items, name
        a, b = _ink_box(a3, items)
        assert abs((a + b) / 2 - _reserve_axis()) < 0.3, (name, (a + b) / 2, _reserve_axis())
    for n, (sx, _) in zip(mc.NUMERALS, mc.SPOT_CENTRES, strict=True):
        a, b = _ink_box(a3, [it for it in scene if it.name == f"numeral {n}"])
        assert abs((a + b) / 2 - sx) < 0.3, (n, (a + b) / 2, sx)


def test_the_emblem_reads_casino_over_tic_tac_robertoe() -> None:
    scene = mc.scene("a3")
    casino = "".join(it.text for it in scene if it.name == "emblem casino")
    title = "".join(it.text for it in scene if it.name == "emblem title")
    assert casino == "CASINO" and title == "TIC-TAC-ROBERTOE"
    top = min(it.pts[0][1] for it in scene if it.name == "emblem casino")
    assert top > max(it.pts[0][1] for it in scene if it.name == "emblem title")


def test_the_divider_and_the_reserve_text_clear_the_cards_and_the_border() -> None:
    """The divider's ink keeps CARD_GAP from every card's medallion (with its
    gold line), and the reserve's label and numerals stay inside the table's
    inner gold line (neither was guarded)."""
    scene = mc.scene("a3")
    x0, y0, x1, y1 = mc.page_box("a3")
    off, w = mc.TABLE_LINES[-1]
    inner = (x0 + off + w / 2, y0 + off + w / 2, x1 - off - w / 2, y1 - off - w / 2)
    meds = [b for it in scene if it.kind == "marker" for b in it.boxes()]
    edge = mc.MED_LINES[-1][0] + mc.MED_LINES[-1][1] / 2  # the medallion's gold line, outside its box
    div = [b for it in scene if it.name == "divider" and len(it.pts) == 2 for b in it.boxes()]
    for dx0, _, dx1, _ in div:
        for mx0, _, mx1, _ in meds:
            gap = max(mx0 - edge - dx1, dx0 - (mx1 + edge))
            assert gap >= mc.CARD_GAP, gap
    text = [b for it in scene if it.name == "panel label" or it.name.startswith("numeral") for b in it.boxes()]
    for bx0, by0, bx1, by1 in text:
        assert inner[0] + 1.0 <= bx0 and bx1 <= inner[2] - 1.0
        assert inner[1] + 1.0 <= by0 and by1 <= inner[3] - 1.0
def _desk(a3: np.ndarray, monkeypatch: pytest.MonkeyPatch, tmp_path: Path):
    """Real casino BoardVision, a Runner on a UrArm (no hardware) and a temporary follow file."""
    from game import arm as arm_bridge
    from game import roberto_game
    from game import runner as web_runner
    from runner_fakes import LAB_1125, FakeHub
    monkeypatch.setenv("HRI_BOARD", "casino")
    t = [0.0]
    monkeypatch.setattr(vs.time, "monotonic", lambda: t[0])
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    run = web_runner.Runner(roberto_game.RobertoGame(quiet=True), FakeHub([]), arm, clock=lambda: 50.0, log=lambda s: None)
    cubes = {1: RED, 3: RED, 4: BLACK_CUBE, 5: BLACK_CUBE, 7: RED}
    bv = vs.BoardVision(
        K, DIST, _fit(shot(a3, LAB, "nominal", seed=100))[0].t_cam_board, shot(a3, LAB, "nominal", seed=100),
        staging_squares=5, debounce=3, follow=True, follow_check=run.follow_board,
    )  # fmt: skip
    run.vision, run.board_store = bv, tmp_path / "board_follow.json"
    bv.set_follow_ok(True)
    known = [vs.X if c == RED else vs.O if c == BLACK_CUBE else vs.EMPTY for c in (cubes.get(i) for i in range(9))]
    bv.set_expected(known, vs.O)
    return bv, run, t, cubes


SLID = LAB @ np.array([[1, 0, 0, 0.02], [0, 1, 0, 0], [0, 0, 1, 0], [0, 0, 0, 1.0]])  # the paper slid 20 mm


def _watch(bv, t, a3, pose, cubes, n):
    out = []
    for i in range(n):
        t[0] += 0.2
        out.append(bv.observe(shot(a3, pose, "nominal", seed=200 + i, cells=cubes)))
    return out


def _fill(bv, t, a3, cubes) -> None:
    """Cubes go down in groups of at most three (more at once reads as a hand)."""
    first = {k: v for k, v in cubes.items() if k in (1, 4, 7)}
    for group in (first, cubes):
        vf = _watch(bv, t, a3, LAB, group, 6)[-1]
        assert vf.stable and vf.reanchored is None, (group, vf.board)


def test_desk_a_five_cube_casino_board_nudged_is_followed_saved_and_the_next_move_judged(
    a3: np.ndarray, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from game import board_start

    bv, run, t, cubes = _desk(a3, monkeypatch, tmp_path)
    _fill(bv, t, a3, cubes)
    vfs = _watch(bv, t, a3, SLID, cubes, 15)
    done = [v for v in vfs if v.reanchored is not None]
    assert done, bv.follow_why
    run._followed(done[0].reanchored)
    saved = board_start.load_board_follow(run.board_store)
    assert saved["touch"] == board_start.board_touch(run.arm.s_lab) and saved["touch"] is not None
    cubes2 = {**cubes, 0: BLACK_CUBE}
    vfs = _watch(bv, t, a3, SLID, cubes2, 6)
    assert vfs[-1].board[0] == vs.O and vfs[-1].board[1] == vs.X and not vfs[-1].board_moved


def test_desk_a_removed_cube_with_a_flat_residue_is_not_followed(
    a3: np.ndarray, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    bv, run, t, cubes = _desk(a3, monkeypatch, tmp_path)
    _fill(bv, t, a3, cubes)
    gone = {k: v for k, v in cubes.items() if k != 4}
    vfs = _watch(bv, t, a3, SLID, gone, 15)
    assert all(v.reanchored is None for v in vfs) and not run.board_store.exists()
    assert "record" in bv.follow_why, bv.follow_why


def test_no_stray_cube_on_the_casino_sheet_in_any_light_or_beside_cubes(
    a3: np.ndarray, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """vision_state stray (2026-12-08): the felt, the light cases and five
    centred cubes never read as a cube over a cell line."""
    monkeypatch.setenv("HRI_BOARD", "casino")
    for case in LIGHTS:
        bv = _vision(shot(a3, LAB, case, seed=100), LAB)
        for seed in (1, 2, 3, 4):
            assert bv.observe(shot(a3, LAB, case, seed=seed)).stray == (), case
    bv, _run, t, cubes = _desk(a3, monkeypatch, tmp_path)
    _fill(bv, t, a3, cubes)
    assert all(v.stray == () for v in _watch(bv, t, a3, LAB, cubes, 6))
