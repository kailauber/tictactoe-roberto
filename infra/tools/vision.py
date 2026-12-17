#!/usr/bin/env python3
"""The D435 on the Mac: board cells and a cube, in robot coordinates.

    vision.py snap          frame with markers, board and cube drawn: ~/.hri/snap.png
    vision.py frame         one settled raw frame, nothing drawn: ~/.hri/frames/<time>.png
                            (for tuning, e.g. the red and black cube colours)
    vision.py board         board pose -> the nine cells, stored for place.py
    vision.py reference     empty-table frame for the cube finder (table clear, arm away)
    vision.py cube          the cube the finder sees, stored for place.py as supply
    vision.py tip           draw where hand-eye says the fingertip is (needs the NUC)
    vision.py board-ref     empty board and staging rows, the reference play.py reads
                            cells against: ~/.hri/board_ref.png
    vision.py tokens X|O    save a crop of every occupied cell as that mark
    vision.py train         fit the X/O classifier on the crops: ~/.hri/tokens.npz

Positions go through ~/.hri/handeye.yaml (camera in base_link) and are stored
in the pendant frame in place.py's lab.json (`camera_cells`, `camera_cube`).
Heights are never taken from the camera: place.py probes them.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import yaml

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ros2_ws/src/hri_tictactoe"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import place as P  # noqa: E402, N812
from hri_tictactoe import board_find, cell_read, token_shape  # noqa: E402
from hri_tictactoe.board_find import (  # noqa: E402
    BoardConfig,
    cells_in_base,
    detector,
    find_board,
)
from hri_tictactoe.cube_find import CubeConfig, find_cube, median_frame, project  # noqa: E402

from core import ur3e  # noqa: E402
from core.frames import pendant_to_base_link  # noqa: E402
from core.frames import pendant_xyz as to_pendant  # noqa: E402

HRI = Path.home() / ".hri"
HANDEYE = HRI / "handeye.yaml"
REFERENCE = HRI / "cube_ref_1280.png"
SNAP = HRI / "snap.png"
BOARD_REF = HRI / "board_ref.png"
FRAMES = HRI / "frames"  # vision.py frame: raw frames for tuning
TOKENS = HRI / "tokens"
TOKEN_MODEL = HRI / "tokens.npz"
INDEX = int(os.environ.get("HRI_CAMERA_INDEX", "0"))
# D435 colour, factory intrinsics at 1280x720. The Mac's
# 640x480 stream is a crop of this one (checked on lab frames 2026-11-12), so
# 1280x720 sees more of the table at a higher resolution.
SIZE = (1280, 720)
K = np.array([[918.239, 0, 637.673], [0, 916.401, 365.800], [0, 0, 1.0]])
DIST = np.zeros(5)


IMAGE: Path | None = None  # --image: a saved 1280x720 frame instead of the camera


IR_HINT = (
    "the board camera gives the D435's grey infrared stream (projector dots), not "
    "colour: find the colour index with `infra/tools/camcheck.py cameras`, then "
    "HRI_CAMERA_INDEX=<n> and retake `vision.py board-ref`"
)


def looks_infrared(frame: np.ndarray) -> bool:
    """True for the D435's infrared stream: all three channels equal (no
    webcam or colour stream delivers that)."""
    if frame is None or frame.ndim != 3 or frame.shape[2] < 3:
        return frame is not None and frame.ndim == 2
    s = frame[::4, ::4].astype(np.int16)
    same = (np.abs(s[..., 0] - s[..., 1]) <= 2) & (np.abs(s[..., 1] - s[..., 2]) <= 2)
    return bool(same.mean() >= 0.97)  # drawn overlays may colour a few pixels


# The D435 keeps adjusting exposure and white balance for seconds after it is
# opened: frames from the first second are green-tinted (paper saturation ~125
# against ~30 once settled, lab 2026-11-25), so a reference taken then makes
# every cell read changed later. References wait until the colour holds still.
SETTLE_MIN_S = 2.5  # never settled sooner than this after the first frame
SETTLE_HOLD_S = 1.5  # the colour must stay within SETTLE_TOL this long
SETTLE_TOL = 2.0  # grey levels, per channel mean and saturation mean
SETTLE_TIMEOUT_S = 15.0


def colour_sig(frame: np.ndarray) -> np.ndarray:
    """Per-channel means and the mean saturation of a frame (coarse, cheap)."""
    small = frame[::8, ::8]
    sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1].mean()
    return np.array([*small.reshape(-1, 3).mean(0), sat], float)


class Settle:
    """Feed frames with their time; `done` once the colour has held still."""

    def __init__(self) -> None:
        self.first: float | None = None
        self.hist: list[tuple[float, np.ndarray]] = []

    def add(self, frame: np.ndarray, t: float) -> bool:
        if self.first is None:
            self.first = t
        self.hist.append((t, colour_sig(frame)))
        self.hist = [(ti, si) for ti, si in self.hist if t - ti <= SETTLE_HOLD_S]
        return self.done(t)

    def done(self, t: float) -> bool:
        if self.first is None or t - self.first < SETTLE_MIN_S or len(self.hist) < 3:
            return False
        if self.hist[-1][0] - self.hist[0][0] < SETTLE_HOLD_S * 0.8:
            return False
        sig = np.array([si for _, si in self.hist])
        return bool((sig.max(0) - sig.min(0)).max() <= SETTLE_TOL)


def wait_settled(
    latest, size: tuple[int, int] = SIZE, timeout: float = SETTLE_TIMEOUT_S,
    clock=time.monotonic, sleep=time.sleep,
) -> tuple[np.ndarray | None, float]:
    """A frame from a camera thread's latest() once exposure and white balance
    have settled, and the seconds it took; (last frame or None, timeout) if not."""
    st, start, last = Settle(), clock(), None
    while clock() - start < timeout:
        f = latest()
        if f is not None and f is not last and (f.shape[1], f.shape[0]) == tuple(size):
            last = f
            if st.add(f, clock()):
                return f, clock() - start
        sleep(0.03)
    return last, timeout


def grab(n: int = 8) -> np.ndarray:
    if IMAGE is not None:
        img = cv2.imread(str(IMAGE))
        if img is None or (img.shape[1], img.shape[0]) != SIZE:
            raise SystemExit(f"{IMAGE}: not a {SIZE[0]}x{SIZE[1]} image")
        return img
    cap = cv2.VideoCapture(INDEX, cv2.CAP_AVFOUNDATION)
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, SIZE[0])
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, SIZE[1])
    frames: list[np.ndarray] = []
    st, start = Settle(), time.monotonic()
    while time.monotonic() - start < SETTLE_TIMEOUT_S:  # wait for the colour to settle
        ok, f = cap.read()
        if ok and (f.shape[1], f.shape[0]) == SIZE:
            frames = [*frames[-(n - 1):], f] if n > 1 else [f]
            if st.add(f, time.monotonic()) and len(frames) >= n:
                break
    cap.release()
    if len(frames) < n:
        raise SystemExit(
            "no camera frames: is the D435 on this Mac, and may this "
            "app use the camera (System Settings, Privacy, Camera)?"
        )
    return median_frame(frames[-n:])


def handeye() -> np.ndarray:
    if not HANDEYE.exists():
        raise SystemExit(f"{HANDEYE} missing: run infra/tools/handeye.py first")
    return np.array(yaml.safe_load(HANDEYE.read_text())["matrix"], float)


def draw_board(
    img: np.ndarray, t: np.ndarray, canvas: np.ndarray | None = None
) -> tuple[np.ndarray | None, str]:
    """Board from the clean frame `img`; the cells are drawn on `canvas`
    (default `img`), which may already carry the marker outlines."""
    fix = find_board(img, K, DIST)
    canvas = img if canvas is None else canvas
    if fix is None:
        return None, "board: not found (need 3 of the 4 marker cards)"
    cells = cells_in_base(t, fix)
    for i, px in enumerate(project(cells, K, DIST, t)):
        c = (int(px[0]), int(px[1]))
        cv2.drawMarker(canvas, c, (0, 255, 0), cv2.MARKER_CROSS, 18, 2)
        cv2.putText(
            canvas,
            str(i),
            (c[0] + 6, c[1] - 6),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 0),
            2,
        )
    return (
        cells,
        f"board: found, markers {list(fix.markers)}, fit {fix.reproj_px:.2f} px",
    )


def cube_config(s: dict, cells: np.ndarray | None) -> CubeConfig:
    """Search around the board, on the board's own plane when known."""
    table = s.get("camera_board_z", CubeConfig().table_z)
    centre = CubeConfig().region_centre
    if cells is not None:
        centre = (float(cells[4][0]), float(cells[4][1]))
    return CubeConfig(table_z=table, region_centre=centre, region_half=0.25)


def cmd_snap(_: argparse.Namespace) -> int:
    """Works without hand-eye too, to practise camera placement anywhere: it
    then reports the markers and the board fit only."""
    img = grab()
    corners, ids, _ = detector().detectMarkers(img)
    print("markers read:", [] if ids is None else sorted(ids.flatten().tolist()))
    out = img.copy()
    if ids is not None:
        cv2.aruco.drawDetectedMarkers(out, corners, ids)
    if not HANDEYE.exists():
        fix = find_board(img, K, DIST)
        print(
            "board:",
            "not found (need 3 of the 4 cards)"
            if fix is None
            else f"found, markers {list(fix.markers)}, fit {fix.reproj_px:.2f} px, "
            f"{float(np.linalg.norm(fix.t_cam_board[:3, 3])):.2f} m away",
        )
        print("no hand-eye yet: robot coordinates need infra/tools/handeye.py")
    else:
        t = handeye()
        cells, msg = draw_board(img, t, out)
        print(msg)
        if REFERENCE.exists():
            fix = find_cube(
                img,
                cv2.imread(str(REFERENCE)),
                K,
                DIST,
                t,
                cube_config(P.load(), cells),
            )
            if fix:
                cv2.circle(
                    out, (int(fix.pixel[0]), int(fix.pixel[1])), 20, (0, 0, 255), 2
                )
            print(
                "cube:",
                "none"
                if fix is None
                else P.both(tuple(to_pendant(np.array([fix.x, fix.y, fix.z])))),
            )
    cv2.imwrite(str(SNAP), out)
    print(f"wrote {SNAP}")
    return 0


def cmd_frame(_: argparse.Namespace) -> int:
    """One settled raw frame (the median of 8, nothing drawn) for tuning."""
    img = grab()
    FRAMES.mkdir(parents=True, exist_ok=True)
    out = FRAMES / time.strftime("%Y%m%d-%H%M%S.png")
    cv2.imwrite(str(out), img)
    print(f"raw frame: {out}")
    return 0


def cmd_board(_: argparse.Namespace) -> int:
    img = grab()
    t = handeye()
    out = img.copy()
    cells, msg = draw_board(out, t)
    cv2.imwrite(str(SNAP), out)
    print(msg)
    if cells is None:
        return 1
    s = P.load()
    s["camera_cells"] = [to_pendant(c) for c in cells]
    s["camera_board_z"] = float(np.mean(cells[:, 2]))
    P.save(s)
    for i, c in enumerate(s["camera_cells"]):
        print(f"  cell {i}  {P.both(tuple(c))}")
    print(f"stored; overlay in {SNAP}. Heights are probed, not taken from here.")
    return 0


def cmd_reference(_: argparse.Namespace) -> int:
    img = grab(15)
    cv2.imwrite(str(REFERENCE), img)
    print(
        f"wrote {REFERENCE}. It is valid until the light, the mat or the camera changes."
    )
    return 0


def cmd_cube(_: argparse.Namespace) -> int:
    if not REFERENCE.exists():
        raise SystemExit(
            "no reference: clear the table, park the arm, vision.py reference"
        )
    img = grab()
    t = handeye()
    s = P.load()
    cells = (
        np.array(
            [pendant_to_base_link(c[0], c[1]) + (c[2],) for c in s["camera_cells"]]
        )
        if "camera_cells" in s
        else None
    )
    fix = find_cube(img, cv2.imread(str(REFERENCE)), K, DIST, t, cube_config(s, cells))
    if fix is None:
        print("no cube found")
        return 1
    s["camera_cube"] = to_pendant(np.array([fix.x, fix.y, fix.z]))
    P.save(s)
    out = img.copy()
    cv2.circle(out, (int(fix.pixel[0]), int(fix.pixel[1])), 20, (0, 0, 255), 2)
    cv2.imwrite(str(SNAP), out)
    print(
        f"cube {fix.side * 1000:.0f} mm: {P.both(tuple(s['camera_cube']))}; stored as supply"
    )
    return 0


def cmd_tip(_: argparse.Namespace) -> int:
    """Hand-eye check: the drawn crosses should sit on the flange and fingertip."""
    s = P.load()
    q = P.read_q()
    img = grab()
    t = handeye()
    f = ur3e.flange(q)
    z = ur3e.tool_z(q)
    pts = []
    for length in (0.0, s["tool_length"]):
        p = [f[i] + length * z[i] for i in range(3)]
        pts.append(list(pendant_to_base_link(p[0], p[1])) + [p[2]])
    out = img.copy()
    for px, label in zip(
        project(np.array(pts), K, DIST, t), ("flange", "tip"), strict=True
    ):
        c = (int(px[0]), int(px[1]))
        cv2.drawMarker(out, c, (0, 0, 255), cv2.MARKER_CROSS, 24, 2)
        cv2.putText(
            out, label, (c[0] + 8, c[1]), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2
        )
    cv2.imwrite(str(SNAP), out)
    print(f"wrote {SNAP}: the crosses should sit on the flange and the fingertips")
    return 0


def cmd_board_ref(_: argparse.Namespace) -> int:
    img = grab(15)
    fix = find_board(img, K, DIST)
    if fix is None or len(fix.markers) < 4:
        print("need all four cards in view for the reference")
        return 1
    cv2.imwrite(str(BOARD_REF), img)
    print(f"wrote {BOARD_REF}: valid while the light and the camera stay as they are")
    return 0


def reader() -> tuple[cell_read.CellReader, np.ndarray, np.ndarray]:
    """The cell reader on the reference, and a fresh frame with its board pose."""
    if not BOARD_REF.exists():
        raise SystemExit("no board reference: vision.py board-ref (board empty)")
    ref = cv2.imread(str(BOARD_REF))
    ref_fix = find_board(ref, K, DIST)
    img = grab()
    # With 200 mm cards a token on a corner cell can hide a card: two will do.
    fix = find_board(img, K, DIST, BoardConfig(min_markers=2))
    if ref_fix is None or fix is None:
        raise SystemExit("board not found in the reference or the frame")
    return (
        cell_read.CellReader.from_frame(ref, K, DIST, ref_fix.t_cam_board),
        img,
        fix.t_cam_board,
    )


def cmd_tokens(a: argparse.Namespace) -> int:
    """Crops of every occupied cell, labelled. Move and turn the cubes between
    runs: 20 or more per mark."""
    r, img, t = reader()
    read = r.read(img, K, DIST, t)
    top = cell_read.warp(
        img, cell_read.homography(K, DIST, t, cell_read.board_frame.CUBE)
    )
    out = TOKENS / a.mark
    out.mkdir(parents=True, exist_ok=True)
    n = len(list(out.glob("*.png")))
    cells = [i for i, o in enumerate(read.occupied) if o]
    for i in cells:
        cv2.imwrite(str(out / f"{n:04d}.png"), cell_read.crop(top, i))
        n += 1
    print(f"cells {cells}: {len(cells)} crops of {a.mark}, {n} in {out}")
    return 0 if cells else 1


def cmd_train(_: argparse.Namespace) -> int:
    rng = np.random.default_rng(0)
    xs, ys = [], []
    for label, y in (("X", 0.0), ("O", 1.0)):
        files = sorted((TOKENS / label).glob("*.png"))
        if len(files) < 10:
            raise SystemExit(
                f"only {len(files)} crops of {label}: vision.py tokens {label}"
            )
        for f in files:
            crop = cv2.imread(str(f))
            for k in range(4):
                xs.append(
                    token_shape.features(
                        crop if k == 0 else token_shape.augment(crop, rng)
                    )
                )
                ys.append(y)
    x, y_ = np.array(xs), np.array(ys)
    idx = rng.permutation(len(y_))
    cut = len(idx) // 5
    test, train = idx[:cut], idx[cut:]
    model = token_shape.fit(x[train], y_[train])
    z = (x[test] - model.mean) / model.std
    acc = float(((z @ model.w + model.b > 0) == (y_[test] > 0.5)).mean())
    model = token_shape.fit(x, y_)
    model.save(TOKEN_MODEL)
    print(f"held-out accuracy {acc:.1%} on {cut} crops; wrote {TOKEN_MODEL}")
    return 0 if acc >= 0.95 else 1


def main() -> int:
    board_find.profile_or_exit()  # a bad HRI_BOARD: one line, exit 2
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--image", type=Path, help="use a saved 1280x720 frame")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("snap", "frame", "board", "reference", "cube", "tip", "board-ref", "train"):
        sub.add_parser(name)
    sub.add_parser("tokens").add_argument("mark", choices=("X", "O"))
    a = ap.parse_args()
    global IMAGE
    IMAGE = a.image
    return {
        "snap": cmd_snap,
        "frame": cmd_frame,
        "board": cmd_board,
        "reference": cmd_reference,
        "cube": cmd_cube,
        "tip": cmd_tip,
        "board-ref": cmd_board_ref,
        "tokens": cmd_tokens,
        "train": cmd_train,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
