#!/usr/bin/env python3
"""Check where the two cameras stand. Never moves the arm.

    camcheck.py board  [--frame PATH] [--margin-mm 100] [--index N]
        D435 (or a saved 1280x720 frame): view angle, parallax, board, slide
        margin and staging spots in view, marker and cell size, glare.
        Annotated image: ~/.hri/camcheck_board.png
    camcheck.py social [--index N] [--fx PX]
        Guided: the person sits or stands at about 1.0 and 0.6 m in turn.
        Face, distance, framing, eye level, torso per station.
        Annotated image: ~/.hri/camcheck_social.png, measurements (face px,
        distance, estimated fx per station): ~/.hri/camcheck_social.json
    camcheck.py cameras [--index N]
        Which index is the D435 colour stream and which the social webcam
        (opens each camera for a moment; not while play.py runs).
    camcheck.py social --apply-fx
        No camera: writes the median estimated fx of that JSON into
        ~/.hri/macro.json, after a copy to macro.json.bak.

One line per check, PASS, WARN or FAIL with a hint. Exit 1 on any FAIL.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from collections.abc import Callable, Sequence
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "ros2_ws/src/hri_tictactoe"))

from hri_tictactoe import board_find  # noqa: E402
from hri_tictactoe.board_find import find_board  # noqa: E402

from mac import camcheck as C  # noqa: E402, N812
from mac import safety_eye  # noqa: E402

HRI = Path.home() / ".hri"
SIZE = (1280, 720)
# D435 colour, factory intrinsics at 1280x720 (as vision.py).
K = np.array([[918.239, 0, 637.673], [0, 916.401, 365.800], [0, 0, 1.0]])
DIST = np.zeros(5)


def cards() -> C.Cards:
    """The board cards of the sheet in use (board_find: HRI_BOARD)."""
    p = board_find.board_profile()
    cfg = board_find.BoardConfig(marker_size=p.marker_size)
    return C.Cards(p.name, p.marker_size, cfg.spacing, p.quiet, p.min_marker_px, p.warn_marker_px, p.spots)


def _open(index: int, size: tuple[int, int] | None = None) -> cv2.VideoCapture:
    cap = cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
    if size:
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, size[0])
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, size[1])
    return cap


def grab_board(frame: Path | None, index: int, n: int = 8) -> np.ndarray:
    if frame is not None:
        img = cv2.imread(str(frame))
        if img is None or (img.shape[1], img.shape[0]) != SIZE:
            raise SystemExit(f"{frame}: not a {SIZE[0]}x{SIZE[1]} image")
        return img
    cap = _open(index, SIZE)
    frames = []
    for _ in range(n + 10):
        ok, f = cap.read()
        if ok and (f.shape[1], f.shape[0]) == SIZE:
            frames.append(f)
    cap.release()
    if len(frames) < n:
        raise SystemExit(f"no 1280x720 frames from camera {index} (HRI_CAMERA_INDEX?)")
    return np.median(np.stack(frames[-n:]), axis=0).astype(np.uint8)


def report(verdicts: Sequence[C.Verdict]) -> int:
    for v in verdicts:
        print(v.line())
    return 1 if any(v.status == C.FAIL for v in verdicts) else 0


def cmd_board(a: argparse.Namespace) -> int:
    img = grab_board(a.frame, a.index)
    out = a.out or HRI / "camcheck_board.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fix = find_board(img, K, DIST)
    if fix is None:
        v = C.Verdict(
            "board",
            C.FAIL,
            "not found (need 3 of the 4 marker cards)",
            "point the camera at the board; check glare on the cards and focus",
        )
        cv2.imwrite(str(out), img)
        return report([v])
    verdicts, view = C.board_checks(img, K, DIST, fix.t_cam_board, a.margin_mm / 1000, cards=cards())
    verdicts.insert(
        0,
        C.Verdict(
            "markers",
            C.PASS if fix.markers == (0, 1, 2, 3) else C.WARN,
            f"read {list(fix.markers)}, fit {fix.reproj_px:.2f} px",
            "a card is hidden or blown out: clear it, or see glare",
        ),
    )
    cv2.imwrite(str(out), C.annotate_board(img, verdicts, view))
    rc = report(verdicts)
    print(f"annotated: {out}")
    return rc


def yunet_boxes(
    model: Path = safety_eye.YUNET, score: float = 0.8
) -> Callable[[np.ndarray], list[C.Box]] | None:
    """Face boxes from YuNet, or None when the model is not installed."""
    if not model.exists():
        return None
    det = cv2.FaceDetectorYN.create(str(model), "", (320, 320), score, 0.3, 5000)

    def faces(frame: np.ndarray) -> list[C.Box]:
        det.setInputSize((frame.shape[1], frame.shape[0]))
        _, found = det.detect(frame)
        if found is None:
            return []
        return [(float(f[0]), float(f[1]), float(f[2]), float(f[3])) for f in found]

    return faces


def mediapipe_torso() -> Callable[[np.ndarray], C.Torso] | None:
    """Shoulders and hips from MediaPipe pose, or None when not installed."""
    try:
        import mediapipe as mp
    except ImportError:
        return None
    pose = mp.solutions.pose.Pose(static_image_mode=True, model_complexity=0)
    ids = (11, 12, 23, 24)  # left/right shoulder, left/right hip

    def torso(frame: np.ndarray) -> C.Torso:
        r = pose.process(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        if r.pose_landmarks is None:
            return (False, False, False, False)
        lm = r.pose_landmarks.landmark
        seen = [
            lm[i].visibility > 0.5 and 0 <= lm[i].x <= 1 and 0 <= lm[i].y <= 1
            for i in ids
        ]
        return (seen[0], seen[1], seen[2], seen[3])

    return torso


# play.py and lab_smoke.py ask for this size, then use whatever the camera
# delivers; lab_smoke.py writes fx = 0.8 * (first frame's width) to macro.json.
SOCIAL_SIZE = (640, 360)


def social_setup(
    first: np.ndarray, cfg: dict, fx_arg: float | None = None
) -> tuple[int, float, C.Verdict | None]:
    """Width, fx and a size warning, for frames used exactly as the game uses
    them: never rescaled."""
    h, w = first.shape[:2]
    fx = fx_arg or float(cfg.get("fx", 0.8 * w))
    warn = None
    if (w, h) != SOCIAL_SIZE:
        warn = C.Verdict(
            "frame size",
            C.WARN,
            f"camera delivers {w}x{h}, not {SOCIAL_SIZE[0]}x{SOCIAL_SIZE[1]}; "
            f"fx {fx:.0f} px",
            f"fx in ~/.hri/macro.json must be for {w}-wide frames "
            f"(lab_smoke writes 0.8 x width = {0.8 * w:.0f})",
        )
    return w, fx, warn


def cmd_social(a: argparse.Namespace) -> int:
    if a.apply_fx:
        return apply_fx(a.results or HRI / "camcheck_social.json", a.config)
    cfg = (
        json.loads(safety_eye.CONFIG.read_text()) if safety_eye.CONFIG.exists() else {}
    )
    index = a.index if a.index is not None else int(cfg.get("index", 1))
    faces = yunet_boxes()
    if faces is None:
        raise SystemExit(f"{safety_eye.YUNET} missing: run infra/tools/fetch_models.sh")
    cap = _open(index, SOCIAL_SIZE)
    ok, first = cap.read()
    if not ok:
        raise SystemExit(f"no frames from camera {index}")
    w, fx, size_warn = social_setup(first, cfg, a.fx)
    torso = mediapipe_torso()
    if torso is None:
        print("SKIP  torso          mediapipe not installed: torso not checked")

    def grab() -> np.ndarray | None:
        ok, f = cap.read()
        return f if ok else None

    def ask(text: str) -> None:
        input(f"{text}  Enter when there. ")

    static = ([size_warn] if size_warn else []) + C.social_static(fx, w)
    rc = report(static)
    stations = C.social_session(grab, ask, faces, fx, torso)
    cap.release()
    verdicts = [v for s in stations for v in s.verdicts]
    rc = max(rc, report(verdicts))
    out = a.out or HRI / "camcheck_social.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), C.annotate_social(stations, [s.boxes for s in stations]))
    print(f"annotated: {out}")
    results = a.results or HRI / "camcheck_social.json"
    results.write_text(json.dumps(C.social_results(stations, fx, w), indent=2) + "\n")
    print(f"measured: {results}  (camcheck.py social --apply-fx to calibrate fx)")
    return rc


def apply_fx(results: Path, config: Path) -> int:
    """Median estimated fx of a social run into macro.json, backup first."""
    if not results.exists():
        raise SystemExit(f"{results} missing: run camcheck.py social first")
    if not config.exists():
        raise SystemExit(f"{config} missing: run scripts/lab_smoke.py step a first")
    r = json.loads(results.read_text())
    cfg = json.loads(config.read_text())
    fx, used = C.fx_from_results(r)
    for s in r["stations"]:
        est = s.get("fx_est")
        mark = "used" if est in used else "left out"
        print(
            f"  @{s['target_m']:g} m: face {s.get('face_px')} px, fx_est {est} ({mark})"
        )
    backup = config.with_name(config.name + ".bak")
    backup.write_text(config.read_text())
    old = cfg.get("fx")
    cfg["fx"] = round(fx, 1)
    cfg["fx_width"] = r["width"]
    config.write_text(json.dumps(cfg, indent=2) + "\n")
    print(f"fx {old} -> {cfg['fx']} px for {r['width']}-wide frames in {config}")
    print(f"backup: {backup}")
    return 0


def cmd_cameras(a: argparse.Namespace, select=safety_eye.select_cameras) -> int:
    """Which index is the board camera and which the social one (opens each
    camera for a moment; run it before play.py, not during)."""
    cfg = json.loads(a.config.read_text()) if a.config.exists() else {}
    social = cfg.get("index")
    c = select(a.index, None if social is None else int(social))
    print(f"board  {'-' if c.board is None else c.board}")
    print(f"social {'-' if c.social is None else c.social}")
    for n in c.notes:
        print(f"note   {n}")
    return 0 if c.board is not None else 1


def main(argv: Sequence[str] | None = None) -> int:
    board_find.profile_or_exit()  # a bad HRI_BOARD: one line, exit 2
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = ap.add_subparsers(dest="cmd", required=True)
    b = sub.add_parser("board", help="board camera placement")
    b.add_argument("--frame", type=Path, help="a saved 1280x720 frame")
    b.add_argument("--margin-mm", type=float, default=100.0)
    b.add_argument(
        "--index", type=int, default=int(os.environ.get("HRI_CAMERA_INDEX", "0"))
    )
    b.add_argument("--out", type=Path)
    b.set_defaults(fn=cmd_board)
    s = sub.add_parser("social", help="social camera placement, guided")
    s.add_argument("--index", type=int, help="default: index in ~/.hri/macro.json")
    s.add_argument("--fx", type=float, help="default: fx in ~/.hri/macro.json")
    s.add_argument("--out", type=Path)
    s.add_argument("--results", type=Path, help="default ~/.hri/camcheck_social.json")
    s.add_argument(
        "--apply-fx",
        action="store_true",
        help="write the measured fx into macro.json (backup first); no camera",
    )
    s.add_argument(
        "--config", type=Path, default=safety_eye.CONFIG, help=argparse.SUPPRESS
    )
    s.set_defaults(fn=cmd_social)
    c = sub.add_parser("cameras", help="which index is the board / social camera")
    c.add_argument(
        "--index", type=int, default=int(os.environ.get("HRI_CAMERA_INDEX", "0"))
    )
    c.add_argument(
        "--config", type=Path, default=safety_eye.CONFIG, help=argparse.SUPPRESS
    )
    c.set_defaults(fn=cmd_cameras)
    a = ap.parse_args(argv)
    return int(a.fn(a))


if __name__ == "__main__":
    sys.exit(main())
