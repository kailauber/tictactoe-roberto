#!/usr/bin/env python3
"""Start a lab session: check everything, then start Roberto.

    .venv/bin/python scripts/lab_start.py                  guided: checks, asks, starts the game
    .venv/bin/python scripts/lab_start.py --check          only the checks (board and squares empty)
    .venv/bin/python scripts/lab_start.py --check --loaded only the checks (cubes on the squares)

The checks move nothing: no runner already running, the NUC on the network
and the robot in Remote with safety NORMAL, lab.json complete, the person
reader (the MacBook camera found by name and giving a picture, the face, mood
and gesture models, MediaPipe), the D435's colour stream at the expected
camera index (not the infrared one, not the Mac's own camera), the board seen
by the camera, then the nine cells and five staging squares read the way the
runner reads them.

Guided, it first starts whisper-server for the page's local speech (if
installed and not already running; stopped at exit),
then offers to retake the empty-board reference, asks you to load
Roberto's 5 black cubes on Squares 1-5 and checks them, and starts the game only after you
confirm a person at the E-stop (you start it; the script never moves the arm
itself before that).
"""

from __future__ import annotations

import argparse
import os
import re
import subprocess
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT / "ros2_ws/src/hri_tictactoe", ROOT / "infra/tools", ROOT / "infra", ROOT):
    sys.path.insert(0, str(p))

SQUARES = 5  # A starting player can place at most five cubes.
PY = str(ROOT / ".venv/bin/python") if (ROOT / ".venv/bin/python").exists() else sys.executable
RUNNER = [PY, str(ROOT / "infra/game/roberto_runner.py"),
          "--execute", "--estop-confirmed", "--staging-squares", str(SQUARES)]  # fmt: skip
LAUNCH = (
    ".venv/bin/python infra/game/roberto_runner.py --execute --estop-confirmed "
    f"--staging-squares {SQUARES}"
)
PERSON_MODELS = ("yunet.onnx", "emotion.onnx", "gesture_recognizer.task")  # faces, mood, hands
MEDIAPIPE_FIX = (".venv/bin/pip install --no-deps mediapipe==1.2.3 && "
                 ".venv/bin/pip install absl-py flatbuffers matplotlib")  # fmt: skip
NUC_NAME = "robonucur2"
WHISPER_LOG = Path("/tmp/hri/whisper.log")
NOT_LOCAL = "the page uses Web Speech or the in-process engine"


@dataclass
class Report:
    bad: list[str] = field(default_factory=list)  # faults: fix before anything else
    board: list[str] = field(default_factory=list)  # something read on the board or squares
    staged: list[int] = field(default_factory=list)

    def ok(self, msg: str) -> None:
        print(f"  ok    {msg}")

    def fix(self, msg: str) -> None:
        print(f"  FIX   {msg}")
        self.bad.append(msg)

    def busy(self, msg: str) -> None:
        print(f"  FIX   {msg}")
        self.board.append(msg)


# pure checks


def lab_problems(s: dict, squares: int = SQUARES) -> list[str]:
    """What lab.json still lacks for a game from `squares` staging squares."""
    out = [f"{k} not touched off" for k in ("table", "cell0", "cell2", "cell6") if k not in s]
    cz = s.get("cell_z") or []
    if len(cz) != 9 or any(z is None for z in cz):
        out.append("cell_z: not all nine cells probed (place.py probe cell_zN)")
    sz = s.get("staging_z") or []
    missing = [i + 1 for i in range(squares) if i >= len(sz) or sz[i] is None]
    if missing:
        out.append(f"staging_z: Square {', '.join(map(str, missing))} not probed")
    return out


def person_problems(models: Path, cameras: list[tuple[str, str]] | None) -> list[str]:
    """What the person reader (mac/person.py) lacks: model files, the MacBook camera."""
    from mac import person as PR  # noqa: N812

    out = [f"{models / n} missing: run infra/tools/fetch_models.sh"
           for n in PERSON_MODELS if not (models / n).exists()]  # fmt: skip
    if cameras is None:
        out.append("could not list this Mac's cameras: the person reader needs the MacBook camera")
    elif PR.person_camera_index(cameras) is None:
        out.append("no MacBook camera in this Mac's camera list: the person reader "
                   "(faces, mood, hand signs, wave) needs it")  # fmt: skip
    return out


def d435_colour_listed(names: list[str] | None) -> bool | None:
    """True when macOS lists the D435's colour ("RGB") device; None: unknown."""
    if names is None:
        return None
    # "...435 with RGB Module RGB" is colour; "...with RGB Module Depth" is not.
    return any(re.search(r"realsense", n, re.I) and re.search(r"\bRGB\s*$", n) for n in names)


def usb_speed(text: str) -> str | None:
    """The RealSense link speed from `system_profiler SPUSBHostDataType` text."""
    m = re.search(r"RealSense.*?Link Speed:\s*([^\n]+)", text, re.S)
    return m.group(1).strip() if m else None


def runner_running() -> bool:
    r = subprocess.run(["pgrep", "-f", "roberto_runner.py"], capture_output=True, text=True, check=False)
    return bool(r.stdout.strip())


def ask(q: str, default: bool = False) -> bool:
    hint = "[Y/n]" if default else "[y/N]"
    try:
        a = input(f"\n{q} {hint} ").strip().lower()
    except EOFError:
        return default
    return default if not a else a in ("y", "yes", "j", "ja")


# live checks


def check_robot(rep: Report) -> None:
    print("2. NUC and robot")
    try:
        r = subprocess.run([str(ROOT / "infra/tools/sshnuc"), "hostname"],
                           capture_output=True, text=True, timeout=12, check=False)  # fmt: skip
        host = r.stdout.strip().splitlines()[-1] if r.stdout.strip() else ""
    except subprocess.TimeoutExpired:
        host = ""
    if host != NUC_NAME:
        rep.fix("NUC not reachable: is the Mac on the airobotics WiFi? If its address "
                "changed: scripts/find_nuc.sh")  # fmt: skip
        return
    rep.ok(f"NUC {host}")
    r = subprocess.run([PY, str(ROOT / "infra/tools/place.py"), "status"],
                       capture_output=True, text=True, timeout=60, check=False)  # fmt: skip
    first = (r.stdout + r.stderr).strip().splitlines()
    line = first[0] if first else "no answer"
    if "remote yes" in line and "NORMAL" in line:
        rep.ok(line)
    else:
        rep.fix(f"robot not ready ({line}): pendant in Remote, safety NORMAL")


def check_lab(rep: Report) -> None:
    print("3. calibration (lab.json)")
    import place as P  # noqa: N812

    s = P.load()
    probs = lab_problems(s)
    for p in probs:
        rep.fix(p)
    if not probs:
        rep.ok(f"touch-offs, nine cell heights, {SQUARES} square heights")
        check_slack(rep, s)


def _direction(m) -> str:
    """A reach direction for a person at the table: toward or away from the
    base, and the robot (pendant) frame axes it leans on."""
    where = "away from the base" if m.radial > 0.7 else "toward the base" if m.radial < -0.7 else "across"
    axes = "".join(f" {'+' if v > 0 else '-'}{n}" for n, v in zip("XY", m.pendant, strict=True) if abs(v) > 0.38)
    return f"{where}, pendant{axes}"


def slack_lines(s: dict, follow: dict | None, squares: int = SQUARES, step_deg: int = 45) -> tuple[list[str], str]:
    """How far the board may move today, desk only: the offset the
    runner would restore (board_follow.json), the camera's follow cap in
    effect, and per direction the largest slide with every target in reach.
    Returns the lines and a fault ("" when the saved offset is playable)."""
    import math

    from game import arm as arm_bridge
    from game import board_start, phrases
    from game.vision_state import FOLLOW_FAR_M, FOLLOW_MAX_M

    from core import board_frame

    arm = arm_bridge.UrArm(s, log=lambda _m: None, staging_squares=squares)
    out, fault = [], ""
    total = None
    if follow is None:
        out.append("board offset: none saved (the runner takes the board as on its lab.json place)")
    else:
        total = board_frame.shift(follow["lab_pose"], follow["last_pose"])
        out.append(
            f"board offset: {total.distance * 1000:.1f} mm, {math.degrees(total.dyaw):+.2f} deg from the "
            f"lab.json place ({follow.get('board') or 'v2'} sheet, board_follow.json); restored at start "
            "if the board is still there"
        )
        if total.distance > 0 or total.dyaw != 0:
            why = arm.board_at(total).why
            if why:
                fault = (f"the saved board offset would be refused at start ({why}): put the board back "
                         "on the tape and start with --board-at-lab")  # fmt: skip
    far = total is not None and total.distance > FOLLOW_MAX_M
    out.append(
        f"follow cap: {(FOLLOW_FAR_M if far else FOLLOW_MAX_M) * 1000:.0f} mm by the camera "
        + (f"(the saved offset is past {FOLLOW_MAX_M * 1000:.0f} mm)" if far
           else f"({FOLLOW_FAR_M * 1000:.0f} mm with --follow-board-far)")  # fmt: skip
        + f", {phrases.BOARD_FOLLOW_MAX_M * 1000:.0f} mm for the arm, {phrases.BOARD_FOLLOW_MAX_YAW_DEG:.0f} deg turn"
    )
    out.append("reach per direction from the lab.json place (0 deg = cell 0 -> cell 2, 90 deg = cell 6 -> cell 0):")
    for m in board_start.reach_margins(arm, step_deg):
        mm = f">= {m.metres * 1000:.0f} mm" if not m.why else f"{m.metres * 1000:3.0f} mm"
        then = "" if not m.why else f", then {m.target} out of reach" if m.target else f", then refused: {m.why}"
        out.append(f"  {m.deg:3d} deg ({_direction(m)}): {mm}{then}")
    return out, fault


REFUSES = "runner at start: refuses: "


def report_seen(rep: Report, lines: list[str]) -> None:
    """seen_lines on the terminal; a start that would refuse is a FIX, so
    "Ready." never offers a start line that refuses (lab 2026-12-09)."""
    for line in lines:
        if line.startswith(REFUSES):
            rep.fix("the plain start would refuse: " + line.removeprefix(REFUSES))
        else:
            print(f"        {line}")


def seen_lines(saved: dict | None, now, touch=None) -> list[str]:
    """Where the camera sees the board against board_follow.json, and what
    the runner would decide at start: roberto_runner.board_start itself, on a
    copy of the file in a temporary folder (the real one is never written).
    Tilt and height are what a bumped camera changes."""
    import math
    import tempfile

    from game import board_start

    from core import board_frame

    if saved is None:
        return ["board place: no board_follow.json: the runner takes the board as on its lab.json place"]
    now = board_start._matrix(now)
    lab, last = saved["lab_pose"], saved["last_pose"]
    sh = board_frame.shift(lab, now)
    out = [
        f"board seen {sh.distance * 1000:.1f} mm, {math.degrees(sh.dyaw):+.2f} deg from the lab.json place; "
        f"tilt {math.degrees(sh.tilt):.1f} deg, height {board_start._dz(lab, now) * 1000:+.1f} mm against it "
        f"(a bumped camera shows here; --board-where-seen refuses past {board_start.BOARD_SAME_TILT_DEG:.0f} deg, "
        f"{board_start.BOARD_SAME_DZ_M * 1000:.0f} mm)"
    ]
    with tempfile.TemporaryDirectory() as tmp:
        copy = Path(tmp) / "board_follow.json"
        board_start.save_board_follow(copy, lab, last, board=str(saved.get("board") or "v2"), touch=saved.get("touch"))
        try:
            out.append(f"runner at start: {board_start.board_start(now, copy, follow=True, at_lab=False, touch=touch).note}")
        except SystemExit as e:
            out.append(f"{REFUSES}{e}")
    return out


def board_ref_why(base, t_cam_board):
    """The runner's board_ref.png check (staging_reference): (the reference as
    the runner uses it, carried to the board's place, or `base`; a FIX line,
    "" when ok). After packing up, a reference from another board place or
    camera is refused."""
    import vision as V  # noqa: N812
    from game import board_start
    from game.vision_state import carry_reference, reference_pose

    try:
        carried, _note = board_start.staging_reference(base, V.K, V.DIST, t_cam_board, reference_pose, carry_reference)
    except SystemExit as e:
        return base, f"board_ref.png: the runner would refuse it: {e}"
    except Exception as e:
        return base, f"board_ref.png not checked ({type(e).__name__}: {e})"
    return carried, ""


def check_slack(rep: Report, s: dict) -> None:
    """The board slack lines (no motion, no camera)."""
    from game import board_start

    try:
        follow = board_start.load_board_follow(board_start.board_follow_path())
    except SystemExit as e:
        rep.fix(str(e))
        return
    print("        board slack (desk: inverse kinematics only, ~7 s) ...")
    try:
        lines, fault = slack_lines(s, follow)
    except SystemExit as e:  # a lab.json the runner refuses: one FIX line
        why = e.code if isinstance(e.code, str) else f"the runner exited (code {e.code!r})"
        rep.fix(f"board slack not computed: {why}")
        return
    except Exception as e:
        rep.fix(f"board slack not computed ({type(e).__name__}: {e})")
        return
    for line in lines:
        print(f"        {line}")
    if fault:
        rep.fix(fault)


def check_person(rep: Report) -> None:
    """The person reader's parts: models, MediaPipe, the MacBook camera giving a picture."""
    print("4. person reader (laptop camera)")
    from mac import person as PR  # noqa: N812
    from mac import safety_eye as SE  # noqa: N812

    faults = len(rep.bad)
    cameras = SE.system_cameras()
    for p in person_problems(PR.MODELS, cameras):
        rep.fix(p)
    task = PR.MODELS / "gesture_recognizer.task"
    if task.exists():
        try:
            hands = PR.load_hands(task)
        except Exception as e:
            rep.fix(f"{task} does not load ({e}): run infra/tools/fetch_models.sh")
        else:
            if hands is None:
                rep.fix(f"MediaPipe does not load: {MEDIAPIPE_FIX}")
            else:
                hands.close()
    index = PR.person_camera_index(cameras)
    if index is None:
        return
    cam = SE.CameraThread(index, (640, 480), log=lambda m: print(f"        {m}"))
    try:
        end = time.monotonic() + 4.0
        while cam.latest() is None and time.monotonic() < end:
            time.sleep(0.1)
        seen = cam.latest() is not None
    finally:
        stopped = cam.stop()
    if not stopped:
        rep.fix("the MacBook camera did not let go within 2 s: run this check again")
        return
    if not seen:
        rep.fix(f"the MacBook camera (index {index}) gives no picture: allow this terminal the camera "
                "(System Settings, Privacy & Security, Camera) and close apps using it")  # fmt: skip
        return
    if len(rep.bad) == faults:
        rep.ok(f"MacBook camera at index {index} gives a picture; face, mood and gesture models; MediaPipe")


def check_camera_device(rep: Report) -> bool:
    """The D435's colour stream exists and sits at the camera index we use."""
    print("5. board camera")
    import vision as V  # noqa: N812

    from mac import safety_eye as SE  # noqa: N812

    names = SE.system_cameras()
    listed = d435_colour_listed(None if names is None else [n for n, _ in names])
    try:
        usb = subprocess.run(["system_profiler", "SPUSBHostDataType"],
                             capture_output=True, text=True, timeout=15, check=False).stdout  # fmt: skip
    except subprocess.TimeoutExpired:
        usb = ""
    speed = usb_speed(usb)
    if listed is False:
        rep.fix("the D435's colour (RGB) device is not on this Mac"
                + (f" (link {speed})" if speed else " (D435 not plugged in?)")
                + ": plug it straight into the Mac with a USB 3 cable, then run this again")
        return False
    rep.ok("D435 colour device listed" + (f", link {speed}" if speed else ""))
    choice = SE.select_cameras(V.INDEX, None)
    if choice.board is None or choice.board != V.INDEX:
        note = "; ".join(choice.notes) or "the D435 colour stream is at another index"
        rep.fix(f"camera index {V.INDEX} is not the D435 colour stream ({note})")
        return False
    rep.ok(f"camera index {V.INDEX} is the D435 colour stream")
    return True


def check_view(rep: Report, loaded: bool) -> None:
    """One settled frame: board pose, then the cells and squares as the runner reads them."""
    import cv2
    import vision as V  # noqa: N812
    from game.vision_state import BoardVision
    from hri_tictactoe.board_find import detector, fit_board

    from mac.safety_eye import CameraThread

    cam = CameraThread(V.INDEX, V.SIZE, strict_size=True, log=lambda m: print(f"        {m}"))
    try:
        frame, took = V.wait_settled(cam.latest)
        if frame is None:
            rep.fix("no frames from the D435")
            return
        if V.looks_infrared(frame):
            rep.fix(V.IR_HINT)
            return
        corners, ids, _ = detector().detectMarkers(frame)
        fix = fit_board(corners, ids, V.K, V.DIST)
        if fix is None:
            rep.fix(board_not_found([] if ids is None else ids.flatten().tolist()))
            return
        dist = float((fix.t_cam_board[:3, 3] ** 2).sum() ** 0.5)
        rep.ok(f"settled after {took:.1f} s; board markers {list(fix.markers)}, "
               f"fit {fix.reproj_px:.2f} px, {dist:.2f} m away")  # fmt: skip
        from game import board_start

        try:
            report_seen(rep, seen_lines(board_start.load_board_follow(board_start.board_follow_path()), fix.t_cam_board))
        except SystemExit as e:
            rep.fix(str(e))
        except Exception as e:
            rep.fix(f"board place not checked ({type(e).__name__}: {e})")
        base = cv2.imread(str(V.BOARD_REF))
        if base is None or V.looks_infrared(base):
            rep.busy("no colour empty-board reference (~/.hri/board_ref.png)")
            return
        if why := board_start.remount_why(fix.t_cam_board, board_start.board_follow_path(), at_lab=False, checked=False):
            # Packed up and set up again: expected until the start with
            # --board-at-lab --board-checked (README.md#lab-setup); the new
            # board_ref.png is still checked below.
            print(f"        note: {why}")
        base, why = board_ref_why(base, fix.t_cam_board)
        if why:
            rep.fix(why)  # the runner would refuse to start on it (staging_reference)
            return
        bv = BoardVision(V.K, V.DIST, fix.t_cam_board, base, staging_squares=SQUARES)
        vf = None
        end = time.monotonic() + 3.0
        while time.monotonic() < end:
            vf = bv.observe(cam.latest())
            time.sleep(0.2)
    finally:
        cam.stop()
    report_view(rep, bv, vf, loaded)


def report_view(rep: Report, bv, vf, loaded: bool) -> None:
    print("6. board and squares")
    if vf is None or not (vf.valid and vf.stable):
        rep.fix(
            "no valid, stable camera reading of the board (dark or flat frames, or a reference of "
            "another size than the camera's: retake ~/.hri/board_ref.png at the camera's resolution "
            "with `vision.py board-ref`)"
        )
        return
    board = "".join(m or "." for m in vf.board)
    rep.staged = [i + 1 for i in range(SQUARES) if bv.has_staged_cube(i)]
    if any(vf.board):
        rep.busy(f"cells not empty: {board} (cells 0-8 in reading order)")
    else:
        rep.ok("all nine cells empty")
    print(f"        cubes seen on squares: {rep.staged or 'none'}")
    if not loaded and rep.staged:
        rep.busy(f"squares {rep.staged} read a cube although they should be empty")
    if loaded and len(rep.staged) < SQUARES:
        missing = [i for i in range(1, SQUARES + 1) if i not in rep.staged]
        rep.busy(f"no cube seen on Square {', '.join(map(str, missing))}: squarely in the outline")


def run_checks(loaded: bool) -> Report:
    rep = Report()
    print("1. runner")
    if runner_running():
        rep.fix("roberto_runner.py is already running: stop it (Ctrl-C) first, it holds the camera")
        return rep
    rep.ok("not running")
    check_robot(rep)
    check_lab(rep)
    check_person(rep)
    if check_camera_device(rep):
        check_view(rep, loaded)
    return rep


def view_only(loaded: bool) -> Report:
    rep = Report()
    check_view(rep, loaded)
    return rep


# speech in


def _whisper_processes() -> list[str]:
    out = subprocess.run(["ps", "-eo", "args="], capture_output=True, text=True, check=False).stdout
    return [ln for ln in out.splitlines() if "whisper-server" in ln.split(" ", 1)[0]]


def _stop_whisper_servers() -> None:
    subprocess.run(["pkill", "-f", "[w]hisper-server"], check=False)


def start_whisper(popen=subprocess.Popen, ps=_whisper_processes, up=None, stop_others=_stop_whisper_servers,
                  bin_path=None, model=None, log_path=WHISPER_LOG, sleep=time.sleep):  # fmt: skip
    """whisper-server for POST /voice, (the
    process if this started it, else None; one line). A server running a
    different model is restarted; one that answers with
    this model is left alone."""
    from mac import stt

    exe = Path(bin_path or stt.SERVER_BIN)
    model = Path(model or stt.server_model())
    where = f"{stt.SERVER_HOST}:{stt.SERVER_PORT}"
    if not exe.exists():
        return None, f"speech in: whisper-server not installed: {NOT_LOCAL}"
    if not model.is_file():
        return None, f"speech in: no whisper model at {model}: {NOT_LOCAL}"
    running = ps()
    other = bool(running) and not any(str(model) in ln for ln in running)
    if other:
        stop_others()
        sleep(1.0)
    elif (up or stt.available)():
        return None, f"speech in: whisper-server already running ({where})"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    with log_path.open("ab") as log:
        proc = popen(stt.server_command(model, exe), stdout=log, stderr=subprocess.STDOUT)
    how = "restarted" if other else "started"
    return proc, (f"speech in: whisper-server {how} ({model.name}, {where}, log {log_path})"
                  + (" (it ran another model)" if other else ""))  # fmt: skip


def stop_whisper(proc) -> None:
    """Stop the whisper-server this script started (None: nothing)."""
    if proc is None:
        return
    proc.terminate()
    try:
        proc.wait(timeout=5)
    except subprocess.TimeoutExpired:
        proc.kill()


# guided start


def guided(whisper_pid: int | None = None) -> int:
    print("Lab start: checks first (nothing moves).\n")
    rep = run_checks(loaded=False)
    if rep.bad:
        print(f"\n{len(rep.bad)} thing(s) to fix first; then run this again.")
        return 1
    if rep.board:
        print("\nThe camera sees something on the board or the squares.")
        if not ask(f"Are the board AND Squares 1-{SQUARES} really empty right now (hands away)?"):
            print("Clear them, then run this again.")
            return 1
        print("Retaking the empty-board reference ...")
        if subprocess.run([PY, str(ROOT / "infra/tools/vision.py"), "board-ref"], check=False).returncode:
            return 1
        rep = view_only(loaded=False)
        if rep.bad or rep.board:
            print("\nStill not empty after a fresh reference: look at the board and run this again.")
            return 1
    try:
        input(f"\nLoad Roberto's {SQUARES} black cubes (O) squarely in Squares 1-{SQUARES}, "
              "keep the board empty, hands away, then press Enter ")  # fmt: skip
    except EOFError:
        return 1
    rep = view_only(loaded=True)
    if rep.bad:
        return 1
    if rep.board and not ask(f"Only squares {rep.staged} hold a cube. Start anyway?"):
        return 1
    slow = ask("First game at half speed (HRI_SPEED_SCALE=0.5)?", default=True)
    try:
        go = input("\nA person at the E-stop, hand on the button? Type yes to start Roberto: ")
    except EOFError:
        go = ""
    if go.strip().lower() != "yes":
        print(f"Not started. When ready:\n  {('HRI_SPEED_SCALE=0.5 ' if slow else '')}{LAUNCH}")
        return 0
    env = dict(os.environ, **({"HRI_SPEED_SCALE": "0.5"} if slow else {}))
    if whisper_pid is not None:  # the runner stops it at exit (stop_lab_whisper)
        env["HRI_WHISPER_PID"] = str(whisper_pid)
    print("Starting Roberto: the voice box is http://127.0.0.1:8000, the game page /operator (Ctrl-C ends the game).\n")
    os.chdir(ROOT)
    os.execve(PY, RUNNER, env)
    return 0  # not reached


def board_not_found(ids: list[int]) -> str:
    """The FIX line when the board pose cannot be fitted: with all four cards
    seen, most likely the wrong HRI_BOARD for the sheet on the table."""
    if {0, 1, 2, 3} <= set(ids):
        return (
            "board not found: all four cards seen but no fit: is HRI_BOARD right for the printed "
            "sheet (v2 60 mm, casino 27 mm)?"
        )
    return "board not found: all four corner markers in view, no stray marker sheets"


def main(argv: list[str] | None = None) -> int:
    from hri_tictactoe import board_find

    board_find.profile_or_exit()  # a bad HRI_BOARD: one line, exit 2
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--check", action="store_true", help="only the checks, no questions, no start")
    ap.add_argument("--loaded", action="store_true", help="with --check: cubes are on the squares")
    a = ap.parse_args(argv)
    if not a.check:
        whisper, line = start_whisper()  # loads while the checks run
        print(line)
        try:
            return guided(whisper.pid if whisper is not None else None)
        finally:  # not reached once the runner replaced this process (it stops it then)
            stop_whisper(whisper)
    rep = run_checks(a.loaded)
    print()
    if rep.bad or rep.board:
        print(f"{len(rep.bad) + len(rep.board)} thing(s) to fix first.")
        return 1
    print("Ready." + (f" A person at the E-stop, then:\n  {LAUNCH}" if a.loaded
                      else f" Load the {SQUARES} black cubes, then --check --loaded."))  # fmt: skip
    return 0


if __name__ == "__main__":
    sys.exit(main())
