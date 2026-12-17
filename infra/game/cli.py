"""Roberto plays tic-tac-toe: the board camera (game/vision_state.py), the web
UI (web/server.py) and the arm (place.py, gesture.py), on the Mac.

    roberto_runner.py --sim [--no-cube]          no arm or board camera; the laptop person
                                                 reader stays on unless --no-person
    roberto_runner.py --no-arm                   camera and vision, arm simulated
    roberto_runner.py --execute --estop-confirmed
                                                 live: a person at the E-stop
    options: --level easy|normal|hard|perfect|playable; --staging-squares 1..6
             (casino: at most 5).

The person plays X with red cubes; Roberto plays O with black 40 mm cubes. The board pose for the camera
is found once at startup; the arm's targets come from the lab.json
touch-offs. A board nudged a little (vision_state FOLLOW_*: at most 60 mm and
3 deg in total, settled, no hand, the arm idle at home) is followed: the
camera's pose and the arm's cell and staging targets move with it, lab.json
itself unchanged. `--no-follow-board`: never (a moved board holds).

`RobertoGame` decides (no I/O), `Runner` measures, moves and talks to the UI.
"""
from __future__ import annotations

import argparse
import os
import random
import time
from typing import TYPE_CHECKING, Any

from game import _boot  # noqa: F401

# isort: split
import place as P  # noqa: N812

from core import board_frame
from game.arm import SIM_FAULTS, STYLE_SPEECH, SimArm, UrArm
from game.board_start import (
    _profile,
    board_follow_path,
    board_sheet_line,
    board_start,
    board_touch,
    check_staging_squares,
    remount_why,
    restore_board_offset,
    save_board_follow,
    staging_reference,
)
from game.chat import chat_llm, chat_model, ollama_models
from game.phrases import (
    AWAY_GO_S,
    BOARD_FOLLOW_MAX_M,
    BOARD_FOLLOW_MAX_YAW_DEG,
    BOARD_REF,
    CHAT_ENOUGH,
    CHAT_MAX_TOKENS,
    CHAT_TIMEOUT_S,
    JPEG_QUALITY,
    LLM_MODELS,
    NUDGE_AFTER_S,
    PLAYER_MEMORY,
    ROBOT,
    SMALL_TALK_AFTER_S,
    TICK_HZ,
    load_player,
)
from game.roberto_game import RobertoGame, default_diff
from game.runner import Runner, SimWorld, spatial_guard, start_person_reader
from game.voices import (
    KokoroVoice,
    speak_on_mac,
    speech_out,
    stop_lab_whisper,
    tts_mode,
)

if TYPE_CHECKING:
    from game.board_start import BoardStart
    from game.voices import MacVoice
    from mac.safety_eye import CameraThread


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    mode = ap.add_mutually_exclusive_group()
    mode.add_argument("--sim", action="store_true",
        help="no arm or board camera; the laptop person reader stays on unless --no-person")
    mode.add_argument("--no-arm", action="store_true", help="camera and UI, arm simulated")
    mode.add_argument("--execute", action="store_true", help="live: moves the arm")
    ap.add_argument("--estop-confirmed", action="store_true")
    ap.add_argument("--no-cube", action="store_true", help="--sim: square 1 is empty")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--allow-origin", action="append", default=[], metavar="URL",
                    help="more page origins the web server accepts (e.g. http://192.168.1.5:8000)")
    ap.add_argument(
        "--level",
        choices=("easy", "normal", "hard", "perfect", "playable"),
        default="perfect",
        help="starting difficulty (perfect = hard, playable = normal); a known player's wins",
    )
    ap.add_argument(
        "--nudge-after",
        type=float,
        default=NUDGE_AFTER_S,
        help="seconds of the person's turn without a move or a word before one nudge (0: off)",
    )
    ap.add_argument(
        "--no-personalize",
        action="store_true",
        help="no onboarding, difficulty commands or player memory",
    )
    ap.add_argument(
        "--no-age-style",
        action="store_true",
        help="no style seeded from the person camera's coarse age bucket (every new player starts normal)",
    )
    ap.add_argument(
        "--no-absent-halt",
        action="store_true",
        help="the player leaving the laptop camera's view never halts a running motion and is "
        "never remarked on ('where did you go'); the next move still waits for them",
    )
    ap.add_argument(
        "--away-go-on",
        action="store_true",
        help="with --no-absent-halt: the next move waits for an absent player only AWAY_GO_S, "
        "then Roberto says he goes on and does (filming alone from the E-stop)",
    )
    ap.add_argument(
        "--midmove-board-halt",
        action="store_true",
        help="with --execute: halt a placement or clear when the board camera sees a hand on the "
        "player's side of the board, away from the arm's own path (off by default)",
    )
    ap.add_argument(
        "--board-moved-resume",
        action="store_true",
        help="after a board-moved halt, Reset arm by itself once the board is back on its place "
        "and nothing is over it for 2 s (off by default)",
    )
    ap.add_argument(
        "--auto-resume",
        action="store_true",
        help="with --execute: Reset arm by itself also after his own palm or mid-move board-guard halt, "
        "once nothing is over the board for 2 s (off by default)",
    )
    ap.add_argument(
        "--point-gestures",
        action="store_true",
        help="point at the cell (empty gripper, half speed) after a hint, a stray cube or a cheat",
    )
    ap.add_argument("--robot-first", action="store_true")
    ap.add_argument("--quiet", action="store_true", help="no gestures")
    ap.add_argument(
        "--cheat-gestures",
        action="store_true",
        help="rage / shake / taunt with the arm on a cheat (default: face and words only)",
    )
    ap.add_argument(
        "--addressed-only",
        action="store_true",
        help="open talk is answered only with his name in it, or right after his question or a talk with him",
    )
    ap.add_argument(
        "--no-small-talk",
        action="store_true",
        help="no light line once a game while the person thinks (SMALL_TALK_AFTER_S)",
    )
    ap.add_argument(
        "--say-board-moved",
        action="store_true",
        help="debug: say aloud when the board leaves its place and is back (default: log only)",
    )
    ap.add_argument(
        "--no-chain-clear",
        action="store_true",
        help="tidying: every clear goes home (default: the next one straight on from the release)",
    )
    ap.add_argument(
        "--knock-off",
        action="store_true",
        help="the knock-off ragequit: after losing a long game (or 'throw a tantrum' between games) "
        "Roberto pushes his cube on the outer column off the sheet",
    )
    ap.add_argument(
        "--tts",
        choices=("auto", "kokoro", "say", "browser"),
        default="auto",
        help="who speaks Roberto's lines: auto = Kokoro if installed (~/.hri/kokoro, HRI_KOKORO_DIR), "
        "else macOS say, else the browser",
    )
    ap.add_argument("--kokoro-voice", default="am_michael", help="the Kokoro voice (voices-v1.0.bin)")
    ap.add_argument(
        "--mac-say",
        action="store_true",
        help="same as --tts say: macOS say (Nathan (Enhanced) if installed)",
    )
    ap.add_argument(
        "--no-llm",
        action="store_true",
        help="open questions get a canned line, not the local model (Ollama)",
    )
    ap.add_argument(
        "--no-social-motion",
        action="store_true",
        help="voice and webcam greetings speak and animate, the arm stays still",
    )
    ap.add_argument(
        "--person-camera",
        type=int,
        default=None,
        help="camera index of the laptop camera for the person reader (default: found by name)",
    )
    ap.add_argument(
        "--no-person",
        action="store_true",
        help="no person reader: no faces, mood or hand gestures from the laptop camera",
    )
    ap.add_argument(
        "--person-debug",
        action="store_true",
        help="the person reader's telemetry in the UI state (person_debug)",
    )
    ap.add_argument(
        "--staging-squares",
        type=int,
        choices=range(1, len(board_frame.STAGING) + 1),
        default=5,
        help="pick from Squares 1..N, the lowest one holding a cube first (each needs staging_z); "
        "default 5, Kai's five black cubes",
    )
    ap.add_argument(
        "--follow-board-far",
        action="store_true",
        help=f"follow a nudged board up to {BOARD_FOLLOW_MAX_M * 1000:.0f} mm during the run (default "
        "60 mm); only with a camera mount that cannot be knocked, since a bumped camera looks the same",
    )
    where = ap.add_mutually_exclusive_group()  # the camera moved vs the board moved
    where.add_argument(
        "--board-at-lab",
        action="store_true",
        help="take the board where it lies as its lab.json place (forget a followed offset in "
        "~/.hri/board_follow.json). With a board_follow.json and the board off its saved place (a slid sheet, "
        "a re-mounted camera, a new sheet) it needs --board-checked: put the sheet under the arm with "
        "place.py check 0, s1 and s5 first (README.md#lab-setup)",
    )
    ap.add_argument(
        "--board-checked",
        action="store_true",
        help="with --board-at-lab: the sheet slid but place.py check 0 and check s1 just put it under the arm, "
        "so take it as the lab.json place anyway",
    )
    where.add_argument(
        "--board-where-seen",
        action="store_true",
        help="the board (not the camera) moved since the last run: start from where the camera sees "
        f"it, up to {BOARD_FOLLOW_MAX_M * 1000:.0f} mm and {BOARD_FOLLOW_MAX_YAW_DEG:.0f} deg from its "
        "lab.json place, the arm's targets moved with it and checked for reach",
    )
    ap.add_argument(
        "--no-follow-board",
        action="store_true",
        help="never follow a nudged board: any move of the board holds until it is put back (the old strict board)",
    )
    ap.add_argument("--seed", type=int, default=None)
    ap.add_argument("--sim-delay", type=float, default=0.5, help="SimArm seconds per job")
    ap.add_argument(
        "--sim-fault", choices=sorted(SIM_FAULTS),
        help="--sim/--no-arm: Roberto's first placement fails (protective: the UR's protective stop line; "
        "failed: the arrival guard's line), to rehearse the recovery lines",
    )  # fmt: skip
    return ap


def _options(argv: list[str] | None) -> argparse.Namespace:
    _profile()  # a bad HRI_BOARD stops here, one line, exit 2
    a = build_parser().parse_args(argv)
    if (a.board_where_seen or a.follow_board_far) and a.no_follow_board:
        raise SystemExit("--board-where-seen and --follow-board-far move the arm's targets with the board: "
                         "not with --no-follow-board")
    if a.board_checked and not a.board_at_lab:
        raise SystemExit("--board-checked goes with --board-at-lab")
    if a.away_go_on and not a.no_absent_halt:
        raise SystemExit("--away-go-on goes with --no-absent-halt")
    if a.sim_fault and a.execute:
        raise SystemExit("--sim-fault is for --sim or --no-arm, never with the real arm")
    if not (a.sim or a.no_arm or a.execute):
        raise SystemExit("choose a mode: --sim, --no-arm, or --execute --estop-confirmed")
    check_staging_squares(a.staging_squares)
    if a.execute:
        P.preflight(argparse.Namespace(execute=a.execute, estop_confirmed=a.estop_confirmed))
    return a


def _make_game(a: argparse.Namespace) -> RobertoGame:
    arm_idle = "sim" if a.sim else "no-arm" if a.no_arm else "idle"
    try:
        from game.vision_state import diff_board
    except ImportError:
        if not a.sim:
            raise
        diff_board = default_diff
    return RobertoGame(
        level=a.level,
        robot_first=a.robot_first,
        quiet=a.quiet,
        cheat_gestures=a.cheat_gestures,
        chain_clear=not a.no_chain_clear,
        knock_off=a.knock_off,
        addressed_only=a.addressed_only,
        say_board_moved=a.say_board_moved,
        point_gestures=a.point_gestures,
        social_motion=not a.no_social_motion,
        rng=random.Random(a.seed),
        arm_idle=arm_idle,
        hand_placed=a.no_arm,
        diff=diff_board,
        personalize=not a.no_personalize,
        nudge_after_s=a.nudge_after,
        small_talk_after_s=0.0 if a.no_small_talk else SMALL_TALK_AFTER_S,
        age_style=not a.no_age_style,
        absent_halt=not a.no_absent_halt,
        away_go_on=a.away_go_on,
    )


def _configure_voice(runner: Runner, mac: MacVoice | KokoroVoice | None) -> None:
    game = runner.game
    if isinstance(mac, KokoroVoice):  # a calm player hears a calmer voice
        mac.speed_of = lambda: STYLE_SPEECH.get(game.style, 1.0)
        mac.on_heard, runner.tts_timed = runner.turn_heard, True  # [turn timing] tts
        # canned lines start at once: cached in the background at this style's
        # speed, never while the arm moves
        runner.warm_lines = lambda lines, disk: mac.warm(lines, [mac.speed_of()], disk=disk)
        mac.warm_paused = lambda: runner.moving() or game.busy is not None
        runner.speech_tag = mac.tag  # banter waiting behind a line is dropped for the announce
        runner.warm_voice()
    if game.personalize:
        runner.memory_path = PLAYER_MEMORY
        if (prof := load_player(PLAYER_MEMORY)) is not None:
            game.use_player(prof)
            print(f"player memory: {prof['name']}, {prof['difficulty']}")


def _configure_chat(runner: Runner) -> None:
    installed = ollama_models()
    model = chat_model(installed, os.environ.get("HRI_LLM_MODEL"))
    if installed is not None and model not in installed:
        print(f"chat: {model} is not in Ollama, canned lines only (ollama pull {model})")
    elif model != LLM_MODELS[0]:
        print(f"chat: {model} ({LLM_MODELS[0]} answers better: ollama pull {LLM_MODELS[0]})")
    else:
        print(f"chat: {model}")
    llm = chat_llm(model)  # warms the model in the background; absent Ollama: canned lines

    def ask(text: str, system: str, max_tokens: int = CHAT_MAX_TOKENS) -> str:
        # Open chat ends at its first full sentence past CHAT_ENOUGH; reactions
        # and names keep their whole answer (a [GESTURE] tag comes last).
        enough = CHAT_ENOUGH if max_tokens == CHAT_MAX_TOKENS else 0
        return llm.quick(text, system, timeout=CHAT_TIMEOUT_S, max_tokens=max_tokens, enough=enough)

    runner.chat, runner.chat_takes_tokens = ask, True


def _configure_arm(a: argparse.Namespace, runner: Runner) -> None:
    if a.execute:
        runner.arm = UrArm(P.load(), staging_squares=a.staging_squares)
        runner.live = True
        runner.board_resume, runner.auto_resume = a.board_moved_resume, a.auto_resume
        if a.midmove_board_halt:
            lab = P.load()
            cells_xy = [(float(c[0]), float(c[1])) for c in P.cells(lab)]
            squares_xy = [(float(q[0]), float(q[1])) for q in (P.staging_spot(lab, i) for i in range(a.staging_squares))]
            runner.midmove_xy = (cells_xy, squares_xy)
            print("mid-move board halt: a hand over 2 cells off the arm's path and shadow halts a place or clear")
    else:
        runner.arm = SimArm(a.sim_delay, fail_place=SIM_FAULTS.get(a.sim_fault or "", ""))


def _open_camera(a: argparse.Namespace) -> tuple[CameraThread, int, Any, Any, float, Any]:
    import cv2
    import vision as V  # noqa: N812

    from game.vision_state import FOLLOW_MAX_SPREAD_M, settled_board_pose
    from mac.safety_eye import CameraThread

    print(board_sheet_line())  # the marker size the pose fit uses
    if not BOARD_REF.exists():
        raise SystemExit(f"{BOARD_REF} missing: vision.py board-ref with an empty board")
    baseline = cv2.imread(str(BOARD_REF))
    if baseline is None:
        raise SystemExit(f"{BOARD_REF}: unreadable; take it again")
    first = V.grab()
    if V.looks_infrared(first) or V.looks_infrared(baseline):
        which = "camera" if V.looks_infrared(first) else "~/.hri/board_ref.png"
        raise SystemExit(f"{which}: {V.IR_HINT}")
    board_index = V.INDEX
    cam = CameraThread(V.INDEX, V.SIZE, strict_size=True)
    # The D435's first frames are dark while it auto-exposes: the board
    # pose and the reference only once its colour has settled.
    print("waiting for the camera's colour to settle (hands out of view) ...")
    warm, took = V.wait_settled(cam.latest)
    # The start-up pose (a small nudge is followed from it): the average
    # of several settled frames, not one grab.
    got = settled_board_pose(cam.latest, V.K, V.DIST)
    if got is None:
        cam.stop()
        raise SystemExit("board not found in the settled frames: vision.py snap (all four cards in view)")
    t_cam_board, spread, used = got
    print(f"board pose: the average of {used} settled frames, {spread * 1000:.2f} mm spread at the farthest square")
    if spread > FOLLOW_MAX_SPREAD_M:
        if not a.no_follow_board:
            cam.stop()
            raise SystemExit(
                f"the board pose is too noisy at start-up ({spread * 1000:.1f} mm at the farthest square, "
                f"limit {FOLLOW_MAX_SPREAD_M * 1000:.1f} mm): check the light and that all four cards "
                "are in view, or start with --no-follow-board"
            )
        print("warning: the board pose is noisy (strict board: no following)")
    return cam, board_index, baseline, warm, took, t_cam_board


def _board_reference(a: argparse.Namespace, runner: Runner, cam: CameraThread, baseline: Any, t_cam_board: Any) -> tuple[Any, BoardStart]:
    import vision as V  # noqa: N812

    from game.vision_state import carry_reference, reference_pose

    # Check the mount before board_start persists the board pose.
    try:
        if why := remount_why(t_cam_board, board_follow_path(), a.board_at_lab, a.board_checked):
            raise SystemExit(why)  # before the board_ref.png check: the re-mount routine first
        baseline, ref_note = staging_reference(baseline, V.K, V.DIST, t_cam_board, reference_pose, carry_reference)
    except BaseException:
        cam.stop()
        raise
    print(ref_note)
    # Where the board is against its lab.json place (board_follow.json):
    # back on the tape, where it was last followed, or refuse to start.
    try:
        bs = board_start(
            t_cam_board, board_follow_path(), follow=not a.no_follow_board, at_lab=a.board_at_lab,
            where_seen=a.board_where_seen, touch=board_touch(getattr(runner.arm, "s_lab", None)),
            checked=a.board_checked,
        )
    except SystemExit:
        cam.stop()
        raise
    print(bs.note)
    runner.board_store = board_follow_path()
    return baseline, bs


def _configure_board(a: argparse.Namespace, runner: Runner, cam: CameraThread, baseline: Any, bs: BoardStart) -> None:
    import vision as V  # noqa: N812

    from game.vision_state import FOLLOW_FAR_M, FOLLOW_MAX_M, BoardVision

    # The camera follows a nudge only once the arm's targets moved with it.
    # Its own cap counts from the lab.json place: an offset already past
    # 60 mm (--board-where-seen, or one restored) needs the far cap too.
    far = a.follow_board_far or bs.total.distance > FOLLOW_MAX_M
    follow_cap = FOLLOW_FAR_M if far else FOLLOW_MAX_M
    runner.vision = BoardVision(
        V.K, V.DIST, bs.t_now, baseline, staging_squares=a.staging_squares,
        follow=not a.no_follow_board,
        follow_check=None if a.no_follow_board else runner.follow_board,
        t_start=bs.t_lab, follow_max_m=follow_cap,
    )  # fmt: skip
    if why := restore_board_offset(runner.arm, bs):
        cam.stop()
        raise SystemExit(f"the board offset could not be restored: {why}")
    if bs.save_after_restore:
        save_board_follow(
            board_follow_path(), bs.t_lab, bs.t_now, touch=board_touch(getattr(runner.arm, "s_lab", None))
        )  # only now: the arm took it
    print(
        "board: a moved board holds until it is put back (--no-follow-board)"
        if a.no_follow_board
        else f"board: a nudge up to {follow_cap * 1000:.0f} mm from the lab.json place and "
        f"{BOARD_FOLLOW_MAX_YAW_DEG:.0f} deg is followed once settled, if every target stays in reach "
        f"(--follow-board-far: {FOLLOW_FAR_M * 1000:.0f} mm; --no-follow-board: never)"
    )
    runner.grab = cam.latest
    runner.grab_stamp = lambda: cam.stamp
    # The first New Game waits for the frames to show the staged cubes.
    runner.game.staged_squares = [False] * a.staging_squares


def _startup_cubes(runner: Runner, cam: CameraThread, warm: Any, took: float) -> list[int]:
    import vision as V  # noqa: N812

    from game.vision_state import wait_valid_frames

    startup_cubes: list[int] = []
    if warm is not None and wait_valid_frames(cam.latest, size=V.SIZE, timeout=3.0) is not None:
        print(f"camera settled after {took:.1f} s")
    else:
        warm = None
    if warm is None:
        print("warning: no good camera frame; using ~/.hri/board_ref.png")
    elif runner.vision.reset_reference(warm):
        print("board reference taken from the live view")
    else:
        print(f"board reference from ~/.hri/board_ref.png: {runner.vision.reset_refused}")
        # Refused for any reason (cubes, a hand): no game until the board
        # reads clear and a fresh reference is taken.
        startup_cubes = list(getattr(runner.vision, "reset_occupied", []) or []) or [-1]
        seed = getattr(runner.vision, "seed_cubes", None)
        seeded = seed() if callable(seed) else {}
        if seeded:  # read as cubes from the start, not as a hand sweeping over the board
            print("start-up cubes: " + ", ".join(f"cell {j} {'black' if c == ROBOT else 'red'}" for j, c in sorted(seeded.items())))
    return startup_cubes


def _configure_preview(a: argparse.Namespace, runner: Runner) -> None:
    import cv2
    import vision as V  # noqa: N812

    from game.vision_state import render_debug

    runner.render = lambda f, vf: render_debug(
        f, vf, V.K, V.DIST, runner.vision.t_cam_board, staging_squares=a.staging_squares
    )  # the current pose: it follows a nudged board

    def encode(img: Any) -> bytes | None:
        ok, buf = cv2.imencode(".jpg", img, [int(cv2.IMWRITE_JPEG_QUALITY), JPEG_QUALITY])
        return buf.tobytes() if ok else None

    runner.encode = encode
    runner.monitor = spatial_guard(a)


def _run(runner: Runner, cam: CameraThread | None, mac: MacVoice | KokoroVoice | None) -> int:
    try:
        while True:
            t0 = time.monotonic()
            runner.step()
            time.sleep(max(0.0, 1 / TICK_HZ - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        runner.halt()
    finally:
        if runner.vision is not None:
            print(runner.board_offset_line())
        if cam is not None:
            cam.stop()
        if mac is not None:
            mac.close()
        stop_lab_whisper()
        if runner.person is not None:
            runner.person.stop()
    return 0


def main(argv: list[str] | None = None) -> int:
    a = _options(argv)
    from web.server import Hub, serve

    hub = Hub()
    mac, speech_line = speech_out(hub, tts_mode(a), a.kokoro_voice)
    if mac is not None:
        speak_on_mac(hub, mac)
    print(speech_line)
    game = _make_game(a)
    runner = Runner(game, hub, None)
    _configure_voice(runner, mac)
    if not a.no_llm:
        _configure_chat(runner)
    _configure_arm(a, runner)
    cam = None
    board_index = None
    startup_cubes: list[int] = []
    if a.sim:
        runner.world = SimWorld(staged=not a.no_cube)
    else:
        cam, board_index, baseline, warm, took, pose = _open_camera(a)
        baseline, bs = _board_reference(a, runner, cam, baseline, pose)
        _configure_board(a, runner, cam, baseline, bs)
        startup_cubes = _startup_cubes(runner, cam, warm, took)
        _configure_preview(a, runner)
    runner.person = start_person_reader(a, board_index)
    runner.person_debug = a.person_debug and runner.person is not None
    with serve(hub, host=a.host, port=a.port, allow_origins=a.allow_origin):
        print(f"Roberto is at http://{a.host}:{a.port} (voice box), /operator (game page)  ({game.arm_idle}; Ctrl-C to quit)")
        if a.execute:
            print(f"speed scale {P.speed_scale():.2f} (HRI_SPEED_SCALE). Keep a person at the E-stop.")
            if a.away_go_on:
                print(f"--away-go-on: the arm moves {AWAY_GO_S:.0f} s after the player leaves the laptop camera's "
                      "view; the person at the E-stop watches every motion")
        if startup_cubes:
            runner.run_actions(game.wait_for_clear_board(startup_cubes, runner.clock()))
            runner.refresh_ref, runner.refresh_why = True, "new_game"
        else:
            runner.run_actions(game.new_game(runner.clock()))
        return _run(runner, cam, mac)
