#!/usr/bin/env python3
"""Lab bring-up, one step at a time.

    scripts/lab_smoke.py                 all steps, a to e
    scripts/lab_smoke.py --from c        start at step c
    scripts/lab_smoke.py --only a        one step
    scripts/lab_smoke.py --sim --yes     rehearse every step against the fake
                                         arm and rendered cameras (no hardware)

    a  both cameras: four markers and their fit, how steeply the board camera
       looks, the empty-board reference, a hand over the board, and the social
       camera (presence only: it does not guard)
    b  touch-offs: the board from cells 0, 2 and 6, its shape, the camera
       registered from it, the hand-eye error if hand-eye exists, and no cell
       hidden by the arm at home
    c  hover over cells 0, 4 and 8 (1, 5 and 9 counting from 1), down to 3 cm,
       with the predicted fingertip drawn into the camera image
    d  one cube from the staging row onto cell 1, step by step, then seen there
    e  the six gestures, slowest first, then one live turn of play.py

Every arm motion asks for `yes` first; nothing is implied by an earlier answer.
A person must be at the E-stop for the whole session.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
for p in (
    ROOT,
    ROOT / "infra",
    ROOT / "infra/tools",
    ROOT / "ros2_ws/src/hri_tictactoe",
):
    sys.path.insert(0, str(p))

import gesture as G  # noqa: E402, N812
import place as P  # noqa: E402, N812
import play  # noqa: E402
from hri_tictactoe import cell_read  # noqa: E402
from hri_tictactoe.board_find import find_board  # noqa: E402

from core import board_frame, emote, loop, occlusion, rigid, ur3e  # noqa: E402
from core import place as plan  # noqa: E402
from core.moves import cell_name  # noqa: E402

HOVER_CELLS = (0, 4, 8)
PLACE_CELL = 1
MAX_FIT_PX = 1.5
MAX_HANDEYE_MM = 10.0


class StepFailedError(Exception):
    pass


@dataclass
class Kit:
    """Cameras, the person, and the hardware stand-ins for a rehearsal."""

    grab_micro: Callable[[], np.ndarray | None]
    grab_macro: Callable[[], np.ndarray | None]
    k: np.ndarray
    dist: np.ndarray
    hri: Path
    yes: bool = False  # answer every question with yes (rehearsal only)
    jog: Callable[[int], None] | None = None  # rehearsal: the person jogs to a cell
    hand: Callable[[bool], None] | None = None  # rehearsal: a hand over the board
    cube: Callable[[], None] | None = None  # rehearsal: a cube onto staging spot 0
    macro_index: int = 1
    notes: list[str] = field(default_factory=list)

    def ask(self, prompt: str) -> bool:
        if self.yes:
            print(f"{prompt} [yes]")
            return True
        return input(f"{prompt} Type yes: ").strip().lower() == "yes"

    def wait(self, prompt: str) -> None:
        if self.yes:
            print(f"{prompt} [ok]")
            return
        input(f"{prompt} Enter when done. ")

    def must(self, ok: bool, what: str) -> None:
        print(f"  {'ok  ' if ok else 'FAIL'} {what}")
        if not ok:
            raise StepFailedError(what)


def frames(kit: Kit, n: int) -> list[np.ndarray]:
    out = []
    for _ in range(n * 3):
        f = kit.grab_micro()
        if f is not None:
            out.append(f)
        if len(out) == n:
            break
    return out


def motion(kit: Kit, what: str) -> None:
    if not kit.ask(f"MOVE: {what}. Person at the E-stop, area clear?"):
        raise StepFailedError(f"not confirmed: {what}")


def home(kit: Kit) -> None:
    """Bring the arm home, if it is not, with a confirmed move."""
    q = P.read_q()
    if max(abs(a - b) for a, b in zip(q, ur3e.HOME_DEG, strict=True)) <= P.HOME_TOL_DEG:
        return
    s = P.load()
    env = P.envelope(s)
    tip = plan.tip(q, s["tool_length"])
    # After a touch-off the tip is on the surface: allow that height for the
    # straight lift that starts there, nothing lower.
    env = plan.Envelope(
        floor_z=min(env.floor_z, tip[2] - 0.003), tool_length=env.tool_length
    )
    moves = plan.retreat(q, ur3e.HOME_DEG, env, s["table"][2] + plan.Heights().hover)
    motion(
        kit, f"from {[round(v) for v in q]}: " + " then ".join(m.label for m in moves)
    )
    P.preflight(argparse.Namespace(execute=True, estop_confirmed=True), need_home=False)
    for m in moves:
        P.run_move(m, env)


# a


def step_a(kit: Kit) -> None:
    print("a  cameras")
    fs = frames(kit, 5)
    kit.must(len(fs) == 5, "board camera delivers frames")
    fix = find_board(fs[-1], kit.k, kit.dist)
    kit.must(fix is not None and fix.markers == (0, 1, 2, 3), "all four cards read")
    assert fix is not None
    kit.must(
        fix.reproj_px <= MAX_FIT_PX,
        f"marker fit {fix.reproj_px:.2f} px <= {MAX_FIT_PX}",
    )
    par = cell_read.parallax(fix.t_cam_board)
    axis = cell_read.axis_lean(fix.t_cam_board)
    kit.must(
        par <= cell_read.MAX_PARALLAX or axis <= cell_read.MAX_OBLIQUE_LEAN,
        f"cube tops lean {par * 1000:.0f} mm in view ({axis * 1000:.0f} along an axis), "
        f"<= {cell_read.MAX_PARALLAX * 1000:.0f} or "
        f"{cell_read.MAX_OBLIQUE_LEAN * 1000:.0f} along each axis "
        "(higher or steeper camera if not)",
    )
    kit.wait("Clear the board and both staging rows (no cubes), arm at home.")
    img = frames(kit, 9)
    ref_img = np.median(np.stack(img), axis=0).astype(np.uint8)
    cv2.imwrite(str(kit.hri / "board_ref.png"), ref_img)
    kit.must(True, f"board reference {kit.hri / 'board_ref.png'}")
    reader = cell_read.CellReader.from_frame(ref_img, kit.k, kit.dist, fix.t_cam_board)

    if kit.hand:
        kit.hand(True)
    kit.wait("Hold a hand flat over the centre cell, 10 cm up.")
    f = kit.grab_micro()
    r = reader.read(f, kit.k, kit.dist, fix.t_cam_board) if f is not None else None
    kit.must(r is not None and r.occluded, "a hand over the board reads as occluded")
    if kit.hand:
        kit.hand(False)

    cfg_path = kit.hri / "macro.json"
    first = kit.grab_macro()
    kit.must(
        first is not None, f"social camera (index {kit.macro_index}) delivers frames"
    )
    assert first is not None
    if not cfg_path.exists():
        cfg = {"index": kit.macro_index, "fx": 0.8 * first.shape[1]}
        cfg_path.write_text(json.dumps(cfg))
        kit.notes.append(f"{cfg_path}: social camera index, fx {cfg['fx']:.0f} px (estimate)")


# b


def anchor(kit: Kit) -> tuple[rigid.Mat, rigid.Mat, np.ndarray]:
    s = P.load()
    f = kit.grab_micro()
    fix = find_board(f, kit.k, kit.dist) if f is not None else None
    if fix is None:
        raise StepFailedError("board not found")
    a = play.anchor_from_lab(s, fix.t_cam_board)
    return a.t_pendant_board, a.t_pendant_cam, fix.t_cam_board


def step_b(kit: Kit) -> None:
    print("b  touch-offs and the board in the robot frame")
    s = P.load()
    missing = [k for k in ("table", "cell0", "cell2", "cell6") if k not in s]
    for name in missing:
        target = {
            "table": "bare mat beside the board",
            "cell0": "the cross of cell 0",
            "cell2": "the cross of cell 2",
            "cell6": "the cross of cell 6",
        }[name]
        if kit.jog:
            kit.jog({"table": -1, "cell0": 0, "cell2": 2, "cell6": 6}[name])
        kit.wait(
            f"Pendant in Local, tool vertical (place.py hover first if needed), jog the "
            f"closed fingertips down onto {target}, pendant back to Remote."
        )
        kit.must(P.cmd_teach(argparse.Namespace(name=name)) == 0, f"taught {name}")
    if missing:
        home(kit)
    s = P.load()
    errs = plan.board_shape_errors(
        P.xyz(s["cell0"]), P.xyz(s["cell2"]), P.xyz(s["cell6"]), board_frame.PITCH
    )
    kit.must(
        not errs,
        "touch-offs form a 120 mm square" + (f": {'; '.join(errs)}" if errs else ""),
    )
    t_pb, t_pc, t_cb = anchor(kit)
    cam = rigid.apply(t_pc, (0.0, 0.0, 0.0))
    print(
        f"  camera registered from the board at pendant ({cam[0]:+.3f}, {cam[1]:+.3f}, {cam[2]:+.3f}) m"
    )
    he = Path.home() / ".hri" / "handeye.yaml"
    if he.exists() and not kit.yes:
        import yaml

        t_cam = board_frame.from_camera(
            yaml.safe_load(he.read_text())["matrix"], t_cb.tolist()
        )
        worst, yaw = board_frame.disagreement(t_pb, t_cam)
        print(
            f"  hand-eye against the touch-offs: worst cell {worst * 1000:.1f} mm, yaw {np.degrees(yaw):.1f} deg"
        )
        kit.notes.append(
            f"hand-eye error at the cells {worst * 1000:.1f} mm (touch-off reference)"
        )
        if worst * 1000 > MAX_HANDEYE_MM:
            print(
                "  (only a warning: play.py uses the touch-offs and the board, not hand-eye)"
            )
    hidden = occlusion.hidden_cells(ur3e.HOME_DEG, s["tool_length"], t_pc, t_pb)
    kit.must(
        not hidden,
        f"the arm at home hides no cell from the camera {sorted(hidden) or ''}",
    )
    for i, c in enumerate(board_frame.cells(t_pb)):
        print(f"  cell {i}  {P.both(c)}")


# c


def draw_tip(kit: Kit, t_pc: rigid.Mat, path: Path) -> None:
    q = P.read_q()
    s = P.load()
    f = kit.grab_micro()
    if f is None:
        return
    tip = plan.tip(q, s["tool_length"])
    cam = occlusion.Pinhole(
        kit.k[0, 0], kit.k[1, 1], kit.k[0, 2], kit.k[1, 2], f.shape[1], f.shape[0]
    )
    pr = occlusion.project(cam, rigid.inv(t_pc), tip)
    if pr:
        cv2.drawMarker(
            f, (round(pr[0]), round(pr[1])), (0, 0, 255), cv2.MARKER_CROSS, 30, 2
        )
    cv2.imwrite(str(path), f)


def step_c(kit: Kit) -> None:
    print(
        "c  hover over cells " + ", ".join(f"{c} ({cell_name(c)})" for c in HOVER_CELLS)
    )
    _, t_pc, _ = anchor(kit)
    s = P.load()
    env = P.envelope(s)
    t_pb = board_frame.from_touchoffs(s["cell0"], s["cell2"], s["cell6"])
    home(kit)
    for c in HOVER_CELLS:
        target = board_frame.cells(t_pb)[c]
        h = plan.Heights()
        above = (target[0], target[1], target[2] + h.hover)
        near = (target[0], target[1], target[2] + 0.03)
        q_above = plan.solve(above, plan.SEED, env)
        down = plan.line(above, near, q_above, env)
        up = plan.line(near, above, down[-1], env)
        motion(kit, f"home -> 9 cm over cell {c} ({cell_name(c)}) -> down to 3 cm")
        P.preflight(argparse.Namespace(execute=True, estop_confirmed=True))
        P.run_move(plan.travel(ur3e.HOME_DEG, q_above, env), env)
        P.run_move(plan.Move("down to 3 cm", down, slow=True), env)
        shot = kit.hri / f"hover_cell{c}.png"
        draw_tip(kit, t_pc, shot)
        got = plan.tip(P.read_q(), s["tool_length"])
        err = float(np.hypot(got[0] - near[0], got[1] - near[1]))
        kit.must(err < 0.002, f"tip at cell {c} within {err * 1000:.1f} mm of the plan")
        print(f"  look from two sides: fingertips over the cross; red cross in {shot}")
        ok = kit.ask("  Are the fingertips over the cross, 3 cm up?")
        motion(kit, f"up and home from cell {c}")
        P.run_move(plan.Move("up", up, slow=True), env)
        P.run_move(plan.travel(up[-1], ur3e.HOME_DEG, env), env)
        kit.must(ok, f"cell {c} confirmed by eye")


# d


def step_d(kit: Kit) -> None:
    print(f"d  one cube onto cell {PLACE_CELL} ({cell_name(PLACE_CELL)})")
    s = P.load()
    ref = cv2.imread(str(kit.hri / "board_ref.png"))
    ref_fix = find_board(ref, kit.k, kit.dist) if ref is not None else None
    kit.must(ref_fix is not None, "board reference from step a")
    assert ref_fix is not None
    reader = cell_read.CellReader.from_frame(ref, kit.k, kit.dist, ref_fix.t_cam_board)
    if kit.cube:
        kit.cube()
    kit.wait("Put one cube on the first staging spot (board +x side, row of cell 2).")
    t_pb, _, t_cb = anchor(kit)
    f = kit.grab_micro()
    assert f is not None
    r = reader.read(f, kit.k, kit.dist, t_cb)
    spot = r.staging[0]
    kit.must(spot is not None, "the camera finds the cube on staging spot 0")
    assert spot is not None
    p = rigid.apply(t_pb, (spot[0], spot[1], 0.0))
    supply = (p[0], p[1], s["table"][2])
    steps = plan.pick_and_place(
        ur3e.HOME_DEG,
        supply,
        board_frame.cells(t_pb)[PLACE_CELL],
        P.envelope(s),
        square_to=math.degrees(rigid.yaw_of(t_pb)),
    )
    P.describe(steps, s["tool_length"])
    home(kit)
    motion(
        kit,
        f"pick and place onto cell {PLACE_CELL}, Enter before each of {len(steps)} steps",
    )
    P.preflight(argparse.Namespace(execute=True, estop_confirmed=True))
    P.execute(steps, step_mode=not kit.yes, env=P.envelope(s))
    time.sleep(0.2)
    f = kit.grab_micro()
    fix = find_board(f, kit.k, kit.dist, play.play_board()) if f is not None else None
    kit.must(fix is not None, "board in view after the placement")
    assert fix is not None and f is not None
    r = reader.read(f, kit.k, kit.dist, fix.t_cam_board)
    kit.must(
        r.occupied[PLACE_CELL] is True and sum(bool(o) for o in r.occupied) == 1,
        f"the camera sees the cube on cell {PLACE_CELL} and nowhere else",
    )


# e


def step_e(kit: Kit, live: Callable[[], int]) -> None:
    print("e  gestures, then one live turn")
    home(kit)
    order = sorted(emote.GESTURES, key=lambda n: emote.GESTURES[n].fraction)
    for name in order:
        g = emote.GESTURES[name]
        kit.must(not emote.problems(name), f"{name} passes its checks")
        motion(
            kit,
            f"gesture {name} ({g.fraction:.0%} of max speed, about {G.duration(name):.0f} s): {g.meaning}",
        )
        P.preflight(argparse.Namespace(execute=True, estop_confirmed=True))
        G.play(name)
        off = G.off_home(P.read_q())
        kit.must(
            off < G.ARRIVAL_TOL_DEG,
            f"{name} ends at home ({off:.2f} deg off, under {G.ARRIVAL_TOL_DEG})",
        )
    kit.wait(
        "Take the cube off cell 1 back to a staging spot; leave three or more staged."
    )
    motion(kit, "one turn of play.py: you place a token, the robot answers")
    kit.must(live() == 0, "one live turn played and verified")


# kits


def real_kit(macro_index: int) -> Kit:
    import vision as V  # noqa: N812

    from mac.safety_eye import CameraThread

    cam = CameraThread(macro_index, (640, 360))
    time.sleep(1.0)
    return Kit(
        lambda: V.grab(3),
        lambda: cam.latest(),
        V.K,
        V.DIST,
        Path.home() / ".hri",
        macro_index=macro_index,
    )


def sim_kit(tmp: Path, yes: bool) -> tuple[Kit, Callable[[], int]]:
    """The fake arm and the rendered table, as in scripts/sim_game.py."""
    from sim import harness, scene

    sim = harness.Sim(tmp, seed=11)
    sim.world.cubes = []  # step a wants the table clear
    s = P.load()
    for k in ("table", "cell0", "cell2", "cell6"):
        s.pop(k, None)  # step b teaches them, by "jogging"
    P.save(s)
    w = sim.world

    def jog(cell: int) -> None:
        if cell < 0:
            p = w.on_board(0.15, 0.0)
        else:
            p = w.on_board(*board_frame.cell_in_board(cell)[:2])
        x, y, z = harness.pendant(p)
        q = plan.solve((x, y, z), plan.SEED, plan.Envelope(floor_z=z - 0.01))
        sim.fake.q = [np.radians(v) for v in q]

    def hand(on: bool) -> None:
        w.hand = (0.0, 0.0) if on else None

    def cube() -> None:
        w.stage(1)

    def grab() -> np.ndarray:
        w.follow(harness.q_deg(sim.fake))
        return w.micro()

    def live() -> int:
        g = sim.game
        sim.wait(12)
        sim.say("new game")
        sim.run_until(lambda: g.phase is loop.Phase.HUMAN)
        sim.reach_and_place(4)
        sim.run_until(
            lambda: len(g.session.history) == 2 and g.phase is loop.Phase.HUMAN, 90
        )
        return 0 if harness.physical_board(w) == g.session.board else 1

    def setup_after_d() -> None:
        w.cubes = [k for k in w.cubes if k.held]  # the cube on cell 1 goes back
        w.stage(5)

    kit = Kit(
        grab,
        sim.social.frame,
        scene.K,
        scene.DIST,
        tmp,
        yes=yes,
        jog=jog,
        hand=hand,
        cube=cube,
    )
    kit.notes.append("rehearsal against the fake arm and rendered cameras")

    def live_with_reset() -> int:
        setup_after_d()
        rc = live()
        sim.close()
        return rc

    return kit, live_with_reset


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--from", dest="start", default="a", choices="abcde")
    ap.add_argument("--only", choices="abcde")
    ap.add_argument("--sim", action="store_true", help="rehearse without hardware")
    ap.add_argument("--yes", action="store_true", help="answer yes (only with --sim)")
    ap.add_argument(
        "--macro-index", type=int, default=1, help="social camera (1: MacBook)"
    )
    ap.add_argument(
        "--no-macro", action="store_true", help="step e plays without the social camera"
    )
    a = ap.parse_args()
    if a.yes and not a.sim:
        raise SystemExit(
            "--yes is for the rehearsal only: at the robot, every motion is confirmed"
        )
    steps = "abcde"
    todo = a.only or steps[steps.index(a.start) :]
    tmp_ctx = tempfile.TemporaryDirectory() if a.sim else None
    if a.sim:
        assert tmp_ctx is not None
        kit, live = sim_kit(Path(tmp_ctx.name), a.yes)
    else:
        kit = real_kit(a.macro_index)
        if not kit.ask("Is a person at the E-stop now, for this whole session?"):
            raise SystemExit("not without a person at the E-stop")
        ok, why = P.robot_ok()
        if not ok:
            raise SystemExit(f"robot not ready: {why}")

        def live() -> int:
            cmd = [
                sys.executable,
                str(ROOT / "infra/tools/play.py"),
                "--execute",
                "--estop-confirmed",
                "--turns",
                "1",
            ] + (["--no-macro"] if a.no_macro else [])
            return subprocess.call(cmd)

    run: dict[str, Callable[[], None]] = {
        "a": lambda: step_a(kit),
        "b": lambda: step_b(kit),
        "c": lambda: step_c(kit),
        "d": lambda: step_d(kit),
        "e": lambda: step_e(kit, live),
    }
    done = []
    try:
        for s in todo:
            run[s]()
            done.append(s)
    except StepFailedError as e:
        print(f"\nstopped at step {s}: {e}")
        print("fix it, then: scripts/lab_smoke.py --from " + s)
        return 1
    except KeyboardInterrupt:
        print(
            "\ninterrupted: Ctrl-C stops this script, not the arm. Pendant or E-stop."
        )
        return 130
    finally:
        if tmp_ctx is not None:
            tmp_ctx.cleanup()
    print(f"\nsteps {', '.join(done)} passed")
    for n in kit.notes:
        print(f"note: {n}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
