"""Arm speeds and the arms: SimArm without hardware, UrArm via place.py."""
from __future__ import annotations

import math
import threading
import time
from collections.abc import Callable
from dataclasses import replace

from game import _boot  # noqa: F401

# isort: split
import place as P  # noqa: N812

from core import board_frame, rigid
from core import game as G  # noqa: N812
from core import place as plan
from core import urscript as US  # noqa: N812
from game.actions import STOW_CELL, ArmResult
from game.board_start import BoardAt, unprobed_squares
from game.phrases import (
    BOARD_FOLLOW_MAX_M,
    BOARD_FOLLOW_MAX_YAW_DEG,
    FAILURE_ASK_S,
    HOME,
    HOME_TOL_DEG,
    MAX_PRESS_IN_M,
    PROTECTIVE_WHY,
    placement_heights,
)

# arms

# Placements and clears run at a speed by difficulty, times HRI_SPEED_SCALE
# (place.speed_scale), the product clamped to [min(SPEED_FLOOR, base), 1.0]:
# never above the speed cap, so at HRI_SPEED_SCALE 1.0 hard is as fast as
# normal, and the floor never lifts easy above what HRI_SPEED_SCALE allows.
# Gestures and the retreat keep the base scale (their programs are checked per scale).
DIFFICULTY_SPEED = {"easy": 0.85, "normal": 1.0, "hard": 1.15}
POINT_Z = 0.12  # a point stops this far above the cell's surface (above Heights.hover)
POINT_HIGH = 0.18  # the approach height over the cell
POINT_SPEED = 0.5  # times the base scale
POINT_HOLD_S = 0.8
STYLE_SPEED = {"calm": 0.8, "normal": 1.0, "fun": 1.0}  # a style only ever slows the arm
# Kokoro's speed per style: am_michael stays crisp at 0.95; fun a touch brisker (the arm never is).
STYLE_SPEECH = {"calm": 0.95, "normal": 1.0, "fun": 1.04}
SPEED_FLOOR = 0.1


def arm_speed(level: str, base: float, style: str = "normal") -> float:
    """The speed scale a placement or clear runs at for `level`, HRI_SPEED_SCALE
    `base` and the person's `style` (calm: slower, never faster)."""
    want = base * DIFFICULTY_SPEED[G.difficulty(level)] * min(1.0, STYLE_SPEED.get(style, 1.0))
    return min(1.0, max(min(SPEED_FLOOR, base), want))


# The speed is already at the UR3e's 180 deg/s cap at HRI_SPEED_SCALE 1.0, so
# hard mode (lab 2026-12-11) gets a harder ramp instead: placements and
# clears at HARD_ACCEL rad/s^2 (normal 4, place.SPEED), times HRI_SPEED_SCALE
# like the speed. The creep onto a cell, gestures and the retreat keep theirs;
# calm never gets it (a style only ever slows the arm).
HARD_ACCEL = US.HARD_MAX_ACCEL  # 6 rad/s^2


def arm_accel(level: str, style: str = "normal") -> float | None:
    """The ramp a placement or clear runs at (None: place.SPEED's)."""
    return HARD_ACCEL if G.difficulty(level) == "hard" and style != "calm" else None


def speed_factor(level: str, base: float, style: str = "normal") -> float:
    """What UrArm hands run_move (which multiplies by HRI_SPEED_SCALE itself)
    for arm_speed(level, base, style), never a rounding hair over 1.0 there."""
    f = arm_speed(level, base, style) / base
    while f * base > 1.0:
        f = math.nextafter(f, 0.0)
    return f


# --sim-fault: the first placement fails as UrArm reports it, so the cue
# card's recovery lines can be rehearsed without the arm.
SIM_FAULTS = {
    "protective": f"{PROTECTIVE_WHY}: unlock it on the pendant, then Reset arm (sim)",
    "failed": "move did not arrive within the guard (sim)",
}


class SimArm:
    """No hardware: every job takes `delay` seconds and succeeds, unless
    halt() came meanwhile (then "halted", as UrArm reports a stopj), or
    `fail_place` is set: the next placement fails with that reason (once)."""

    def __init__(self, delay: float = 0.5, log: Callable[[str], None] = print, fail_place: str = "") -> None:
        self.delay = delay
        self.log = log
        self.stop = threading.Event()
        self.scale = 1.0
        self.speed, self.speed_why = 1.0, "normal"  # the Runner's per job (speed_factor)
        self.accel: float | None = None  # hard mode's ramp (arm_accel); the sim arm ignores it
        self.fail_place = fail_place

    def _wait(self) -> bool:
        """True when halted during the job."""
        return self.stop.wait(self.delay)

    def place(self, cell: int, square: int | None = 0) -> ArmResult:
        src = "the cube in the gripper" if square is None else f"Square {square + 1}"
        self.log(f"[sim arm] place on cell {cell} from {src}")
        if self._wait():
            return ArmResult("place", False, "halted", cell=cell, holding=True)
        if why := self.fail_place:
            self.fail_place = ""
            self.log(f"[sim arm] place failed: {why}")
            return ArmResult("place", False, why, cell=cell, holding=True)
        return ArmResult("place", True, cell=cell)

    def gesture(self, name: str) -> ArmResult:
        self.log(f"[sim arm] gesture {name}")
        if self._wait():
            return ArmResult("gesture", False, "halted")
        return ArmResult("gesture", True)

    def clear(self, cell: int, square: int, park: bool = False) -> ArmResult:
        src = "the cube in the gripper" if cell == STOW_CELL else f"cell {cell}"
        self.log(f"[sim arm] clear {src} to Square {square + 1}{', waits on it' if park else ''}")
        if self._wait():
            return ArmResult("clear", False, "halted", cell=cell, square=square, holding=True)
        return ArmResult("clear", True, cell=cell, square=square, parked=park)

    def knock_off(self, cell: int) -> ArmResult:
        """The world's cell goes empty (Runner.step) when it succeeds."""
        self.log(f"[sim arm] knock my cube off cell {cell}")
        if self._wait():
            return ArmResult("knock", False, "halted", cell=cell)
        return ArmResult("knock", True, cell=cell)

    def point(self, cell: int) -> ArmResult:
        self.log(f"[sim arm] point at cell {cell}")
        if self._wait():
            return ArmResult("point", False, "halted", cell=cell)
        return ArmResult("point", True, cell=cell)

    def retreat(self) -> ArmResult:
        self.log("[sim arm] retreat home")
        return ArmResult("retreat", True)

    def halt(self) -> None:
        self.stop.set()


class UrArm:
    """The UR3e through place.py and gesture.py, as play.py drives it."""

    def __init__(
        self, s: dict, log: Callable[[str], None] = print, staging_squares: int = 1
    ) -> None:
        for k in ("table", "cell0", "cell2", "cell6"):
            if k not in s:
                raise SystemExit(f"{k} not touched off: place.py teach {k}")
        errs = plan.board_shape_errors(
            P.xyz(s["cell0"]), P.xyz(s["cell2"]), P.xyz(s["cell6"]), board_frame.PITCH
        )
        if errs:
            raise SystemExit("board touch-offs do not form the board: " + "; ".join(errs))
        self.t_pendant_board = board_frame.from_touchoffs(s["cell0"], s["cell2"], s["cell6"])
        # lab.json as loaded, never changed: a followed board (follow_board)
        # only carries a copy of its touch-offs along.
        self.s_lab = s
        self.t_pendant_board_lab = self.t_pendant_board
        self.env = P.envelope(s)
        self.heights = placement_heights(s)
        asked = plan.lab_heights(s).release
        if self.heights.release != asked:
            log(f"release held at {MAX_PRESS_IN_M * 1000:.1f} mm into the paper: lab.json release_m "
                f"{asked * 1000:+.1f} mm would press deeper (MAX_PRESS_IN_M)")
        self.table_z = float(s["table"][2])
        # Cell heights as place.py plans them (lab.json cell_z, else the mean);
        # a bad cell_z or staging_z refuses here, before any motion.
        self.cell_z = [c[2] for c in P.cells(s)]
        self.staging_squares = staging_squares
        missing = unprobed_squares(s, staging_squares)
        if missing:
            raise SystemExit(
                f"--staging-squares {staging_squares}: Square {', '.join(map(str, missing))} "
                "has no probed height (lab.json staging_z); a guessed one can press the "
                "cube into the board. Probe them (place.py probe staging_zN) or use fewer."
            )
        for i in range(staging_squares):
            P.staging_spot(s, i)  # a bad staging_z refuses here, before any motion
        self.s = s
        self.scale = 1.0  # set by the Runner per job from the guard (0 holds)
        # Placements and clears only, set by the Runner per job: speed_factor
        # of the difficulty (speed_why), times scale, handed to run_move.
        self.speed, self.speed_why = 1.0, "normal"
        self.accel: float | None = None  # hard mode's ramp for placements and clears (arm_accel)
        self.log = log
        self.stop = threading.Event()
        self.holding = False
        # Where a chained clear left the arm, at its release on the square
        # (None: home or wherever a failure left it; Reset arm's retreat goes
        # straight up and home from there).
        self.parked: plan.Joints | None = None
        self.step = ""  # the label of the move running now ("" between jobs): the hand guard's view
        self.clock: Callable[[], float] = time.monotonic  # step timing (the speed decision)

    def _timed(self, times: list[tuple[str, float]], label: str, t0: float) -> None:
        times.append((label, self.clock() - t0))

    def _log_timing(self, job: str, t0: float, times: list[tuple[str, float]]) -> None:
        """One line per job: the total and each step (ready, every move and grip)."""
        steps = "".join(f"{'; ' if i == 0 else ', '}{label} {dt:.2f} s" for i, (label, dt) in enumerate(times))
        self.log(f"arm timing: {job}: total {self.clock() - t0:.2f} s{steps}")

    def _speed_note(self) -> str:
        ramp = "" if self.accel is None else f", ramp {self.accel:g} rad/s^2"
        return f"speed {self.scale * self.speed * P.speed_scale():.2f} ({self.speed_why}{ramp})"

    def board_yaw(self) -> float:
        return math.degrees(rigid.yaw_of(self.t_pendant_board))

    def follow_board(self, total: board_frame.Shift) -> str:
        """The board followed by the camera (vision_state.BoardFollow): the
        cell and staging targets become lab.json's carried along `total`, the
        board's shift from its start-up pose in its own frame. That is a delta
        of two camera poses, inv(t_cam_board_start) @ t_cam_board_now, so the
        hand-eye calibration cancels; board_frame.moved applies it to the
        touched-off pose (flat: X/Y and the turn about the board normal). Z
        (the touch-off heights, cell_z, staging_z) is unchanged. The runner
        calls it only with the arm idle at home, never during a job. Returns
        "" when done, else why not (the targets stay as they were)."""
        at = self.board_at(total)
        if at.s is None:
            return at.why
        self.t_pendant_board = board_frame.from_touchoffs(at.s["cell0"], at.s["cell2"], at.s["cell6"])
        self.s = at.s
        return ""

    def board_at(self, total: board_frame.Shift) -> BoardAt:
        """lab.json's targets carried along `total` (follow_board's checks:
        the caps, the board shape, every target in reach) without taking
        them: the moved calibration, or why not (and which target, when a
        target left the arm's reach)."""
        yaw = rigid.yaw_error_deg(total.dyaw)
        if total.distance > BOARD_FOLLOW_MAX_M + 1e-9:
            return BoardAt(None, f"{total.distance * 1000:.0f} mm from lab.json (limit {BOARD_FOLLOW_MAX_M * 1000:.0f} mm)")
        if yaw > BOARD_FOLLOW_MAX_YAW_DEG + 1e-9:
            return BoardAt(None, f"turned {yaw:.1f} deg from lab.json (limit {BOARD_FOLLOW_MAX_YAW_DEG:.1f} deg)")
        lab = self.s_lab
        carry = rigid.mul(
            board_frame.moved(self.t_pendant_board_lab, total), rigid.inv(self.t_pendant_board_lab)
        )
        s = dict(lab)
        for k in ("cell0", "cell2", "cell6"):
            p = [float(v) for v in lab[k]]
            x, y, _ = rigid.apply(carry, (p[0], p[1], p[2]))
            s[k] = [x, y, p[2], *p[3:]]  # the touched height as it was
        try:
            P.cells(s)  # the board shape and cell_z, as at start
            for i in range(self.staging_squares):
                P.staging_spot(s, i)
        except SystemExit as e:
            return BoardAt(None, str(e))
        target, why = self.reach_why(s)
        if why:
            return BoardAt(None, why, target)
        return BoardAt(s, "")

    def reach_why(self, s: dict) -> tuple[str, str]:
        """The first target out of reach and why, ("", "") if the board
        described by `s` can be played:
        every cell at the carry height and the release height, and every
        staging square in use at the carry and grasp heights, must solve
        vertical, inside the envelope (reach 0.18-0.45 m, floor, wall), with
        the fingers square to the board. Inverse kinematics only (~ms each):
        the full plans are checked again before each motion."""
        env, h = self.env, self.heights
        yaw = math.degrees(rigid.yaw_of(board_frame.from_touchoffs(s["cell0"], s["cell2"], s["cell6"])))
        spots = [(f"cell {i}", c, (c[2] + h.hover, plan.release_z(c[2], h))) for i, c in enumerate(P.cells(s))]
        for i in range(self.staging_squares):
            sp = P.staging_spot(s, i)
            spots.append((f"Square {i + 1}", sp, (sp[2] + h.hover, sp[2] + h.grasp)))
        for name, (x, y, _), zs in spots:
            try:
                w3 = plan.square_wrist3((x, y, zs[0]), env, yaw)  # once per spot: the costly part
                # As a plan goes: the carry height from home (or the seed), the
                # contact height from there. A lone seed made the numeric IK miss
                # an isolated contact point (a 2 mm or 20 mm shift refused).
                q = plan.solve((x, y, zs[0]), HOME, env, w3)
                for z in zs[1:]:
                    plan.solve((x, y, z), q, env, w3)
            except plan.PlanError as e:
                return name, f"{name} would be out of the arm's reach there ({e})"
        return "", ""

    def board_offset(self) -> tuple[float, float, float]:
        """How far the board targets lie from lab.json's: the board centre's
        (dx, dy) in m and the turn in deg, robot (pendant) frame."""
        now, lab = self.t_pendant_board, self.t_pendant_board_lab
        dyaw = math.degrees(rigid.wrap_yaw(rigid.yaw_of(now) - rigid.yaw_of(lab)))
        return (now[0][3] - lab[0][3], now[1][3] - lab[1][3], dyaw)

    def cell_xyz(self, cell: int) -> plan.XYZ:
        x, y, _ = board_frame.cells(self.t_pendant_board)[cell]
        return (x, y, self.cell_z[cell])

    def staging_spot(self, square: int = 0) -> plan.XYZ:
        """A staging square (0 = Square 1) at its printed position and probed
        height (place.py staging_spot: the same layout for self-test and check)."""
        return P.staging_spot(self.s, square)

    def _ready(self, need_home: bool) -> tuple[str, plan.Joints]:
        """Safety, Remote and the joints in one call (place.ready): why not
        ("" when ready) and where the arm is, the first move's start."""
        ok, why, q = P.ready()
        if not ok:
            return why, q
        if need_home and max(abs(a - b) for a, b in zip(q, HOME, strict=True)) > HOME_TOL_DEG:
            return "the arm is not at home", q
        return "", q

    def plan_place(self, cell: int, square: int | None = 0) -> list[plan.Step]:
        target = self.cell_xyz(cell)
        if self.holding:
            return plan.carry_to(HOME, target, self.env, self.heights, square_to=self.board_yaw())
        return plan.pick_and_place(
            HOME, self.staging_spot(square or 0), target, self.env, self.heights,
            square_to=self.board_yaw(),
        )  # fmt: skip

    def open_pos(self, label: str) -> int:
        """As place.py, but with several staging squares in use the pick opens
        only to STAGING_MULTI_OPEN_POS: full open would hit the neighbour cube."""
        if label == "open" and self.staging_squares > 1:
            return P.STAGING_MULTI_OPEN_POS
        return P.open_pos(label)

    def place(self, cell: int, square: int | None = 0) -> ArmResult:
        """Square None: the cube already in the gripper (refused without one)."""
        t0, times = self.clock(), []
        try:
            return self._place(cell, square, times)
        finally:
            self._log_timing(f"place on cell {cell}", t0, times)

    def _place(self, cell: int, square: int | None, times: list[tuple[str, float]]) -> ArmResult:
        t = self.clock()
        why, q = self._ready(need_home=True)
        self._timed(times, "ready", t)
        if why:
            return ArmResult("place", False, why, cell)
        if not self.holding:
            if square is None:
                return ArmResult("place", False, "no cube to pick and none in the gripper", cell)
            if not 0 <= square < self.staging_squares:
                return ArmResult("place", False, f"staging square {square + 1} not in use", cell)
        try:
            steps = self.plan_place(cell, square)
        except plan.PlanError as e:
            return ArmResult("place", False, f"no plan: {e}", cell)
        src = "" if self.holding else f" from Square {(square or 0) + 1}"
        self.log(f"arm: place on cell {cell}{src}, {len(steps)} steps, {self._speed_note()}")
        return self._run("place", cell, steps, q, times)

    def _run(
        self, what: str, cell: int, steps: list[plan.Step], q: plan.Joints,
        times: list[tuple[str, float]], square: int | None = None, miss_open: int = P.OPEN_POS,
    ) -> ArmResult:
        """A plan's steps from `q` (ready's joints): each move from the previous
        arrival, each grip refused on the NUC while halted. `miss_open`: how
        far the fingers open after a grasp that found nothing."""
        released = False
        self.step = ""
        for st in steps:
            if isinstance(st, plan.Grip):
                if self.stop.is_set():
                    self.log(f"arm: halted before {st.label}")
                    return ArmResult(what, False, "halted", cell, self.holding, released, square)
                # As place.py and play.py: full open at the square, the release
                # on the board only to RELEASE_POS (152) so the fingers miss the
                # neighbouring cubes (c6e80d7), OPEN_POS otherwise. The NUC
                # refuses while any halt is set ({"halted": true}).
                t = self.clock()
                g = P.gripper("close" if st.close else "open", self.open_pos(st.label))
                self._timed(times, st.label, t)
                if g.get("halted"):
                    self.log(f"arm: halted before {st.label}, the gripper did not move")
                    return ArmResult(what, False, "halted", cell, self.holding, released, square)
                held = g.get("OBJ") in (1, 2) and int(g.get("POS") or 0) >= P.MIN_HELD_POS
                if st.close and not held:
                    self.log(f"arm: the fingers closed on nothing (POS {g.get('POS')})")
                    P.gripper("open", miss_open)
                    self.holding = False
                    back = self.retreat()
                    return ArmResult(what, False, "the grasp found no cube" + (
                        "" if back.ok else f"; {back.why}"), cell, square=square, skip=back.ok)
                self.holding = bool(st.close and held)
                released = released or st.label == "release"
                continue
            t = self.clock()
            self.step = st.label  # the mid-move hand guard watches where the arm is now (Runner._intrusion)
            try:
                # From the previous arrival, checked on the NUC (0.5 deg, else refused).
                q = P.run_move(st, self.env, self.scale * self.speed, start=q, accel=self.accel)
            except P.Halted as e:
                self.log(f"arm: halted during {st.label}{str(e).removeprefix(st.label + ': halted')}")
                return ArmResult(what, False, "halted", cell, self.holding, released, square, unconfirmed=e.unconfirmed)
            except SystemExit as e:
                return ArmResult(what, False, self._why_failed(str(e)), cell, self.holding, released, square)
            finally:
                self._timed(times, st.label, t)
        return ArmResult(what, True, cell=cell, square=square)

    def _why_failed(self, why: str) -> str:
        """A move that failed: one question to the robot, so a protective stop
        is named (the move only reports that it did not arrive or was refused)."""
        try:
            ok, status = P.robot_ok(timeout=FAILURE_ASK_S)
        except (Exception, SystemExit) as e:
            self.log(f"arm: could not ask the robot after the failure ({e!r})")
            return why
        if not ok and "PROTECTIVE_STOP" in status:
            self.log(f"arm: the robot is in a protective stop after: {why}")
            return f"{PROTECTIVE_WHY}: unlock it on the pendant, then Reset arm ({why})"
        return why

    def plan_clear(
        self, cell: int, square: int, park: bool = False, start: plan.Joints | None = None
    ) -> list[plan.Step]:
        """place.py clear_plan (its squares are 1-based), from where the arm
        waits (parked) or home, ending at the release on the square with `park`; a cube
        already in the gripper goes straight onto the square, released as
        clear_plan does (release_m clamped at >= 0 off the board)."""
        if self.holding:
            hs = replace(self.heights, release=max(self.heights.release, 0.0))
            return plan.carry_to(HOME, self.staging_spot(square), self.env, hs, square_to=self.board_yaw())
        return P.clear_plan(self.s, cell, square + 1, start=start, park=park)

    def clear(self, cell: int, square: int, park: bool = False) -> ArmResult:
        """Roberto's cube from board `cell` back onto staging `square` (0-based).
        `park`: wait at the release on the square for the next clear (ArmResult.parked)."""
        t0, times = self.clock(), []
        try:
            return self._clear(cell, square, times, park)
        finally:
            src = "the cube in the gripper" if cell == STOW_CELL else f"cell {cell}"
            self._log_timing(f"clear {src} to Square {square + 1}", t0, times)

    def _clear(self, cell: int, square: int, times: list[tuple[str, float]], park: bool = False) -> ArmResult:
        parked, self.parked = self.parked, None  # set again only by a clear that parks
        if parked is not None and (self.holding or cell == STOW_CELL):
            return ArmResult("clear", False, "the arm waits on a square, not at home", cell, self.holding, square=square)
        # The one place that decides: a held cube goes from home as carry_to plans it.
        park = park and not self.holding and cell != STOW_CELL
        if not 0 <= square < self.staging_squares:
            return ArmResult(
                "clear", False, f"staging square {square + 1} not in use", cell, square=square, skip=parked is None
            )
        if cell == STOW_CELL and not self.holding:
            return ArmResult("clear", False, "no cube in the gripper to put away", cell, square=square, skip=True)
        t = self.clock()
        try:
            steps = self.plan_clear(cell, square, park, start=parked)
        except (plan.PlanError, SystemExit) as e:  # clear_plan refuses with SystemExit
            # Parked: not a skip (the arm is not home): a fault, Reset arm goes home.
            return ArmResult("clear", False, f"no plan: {e}", cell, self.holding, square=square, skip=parked is None)
        self._timed(times, "plan", t)
        if parked is None:
            t = self.clock()
            why, q = self._ready(need_home=True)
            self._timed(times, "ready", t)
            if why:
                return ArmResult("clear", False, why, cell, self.holding, square=square)
        else:
            # Chained: no ready call. The first move's own start check on the
            # NUC (safety NORMAL, Remote, every joint within START_TOL_DEG of
            # the release pose, the halt flag) refuses it, as ready would.
            q = parked
        src = "the cube in the gripper" if self.holding else f"cell {cell}"
        frm = " straight on from the last square" if parked is not None else ""
        to = ", then waits on it, fingers open" if park else ""
        self.log(f"arm: clear {src}{frm} to Square {square + 1}{to}, {len(steps)} steps, {self._speed_note()}")
        # A grasp that found nothing opens only to RELEASE_POS: neighbours are 60 mm away.
        r = self._run("clear", cell, steps, q, times, square, miss_open=P.RELEASE_POS)
        if r.ok and park:
            moves = [st for st in steps if isinstance(st, plan.Move)]
            if not (isinstance(steps[-1], plan.Grip) and steps[-1].label == "release" and moves):
                # never: clear_plan(park=True) ends with the release
                return ArmResult("clear", False, "the clear did not end at the release", cell, square=square)
            self.parked = moves[-1].waypoints[-1]  # the release pose on the square
            return replace(r, parked=True)
        return r

    def knock_off(self, cell: int) -> ArmResult:
        """The knock-off ragequit: Roberto's own cube on `cell`
        (outer column) pushed off the sheet, place.knock_plan from home.
        Refused (skip: nothing moved) with a cube in the gripper, the arm on a
        square or a plan that refuses; the caller then plays the plain ragequit."""
        t0, times = self.clock(), []
        try:
            return self._knock(cell, times)
        finally:
            self._log_timing(f"knock cell {cell}", t0, times)

    def _knock(self, cell: int, times: list[tuple[str, float]]) -> ArmResult:
        if self.holding:
            return ArmResult("knock", False, "a cube in my gripper", cell, True, skip=True)
        if self.parked is not None:
            return ArmResult("knock", False, "the arm waits on a square, not at home", cell, skip=True)
        t = self.clock()
        try:
            steps = P.knock_plan(self.s, cell)
        except (plan.PlanError, SystemExit) as e:
            return ArmResult("knock", False, f"no plan: {e}", cell, skip=True)
        self._timed(times, "plan", t)
        t = self.clock()
        why, q = self._ready(need_home=True)
        self._timed(times, "ready", t)
        if why:
            return ArmResult("knock", False, why, cell)
        # Closed fingers push (one call, nothing moves when already closed);
        # refused on the NUC while halted. A cube found between them refuses.
        t = self.clock()
        g = P.gripper("close")
        self._timed(times, P.KNOCK_CLOSE_LABEL, t)
        if g.get("halted"):
            self.log("arm: halted before the knock, the gripper did not move")
            return ArmResult("knock", False, "halted", cell)
        if g.get("OBJ") in (1, 2) and int(g.get("POS") or 0) >= P.MIN_HELD_POS:
            self.holding = True
            return ArmResult("knock", False, "a cube in my gripper", cell, True, skip=True)
        moves: list[plan.Step] = [st for st in steps if isinstance(st, plan.Move)]
        self.log(f"arm: knock my cube off cell {cell}, {len(moves)} moves, {self._speed_note()}")
        return self._run("knock", cell, moves, q, times)

    def gesture(self, name: str) -> ArmResult:
        """One ssh call (gesture.play guard=True: the NUC checks readiness
        itself), so the arm starts ~1 s after the line that goes with it."""
        import gesture as GS  # noqa: N812

        t0 = self.clock()
        try:
            GS.play(name, self.scale, guard=True)
        except P.Halted as e:
            self.log(f"arm: {e}")
            return ArmResult("gesture", False, "halted", unconfirmed=e.unconfirmed)
        except SystemExit as e:
            return ArmResult("gesture", False, self._why_failed(str(e)))
        finally:
            self._log_timing(f"gesture {name}", t0, [])
        return ArmResult("gesture", True)

    def plan_point(self, cell: int) -> list[plan.Move]:
        """Home, across to POINT_HIGH over `cell`, down to POINT_Z above it, up,
        home: travel and place.line as carry_to (home is not a vertical pose)."""
        env = self.env
        if plan.Heights().hover >= POINT_Z:
            raise plan.PlanError(f"POINT_Z {POINT_Z} m is not above the hover height")
        x, y, z = self.cell_xyz(cell)
        high, low = (x, y, z + POINT_HIGH), (x, y, z + POINT_Z)
        w = plan.square_wrist3(high, env, self.board_yaw())
        q_high = plan.solve(high, plan.SEED, env, w)
        down = plan.line(high, low, q_high, env, w)
        up = plan.line(low, high, down[-1], env, w)
        return [
            plan.Move("across", plan.travel(HOME, q_high, env).waypoints),
            plan.Move("down", down),
            plan.Move("up", up),
            plan.Move("home", plan.travel(up[-1], HOME, env).waypoints),
        ]

    def point(self, cell: int) -> ArmResult:
        """--point-gestures: from home, gripper empty, at half the base scale;
        each move from the last arrival, held POINT_HOLD_S at the bottom."""
        try:
            return self._point(cell)
        except SystemExit as e:  # an unanswered ssh call: a failed job, never a dead worker
            return ArmResult("point", False, self._why_failed(str(e)), cell)

    def _point(self, cell: int) -> ArmResult:
        if self.holding:
            return ArmResult("point", False, "a cube in my gripper", cell)
        why, q = self._ready(need_home=True)
        if why:
            return ArmResult("point", False, why, cell)
        import gesture as GS  # noqa: N812

        try:
            why = GS.gripper_why()
        except SystemExit as e:
            why = f"gripper state unknown: {e}"
        if why:
            return ArmResult("point", False, why, cell)
        try:
            moves = self.plan_point(cell)
        except plan.PlanError as e:
            return ArmResult("point", False, f"no plan: {e}", cell)
        self.log(f"arm: point at cell {cell}, speed {self.scale * POINT_SPEED * P.speed_scale():.2f}")
        for m in moves:
            if m.label == "up" and self.stop.wait(POINT_HOLD_S):
                return ArmResult("point", False, "halted", cell)
            try:
                q = P.run_move(m, self.env, self.scale * POINT_SPEED, start=q)
            except P.Halted as e:
                self.log(f"arm: halted during {m.label}")
                return ArmResult("point", False, "halted", cell, unconfirmed=e.unconfirmed)
            except SystemExit as e:
                return ArmResult("point", False, self._why_failed(str(e)), cell)
        return ArmResult("point", True, cell=cell)

    def retreat(self) -> ArmResult:
        self.parked = None  # from wherever it is, home
        why, q = self._ready(need_home=False)
        if why:
            return ArmResult("retreat", False, why, holding=self.holding)
        clear = self.cell_xyz(4)[2] + plan.Heights().hover
        try:
            moves = plan.retreat(q, HOME, self.env, clear)
        except plan.PlanError as e:
            return ArmResult("retreat", False, f"no way home: {e}", holding=self.holding)
        for m in moves:
            try:
                q = P.run_move(m, self.env, 1.0, start=q)
            except P.Halted as e:
                self.log(f"arm: {e}")
                return ArmResult("retreat", False, "halted", holding=self.holding, unconfirmed=e.unconfirmed)
            except SystemExit as e:
                return ArmResult("retreat", False, str(e), holding=self.holding)
        return ArmResult("retreat", True, holding=self.holding)

    def halt(self) -> None:
        self.stop.set()
        P.halt(owner="roberto")
