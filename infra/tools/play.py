#!/usr/bin/env python3
"""LEGACY terminal game, kept as a reference: the canonical demo entry point
is infra/game/roberto_runner.py (web UI on http://127.0.0.1:8000). Keep fixes
to placement and gripping in sync with it; new features go there, not here.
What this file still has and the runner does not: the camera safety monitor
(board-area intrusion; core/safety.py) and the social camera's presence.

Play on the physical board: both cameras, the safety monitor, the game loop
and the arm, from the Mac over the NUC. No ROS.

    play.py --execute --estop-confirmed [--turns N] [--no-macro] [--quiet]

Needs, in ~/.hri/lab.json (place.py): the table and cells 0, 2 and 6 touched
off, and the board not moved since. Needs ~/.hri/board_ref.png (lab_smoke.py
step a: empty board, staging rows clear); ~/.hri/macro.json (camera index) gives
the social camera, which only reports presence, unless --no-macro. Type what the person says (new game, centre, stop,
continue, ...) on stdin; the robot speaks with macOS `say`.

The decisions are in core/loop.py and core/safety.py. This file only measures,
moves and speaks, and scripts/sim_game.py runs it against the fake arm and
rendered cameras.
"""

from __future__ import annotations

import argparse
import math
import os
import queue
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field, replace
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (ROOT, ROOT / "ros2_ws/src/hri_tictactoe", Path(__file__).resolve().parent):
    sys.path.insert(0, str(p))

import gesture as G  # noqa: E402, N812
import place as P  # noqa: E402, N812
from hri_tictactoe import board_find, cell_read  # noqa: E402
from hri_tictactoe import piece_markers as pm  # noqa: E402
from hri_tictactoe.board_find import BoardConfig, find_board, markers_agree  # noqa: E402
from hri_tictactoe.token_shape import TokenModel  # noqa: E402

from core import board_frame, loop, occlusion, rigid, safety, ur3e  # noqa: E402
from core import place as plan  # noqa: E402
from core.reconcile import Reading, fill_marks  # noqa: E402

HRI = Path.home() / ".hri"
BOARD_REF = HRI / "board_ref.png"
TOKEN_MODEL = HRI / "tokens.npz"
HOME = ur3e.HOME_DEG
HOME_TOL_DEG = 3.0
# In play, a cube on a corner cell can hide the inner corner of the card next
# to it (200 mm card spacing), so two cards must do.
# Eight corners 200 mm apart still fix the pose; the reprojection check stays.
# Made when asked: the marker size comes from HRI_BOARD, checked in main().


def play_board() -> BoardConfig:
    return BoardConfig(min_markers=2)


# During a motion only a clear slide halts: a few mm of pose noise from cards
# half hidden by the arm must not abort a reach (reconcile.board_moved has
# the same reasoning). Idle, the tighter default re-anchors small slides.
MOVING_SHIFT = board_frame.ShiftLimits(jitter_m=0.012, jitter_rad=math.radians(4.0))
STILL_FRAMES_MAX = 15  # frames waited for the board area to stand still
STILL_SHARE = 0.002  # changed share between two frames that still counts as still
# Off-cell change against the empty reference above which no motion starts
# (a hand still in view). HRI_STRAY_LIMIT overrides it for a lab whose light
# differs from board_ref.png; the log says the share when it blocks.
# At rest the board shift is the median of the last SHIFT_MEDIAN full fixes:
# from two or three cards on the low camera a single pose wanders past the
# 4 mm jitter limit, and every wander re-anchored (and moved the cell targets)
# once a tick while the robot waited (lab, 2026-11-18 14:10).
SHIFT_MEDIAN = 5
# The board is taped down and lab.json's touch-offs are the targets: the
# camera never re-anchors or moves them (low-camera ArUco jitter read as a
# slide moved the cells mid-game, lab 2026-11-18). A lost board still halts.
# Staging: square 1 only (the lab has one cube square).
STAGING_SQUARES = 1
# After a place, wait this long for a settled frame before reading the cell.
SETTLE_S = 0.3
SHIFT_MEDIAN_MIN = 3  # fixes needed before a slide is called at rest
STRAY_LIMIT = float(os.environ.get("HRI_STRAY_LIMIT", cell_read.STRAY_LIMIT))
# Workspace guard: camera intrusion (stray share, a hand over the board, the
# motion baseline) waits and halts the game. Off (default) for a demo with a
# person at the E-stop: lab light and shadows stalled the game (2026-11-18). A
# hand over cells is still not read as a move, and stale cameras and the
# arm's own stops stay.
HRI_GUARD = os.environ.get("HRI_GUARD", "0") == "1"
# The arm mask covers every pose between the joints of the last tick and now,
# and LEAD of that step beyond: the frame and the joint packet are each ~0.1 s
# old and the ticks 0.2 s apart, so at gesture speed (wrist 324 deg/s) the
# gripper in the image was 100+ mm off a mask drawn at one pose (lab, 2026-11-18).
SWEEP_STEPS = 4
LEAD = 0.5


def guarded(obs: safety.Observation) -> safety.Observation:
    """The observation the monitor sees: intrusion dropped with the guard off."""
    if HRI_GUARD or not obs.intrusion:
        return obs
    return replace(obs, intrusion=False)


def guard_line() -> str:
    if HRI_GUARD:
        return "workspace guard ON (HRI_GUARD=1): intrusion waits and halts"
    return "workspace guard OFF: keep a person at the E-stop (HRI_GUARD=1 turns it on)"


def median_shift(shifts: list[board_frame.Shift]) -> board_frame.Shift:
    """Each component's median: one wandering pose does not make a slide."""
    return board_frame.Shift(
        *(
            float(np.median([getattr(s, f) for s in shifts]))
            for f in ("dx", "dy", "dyaw", "tilt")
        )
    )


def swept(
    prev: tuple[float, ...], now: tuple[float, ...], steps: int = SWEEP_STEPS
) -> list[tuple[float, ...]]:
    """Joint poses from `prev` to `now` and LEAD of the step past it."""
    out = [
        tuple(a + (b - a) * k / steps for a, b in zip(prev, now, strict=True))
        for k in range(steps + 1)
    ]
    out.append(tuple(b + (b - a) * LEAD for a, b in zip(prev, now, strict=True)))
    return out


Grab = Callable[[], "np.ndarray | None"]


def np_mat(t: rigid.Mat) -> np.ndarray:
    return np.array(t, float)


def lst(t: np.ndarray) -> rigid.Mat:
    return [[float(v) for v in row] for row in t]


# eyes


@dataclass
class Anchor:
    """The board pose from the touch-offs and the camera's view of it then."""

    t_pendant_board: rigid.Mat
    t_cam_board: rigid.Mat
    t_staging: rigid.Mat  # board pose when the staging spots were laid out

    @property
    def t_pendant_cam(self) -> rigid.Mat:
        return board_frame.register_camera(self.t_pendant_board, self.t_cam_board)


@dataclass
class Look:
    seen: loop.Seen | None
    obs: safety.Observation
    # Pendant frame, tip on the table. None: not read (no frame, no board pose,
    # or the arm is out), which says nothing about the cubes.
    staging: list[plan.XYZ | None] | None
    # Per staging spot: the marked cube's turn against the board (deg, folded
    # to +-45), or None (unmarked, or no cube): pick squared to the board.
    staging_turn: list[float | None] | None = None


@dataclass
class MicroEye:
    """The board camera: board shift, cells, staging cubes and, while the arm
    moves, anything else that enters the board area."""

    grab: Grab
    k: np.ndarray
    dist: np.ndarray
    reader: cell_read.CellReader
    anchor: Anchor
    tool_length: float
    table_z: float
    clock: Callable[[], float] = time.monotonic
    last_fix: np.ndarray | None = None
    prev_fix: np.ndarray | None = None
    _before: np.ndarray | None = None
    _spots: list[tuple[float, float]] = field(default_factory=list)
    _before_q: tuple[float, ...] = HOME
    _last_q: tuple[float, ...] | None = None  # joints at the last moving look
    _h_before: np.ndarray | None = None
    _t_before: np.ndarray | None = None
    _last_kind: str = board_frame.ShiftKind.STILL
    _stray: bool = False  # last idle look found the off-cell area changed
    _shifts: list[board_frame.Shift] = field(default_factory=list)
    log: Callable[[str], None] = print

    def begin_motion(
        self, spots_board: list[tuple[float, float]], q: tuple[float, ...] = HOME
    ) -> None:
        """Remember the board area before a motion, with the arm at `q`, to see
        what else changes in it while the arm moves."""
        self._before_q = q
        self._last_q = q
        if not HRI_GUARD:
            # No baseline, so no intrusion check while moving and no wait for
            # the board area to stand still before the motion.
            self._before = None
            self._spots = spots_board
            return
        frame = self.grab()
        if frame is None or self.last_fix is None:
            self._before = None
            return
        h = cell_read.homography(self.k, self.dist, self.last_fix, board_frame.CUBE)
        top = cell_read.grey(cell_read.warp(frame, h))
        # Not while something still moves in view: a hand or sleeve leaving after
        # the person's move would be baked into the baseline, and its absence
        # then reads as an intrusion for good (lab, 2026-11-18).
        spots = cell_read.spot_mask(spots_board, t_cam_board=self.last_fix)
        for _ in range(STILL_FRAMES_MAX):
            nxt = self.grab()
            if nxt is None:
                break
            nxt_top = cell_read.grey(cell_read.warp(nxt, h))
            moved, _ = cell_read.intrusion(top, nxt_top, spots, limit=STILL_SHARE)
            top = nxt_top
            if not moved:
                break
        self._before = top
        self._h_before = h
        self._t_before = self.last_fix
        self._spots = spots_board

    def end_motion(self) -> None:
        self._before = None
        self._last_q = None

    def staging_spots(self) -> list[tuple[float, float]]:
        """The staging spots in the current board frame: printed on the sheet
        (board v2), so they move with the board."""
        return list(board_frame.STAGING)[:STAGING_SQUARES]

    def reanchor(self) -> None:
        if self.last_fix is None:
            return
        if len(self._shifts) >= SHIFT_MEDIAN_MIN:
            # To the median pose, not the last one: anchored on a wandering
            # pose, the next frames read as a slide again.
            s = median_shift(self._shifts)
            t_cam = board_frame.moved(self.anchor.t_cam_board, s)
        else:
            s = board_frame.shift(self.anchor.t_cam_board, lst(self.last_fix))
            t_cam = lst(self.last_fix)
        self.anchor = Anchor(
            board_frame.moved(self.anchor.t_pendant_board, s),
            t_cam,
            self.anchor.t_staging,
        )
        self._shifts.clear()
        # The shift was measured against the old anchor. Left as MOVED, frames
        # without a full fix would report it again and re-anchor once more.
        self._last_kind = board_frame.ShiftKind.STILL

    def _segments(self, poses: list[tuple[float, ...]]) -> list:
        to_board = rigid.inv(self.anchor.t_pendant_board)
        return [
            (rigid.apply(to_board, a), rigid.apply(to_board, b), r)
            for pose in poses
            for a, b, r in occlusion.skeleton(pose, self.tool_length)
        ]

    def _arm_exclusion(
        self, poses: list[tuple[float, ...]], t_cam_board: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Top-view masks: the arm (at `poses` and where it started) and the
        spots it picks from and places on; where its shadow may fall now (a
        darkening there is the shadow); where it lay at the start (a
        brightening there is the shadow leaving)."""
        arm = cell_read.arm_mask(t_cam_board, self._segments([*poses, self._before_q]))
        excl = np.maximum(
            arm, cell_read.spot_mask(self._spots, t_cam_board=t_cam_board)
        )
        shade_now = cell_read.shadow_mask(t_cam_board, self._segments(poses))
        shade_then = cell_read.shadow_mask(
            t_cam_board, self._segments([self._before_q])
        )
        return excl, shade_now, shade_then

    def _rebaseline(
        self,
        frame: np.ndarray,
        q: tuple[float, ...],
        t_before: np.ndarray,
        t_now: np.ndarray,
        now_top: np.ndarray,
    ) -> bool:
        """While the arm stands halted: accept the board area as it is now,
        unless a hand may still be in it. True when renewed.

        If the board was slid, the area is compared in its new pose, once it
        has come to rest. Otherwise only a change inside the grid with no hand
        in the cells is accepted: a token put down meanwhile."""
        t_pb = self.anchor.t_pendant_board  # lab.json, never the camera
        t_pc = board_frame.register_camera(t_pb, lst(t_now))
        hidden = frozenset(occlusion.hidden_cells(q, self.tool_length, t_pc, t_pb))
        if self.reader.read(frame, self.k, self.dist, t_now, hidden).hand:
            return False
        slid = board_frame.classify(board_frame.shift(lst(t_before), lst(t_now)))
        if slid != board_frame.ShiftKind.STILL:
            h = cell_read.homography(self.k, self.dist, t_now, board_frame.CUBE)
            self._before = cell_read.grey(cell_read.warp(frame, h))
            self._h_before, self._t_before = h, t_now
            self._before_q = q
            return True
        assert self._before is not None
        excl, shade_now, shade_then = self._arm_exclusion([q], t_before)
        # Directional, as in look(): a hand in the shadow zone darkens it too.
        if cell_read.change_outside_cells(
            self._before, now_top, excl, darker_ok=shade_now, brighter_ok=shade_then
        ):
            return False
        self._before = now_top
        self._before_q = q  # the new baseline shows the arm (and shadow) here
        return True

    def look(
        self,
        q: tuple[float, ...],
        moving: bool,
        mover: str,
        known: list[str],
        halted: bool = False,
    ) -> Look:
        now = self.clock()
        frame = self.grab()
        if frame is None:
            return Look(None, safety.Observation(now, "micro", ok=False), None)
        fix = find_board(frame, self.k, self.dist, play_board())
        t = fix.t_cam_board if fix is not None else self.last_fix
        if t is None:
            return Look(None, safety.Observation(now, "micro", ok=False), None)
        steady = True
        kind = self._last_kind
        if fix is None:
            # Tokens on the corner cells or the arm hide cards: confirm the
            # last pose with the cards still in view, or treat it as moving.
            good, bad = markers_agree(frame, self.k, self.dist, t)
            steady = good >= 1 and bad == 0
            if bad:
                kind = board_frame.ShiftKind.MOVED
        else:
            self.prev_fix, self.last_fix = self.last_fix, fix.t_cam_board
            s = board_frame.shift(self.anchor.t_cam_board, lst(fix.t_cam_board))
            self._shifts = [*self._shifts, s][-SHIFT_MEDIAN:]
            if moving:
                kind = board_frame.classify(s, MOVING_SHIFT)
            elif len(self._shifts) >= SHIFT_MEDIAN_MIN:
                kind = board_frame.classify(median_shift(self._shifts))
            else:
                # Settling after a re-anchor: a slide waits for the median, a
                # lost board (tilted, far off) does not.
                one = board_frame.classify(s)
                lost = one == board_frame.ShiftKind.LOST
                kind = one if lost else board_frame.ShiftKind.STILL
            if self.prev_fix is not None:
                step = board_frame.shift(lst(self.prev_fix), lst(fix.t_cam_board))
                steady = board_frame.classify(step) == board_frame.ShiftKind.STILL
            self._last_kind = kind
        if kind == board_frame.ShiftKind.MOVED:
            # Targets locked to lab.json: no slide, idle or moving.
            kind = self._last_kind = board_frame.ShiftKind.STILL
        if moving:
            intr = False
            before, h_b, t_b = self._before, self._h_before, self._t_before
            if before is not None and h_b is not None and t_b is not None:
                # The board stands still during a motion (a shift halts it), so
                # both views use the same warp and pose jitter cannot show up.
                now_top = cell_read.grey(cell_read.warp(frame, h_b))
                poses = swept(self._last_q or q, q)
                self._last_q = q
                excl, shade_now, shade_then = self._arm_exclusion(poses, t_b)
                intr, share = cell_read.intrusion(
                    before,
                    now_top,
                    excl,
                    darker_ok=shade_now,
                    brighter_ok=shade_then,
                )
                if intr:
                    qs = " ".join(f"{v:.0f}" for v in q)
                    dump_intrusion(
                        before,
                        now_top,
                        excl,
                        share,
                        "q " + qs,
                        np.maximum(shade_now, shade_then),
                    )
                if intr and halted and steady and fix is not None:
                    intr = not self._rebaseline(frame, q, t_b, fix.t_cam_board, now_top)
            obs = safety.Observation(now, "micro", intrusion=intr)
            return Look(loop.Seen(Reading(known, 0.0, True), kind, steady), obs, None)
        t_pb = self.anchor.t_pendant_board  # lab.json, never the camera
        t_pc = board_frame.register_camera(t_pb, lst(t))
        hidden = frozenset(occlusion.hidden_cells(q, self.tool_length, t_pc, t_pb))
        r = self.reader.read(frame, self.k, self.dist, t, hidden, self.staging_spots())
        pieces = pm.detect(frame, self.k, self.dist, np.asarray(t, float))
        # ArUco markers on the pieces (piece_markers): where one is read, the
        # cell is occupied by that mark, whatever the diff or the turn says.
        # Unmarked tokens keep the occupancy diff. Hidden cells stay unread.
        tagged = [
            None if i in hidden else m
            for i, m in enumerate(
                pm.cell_marks(pieces)
            )
        ]
        occupied = pm.merge(list(r.occupied), tagged)
        # Unmarked cubes: the X or O recessed into the top face (dark centre X,
        # bright centre in a dark ring O); unsure stays None, so the turn decides.
        tagged = pm.cell_top_marks(
            frame, self.k, self.dist, np.asarray(t, float), occupied, tagged, hidden
        )
        if self.reader.model is not None:
            marks = [
                (tm or m or "") if o else ""
                for o, m, tm in zip(occupied, r.marks, tagged, strict=True)
            ]
            usable = None not in occupied
        else:
            filled = fill_marks(occupied, known, mover)
            usable = filled is not None
            marks = filled or list(known)
            if filled is not None:
                marks = [tm or m for m, tm in zip(marks, tagged, strict=True)]
        reading = Reading(
            marks, r.confidence if usable else 0.0, r.occluded or not usable
        )
        # Idle: a hand over the board is allowed, but it must stop the arm
        # from starting, and so must one still resting on its token at the
        # edge of the grid: its arm lies outside the cells (r.stray).
        stray = r.stray > STRAY_LIMIT and not r.hidden
        if stray != self._stray:
            self._stray = stray
            self.log(
                f"board area {'not clear' if stray else 'clear again'}: "
                f"{r.stray:.3f} of it off the cells changed (limit {STRAY_LIMIT})"
                + ("" if HRI_GUARD else "; guard off, not waiting")
            )
        obs = safety.Observation(
            now, "micro", intrusion=(r.occluded and not r.hidden) or stray
        )
        staging: list[plan.XYZ | None] = []
        turns: list[float | None] = []
        for xy, spot in zip(r.staging, self.staging_spots(), strict=True):
            tag = pm.at_spot(pieces, spot)
            if tag is not None:
                # The cube's own marker, within 15 mm of the printed square:
                # high contrast, posed on the cube-top plane, so its centre and
                # turn are used; further off, not trusted.
                p = rigid.apply(t_pb, (tag.x, tag.y, 0.0))
                staging.append((p[0], p[1], self.table_z))
                turns.append(tag.square_yaw_deg)
                continue
            turns.append(None)
            if xy is None:
                staging.append(None)
                continue
            # Pick at the printed square, not at the measured outline: the camera
            # only says a cube is there. A measured centre is a few mm off on the
            # low camera, the fingers centre the cube on one axis only, and the
            # rest went into the placement (Lab Mode rule 6; 14:24 the cube on
            # cell 1 nudged the centre cube).
            p = rigid.apply(t_pb, (spot[0], spot[1], 0.0))
            staging.append((p[0], p[1], self.table_z))
        return Look(loop.Seen(reading, kind, steady), obs, staging, turns)


DUMP_EVERY_S = 2.0
_last_dump = -DUMP_EVERY_S


def dump_intrusion(
    before: np.ndarray,
    now: np.ndarray,
    excl: np.ndarray,
    share: float,
    note: str = "",
    shade: np.ndarray | None = None,
) -> None:
    """Before | now | change outside the arm mask (red: masked, dark yellow:
    the shadow zone), to see what halted a motion: ~/.hri/intrusion-<time>.png.
    Only with HRI_DUMP=1 in play.py's own environment (after the `&&`)."""
    global _last_dump
    if os.environ.get("HRI_DUMP") != "1":
        return
    # A held halt fires every tick: one picture every DUMP_EVERY_S is enough
    # (140 near-identical ones at 13:05).
    if time.monotonic() - _last_dump < DUMP_EVERY_S:
        return
    _last_dump = time.monotonic()
    try:
        d = cv2.absdiff(
            cell_read.matched(now, before, (excl == 0) & (before > 0)), before
        )
        d = np.where(d > 30, 255, 0).astype(np.uint8)
        vis = cv2.cvtColor(d, cv2.COLOR_GRAY2BGR)
        if shade is not None:
            vis[(shade > 0) & (d == 0)] = (0, 90, 90)
        vis[excl > 0] = (0, 0, 160)
        row = np.hstack(
            [
                cv2.cvtColor(before, cv2.COLOR_GRAY2BGR),
                cv2.cvtColor(now, cv2.COLOR_GRAY2BGR),
                vis,
            ]
        )
        cv2.putText(
            row,
            f"share {share:.3f} {note}",
            (8, 20),
            cv2.FONT_HERSHEY_SIMPLEX,
            0.6,
            (0, 255, 255),
            2,
        )
        t = time.time()
        stamp = (
            time.strftime("%H%M%S", time.localtime(t)) + f"-{int(t * 1000) % 1000:03d}"
        )
        out = Path.home() / ".hri" / f"intrusion-{stamp}.png"
        if cv2.imwrite(str(out), row):
            print(f"intrusion dump: {out} (share {share:.3f})")
    except Exception as e:
        print(f"intrusion dump failed: {e}")


# arm


@dataclass
class Arm:
    """Carries out the loop's motions with place.py and gesture.py."""

    env: plan.Envelope
    eye: MicroEye
    log: Callable[[str], None] = print
    steps: list[plan.Step] = field(default_factory=list)
    idx: int = 0
    holding: bool = False
    released: bool = False  # the cube of a halted placement is already down
    heights: plan.Heights = field(default_factory=plan.Heights)
    # Set by the Runner when it halts; the gripper steps check it (and the flag
    # on the NUC) because a halt only stops URScript moves.
    stop: threading.Event = field(default_factory=threading.Event)
    spot: plan.XYZ | None = None
    staging: list[plan.XYZ | None] = field(default_factory=list)
    staging_turn: list[float | None] = field(default_factory=list)

    def board_yaw(self) -> float:
        """The board's x axis in the pendant frame, degrees."""
        return math.degrees(rigid.yaw_of(self.eye.anchor.t_pendant_board))

    def cell_xyz(self, cell: int) -> plan.XYZ:
        return board_frame.cells(self.eye.anchor.t_pendant_board)[cell]

    def _at_home(self) -> bool:
        q = P.read_q()
        return max(abs(a - b) for a, b in zip(q, HOME, strict=True)) <= HOME_TOL_DEG

    def _ready(self, need_home: bool) -> str:
        ok, why = P.robot_ok()
        if not ok:
            return why
        if need_home and not self._at_home():
            return "the arm is not at home"
        return ""

    def pick_spot(self, cell: int) -> plan.XYZ | None:
        """The staged cube the next placement on `cell` picks: the first one
        it can reach (a slid board can put a far square out of reach)."""
        try:
            return self.plan_pick(cell)[0]
        except plan.PlanError:
            return None

    def plan_pick(self, cell: int) -> tuple[plan.XYZ, list[plan.Step]]:
        target = self.cell_xyz(cell)
        turns = list(self.staging_turn) + [None] * len(self.staging)
        spots = [(s, turns[j]) for j, s in enumerate(self.staging) if s is not None]
        if not spots:
            raise plan.PlanError("no cube in the staging rows")
        why = ""
        for spot, turn in spots:
            try:
                steps = plan.pick_and_place(
                    HOME,
                    spot,
                    target,
                    self.env,
                    self.heights,
                    square_to=self.board_yaw(),
                    pick_square_to=None if turn is None else self.board_yaw() + turn,
                )
            except plan.PlanError as e:
                why = why or str(e)
                continue
            return spot, steps
        raise plan.PlanError(f"no staged cube in reach: {why}")

    def place(self, cell: int, scale: float) -> loop.Done:
        if why := self._ready(need_home=True):
            return loop.Done("place", False, why, at_home=self._at_home())
        target = self.cell_xyz(cell)
        try:
            if self.holding:
                self.steps = plan.carry_to(
                    HOME, target, self.env, square_to=self.board_yaw()
                )
            else:
                if all(s is None for s in self.staging):
                    return loop.Done("place", False, "no cube in the staging rows")
                spot, self.steps = self.plan_pick(cell)
                self.spot = spot
        except plan.PlanError as e:
            return loop.Done("place", False, f"no plan: {e}")
        self.idx = 0
        self.released = False
        self.log(f"arm: place on cell {cell}, {len(self.steps)} steps")
        return self._run("place", scale)

    def _run(self, what: str, scale: float) -> loop.Done:
        while self.idx < len(self.steps):
            st = self.steps[self.idx]
            if isinstance(st, plan.Grip):
                if self.stop.is_set() or P.halt_pending():
                    # Not past a halt: a release here could drop the cube where
                    # the board was. idx stays, so a resume grips from here.
                    self.log(f"arm: halted before {st.label}")
                    return loop.Done(what, False, "halted", at_home=False)
                # Narrow at the release on the board (P.RELEASE_POS); OPEN_POS
                # before the pick, as before.
                pos = P.RELEASE_POS if st.label == "release" else P.OPEN_POS
                g = P.gripper("close" if st.close else "open", pos)
                # As place.py: OBJ 2 at POS 61 was a finger on a corner (2026-11-18).
                held = (
                    g.get("OBJ") in (1, 2) and int(g.get("POS") or 0) >= P.MIN_HELD_POS
                )
                if st.close and not held:
                    self.log("arm: the fingers closed on nothing")
                    P.gripper("open")
                    return self._give_up(what, "the grasp found no cube")
                self.holding = st.close and held
                self.idx += 1
                continue
            try:
                P.run_move(st, self.env, scale)
            except P.Halted:
                self.log(f"arm: halted during {st.label}")
                return loop.Done(what, False, "halted", at_home=False)
            except SystemExit as e:
                return loop.Done(what, False, str(e), at_home=self._at_home())
            self.idx += 1
        self.steps, self.idx = [], 0
        return loop.Done(what, True)

    def _give_up(self, what: str, why: str) -> loop.Done:
        d = self.retreat(1.0)
        return loop.Done(what, False, why, at_home=d.ok)

    def resume(self, scale: float) -> loop.Done:
        if why := self._ready(need_home=False):
            return loop.Done("place", False, why, at_home=self._at_home())
        if not self.steps:
            return loop.Done("place", True)
        st = self.steps[self.idx]
        if isinstance(st, plan.Move):
            self.steps[self.idx] = plan.remaining(st, P.read_q())
        return self._run("place", scale)

    def retreat(self, scale: float) -> loop.Done:
        if why := self._ready(need_home=False):
            return loop.Done("retreat", False, why, at_home=self._at_home())
        # Kept on the arm, so a retreat that is halted and run again still knows.
        self.released = self.released or any(
            isinstance(st, plan.Grip) and st.label == "release"
            for st in self.steps[: self.idx]
        )
        self.steps, self.idx = [], 0
        clear = self.cell_xyz(4)[2] + plan.Heights().hover
        try:
            moves = plan.retreat(P.read_q(), HOME, self.env, clear)
        except plan.PlanError as e:
            return loop.Done("retreat", False, f"no way home: {e}", at_home=False)
        for m in moves:
            try:
                P.run_move(m, self.env, scale)
            except P.Halted:
                return loop.Done("retreat", False, "halted", at_home=False)
            except SystemExit as e:
                return loop.Done("retreat", False, str(e), at_home=self._at_home())
        released, self.released = self.released, False
        return loop.Done("retreat", True, "released" if released else "")

    def gesture(self, name: str, scale: float) -> loop.Done:
        if why := self._ready(need_home=True):
            return loop.Done("gesture", False, why, at_home=self._at_home())
        try:
            G.play(name, scale)
        except P.Halted:
            return loop.Done("gesture", False, "halted", at_home=False)
        except SystemExit as e:
            return loop.Done("gesture", False, str(e), at_home=self._at_home())
        return loop.Done("gesture", True)


# runner


@dataclass
class Runner:
    game: loop.GameLoop
    eye: MicroEye
    arm: Arm
    monitor: safety.Monitor
    say: Callable[[str], None]
    social: Callable[[], bool] | None = None  # a face in view; never guards
    live_q: Callable[[], tuple[float, ...]] = lambda: HOME
    log: Callable[[str], None] = print
    events: queue.Queue = field(default_factory=queue.Queue)
    worker: threading.Thread | None = None
    halts: int = 0
    _own_halt: bool = False  # the flag on the NUC was set by this runner
    _settle_until: float = 0.0  # no readings fed until a placed cube settles

    def _start(
        self, what: Callable[[], loop.Done], spots: list[tuple[float, float]]
    ) -> None:
        # The loop decided to move, so its own old halt must not block it.
        # Cleared here, before the worker starts, so a Halt that follows always
        # wins. A halt set from outside (place.py halt) is left alone.
        if self._own_halt:
            # If the operator halted too (place.py halt), their flag stays, and
            # the halted Done that follows becomes a hold.
            P.clear_halt(owner="play")
            self._own_halt = False
        self.arm.stop.clear()
        self.eye.begin_motion(spots, self.live_q())

        def run() -> None:
            try:
                d = what()
            # place.py reports "no answer" from the NUC as SystemExit, which
            # would end this thread without a Done and leave the game moving.
            except (Exception, SystemExit) as e:
                d = loop.Done("place", False, f"crashed: {e}", at_home=False)
            self.events.put(d)

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def execute(self, a: loop.Action) -> None:
        if isinstance(a, loop.Say):
            self.log(f"robot: {a.text}")
            self.say(a.text)
        elif isinstance(a, loop.Halt):
            self.halts += 1
            self.log(f"HALT: {a.reason}")
            self._own_halt = True
            self.arm.stop.set()  # before the NUC hears it: gripper steps stop now
            try:
                P.halt(owner="play")
            except P.HaltFailedError as e:
                self.log(f"HALT NOT CONFIRMED: {e}")
                self.say("I could not stop my arm. Use the emergency stop.")
                self.feed(loop.Hold("my halt was not confirmed"))
        elif isinstance(a, loop.Reanchor):
            pass  # never: the targets stay locked to lab.json
        elif isinstance(a, loop.Place):
            board = self.eye.anchor.t_pendant_board
            cx, cy, _ = board_frame.cell_in_board(a.cell)
            spots = [(cx, cy)]
            nxt = None if self.arm.holding else self.arm.pick_spot(a.cell)
            if nxt is not None:
                local = rigid.apply(rigid.inv(board), nxt)
                spots.append((local[0], local[1]))
            self._start(lambda: self.arm.place(a.cell, a.scale), spots)
        elif isinstance(a, loop.Resume):
            self._start(lambda: self.arm.resume(a.scale), self.eye._spots)
        elif isinstance(a, loop.Retreat):
            self._start(lambda: self.arm.retreat(a.scale), self.eye._spots)
        elif isinstance(a, loop.Gesture):
            self.log(f"gesture: {a.name}")
            self._start(lambda: self.arm.gesture(a.name, a.scale), [])

    def feed(self, ev: loop.Event) -> None:
        if isinstance(ev, loop.Heard) and loop.GO.search(ev.text.lower()):
            if self.game.hold:
                P.clear_halt()  # the person lifts any halt, ours or not
                # A halted Done still on its way is then expected, not foreign.
                self._own_halt = True
            if self.game.halted:
                # The person says it is clear: what changed in the board area
                # while the arm stood is accepted as the new normal.
                self.eye.begin_motion(self.eye._spots, self.live_q())
        if isinstance(ev, loop.Done) and ev.why == "halted" and not self._own_halt:
            # Halted from outside this runner (place.py halt): the motion
            # script has already stopped the arm and the operator's flag is in
            # place. Hold until "continue"; no second halt, the flag untouched.
            self.log("halted from outside play.py: holding until 'continue'")
            for a in self.game.handle(
                loop.Hold("someone halted me from outside the game")
            ):
                self.execute(a)
        if isinstance(ev, loop.Done) and ev.why != "halted":
            # Here, not in the worker: look() reads it. A halted arm keeps the
            # board-area check, so nothing resumes while a hand is still there.
            self.eye.end_motion()
            self._settle_until = self.eye.clock() + SETTLE_S
        placed = (
            isinstance(ev, loop.Done)
            and ev.ok
            and ev.what == "place"
            and isinstance(self.game.moving, loop.Place)
        )
        for a in self.game.handle(ev):
            self.execute(a)
        if (
            placed
            and self.game.phase is loop.Phase.VERIFY
            and self.game.target is not None
        ):
            # The placement ran to the end without a halt: the cube is on the
            # cell. Record it, not wait for the low camera to agree.
            self.log(f"arm: placed on cell {self.game.target}, recorded")
            out: list[loop.Action] = []
            self.game._verified(out)
            for a in out:
                self.execute(a)

    def _trust_placed(self, seen: loop.Seen) -> loop.Seen:
        """In VERIFY, a reading that shows the target cell occupied counts as
        the board of record: a neighbour misread on the low camera (or a cube
        nudged a few mm) made it say it could not see a cube that was there."""
        g = self.game
        r = seen.reading
        cell = g.target
        if (
            g.phase is not loop.Phase.VERIFY
            or g.moving is not None
            or cell is None
            or r.occluded
            or not r.board[cell]
        ):
            return seen
        board = list(g.tracker.accepted)
        board[cell] = g.robot
        conf = max(r.confidence, g.tracker.min_confidence)
        return loop.Seen(Reading(board, conf, False, r.pose), seen.board, seen.steady)

    def tick(self) -> None:
        moving = self.game.moving is not None
        q = self.live_q() if moving or self.game.halted else HOME
        mover = (
            self.game.robot if self.game.phase is loop.Phase.VERIFY else self.game.human
        )
        look = self.eye.look(
            q,
            moving or self.game.halted,
            mover,
            list(self.game.tracker.accepted),
            halted=self.game.halted and not moving,
        )
        if not moving and not self.game.halted and look.staging is not None:
            # A dropped frame must not empty the supply: the Place this tick
            # may pump would say the squares are empty with cubes on them.
            self.arm.staging = look.staging
            self.arm.staging_turn = look.staging_turn or []
        self.monitor.observe(guarded(look.obs))
        now = self.eye.clock()
        level, why = self.monitor.level(now)
        present = self.social is not None and self.social()
        self.feed(loop.SafetyLevel(level, why, "social" if present else "away"))
        seen = look.seen
        if seen is not None and now < self._settle_until:
            seen = None  # the cube and the arm's shadow are still settling
        if seen is not None:
            seen = self._trust_placed(seen)
            self.feed(seen)
        while not self.events.empty():
            self.feed(self.events.get())
        self.feed(loop.Tick())


# real kit


def say_mac(text: str) -> None:
    subprocess.Popen(["say", text])


def stdin_reader(events: queue.Queue) -> None:
    def run() -> None:
        for line in sys.stdin:
            if line.strip():
                events.put(loop.Heard(line.strip()))

    threading.Thread(target=run, daemon=True).start()


STREAM = (
    P.RT
    + r"""
last = 0.0
for q in packets():
    if time.time() - last > 0.05:
        last = time.time()
        print(json.dumps(q), flush=True)
"""
)


class JointStream:
    """The arm's joints at 20 Hz from one long-running script on the NUC."""

    def __init__(self) -> None:
        import base64

        self.q: tuple[float, ...] = HOME
        self.packets = 0
        script = STREAM.replace("__ROBOT__", P.ROBOT)
        if P.SIM:
            cmd = [sys.executable, "-u", "-c", script]
        else:
            b64 = base64.b64encode(script.encode()).decode()
            cmd = [
                str(P.TOOLS / "sshnuc"),
                "--stream",
                f"f=$(mktemp /tmp/kai_stream.XXXXXX); echo {b64} | base64 -d > $f; "
                "(sleep 5; rm -f $f) & exec python3 -u $f",
            ]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, text=True)
        threading.Thread(target=self._run, daemon=True).start()

    def _run(self) -> None:
        import json

        assert self.proc.stdout is not None
        for line in self.proc.stdout:
            if line.startswith("["):
                self.q = tuple(math.degrees(v) for v in json.loads(line))
                self.packets += 1

    def __call__(self) -> tuple[float, ...]:
        return self.q

    def wait_first(self, timeout: float = 5.0) -> bool:
        """True once a packet has come: without one the arm mask sits at
        HOME and the moving arm itself halts the game."""
        end = time.monotonic() + timeout
        while self.packets == 0 and time.monotonic() < end:
            time.sleep(0.05)
        return self.packets > 0

    def stop(self) -> None:
        self.proc.terminate()


def anchor_from_lab(s: dict, t_cam_board: np.ndarray) -> Anchor:
    for k in ("table", "cell0", "cell2", "cell6"):
        if k not in s:
            raise SystemExit(f"{k} not touched off: place.py teach {k}")
    errs = plan.board_shape_errors(
        P.xyz(s["cell0"]), P.xyz(s["cell2"]), P.xyz(s["cell6"]), board_frame.PITCH
    )
    if errs:
        raise SystemExit("board touch-offs do not form the board: " + "; ".join(errs))
    t = board_frame.from_touchoffs(s["cell0"], s["cell2"], s["cell6"])
    return Anchor(t, lst(t_cam_board), t)


def game_style(quiet: bool, think: bool) -> loop.Style:
    """No nod after each human move (the nod takes ~2.8 s)."""
    q = not quiet
    return loop.Style(nod=False, think=q and think, taunt=q, rage=q)


def main() -> int:
    board_find.profile_or_exit()  # a bad HRI_BOARD: one line, exit 2
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--estop-confirmed", action="store_true")
    ap.add_argument(
        "--turns", type=int, default=0, help="stop after this many robot moves"
    )
    ap.add_argument("--no-macro", action="store_true", help="without the social camera (no presence)")
    ap.add_argument(
        "--quiet", action="store_true", help="no think, taunt or rage gestures"
    )
    ap.add_argument(
        "--think",
        action="store_true",
        help="also the think gesture before each move (off: a turn is ~5 s shorter)",
    )
    a = ap.parse_args()
    P.preflight(
        argparse.Namespace(execute=a.execute, estop_confirmed=a.estop_confirmed)
    )
    import vision as V  # noqa: N812

    s = P.load()
    frame = V.grab()
    fix = find_board(frame, V.K, V.DIST)
    if fix is None:
        raise SystemExit("board not found: vision.py snap")
    if not BOARD_REF.exists():
        raise SystemExit(f"{BOARD_REF} missing: scripts/lab_smoke.py step a")
    ref = cv2.imread(str(BOARD_REF))
    ref_fix = find_board(ref, V.K, V.DIST)
    if ref_fix is None:
        raise SystemExit(f"{BOARD_REF}: board not found in it; take it again")
    model = TokenModel.load(TOKEN_MODEL) if TOKEN_MODEL.exists() else None
    reader = cell_read.CellReader.from_frame(
        ref, V.K, V.DIST, ref_fix.t_cam_board, model
    )
    from mac.safety_eye import CameraThread

    micro_cam = CameraThread(V.INDEX)
    eye = MicroEye(
        lambda: micro_cam.latest(),
        V.K,
        V.DIST,
        reader,
        anchor_from_lab(s, fix.t_cam_board),
        s["tool_length"],
        s["table"][2],
    )
    arm = Arm(P.envelope(s), eye, heights=P.heights(s))
    social = None
    if not a.no_macro:
        from mac import safety_eye as SE  # noqa: N812

        cfg, faces = SE.load_config(), SE.yunet_faces()
        if "index" in cfg and faces is not None:
            cam = SE.CameraThread(int(cfg["index"]), (640, 360))
            feed, presence = SE.SocialFeed(cam, SE.SocialEye(faces)), SE.Presence()

            def social() -> bool:
                presence.observe(feed.observe())
                return presence.present

    if social is None:
        print("no social camera: no presence; the board camera guards")
    print(
        f"speed scale {P.speed_scale():.2f} (HRI_SPEED_SCALE); intrusion dumps "
        + ("on: ~/.hri/intrusion-*.png" if os.environ.get("HRI_DUMP") == "1" else "off")
    )
    print(guard_line())
    joints = JointStream()
    if not joints.wait_first():
        joints.stop()
        raise SystemExit("no joints from the NUC in 5 s (port 30003): not starting")
    style = game_style(a.quiet, a.think)
    run = Runner(
        loop.GameLoop(style=style),
        eye,
        arm,
        safety.Monitor(("micro",)),
        say_mac,
        social,
        joints,
    )
    stdin_reader(run.events)
    print(
        "say 'new game' (type it), Ctrl-C to quit. The E-stop stops the arm, not this."
    )
    placed = 0
    try:
        while True:
            t0 = time.monotonic()
            run.tick()
            placed = sum(1 for m in run.game.session.history if m[0] == run.game.robot)
            if (
                a.turns
                and placed >= a.turns
                and run.game.phase in (loop.Phase.HUMAN, loop.Phase.OVER)
            ):
                print(f"{placed} robot move(s) verified; stopping")
                break
            time.sleep(max(0.0, 1 / loop.TICK_HZ - (time.monotonic() - t0)))
    except KeyboardInterrupt:
        if run.game.moving is not None:
            try:
                P.halt()
                print("halted the arm")
            except P.HaltFailedError as e:
                print(f"HALT NOT CONFIRMED ({e}): use the E-stop")
    finally:
        joints.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
