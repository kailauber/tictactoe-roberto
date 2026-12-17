"""Reconcile what the camera sees with what the game believes.

The physical board is the source of truth for the human's move, but a camera
reading is noisy and a person's hand gets in the way. Turning a perceived grid
into a validated move is therefore a judgement, and it is made here: pure,
deterministic and unit-tested, so the robot never places a token because of a
single bad frame.

Every anomaly a physical board can present is enumerated. Anything not
explicitly understood becomes CONFUSED, which makes the robot ask rather than
act.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from enum import StrEnum

from . import game

EMPTY = game.EMPTY


class Verdict(StrEnum):
    UNCHANGED = "unchanged"          # nothing new since the last accepted state
    HUMAN_MOVED = "human_moved"      # exactly one new human token
    ROBOT_MOVED = "robot_moved"      # our own token appeared, as expected
    TOO_MANY = "too_many"            # more than one new token
    WRONG_MARK = "wrong_mark"        # a token of the wrong colour appeared
    REMOVED = "removed"              # a token vanished
    CHANGED = "changed"              # a token changed colour
    CONFUSED = "confused"            # unreadable or contradictory


@dataclass(frozen=True)
class Pose:
    """Where the board is, in the frame perception published it in.

    Only used to notice that the board has been moved. Absolute accuracy does
    not matter; the change between two readings does.
    """

    x: float = 0.0
    y: float = 0.0
    yaw: float = 0.0


def board_moved(before: Pose | None, after: Pose | None,
                tol_m: float = 0.02, tol_rad: float = 0.20) -> bool:
    """Whether the board has shifted enough to invalidate a motion in flight.

    Tolerances are generous on purpose. Marker pose jitters by a few
    millimetres frame to frame, and aborting a reach because of noise is worse
    than finishing it: the arm is already over the board.
    """
    if before is None or after is None:
        return False
    if abs(after.x - before.x) > tol_m or abs(after.y - before.y) > tol_m:
        return True
    d = abs(after.yaw - before.yaw) % (2 * math.pi)
    return min(d, 2 * math.pi - d) > tol_rad


@dataclass(frozen=True)
class Reading:
    """One perceived board plus how much of it was actually visible."""

    board: list[str]
    confidence: float = 1.0
    occluded: bool = False
    pose: Pose | None = None


@dataclass(frozen=True)
class Reconciliation:
    verdict: Verdict
    cell: int | None = None
    speech: str = ""

    @property
    def actionable(self) -> bool:
        return self.verdict is Verdict.HUMAN_MOVED


def compare(known: Sequence[str], seen: Sequence[str], human: str,
            robot: str) -> Reconciliation:
    """Classify the difference between the accepted board and a new reading."""
    if len(seen) != 9 or any(v not in ("", human, robot) for v in seen):
        return Reconciliation(Verdict.CONFUSED,
                              speech="I cannot read the board clearly.")

    added: list[tuple[int, str]] = []
    removed: list[int] = []
    changed: list[int] = []
    for i in range(9):
        before, after = known[i], seen[i]
        if before == after:
            continue
        if before == EMPTY:
            added.append((i, after))
        elif after == EMPTY:
            removed.append(i)
        else:
            changed.append(i)

    if changed:
        return Reconciliation(
            Verdict.CHANGED, changed[0],
            speech=("A token seems to have changed colour. Put the board back "
                    "as it was and we will carry on."))
    if removed:
        return Reconciliation(
            Verdict.REMOVED, removed[0],
            speech=("A token has gone missing. Put it back and we will carry "
                    "on."))
    if not added:
        return Reconciliation(Verdict.UNCHANGED)

    if len(added) > 1:
        return Reconciliation(
            Verdict.TOO_MANY, added[0][0],
            speech=("I see more than one new token. Please place just one and "
                    "I will take my turn."))

    cell, mark = added[0]
    if mark == robot:
        return Reconciliation(Verdict.ROBOT_MOVED, cell)
    if mark != human:
        return Reconciliation(
            Verdict.WRONG_MARK, cell,
            speech=f"That looks like my token. You are playing {human}.")
    return Reconciliation(Verdict.HUMAN_MOVED, cell)


class BoardTracker:
    """Accepts a physical move only after several readings agree.

    A single frame is never enough: hands occlude, markers flicker and a token
    is in motion before it is placed. Requiring agreement across consecutive
    readings is what stops the robot reacting to a hand hovering over a square.
    """

    def __init__(self, human: str = "X", robot: str = "O",
                 agree: int = 3, min_confidence: float = 0.5) -> None:
        self.human, self.robot = human, robot
        self.agree = max(1, agree)
        self.min_confidence = min_confidence
        self.accepted: list[str] = game.empty_board()
        self._pending: tuple[Verdict, int | None] | None = None
        self._count = 0

    def reset(self, board: Sequence[str] | None = None) -> None:
        self.accepted = list(board) if board else game.empty_board()
        self._pending, self._count = None, 0

    def sync(self, board: Sequence[str]) -> None:
        """Adopt a board the game layer already knows about, e.g. after the
        robot has physically placed its own token."""
        self.accepted = list(board)
        self._pending, self._count = None, 0

    def update(self, reading: Reading) -> Reconciliation | None:
        """Feed one perceived board. Returns a verdict only once stable."""
        if reading.occluded or reading.confidence < self.min_confidence:
            self._pending, self._count = None, 0
            return None

        result = compare(self.accepted, reading.board, self.human, self.robot)
        if result.verdict is Verdict.UNCHANGED:
            self._pending, self._count = None, 0
            return None

        key = (result.verdict, result.cell)
        if key == self._pending:
            self._count += 1
        else:
            self._pending, self._count = key, 1

        if self._count < self.agree:
            return None

        self._pending, self._count = None, 0
        if result.verdict in (Verdict.HUMAN_MOVED, Verdict.ROBOT_MOVED):
            self.accepted = list(reading.board)
        return result


def fill_marks(
    occupied: Sequence[bool | None], known: Sequence[str], mover: str
) -> list[str] | None:
    """Marks for an occupancy-only reading, when no token classifier is trained.

    Cells already on the board of record keep their mark; a newly occupied cell
    gets the mark of whoever is due to move. None (unsure) anywhere makes the
    reading unusable. Without a classifier a wrong mark cannot be detected.
    """
    if len(occupied) != 9 or any(o is None for o in occupied):
        return None
    return [(known[i] or mover) if occupied[i] else EMPTY for i in range(9)]
