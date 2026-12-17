"""Classify changes between a recorded board and a camera or simulation reading."""

from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum

from core.game import EMPTY


class Anomaly(str, Enum):  # noqa: UP042 (str(kind) kept as before)
    VALID_MOVE = "VALID_MOVE"
    NO_CHANGE = "NO_CHANGE"
    DOUBLE_MOVE = "DOUBLE_MOVE"
    STOLE_ROBOT_PIECE = "STOLE_ROBOT_PIECE"
    OVERWROTE_ROBOT_PIECE = "OVERWROTE_ROBOT_PIECE"
    REMOVED_OWN_PIECE = "REMOVED_OWN_PIECE"
    ROBOT_PIECE_ADDED = "ROBOT_PIECE_ADDED"  # someone put an O down


@dataclass(frozen=True)
class HriEvent:
    kind: Anomaly
    cell: int | None = None  # VALID_MOVE: the new X; others: first affected cell
    cells: tuple[int, ...] = ()  # all affected cells


def diff_board(
    expected: Sequence[str], observed: Sequence[str], human: str = "X", robot: str = "O",
    *, simulation_fallback: bool = False,
) -> HriEvent:
    """The camera reports relocation endpoints; the offline fallback only reports losses."""
    if simulation_fallback:
        pairs = [(expected[i], observed[i]) for i in range(9)]
    else:
        if len(expected) != 9 or len(observed) != 9:
            raise ValueError("boards have 9 cells")
        pairs = list(zip(expected, observed, strict=True))

    def where(a: str, b: str) -> tuple[int, ...]:
        return tuple(i for i, pair in enumerate(pairs) if pair == (a, b))

    def event(kind: Anomaly, cells: tuple[int, ...]) -> HriEvent:
        return HriEvent(kind, cells[0], cells)

    if overwrote := where(robot, human):
        return event(Anomaly.OVERWROTE_ROBOT_PIECE, overwrote)
    vanished = where(robot, EMPTY)
    if simulation_fallback:
        # Preserve the original offline priority for simultaneous edits.
        if vanished:
            return event(Anomaly.STOLE_ROBOT_PIECE, vanished)
        if added := where(EMPTY, robot):
            return event(Anomaly.ROBOT_PIECE_ADDED, added)
        removed = tuple(i for i, (a, b) in enumerate(pairs) if a == human and b != human)
        added_robot: tuple[int, ...] = ()
    else:
        added_robot = tuple(i for i, (a, b) in enumerate(pairs) if b == robot and a != robot)
        if vanished:
            return event(Anomaly.STOLE_ROBOT_PIECE, vanished + added_robot)
        removed = where(human, EMPTY)
    if removed:
        return event(Anomaly.REMOVED_OWN_PIECE, removed)
    new_human = where(EMPTY, human)
    if len(new_human) > 1:
        return event(Anomaly.DOUBLE_MOVE, new_human)
    if added_robot:
        return event(Anomaly.ROBOT_PIECE_ADDED, added_robot)
    if len(new_human) == 1:
        return event(Anomaly.VALID_MOVE, new_human)
    return HriEvent(Anomaly.NO_CHANGE)
