"""What RobertoGame asks the Runner to do."""
from __future__ import annotations

from dataclasses import dataclass, field

from game import _boot  # noqa: F401

# isort: split


# ---------------------------------------------------------------- actions


@dataclass(frozen=True)
class Say:
    text: str
    emotion: str | None = None
    who: str = "roberto"
    # "react": banter the voice may drop while it waits (KokoroVoice.tag);
    # "announce": the line as the arm starts, which drops such waiting banter
    kind: str = ""


@dataclass(frozen=True)
class Place:
    cell: int


@dataclass(frozen=True)
class Gesture:
    name: str


@dataclass(frozen=True)
class Retreat:
    pass


@dataclass(frozen=True)
class ClearCube:
    """Roberto's own cube from board `cell` onto staging `square` (0-based);
    with a cube already in the gripper, that cube onto the square. Cell
    STOW_CELL: the cube in the gripper belongs to no cell (put away on its own)."""

    cell: int
    square: int
    # Another clear follows: wait on the square (at the release) for it, not at home.
    # Not part of equality: the same clear either way.
    park: bool = field(default=False, compare=False)


@dataclass(frozen=True)
class KnockOff:
    """The knock-off ragequit (--knock-off): Roberto pushes his own cube on
    `cell` (outer column, its inner neighbour empty) off the sheet."""

    cell: int


@dataclass(frozen=True)
class Home:
    """The arm waits above a staging square (a parked clear) and the chain is
    over: home, the retreat's path (UrArm.retreat)."""

    why: str


STOW_CELL = -1


@dataclass(frozen=True)
class Point:
    """--point-gestures: point at `cell` from above and back home, gripper empty."""

    cell: int


@dataclass(frozen=True)
class Log:
    text: str


@dataclass(frozen=True)
class Chat:
    """An open question for the local language model (answered off the tick)."""

    text: str
    context: str
    human_turn: bool = False
    purpose: str = "chat"  # "chat": answer it; "name": pick the name out of it; "react": react
    # "react": the canned line and gesture if the model is too slow, the face,
    # and the board's mark count when the reaction belongs to a move (None: any time).
    fallback: str = ""
    gesture: str = ""
    face: str = ""
    epoch: int | None = None
    player_epoch: int = 0  # RobertoGame.player_epoch when asked: another player's answer is dropped
    x_new: bool = False  # a red X was accepted since Roberto's last line when asked


@dataclass(frozen=True)
class Remember:
    """Save the player profile (None: forget it) to the player memory file."""

    profile: dict | None


@dataclass(frozen=True)
class Halt:
    """Stop the running arm motion now (Runner.halt). `line`: said by the
    fault path instead of HALTED_LINE; `still`: said instead when the arm has
    already stopped by itself (the hold stays, the person is told)."""

    why: str
    line: str = ""
    still: str = ""


Action = Say | Place | Gesture | Retreat | ClearCube | KnockOff | Home | Log | Chat | Remember | Halt | Point


@dataclass(frozen=True)
class ArmResult:
    what: str  # "place" | "gesture" | "retreat" | "clear" | "home" | "knock"
    ok: bool
    why: str = ""
    cell: int | None = None
    holding: bool = False  # a cube is still between the fingers
    released: bool = False  # a halted placement had already let go
    square: int | None = None  # a clear: the staging square (0-based)
    # A clear the arm says to skip: a plan refused for this cube before any
    # motion, or a grasp that found nothing with the arm back home. Anything
    # else that fails is a fault (Reset arm).
    skip: bool = False
    # A halt whose stop is unconfirmed or whose latch failed: the arm may
    # still move. Only the E-stop and a runner restart resolve it.
    unconfirmed: bool = False
    # A chained clear ended at its release on the square, not at home (UrArm.parked).
    parked: bool = False
