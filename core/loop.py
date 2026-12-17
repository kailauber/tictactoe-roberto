"""Legacy: the game loop of the terminal game infra/tools/play.py (not used by
the web runner, infra/game/roberto_runner.py).

The game on the physical board: one loop from what is seen and heard to what
the arm does.

Pure and synchronous: `GameLoop.handle(event)` returns the actions to take.
The lab runner (infra/tools/play.py) and the simulation feed it camera
readings, speech, the safety level and motion results, and carry out what it
returns. Nothing here waits, sleeps or talks to hardware.

    seen board ──► BoardTracker (3 agreeing readings) ──► Session (rules)
                                                            │
    safety level, board shift ──► may the arm move? ◄───────┤
                                                            ▼
                                         Say / Gesture / Place / Halt / ...

Rules the loop keeps:

* A human move counts only from the board, after three agreeing readings.
  Speech can name a square; the board decides, and a mismatch is said aloud.
* The robot's own token counts as placed only once the camera sees it.
* No motion starts unless the safety level allows it and the board is known.
  A halt during a motion stops it; a board that moves during a motion stops
  it and sends the arm home before the move is tried again.
"""

from __future__ import annotations

import re
from collections import deque
from dataclasses import dataclass, field
from enum import StrEnum

from core import emote, reconcile
from core.board_frame import ShiftKind
from core.game import EMPTY, LINES
from core.moves import cell_name, normalise, parse_cell, parse_intent
from core.reconcile import BoardTracker, Reading, Verdict
from core.safety import Level
from core.session import Session, State

# ---------------------------------------------------------------- events


@dataclass(frozen=True)
class NewGame:
    human_first: bool = True


@dataclass(frozen=True)
class Seen:
    """One board reading, already masked for the arm (core/occlusion.py)."""

    reading: Reading
    board: str = ShiftKind.STILL  # how the board sits against its anchor
    steady: bool = True  # same pose as the previous frame: not being moved


@dataclass(frozen=True)
class Heard:
    text: str


@dataclass(frozen=True)
class SafetyLevel:
    level: Level
    reason: str = ""
    zone: str = "away"  # "away" or "social": a face is seen or not


@dataclass(frozen=True)
class Done:
    what: str  # "place", "gesture" or "retreat"
    ok: bool
    why: str = ""  # "halted" when stopped by a Halt
    at_home: bool = True


@dataclass(frozen=True)
class Tick:
    pass


@dataclass(frozen=True)
class Hold:
    """The arm was stopped by someone else (an operator's `place.py halt`), or
    a halt could not be confirmed. Already stopped: hold until "continue",
    without commanding another halt."""

    reason: str


Event = NewGame | Seen | Heard | SafetyLevel | Done | Tick | Hold

# --------------------------------------------------------------- actions


@dataclass(frozen=True)
class Say:
    text: str


@dataclass(frozen=True)
class Gesture:
    name: str
    scale: float = 1.0


@dataclass(frozen=True)
class Place:
    cell: int
    scale: float = 1.0


@dataclass(frozen=True)
class Halt:
    reason: str


@dataclass(frozen=True)
class Resume:
    """Continue the halted placement from where the arm stopped."""

    scale: float = 1.0


@dataclass(frozen=True)
class Retreat:
    """Give up the motion in hand and bring the arm home."""

    scale: float = 1.0


@dataclass(frozen=True)
class Reanchor:
    """The board slid: carry its touched-off pose along the measured shift."""


Action = Say | Gesture | Place | Halt | Resume | Retreat | Reanchor
Motion = Gesture | Place | Resume | Retreat


class Phase(StrEnum):
    IDLE = "idle"  # no game
    HUMAN = "human"  # waiting for the person's token
    ROBOT = "robot"  # robot's move decided, motion queued or running
    VERIFY = "verify"  # robot placed; waiting to see its token
    OVER = "over"
    FAULT = "fault"  # the arm is not where it should be: no more motion


@dataclass(frozen=True)
class Style:
    """How much the robot expresses. Gestures cost lab time."""

    nod: bool = True  # acknowledge the person's move
    think: bool = True  # tilt before its own move
    idle_ready_ticks: int = 0  # breathe after this many ticks of waiting; 0 never
    greet: bool = True  # ready gesture when someone walks up before a game
    taunt: bool = True  # once a game, after a move that threatens to win
    rage: bool = True  # at a cheating board change; shake instead when off


@dataclass(frozen=True)
class Timing:
    """In ticks, so the loop needs no clock. The runner ticks at TICK_HZ."""

    verify: int = 60  # robot token not seen after this: ask the person
    claim: int = 40  # spoken square, no token yet: say so
    repeat: int = 75  # same complaint again only after this
    away: int = 50  # nobody in view this long during the person's turn
    blocked: int = 10  # a motion waits this long for safety before it is said


TICK_HZ = 5

TAUNT = "taunt"  # gesture name in core/emote.py
RAGE = emote.GESTURE_OF["cheat"]

# Board changes in the person's turn that break the rules on purpose, not by
# misreading: two tokens, a token taken away or recoloured, the robot's mark.
CHEATS = frozenset(
    {
        Verdict.TOO_MANY,
        Verdict.REMOVED,
        Verdict.CHANGED,
        Verdict.WRONG_MARK,
        Verdict.ROBOT_MOVED,
    }
)

STOP = re.compile(r"\b(stop|halt|freeze|wait)\b")
GO = re.compile(r"\b(continue|carry on|go on|go ahead|resume|keep going)\b")


@dataclass
class GameLoop:
    human: str = "X"
    robot: str = "O"
    blunder_rate: float = 0.15
    style: Style = field(default_factory=Style)
    timing: Timing = field(default_factory=Timing)
    seed: int | None = None

    phase: Phase = Phase.IDLE
    level: Level = Level.HALT  # nothing moves before the cameras have spoken
    level_reason: str = "the cameras have not reported yet"
    zone: str = "away"
    board: str = ShiftKind.STILL
    moving: Motion | None = None
    halted: bool = False  # the motion in hand was stopped and awaits Resume
    hold: bool = False  # the person said stop
    queue: deque[Motion] = field(default_factory=deque)
    target: int | None = None  # the cell the robot is placing on
    retry: bool = False  # the halted placement must go home and start again
    ticks: int = 0
    _said: dict[str, int] = field(default_factory=dict)
    _claim: tuple[int, int] | None = None  # (cell, tick) the person named
    _verify_since: int = 0
    _asked_to_place: bool = False
    _away_since: int | None = None
    _waiting_since: int = 0
    _greeted: int = -10_000
    _after_verify: str = ""
    _verify_runs: tuple[tuple[str, ...] | None, int] = (None, 0)
    _blocked_since: int | None = None
    _halted_kind: str = ""  # what the halted motion was: "place" or "gesture"
    _taunted: bool = False  # this game
    # Said once a fast gesture (taunt, rage) is home: until then the person is
    # not asked to reach for the board, and no reading counts.
    _handover: str = ""

    def __post_init__(self) -> None:
        import random

        self.session = Session(
            human=self.human,
            robot=self.robot,
            blunder_rate=self.blunder_rate,
            rng=random.Random(self.seed),
        )
        self.tracker = BoardTracker(human=self.human, robot=self.robot, agree=3)

    # ------------------------------------------------------------ entry

    def handle(self, ev: Event) -> list[Action]:
        out: list[Action] = []
        if isinstance(ev, NewGame):
            self._new_game(ev.human_first, out)
        elif isinstance(ev, Seen):
            self._seen(ev, out)
        elif isinstance(ev, Heard):
            self._heard(ev.text, out)
        elif isinstance(ev, SafetyLevel):
            self._safety(ev, out)
        elif isinstance(ev, Done):
            self._done(ev, out)
        elif isinstance(ev, Tick):
            self._tick(out)
        elif isinstance(ev, Hold):
            self._hold(ev.reason, out)
        self._pump(out)
        return out

    @property
    def scale(self) -> float:
        return 1.0

    def status(self) -> dict:
        return {
            **self.session.status(),
            "phase": self.phase.value,
            "safety": self.level.value,
            "moving": type(self.moving).__name__ if self.moving else None,
            "halted": self.halted,
            "hold": self.hold,
            "board_pose": self.board,
        }

    # ---------------------------------------------------------- helpers

    def _say_once(self, key: str, text: str, out: list[Action]) -> None:
        """Say `text` unless the same complaint was made recently."""
        last = self._said.get(key)
        if last is not None and self.ticks - last < self.timing.repeat:
            return
        self._said[key] = self.ticks
        out.append(Say(text))

    def _can_move(self) -> bool:
        return (
            self.moving is None
            and not self.halted
            and not self.hold
            and self.phase is not Phase.FAULT
            and self.level is not Level.HALT
            and self.board == ShiftKind.STILL  # a moved board is re-anchored first
        )

    def _pump(self, out: list[Action]) -> None:
        if not self.queue or not self._can_move():
            blocked = (
                bool(self.queue) and self.moving is None and self.level is Level.HALT
            )
            if not blocked:
                self._blocked_since = None
            elif self._blocked_since is None:
                self._blocked_since = self.ticks
            elif self.ticks - self._blocked_since > self.timing.blocked:
                self._say_once("blocked", f"I am waiting: {self.level_reason}.", out)
            return
        self._blocked_since = None
        nxt = self.queue.popleft()
        if isinstance(nxt, Place):
            nxt = Place(nxt.cell, self.scale)
        elif isinstance(nxt, Gesture):
            nxt = Gesture(nxt.name, self.scale)
        self.moving = nxt
        out.append(nxt)

    # ------------------------------------------------------------- game

    def _new_game(self, human_first: bool, out: list[Action]) -> None:
        if self.phase is Phase.FAULT:
            out.append(Say("My arm needs checking first. Restart me after that."))
            return
        if self.halted or (
            self.moving is not None and not isinstance(self.moving, Gesture)
        ):
            out.append(Say("Let me finish this move first."))
            return
        o = self.session.start(human_first=human_first)
        self.tracker.reset()
        self.queue.clear()
        self.target, self.retry, self._claim = None, False, None
        self._asked_to_place = False
        self._taunted = False
        self._handover = ""
        self._said.clear()
        self._waiting_since = self.ticks
        out.append(Say(o.speech))
        if human_first:
            self.phase = Phase.HUMAN
        else:
            self._robot_turn(out)

    def _robot_turn(self, out: list[Action]) -> None:
        o = self.session.robot_move()
        if not o.ok or o.cell is None:
            out.append(Say(o.speech))
            return
        self.phase = Phase.ROBOT
        self.target = o.cell
        first, _, rest = o.speech.partition(". ")
        out.append(Say(first + "."))
        self._after_verify = rest.replace("Your turn.", "").strip()
        if self.style.think:
            self.queue.append(Gesture("think"))
        self.queue.append(Place(o.cell))

    def _seen(self, ev: Seen, out: list[Action]) -> None:
        prev, self.board = self.board, ev.board
        going_home = isinstance(self.moving, Retreat)
        if ev.board == ShiftKind.LOST:
            if self.moving is not None and not self.halted and not going_home:
                self._halt("the board is gone from where I can work", out, retreat=True)
            self._say_once(
                "lost",
                "I cannot see the board properly. Put it back flat, in front of me.",
                out,
            )
            return
        if ev.board == ShiftKind.MOVED:
            if going_home:
                return  # going home is always allowed; re-anchor after it
            if self.moving is not None and not self.halted:
                # One frame is not a slide: with the arm hiding cards a pose
                # from two of them can jump. A pushing hand halts anyway (the
                # board-area check), and a lost board halts at once.
                if ev.steady:
                    self._halt("the board moved", out, retreat=True)
                return
            if self.halted:
                self.retry = True  # the plan in hand is for the old position
            if self.moving is None and ev.steady:
                out.append(Reanchor())
                self.board = ShiftKind.STILL
                # A hand was just on the board: readings from before the slide
                # do not count toward the three that make a move.
                self.tracker.sync(self.tracker.accepted)
                self._verify_runs = (None, 0)
                if self.phase is not Phase.IDLE:
                    self._say_once(
                        "moved", "You moved the board. I have found it again.", out
                    )
            return
        if prev == ShiftKind.LOST and self.moving is None:
            out.append(Say("Thank you, I can see the board again."))
        if self.moving is not None or self.halted or not ev.steady:
            return  # the arm is over the board, or the board is in motion
        if self._handover:
            return  # not the person's turn yet
        if self.phase is Phase.VERIFY:
            self._verify(ev.reading, out)
            return
        result = self.tracker.update(ev.reading)
        if result is None:
            return
        if self.phase is Phase.HUMAN:
            self._human(result, out)
        elif result.verdict is Verdict.HUMAN_MOVED and self.phase is Phase.ROBOT:
            self.tracker.sync(self.session.board)  # not counted: not their turn
            self._say_once(
                "early", "Please wait, it is my turn. Take that one back.", out
            )
        elif result.speech and self.phase in (Phase.ROBOT, Phase.OVER):
            self._say_once(f"anomaly-{result.verdict}", result.speech, out)

    def _human(self, r: reconcile.Reconciliation, out: list[Action]) -> None:
        if r.verdict is Verdict.HUMAN_MOVED and r.cell is not None:
            if self._claim and self._claim[0] != r.cell:
                out.append(
                    Say(
                        f"You said {cell_name(self._claim[0])}, but your token is "
                        f"on {cell_name(r.cell)}. I go by the board."
                    )
                )
            self._claim = None
            o = self.session.human_move(r.cell)
            if not o.ok:
                out.append(Say(o.speech))
                self.tracker.sync(self.session.board)
                return
            self._said.clear()
            if o.event == "game_over":
                self.phase = Phase.OVER
                out.append(Say(o.speech))
                g = emote.gesture_for(o.event, o.ok, o.winner, self.robot)
                if g:
                    self.queue.append(Gesture(g))
                return
            out.append(Say(o.speech.replace("Your turn.", "").strip()))
            if self.style.nod:
                self.queue.append(Gesture("nod"))
            self._robot_turn(out)
            return
        if r.verdict is Verdict.ROBOT_MOVED:
            # The person put down the robot's mark. Keep the board of record.
            self.tracker.sync(self.session.board)
            text = f"That looks like my token. You are playing {self.human}."
            if not self._maybe_rage("wrong-mark", text):
                self._say_once("wrong-mark", text, out)
                self._shake_once("wrong-mark-g")
            return
        if r.speech:
            key = f"anomaly-{r.verdict}"
            if r.verdict in CHEATS and self._maybe_rage(key, r.speech):
                return
            self._say_once(key, r.speech, out)
            self._shake_once(f"anomaly-g-{r.verdict}")

    def _maybe_rage(self, key: str, text: str) -> bool:
        """Rage at a cheat, then say what is wrong once the arm is home: the
        person reaches to fix the board only after it. Same rules as the taunt:
        full clearance, the arm free, nothing queued, at most once per repeat.
        True when handled, False when the caller should say and shake."""
        if not self.style.rage:
            return False
        last = self._said.get(f"rage-{key}")
        if last is not None and self.ticks - last < self.timing.repeat:
            return True  # raged and said so just now: nothing more
        if (
            self.phase is not Phase.HUMAN
            or self._handover
            or self.level is not Level.CLEAR
            or not self._can_move()
            or self.queue
        ):
            return False
        self._said[f"rage-{key}"] = self._said[key] = self.ticks
        self._handover = text
        self.queue.append(Gesture(RAGE))
        return True

    def _shake_once(self, key: str) -> None:
        last = self._said.get(key)
        if last is not None and self.ticks - last < self.timing.repeat:
            return
        self._said[key] = self.ticks
        if not any(isinstance(m, Gesture) and m.name == "shake" for m in self.queue):
            self.queue.append(Gesture(emote.GESTURE_OF["illegal"]))

    def _verify(self, reading: Reading, out: list[Action]) -> None:
        """The robot's move counts once three readings in a row show exactly
        the board of record. Three that agree on something else are said."""
        if reading.occluded or reading.confidence < self.tracker.min_confidence:
            self._verify_runs = (None, 0)
            return
        seen = tuple(reading.board)
        last, n = self._verify_runs
        n = n + 1 if seen == last else 1
        self._verify_runs = (seen, n)
        if n < self.tracker.agree:
            return
        if list(seen) == self.session.board:
            self._verified(out)
            return
        target = self.target if self.target is not None else 0
        extra = [
            i
            for i in range(9)
            if seen[i] == self.robot and self.session.board[i] != self.robot
        ]
        if seen[target] == "" and len(extra) == 1:
            self._say_once(
                "misplaced",
                f"My token landed on {cell_name(extra[0])}. Could you move it to "
                f"{cell_name(target)}?",
                out,
            )

    def _verified(self, out: list[Action]) -> None:
        self.tracker.sync(self.session.board)
        self._verify_runs = (None, 0)
        placed, self.target = self.target, None
        self._asked_to_place = False
        self._waiting_since = self.ticks
        if self.session.state is State.OVER:
            self.phase = Phase.OVER
            if self._after_verify:
                out.append(Say(self._after_verify))
            w = self.session.status()["winner"]
            g = emote.gesture_for("game_over", True, w, self.robot)
            if g:
                self.queue.append(Gesture(g))
        else:
            self.phase = Phase.HUMAN
            if self._maybe_taunt(placed):
                # The person is told to reach for the board only once the
                # arm is home: a hand during the taunt would halt it.
                self._handover = "Your turn."
            else:
                out.append(Say("Your turn."))

    def _threatens(self, cell: int | None) -> bool:
        """The robot's token on `cell` makes two in a row with the third open."""
        b = self.session.board
        if cell is None or b[cell] != self.robot:
            return False
        for line in LINES:
            if cell in line:
                marks = [b[i] for i in line]
                if marks.count(self.robot) == 2 and marks.count(EMPTY) == 1:
                    return True
        return False

    def _maybe_taunt(self, placed: int | None) -> bool:
        """Only in the person's turn, at full clearance, with nothing else to
        run: it never delays or races the robot's own pick."""
        if (
            self.style.taunt
            and not self._taunted
            and self.level is Level.CLEAR
            and self._can_move()
            and not self.queue
            and self._threatens(placed)
        ):
            self._taunted = True
            self.queue.append(Gesture(TAUNT))
            return True
        return False

    def _hand_over_turn(self, out: list[Action]) -> None:
        text, self._handover = self._handover, ""
        self.tracker.sync(self.session.board)
        self._waiting_since = self.ticks
        out.append(Say(text))

    # ----------------------------------------------------------- speech

    def _heard(self, text: str, out: list[Action]) -> None:
        t = normalise(text)
        if STOP.search(t) and not parse_intent(text):
            self.hold = True
            if self.moving is not None and not self.halted:
                self._halt("you asked me to", out, retreat=False)
            else:
                out.append(Say("Okay, I will not move until you say continue."))
            return
        if GO.search(t):
            if self.hold:
                self.hold = False
                if self.halted and self.moving is None and self.level is not Level.HALT:
                    self._maybe_resume(out)  # says so itself
                else:
                    out.append(Say("Carrying on."))
            return
        intent = parse_intent(text)
        if intent == "new_game":
            self._new_game(human_first=True, out=out)
        elif intent == "quit":
            self.queue.clear()
            self.phase = Phase.IDLE
            self._handover = ""
            out.append(Say("All right, we stop here. Say new game to play again."))
        elif intent == "board":
            out.append(Say(self.session.describe_board()))
        elif intent == "why":
            out.append(Say(self.session.explain()))
        elif intent == "whose_turn":
            who = {Phase.HUMAN: "your", Phase.ROBOT: "my", Phase.VERIFY: "my"}
            out.append(
                Say(
                    f"It is {who[self.phase]} turn."
                    if self.phase in who
                    else "Nobody's."
                )
            )
        elif (cell := parse_cell(text)) is not None:
            if self.phase is Phase.HUMAN:
                self._claim = (cell, self.ticks)
            else:
                out.append(Say("Hold on, it is my turn."))

    # ----------------------------------------------------------- safety

    def _safety(self, ev: SafetyLevel, out: list[Action]) -> None:
        was, self.level, self.level_reason = self.level, ev.level, ev.reason
        prev_zone, self.zone = self.zone, ev.zone
        if ev.level is Level.HALT and self.moving is not None and not self.halted:
            self._halt(ev.reason, out, retreat=isinstance(self.moving, Gesture))
        elif was is Level.HALT and ev.level is not Level.HALT:
            self._maybe_resume(out)
        if (
            self.style.greet
            and self.phase is Phase.IDLE
            and prev_zone == "away"
            and ev.zone != "away"
            and self.ticks - self._greeted > 300
        ):
            self._greeted = self.ticks
            out.append(Say("Hello. Say new game when you want to play."))
            self.queue.append(Gesture(emote.GESTURE_OF["waiting"]))
        if ev.zone == "away" and prev_zone != "away":
            self._away_since = self.ticks
        elif ev.zone != "away":
            self._away_since = None

    def _hold(self, reason: str, out: list[Action]) -> None:
        if self.hold:
            return
        self.hold = True
        if self.moving is not None:
            self.halted = True
            if isinstance(self.moving, Gesture):
                self.retry = True
                self._halted_kind = "gesture"
            elif isinstance(self.moving, Place | Resume):
                self._halted_kind = "place"
        out.append(Say(f"I have stopped: {reason}. Say continue when it is safe."))

    def _halt(self, reason: str, out: list[Action], retreat: bool) -> None:
        self.halted = True
        if isinstance(self.moving, Place | Resume):
            self._halted_kind = "place"
        elif isinstance(self.moving, Gesture):
            self._halted_kind = "gesture"
        # A gesture is not resumed: the arm just goes home.
        self.retry = self.retry or retreat or isinstance(self.moving, Gesture)
        out.append(Halt(reason))
        out.append(Say(f"Stopping: {reason}."))

    def _maybe_resume(self, out: list[Action]) -> None:
        """A halted motion continues once nothing forbids it."""
        if not self.halted or self.moving is not None:
            return
        if self.hold or self.level is Level.HALT:
            return
        if not self.retry and self.board != ShiftKind.STILL:
            return  # going home is always allowed; continuing is not
        self.halted = False
        if self.retry:
            self.moving = Retreat(self.scale)
        else:
            self.moving = Resume(self.scale)
        out.append(Say("Thank you. Carrying on."))
        out.append(self.moving)

    # ----------------------------------------------------------- motion

    def _done(self, ev: Done, out: list[Action]) -> None:
        was = self.moving
        self.moving = None
        if ev.why == "halted":
            # Halt was sent; the arm stands where it stopped.
            self.halted = True
            self._maybe_resume(out)
            return
        # Finished, even if a halt arrived too late to stop it.
        self.halted = False
        if not isinstance(was, Retreat):
            self.retry = False
        if not ev.ok and not ev.at_home:
            self.phase = Phase.FAULT
            self.queue.clear()
            out.append(
                Say(
                    "Something went wrong with my arm and it is not at home. "
                    "Please check it on the pendant."
                )
            )
            return
        if self._handover and isinstance(was, Gesture | Retreat):
            self._hand_over_turn(out)  # it ran, failed at home or went home
        if isinstance(was, Retreat):
            self.retry = False
            kind, self._halted_kind = self._halted_kind, ""
            if ev.why == "released":
                # The cube was already down when the arm was stopped: let the
                # camera decide, never place a second one.
                self.phase = Phase.VERIFY
                self._verify_since = self.ticks
                self._verify_runs = (None, 0)
                return
            queued = any(isinstance(m, Place) for m in self.queue)
            if (
                kind == "place"
                and self.target is not None
                and self.phase is Phase.ROBOT
                and not queued
            ):
                self.queue.appendleft(Place(self.target))
            return
        if isinstance(was, Place | Resume):
            self.phase = Phase.VERIFY
            self._verify_since = self.ticks
            self._verify_runs = (None, 0)
            if ev.ok:
                return
            self._asked_to_place = True
            where = cell_name(self.target) if self.target is not None else "the board"
            if ev.why.startswith("no cube in the staging"):
                text = (
                    f"I have no cube left on my squares. Could you put my token on "
                    f"{where} for me? Next time, put a cube on a staging square."
                )
            elif ev.why.startswith("no staged cube"):
                # Cubes are there, but none in reach (a slid board): not empty.
                text = (
                    f"I cannot reach the cubes on my squares. Could you put my "
                    f"token on {where} for me?"
                )
            else:
                text = (
                    f"I could not place my token on {where}. "
                    "Could you put it there for me?"
                )
            out.append(Say(text))

    def _tick(self, out: list[Action]) -> None:
        self.ticks += 1
        if (
            self.phase is Phase.VERIFY
            and self.moving is None
            and not self._asked_to_place
            and self.ticks - self._verify_since > self.timing.verify
            and self.target is not None
        ):
            self._asked_to_place = True
            out.append(
                Say(
                    f"I cannot see my token on {cell_name(self.target)}. "
                    "Could you put it there for me?"
                )
            )
        if (
            self.phase is Phase.HUMAN
            and self._claim
            and self.ticks - self._claim[1] > self.timing.claim
        ):
            out.append(
                Say(
                    f"I heard {cell_name(self._claim[0])}, but I do not see your "
                    "token there yet."
                )
            )
            self._claim = None
        if (
            self.phase is Phase.HUMAN
            and self._away_since is not None
            and self.ticks - self._away_since > self.timing.away
        ):
            self._say_once("away", "I will wait for you.", out)
        if (
            self.style.idle_ready_ticks
            and self.phase is Phase.HUMAN
            and not self._handover
            and self.moving is None
            and not self.queue
            and self.ticks - self._waiting_since > self.style.idle_ready_ticks
        ):
            self._waiting_since = self.ticks
            self.queue.append(Gesture(emote.GESTURE_OF["waiting"]))
