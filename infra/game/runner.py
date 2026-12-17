"""Runner: measures, moves and talks to the UI."""
from __future__ import annotations

import argparse
import math
import queue
import re
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import TYPE_CHECKING, Any

from game import _boot  # noqa: F401

# isort: split
import place as P  # noqa: N812

from core import board_frame, safety
from core import game as G  # noqa: N812
from core.safety import (
    HAND_CLEAR_FRAMES,
    MIDMOVE_HOLD_FRAMES,
    REACH_CELLS,
    REF_HAND_CLEAR_S,
    START_HAND_S,
    arm_shadow,
    job_path,
    reaching_cells,
)
from game.actions import (
    STOW_CELL,
    Action,
    ArmResult,
    Chat,
    ClearCube,
    Gesture,
    Halt,
    Home,
    KnockOff,
    Log,
    Place,
    Point,
    Remember,
    Retreat,
    Say,
)
from game.arm import arm_accel, speed_factor
from game.board_start import _shift_text, board_touch, save_board_follow
from game.chat import chat_line, chat_reply_ok
from game.phrases import (
    BOARD_CARDS,
    BOARD_MOVED_HALT_LINE,
    BOARD_MOVED_RESUME_HALT_LINE,
    BOARD_RESUME_LINE,
    BOARD_RESUME_S,
    CHAT_FALLBACK,
    CHAT_FALLBACK_TURN,
    CHAT_MAX_TOKENS,
    CHAT_MEMORY,
    CHAT_PERSONA,
    CHAT_QUEUE_MAX,
    CHAT_TIMEOUT_S,
    CHAT_TURN_PROMPT,
    EMPTY,
    GUARD_INTRUSION_WHY,
    HALT_FAILED_LINE,
    HALT_RETRY_S,
    HOME_XY,
    HUMAN,
    MOVED_HALT_CARDS,
    NAME_PROMPT,
    OUTSIDE_HALT_LINE,
    PALM_HALT_WHY,
    REACT_MAX_TOKENS,
    REACT_TIMEOUT_S,
    RESUME_GAP_S,
    RESUME_HALT_LINE,
    ROBOT,
    SETTLE_S,
    STEP_COMMANDS_MAX,
    STEP_COMMANDS_S,
    STILL_CUBE_LINE,
    STILL_CUBES_LINE,
    STILL_PX,
    VOICE_NEW,
    board_clear_said,
    board_refusal_due,
    cells_name,
    command_heard,
    guard_stop_line,
    guard_wait_line,
    save_player,
)
from game.roberto_game import RobertoGame
from game.voices import canned_lines

if TYPE_CHECKING:
    from game.vision_state import VisionFrame


class SimWorld:
    """--sim: the board the 'camera' sees, changed only from the UI."""

    def __init__(self, staged: bool = True) -> None:
        self.board = G.empty_board()
        self.staged = staged


@dataclass
class Runner:
    """Camera -> vision -> game -> arm and hub, one step per tick."""

    game: RobertoGame
    hub: Any
    arm: Any
    vision: Any = None  # BoardVision, or None in --sim
    grab: Callable[[], Any] | None = None
    grab_stamp: Callable[[], tuple[int, float] | None] | None = None # (seq, capture time) of the last grab
    _guard_seq: int | None = None # the last captured frame the guard saw
    world: SimWorld | None = None
    render: Callable[[Any, Any], Any] | None = None  # (frame, vf) -> annotated
    encode: Callable[[Any], bytes | None] | None = None
    clock: Callable[[], float] = time.monotonic
    log: Callable[[str], None] = print
    results: queue.Queue = field(default_factory=queue.Queue)
    worker: threading.Thread | None = None
    settle_until: float = 0.0
    _arm_free_at: float | None = None  # clock() when the last arm job ended (logged as the idle gap)
    _frame_after: float | None = None  # after a parked clear: the game waits for a frame captured after this
    live: bool = False
    # New Game / Reset arm asked for a fresh empty-board reference; taken at
    # the first frame with the arm home and still (vision.reset_reference).
    refresh_ref: bool = False
    refresh_why: str = ""  # the command that asked: "new_game" or "reset_arm"
    _kept_why: str = ""  # the last "board reference kept" reason logged
    _board_halt_job: Any = None  # the worker a board-moved halt was sent for
    board_resume: bool = False  # --board-moved-resume: Reset arm by itself once the board is back
    _resume_pending: bool = False
    auto_resume: bool = False  # --auto-resume: also after his own palm or mid-move guard halt
    _clear_since: float | None = None  # the guard clear and no hand since (--point-gestures)
    _board_back_at: float | None = None
    _resume_errs: dict = field(default_factory=dict)  # card errors of the last fresh frame
    _resume_seen: tuple[Any, float] | None = None  # (capture seq, time) of the last qualifying frame
    force_ref: bool = False  # "the board is clear": re-take the reference by force at the next frame
    # Spatial guard (core/safety.py): the board camera ("micro": a
    # hand over the cells while the arm stands). HALT stops a running motion
    # (stopj via place.halt) and holds the next one. None: no guard (--sim).
    # `person` (the laptop camera): the player, spectators, mood and gestures;
    # its away hold and halt and the palm halt are the game's (on_player_gone, tick).
    monitor: safety.Monitor | None = None
    person: Any = None  # mac/person.py PersonReader (poll(), present); None: no person reader
    person_debug: bool = False  # --person-debug: publish person.telemetry() as "person_debug"
    deferred: Action | None = None  # a motion held by the guard
    _present: bool = False
    _guard_halted: bool = False  # the NUC confirmed the guard's halt
    _guard_said: str = ""
    _guard_stop_said: bool = False
    _halt_fail_said: bool = False
    _halt_tried_at: float = -1e9
    # Open chat: (text, context) -> reply, blocking (mac/llm.py Llm.quick). It
    # runs in its own thread; None: canned lines only (--no-llm, tests).
    chat: Callable[..., str] | None = None
    chat_takes_tokens: bool = False  # chat(text, system, max_tokens=...): the token cap per ask
    chat_results: queue.Queue = field(default_factory=queue.Queue)
    # [turn timing]: the person's last voice line (stt ms from the page, the
    # model's ms, the line said); logged when its audio starts (tts_timed: the
    # Kokoro voice reports it, turn_heard) or at once without it.
    tts_timed: bool = False
    _turn: dict | None = None
    # KokoroVoice: warm_lines(lines, disk) caches lines at the current style's speed
    warm_lines: Callable[[list[str], bool], Any] | None = None
    # KokoroVoice.tag(text, kind): a Say's kind ("react", "announce") for its speak
    speech_tag: Callable[[str, str], None] | None = None
    _warmed_for: tuple[str, str, str] | None = None  # (", name", name, style) last warmed
    # --midmove-board-halt: the cells' and staging squares' plan-view xy in the
    # robot frame (arm_shadow); None: the board camera judges nothing while the
    # arm places or clears.
    midmove_xy: tuple[list[tuple[float, float]], list[tuple[float, float]]] | None = None
    _target_cell: int | None = None  # the cell the running place or clear reaches for
    _target_square: int | None = None  # the staging square it comes from or goes to (None: a held cube)
    _intrusion_why: str = ""
    _mid_hits: int = 0  # board frames in a row with a cell changed off the arm's path, mid-move
    _mid_diag: tuple = ()  # the last mid-move change logged
    _hand_clear_frames: int = 1 << 30  # board frames since a hand was last seen (none yet: many)
    _turn_lock: threading.Lock = field(default_factory=threading.Lock)  # turn_heard runs on the voice thread
    # (id, asked at, human's turn, purpose)
    _chat_grace: float = 0.0  # extra time for the ask after a dropped reaction (Ollama still busy)
    _chat_pending: tuple[int, float, Chat] | None = None  # (id, asked at, the question)
    memory_path: Path | None = None  # player memory file; None: not saved
    _chat_seq: int = 0
    _chat_mem: list = field(default_factory=list)  # (said, answered) of the last exchanges
    _chat_q: str = ""
    _chat_epoch: int = 0  # the game's player_epoch the chat memory belongs to
    _chat_game: int = 0  # the game's games_started the chat memory belongs to
    # The person's chat and name asks waiting for the slot, oldest first. A
    # person's ask takes the slot from a pending reaction; a reaction never
    # waits (the game asks for none while the slot is taken: game.chat_busy).
    _chat_queue: list = field(default_factory=list)
    _follows: int = 0  # nudges of the board followed this session
    board_store: Path | None = None  # board_follow.json, written on every follow; None: not kept
    _follow_why: str = ""  # the last "board not followed" reason logged
    _fallback_said: bool = False  # the last chat line was the canned fallback
    _follow_logged: set = field(default_factory=set)  # reasons logged since the board was last followed or back
    _board_refused_since: float | None = None
    _board_refused_said: bool = False  # BOARD_TOO_FAR/NOT_FLAT said in this moved spell

    def moving(self) -> bool:
        return self.worker is not None and self.worker.is_alive()

    def _start(self, job: Callable[[], ArmResult], what: str) -> None:
        if self.moving():
            self.log(f"arm busy: dropping {what}")
            self.results.put(ArmResult(what, False, "the arm was busy"))
            return
        self.arm.stop.clear()
        if hasattr(self.arm, "step"):
            self.arm.step = ""  # the last job's last move must not narrow this one's hand guard
        self._mid_hits = 0  # nor its hits count toward this one's MIDMOVE_HOLD_FRAMES

        def run() -> None:
            try:
                r = job()
            except Exception as e:
                # Whether a cube is in the fingers is the arm's own state, not a guess.
                r = ArmResult(what, False, f"crashed: {e}", holding=bool(getattr(self.arm, "holding", False)))
            self._arm_free_at = self.clock()  # time.monotonic, as the camera's capture times
            self.results.put(r)

        self.worker = threading.Thread(target=run, daemon=True)
        self.worker.start()

    def _hand_now(self, now: float) -> bool:
        """A hand seen over the board within START_HAND_S, or fewer than
        HAND_CLEAR_FRAMES board frames without one since (a frame that misses
        it, or only one cell covered, does not release a motion alone)."""
        return now - self.game.hand_seen_at < START_HAND_S or self._hand_clear_frames < HAND_CLEAR_FRAMES

    def _held(self, a: Action) -> bool:
        """True when the guard holds motion `a` back (it starts once clear)."""
        if self.monitor is None:
            return False
        now = self.clock()
        lvl, why = self.monitor.level(now)
        if lvl is not safety.Level.HALT and not isinstance(a, Retreat) and self._hand_now(now):
            # A motion never starts into a hand over the board; quietly, and
            # only while it is there (no latch: an idle hand trips nothing else).
            self.deferred = a
            if self._guard_said != "hand":
                self._guard_said = "hand"
                self.log(f"guard: holding {type(a).__name__.lower()}: a hand over the board")
            return True
        if lvl is safety.Level.HALT:
            self.deferred = a
            if why != self._guard_said:
                self._guard_said = why
                self.log(f"guard: holding {type(a).__name__.lower()}: {why}")
                self._say(guard_wait_line(why), emotion="waiting")
            return True
        self.arm.scale = self.monitor.speed(now)
        return False

    def execute(self, a: Action) -> None:
        if isinstance(a, (Place, Gesture, Retreat, ClearCube, KnockOff, Home)) and not self.moving() and self._held(a):
            if isinstance(a, ClearCube):
                # Waiting on a square: still under the guard; when it lets
                # this clear go, recheck_clear sends the arm home first.
                self.game.park_held()
            return
        if isinstance(a, Point):
            self._point(a)
            return
        if isinstance(a, Chat):
            self._ask(a)
        elif isinstance(a, Remember):
            self._remember(a.profile)
        elif isinstance(a, Say):
            self.log(f"{a.who}: {a.text}")
            if a.who == "roberto":
                self.game.spoke(self.clock(), a.text)
                if a.kind and self.speech_tag is not None:
                    self.speech_tag(a.text, a.kind)  # read by the voice's next speak
            self.hub.say(a.text, emotion=a.emotion, who=a.who)
        elif isinstance(a, Log):
            self.log(a.text)
        elif isinstance(a, Halt):
            self._halt_for(a)
        elif isinstance(a, Place):
            self._place(a)
        elif isinstance(a, Gesture):
            self._gesture(a)
        elif isinstance(a, ClearCube):
            self._clear_cube(a)
        elif isinstance(a, KnockOff):
            self._knock_off(a)
        elif isinstance(a, Home):
            self._home(a)
        elif isinstance(a, Retreat):
            self._retreat()

    def _place(self, a: Place) -> None:
        sq = self.pick_square()
        holding = bool(getattr(self.arm, "holding", False)) or self.game.holding
        if sq is None and not holding:
            # Never None to the arm: no cube anywhere, the game waits for one.
            self.run_actions(self.game.no_cube(self.clock()))
            return
        # Named as the job really starts (after the guard, with a cube): the
        # line overlaps the motion.
        self.run_actions(self.game.announce(a.cell, self.clock()))
        self._target_cell, self._target_square = a.cell, None if holding else sq
        self._job_speed()
        self._start(lambda: self.arm.place(a.cell, None if holding else sq), "place")

    def _gesture(self, a: Gesture) -> None:
        if self.game.holding or getattr(self.arm, "holding", False):
            self.log(f"gesture {a.name} dropped: a cube in my gripper")
            if self.game.busy == "gesture":
                self.game.busy, self.game.arm = None, self.game.arm_idle
            return
        if self.moving():
            # A second job would get a fake "busy" result and free the
            # game while the first still runs: drop it, nothing is sent.
            self.log(f"gesture {a.name} dropped: the arm is moving")
            if self.game.busy == "gesture":
                self.game.busy, self.game.arm = None, self.game.arm_idle
            return
        self.log(f"gesture: {a.name}")
        self._target_cell = None  # a gesture is never judged mid-move
        self._start(lambda: self.arm.gesture(a.name), "gesture")

    def _clear_cube(self, a: ClearCube) -> None:
        # A guard hold can outlast the observation that scheduled the clear.
        c, acts = self.game.recheck_clear(a, self.clock())
        self.run_actions(acts)
        if c is not None:
            src = "the cube in the gripper" if c.cell == STOW_CELL else f"cell {c.cell}"
            if self._arm_free_at is not None:  # how long the arm stood since its last job (lab 2026-12-11)
                self.log(f"arm idle {self.clock() - self._arm_free_at:.2f} s before clear {src}")
            self.log(f"clear: {src} to Square {c.square + 1}")
            self._job_speed()
            self._target_cell = None if c.cell == STOW_CELL else c.cell
            self._target_square = c.square
            self._start(lambda: self.arm.clear(c.cell, c.square, park=c.park), "clear")

    def _knock_off(self, a: KnockOff) -> None:
        if self.moving() or self.game.holding or getattr(self.arm, "holding", False):
            why = "the arm is moving" if self.moving() else "a cube in my gripper"
            self.log(f"knock on cell {a.cell} dropped: {why}")
            if self.game.busy == "knock":  # a skip: the plain ragequit instead (_knock_result)
                self.run_actions(self.game.on_arm_done(ArmResult("knock", False, why, a.cell, skip=True), self.clock()))
            return
        # Said as the job really starts (after the guard): with the motion.
        self.run_actions(self.game.knock_started(self.clock()))
        self._job_speed()
        self._target_cell, self._target_square = a.cell, None  # the mid-move hand guard
        self._start(lambda: self.arm.knock_off(a.cell), "knock")

    def _home(self, a: Home) -> None:
        # Held by the guard as every motion (not by a palm or spoken wait,
        # which keep it from starting in the game); a halt stops it.
        self.log(f"arm: home from the square ({a.why})")
        self._target_cell = None
        self._start(lambda: replace(self.arm.retreat(), what="home"), "home")

    def _retreat(self) -> None:
        self._target_cell = None  # the retreat is never judged mid-move
        if self.live and not P.clear_halt(owner="roberto"):
            # Only Roberto's own halt (game or guard) is lifted here; one
            # set with `place.py halt` stays until `place.py clear-halt`.
            self.log("reset arm: another halt is set (place.py halt): run place.py clear-halt")
            self._say(OUTSIDE_HALT_LINE, emotion="sad")
            self.results.put(ArmResult("retreat", False, "halted from outside the game"))
            return
        self._start(self.arm.retreat, "retreat")

    def _point_why(self, now: float) -> str:
        """Why no point may start now ("" none): the arm idle at home with an
        empty gripper, the person's turn, no hold, no hand, the guard clear."""
        g = self.game
        if self.moving() or g.busy or now < self.settle_until:
            return "the arm is busy"
        if g.holding or getattr(self.arm, "holding", False):
            return "a cube in my gripper"
        if g.phase != "human" or g.pending is not None or g.arm in ("halted", "moving") or g.stop_unconfirmed:
            return f"not the person's turn with the arm idle ({g.phase})"
        if g.hold_why() or self._intrusion_why or self.deferred is not None:
            return "a hold or a hand over the board"
        if g.board_moved or g.board_settling:
            return "the board moved"
        if self.monitor is not None and self.monitor.level(now)[0] is not safety.Level.CLEAR:
            return "the guard holds"
        return ""

    def _point_step(self, now: float) -> None:
        """--point-gestures: one point per event (RobertoGame.point_due); a
        cheat's waits until the guard has been clear POINT_CLEAR_S."""
        clear = not self._intrusion_why and (
            self.monitor is None or self.monitor.level(now)[0] is safety.Level.CLEAR
        )
        if not clear:
            self._clear_since = None
        elif self._clear_since is None:
            self._clear_since = now
        g = self.game
        if g.point_due is None:
            return
        cell, wait, since = g.point_due
        if wait:
            if now - since > POINT_WAIT_S:
                g.point_due = None
                self.log(f"point at cell {cell} dropped: the board was not clear in time")
                return
            if self._clear_since is None or now - max(since, self._clear_since) < POINT_CLEAR_S:
                return
        g.point_due = None
        if why := self._point_why(now):
            self.log(f"point at cell {cell} skipped: {why}")
            return
        self.run_actions(g.start_point(cell))

    def _point(self, a: Point) -> None:
        """Checked again as the job starts: a refused point frees the game."""
        now, g = self.clock(), self.game
        guard = self.monitor is not None and self.monitor.level(now)[0] is not safety.Level.CLEAR
        why = (
            "the arm is moving" if self.moving()
            else "a cube in my gripper" if g.holding or getattr(self.arm, "holding", False)
            else "a hold or a hand over the board" if g.hold_why() or self._intrusion_why
            else "the board moved" if g.board_moved or g.board_settling
            else "the guard holds" if guard
            else "this arm cannot point" if not callable(getattr(self.arm, "point", None))
            else ""
        )  # fmt: skip
        if why:
            self.log(f"point at cell {a.cell} skipped: {why}")
            if g.busy == "point":
                g.busy, g.arm = None, g.arm_idle
            return
        if self.monitor is not None:
            self.arm.scale = self.monitor.speed(now)
        self._target_cell, self._target_square = a.cell, None  # judged mid-move like a placement
        self._start(lambda: self.arm.point(a.cell), "point")

    def _job_speed(self) -> None:
        """A placement or clear starts: the difficulty's speed, as it is now."""
        level, style = G.difficulty(self.game.level), self.game.style
        why = level if style == "normal" else f"{level}, {style}"
        self.arm.speed, self.arm.speed_why = speed_factor(level, P.speed_scale(), style), why
        self.arm.accel = arm_accel(level, style)

    def _say(self, line: str, emotion: str | None = None) -> None:
        """A line of the Runner's own, straight to the hub; the game hears of it
        (spoke), so nothing spontaneous follows on its heels."""
        self.log(f"roberto: {line}")  # in the log like the game's own lines
        self.game.spoke(self.clock(), line)
        self.hub.say(line, emotion=emotion)

    def _chat_drop_old_board(self) -> None:
        """New Game accepted (or play started): no memory and no answer about the old board."""
        self._chat_mem, self._chat_q = [], ""
        if self._chat_pending is not None and self._chat_pending[2].purpose != "name":
            self.log(f"chat: a new game: the pending {self._chat_pending[2].purpose} about the old one is dropped")
            self._chat_pending = None  # its late answer finds no match and is ignored
        self._chat_queue = [q for q in self._chat_queue if q.purpose == "name"]
        self._chat_busy()

    def _player_check(self) -> None:
        """Another player (or a new name): the chat starts afresh, with no memory
        of the last one's exchanges and no answer asked for them still to come."""
        if self.game.games_started != self._chat_game:  # a new game: no talk of the old board
            self._chat_game = self.game.games_started
            self._chat_drop_old_board()
        epoch = self.game.player_epoch
        if epoch == self._chat_epoch:
            return
        self._chat_epoch, self._chat_mem, self._chat_q = epoch, [], ""
        # The person's own questions are asked again with the new name; reactions
        # and name asks for the last player are dropped.
        queue = list(self._chat_queue)
        if self._chat_pending is not None and self._chat_pending[2].player_epoch != epoch:
            self.log(f"chat: the player changed: the pending {self._chat_pending[2].purpose} is asked again or dropped")
            queue.insert(0, self._chat_pending[2])
            self._chat_pending = None  # its late answer finds no match and is ignored
        self._chat_queue = [
            q if q.player_epoch == epoch else self.game.chat(q.text)
            for q in queue
            if q.player_epoch == epoch or q.purpose == "chat"
        ]
        self._chat_busy()

    def _chat_busy(self) -> None:
        """Tell the game whether the chat slot is taken (pending or queued)."""
        self.game.chat_busy = self._chat_pending is not None or bool(self._chat_queue)

    def _ask(self, a: Chat) -> None:
        """Start the model on an open question; the tick never waits for it.
        One at a time: a person's ask waits its turn (or takes the slot from a
        reaction), a reaction is skipped while the slot is taken."""
        self._player_check()
        if a.purpose == "react":
            if self._chat_pending is not None or self._chat_queue:
                self.log("chat: the person's question comes first, react skipped")
            else:
                self._chat_start(a)
            self._chat_busy()
            return
        pending = self._chat_pending
        if pending is not None and pending[2].purpose == "react":
            self.log(f"chat: the person's {a.purpose} goes first, the pending reaction is dropped")
            self._chat_pending = None  # its late answer finds no match and is ignored
            # Ollama still finishes it first: the next ask's clock starts that much later.
            self._chat_grace = max(0.0, REACT_TIMEOUT_S - (self.clock() - pending[1]))
        if a.purpose == "name":  # never answered "" for a busy slot; the latest name ask counts
            self._chat_queue = [q for q in self._chat_queue if q.purpose != "name"]
            if len(self._chat_queue) >= CHAT_QUEUE_MAX:
                self.log("chat: the oldest waiting question makes room for the name")
                self._chat_queue.pop(0)
        if len(self._chat_queue) >= CHAT_QUEUE_MAX:
            self.log(f"chat: {CHAT_QUEUE_MAX} questions already waiting, {a.purpose} skipped")
        else:
            self._chat_queue.append(a)
        self._chat_next()

    def _chat_next(self) -> None:
        """The slot is free: start the oldest waiting ask."""
        if self._chat_pending is None and self._chat_queue:
            self._chat_start(self._chat_queue.pop(0))
        self._chat_busy()

    def _chat_start(self, a: Chat) -> None:
        if self.chat is None:
            self._chat_done("", a)
            return
        # The static persona first (the warm-up caches it), the live facts after.
        system = NAME_PROMPT if a.purpose == "name" else f"{CHAT_PERSONA}\n{a.context}"
        if a.purpose == "chat":
            self._chat_q = a.text
            self._turn_asked(a)
            if self._chat_mem:
                system += "\nEarlier: " + " ".join(f"Person: {q} You: {r}" for q, r in self._chat_mem) + "."
        self._chat_seq += 1
        cid, ask = self._chat_seq, self.chat
        self._chat_pending = (cid, self.clock() + self._chat_grace, a)
        self._chat_grace = 0.0
        cap = CHAT_MAX_TOKENS if a.purpose == "chat" else REACT_MAX_TOKENS

        def run() -> None:
            t0 = time.monotonic()
            try:
                r = ask(a.text, system, max_tokens=cap) if self.chat_takes_tokens else ask(a.text, system)
            except Exception as e:
                self.log(f"chat: model failed: {e}")
                r = ""
            self.chat_results.put((cid, r, (time.monotonic() - t0) * 1000))

        threading.Thread(target=run, daemon=True).start()

    def _chat_step(self, now: float) -> None:
        """Say the model's answer, or the canned line once it is too late."""
        self._player_check()
        while not self.chat_results.empty():
            cid, reply, ms = self.chat_results.get()
            if self._chat_pending is None or cid != self._chat_pending[0]:
                continue  # came after its deadline: already answered
            _, _, a = self._chat_pending
            self._chat_pending = None
            self._turn_llm(a, f"{ms:.0f}ms")
            self._chat_done(reply, a)
        if self._chat_pending is not None:
            _, t0, a = self._chat_pending
            limit = REACT_TIMEOUT_S if a.purpose == "react" else CHAT_TIMEOUT_S
            if now - t0 >= limit:
                self._chat_pending = None
                self.log(f"chat: no answer within {limit} s")
                self._turn_llm(a, f">{limit * 1000:.0f}ms")
                self._chat_done("", a)
        self._player_check()  # an answer may have changed the player: the next ask is for the new one
        self._chat_next()

    def _turn_asked(self, a: Chat) -> None:
        """The model is asked about the person's voice line: only then does
        that turn get timed (a line answered by a rule leaves nothing behind)."""
        with self._turn_lock:
            t = self._turn
            if a.purpose == "chat" and t is not None and t.get("text") == a.text.strip().lower():
                t["asked"] = True

    def _turn_llm(self, a: Chat, ms: str) -> None:
        with self._turn_lock:
            t = self._turn
            if a.purpose == "chat" and t is not None and t.get("asked") and "llm" not in t:
                t["llm"] = ms

    def _turn_said(self, line: str) -> None:
        """The answer to the person's voice line is said: log its timing now,
        or when its audio starts (turn_heard)."""
        with self._turn_lock:
            t = self._turn
            if t is None or "llm" not in t:
                return
            t["line"] = line
            if self.tts_timed:
                return
            self._turn = None
        self._turn_log(t, "-")

    def turn_heard(self, text: str, ms: float) -> None:
        """KokoroVoice.on_heard (the voice thread): `text`'s audio started `ms` after it was said."""
        with self._turn_lock:
            t = self._turn
            if t is None or t.get("line") != text:
                return
            self._turn = None
        self._turn_log(t, f"{ms:.0f}ms")

    def _turn_log(self, t: dict, tts: str) -> None:
        stt = f"{t['stt']}ms" if isinstance(t.get("stt"), (int, float)) else "?"
        self.log(f"[turn timing] stt={stt} llm={t.get('llm', '?')} tts={tts}")

    def _chat_done(self, reply: str, a: Chat) -> None:
        if a.player_epoch != self.game.player_epoch:
            self.log(f"chat: the {a.purpose} answer for the last player is dropped")
            return
        if a.purpose == "name":
            self.run_actions(self.game.on_name_reply(reply, self.clock()))
            return
        if a.purpose == "react":
            self.run_actions(self.game.on_react_reply(reply, a, self.clock()))
            return
        self._chat_say(reply, a.human_turn, a)

    def _chat_say(self, reply: str, human_turn: bool, ask: Chat | None = None) -> None:
        name = self.game.name
        turn_line = CHAT_FALLBACK_TURN.format(who=name or "X")
        if reply and not chat_reply_ok(reply):
            self.log(f"chat: model reply not said (board art or a move claim): {reply[:80]!r}")
            reply = ""
            turn_line = CHAT_TURN_PROMPT.format(n=f", {name}" if name else "")
        if reply and ask is not None and (why := self.game.ungrounded(reply, ask)):
            self.log(f"chat: model reply not said ({why}): {reply[:80]!r}")
            reply = ""
        refused = not chat_line(reply)
        if refused and ask is not None and not ask.text.rstrip().endswith("?") and self._fallback_said:
            # A refused reply to talk that asked nothing: silence, not "Fair enough!"
            # again (lab 2026-12-12: eleven in one run). One fallback until a real answer.
            self.log("chat: no line (the reply was refused and nothing was asked)")
            with self._turn_lock:
                self._turn = None
            return
        self._fallback_said = refused
        line = chat_line(reply) or (turn_line if human_turn else CHAT_FALLBACK)
        self._turn_said(line)
        if reply and self._chat_q:
            self._chat_mem = [*self._chat_mem, (self._chat_q, line)][-CHAT_MEMORY:]
        self._say(line)
        if reply:  # the model's own answer, not a canned line
            self.run_actions(self.game.answer_gesture(reply, line, self.clock()))

    def _remember(self, profile: dict | None) -> None:
        if self.memory_path is None:
            return
        try:
            save_player(self.memory_path, profile)
        except OSError as e:
            self.log(f"player memory not saved: {e}")
            return
        self.log(f"player memory: {profile['name'] if profile else 'cleared'}")

    def staging(self) -> list[bool] | None:
        """Which staging squares the board camera sees a black cube on; None
        without a camera that counts them (--sim)."""
        n = getattr(self.vision, "staging_squares", None)
        if self.vision is None or n is None:
            return None
        return [bool(self.vision.has_staged_cube(i)) for i in range(n)]

    def pick_square(self) -> int | None:
        """The staging square to pick from: the lowest-numbered one the camera
        sees a cube on (Square 1 first). None: no cube waiting. Without a
        camera (--sim) Square 1."""
        if self.vision is None or not hasattr(self.vision, "staging_squares"):
            return 0
        for i in range(self.vision.staging_squares):
            if self.vision.has_staged_cube(i):
                return i
        return None

    def run_actions(self, acts: list[Action]) -> None:
        for a in acts:
            self.execute(a)
        self.warm_voice()

    def warm_voice(self) -> None:
        """Cache the canned lines in the background (warm_lines): name-free on
        disk at start-up and for a new style (its speed), named in memory only
        once a name or title is known."""
        if self.warm_lines is None:
            return
        n, name, style = self.game._n(), self.game.name, self.game.style
        was = self._warmed_for
        if was == (n, name, style):
            return
        self._warmed_for = (n, name, style)
        if was is None or was[2] != style:
            self.warm_lines(canned_lines(), True)
        if n or name:
            self.warm_lines(canned_lines(n, name), False)  # a visitor's name never goes to disk

    def _command(self, cmd: dict, now: float) -> None:
        if self.world is not None and cmd.get("cmd") == "set_cell":
            # --sim: the UI is the person's hand on the board, seen by the camera
            i, m = int(cmd.get("cell", -1)), str(cmd.get("mark") or "")
            if 0 <= i <= 8 and m in (HUMAN, ROBOT, EMPTY):
                self.world.board[i] = m
            return
        name = cmd.get("cmd")
        said = str(cmd.get("text", "")).strip().lower()
        if name == "voice":  # [turn timing] starts here (stt_ms: the page's local speech)
            with self._turn_lock:
                self._turn = {"stt": cmd.get("stt_ms"), "text": said}
        # A spoken Reset arm ("continue" while halted) is Reset arm here too:
        # the held motion dropped, the reference re-taken after the retreat.
        # voice_reset_wanted is what on_voice checks first after a stop word
        # (which it excludes), so both agree.
        reset = name == "reset_arm" or (name == "voice" and self.game.voice_reset_wanted(said))
        fresh = name == "new_game" or (name == "voice" and command_heard(VOICE_NEW, said))
        # Reset arm only re-takes the empty board when no piece is on record:
        # mid-game the cubes on the board would become background.
        if reset and not any(self.game.board) and not self.game.tidying():
            fresh = True
        if fresh and not reset and not self.game.busy:
            self._chat_drop_old_board()  # New Game may wait for clearing or stock: the old board is gone now
        if fresh or reset:
            # A motion the guard holds would start by itself once clear and
            # the game refuses both commands while busy: drop it first.
            self._cancel_hold("reset_arm" if reset else str(name))
        text = said
        tidying = self.game.tidying()
        if name == "board_clear" or (name in ("voice", "say") and board_clear_said(text)):
            has_ref = self.vision is not None and hasattr(self.vision, "reset_reference")
            clear = not any(self.game.board) and not tidying  # never over his cubes still on the board
            self.force_ref = has_ref and clear
            if self.world is not None and clear and not self.moving():
                self.world.board = G.empty_board()  # --sim: the person cleared the board
        if fresh and self.vision is not None and hasattr(self.vision, "reset_reference"):
            self.refresh_ref, self.refresh_why = True, "reset_arm" if reset else str(name)
            self._kept_why = ""  # a new New Game says why the reference is kept again
            if not reset and not tidying and self._ref_ok(now):
                self._refresh()  # Reset arm: only once the retreat is done (step)
        acts = self.game.on_command(cmd, now)
        if reset and not any(isinstance(a, Retreat) for a in acts) and self.refresh_why == "reset_arm":
            self.refresh_ref = False  # refused (palm up, busy, stop unconfirmed): no retreat, no re-take
        self.run_actions(acts)
        if self.refresh_ref and not self._waiting_clear() and not self.game.tidying() and not reset:
            self.refresh_ref = False  # the game started anyway: do not retry into it

    def _ref_ok(self, now: float) -> bool:
        """A frame may become the empty-board reference: the arm idle at home
        (no job, no settle, no fault or halt) and the guard clear."""
        if self.moving() or now < self.settle_until:
            return False
        g = self.game
        if g.busy or g.phase == "fault" or g.arm in ("halted", "moving"):
            return False
        if now - g.hand_seen_at < REF_HAND_CLEAR_S:  # a retake or follow must not capture a hand in the frame
            return False
        return self.monitor is None or self.monitor.level(now)[0] is not safety.Level.HALT

    def follow_board(self, total: Any) -> str:
        """BoardVision.follow_check: the camera is about to follow a nudged
        board; the arm's targets move first (UrArm.follow_board, `total` is
        the board's shift from its start-up pose). Only with the arm idle at
        home and the guard clear, never during a job. "" when done (nothing to
        move with a simulated arm), else why not: the camera then keeps the
        old pose and the board reads moved."""
        if not self._ref_ok(self.clock()):
            return "the arm is not idle at home, or the guard holds"
        follow = getattr(self.arm, "follow_board", None)
        return "" if follow is None else str(follow(total))

    def _followed(self, r: Any) -> None:
        """The camera followed a nudge (vision_state.Reanchor): logged."""
        self._follows += 1
        st, tot = r.step, r.total
        off = getattr(self.arm, "board_offset", None)
        if callable(off):
            dx, dy, dyaw = off()
            arm = (
                f"; arm targets ({dx * 1000:+.1f}, {dy * 1000:+.1f}) mm, {dyaw:+.2f} deg "
                "from lab.json in the robot frame, Z unchanged"
            )
        else:
            arm = "; no arm targets to move (simulated arm)"
        self.log(
            f"board followed: {st.distance * 1000:.1f} mm, {math.degrees(st.dyaw):+.2f} deg "
            f"since the last place; {tot.distance * 1000:.1f} mm, "
            f"{math.degrees(tot.dyaw):+.2f} deg from the start-up place{arm}"
        )
        poses = getattr(self.vision, "board_poses", None)
        if self.board_store is not None and callable(poses):
            lab, now = poses()
            try:
                save_board_follow(self.board_store, lab, now, touch=board_touch(getattr(self.arm, "s_lab", None)))
            except OSError as e:
                # A restart then finds the board off both saved poses and refuses.
                self.log(f"board follow file not written ({self.board_store}): {e}")

    def board_offset_line(self) -> str:
        """The board's offset from its lab.json place, for the terminal at exit."""
        shift = getattr(self.vision, "board_shift", None)
        if not callable(shift):
            return "board offset at exit: no board camera"
        out = f"board offset at exit: {_shift_text(shift())} from the lab.json place (board axes)"
        off = getattr(self.arm, "board_offset", None)
        if callable(off):
            dx, dy, dyaw = off()
            out += f"; arm targets ({dx * 1000:+.1f}, {dy * 1000:+.1f}) mm, {dyaw:+.2f} deg in the robot frame"
        return out

    def _board_offset(self) -> dict | None:
        """"board_offset" for the UI: None until a nudge was followed; then
        the board's shift from its start-up place (board axes, mm and deg),
        the arm's from lab.json (robot frame) and how many nudges."""
        shift = getattr(self.vision, "board_shift", None)
        if not callable(shift):
            return None
        tot = shift()
        if not self._follows and tot.distance == 0.0 and tot.dyaw == 0.0:
            return None  # never followed, no restored offset
        out = {
            "mm": round(tot.distance * 1000, 1),
            "dx_mm": round(tot.dx * 1000, 1),
            "dy_mm": round(tot.dy * 1000, 1),
            "deg": round(math.degrees(tot.dyaw), 2),
            "count": self._follows,
        }
        off = getattr(self.arm, "board_offset", None)
        if callable(off):
            dx, dy, dyaw = off()
            out |= {"arm_dx_mm": round(dx * 1000, 1), "arm_dy_mm": round(dy * 1000, 1), "arm_deg": round(dyaw, 2)}
        return out

    def _waiting_clear(self) -> bool:
        return self.game.phase == "idle" and self.game._wait_clear

    def _refresh(self) -> None:
        """Re-take the empty-board reference from the current frame."""
        frame = self.grab() if self.grab is not None else None
        if frame is None:
            return
        if self.vision.reset_reference(frame):
            self.refresh_ref = False
            self._kept_why = ""
            # The old readings were against the stale reference.
            self.game.observed, self.game.seen = None, None
            self.game.wait_ref = False
            self.log("board reference re-taken from the current frame")
        elif (why := str(self.vision.reset_refused)) != self._kept_why:
            self._kept_why = why  # tried every frame: said when the reason changes
            self.log(f"board reference kept: {why}")

    def _force_refresh(self, frame: Any, now: float) -> None:
        """The person says the board is clear: the reference from this frame,
        even over a cell the camera thinks is occupied (a ghost)."""
        self.force_ref = False
        if any(self.game.board) or self.game.tidying():
            self.log("board clear ignored: pieces on record or still putting my cubes away")
            return
        if not self._ref_ok(now):
            self.log("board clear ignored: the arm is not idle at home, or the guard holds")
            return
        if not self.vision.reset_reference(frame, force=True):
            self.log(f"board reference not re-taken: {self.vision.reset_refused}")
            cells = list(getattr(self.vision, "reset_occupied", []) or [])
            if cells:  # a sure cube: the person is told where
                line = STILL_CUBE_LINE if len(cells) == 1 else STILL_CUBES_LINE
                self._say(line.format(cells=cells_name(cells)), emotion="waiting")
            return
        self.refresh_ref, self._kept_why = False, ""
        self.game.observed, self.game.seen = None, None
        self.log("board reference re-taken: the person says the board is clear")
        self.run_actions(self.game.board_cleared(now))

    def step(self) -> None:
        now = self.clock()
        self._drain_commands(now)
        self._chat_step(now)
        while not self.results.empty():
            self._apply_result(self.results.get(), now)
        busy = self.moving() or now < self.settle_until
        if self.world is not None:
            if not busy:
                self.run_actions(self.game.on_vision(self.world.board, self.world.staged, True, now))
        elif self.vision is not None and self.grab is not None:
            self._refresh_if_idle(now, busy)
            frame = self.grab()
            stale = self._stale_after_clear()
            if frame is not None and self.force_ref and not busy:
                self._force_refresh(frame, now)
            if frame is not None:
                self._process_frame(frame, now, busy, stale)
        self._guard(now)
        self._poll_person(now)
        self._point_step(now)
        self.run_actions(self.game.tick(now))
        self._publish_state(now)

    def _drain_commands(self, now: float) -> None:
        spent = time.monotonic() + STEP_COMMANDS_S  # the rest wait: the camera and guard run every tick
        for _ in range(STEP_COMMANDS_MAX):
            if (cmd := self.hub.next_command(timeout=0.0)) is None:
                break
            self._command(cmd, now)
            if time.monotonic() > spent:
                break

    def _apply_result(self, r: ArmResult, now: float) -> None:
        if r.what == "place" and r.ok:
            self.settle_until = now + SETTLE_S
            if self.world is not None and r.cell is not None:
                self.world.board[r.cell] = ROBOT
        if r.what in ("clear", "home"):
            if r.parked:
                # A parked arm can continue once the guard sees a post-release frame.
                self._frame_after = self._arm_free_at
            else:
                self.settle_until = now + SETTLE_S  # the arm's shadow and the square's debounce
            if self.world is not None and r.ok and r.cell is not None:
                if r.cell != STOW_CELL:  # a held cube left no cell
                    self.world.board[r.cell] = EMPTY  # --sim: the cube went to a square
                self.world.staged = True
        if r.what == "knock":
            self.settle_until = now + SETTLE_S
            if self.world is not None and r.ok and r.cell is not None:
                self.world.board[r.cell] = EMPTY  # --sim: pushed off the sheet
        self.run_actions(self.game.on_arm_done(r, now))

    def _refresh_if_idle(self, now: float, busy: bool) -> None:
        if self.refresh_ref and not busy and not self.game.tidying() and self._ref_ok(now):
            # An occupied reference would make the remaining cubes invisible.
            after_reset = self.refresh_why == "reset_arm" and not any(self.game.board)
            if self._waiting_clear() or after_reset:
                self._refresh()
                if after_reset and not self._waiting_clear():
                    self.refresh_ref = False  # one try, then the game goes on
            else:
                self.refresh_ref = False

    def _stale_after_clear(self) -> bool:
        stale = False
        if self._frame_after is not None and self.grab_stamp is not None:
            st = self.grab_stamp()
            stale = st is None or st[1] <= self._frame_after  # captured before the parked clear ended
            if not stale:
                self._frame_after = None
        return stale

    def _prepare_vision(self, now: float) -> None:
        # Red X, black O: the camera reads a cube's colour; the board
        # of record and the mover give the mark when it is unsure.
        expect = getattr(self.vision, "set_expected", None)
        if expect is not None:
            mover = ROBOT if self.game.turn() == "robot" else HUMAN
            expect(self.game.expected_board(), mover)
        follow_ok = getattr(self.vision, "set_follow_ok", None)
        if follow_ok is not None:
            # A nudged board is followed only with the arm idle at
            # home and the guard clear, the whole settle time.
            follow_ok(self._ref_ok(now))

    def _report_follow(self, vf: VisionFrame, now: float) -> None:
        if (r := getattr(vf, "reanchored", None)) is not None:
            self._followed(r)
        why = getattr(self.vision, "follow_why", "")
        if isinstance(why, str) and why != self._follow_why:
            # Camera jitter changes the distance in otherwise identical messages.
            key = re.sub(r"[\d.+-]+", "#", why)
            if not why:
                self._follow_logged.clear()
            elif key not in self._follow_logged:
                self._follow_logged.add(key)
                self.log(f"board not followed: {why}")
            self._follow_why = why
        line, self._board_refused_since = board_refusal_due(
            why if isinstance(why, str) else "", now, self._board_refused_since
        )
        if not self.game.board_moved:
            self._board_refused_said = False
        elif line and not self._board_refused_said:
            self._board_refused_said = True
            self._say(line, emotion="confused")

    def _observe_guard(self, vf: VisionFrame, now: float, busy: bool) -> None:
        stamp = self.grab_stamp() if self.grab_stamp is not None else None
        if self.monitor is not None and (stamp is None or stamp[0] != self._guard_seq):
            # Each captured frame once, at its capture time: a cached one is no news.
            self._guard_seq = stamp[0] if stamp else None
            self.monitor.observe(
                safety.Observation(
                    stamp[1] if stamp else now,
                    "micro",
                    ok=bool(getattr(vf, "valid", True)),
                    intrusion=self._intrusion(vf, busy),
                )
            )

    def _process_frame(self, frame: Any, now: float, busy: bool, stale: bool) -> None:
        self._prepare_vision(now)
        vf = self.vision.observe(frame)
        # Clear destinations must reflect the same observation as the board.
        self.game.staged_squares = self.staging()
        free = getattr(self.vision, "free_squares", None)
        self.game.free_squares = list(free()) if callable(free) else None
        self._report_follow(vf, now)
        shifting = bool(getattr(vf, "board_shifting", False))
        self.game.board_settling = shifting
        moved = bool(getattr(vf, "board_moved", False))
        self.run_actions(self.game.on_board_moved(moved))
        self._board_moved_halt(moved)
        self._observe_guard(vf, now, busy)
        if self.render is not None and self.encode is not None:
            jpg = self.encode(self.render(frame, vf))
            if jpg:
                self.hub.publish_frame(jpg)
        # A cube over a cell line (vision_state stray), unless a hand is over the board.
        # Kept while no frame comes; a hand or a bad frame clears it (the hold restarts).
        ok = bool(getattr(vf, "valid", True)) and not self._intrusion_why and not moved and not shifting
        self.game.stray_cells = tuple(getattr(vf, "stray", ())) if ok else ()  # fakes may lack it
        if not busy and not moved and not shifting and not stale:
            # A moved board reads every cell against the old pose.
            staged = self.pick_square() is not None
            self.run_actions(self.game.on_vision(vf.board, staged, vf.stable, now))
        self._board_resume(now, vf, moved, shifting)

    def _poll_person(self, now: float) -> None:
        self.game.presence_live = self.person is not None
        self.game.age_live = getattr(self.person, "age", None) is not None
        self._present = bool(self.person.present) if self.person is not None else False
        self.game.person_present = self._present
        if self.person is not None:
            for e in self.person.poll():
                self.run_actions(self.game.on_person(e, now))
            gone = getattr(self.person, "player_gone_s", None)
            if callable(gone):  # the away hold, and the halt mid-motion (AWAY_*)
                self.run_actions(self.game.on_player_gone(gone(), now, self.moving()))
        if self.game.presence_live:
            self.run_actions(self.game.on_presence(self._present, now))

    def _publish_state(self, now: float) -> None:
        extra: dict = self._ui_staging()
        extra["board_offset"] = self._board_offset()
        if self.person_debug:
            extra["person_debug"] = self.person.telemetry() if self.person is not None else None
        self.hub.publish_state(**self.game.state(), **self._guard_state(now), **extra)

    def _board_moved_halt(self, moved: bool) -> None:
        """The board moved under a running placement or clear (lab
        2026-12-09: a clear ran to the end on the old targets): halt it.
        Only on a confirmed displacement: BoardWatch's debounced `moved`
        (MOVED_MARKERS cards off pose for MOVED_S) and, in this frame, more
        cards displaced than in place. Cards hidden by the arm decide nothing."""
        if not moved or not self.moving() or self.game.busy not in ("place", "clear", "knock", "point"):
            return
        watch = getattr(self.vision, "watch", None)
        last = getattr(watch, "last", None)
        if not (isinstance(last, tuple) and len(last) == 2):
            return
        good, bad = last  # BoardWatch.decide: (cards in place, cards displaced)
        if bad < MOVED_HALT_CARDS or bad <= good:
            return
        if self._board_halt_job is self.worker:  # once per motion
            return
        self._board_halt_job = self.worker
        line = BOARD_MOVED_RESUME_HALT_LINE if self.board_resume else BOARD_MOVED_HALT_LINE
        self._halt_for(Halt("the board moved under the arm", line))
        self._resume_pending = self.board_resume and bool(self.game.halt_line)
        self._board_back_at = None

    def _arm_resume(self) -> None:
        """--auto-resume: this halt's motion may be reset by _board_resume."""
        self._board_halt_job, self._resume_pending = self.worker, True
        self._board_back_at = None

    def _board_resume(self, now: float, vf: VisionFrame, moved: bool, shifting: bool) -> None:
        """--board-moved-resume: after a board-moved halt, Reset arm by itself once
        every fresh frame for BOARD_RESUME_S shows all cards in place, none off,
        no hand, palm or wait. Anything else (another halt, a manual reset, a
        new job) drops it; a gap or an unsure frame restarts the window."""
        if not self._resume_pending:
            return
        g = self.game
        if self.moving() or g.busy:
            if self.worker is not self._board_halt_job:  # a manual reset or a new job
                self._resume_pending = False
            self._board_back_at = None
            return
        if g.arm != "halted" or g.stop_unconfirmed:
            self._resume_pending, self._board_back_at = False, None
            return
        stamp = self.grab_stamp() if self.grab_stamp is not None else None
        if not stamp:  # no capture time: no evidence, Reset arm stays manual
            self._board_back_at = None
            return
        seq, cap = stamp
        if self._resume_seen is not None and seq == self._resume_seen[0]:
            return  # a cached frame is no news
        clear = self._resume_clear(now, vf, moved, shifting)
        self._update_resume_window(seq, cap, clear, now)

    def _resume_clear(self, now: float, vf: VisionFrame, moved: bool, shifting: bool) -> bool:
        g = self.game
        watch = getattr(self.vision, "watch", None)
        last = getattr(watch, "last", None)
        need = getattr(watch, "min_markers", 3)
        cards = isinstance(last, tuple) and len(last) == 2
        in_place = cards and last[1] == 0 and last[0] >= need and not moved and not shifting and not g.board_moved
        # Left in a new place: all four cards seen; at home the follow rules decide.
        errs = getattr(watch, "errs", None)
        errs = dict(errs) if isinstance(errs, dict) else {}
        prev, self._resume_errs = self._resume_errs, errs
        still = len(errs) >= BOARD_CARDS and prev.keys() == errs.keys() and all(
            abs(errs[k] - prev[k]) <= STILL_PX for k in errs
        )
        elsewhere = cards and last[0] + last[1] >= BOARD_CARDS and still
        lvl = self.monitor.level(now)[0] if self.monitor is not None else None
        return (
            (in_place or elsewhere) and bool(getattr(vf, "valid", True))
            and not self._intrusion_why and not g.hold_why() and lvl in (None, safety.Level.CLEAR)
        )  # fmt: skip

    def _update_resume_window(self, seq: int, cap: float, clear: bool, now: float) -> None:
        gap = self._resume_seen is not None and cap - self._resume_seen[1] > RESUME_GAP_S
        self._resume_seen = (seq, cap)
        if not clear or gap:
            self._board_back_at = None if not clear else cap
            return
        if self._board_back_at is None:
            self._board_back_at = cap
            return
        if cap - self._board_back_at < BOARD_RESUME_S:
            return
        self._resume_pending, self._board_back_at = False, None
        self.log("nothing over the board: Reset arm by itself")
        self._say(BOARD_RESUME_LINE, emotion="happy")
        self.run_actions(self.game.on_command({"cmd": "reset_arm"}, now))

    def _intrusion(self, vf: VisionFrame, busy: bool) -> bool:
        """An idle reach delays the next move; only a moving arm can trigger a halt."""
        cells = getattr(vf, "cells", None) or []
        off = reaching_cells(cells) if len(cells) == 9 else []
        why = ""
        moved = bool(getattr(vf, "board_moved", False)) or bool(getattr(vf, "board_shifting", False))
        if not busy and not moved:
            if bool(getattr(vf, "occluded", False)):
                why = "a sweep over the board"
            elif len(off) >= REACH_CELLS:
                why = f"a hand over cells {off}"
        elif busy and self.midmove_xy is not None and self._target_cell is not None and self.moving():
            why = self._moving_reach(off, self._target_cell, *self.midmove_xy)
        if why and busy and why != self._intrusion_why:
            self.log(f"board guard: {why}")
        self._intrusion_why = why
        if why:
            self.game.hand_seen_at = self.clock()
            self._hand_clear_frames = 0
        else:
            self._hand_clear_frames += 1
        return bool(why) and busy

    def _moving_reach(
        self, off: list[int], target: int, cells_xy: list[tuple[float, float]], squares_xy: list[tuple[float, float]]
    ) -> str:
        shadow = self._motion_shadow(target, cells_xy, squares_xy)
        seen = [j for j in off if j not in shadow]
        self._mid_hits = self._mid_hits + 1 if seen else 0
        diag = (id(self.worker), tuple(off), tuple(seen))
        if off and diag != self._mid_diag:
            self._mid_diag = diag
            self.log(f"mid-move guard: cells changed {off}, off the arm's path {seen}, path and shadow {sorted(shadow)}")
        if len(seen) >= REACH_CELLS or self._mid_hits >= MIDMOVE_HOLD_FRAMES:
            return f"a hand over cells {seen}, off the arm's path, during the move"
        return ""

    def _motion_shadow(
        self, target: int, cells_xy: list[tuple[float, float]], squares_xy: list[tuple[float, float]]
    ) -> set[int]:
        sq = self._target_square
        via = squares_xy[sq] if sq is not None and 0 <= sq < len(squares_xy) else None
        if self.game.busy == "knock":
            via = cells_xy[board_frame.inner_neighbour(target)]
        elif via is None:
            via = HOME_XY
        path = job_path(cells_xy[target], via)
        step = str(getattr(self.arm, "step", "") or "")
        # Masking the entire path during release can hide every cell on the board.
        if self.game.busy == "clear" and step in ("home", "up from square", "release") and via is not None:
            path = job_path(via, None)
        elif self.game.busy == "place" and step == "release":
            path = job_path(cells_xy[target], None)
        shadow = arm_shadow(cells_xy, path)
        if self.game.busy == "knock" and step != P.KNOCK_PUSH_LABEL:
            # On approach the arm crosses the two rows nearest the base.
            shadow |= {0, 1, 2, 3, 4, 5}
        return shadow

    def _ui_staging(self) -> dict:
        """"staging" (a black cube on each staging square in use) and
        "next_square" (1-based, the square the next pick comes from; None: none)."""
        if self.world is not None:
            staged = bool(self.world.staged)
            return {"staging": [staged], "next_square": 1 if staged else None}
        sq = self.staging()
        if sq is None:
            return {"staging": [], "next_square": None}
        nxt = self.pick_square()
        return {"staging": sq, "next_square": None if nxt is None else nxt + 1}

    def _guard(self, now: float) -> None:
        if self.monitor is None:
            return
        lvl, why = self.monitor.level(now)
        if lvl is safety.Level.HALT:
            # Retried until the NUC confirms it: an unconfirmed halt is not one.
            retry = now - self._halt_tried_at >= HALT_RETRY_S
            if self.moving() and not self._guard_halted and retry:
                if not self._guard_stop_said:
                    self._guard_stop_said = True
                    self.log(f"guard: HALT during a motion: {why}")
                    # One line, said when the halt lands (no "Stop!" queued before "I've stopped").
                    self.game.halt_line = guard_stop_line(why)
                    self._resume_pending = False
                self._guard_halted = self.halt()
                hand = why == GUARD_INTRUSION_WHY and self.midmove_xy is not None and self._target_cell is not None
                if self._guard_halted and self.auto_resume and hand:
                    self.game.halt_line = RESUME_HALT_LINE
                    self._arm_resume()
                # From when the ssh call returned (it can block up to 10 s), so
                # the loop gets time for frames and commands between tries.
                self._halt_tried_at = self.clock()
            return
        self._guard_halted = False
        self._guard_stop_said = False
        self._halt_fail_said = False
        self._halt_tried_at = -1e9
        self._guard_said = ""
        self._release_deferred(now)

    def _release_deferred(self, now: float) -> None:
        if self.deferred is not None and not self.moving():
            if not isinstance(self.deferred, (Place, Retreat)) and self.game.hold_why():
                return  # a palm, a spoken wait or an absent player: it stays held
            if not isinstance(self.deferred, Retreat) and self._hand_now(now):
                return  # a hand still over the board
            a, self.deferred = self.deferred, None
            if isinstance(a, Place):
                self.run_actions(self.game.resume_held_place())
            else:
                self.log(f"guard: clear, starting {type(a).__name__.lower()}")
                self.execute(a)

    def _cancel_hold(self, why: str) -> None:
        """New Game or Reset arm while the guard holds a motion: drop it."""
        if self.deferred is None or self.moving():
            return
        a, self.deferred = self.deferred, None
        self.log(f"guard: {why} cancels the held {type(a).__name__.lower()}")
        held = {Place: "place", Gesture: "gesture", Retreat: "retreat", ClearCube: "clear", KnockOff: "knock",
                Home: "home"}.get(type(a))
        if held is not None and self.game.busy == held:
            self.game.busy, self.game.arm = None, self.game.arm_idle

    def _guard_state(self, now: float) -> dict:
        zone = "social" if self._present else "away"  # a face in view or not
        if self.monitor is None:
            return {"safety": "off", "safety_why": "", "zone": zone}
        lvl, why = self.monitor.level(now)
        return {"safety": str(lvl), "safety_why": why, "zone": zone}

    def _halt_for(self, a: Halt) -> None:
        """The game asks to stop the running motion (a spoken stop, an open
        palm, the player gone): halted, and the fault path says `a.line`."""
        self._resume_pending = False  # only the board-moved halt may arm it again
        if not self.moving():
            self.log(f"halt not needed ({a.why}): the arm is still")
            if a.still:  # the hold stays: say why
                self._say(a.still, emotion="waiting")
            return
        self.log(f"halting: {a.why}")
        palm = self.auto_resume and a.why == PALM_HALT_WHY
        self.game.halt_line = RESUME_HALT_LINE if palm else a.line
        if not self.halt():
            # HALT_FAILED_LINE was said (use the E-stop); the palm and the away
            # halt are asked again on the next step while their cause lasts.
            self.game.halt_line = ""
            self.game.halt_not_confirmed()
        elif palm:
            self._arm_resume()

    def halt(self) -> bool:
        """Halt a running motion. False when the NUC did not confirm it: the
        person at the E-stop is told, in the terminal and aloud in the UI."""
        if not self.moving():
            return True
        try:
            self.arm.halt()
        except P.HaltFailedError as e:
            self.log(f"HALT NOT CONFIRMED ({e}): use the E-stop")
            if not self._halt_fail_said:
                self._halt_fail_said = True
                self._say(HALT_FAILED_LINE, emotion="sad")
            return False
        self.log("halted the arm")
        return True


POINT_CLEAR_S = 1.0  # a cheat's point waits for the guard clear this long
POINT_WAIT_S = 10.0  # and is dropped after this


def spatial_guard(a: argparse.Namespace) -> safety.Monitor:  # noqa: ARG001
    """The Monitor: the board camera only. Presence comes from the person
    reader (mac/person.py) since 2026-11-27."""
    return safety.Monitor(("micro",))


def start_person_reader(a: argparse.Namespace, board_index: int | None = None) -> Any:
    """The person reader on the laptop camera, unless --no-person; None (and a
    line saying why) when there is no camera to use, when it would be the board
    camera (`board_index`), or when it fails to start: the game runs without."""
    if a.no_person:
        return None
    from mac import person as PR  # noqa: N812
    from mac import safety_eye as SE  # noqa: N812

    index = a.person_camera if a.person_camera is not None else PR.person_camera_index(SE.system_cameras())
    if index is None:
        print("no laptop camera found: playing without the person reader (--person-camera takes its index)")
        return None
    if index == board_index:
        print(f"camera {index} is the board camera: playing without the person reader")
        return None
    try:
        reader = PR.PersonReader(index, debug=a.person_debug, age=not a.no_age_style)
    except Exception as e:
        print(f"person reader failed to start ({e}): playing without it")
        return None
    print(person_reader_line(index, reader, PR.GESTURES))
    if not a.no_age_style and getattr(reader, "age", None) is None:
        print(f"no age model in {PR.AGE_MODELS}: every new player starts in the normal style "
              "(infra/tools/fetch_age_model.sh)")
    return reader


def person_reader_line(index: int, reader: Any, gestures: Sequence[str]) -> str:
    """What the person reader really runs: a model that did not load (None)
    is named as missing, never claimed."""
    signs = ", ".join(g.replace("_", " ") for g in gestures)
    parts = (("faces", "faces", "faces"), ("emotion", "mood (FER+)", "mood"),
             ("hands", f"hand signs ({signs}) and wave", "hand signs and wave"))  # fmt: skip
    have = [said for attr, said, _ in parts if getattr(reader, attr, None) is not None]
    missing = [name for attr, _, name in parts if getattr(reader, attr, None) is None]
    if getattr(reader, "age", None) is not None:  # optional: named when loaded, never missing
        have.append("age (style seed)")
    line = f"person reader on camera {index}: {', '.join(have) or 'nothing'}"
    if missing:
        line += f"; missing: {', '.join(missing)} (models: infra/tools/fetch_models.sh)"
    return line
