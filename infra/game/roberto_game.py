"""RobertoGame: the game and conversation state machine, no I/O."""
from __future__ import annotations

import random
import re
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from game import _boot  # noqa: F401

# isort: split

from core import board_frame, emote
from core import game as G  # noqa: N812
from core.board_diff import HriEvent, diff_board
from core.speech_filter import (
    VOICE_RESET,
    VOICE_STOP,
    VOICE_STOP_ANYWHERE,
    VOICE_STOP_COMMAND,
    junk,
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
from game.chat import chat_line, chat_reply_ok
from game.phrases import (
    ABSENT_NEW_PLAYER_S,
    ADDRESS_LINE,
    AGE_STYLE,
    AGE_WAIT_S,
    ANNOUNCE_POOL,
    ASKING,
    AUDIENCE_LINES,
    AWAY_BACK_S,
    AWAY_COOLDOWN_S,
    AWAY_GO_LINES,
    AWAY_GO_S,
    AWAY_HALT_LINE,
    AWAY_HALT_S,
    AWAY_HALTS,
    AWAY_HOLD_S,
    AWAY_LINE,
    AWAY_SAY_S,
    BOARD_BACK_LINE,
    BOARD_MOVED_LINE,
    BOARD_MOVED_MESSAGE,
    BOARD_SETTLING_MESSAGE,
    BOLD_GESTURES,
    BYE_POOL,
    CELL_NAMES,
    CHEAT_CALM_LINES,
    CHEAT_LINES,
    CHEATS,
    CLEAR_AFTER_GAME_LINE,
    CLEAR_FAILED_LINE,
    CLEAR_FRESH_LINE,
    CLEAR_HAND_POOL,
    CLEAR_HELD_LINE,
    CLEAR_MID_GAME_LINE,
    CLEAR_MINE_LINE,
    CLEAR_RED_MESSAGE,
    CLEAR_RED_POOL,
    CLEAR_RESUME_LINE,
    CLEAR_TIDYING_LINE,
    CONV_S,
    CUBE_LINE,
    CUBES_UNKNOWN_LINE,
    DEMO_ASK,
    DEMOS,
    DIFFICULTY_LINES,
    DIFFICULTY_SET,
    DOUBLE_HOLD_S,
    EASIER_OFFER,
    EMPTY,
    GAME_PHASES,
    GESTURE_ALIAS,
    GESTURE_TAG,
    GO_LINES,
    HALT_FAILED_LINE,
    HALTED_LINE,
    HELLO_BACK_POOL,
    HELLO_MIDGAME_LINE,
    HELLO_POOL,
    HINT_LINES,
    HINT_NO_GAME,
    HINT_NOT_NOW,
    HUMAN,
    HUSH_LINE,
    HUSH_S,
    IN_A_ROW,
    KNOCK_LINE,
    KNOCK_MIN_CUBES,
    LAUGH_S,
    LINE_COUNT,
    LINE_COUNT_RX,
    LINE_HYPOTHETICAL,
    LINE_MENTION,
    LINE_NONE,
    LINE_REPEAT_S,
    LOST_SIGHT_LINES,
    MEET_LINE,
    MISSING_HOLD_S,
    MISSING_KINDS,
    MODE_LINES,
    MOOD_WORDS,
    MOTIONS,
    MOVE_GESTURE_HOLD_S,
    MOVE_GESTURES,
    MOVE_LINE,
    MOVE_PRAISE,
    MOVE_QUIP_WAIT_S,
    MOVE_TAUNTS,
    MOVED_ROBOT_LINE,
    NAME_UNSURE_LINE,
    NEW_GAME_SKIP_S,
    NO_ANSWER,
    NO_GESTURE_WORDS,
    NO_TITLE_LINE,
    NOT_YOUR_TURN_LINE,
    NUDGE_AFTER_S,
    NUDGE_POOL,
    ONBOARD_POOL,
    PALM_HALT_EXTRA_S,
    PALM_HALT_LINE,
    PALM_HALT_WHY,
    PALM_LINE,
    PLAYER_CLAIM,
    PRAISE_LINES,
    RAGEQUIT_LINE,
    REACT_COOLDOWN_S,
    REACT_GAP_S,
    REACT_REPEAT_S,
    REACT_RULES,
    REACT_S,
    REACTIONS,
    REMOVED_LINES,
    RESET_BY_HAND_LINE,
    RESIGN_LINE,
    RESUME_RETRY_LINE,
    RESUME_TURN_LINE,
    ROBOT,
    ROBOT_ADDED_LINE,
    ROBOT_CLAIM,
    ROBOT_START_POOL,
    SAME_NAME_LINE,
    SIGN_HOLD_S,
    SMALL_TALK_LINES,
    SMILE_FUN_LINES,
    SMILE_PLAN_LINES,
    SMILE_UNDER_PRESSURE_LINES,
    SOCIAL_GESTURES,
    SOCIAL_PHASES,
    SPECTATOR_MOMENT_S,
    SPECTATOR_SMILE_LINES,
    SPEECH_S_PER_CHAR,
    STAGING_GRACE_S,
    STAGING_LINE,
    STAGING_LINE_ONE,
    START_CLEAR_ANY_LINE,
    START_CLEAR_LINE,
    START_POOL,
    STARTUP_LOOK_S,
    STOCK_AFTER_S,
    STOCK_LINE,
    STOP_HALT_LINE,
    STRAY_LINE,
    STRAY_LINE_TWO,
    STRAY_SAY_S,
    STYLE_LINES,
    STYLE_PROMPT,
    STYLES,
    SUGGESTION,
    TEACH_LINE,
    TEACH_LINE_SQUARES,
    THANKS_LINE,
    TIDY_ARM_BUSY_LINE,
    TIDY_BUSY_LINE,
    TIDY_NO_ARM_LINE,
    TIDY_NOTHING_LINE,
    TIDY_PLAYING_LINE,
    TITLES,
    VALID_ARM_GESTURES,
    VERIFY_S,
    VOICE_ADDRESS,
    VOICE_ADDRESSED,
    VOICE_BOARD_Q,
    VOICE_BYE,
    VOICE_CLEAR_CMD,
    VOICE_CUBES,
    VOICE_DIFFICULTY_WORDS,
    VOICE_DUP_S,
    VOICE_GO,
    VOICE_GO_ON,
    VOICE_HELLO,
    VOICE_HINT,
    VOICE_HOLD_LINES,
    VOICE_HUSH,
    VOICE_MEET,
    VOICE_MOVE,
    VOICE_MOVING_MIN_WORDS,
    VOICE_NEW,
    VOICE_NEW_PLAYER,
    VOICE_NO_TITLE,
    VOICE_ONE_WORD,
    VOICE_PRAISE,
    VOICE_RAGE_DEMO,
    VOICE_RAGEQUIT,
    VOICE_RESET_AWAY_LINE,
    VOICE_RESET_BUSY_LINE,
    VOICE_RESET_LINE,
    VOICE_RESET_ORDER,
    VOICE_RESET_PALM_LINE,
    VOICE_RESET_TALK,
    VOICE_RESET_UNCONFIRMED_LINE,
    VOICE_RESET_WISH,
    VOICE_RESUME_LINES,
    VOICE_SCORE,
    VOICE_TANTRUM,
    VOICE_TEACH,
    VOICE_TIDY,
    VOICE_TIDY_MINE,
    VOICE_TIDY_NOT,
    VOICE_YOU_START,
    WAVE_COOLDOWN_S,
    WAVE_LINES,
    WELCOME_BACK_LINE,
    WRONG_NAME,
    WRONG_NAME_LINE,
    YES_ANSWER,
    YOU_START_LATE,
    YOU_START_LINES,
    _kind,
    _who,
    arm_gesture,
    board_clear_said,
    cell_name,
    cells_mentioned,
    cells_name,
    command_heard,
    explicit_name,
    failed_line,
    gesture_word,
    name_from_model,
    parse_intro,
    ragequit_heard,
    react_text,
    voice_difficulty,
    voice_style,
)


def default_diff(
    expected: Sequence[str], observed: Sequence[str], human: str = HUMAN, robot: str = ROBOT,
) -> SimpleNamespace:
    event = diff_board(expected, observed, human, robot, simulation_fallback=True)
    return SimpleNamespace(kind=event.kind.value, cell=event.cell, cells=event.cells)


def choose_robot_move(
    board: Sequence[str], level: str, rng: random.Random, me: str = ROBOT
) -> tuple[int | None, bool]:
    """(cell, was_blunder) for easy / normal / hard (core.game.choose_by_difficulty;
    "perfect" is hard and "playable" normal, PLAYABLE_BLUNDER of the time)."""
    return G.choose_by_difficulty(board, me, level, rng)


@dataclass
class RobertoGame:
    """The game of record and Roberto's reactions. No I/O: every call takes
    `now` and returns actions."""

    level: str = "perfect"
    robot_first: bool = False
    quiet: bool = False
    # Cheats get face and words; the arm's rage / shake / taunt only with
    # --cheat-gestures: a cheat means a hand was just at the board.
    cheat_gestures: bool = False
    chain_clear: bool = True  # --no-chain-clear: every clear goes home (before 2026-12-11)
    knock_off: bool = False  # --knock-off: the knock-off ragequit (KNOCK_LINE)
    _face_before_moved: str = "idle"  # the face a moved board's "confused" replaced
    say_board_moved: bool = False  # --say-board-moved: speak BOARD_MOVED/BACK_LINE (else log only)
    # --point-gestures: (cell, wait for a clear guard, since) the Runner points at, once.
    point_gestures: bool = False
    point_due: tuple[int, bool, float] | None = None
    # False (--no-social-motion): voice and webcam social triggers speak and
    # change the face, but never move the arm.
    social_motion: bool = True
    rng: random.Random = field(default_factory=random.Random)
    arm_idle: str = "sim"  # what state()["arm"] shows when the arm stands
    hand_placed: bool = False  # --no-arm: the person puts Roberto's cube down
    diff: Callable[..., HriEvent | SimpleNamespace] = default_diff
    # Onboarding, difficulty commands and a remembered player (the runner turns
    # it on; off keeps the plain greetings).
    personalize: bool = False
    player: dict | None = None
    address: str = ""  # a title the person asked for ("Sir"); "" uses their name
    style: str = "normal"  # STYLES: the model's tone and canned lines; calm also slows the arm
    style_chosen: bool = False  # said by the person (kept); else seeded by the camera or normal
    age_style: bool = True  # the camera's age bucket seeds the style (--no-age-style: off)
    age_live: bool = False  # the person reader has the age model (the runner sets it)
    _age_seed: str | None = None  # the style the present face's bucket gave, once per arrival
    _present_since: float | None = None
    # Moves on whenever the player changes (forgotten, welcomed, renamed): the
    # Runner's chat memory and every answer asked for belong to one epoch.
    player_epoch: int = 0
    # The Runner's one chat slot is taken (a model answer pending or queued):
    # no reaction is asked then, so none is used up for nothing.
    chat_busy: bool = False

    board: list[str] = field(default_factory=G.empty_board)
    phase: str = "idle"
    emotion: str = "idle"
    dialogue: str = ""
    message: str = ""
    winner: str | None = None
    winning_line: tuple[int, ...] | None = None
    score: dict = field(default_factory=lambda: {"human": 0, "robot": 0, "draw": 0})
    arm: str = ""
    staged: bool = False
    observed: list[str] | None = None  # last stable board from the camera
    seen: list[str] | None = None  # last board, stable or not (confirm_move)
    busy: str | None = None  # the arm job in flight
    holding: bool = False
    pending: int | None = None  # the robot's chosen cell
    log: list[str] = field(default_factory=list)

    _step: str = ""  # robot turn: "think" | "gate" | "place"
    _episode: tuple | None = None
    _laugh_until: float = 0.0
    _said: dict = field(default_factory=dict)
    _cube_said: bool = False
    _verify_since: float = 0.0
    _fault_from: str = ""
    _reset_said: bool = False  # a spoken reset said its line: the recovery says none (one line, not two)
    _wait_clear: bool = False
    overrides: dict = field(default_factory=dict)  # set_cell: cell -> mark the camera is overruled with
    _last_placed: int | None = None
    # Roberto's cube the camera never saw after a placement that ran to the end:
    # trusted as there (the arm placed it), so its empty reading is a camera
    # miss, not a theft, until the camera sees that cell occupied once.
    _unseen: int | None = None
    _missing: tuple[tuple, float] | None = None  # (episode key, first seen) of a missing piece
    hand_seen_at: float = -1e9  # the Runner's board guard last saw a hand over the board
    _hush_until: float = -1e9  # "be quiet": no small talk, reactions or open talk without his name
    addressed_only: bool = False  # --addressed-only: open talk needs his name (VOICE_ADDRESSED) or a conversation
    _conv_until: float = -1e9  # open talk without his name is answered until then (CONV_S)
    _waved_at: float = -1e9
    _line_rng: random.Random = field(default_factory=lambda: random.Random(7))
    _outcome_last: dict[str, str] = field(default_factory=dict)  # emote.pick_outcome per event
    _start_level: str = ""
    _robot_first_default: bool = False
    _onboarding: bool = False
    _correcting: bool = False  # "that's not my name": the answer renames, score and difficulty stay
    _intro_level: str | None = None
    _absent_since: float | None = None
    _new_arrival: bool = False
    # The person reader's arrivals and departures, each answered once: the
    # first face, or one after a departure, is greeted (no game running);
    # nobody for ABSENT_NEW_PLAYER_S after someone was seen is a departure.
    _arrival_due: bool = True
    _away: bool = False  # this absence already counted as a departure
    _seen_person: bool = False  # someone in view since the last departure
    _bye_said: bool = False  # they said goodbye: their departure needs no second one
    _move_gesture_due: tuple[str, int, float] | None = None  # (gesture, marks on the board, since)
    _move_gestured: int | None = None  # marks on the board when a move-related gesture last played
    # A cube in the gripper that belongs to no cell (the game ended or New Game
    # came with it held): put on a free staging square first, its own step.
    _stray: bool = False
    _stow_square: int | None = None
    _after_stow: str = ""  # a gesture (ragequit) held back until the cube is put away
    _stray_wait_said: bool = False  # "new game waits" logged for this New Game
    _previous: dict | None = None  # the profile a new player replaced
    nudge_after_s: float = NUDGE_AFTER_S  # 0: no nudges
    small_talk_after_s: float = 0.0  # 0: no small talk (main: SMALL_TALK_AFTER_S unless --no-small-talk)
    _small_talk_game: int = -1  # games_started of the last small talk
    _small_talk_used: set = field(default_factory=set)  # lines said this session (all used: start over)
    presence_live: bool = False  # the person reader reports presence (the runner sets it)
    hint_cell: int | None = None  # the cell the UI highlights after a hint
    board_moved: bool = False  # the board camera: board off its start-up place
    # The board camera sees the cards off the board's pose in this frame
    # (before BoardWatch's debounce; following on): nothing starts.
    board_settling: bool = False
    _teach_hint: bool = False  # highlight the centre at the next start
    _react_mood: str | None = None
    palm_hold: bool = False  # an open palm: no placement starts until it is gone
    palm_since: float = -1e9  # when the palm hold started (PALM_HALT_EXTRA_S mid-motion)
    voice_hold: bool = False  # "wait" / "stop": no motion starts until "go on"
    away_hold: bool = False  # the player out of view in a game: no motion starts
    absent_halt: bool = True  # --no-absent-halt: never halt for an absent player
    away_go_on: bool = False  # --away-go-on (with --no-absent-halt): the away hold lets go (AWAY_GO_S)
    halt_line: str = ""  # said by the fault path for the next halt (Halt.line)
    stop_unconfirmed: bool = False  # an unconfirmed stop: Reset arm refuses
    spectators: int = 0  # other faces than the player's (the reader)
    spectator_happy: bool = False
    _audience_said: bool = False  # once a visit
    _spectator_game: int = -1  # games_started of the last spectator-smile line
    _moment_at: float = -1e9  # a block, fork, threat or outcome: when
    _palm_halted: bool = False
    _quip_wait: tuple[int, float] | None = None  # (marks, since): a move quip the placement waits for
    _arm_started: int = -1  # marks when his last placement started (announce)
    _palm_said: bool = True  # PALM_LINE said for this hold (a palm raised mid-motion: once it ends)
    _palm_in_motion: bool = False  # this palm came during a motion: only such a palm halts
    _away_said: bool = False
    _away_halted: bool = False
    _away_gone_on: bool = False  # --no-absent-halt: the hold let go after AWAY_GO_S
    _away_gone_key: tuple[int, str, int] = (-1, "", -1)  # (game, phase, cubes on the board) it let go at
    _away_hold_at: float = -1e9  # when the away hold was last set
    _away_said_at: float = -1e9  # the last away line (AWAY_COOLDOWN_S)
    person_mood: str = "neutral"  # the person reader's latest mood
    _reacted_at: float = -1e9  # the last reaction, whatever triggered it
    _signal_at: dict = field(default_factory=dict)  # a sign or mood -> its last reaction
    _moods_reacted: set = field(default_factory=set)  # moods answered this game: once each
    _react_until: float = 0.0
    _quiet_until: float = -1e9  # spoke(): Roberto's last line plus REACT_GAP_S
    _turn_key: tuple | None = None  # the board the person's current turn began with
    _human_since: float = 0.0
    _last_voice: tuple[str, float] | None = None  # the last words heard (normalised) and when (VOICE_DUP_S)
    _last_variant: dict = field(default_factory=dict)  # line set -> the index said last
    _nudged: bool = False
    # Cells with part of a cube (vision_state stray), set by the Runner per
    # frame (empty while a hand is over the board); since when, and said for
    # which board.
    stray_cells: tuple[int, ...] = ()
    # Start-up refused the empty-board reference: no game until the Runner
    # has taken a fresh one (never judged against the stale file).
    wait_ref: bool = False
    # Start-up over cubes: (since, the line if no black cube is seen, the black cells the last stable frame read).
    _startup_look: tuple[float, str, list[int] | None] | None = None
    _startup_said: bool = False  # the start-up line said; still looking for his black cubes
    _clear_black_only: bool = False  # start-up tidying: a cell that no longer reads black is dropped
    _stray_key: tuple | None = None
    _stray_since: float = 0.0
    _stray_said: tuple | None = None
    _started_at: float = 0.0
    _stock_said: bool = False
    # For [LIVE STATE] (live_state): the Runner sets the first two each frame.
    staged_squares: list[bool] | None = None  # a black cube on Square i+1; None: no board camera
    person_present: bool = False  # the person reader sees a face
    session_score: dict = field(default_factory=lambda: {"human": 0, "robot": 0, "draw": 0})
    _last_move: tuple[str, int] | None = None  # (mark, cell) of the last accepted move
    _last_sign: str = ""  # the person reader's last hand sign
    _x_new: bool = False  # a red X accepted since Roberto's last line (praise needs one)
    games_started: int = 0  # the Runner's chat memory belongs to one game
    _held_sign: tuple[str, float] | None = None  # (hand sign, first seen) waiting for Roberto
    _wait_stock: bool = False  # New Game waits for enough black cubes on the staging squares
    _stock_since: float = 0.0
    _staging_said: bool = False
    # New Game after a game: Roberto's cubes still to put back (cells, lowest
    # first), the finished board the camera keeps meanwhile (an unsure black
    # cube reads O, not X), the squares filled so far, the clear in hand.
    free_squares: list[int] | None = None  # the Runner sets it per frame; None: no camera reads them
    _clear_cells: list[int] = field(default_factory=list)
    _clear_marks: list[str] | None = None
    _clear_used: set = field(default_factory=set)
    _clear_square: int | None = None
    # After an arm job the next clear waits for a fresh board frame with the
    # arm idle (on_vision): the guard must see the board before it starts.
    _clear_wait: bool = False
    # Chained tidying: the arm waits at the release on the last square
    # for the next clear (ArmResult.parked), home only after the last one, or
    # as soon as the chain breaks (_go_home): a moved or settling board, the
    # guard, the end of tidying. Under a palm, a spoken wait or the player away
    # it stays still and goes home once that lifts (_park_broken).
    parked: bool = False
    _park_broken: bool = False
    _clear_unplanned: list = field(default_factory=list)  # cells skipped for a refused plan
    _clear_blind: set = field(default_factory=set)  # cells whose cube the camera never saw: never "already off"
    _clear_held_said: bool = False  # CLEAR_HELD_LINE said for this wait
    _tidy_new_game_at: float | None = None  # New Game pressed while tidying (NEW_GAME_SKIP_S)

    def __post_init__(self) -> None:
        self.arm = self.arm or self.arm_idle
        self._start_level = self.level
        self._robot_first_default = self.robot_first
        if self.player is not None:
            self.use_player(self.player)

    # the player

    @property
    def name(self) -> str:
        return str(self.player["name"]) if self.player else ""

    def _n(self) -> str:
        """", Anna" (or ", Sir" when asked for) for speech lines, "" for nobody known."""
        who = self.address or self.name
        return f", {who}" if who else ""

    def use_player(self, prof: dict) -> None:
        """Take a remembered profile: name, difficulty and score."""
        self.player = dict(prof)
        self.level = G.difficulty(str(prof.get("difficulty", "normal")))
        self.player["difficulty"] = self.level
        self.score = {
            "human": int(prof.get("human_wins", 0)),
            "robot": int(prof.get("robot_wins", 0)),
            "draw": int(prof.get("draws", 0)),
        }
        self.address = str(prof.get("address", "")) if prof.get("address") in TITLES.values() else ""
        style = str(prof.get("style", "normal")) if prof.get("style") in STYLES else "normal"
        self.style_chosen = bool(prof.get("style_chosen", style != "normal"))
        self.style = style if self.style_chosen else self._seeded_style()

    def _seeded_style(self) -> str:
        """The style for someone who has not chosen one: the camera's, else normal."""
        return (self._age_seed or "normal") if self.age_style else "normal"

    def on_age(self, bucket: str) -> list[Action]:
        """The person reader's age bucket for the face in view: the style of
        whoever has not chosen one. Once per arrival; nothing said or logged
        about the bucket itself."""
        if not self.age_style or bucket not in AGE_STYLE or self._age_seed is not None:
            return []
        self._age_seed = AGE_STYLE[bucket]
        if not self.style_chosen:  # no log line: the style would name the bucket
            self.style = self._age_seed
        return []

    def profile(self) -> dict | None:
        if self.player is None:
            return None
        sc = self.score
        return {
            "name": self.name,
            "difficulty": G.difficulty(self.level),
            "games_played": sc["human"] + sc["robot"] + sc["draw"],
            "human_wins": sc["human"],
            "robot_wins": sc["robot"],
            "draws": sc["draw"],
            "address": self.address,
            "style": self.style if self.style_chosen else "normal",
            "style_chosen": self.style_chosen,
        }

    def _remember(self) -> list[Action]:
        if not self.personalize or self.player is None:
            return []
        self.player = self.profile()
        return [Remember(self.player)]

    def _forget(self, why: str) -> list[Action]:
        self._previous = self.player
        self.player = None
        self.player_epoch += 1
        self.score = {"human": 0, "robot": 0, "draw": 0}
        self.session_score = {"human": 0, "robot": 0, "draw": 0}
        self.level = self._start_level
        self.address, self.style_chosen = "", False
        self.style = self._seeded_style()  # the face in view, if the camera read it
        self._onboarding, self._new_arrival, self._intro_level = False, False, None
        self._correcting = False
        self._absent_since = None
        self.person_mood, self._last_sign = "neutral", ""  # whoever comes next shows their own
        self._moods_reacted, self._signal_at = set(), {}  # and gets their own reactions
        self._held_sign = None
        self._audience_said = False  # a new visit
        return [Log(f"player forgotten ({why})"), Remember(None)]

    def present_now(self) -> None:
        """The person did something (spoke, typed, clicked, moved): they are
        here, so no absence counts against them."""
        self._absent_since = None
        self._new_arrival = False
        self._away = False

    def new_player(self, now: float) -> list[Action]:
        """"new player" or the New Player button: forget, then ask at once."""
        if not self.personalize:
            return [Log("new player: personalization is off")]
        out = self._forget("new player")
        self._waved_at = -1e9  # the question is not a repeat wave
        line = self._styled(ONBOARD_POOL)
        acts = self._greet(line, now)
        if not acts or all(isinstance(a, Log) for a in acts):
            acts = self._say(line, now, "happy")
        self._onboarding = True
        return out + acts

    def rename(self, name: str, now: float) -> list[Action]:
        """The person gave their name mid-game: keep score and difficulty."""
        if self.player is None:
            self.player = {"name": name}
        else:
            self.player["name"] = name
        self.player_epoch += 1
        line = f"{SAME_NAME_LINE} Got it, Roberto." if name == "Roberto" else f"Got it, {name}! Nice to meet you properly."
        return self._say(line, now, "happy") + self._remember()

    def set_address(self, title: str, now: float) -> list[Action]:
        """The person asked to be addressed by `title` ("" drops it): said and remembered."""
        self.address = title
        line = ADDRESS_LINE.format(title=title) if title else NO_TITLE_LINE.format(n=self._n())
        self.emotion = "happy"
        self._said[line], self.dialogue = now, line
        return [Say(line, "happy"), *self._remember()]

    def set_style(self, style: str, now: float) -> list[Action]:
        """The person picked a style: the model's tone, and calm slows the arm.
        It beats the camera's seed and is remembered."""
        self.style, self.style_chosen = style, True
        line = STYLE_LINES[style].format(n=self._n())
        self.emotion = "happy"
        self._said[line], self.dialogue = now, line
        return [Say(line, "happy"), *self._remember()]

    def set_difficulty(self, d: str, now: float) -> list[Action]:
        self.level = d
        if self.player is not None:
            self.player["difficulty"] = d
        # Said even when it repeats: the person asked for it.
        self.emotion = "happy"
        line = DIFFICULTY_SET[d].format(n=self._n())
        self._said[line], self.dialogue = now, line
        return [Say(line, "happy"), *self._remember()]

    def on_presence(self, present: bool, now: float) -> list[Action]:
        """The person reader (laptop camera) sees a person (True) or nobody.
        Away longer than ABSENT_NEW_PLAYER_S: the next wave or "hi" is a new
        player, someone seen before gets a goodbye, and the next face is
        greeted. Only with a person reader (presence_live); never with --no-person."""
        if not self.presence_live:
            self._absent_since = None
            return []
        if present:
            self._absent_since, self._away, self._seen_person = None, False, True
            if self._present_since is None:
                self._present_since = now
            if not self._arrival_due or self._age_pending(now):
                return []
            self._arrival_due = False
            return self._arrival(now)
        self._present_since = None
        if self._absent_since is None:
            self._absent_since = now
            return []
        if self._away or now - self._absent_since < ABSENT_NEW_PLAYER_S:
            return []  # a short dropout is no departure
        self._away, self._arrival_due = True, True
        self._age_seed = None  # whoever comes next gets their own reading
        out: list[Action] = []
        if self.player is not None and not self._new_arrival:
            self._new_arrival = True
            out.append(Log(f"{self.name} stepped away: the next greeting is a new player"))
        if self._seen_person and not self._bye_said:
            if self.phase in ("idle", "over"):
                out += self._farewell(now)
            else:  # mid-game they may be fetching cubes: a spoken "bye" still works
                out.append(Log(f"person out of view {ABSENT_NEW_PLAYER_S:.0f} s mid-game: no goodbye"))
        self._seen_person = self._bye_said = False
        return out

    def _age_pending(self, now: float) -> bool:
        """A new face's greeting waits (AGE_WAIT_S at most) for the camera's
        bucket, so it already comes in the seeded style."""
        if not (self.age_live and self.age_style) or self._age_seed is not None:
            return False
        return self._present_since is not None and now - self._present_since < AGE_WAIT_S

    def _arrival(self, now: float) -> list[Action]:
        """A face appears (the first, or after a departure): Roberto greets it
        as if it had waved, only with no game running and Roberto free."""
        if self.phase not in ("idle", "over") or not self._free() or self._onboarding:
            return [Log(f"person arrived: not greeted ({self.busy or self.phase})")]
        if self.chat_busy or now < self._quiet_until:
            return [Log("person arrived: not greeted (Roberto is talking)")]
        if self._wait_stock or self._wait_clear:  # the start would cancel a name question silently
            return [Log("person arrived: not greeted (New Game waits for the board or the cubes)")]
        return self._hello(HELLO_POOL, now)

    def _farewell(self, now: float) -> list[Action]:
        """Goodbye: a line, and a wave under the reaction rules."""
        out = self._say(self._styled(BYE_POOL).format(n=self._n()), now, "happy")
        # The wave belongs to the goodbye: only a busy
        # arm drops it, not the reaction cooldown (desk rehearsal 2026-12-05:
        # "bye" 3 s after an answer's nod lost the wave of shot 15).
        return out + self._social_gesture("wave", now, "farewell", cooldown=False) if out else out

    def _hello(self, lines: tuple[str, ...] | Mapping[str, tuple[str, ...]], now: float) -> list[Action]:
        """A wave or a spoken greeting (a pool: in the person's style)."""
        if not self.personalize:
            return self._greet(self._styled(lines), now)
        out: list[Action] = []
        if self._new_arrival and self.player is not None:
            out = self._forget(f"away over {ABSENT_NEW_PLAYER_S:.0f} s on the laptop camera, then a greeting")
        if (self.player is not None and self.phase in ("idle", "over")
                and str(self.player.get("name", "")).lower() == "friend"):
            out += self._forget("a greeting, and the name was never caught")  # ask again
        if self.player is None:
            acts = self._greet(self._styled(ONBOARD_POOL), now)
            if acts and not all(isinstance(a, Log) for a in acts):
                self._onboarding = True
            return out + acts
        if self.phase in GAME_PHASES:  # mid-game, not "Round two?" (lab 2026-12-12)
            return out + self._greet(HELLO_MIDGAME_LINE.format(name=self.name), now)
        back = self._styled(HELLO_BACK_POOL).format(name=self.name)
        return out + self._greet(back, now)

    def _styled(self, pool: tuple[str, ...] | Mapping[str, tuple[str, ...]]) -> str:
        """_vary over the lines for the person's style (normal's if it has none)."""
        lines = pool if isinstance(pool, tuple) else pool.get(self.style) or pool["normal"]
        return self._vary(lines)

    def _vary(self, lines: tuple[str, ...]) -> str:
        """The first line the first time, then a different one each time."""
        key = lines[0]
        last = self._last_variant.get(key)
        if last is None:
            i = 0
        else:
            i = self._line_rng.choice([j for j in range(len(lines)) if j != last])
        self._last_variant[key] = i
        return lines[i]

    def _onboard_reply(self, text: str, now: float) -> list[Action]:
        t = text.lower()
        if VOICE_HELLO.search(t):
            return self._say(self._styled(ONBOARD_POOL), now, "happy")  # another "hi": ask again
        name, level = parse_intro(text)
        if name is not None:  # "My name is Kai. How does it work?": the rules too (lab 2026-12-12)
            return self._welcome(name, level, now) + (self.teach() if VOICE_TEACH.search(t) else [])
        if level is None and t.rstrip().endswith("?"):
            return [self.chat(text)]  # a question back: answer it, still asking
        self._intro_level = level
        return [Chat(text, "", purpose="name", player_epoch=self.player_epoch)]

    def on_name_reply(self, reply: str, now: float) -> list[Action]:
        """The model's (or no) answer to the name question."""
        if not self._onboarding:
            return []
        name = name_from_model(reply)
        return self._welcome(name or "friend", self._intro_level, now, caught=name is not None)

    def _welcome(self, name: str, level: str | None, now: float, caught: bool = True) -> list[Action]:
        self._onboarding, self._intro_level = False, None
        if self._correcting and self.player is not None:  # the same player, the right name
            self._correcting = False
            if level:
                self.level = self.player["difficulty"] = level
            if caught:
                return self.rename(name, now)
            self.player["name"] = name
            self.player_epoch += 1
            return self._say(NAME_UNSURE_LINE, now, "happy") + self._remember()
        self._correcting = False
        self.player_epoch += 1
        self.session_score = {"human": 0, "robot": 0, "draw": 0}  # today's games with this player
        prev = self._previous
        back = caught and prev is not None and str(prev.get("name", "")).lower() == name.lower()  # "friend" is nobody
        if back:
            self.use_player({**prev, "difficulty": level or prev.get("difficulty", "normal")})
            line = f"Welcome back, {name}! {DIFFICULTY_LINES[G.difficulty(self.level)]}"
        else:
            self.score = {"human": 0, "robot": 0, "draw": 0}
            self.player = {"name": name}
            self.level = level or "normal"
            line = f"Nice to meet you, {name}! {DIFFICULTY_LINES[self.level]}"
            if not caught:  # say why: never a silent "friend"
                line = f"{NAME_UNSURE_LINE} {DIFFICULTY_LINES[self.level]}"
            elif name == "Roberto":
                line = f"{SAME_NAME_LINE} Nice to meet you, Roberto! {DIFFICULTY_LINES[self.level]}"
        self._previous = None
        return self._say(line, now, "happy") + self._remember() + self._social_gesture("bow", now, "welcome")

    # helpers

    def _say(self, text: str, now: float, emotion: str | None = None, kind: str = "") -> list[Action]:
        if emotion:
            self.emotion = emotion
        last = self._said.get(text)
        if last is not None and now - last < LINE_REPEAT_S:
            return []
        self._said[text] = now
        self.dialogue = text
        return [Say(text, emotion, kind=kind)]

    def spoke(self, now: float, text: str) -> None:
        """Roberto says `text` now (the Runner tells, for every line he says):
        nothing spontaneous until it is over and REACT_GAP_S has passed."""
        self._quiet_until = max(self._quiet_until, now + REACT_GAP_S + SPEECH_S_PER_CHAR * len(text))
        self._x_new = False
        if text.rstrip().endswith("?"):  # he asked: the answer may come without his name
            self._conv_until = max(self._conv_until, now + CONV_S)

    def _gesture(self, name: str) -> list[Action]:
        if self.quiet:
            return []
        if self.busy:
            # Never two arm jobs: a gesture while a place or retreat runs
            # would send a second program to the arm.
            return [Log(f"gesture {name} skipped: the arm is busy ({self.busy})")]
        if self.holding:  # a gesture would swing it about or drop it
            return [Log(f"gesture {name} skipped: a cube in my gripper")]
        if self.parked:
            return [Log(f"gesture {name} skipped: the arm waits on a square")]
        name = GESTURE_ALIAS.get(name, name)
        if name not in emote.GESTURES:
            return [Log(f"no gesture {name!r}")]
        self.busy = "gesture"
        self.arm = "moving"
        return [Gesture(name)]

    def _outcome(self, event: str) -> list[Action]:
        """A varied gesture for a game outcome (emote.OUTCOME_GESTURES): never
        the last one for that event; bold ones only with --cheat-gestures."""
        name = emote.pick_outcome(event, self._outcome_last.get(event), self._line_rng, self.cheat_gestures)
        if name is None:
            return []
        acts = self._gesture(name)
        if any(isinstance(a, Gesture) for a in acts):
            self._outcome_last[event] = name
        return acts

    def _robot_to_move(self) -> bool:
        nx, no = self.board.count(HUMAN), self.board.count(ROBOT)
        return nx > no if not self.robot_first else nx == no

    def turn(self) -> str | None:
        if self.phase == "human":
            return "human"
        if self.phase in ("robot", "waiting_cube", "verify"):
            return "robot"
        if self.phase == "fault":
            return "robot" if self._robot_to_move() else "human"
        return None

    def state(self) -> dict:
        return {
            "board": list(self.board),
            "phase": self.phase,
            "turn": self.turn(),
            "emotion": "confused" if self.board_moved else self._react_mood or self.emotion,
            # No "dialogue" key: the hub keeps that list (hub.say); a str here
            # would replace it and the next say() would fail. A reaction face
            # (blocked, a threat) shows for REACT_S over the turn's own.
            "staging_ready": self.staged,
            "winner": self.winner,
            "winning_line": list(self.winning_line) if self.winning_line else None,
            "arm": self.arm,
            "message": BOARD_MOVED_MESSAGE if self.board_moved else self.message,
            "score": dict(self.score),
            "player_name": self.name or None,
            "difficulty": G.difficulty(self.level),
            "hint_cell": self.hint_cell,
            "board_moved": self.board_moved,
        }

    # flow

    def new_game(self, now: float) -> list[Action]:
        if self.busy:
            self.message = "wait until my arm is home"
            return []
        if self.phase == "clearing" and not self.palm_hold and self.arm != "halted":
            # A single press between cubes must not cancel the remaining clears.
            if self._tidy_new_game_at is not None and now - self._tidy_new_game_at <= NEW_GAME_SKIP_S:
                return self._give_up_tidying(now)
            self._tidy_new_game_at = now
            self.message = "tidying: press New Game again to skip it"
            return [
                Log("new game: still tidying, the game starts after it (press again to skip tidying)"),
                *self._say(TIDY_BUSY_LINE, now, "waiting"),
            ]
        if self.tidying():  # halted or failed while tidying: the operator's way out
            return self._give_up_tidying(now)
        if self.phase == "fault" and self.arm == "halted":
            # Recover the arm before discarding the previous round's board.
            self.message = "the arm is stopped: say continue, then new game"
            return [Log("new game refused: the arm is halted"),
                    *self._say(RESET_BY_HAND_LINE.format(n=self._n()), now, "waiting")]  # fmt: skip
        return self._reset_round(now)

    def _reset_round(self, now: float) -> list[Action]:
        # Snapshot the cubes before resetting the record.
        mine = self._mine_on_board()
        had_mine, marks = ROBOT in self.board, list(self.board)
        self.palm_hold = self.voice_hold = False  # the operator's way out of a hold that sticks
        self.board = G.empty_board()
        self.robot_first = self._robot_first_default  # "you start" lasts one game
        self.winner, self.winning_line = None, None
        self.pending, self._step, self._episode = None, "", None
        self._last_move, self._move_gesture_due, self.point_due = None, None, None
        self._stray, self._stow_square, self._after_stow = self.holding, None, ""
        self._stray_wait_said = False
        self._cube_said = False
        self._startup_look = None  # the operator's New Game decides now
        self.message = ""
        self.overrides = {}
        # An empty reading cannot confirm removal of a cube the camera never saw.
        blind = {self._unseen} & set(mine) if self._unseen is not None else set()
        self._unseen = None
        self._wait_stock = False
        self._reset_clear()
        if mine and not self.hand_placed:
            said = self._begin_clear(mine, marks, now)
            self._clear_blind = blind
            return [*said, *(self._stow(now) or []), *self._next_clear(now)]
        if self.observed is not None and any(self.observed):
            self.phase = "idle"
            self.emotion = "waiting"
            self._wait_clear = True
            if mine:  # --no-arm: the person puts his cubes back too
                self.message = "put my cubes on the staging squares, yours aside"
                return self._say(self._styled(CLEAR_HAND_POOL), now)
            if had_mine:
                return self._ask_red(now)
            self.message = "clear the board to start"
            return self._say("Clear the board, then we start!", now) + (self._stow(now) or [])
        return self._start_stocked(now) + (self._stow(now) or [])

    def wait_for_clear_board(self, cells: Sequence[int], now: float) -> list[Action]:
        """Start-up with cubes on the cells: no game until the board is clear
        (on_vision starts one once every cell reads empty)."""
        self.phase, self.emotion, self._wait_clear, self.wait_ref = "idle", "waiting", True, True
        self.message = "clear the board to start"
        named = sorted(c for c in cells if 0 <= c < 9)
        line = START_CLEAR_LINE.format(cells=cells_name(named)) if named else START_CLEAR_ANY_LINE
        why = f"cubes on cells {named}" if named else "the reference was refused"
        out: list[Action] = [Log(f"start-up: {why}: waiting for a clear board and a fresh reference")]
        if not self.hand_placed:  # the arm may put his black ones away: look first
            self._startup_look, self._startup_said = (now, line, None), False
            return out
        return [*out, *self._say(line, now, "waiting")]

    def _startup_seen(self, now: float) -> list[Action] | None:
        """Two stable frames in a row after a start-up over cubes that read
        the same black cells (the camera's ROBOT reading, never an unsure
        colour, which reads as the person's): those are tidied as after a
        game, each dropped if it no longer reads black when its clear starts.
        No black cell: the line asking for the board clear. None while there
        is nothing to do (still looking, or no longer waiting at start-up)."""
        if self._startup_look is None:
            return None
        if not (self.phase == "idle" and self._wait_clear and self.wait_ref) or self.busy:
            if self.phase != "idle" or not self._wait_clear:
                self._startup_look = None  # the game moved on: never later, in another state
            return None
        since, line, last = self._startup_look
        mine = [c for c in range(9) if self.observed is not None and self.observed[c] == ROBOT]
        if not mine:
            self._startup_look = (since, line, None)
            if self._startup_said or (self.observed is None and now - since < STARTUP_LOOK_S):
                return None
            self._startup_said = True  # asked once; he keeps looking (a sweep can hide his cubes at first)
            return self._say(line, now, "waiting")
        if mine != last:  # the first reading, or another one: look once more
            self._startup_look = (since, line, mine)
            return []
        self._startup_look = None
        self._reset_clear()
        said = self._begin_clear(mine, list(self.observed or G.empty_board()), now)
        self._clear_black_only = True
        self._clear_wait = True  # another fresh frame with the arm idle first
        return [Log(f"start-up: my black cubes on cells {mine}: tidying them first"), *said]

    def _begin_clear(self, cells: list[int], marks: list[str], now: float) -> list[Action]:
        """Tidying starts: `cells` (his cubes), the board's `marks` for the camera."""
        self._clear_cells, self._clear_marks = cells, marks
        self.phase, self.emotion = "clearing", "waiting"
        self.message = "putting my cubes away: hands off the board"
        self._said[CLEAR_MINE_LINE], self.dialogue = now, CLEAR_MINE_LINE
        return [Say(CLEAR_MINE_LINE, "waiting")]

    # tidying up

    def _mine_on_board(self) -> list[int]:
        """Roberto's cells of record the camera sees occupied and not red."""
        seen = self.observed
        if seen is None:
            return []
        return [c for c in range(9) if self.board[c] == ROBOT and seen[c] == ROBOT]

    def tidying(self) -> bool:
        """Roberto is putting his cubes back (or halted while at it)."""
        return self.phase == "clearing" or (self.phase == "fault" and self._fault_from == "clearing")

    def expected_board(self) -> list[str]:
        """The marks for the camera's unsure cubes: the finished game's while
        tidying, else the board of record."""
        return list(self._clear_marks) if self._clear_marks is not None else list(self.board)

    def _clear_target(self) -> int | None:
        """The lowest free staging square in use that no clear filled yet."""
        n = len(self.staged_squares) if self.staged_squares is not None else len(board_frame.STAGING)
        free = self.free_squares if self.free_squares is not None else range(n)
        return next((i for i in sorted(free) if 0 <= i < n and i not in self._clear_used), None)

    def _next_clear(self, now: float) -> list[Action]:
        """One ClearCube at a time; none under an open palm or with the board moved."""
        if self.phase != "clearing" or self.busy or self._clear_wait or self._stray:
            return []  # a cube in the gripper that is no cell's goes first (_stow)
        held = self.hold_why()
        if self.parked and not held and (self.board_moved or self.board_settling):
            return self._go_home("the board moved" if self.board_moved else "the board is settling")
        if held or self.board_moved or self.board_settling:
            self._park_broken = self._park_broken or self.parked  # still under a hold, home after it
            self.message = (
                f"waiting: {held}" if held
                else BOARD_MOVED_MESSAGE if self.board_moved else BOARD_SETTLING_MESSAGE
            )  # fmt: skip
            return []
        if self.parked and self._park_broken:
            return self._go_home("after a hold")
        if not self._clear_cells:
            if self.parked:
                return self._go_home("tidying is done")
            return self._clear_done(now)
        return self._clear_cell(self._clear_cells[0], now)

    def _clear_cell(self, cell: int, now: float) -> list[Action]:
        have_views = self.observed is not None and self.seen is not None
        if self._clear_black_only and not self.holding and self.observed is not None and self.observed[cell] not in (ROBOT, EMPTY):
            # Start-up: it reads red now, so it is the person's cube, not his.
            self._clear_cells.pop(0)
            if self._clear_marks is not None:
                self._clear_marks[cell] = self.observed[cell]
            return [Log(f"clear cell {cell}: reads {self.observed[cell]} now, not my cube, skipped"), *self._next_clear(now)]
        blind = cell in self._clear_blind  # the grasp tells: a miss asks the person
        if have_views and not self.holding and not blind and self.observed[cell] == EMPTY and self.seen[cell] == EMPTY:
            # The person already took that cube off by hand: nothing to grasp.
            # Limit: a cube the camera misses here is skipped too and stays on
            # the board; the empty-board reference then refuses it only if it
            # reads as a black cube.
            self._clear_cells.pop(0)
            if self._clear_marks is not None:
                self._clear_marks[cell] = EMPTY
            return [Log(f"clear cell {cell}: already off the board, skipped"), *self._next_clear(now)]
        return self._assign_clear_square(cell, now)

    def _assign_clear_square(self, cell: int, now: float) -> list[Action]:
        if self._clear_square is not None:  # chosen earlier: take the lowest free one as it is now
            self._clear_used.discard(self._clear_square)
            self._clear_square = None
        sq = self._clear_target()
        if sq is None and self.holding:
            # The cube in the fingers cannot be skipped: wait until a square is free.
            self.message = "no free staging square for the cube in my gripper"
            if self._clear_held_said:
                return []
            self._clear_held_said = True
            return [Log(f"clear cell {cell}: no free staging square for the held cube"),
                    *self._say(CLEAR_HELD_LINE, now, "waiting")]  # fmt: skip
        if sq is None:
            self._clear_cells.pop(0)
            return [
                Log(f"clear cell {cell}: no free staging square"),
                *self._say(CLEAR_FAILED_LINE.format(cell=cell_name(cell)), now, "sad"),
                *self._next_clear(now),
            ]
        self._clear_square, self._clear_held_said = sq, False
        self._clear_used.add(sq)
        self.busy, self.arm = "clear", "moving"
        self.message = f"putting my cube on the {cell_name(cell)} on Square {sq + 1}"
        # Another cell after this one: wait on the square for it.
        park = self.chain_clear and len(self._clear_cells) > 1  # the arm parks only without a held cube
        return [ClearCube(cell, sq, park=park)]

    def _go_home(self, why: str) -> list[Action]:
        """The arm waits on a square and the chain is over: home first."""
        self._park_broken = False
        self.busy, self.arm = "home", "moving"
        return [Log(f"arm home from the square: {why}"), Home(why)]

    def park_held(self) -> None:
        """The Runner's guard holds the next clear while the arm waits on a
        square: it stays still; once the guard lets the clear go, home first."""
        self._park_broken = self._park_broken or self.parked

    def _stow(self, now: float) -> list[Action] | None:
        """The cube in the gripper that is no cell's onto the lowest free
        staging square (UrArm.clear carries a held cube there): after a fresh
        board frame with the arm idle, not under a palm or a moved board.
        None while there is nothing to do or it waits."""
        if not self._stray or self.busy or self.phase not in ("over", "idle", "clearing"):
            return None
        if self._clear_wait or self.hold_why() or self.board_moved or self.board_settling:
            return None
        if self._stow_square is not None:  # chosen earlier: the lowest free one as it is now
            self._clear_used.discard(self._stow_square)
            self._stow_square = None
        sq = self._clear_target()
        if sq is None:
            self.message = "no free staging square for the cube in my gripper"
            if self._clear_held_said:
                return None
            self._clear_held_said = True
            return [Log("no free staging square for the cube in my gripper"),
                    *self._say(CLEAR_HELD_LINE, now, "waiting")]  # fmt: skip
        self._stow_square, self._clear_held_said = sq, False
        self._clear_used.add(sq)
        self.busy, self.arm = "clear", "moving"
        self.message = f"putting the cube in my gripper on Square {sq + 1}"
        return [ClearCube(STOW_CELL, sq)]

    def _stow_result(self, r: ArmResult, now: float) -> list[Action]:
        """The held cube's put-away came back: done (then a held-back gesture),
        or, with the cube still in the fingers, a fault for Reset arm."""
        self._stow_square = None
        if r.ok or not r.holding:
            self.arm, self._clear_wait, self.message = self.arm_idle, True, ""
            out: list[Action] = [Log(f"the cube from my gripper is on Square {(r.square or 0) + 1}")]
            if self._after_stow:
                name, self._after_stow = self._after_stow, ""
                why = self._arm_still()
                out += [Log(f"{name} gesture skipped: {why}")] if why else self._gesture(name)
            return out
        self._fault_from, self.phase = self.phase, "fault"
        if r.why == "halted":
            self.arm = "halted"
            self.message = "the arm was halted: Reset arm once it is clear"
            return self._say(self._halted_line(r), now, "sad")
        self.arm = self.arm_idle
        self.message = f"putting away the cube in my gripper failed: {r.why}"
        return self._say(failed_line(r.why), now, "sad")

    def tidy_heard(self, now: float) -> list[Action]:
        """"Tidy up" said: his cubes off the cells (new_game's tidy-up), or why not."""
        if self.phase == "clearing" and self.arm != "halted":
            return self._say(TIDY_BUSY_LINE, now, "waiting")
        if self.phase == "fault" or self.tidying():  # halted or failed: the operator first
            return self._say(RESET_BY_HAND_LINE.format(n=self._n()), now, "waiting")
        if self.phase in GAME_PHASES:
            return self._say(TIDY_PLAYING_LINE.format(n=self._n()), now)
        if self.busy:
            return self._say(TIDY_ARM_BUSY_LINE.format(n=self._n()), now, "waiting")
        if self.hand_placed:  # --no-arm
            return self._say(TIDY_NO_ARM_LINE.format(n=self._n()), now)
        if not self._mine_on_board():
            return self._say(TIDY_NOTHING_LINE.format(n=self._n()), now)
        return [Log("tidy up asked: my cubes off the board"), *self.new_game(now)]

    def _reset_clear(self) -> None:
        self._clear_cells, self._clear_marks, self._clear_used, self._clear_square = [], None, set(), None
        self._clear_wait, self._clear_unplanned, self._clear_held_said = False, [], False
        self._tidy_new_game_at, self._clear_blind, self._clear_black_only = None, set(), False

    def _give_up_tidying(self, now: float) -> list[Action]:
        """New Game while tidying, the arm still (a fault included): the person
        puts the rest away, then the board-clear wait as after any game."""
        self._reset_clear()
        self.palm_hold = False
        self._stray = self.holding  # no longer that cell's: put away on its own (tick)
        self.phase, self.emotion, self._wait_clear = "idle", "waiting", True
        self.message = "put my cubes on the staging squares, yours aside"
        line = self._styled(CLEAR_HAND_POOL)
        self._said[line], self.dialogue = now, line
        return [Log("new game: tidying given up, the person puts the cubes away"), Say(line, "waiting")]

    def recheck_clear(self, a: ClearCube, now: float) -> tuple[ClearCube | None, list[Action]]:
        """The Runner starts `a` now (after any guard hold): his cube must still
        be on the cell and the square still free. The clear to run, if any,
        and what else to do (an emptied cell is dropped silently)."""
        if a.cell == STOW_CELL:
            if self.busy != "clear" or not self._stray:
                return None, [Log("putting away the cube in my gripper not started: nothing to put away")]
            self.busy, self.arm = None, self.arm_idle
            acts = self._stow(now) or []
            c = next((x for x in acts if isinstance(x, ClearCube)), None)
            return c, [x for x in acts if x is not c]
        if self.busy != "clear" or self.phase != "clearing" or self._clear_cells[:1] != [a.cell]:
            return None, [Log(f"clear cell {a.cell} not started: tidying moved on")]
        self.busy, self.arm = None, self.arm_idle
        if self._clear_black_only and not self.holding and self.observed is not None and self.observed[a.cell] not in (ROBOT, EMPTY):
            return None, self._next_clear(now)  # start-up: it reads red now; _next_clear drops it
        if not self.holding and a.cell not in self._clear_blind and self.observed is not None and self.observed[a.cell] == EMPTY:
            self._clear_cells.pop(0)
            self._clear_used.discard(a.square)
            self._clear_square = None
            return None, [Log(f"clear cell {a.cell} dropped: the cell reads empty now"), *self._next_clear(now)]
        acts = self._next_clear(now)
        c = next((x for x in acts if isinstance(x, ClearCube)), None)
        if c is not None and c.cell == a.cell:
            return c, [x for x in acts if x is not c]
        return None, acts

    def _clear_done(self, now: float) -> list[Action]:
        self._clear_marks, self._clear_square, self._clear_used = None, None, set()
        self.phase, self.emotion = "idle", "waiting"
        self._wait_clear = True
        if self._clear_unplanned:  # his cubes left on the board: one line for them and the red ones
            self._clear_unplanned = []
            self.message = "put my cubes on the staging squares, yours aside"
            return self._say(self._styled(CLEAR_HAND_POOL), now, "waiting")
        return self._ask_red(now)

    def _ask_red(self, now: float) -> list[Action]:
        self.message = CLEAR_RED_MESSAGE
        line = self._styled(CLEAR_RED_POOL)
        self._said[line], self.dialogue = now, line
        return [Say(line, "waiting")]

    def _clear_result(self, r: ArmResult, now: float) -> list[Action]:
        """A clear came back. Nothing is recorded on the board (it was emptied
        at New Game): the cell it emptied is no move and no theft."""
        cell = self._clear_cells[0] if self._clear_cells else r.cell
        halted = r.why == "halted"
        if r.ok or (r.released and not r.holding):
            if self._clear_cells:
                self._clear_cells.pop(0)
            self._clear_square = None
            if self._clear_marks is not None and cell is not None and 0 <= cell < 9:
                # His cube is off that cell: no piece on record there for the
                # camera, which reads it empty at once (vision_state GONE_FRAMES).
                self._clear_marks[cell] = EMPTY
        if not r.ok and (not r.skip or r.holding):
            # The cube stays targeted (in the fingers: carried to its square
            # after Reset arm); never on the board of record.
            self.arm = "halted" if halted else self.arm_idle
            self._fault_from, self.phase = "clearing", "fault"
            if halted:
                self.message = "the arm was halted: Reset arm once it is clear"
                return self._say(self._halted_line(r), now, "sad")
            self.message = f"putting my cube away failed: {r.why}"
            return self._say(failed_line(r.why), now, "sad")
        self.arm = self.arm_idle
        self._clear_wait = True  # the next one after a fresh board frame (tick)
        if r.ok:
            return []
        # Skipped (the arm home, nothing held): the person puts that cube away.
        if self._clear_cells:
            self._clear_cells.pop(0)
        if self._clear_square is not None:
            self._clear_used.discard(self._clear_square)  # that square got no cube
        self._clear_square = None
        out: list[Action] = [Log(f"clear cell {cell} skipped: {r.why}")]
        if not r.why.startswith("the grasp found no cube"):
            # A plan refusal tends to hit every cube alike (one square, no
            # staging_z): one line for all of them when tidying ends.
            self._clear_unplanned.append(cell if cell is not None else -1)
            return out
        return out + self._say(CLEAR_FAILED_LINE.format(cell=cell_name(cell if cell is not None else 0)), now, "sad")

    def _stocked(self) -> bool:
        sq = self.staged_squares
        return sq is None or sum(sq) >= self.cubes_needed()

    def _start_stocked(self, now: float) -> list[Action]:
        """Start once enough black cubes are staged (no board camera: at once)."""
        if self.parked or self.busy == "home":
            return []  # home first (tick), then the next stable frame starts it
        self._wait_clear = False
        if self._stray:  # put the cube in the gripper away first; the next clear frame starts
            self.phase, self.emotion, self._wait_clear = "idle", "waiting", True
            if self._stray_wait_said:
                return []
            self._stray_wait_said = True
            return [Log("new game waits: the cube in my gripper goes on a staging square first")]
        if self._stocked():
            return self._start(now)
        self.phase, self.emotion = "idle", "waiting"
        self.message = "put my black cubes on the staging squares"
        if not self._wait_stock:
            self._wait_stock, self._stock_since, self._staging_said = True, now, False
        return []

    def _staging_wait(self, now: float) -> list[Action] | None:
        """A New Game waiting for cubes: start when enough are seen, ask once."""
        if self.phase != "idle" or not self._wait_stock or self.busy:
            return None
        if self._stocked():
            return self._start(now)
        if self._staging_said or now - self._stock_since < STAGING_GRACE_S:
            return None
        self._staging_said = True
        sq = self.staged_squares or []
        k = sum(sq)
        line = STAGING_LINE_ONE.format(k=k) if len(sq) == 1 else STAGING_LINE.format(n=len(sq), k=k)
        return self._say(line, now, "waiting")

    def _start(self, now: float) -> list[Action]:
        self._wait_clear = self._wait_stock = False
        self._startup_look, self._startup_said = None, False  # a game: the start-up look is over
        self._arm_started, self._quip_wait = -1, None  # last game's mark counts mean nothing now
        self.games_started += 1
        self._moods_reacted = set()
        # A name question nobody answered ends here, or it would keep every
        # reaction, quip and nudge quiet for good; "my name is ..." still works.
        self._onboarding = self._correcting = False
        self._intro_level = None
        self._turn_key, self._human_since, self._nudged = None, now, False
        self.message = ""
        if self.robot_first:
            out = self._say(self._styled(ROBOT_START_POOL).format(n=self._n()) + self._mode(), now, "happy")
            return out + self._robot_turn(now)
        self.phase = "human"
        self.emotion = "idle"
        self._started_at, self._stock_said = now, False
        self.hint_cell = 4 if self._teach_hint else None
        self._teach_hint = False
        return self._say(self._styled(START_POOL).format(n=self._n()) + self._mode(), now)

    def you_start(self, now: float) -> list[Action]:
        """The person lets Roberto open: only before the first move."""
        if any(self.board) or self.busy:
            return self._say(YOU_START_LATE.format(n=self._n()), now, "happy")
        self.robot_first = True  # this game only: _robot_to_move counts from O
        self.hint_cell = None
        line = self._vary(YOU_START_LINES).format(n=self._n())
        self._said[line], self.dialogue = now, line
        return [Say(line, "happy"), *self._robot_turn(now)]

    def _mode(self) -> str:
        """The difficulty as a sentence of its own, only for a known player."""
        return f" {self._vary(MODE_LINES[G.difficulty(self.level)])}" if self.player else ""

    def _robot_turn(self, now: float, think: bool = True, lead: str = "") -> list[Action]:
        """Choose the move; the think gesture only for a free choice (not a
        forced win or block, not right after a move quip), never under a palm.
        `lead`: the person's move's gesture (MOVE_GESTURES) in the think slot,
        under the reaction rules (the arm free, social motion, no palm)."""
        self.phase = "robot"
        self.emotion = "thinking"
        self.message = ""
        cell, blunder = choose_robot_move(self.board, self.level, self.rng)
        self.pending = cell
        out: list[Action] = [Log(f"robot picks cell {cell}{' (playable)' if blunder else ''}")]
        forced = cell is not None and (
            cell in G.winning_cells(self.board, ROBOT) or cell in G.winning_cells(self.board, HUMAN)
        )
        think = think and not forced
        if lead and (why := self._arm_still(("robot",))):
            out.append(Log(f"move gesture {lead} skipped: {why}"))
            lead = ""
        name = lead or ("think" if think else "")
        g = [] if self.hold_why() or not name else self._gesture(name)  # "I'll wait": the arm stays still
        if lead and g and isinstance(g[0], Gesture):
            self._move_gestured = self._marks()  # the person's move's one gesture
        if g and isinstance(g[0], Gesture):
            self._step = "think"
            return out + g
        self._step = "gate"
        return out + self._gate(now)

    def _gate(self, now: float) -> list[Action]:
        """Place the pending move if a cube waits on square 1 and the board is
        as recorded."""
        if self.busy or self.pending is None:
            return []
        if not (self.staged or self.holding):
            self.phase = "waiting_cube"
            self.message = "waiting for a cube on Square 1"
            self.emotion = "waiting"
            if self._cube_said:
                return []
            self._cube_said = True
            return self._say(CUBE_LINE, now)
        if self._episode is not None or not self._board_as_recorded() or self.board_moved or self.board_settling:
            return []
        if held := self.hold_why():
            self.message = f"waiting: {held}"  # until the hand is down, "go on", or they are back
            return []
        if self._quip_wait is not None:
            epoch, since = self._quip_wait
            if epoch == self._marks() and now - since < MOVE_QUIP_WAIT_S:
                self.message, self.emotion = "thinking about your move", "thinking"
                return []  # his quip about the person's move first (on_react_reply)
            self._quip_wait = None
        self.phase = "robot"
        self.emotion = "thinking"
        self.message = f"placing on the {cell_name(self.pending)}"
        self._step = "place"
        self._cube_said = False
        self.busy = "place"
        self.arm = "moving"
        return [Place(self.pending)]

    def on_board_moved(self, moved: bool) -> list[Action]:
        """The board camera's debounced verdict (vision_state.BoardWatch): the
        board left its start-up place, or is back. Logged once per change (said
        only with --say-board-moved); while
        moved, `_gate` starts no placement. A running placement goes on: the
        board camera never halts a motion (only a silent camera halts one)."""
        if moved == self.board_moved:
            return []
        self.board_moved = moved
        if moved:
            log, line, face = "board moved off its start-up place: no placement until it is back", BOARD_MOVED_LINE, "confused"
            self._face_before_moved, self.emotion = self.emotion, face  # the face shows it even when nothing is said
        else:
            log, line, face = "board back in its start-up place", BOARD_BACK_LINE, None
            if self.emotion == "confused":
                self.emotion = self._face_before_moved
        if not self.say_board_moved:
            return [Log(log)]
        self.dialogue = line
        return [Log(log), Say(line, face) if face else Say(line)]

    def release_held_place(self) -> None:
        """The guard held the placement before the arm moved (the arm is home):
        free the game again, keeping the pending move."""
        if self.busy == "place":
            self.busy = None
            self.arm = self.arm_idle

    def board_clear_heard(self, now: float) -> list[Action]:
        """"The board is clear" (voice or command): the Runner re-takes the
        reference by force at its next frame; never with a piece on record.
        Refused, Roberto says why (a person who forgot "new game" otherwise
        hears nothing; desk check 2026-12-08)."""
        if self.tidying():
            return [Log("board clear ignored: still putting my cubes away (the reference would hide them)"),
                    *self._say(CLEAR_TIDYING_LINE, now, "waiting")]  # fmt: skip
        if any(self.board):
            if self.phase in GAME_PHASES:
                line = CLEAR_MID_GAME_LINE
            else:  # his cubes to tidy, or only the person's on record
                line = CLEAR_AFTER_GAME_LINE if ROBOT in self.board else CLEAR_FRESH_LINE
            return [Log("board clear ignored: pieces on record (the reference would hide them)"),
                    *self._say(line.format(n=self._n()), now, "waiting")]  # fmt: skip
        return [Log("the person says the board is clear")]

    def board_cleared(self, now: float) -> list[Action]:
        """The reference was re-taken by force: a New Game waiting for a clear
        board goes on (the staging check still applies)."""
        self.wait_ref = False  # the person's word took a fresh reference
        if self.phase != "idle" or not self._wait_clear:
            return []
        self.observed = G.empty_board()
        return self._start_stocked(now)

    def no_cube(self, now: float) -> list[Action]:
        """The Runner found no cube to pick when the placement was to start
        (the gate's staged flag came from the last frame): wait for one."""
        if self.busy != "place":
            return []
        self.release_held_place()
        self.staged = False
        self._step = "gate"
        return [Log("no cube on any staging square: waiting for one"), *self._gate(now)]

    def resume_held_place(self) -> list[Action]:
        """The guard cleared after holding a placement. It is not started here:
        the next stable frame (every cell debounced, so taken after the clear)
        goes through on_vision and the gate, which check the board and square 1
        again. A piece put on the cell during the hold is still debouncing when
        the guard clears, and the last stable board would not show it."""
        if self.busy != "place":
            return []
        self.release_held_place()
        if self.phase == "over":  # the person gave up meanwhile
            return [Log("guard clear: the game is over, the held placement is dropped")]
        self.phase, self._step = "robot", "gate"
        return [Log("guard clear: placing after the next stable look at the board")]

    def _view(self, observed: Sequence[str]) -> list[str]:
        """The camera's board with the operator's set_cell corrections and
        Roberto's unseen-but-placed cube."""
        out = list(observed)
        u = self._unseen
        if u is not None:
            if out[u] != EMPTY:
                self._unseen = None  # the camera sees it now: trust the camera again
            elif self.board[u] == ROBOT:
                out[u] = ROBOT
        for i, m in self.overrides.items():
            out[i] = m
        return out

    def _board_as_recorded(self) -> bool:
        if self.observed is None:
            return True
        return _kind(self.diff(self.board, self.observed, human=HUMAN, robot=ROBOT)) == "NO_CHANGE"

    def _record_robot(self, cell: int, now: float) -> list[Action]:
        self.board[cell] = ROBOT
        self._last_move = (ROBOT, cell)
        self._react_mood = None
        self.overrides.pop(cell, None)
        self._last_placed = cell
        self.pending, self._step = None, ""
        if (out := self._maybe_over(now)) is not None:
            return out
        self.phase = "verify"
        self._verify_since = now
        self.emotion = "happy"
        if self.hand_placed:
            self.message = f"put Roberto's cube on the {cell_name(cell)}"
            return self._say(
                f"Pretend I'm strong: please put my cube on the {cell_name(cell)}.", now
            ) + self._own_move_reaction(now)
        line = "Your turn!"  # the arm's start had its line (announce)
        self._said[line], self.dialogue = now, line
        return [Say(line), *self._own_move_reaction(now)]

    def _marks(self) -> int:
        return sum(1 for v in self.board if v)

    def _move_gesture(self, signal: str) -> str:
        if self.cheat_gestures and signal in MOVE_TAUNTS:
            return "taunt"
        return MOVE_GESTURES.get(signal, "")

    def _own_move_reaction(self, now: float) -> list[Action]:
        """His move (not the last) leaves him a win next turn, made now or left
        open by the person: a quip, and the nod or celebrate once the person's
        turn starts (_due_move_gesture)."""
        threats = G.winning_cells(self.board, ROBOT)
        signal = "my_fork" if len(threats) >= 2 else "my_threat" if threats else ""
        if signal:
            self._moment_at = now
        acts = self._react_to(signal, now, move=True) if signal else []
        if acts and not self.quiet and self.social_motion:
            self._move_gesture_due = (self._move_gesture(signal), self._marks(), now)
        return acts

    def _due_move_gesture(self, now: float) -> list[Action] | None:
        """His move's gesture: once the arm is free in a social phase (after
        the camera's check), dropped when the board moved on or too late."""
        if self._move_gesture_due is None:
            return None
        name, marks, since = self._move_gesture_due
        if marks != self._marks() or now - since > MOVE_GESTURE_HOLD_S:
            self._move_gesture_due = None
            why = "the board moved on" if marks != self._marks() else "not free in time"
            return [Log(f"move gesture {name} dropped: {why}")]
        if self._arm_still():
            return None
        self._move_gesture_due, self._move_gestured = None, marks
        return self._gesture(name)

    def announce(self, cell: int, now: float) -> list[Action]:  # noqa: ARG002 - the cell is the arm's to show
        """The Runner starts the placement on `cell` now: a line of
        anticipation while the arm moves (ANNOUNCE_POOL). From here on a quip
        about the person's move is too late (on_react_reply)."""
        self._arm_started = self._marks()
        line = self._styled(ANNOUNCE_POOL)
        self._said[line], self.dialogue = now, line
        return [Say(line, "thinking", kind="announce")]

    def _maybe_over(self, now: float) -> list[Action] | None:
        w = G.winner(self.board)
        if w is None and not G.is_draw(self.board):
            return None
        self._moment_at = now  # a spectator's smile now is about the result
        self.phase = "over"
        self.pending, self._step, self._episode = None, "", None
        self._react_mood, self.hint_cell = None, None
        self.winning_line = G.winning_line(self.board)
        if w == ROBOT:
            self.winner = ROBOT
            self.score["robot"] += 1
            self.session_score["robot"] += 1
            return (
                self._say(f"Three in a row! I win{self._n()}!", now, "celebrate")
                + self._remember()
                + self._outcome("robot_won")
            )
        if w == HUMAN:
            self.winner = HUMAN
            self.score["human"] += 1
            self.session_score["human"] += 1
            knock = self._knock_on_loss()
            return (
                self._say(f"Argh, you beat me{self._n()}! Fine. Well played.", now, "mad")
                + self._remember()
                + (knock if knock is not None else self._outcome("human_won"))
            )
        self.winner = "draw"
        self.score["draw"] += 1
        self.session_score["draw"] += 1
        return (
            self._say(f"A draw{self._n()}! Good game.", now, "happy")
            + self._remember()
            + self._outcome("draw")
        )

    def _accept_human(self, cell: int, now: float) -> list[Action]:
        self.present_now()
        robot_wins = G.winning_cells(self.board, ROBOT)
        self.board[cell] = HUMAN
        self._last_move = (HUMAN, cell)
        self._x_new = True
        self.message = ""
        self.hint_cell = None
        out: list[Action] = [Log(f"human X on cell {cell}")]
        if (over := self._maybe_over(now)) is not None:
            return out + over
        signal = self._human_move_signal(cell, robot_wins)
        if signal:
            self._moment_at = now  # a spectator's smile now is about this move
        react = self._react_to(signal, now, move=True) if signal else []
        quip = any(isinstance(a, Chat) for a in react)  # he just spoke about the move: no think
        if quip:
            self._quip_wait = (self._marks(), now)  # the placement waits for it (_gate)
        lead = self._move_gesture(signal) if quip else ""  # the shrug (or taunt) instead
        return out + react + self._robot_turn(now, think=not quip, lead=lead)

    def _human_move_signal(self, cell: int, robot_wins: list[int]) -> str:
        """"blocked" (the person took Roberto's winning cell), "fork" or
        "threat" (they now have two in a row, twice or once), else ""."""
        threats = G.winning_cells(self.board, HUMAN)
        if cell in robot_wins:
            return "blocked"
        if len(threats) >= 2:
            return "fork"
        return "threat" if threats else ""

    # show and teach

    def demo(self, gesture: str, mood: str, line: str, now: float) -> list[Action]:
        """Show an emotion on request: the face, a line, and the gesture when
        the arm is free and social motion is on."""
        self._react_mood, self._react_until = mood, now + REACT_S
        self._said[line], self.dialogue = now, line
        out: list[Action] = [Say(line, mood)]
        if self.social_motion and self._free():
            return out + self._gesture(gesture)
        return [*out, Log(f"{gesture}: face only (arm busy, a turn running or no social motion)")]

    def _in_game(self) -> bool:
        return self.phase in GAME_PHASES or (self.phase == "fault" and self._fault_from in GAME_PHASES)

    def ragequit(self, now: float, demo: bool = False) -> list[Action]:
        """"Rage quit", "I quit", "I give up": in a game the person resigns and
        Roberto wins (scored and remembered as his win); either way the line,
        and the ragequit gesture as a requested demo: the arm free in a social
        phase, no cooldown, even without --cheat-gestures (VOICE_RAGEQUIT).
        `demo` ("show me your rage quit") never resigns; in a game it is the
        line only, no arm (the person may be reaching for the board)."""
        out: list[Action] = []
        line = RAGEQUIT_LINE
        if self._in_game() and not demo:
            # The person gives up: his win, so happy, never his own ragequit.
            out, line = self._resign(), RESIGN_LINE.format(n=self._n())
            self.emotion = "happy"
            self._said[line], self.dialogue = now, line
            out.append(Say(line, "celebrate"))
            if self._stray:  # the cube in the gripper is put away first, then the win gesture
                self._after_stow = "celebrate"
                return [*out, Log("win gesture after the cube in my gripper is put away")]
            if why := self._arm_still():
                return [*out, Log(f"win gesture skipped: {why}")]
            self._reacted_at = now
            return out + self._outcome("robot_won")
        self.emotion = "mad"
        self._said[line], self.dialogue = now, line
        out.append(Say(line, "mad"))
        if self._in_game():  # a demo asked mid-game: words only
            return [*out, Log("ragequit demo mid-game: the line only, no arm")]
        if self._stray:  # the game ended with a cube held: put away first, then the drama
            self._after_stow = "ragequit"
            return [*out, Log("ragequit gesture after the cube in my gripper is put away")]
        if why := self._arm_still():
            return [*out, Log(f"ragequit gesture skipped: {why}")]
        self._reacted_at = now
        return out + self._gesture("ragequit")

    # the knock-off ragequit

    def knock_cell(self) -> int | None:
        """His cube on the outer column (board_frame.knock_axis) to push off: on
        record or seen black, with the inner neighbour cell (where the fingers
        come down) empty on record and, when the camera reads it, in view."""
        try:
            _, column = board_frame.knock_axis()
        except ValueError:
            return None
        seen = self.observed
        # The middle cell only: a cube pushed from a corner cell ends by a board
        # card (the camera then reads a moved board), and cell 6 is out of reach.
        c = column[1]
        inner = board_frame.inner_neighbour(c)
        # His cube for sure: seen black and not the person's on record (a cube put
        # there by hand between games), or on record when the camera reads nothing.
        mine = seen[c] == ROBOT and self.board[c] != HUMAN if seen is not None else self.board[c] == ROBOT
        free = self.board[inner] == EMPTY and (seen is None or seen[inner] == EMPTY)
        return c if mine and free else None

    def _knock_why(self) -> str:
        """Why no knock may start now ("" when it may): the arm as for a
        gesture (_gesture), and never with --no-arm."""
        if self.hand_placed:
            return "no arm"
        if self.quiet:
            return "quiet"
        if self.busy:
            return f"the arm is busy ({self.busy})"
        if self.holding or self._stray:
            return "a cube in my gripper"
        if self.parked:
            return "the arm waits on a square"
        return ""

    def _knock(self, cell: int) -> list[Action]:
        self.busy, self.arm, self.emotion = "knock", "moving", "mad"
        return [Log(f"knock-off ragequit: my cube on cell {cell}"), KnockOff(cell)]

    def _knock_on_loss(self) -> list[Action] | None:
        """Trigger A: the person won a long game (KNOCK_MIN_CUBES or more on
        the board) and his cube stands on the outer column: the knock instead
        of the losing gesture. None: the losing gesture as before."""
        if not self.knock_off or sum(m != EMPTY for m in self.board) < KNOCK_MIN_CUBES:
            return None
        if self._knock_why() or (cell := self.knock_cell()) is None:
            return None
        return self._knock(cell)

    def tantrum(self, now: float) -> list[Action]:
        """Trigger B (filming, --knock-off): between games, the arm idle and no
        hold, his cube on the outer column is knocked off; else the plain
        ragequit (in a game: the person resigns, as "rage quit")."""
        why = self._knock_why() or self.hold_why()
        if not why and self.phase not in ("over", "idle"):
            why = f"not between games ({self.phase})"
        if not why and (cell := self.knock_cell()) is not None:
            return self._knock(cell)
        return [Log(f"tantrum: no knock ({why or 'no cube of mine on the outer column'})"), *self.ragequit(now)]

    def knock_started(self, now: float) -> list[Action]:
        """The Runner starts the knock now: the line with the motion."""
        self._said[KNOCK_LINE], self.dialogue = now, KNOCK_LINE
        return [Say(KNOCK_LINE, "mad", kind="announce")]

    def _knock_result(self, r: ArmResult, now: float) -> list[Action]:
        """Done: the cell is empty on record (the tidy-up never reaches for it).
        Refused before any motion: the plain ragequit. Failed: a fault."""
        if r.ok and r.cell is not None:
            self.board[r.cell] = EMPTY
            return [Log(f"knocked my cube off cell {r.cell}: empty on record")]
        if r.skip:
            line = RAGEQUIT_LINE
            self._said[line], self.dialogue = now, line
            out: list[Action] = [Log(f"knock refused ({r.why}): the plain ragequit"), Say(line, "mad")]
            return out + self._gesture("ragequit")
        self._fault_from, self.phase = self.phase, "fault"
        self.message = f"knocking my cube off failed: {r.why}"
        return self._say(failed_line(r.why), now, "sad")

    def _resign(self) -> list[Action]:
        """The person gave up: game over, Roberto's win. In a fault the game
        ends after Reset arm (the arm still needs it)."""
        if self.phase == "fault":
            self._fault_from = "over"
        else:
            self.phase = "over"
        self.winner, self.winning_line = ROBOT, None
        self.pending, self._step, self._episode = None, "", None
        self._react_mood, self.hint_cell, self._move_gesture_due = None, None, None
        self.message = "you gave up: another round whenever you like"
        self.score["robot"] += 1
        self.session_score["robot"] += 1
        if self.holding:  # a cube left from a failed placement: no cell's, put away first
            self._stray, self._clear_wait = True, True
        return [Log("the person gave up: Roberto wins by forfeit"), *self._remember()]

    def teach(self) -> list[Action]:
        if self.board[4] == EMPTY and self.phase in ("human", "idle", "over"):
            if self.phase == "human":
                self.hint_cell = 4
            else:
                self._teach_hint = True  # lit at the next new game
        self.emotion = "happy"
        many = self.staged_squares is not None and len(self.staged_squares) > 1
        return [Say(TEACH_LINE_SQUARES if many else TEACH_LINE, "happy")]

    def give_hint(self, now: float) -> list[Action]:
        if self.turn() != "human":
            line = HINT_NO_GAME if self.phase in ("idle", "over") else HINT_NOT_NOW
            return [Say(line, "thinking")]
        cell, why = G.hint(self.board, HUMAN)
        if cell is None:
            return []
        self.hint_cell = cell
        line = HINT_LINES[why].format(n=self._n(), cell=cell_name(cell))
        self._said[line] = now
        self._point_at(cell, False, now)
        return [Say(line, "happy")]

    def _point_at(self, cell: int, wait_clear: bool, now: float) -> None:
        if self.point_gestures and 0 <= cell <= 8:
            self.point_due = (cell, wait_clear, now)

    def start_point(self, cell: int) -> list[Action]:
        """The Runner found the arm free for a point (Runner._point_why)."""
        self.busy, self.arm = "point", "moving"
        return [Log(f"point at the {cell_name(cell)}"), Point(cell)]

    def _stock(self, now: float) -> list[Action] | None:
        """Early in a game with no cube on any staging square: ask once for
        Roberto's cubes, so the first robot turn does not stall."""
        if self._stock_said or self.phase != "human" or any(self.board):
            return None
        if self.staged or self.holding or now - self._started_at < STOCK_AFTER_S:
            return None
        self._stock_said = True
        return self._say(STOCK_LINE, now, "waiting")

    def _nudge(self, now: float) -> list[Action] | None:
        """One friendly prompt per turn after nudge_after_s of silence. Face
        and words only: the person may be reaching for the board."""
        if self.phase != "human" or self.busy or self.nudge_after_s <= 0:
            self._turn_key = None
            return None
        if self._onboarding:  # asking for a name: the turn's silence starts after it
            self._human_since = now
            return None
        key = tuple(self.board)
        if key != self._turn_key:
            self._turn_key, self._human_since, self._nudged = key, now, False
            return None
        # Silence counts from the person's last word and from the end of Roberto's
        # last line (a chat reply), never while an answer is pending: no "Tick
        # tock" on the heels of a reply (sim, 2026-12-05).
        since = max(self._human_since, self._quiet_until)
        stray_due = (
            bool(self.stray_cells) and self._stray_key is not None
            and self._stray_said != (self.games_started, tuple(self.board))
        )  # fmt: skip
        talk = self._small_talk(now, since, stray_due)
        if talk is not None:
            return talk
        if self._nudged or self.chat_busy or now - since < self.nudge_after_s or stray_due:
            return None  # a cube over a line gets its own line first (then the nudge may follow)
        self._nudged = True
        self.emotion = "waiting"  # the screen face looks toward the board
        return [Say(self._styled(NUDGE_POOL).format(n=self._n()), "waiting", kind="react")]

    def _small_talk(self, now: float, since: float, stray_due: bool) -> list[Action] | None:
        """One light line a game on the person's turn after SMALL_TALK_AFTER_S
        of quiet: not on the first move, not over a hold, a pending answer or
        a stray cube; the nudge's silence then counts from it."""
        if self.small_talk_after_s <= 0 or self._small_talk_game == self.games_started or self._nudged:
            return None
        if now < self._hush_until:
            return None
        if sum(1 for v in self.board if v) < 2 or self.chat_busy or stray_due or self.hold_why():
            return None
        if now - since < self.small_talk_after_s:
            return None
        left = [ln for ln in SMALL_TALK_LINES if ln not in self._small_talk_used]
        if not left:
            self._small_talk_used.clear()
            left = list(SMALL_TALK_LINES)
        line = self._line_rng.choice(left)
        self._small_talk_used.add(line)
        self._small_talk_game = self.games_started
        return self._say(line, now, "happy", kind="react")

    def smile_context(self) -> tuple[str, tuple[str, ...]]:
        """Why the person may be smiling, for the model, and the lines that fit."""
        b = self.board
        if self.phase in GAME_PHASES and G.winning_cells(b, HUMAN):
            return " They have two in a row and may see a winning move.", SMILE_PLAN_LINES
        if self.phase in GAME_PHASES and G.winning_cells(b, ROBOT):
            return " You threaten to win next turn, and they smile anyway.", SMILE_UNDER_PRESSURE_LINES
        return " They seem to enjoy the game.", SMILE_FUN_LINES

    def _stray_cube_line(self, now: float) -> list[Action] | None:
        """A cube over a cell line on the person's turn (stray_cells held
        STRAY_SAY_S, the arm idle): one line a turn naming the cell(s)."""
        cells = tuple(self.stray_cells)
        if self.phase != "human" or self.busy or not cells or self._onboarding or self.hold_why():
            self._stray_key = None
            return None
        key = tuple(self.board)  # any stray on this position: which cells may flicker
        turn = (self.games_started, tuple(self.board))  # once a turn: this game, this position
        if key != self._stray_key:
            self._stray_key, self._stray_since = key, now
            return None
        if now - self._stray_since < STRAY_SAY_S or self._stray_said == turn or self.chat_busy:
            return None
        self._stray_said = turn
        self._human_since = now  # a nudge, if any, only nudge_after_s after this line
        self.emotion = "waiting"
        if len(cells) == 1:
            line = STRAY_LINE.format(n=self._n(), cell=cell_name(cells[0]))
            self._point_at(cells[0], False, now)
        else:
            line = STRAY_LINE_TWO.format(n=self._n(), a=cell_name(cells[0]), b=cell_name(cells[1]))
        return [Log(f"a cube over a cell line? cells {list(cells)} part-filled"), *self._say(line, now, "waiting")]

    # anomalies

    def _anomaly(self, ev: Any, now: float) -> list[Action]:
        kind, cells = _kind(ev), tuple(ev.cells or ((ev.cell,) if ev.cell is not None else ()))
        if self.phase != "human" and kind == "VALID_MOVE":
            kind = "NOT_YOUR_TURN"
        key = (kind, cells)
        if (kind in MISSING_KINDS or kind == "DOUBLE_MOVE") and key != self._episode:
            if self._missing is None or self._missing[0] != key:
                self._missing = (key, now)
            hold = MISSING_HOLD_S if kind in MISSING_KINDS else DOUBLE_HOLD_S
            if now - self._missing[1] < hold or (kind == "DOUBLE_MOVE" and now - self.hand_seen_at < hold):
                return []  # maybe a hand over it: wait
        new = key != self._episode
        self._episode = key
        where = cells_name(cells)
        self.message = "put the board back the way it was"
        if kind in CHEATS:
            if not new:
                return []
            self._laugh_until = now + LAUGH_S
            pool = {"normal": CHEAT_LINES[kind], "calm": CHEAT_CALM_LINES[kind]}
            line = self._styled(pool).format(cells=where)
            out = self._said_kind(kind, line, now, "laughing")
            if out and cells:
                self._point_at(cells[0], True, now)  # only once the hands are off the board
            if not self.cheat_gestures:
                return [*out, Log(f"{kind}: face and words only (--cheat-gestures moves the arm)")]
            return out + self._outcome("cheat")
        if not new:
            return []
        if kind == "REMOVED_OWN_PIECE":
            line = self._vary(REMOVED_LINES).format(cells=where)
            return self._said_kind(kind, line, now, "waiting")
        if kind == "STOLE_ROBOT_PIECE":
            gone = tuple(c for c in cells if self.board[c] == ROBOT)
            moved_to = tuple(c for c in cells if self.board[c] != ROBOT)
            if gone and moved_to:  # vanished here, a black cube there: it slid (lab 2026-12-12)
                line = MOVED_ROBOT_LINE.format(a=cells_name(gone), b=cells_name(moved_to))
                return self._said_kind(kind, line, now, "confused")
            line = self._vary(LOST_SIGHT_LINES).format(cells=where)
            return self._said_kind(kind, line, now, "confused")
        # No gesture here, not even with --cheat-gestures: the piece was just
        # put down, so the hand is most likely still over the board.
        if kind == "ROBOT_PIECE_ADDED":
            return self._said_kind(kind, ROBOT_ADDED_LINE, now, "caught_cheating")
        if kind == "NOT_YOUR_TURN":
            return self._said_kind(kind, NOT_YOUR_TURN_LINE.format(cells=where), now, "caught_cheating")
        return [Log(f"unknown anomaly {kind}")]

    def _said_kind(self, kind: str, line: str, now: float, emotion: str) -> list[Action]:
        """A line for an anomaly kind, at most once per LINE_REPEAT_S per kind
        (the varied lines of one kind count as the same line)."""
        self.emotion = emotion
        last = self._said.get(("kind", kind))
        if last is not None and now - last < LINE_REPEAT_S:
            return []
        self._said[("kind", kind)] = now
        return self._say(line, now)

    def _resolved(self, now: float) -> list[Action]:
        self._episode = None
        self.message = ""
        self.emotion = "happy"
        out = self._say(THANKS_LINE, now)
        if self.phase in ("robot", "waiting_cube"):
            out += self._gate(now)
        return out

    # events

    def on_vision(
        self, observed: Sequence[str], staged: bool, stable: bool, now: float
    ) -> list[Action]:
        """A frame's debounced board and the staging flag. The Runner does not
        call this while the arm moves or settles."""
        self.staged = bool(staged)
        self.seen = self._view(observed)
        if not self.busy:
            self._clear_wait = False  # a fresh frame with the arm idle: the next clear or stow may go
        if not stable:
            return []
        self.observed = self._view(observed)
        if self.busy or self.phase == "clearing":
            return []  # tidying: his cubes leave the cells, no move and no theft
        if self.phase == "idle":
            if (seen := self._startup_seen(now)) is not None:
                return seen
            if self._wait_clear and not any(self.observed) and not self.wait_ref:
                return self._start_stocked(now)
            return []
        if self.phase in ("over", "fault"):
            return []
        return self._reconcile_observation(observed, now)

    def _reconcile_observation(self, observed: Sequence[str], now: float) -> list[Action]:
        ev = self.diff(self.board, self.observed, human=HUMAN, robot=ROBOT)
        kind = _kind(ev)
        if self.phase == "verify":
            missing = kind == "STOLE_ROBOT_PIECE" and tuple(ev.cells) == (self._last_placed,)
            if missing and (self.hand_placed or now - self._verify_since < VERIFY_S):
                return []  # the camera has not caught up with the cube yet
            self.phase, self.emotion = "human", "idle"
            self.message = (
                "I can't see my cube: fix the board in the UI if the camera misreads it"
                if missing
                else ""
            )
            if missing:
                # A missed detection after release is not evidence of cheating.
                self._unseen = self._last_placed
                self.observed = self._view(observed)
                return [Log(f"camera does not see my cube on cell {self._last_placed}: trusting the placement")]
        if kind not in MISSING_KINDS and kind != "DOUBLE_MOVE":
            self._missing = None  # the piece is back (or something else): start again
        if kind == "NO_CHANGE":
            if self._episode is not None:
                return self._resolved(now)
            if self.phase in ("robot", "waiting_cube"):
                return self._gate(now)
            return []
        if kind == "VALID_MOVE" and self.phase == "human":
            out = self._resolved(now) if self._episode is not None else []
            return out + self._accept_human(ev.cell if ev.cell is not None else ev.cells[0], now)
        return self._anomaly(ev, now)

    def on_command(self, cmd: dict, now: float) -> list[Action]:
        c = cmd.get("cmd")
        if c not in ("say", "voice", "social"):
            self.present_now()  # a button or a cell in the UI
        if c == "new_game":
            return self.new_game(now)
        if c == "new_player":
            return self.new_player(now)
        if c == "say":
            # Typed chat follows the voice grammar: commands, greetings and
            # praise at once, anything else to the model.
            return self.on_voice(str(cmd.get("text", "")), now)
        if c == "confirm_move":
            return self._confirm(now)
        if c == "board_clear":
            return self.board_clear_heard(now)
        if c == "set_cell":
            return self._set_cell(int(cmd.get("cell", -1)), str(cmd.get("mark") or ""), now)
        if c == "voice":
            return self.on_voice(str(cmd.get("text", "")), now)
        if c == "social":
            return self.on_social(str(cmd.get("event", "")), now)
        if c == "reset_arm":
            return self.reset_arm(now)
        return [Log(f"unknown command {cmd!r}")]

    def reset_arm(self, now: float, spoken: bool = False) -> list[Action]:
        """Reset arm (the button, Shift+R, or `spoken`: the voice): retreat
        home, unless the stop is unconfirmed or the arm is busy (said aloud
        when spoken)."""
        if self.stop_unconfirmed:
            self.message = "the stop is not confirmed: use the E-stop, restart the runner"
            out: list[Action] = [Log("reset arm refused: the stop is not confirmed")]
            return out + (self._say(VOICE_RESET_UNCONFIRMED_LINE.format(n=self._n()), now, "sad") if spoken else [])
        if self.busy:
            self.message = "the arm is busy"
            return self._say(VOICE_RESET_BUSY_LINE.format(n=self._n()), now, "waiting") if spoken else []
        if spoken and self.palm_hold:  # a voice never lifts a palm still up; the button may
            return [Log("voice reset refused: the open palm is still up"),
                    *self._say(VOICE_RESET_PALM_LINE.format(n=self._n()), now, "waiting")]  # fmt: skip
        if spoken and self.away_hold:  # nor moves the arm with the player out of view
            return [Log("voice reset refused: the player is out of view"),
                    *self._say(VOICE_RESET_AWAY_LINE.format(n=self._n()), now, "waiting")]  # fmt: skip
        self.busy = "retreat"
        self.arm = "moving"
        self.palm_hold = self.voice_hold = self._palm_halted = self._away_halted = False
        said = self._say(VOICE_RESET_LINE.format(n=self._n()), now, "thinking") if spoken else []
        self._reset_said = bool(said) and self.phase == "fault"  # _recover only runs from a fault
        return [Log(f"reset arm{' (voice)' if spoken else ''}: retreat home"), *said, Retreat()]

    def voice_reset_wanted(self, text: str) -> bool:
        """`text` (lowercase) is a spoken Reset arm: the arm halted or faulted
        and an order (VOICE_RESET_ORDER, no negation, no question), not a
        goodbye, talk about a reset or Roberto's own last line heard back."""
        stuck = self.phase == "fault" or self.arm == "halted"
        if not stuck or VOICE_BYE.search(text) or VOICE_STOP.search(text):
            return False  # a goodbye, or a stop or wait word anywhere: never a reset
        if VOICE_RESET_TALK.search(text) or self._echo(text):
            return False
        return command_heard(VOICE_RESET_ORDER, text) is not None

    def _echo(self, text: str) -> bool:
        """`text` is a run of two words or more of Roberto's last line (his own
        voice heard back; a one-word answer to "shall we continue?" is the person)."""
        said = re.findall(r"[a-z']+", self.dialogue.lower())
        w = re.findall(r"[a-z']+", text)
        return len(w) >= 2 and any(said[i : i + len(w)] == w for i in range(len(said) - len(w) + 1))

    # voice and social

    def _free(self) -> bool:
        """Roberto may turn to the person: no arm job, nothing he must do, no
        open palm asking him to wait."""
        return not self.busy and not self.hold_why() and self.phase in SOCIAL_PHASES

    def _greet(self, line: str, now: float) -> list[Action]:
        if self.busy:
            return [Log(f"wave ignored: the arm is busy ({self.busy})")]
        if now - self._waved_at < WAVE_COOLDOWN_S:
            return []
        self._waved_at = now
        out = self._say(line, now, "happy")
        moves = self._free() and self.social_motion
        return out + (self._gesture("wave") if moves else [])

    def _voice_stop(self, t: str, now: float) -> list[Action] | None:
        """A spoken stop: any stop word halts a running motion (and holds the
        next); a stop said as a command holds the next motion in a game; "go
        on" ends that hold. None: not about stopping."""
        if self.busy in MOTIONS and (VOICE_STOP_ANYWHERE.search(t) or VOICE_STOP_COMMAND.search(t)):
            self.voice_hold = True
            return [Halt("asked to stop", STOP_HALT_LINE, self._vary(VOICE_HOLD_LINES))]
        if VOICE_STOP_COMMAND.search(t) and (self.phase in (*GAME_PHASES, "clearing") or self.busy):
            if self.voice_hold:
                return []
            self.voice_hold = True
            return self._say(self._vary(VOICE_HOLD_LINES), now, "waiting")
        if self.voice_hold and self.phase != "fault" and VOICE_GO_ON.search(t) and not VOICE_STOP.search(t):
            self.voice_hold = False
            return self._say(self._vary(VOICE_RESUME_LINES), now, "happy")
        return None

    def _voice_noise(self, t: str) -> str:
        """Why `t` is most likely noise turned into a word (lab 2026-12-11:
        "Whoosh.", "Shh.", "Cube.", "Pearl." heard while the arm moved): one
        word that is no answer or command (VOICE_ONE_WORD, the player's name),
        or under VOICE_MOVING_MIN_WORDS words while the arm moves. A stop,
        reset or go-on always passes, and so does any answer to a name question."""
        known = (VOICE_STOP, VOICE_RESET_ORDER, VOICE_GO_ON, VOICE_NEW, VOICE_BYE, VOICE_RAGEQUIT, VOICE_HINT,
                 VOICE_HELLO, VOICE_SCORE, VOICE_CUBES, VOICE_TIDY, VOICE_DIFFICULTY_WORDS, YES_ANSWER, NO_ANSWER)  # fmt: skip
        if self._onboarding or any(rx.search(t) for rx in known):
            return ""
        words = re.findall(r"[a-z'-]+", t)  # "Toe-fool." is one word (lab 2026-12-11)
        name = str((self.player or {}).get("name") or "").lower()
        if len(words) == 1 and words[0] not in VOICE_ONE_WORD and words[0] != name:
            return "one word, no answer or command"
        if self.busy and len(words) < VOICE_MOVING_MIN_WORDS:
            return "short, the arm is moving"
        return ""

    def on_voice(self, text: str, now: float) -> list[Action]:
        """What the person said aloud (the browser's speech recognition)."""
        t = text.strip().lower()
        if not t:
            return []
        if (why := junk(t)) and not VOICE_STOP.search(t):
            # Whisper on noise, or the page's own recogniser: the server's /voice
            # gate (stt.judge) does not see every path in.
            return [Log(f"voice: {text.strip()!r} {why}, dropped")]
        if why := self._voice_noise(t):
            return [Log(f"voice: {text.strip()!r} {why}, dropped")]
        last, key = self._last_voice, " ".join(re.findall(r"[a-z0-9']+", t))
        if last is not None and last[0] == key and now - last[1] < VOICE_DUP_S and not VOICE_STOP.search(t):
            self._human_since = now  # still the person speaking: no nudge
            return [Log(f"voice: {text.strip()!r} again within {VOICE_DUP_S:g} s, dropped")]  # one sentence twice
        self._last_voice = (key, now)
        out: list[Action] = [Say(text.strip(), None, "human")]
        self._human_since = now  # the person is engaged: no nudge yet
        if not VOICE_HELLO.search(t):
            self.present_now()
        if (stop := self._voice_stop(t, now)) is not None:
            return out + stop
        if VOICE_HUSH.search(t) and not VOICE_STOP_ANYWHERE.search(t):
            self._hush_until, self._conv_until = now + HUSH_S, -1e9
            return out + self._say(HUSH_LINE, now, "waiting")
        if self.voice_reset_wanted(t):  # before anything else: the Runner treats it as Reset arm
            return out + self.reset_arm(now, spoken=True)
        if (reply := self._voice_profile(text, t, now)) is not None:
            return out + reply
        if (reply := self._voice_game_command(t, now)) is not None:
            return out + reply
        if (reply := self._voice_answer(text, t, now)) is not None:
            return out + reply
        hushed = now < self._hush_until
        if (self.addressed_only or hushed) and not (VOICE_ADDRESSED.search(t) or (now < self._conv_until and not hushed)):
            # --addressed-only (lab 2026-12-12: he chatted along with everyone in
            # the lab): open talk goes to the model only with his name in it, or
            # within CONV_S of his question or of the last talk with him.
            return [Log(f"voice: {text.strip()!r} not addressed to Roberto, not answered")]
        self._conv_until = now + CONV_S
        self._hush_until = -1e9  # spoken to by name: the hush ends
        return [*out, self.chat(text.strip())]

    def _voice_profile(self, text: str, t: str, now: float) -> list[Action] | None:
        # Asked for a name with nobody known, "I'm Kai, a new player" is the answer.
        answer = self._onboarding and self.player is None and parse_intro(text)[0] is not None
        if self.personalize and VOICE_NEW_PLAYER.search(t) and not answer:
            return self.new_player(now)
        if VOICE_NO_TITLE.search(t):
            return self.set_address("", now)
        if (m := VOICE_ADDRESS.search(t)) is not None:
            return self.set_address(TITLES[m.group(1).replace("'", "")], now)
        if (st := voice_style(t)) is not None:
            return self.set_style(st, now)
        if self.personalize and not self._onboarding:
            if WRONG_NAME.search(t):
                self._onboarding, self._correcting, self._intro_level = True, True, None
                return self._say(WRONG_NAME_LINE, now, "confused")
            if (n := explicit_name(t)) is not None:
                # "My name is Kai and I'm an expert": the level too (lab 2026-12-12).
                level = parse_intro(text)[1]
                renamed = self.rename(n, now)
                if level is not None and level != self.level:
                    renamed += self.set_difficulty(level, now)
                return renamed
        return None

    def _voice_game_command(self, t: str, now: float) -> list[Action] | None:
        explicit = self.personalize and not self._onboarding and VOICE_DIFFICULTY_WORDS.search(t)
        if explicit and (d := voice_difficulty(t)) is not None:
            # Before "new game": "new game, very hard" keeps the difficulty too.
            changed = self.set_difficulty(d, now)
            return changed + (self.new_game(now) if command_heard(VOICE_NEW, t) else [])
        if command_heard(VOICE_NEW, t):
            return self.new_game(now)
        if board_clear_said(t):
            return self.board_clear_heard(now)
        if self.knock_off and command_heard(VOICE_TANTRUM, t):
            return self.tantrum(now)
        if ragequit_heard(t):  # "show me your rage quit" is a demo, never a forfeit
            return self.ragequit(now, demo=bool(VOICE_RAGE_DEMO.search(t)))
        if VOICE_BYE.search(t):
            self._bye_said = True
            return self._farewell(now)
        if (self.phase == "fault" or self.arm == "halted") and VOICE_RESET_WISH.search(t):
            # Negated, asked or not on the list ("don't continue", "keep
            # going"): nothing moves, never the model, and he says how.
            return [Log("voice reset not an order: nothing moves"),
                          *self._say(RESET_BY_HAND_LINE.format(n=self._n()), now, "waiting")]  # fmt: skip
        if VOICE_RESET.search(t):
            return [Log(f"voice reset ignored in phase {self.phase}")]
        tidy = VOICE_TIDY.search(t) or (self.phase == "over" and VOICE_CLEAR_CMD.search(t))
        mine = tidy and VOICE_TIDY_MINE.search(t[: tidy.start()])
        if tidy and not VOICE_TIDY_NOT.search(t) and not mine:  # "no" anywhere: "tidy up? no, not yet"
            return self.tidy_heard(now)
        return None

    def _voice_answer(self, text: str, t: str, now: float) -> list[Action] | None:
        if self.personalize and self._onboarding:
            return self._onboard_reply(text.strip(), now)
        if self.personalize and (d := voice_difficulty(t)) is not None:
            return self.set_difficulty(d, now)
        if VOICE_SCORE.search(t):
            return self._answer(self.score_answer(), now)
        if VOICE_CUBES.search(t):
            return self._answer(self.cubes_answer(), now)
        if VOICE_BOARD_Q.search(t):
            return self._answer(self.board_answer(), now)
        if VOICE_TEACH.search(t):
            return self.teach()
        if VOICE_HINT.search(t):
            return self.give_hint(now)
        if (d := self._demo_of(t)) is not None:
            return self.demo(*d, now)
        if VOICE_MOVE.search(t):
            return self._say(MOVE_LINE, now, "thinking")
        if VOICE_YOU_START.search(t) and self.phase == "human":
            return self.you_start(now)
        if self.turn() == "human" and VOICE_GO.search(t.strip()):
            return self._say(self._vary(GO_LINES).format(n=self._n()), now, "happy")
        if VOICE_MEET.search(t):  # not praise (lab 2026-12-12: "My circuits are blushing")
            return self._say(MEET_LINE.format(n=self._n()), now, "happy")
        if VOICE_PRAISE.search(t):
            line = self._line_rng.choice(PRAISE_LINES)
            said = self._say(line, now, "celebrate")
            moves = said and self._free() and self.social_motion
            return said + (self._gesture("nod") if moves else [])
        if VOICE_HELLO.search(t):
            return self._hello(HELLO_POOL, now)
        return None

    def _answer(self, line: str, now: float) -> list[Action]:
        """A line the person asked for: said even when it repeats."""
        self._said[line], self.dialogue = now, line
        return [Say(line)]

    def score_answer(self) -> str:
        """Today's score (this session) and, for a known player, the all-time one."""

        def draws(n: int) -> str:
            return f"there was {n} draw" if n == 1 else f"there were {n} draws"

        def wins(n: int) -> str:
            return f"{n} win" if n == 1 else f"{n} wins"

        t = self.session_score
        line = f"Today I have {wins(t['robot'])}, you have {t['human']}, and {draws(t['draw'])}."
        if self.player is not None:
            a = self.score
            line += (f" All-time, {self.name}: I have {wins(a['robot'])}, you have {a['human']}, "
                     f"and {draws(a['draw'])}, in {sum(a.values())} games.")  # fmt: skip
        if t["robot"] != t["human"]:
            lead = "I'm ahead" if t["robot"] > t["human"] else "You're ahead"
        else:
            lead = "We're level"
        return f"{line} {lead} today."

    def cubes_needed(self) -> int:
        """Black cubes this game still needs on the staging squares: 4 when the
        person starts, 5 when Roberto does, less those already placed, at most
        the squares in use (one square is refilled after each pick)."""
        n = len(self.staged_squares or [])
        total = 5 if self.robot_first else 4
        if self.phase not in ("idle", "over"):
            total -= self.board.count(ROBOT)
        return max(0, min(n, total))

    def board_answer(self) -> str:
        """Where the cubes are, from the board of record."""
        def where(mark: str) -> str:
            cells = [CELL_NAMES[j] for j in range(9) if self.board[j] == mark]
            return " and ".join([", ".join(cells[:-1]), cells[-1]] if len(cells) > 1 else cells) or "nowhere yet"
        if HUMAN not in self.board and ROBOT not in self.board:
            return "The board is empty."
        return f"Your red cubes: {where(HUMAN)}. My black ones: {where(ROBOT)}."

    def cubes_answer(self) -> str:
        sq = self.staged_squares
        if sq is None:
            return CUBES_UNKNOWN_LINE
        k, need = sum(sq), self.cubes_needed()
        seen = f"I see {k} black cube{'' if k == 1 else 's'} on my staging squares"
        if k >= need:
            return f"Yes, {seen}, and I need {need}."
        where = "Please put one on my staging square." if len(sq) == 1 else "Please put them on my staging squares."
        return f"{seen}, but I need {need}. {where}"

    @staticmethod
    def _demo_of(t: str) -> tuple[str, str, str] | None:
        for rx, needs_ask, gesture, mood, line in DEMOS:
            if rx.search(t) and (not needs_ask or DEMO_ASK.search(t)):
                return gesture, mood, line
        return None

    def chat(self, text: str) -> Chat:
        """An open question, with what the model needs to know right now."""
        return Chat(
            text, self.live_state(), human_turn=self._live_turn() == "human",
            player_epoch=self.player_epoch, x_new=self._x_new,
        )  # fmt: skip

    def ungrounded(self, reply: str, ask: Chat) -> str:
        """Why a model reply must not be said ("" when it may): it suggests a
        taken cell, praises a move when no red X came since Roberto's last line,
        or (a reaction) offers easier play when the person has not just lost."""
        t = (reply or "").lower()
        lost = self.phase == "over" and self.winner == ROBOT
        won = self.phase == "over" and self.winner == HUMAN
        if MOVE_PRAISE.search(t) and not (ask.x_new or self._x_new or won):
            return "it praises a move nobody made"
        spans = self._claim_spans(t)
        if (why := self._claim_ungrounded(t, spans)) or (why := self._suggestion_taken(t, spans)):
            return why
        if ask.purpose == "react" and EASIER_OFFER.search(t) and not lost:
            return "it offers easier play mid-game"
        return ""

    def _claim_spans(self, t: str) -> list[tuple[int, int, str]]:
        """Where a reply says whose pieces are where: (start, end, mark) per
        claim, up to the next suggestion word or claim in its sentence ("you
        have the top left, so try the centre": the claim ends at "try"). Mark
        "" in a sentence that claims both sides' pieces (not checked as
        pieces, and not as a suggestion either)."""
        out = []
        for s in re.finditer(r"[^.!?;]+[.!?;]*", t):
            text = s.group()
            claims = sorted([*PLAYER_CLAIM.finditer(text), *ROBOT_CLAIM.finditer(text)], key=lambda m: m.start())
            both = bool(PLAYER_CLAIM.search(text)) and bool(ROBOT_CLAIM.search(text))
            for n, m in enumerate(claims):
                nxt = claims[n + 1].start() if n + 1 < len(claims) else len(text)
                sug = SUGGESTION.search(text, m.end(), nxt)
                end = sug.start() if sug else nxt
                mark = "" if both else (HUMAN if PLAYER_CLAIM.fullmatch(m.group()) else ROBOT)
                out.append((s.start() + m.start(), s.start() + end, mark))
        return out

    def _claim_ungrounded(self, t: str, spans: list[tuple[int, int, str]]) -> str:
        """A claim naming a cell where the claimed side has no piece ("You have
        two in a row, top middle and bottom middle" with the red X on 7 and 8,
        lab 2026-12-09), or calling cells "in a row" of which no two share a line."""
        for a, b, mark in spans:
            sent = max(t.rfind(ch, 0, a) for ch in ".!?;") + 1
            # A plan: "if you take the centre(,) you have ..." (the verb in the if-clause), or the claim
            # itself in it ("if you put a cube on ..."); "if you want, you have ..." is an aside.
            inside = re.search(r"\b(if|unless)\b[^,]*$", t[sent:a]) and LINE_HYPOTHETICAL.search(t[sent:b])
            plan = LINE_HYPOTHETICAL.search(t[sent:a]) or inside
            asks_for = re.search(r"\b(can|could|would|will|did|do|won't)\s*$", t[sent:a])  # "could you put ..."
            if not mark or ASKING.match(t[sent:a]) or plan or asks_for:
                continue  # a direct question or a plan ("if you take ...") claims nothing
            named = cells_mentioned(t[a:b])
            if wrong := [c for c in named if self.board[c] != mark]:
                return f"it names the {cell_name(wrong[0])}, where {_who(mark)} has no piece"
            cells = sorted(set(named))
            pairs = [(i, j) for i in cells for j in cells if i < j]
            if IN_A_ROW.search(t[a:b]) and pairs and not any({i, j} <= set(ln) for i, j in pairs for ln in G.LINES):
                return f"it calls the {cells_name(cells)} a row"
            if why := self._line_claim_ungrounded(t[a:b], mark):
                return why
        return ""

    def _line_claim_ungrounded(self, part: str, mark: str) -> str:
        """A claim naming a whole line ("three cells in a row at the top") must
        find that many of the claimed side's pieces on it (the count said, else
        two for "in a row", else one); a diagonal on either one."""
        if LINE_NONE.search(part):
            return ""  # says what is not there ("nothing on the top row", "two, not three")
        counts = [(c.start(), LINE_COUNT[c.group(1)]) for c in LINE_COUNT_RX.finditer(part)]
        marks_at = sorted(m.start() for rx, _ in LINE_MENTION for m in rx.finditer(part))
        # Each count belongs to the next line named after it ("two in the top row"),
        # else to the last one before it ("the top row: three").
        owned: dict[int, int] = {}
        for pos, v in counts:
            owner = next((p for p in marks_at if p > pos), None)
            owned.setdefault(owner if owner is not None else max((p for p in marks_at if p < pos), default=-1), v)
        for rx, lines in LINE_MENTION:
            for m in rx.finditer(part):  # every mention, each with its own count
                n = owned.get(m.start(), 2 if IN_A_ROW.search(part) else 1)
                if not any(sum(self.board[c] == mark for c in ln) >= n for ln in lines):
                    return f"it claims {n} on {m.group(0)}, where {_who(mark)} has fewer"
        return ""

    def _suggestion_taken(self, t: str, spans: list[tuple[int, int, str]]) -> str:
        """A suggestion naming a taken cell; the cells a claim names (its own
        side's pieces, checked by _claim_ungrounded) do not count."""
        if not SUGGESTION.search(t):
            return ""
        rest = list(t)
        for a, b, _ in spans:
            rest[a:b] = " " * (b - a)
        taken = [c for c in cells_mentioned("".join(rest)) if self.board[c] != EMPTY]
        return f"it suggests the {cell_name(taken[0])}, which is taken" if taken else ""

    def _live_turn(self) -> str | None:
        """Whose turn as the person hears it: after "Your turn!" (verify) it is
        theirs, though turn() still drives the camera's mover with "robot"."""
        return "human" if self.phase == "verify" else self.turn()

    def _whose_turn(self) -> str:
        person = self.name or "the person"
        turn = self._live_turn()
        if turn == "human":
            if self.phase == "verify" and self.hand_placed and self._last_placed is not None:
                return (f"HUMAN ({person} first puts your black O on the {cell_name(self._last_placed)} "
                        "for you, then a red X; not you)")  # fmt: skip
            return f"HUMAN ({person} must put a red X on the board now, not you)"
        if turn == "robot":
            if self.phase == "waiting_cube":
                return "ROBERTO (waiting for a black cube on a staging square)"
            if self.busy == "place" and self.pending is not None:
                return f"ROBERTO (your arm is placing your black O on the {cell_name(self.pending)})"
            return "ROBERTO (your arm is about to place your black O)"
        if self.phase == "clearing":
            return "NOBODY (no game is running: your arm is putting your black cubes back on the staging squares)"
        if self.phase == "fault":
            return "NOBODY (your arm stopped: waiting for Reset arm)"
        if self.phase == "over":
            res = {HUMAN: f"{person} won", ROBOT: "you won"}.get(self.winner or "", "a draw")
            return f"NOBODY (game over: {res})"
        if self.phase == "idle" and self._wait_clear:
            return "NOBODY (no game is running: waiting for the board to be cleared)"
        return "NOBODY (no game is running)"

    def live_state(self) -> str:
        """[LIVE STATE]: every fact the model may use about the board, the cubes,
        the score and the person, at the end of every chat and reaction prompt."""
        names = {HUMAN: "red X", ROBOT: "black O", EMPTY: "empty"}
        who = self.name or "the person"
        board = "; ".join(f"{i} {cell_name(i)}: {names.get(v, v)}" for i, v in enumerate(self.board))
        empty = ", ".join(f"{i} {cell_name(i)}" for i, v in enumerate(self.board) if v == EMPTY) or "none"
        if self._last_move is None:
            last = "none yet"
        else:
            mark, c = self._last_move
            mover = f"{who}'s red X" if mark == HUMAN else "Roberto's black O"
            last = f"{mover} on cell {c} ({cell_name(c)})"
        sq = self.staged_squares
        if sq is None:
            staging = "Staging squares: unknown"
        else:
            have = [i + 1 for i, v in enumerate(sq) if v]
            nums = f" (squares {', '.join(map(str, have))})" if have else ""
            staging = f"Staging squares with a black cube: {len(have)} of {len(sq)}{nums}"

        def score(sc: dict) -> str:
            return f"Roberto {sc['robot']}, {who} {sc['human']}, draws {sc['draw']}"

        today = f"Score today (this session): {score(self.session_score)}"
        if self.player is not None:
            games = sum(self.score.values())
            ever = f"All-time score with {who}: {score(self.score)} ({games} games)"
        else:
            ever = "All-time score: unknown (you do not know this person yet)"
        if not self.presence_live:
            cam = "Person camera: no person reader"
        else:
            parts = ["a person is in view" if self.person_present else "nobody in view"]
            if (mood := MOOD_WORDS.get(self.person_mood)) is not None:
                parts.append(f"looks {mood}")
            sign = self._last_sign.replace("_", " ") if self._last_sign not in ("", "none") else "none"
            parts.append(f"last hand sign: {sign}")
            n = self.spectators
            watch = f"{n} spectator{'s' if n > 1 else ''} watching" if n else "no spectators"
            parts.append(watch + (" (smiling)" if n and self.spectator_happy else ""))
            cam = "Person camera: " + ", ".join(parts)
        name = f"The person is called {self.name}" if self.name else "The person's name: unknown"
        if self.address:
            name += f"\nAddress them as: {self.address}"
        name += f"\nStyle: {self.style}. {STYLE_PROMPT[self.style]}"
        return "\n".join((
            "[LIVE STATE]",
            "The person plays red X (red cubes), you play black O (black cubes).",
            f"Board (cell: mark): {board}",
            f"Empty cells: {empty}",
            f"Last move: {last}",
            f"Whose turn: {self._whose_turn()}",
            staging, today, ever,
            f"Difficulty: Roberto plays {G.difficulty(self.level)}",
            cam, name,
            "[END LIVE STATE]",
        ))  # fmt: skip

    def _react_to(
        self, signal: str, now: float, extra: str = "", fallback: str = "", move: bool = False,
        keep: bool = False,
    ) -> list[Action]:
        """Ask the model for a fresh reaction to `signal` (REACTIONS). The face
        shows at once; [] while onboarding, while Roberto is still talking
        (spontaneous ones), while the last reaction is too recent, or the same
        sign or mood had one lately. `move`: about this move only (no arm, and
        dropped if the board moved on before the answer)."""
        what, lines, gesture, face = REACTIONS[signal]
        if move:
            self._react_mood, self._react_until = face, now + REACT_S  # the face, always
        # Nothing is used up here: the same sign or mood may react later.
        if self._onboarding:
            return []  # Roberto asked for a name: no words over the answer
        if not move and now < self._hush_until:
            return []  # "be quiet": no spontaneous reactions
        if self.chat_busy or (not move and now < self._quiet_until):
            # The model is the person's now, or Roberto is still talking (a move's
            # quip is about the move, it may follow): a hand sign waits (`keep`).
            if keep and (self._held_sign is None or self._held_sign[0] != signal):
                self._held_sign = (signal, now)
            return []
        if now - self._reacted_at < REACT_COOLDOWN_S:
            return []
        if not move and now - self._signal_at.get(signal, -1e9) < REACT_REPEAT_S:
            return []
        self._reacted_at = now
        self._signal_at[signal] = now
        self._held_sign = None
        self._react_mood, self._react_until = face, now + REACT_S
        moves = not (move or self.quiet or not self.social_motion or self.hold_why())
        names = SOCIAL_GESTURES + (BOLD_GESTURES if self.cheat_gestures else ())
        rules = REACT_RULES + (
            f"; you may end with one arm gesture as [GESTURE: name] from: {', '.join(names)}, only when it fits"
            if moves else "; no gestures"
        )
        ctx = self.live_state()
        if (mood := MOOD_WORDS.get(self.person_mood)) is not None:
            ctx += f"\nRight now the person looks {mood}."
        return [Chat(
            f"({what}{extra})", f"{ctx}\n{rules}.", human_turn=self._live_turn() == "human", purpose="react",
            fallback=fallback or self._line_rng.choice(lines), gesture=gesture if moves else "",
            face=face, epoch=sum(1 for v in self.board if v) if move else None,
            player_epoch=self.player_epoch, x_new=self._x_new,
        )]  # fmt: skip

    def on_react_reply(self, reply: str, ask: Chat, now: float) -> list[Action]:
        """The model's reaction, or "" when it was too slow: one line, maybe a
        gesture. A quip the placement waited for lets it start right after."""
        waited = ask.epoch is not None and self._quip_wait is not None and self._quip_wait[0] == ask.epoch
        if waited:
            self._quip_wait = None
        out = self._react_reply(reply, ask, now)
        if waited and self.phase == "robot" and self._step == "gate" and not self.busy:
            out += self._gate(now)
        return out

    def _react_reply(self, reply: str, ask: Chat, now: float) -> list[Action]:
        if ask.epoch is not None and ask.epoch != sum(1 for v in self.board if v):
            return [Log("reaction dropped: the board moved on")]
        if ask.epoch is not None and self._arm_started == ask.epoch:
            return [Log("reaction dropped: his arm already started (it would sound after his own move)")]
        if ask.player_epoch != self.player_epoch:
            return [Log("reaction dropped: the player changed")]
        if self.phase == "fault" or self.halt_line:
            # After "Stopped..." or a failed move a quip about the game sounds
            # wrong (desk rehearsal 2026-12-05: "Go for the win!" after a stop).
            return [Log("reaction dropped: the arm was stopped or failed")]
        if self._onboarding:
            return [Log("reaction dropped: asking for a name")]
        why = self.ungrounded(react_text(reply), ask) if reply else ""
        text = chat_line(react_text(reply)) if reply and chat_reply_ok(reply) and not why else ""
        tag = GESTURE_TAG.search(reply or "")
        word = (tag.group(1).strip() if tag else "") if text else ask.gesture
        line = text or ask.fallback
        self._said[line], self.dialogue = now, line
        out: list[Action] = [Log(f"reaction not said ({why}): {reply[:80]!r}")] if why else []
        # a quip about the move is said before the arm starts on purpose (the
        # placement waited for it): never dropped; a sign or mood reaction may be
        out.append(Say(line, ask.face or None, kind="" if ask.epoch is not None else "react"))
        allowed = SOCIAL_GESTURES + (BOLD_GESTURES if self.cheat_gestures else ())
        if gesture := arm_gesture(word, allowed):
            why = self._arm_still()
            if not why and ask.epoch is not None and ask.epoch == self._move_gestured:
                why = "one move gesture a turn"
            if why:
                out.append(Log(f"reaction gesture {gesture} skipped: {why}"))
            else:
                acts = self._gesture(gesture)
                if ask.epoch is not None and any(isinstance(a, Gesture) for a in acts):
                    self._move_gestured, self._move_gesture_due = ask.epoch, None  # the turn's one
                out += acts
        elif bold := arm_gesture(word, VALID_ARM_GESTURES):
            out.append(Log(f"reaction gesture {bold} skipped: only with --cheat-gestures"))
        elif gesture_word(word) not in NO_GESTURE_WORDS | {""}:
            out.append(Log(f"reaction gesture {word!r}: no arm gesture for it"))
        return out

    def answer_gesture(self, reply: str, line: str, now: float) -> list[Action]:
        """The model's chat answer `line` (from `reply`) opens with yes or no:
        a nod or the gentle "no", under the reaction gestures' rules and their
        shared cooldown; nothing when the reply named its own gesture."""
        if GESTURE_TAG.search(reply or ""):
            return []
        t = (line or "").lstrip()
        name = "nod" if YES_ANSWER.match(t) else "no" if NO_ANSWER.match(t) else ""
        if not name:
            return []
        return self._social_gesture(name, now, "answer")

    def _social_gesture(self, name: str, now: float, what: str, cooldown: bool = True) -> list[Action]:
        """A social gesture under the reaction gestures' rules (_arm_still and
        the shared REACT_COOLDOWN_S, which it then uses; `cooldown` False:
        the arm only, the goodbye's wave)."""
        if self.quiet:
            return []
        why = self._arm_still()
        if not why and cooldown and now - self._reacted_at < REACT_COOLDOWN_S:
            why = f"a reaction {now - self._reacted_at:.1f} s ago"
        if why:
            return [Log(f"{what} gesture {name} skipped: {why}")]
        self._reacted_at = now
        return self._gesture(name)

    def hold_why(self) -> str:
        """Why no motion may start now for the person ("" none): an open palm,
        a spoken wait, or the player out of view."""
        if self.palm_hold:
            return "open palm"
        if self.voice_hold:
            return "asked to wait"
        if self.away_hold or self._away_let_go_stale():
            return "the player is away"  # let go in another game, phase or move: held until re-read
        return ""

    def _arm_still(self, phases: Collection[str] = SOCIAL_PHASES) -> str:
        """Why a social gesture leaves the arm still now; "" when it may move.
        `phases`: where it may (the robot turn's think slot for a move gesture)."""
        if self.quiet:
            return "quiet"
        if not self.social_motion:
            return "no social motion"
        if self.busy:
            return f"the arm is busy ({self.busy})"
        if self.holding:
            return "a cube in my gripper"
        if self.parked:
            return "the arm waits on a square"
        if why := self.hold_why():
            return why
        if self.phase not in phases:
            return f"not now ({self.phase})"
        return ""

    def on_person(self, ev: Any, now: float) -> list[Action]:
        """An event of the person reader (mac/person.py PersonEvent: kind, value)."""
        kind, value = str(ev.kind), str(ev.value)
        # Only the hand going down ends a hold: "left" can be a raised palm
        # hiding the face, and a quiet camera ends the gesture ("none") too.
        if kind == "gesture" and value == "none":
            if self.palm_hold:
                self.palm_hold = self._palm_in_motion = False
                return [Log("palm down: the next move may start")]
            return []
        if kind == "gesture":
            self._last_sign = value
            if value == "wave":  # as on_social: after an absence, a new player
                return self._hello(WAVE_LINES, now)
            self.present_now()
            if value == "open_palm":  # a hold, said at once: never left to the model
                if self.palm_hold:
                    return []
                self.palm_hold = True
                self.palm_since, self._palm_halted, self._palm_said = now, False, True
                if self.busy in MOTIONS:  # halted PALM_HALT_EXTRA_S on if it is still up (tick)
                    self._palm_said, self._palm_in_motion = False, True  # PALM_LINE if the motion ends first
                    return [Log("open palm during a motion: halting if it stays up")]
                if self._onboarding:  # a hand up while giving the name: hold, say nothing
                    return [Log("open palm: holding (asking for a name, so nothing said)")]
                return self._say(PALM_LINE, now, "waiting")
            return self._react_to(value, now, keep=True) if value in REACTIONS else []
        if kind == "mood":
            self.person_mood = value
            return self._mood_reaction(value, now)
        if kind == "age":
            return self.on_age(value)
        if kind == "spectators":
            return self._spectators(int(value) if value.isdigit() else 0, now)
        if kind == "spectator_mood":
            self.spectator_happy = value == "happy"
            return self._spectator_smile(now) if self.spectator_happy else []
        if kind == "left":  # as the reader: whoever comes next gets their own mood event
            self.person_mood, self._last_sign = "neutral", ""
        return []

    def _social_moment_ok(self, now: float) -> bool:
        """A spectator line may come now: no fault, no tidy-up or cheat episode,
        Roberto not talking or asking a name, no chat answer pending."""
        if self.phase in ("fault", "clearing") or self._onboarding or self._episode is not None:
            return False
        return not self.chat_busy and now >= self._quiet_until and not self.board_moved

    def _spectators(self, n: int, now: float) -> list[Action]:
        before, self.spectators = self.spectators, max(0, n)
        if before or not n or self._audience_said or not self._social_moment_ok(now):
            return []
        self._audience_said = True
        return self._say(self._vary(AUDIENCE_LINES), now, "happy", kind="react")

    def _spectator_smile(self, now: float) -> list[Action]:
        if not self.spectators or now - self._moment_at > SPECTATOR_MOMENT_S:
            return []
        if self._spectator_game == self.games_started or not self._social_moment_ok(now):
            return []
        self._spectator_game = self.games_started
        return self._say(self._vary(SPECTATOR_SMILE_LINES), now, "happy", kind="react")

    def _away_key(self) -> tuple[int, str, int]:
        """Game, phase and move (cubes on the board; not counted while clearing,
        which takes one off per cube)."""
        moves = -1 if self.phase == "clearing" else sum(c != EMPTY for c in self.board)
        return (self.games_started, self.phase, moves)

    def _away_let_go_stale(self) -> bool:
        """The away hold let go (--away-go-on) in another game, phase or move."""
        return self._away_gone_on and self._away_gone_key != self._away_key()

    def on_player_gone(self, gone: float | None, now: float, moving: bool) -> list[Action]:
        """The reader's seconds without the player in view (None: unknown or
        never seen). In a game or a tidy-up: AWAY_HOLD_S holds every next
        motion, AWAY_SAY_S with the arm still says so (AWAY_COOLDOWN_S apart),
        AWAY_HALT_S with the arm moving halts it; back in view (AWAY_BACK_S)
        releases the hold. absent_halt off (--no-absent-halt): never a halt;
        with away_go_on (--away-go-on), the arm still and the hold
        AWAY_GO_S - AWAY_HOLD_S old, it lets go until they are back or the
        game, phase or move changes (_away_key), with one of AWAY_GO_LINES
        (always before a motion, else AWAY_COOLDOWN_S apart)."""
        if gone is None or gone < AWAY_BACK_S:  # in view (or no reader)
            if self._away_gone_on:
                self._away_gone_on = False
                return [Log("the player is back")]
            if not self.away_hold:
                return []
            self.away_hold, self._away_halted = False, False
            said, self._away_said = self._away_said, False
            out: list[Action] = [Log("the player is back: holds released")]
            return out + (self._say(WELCOME_BACK_LINE, now, "happy") if said and self.phase != "fault" else [])
        if self._away_let_go_stale():
            self._away_gone_on = False  # a new game or phase: hold again, let go again (AWAY_GO_S)
        if self._away_gone_on or (not self.away_hold and (gone < AWAY_HOLD_S or self.phase not in (*GAME_PHASES, "clearing"))):
            return []  # a glance away, or going on without them
        out = []
        if not self.away_hold:
            self.away_hold, self._away_hold_at = True, now
            out.append(Log(f"the player is out of view {gone:.1f} s: the next motion waits"))
        # Never the retreat: Reset arm, pressed by someone walking up to the
        # arm out of the camera's view, must get it home.
        if moving and self.busy in AWAY_HALTS and self.absent_halt and gone >= AWAY_HALT_S and not self._away_halted:
            self._away_halted = self._away_said = True  # the halt line says it
            self._away_said_at = now
            return [*out, Halt("the player stepped away", AWAY_HALT_LINE, AWAY_LINE)]
        quiet = now - self._away_said_at < AWAY_COOLDOWN_S
        held_for = now - self._away_hold_at
        if self.away_go_on and not self.absent_halt and not moving and gone >= AWAY_GO_S and held_for >= AWAY_GO_S - AWAY_HOLD_S:
            self.away_hold, self._away_gone_on = False, True
            self._away_gone_key = self._away_key()
            out.append(Log(f"the player is out of view {gone:.1f} s: going on (--no-absent-halt)"))
            kind = self.phase if self.phase in AWAY_GO_LINES else "other"
            # A motion about to start without the player in view is always announced;
            # the "your move" nudge keeps the cooldown.
            if (kind != "other" or not quiet) and self.phase != "fault":
                self._away_said_at = now
                out += self._say(self._vary(AWAY_GO_LINES[kind]), now, "happy")
            return out
        speak = self.absent_halt and not moving and gone >= AWAY_SAY_S and not self._away_said and not quiet
        if speak and self.phase != "fault":
            self._away_said, self._away_said_at = True, now
            out += self._say(AWAY_LINE, now, "waiting")
        return out

    def _held_reaction(self, now: float) -> list[Action] | None:
        """A kept hand sign: answered once Roberto is free, dropped after SIGN_HOLD_S."""
        if self._held_sign is None:
            return None
        signal, since = self._held_sign
        if now - since > SIGN_HOLD_S:
            self._held_sign = None
            return [Log(f"{signal} not answered: Roberto was not free within {SIGN_HOLD_S:.0f} s")]
        if self.chat_busy or now < self._quiet_until or self._onboarding:
            return None
        self._held_sign = None
        acts = self._react_to(signal, now)
        return acts or None

    def _mood_reaction(self, mood: str, now: float) -> list[Action]:
        """A smile after the person won (good sport) any time; otherwise each
        mood of MOOD_WORDS once a game (never "sad": MOOD_WORDS)."""
        if mood not in MOOD_WORDS:
            return []
        if mood == "happiness" and self.phase == "over" and self.winner == HUMAN:
            return self._react_to("good_sport", now)
        if mood in self._moods_reacted:
            return []
        if mood == "happiness":
            extra, lines = self.smile_context()
            acts = self._react_to(mood, now, extra=extra, fallback=self._vary(lines))
        else:
            acts = self._react_to(mood, now)
        if acts:
            self._moods_reacted.add(mood)
        return acts

    def on_social(self, event: str, now: float) -> list[Action]:
        """The page's "I waved" demo button (the person reader's waves come
        through on_person)."""
        if event == "wave":
            return self._hello(WAVE_LINES, now)
        return []

    def _confirm(self, now: float) -> list[Action]:
        if self.phase != "human" or self.busy:
            self.message = "nothing to confirm now"
            return []
        if self.seen is None:
            self.message = "I have not seen the board yet"
            return []
        ev = self.diff(self.board, self.seen, human=HUMAN, robot=ROBOT)
        if _kind(ev) != "VALID_MOVE":
            self.message = f"not one new X on the board ({_kind(ev).lower()})"
            return []
        self.observed = list(self.seen)
        self._episode = None
        return self._accept_human(ev.cell if ev.cell is not None else ev.cells[0], now)

    def _set_cell(self, cell: int, mark: str, now: float) -> list[Action]:
        if not 0 <= cell <= 8 or mark not in (HUMAN, ROBOT, EMPTY):
            self.message = f"bad set_cell {cell} {mark!r}"
            return []
        if self.busy:
            self.message = "wait until my arm is home"
            return []
        self.board[cell] = mark
        self.overrides[cell] = mark
        for name in ("observed", "seen"):
            if getattr(self, name) is not None:
                getattr(self, name)[cell] = mark
        self._episode = None
        out: list[Action] = [Log(f"board of record: cell {cell} = {mark or 'empty'}")]
        if self.phase in ("idle", "fault", "clearing"):
            return out
        if self.phase == "over" and self.winner:
            key = {HUMAN: "human", ROBOT: "robot"}.get(self.winner, "draw")
            self.score[key] -= 1
            self.session_score[key] = max(0, self.session_score[key] - 1)
            out += self._remember()
        self.winner, self.winning_line = None, None
        if (over := self._maybe_over(now)) is not None:
            return out + over
        if self._robot_to_move():
            if self.pending is None or self.board[self.pending] != EMPTY:
                return out + self._robot_turn(now)
            return out + self._gate(now)
        self.pending, self._step = None, ""
        self.phase, self.emotion, self.message = "human", "idle", ""
        return out

    def halt_not_confirmed(self) -> None:
        """The NUC did not confirm a halt: the palm and the away halt may ask again."""
        self._palm_halted = self._away_halted = False

    def _halted_line(self, r: ArmResult | None = None) -> str:
        """The line for a halt: why it was stopped (Halt.line), else HALTED_LINE;
        an unconfirmed stop says HALT_FAILED_LINE and blocks Reset arm."""
        line, self.halt_line = self.halt_line or HALTED_LINE, ""
        if r and r.unconfirmed:
            self.stop_unconfirmed = True
            self.message = "the stop is not confirmed: use the E-stop, restart the runner"
            return HALT_FAILED_LINE
        return line

    def on_arm_done(self, r: ArmResult, now: float) -> list[Action]:
        if r.why != "halted":
            self.halt_line = ""  # a halt that came too late: the next one gets its own line
        self.busy = None
        self.holding = r.holding
        self.parked = r.parked
        self._stray = self._stray and self.holding
        out: list[Action] = [Log(f"arm {r.what}: {'ok' if r.ok else r.why}")]
        if r.what == "clear" and r.cell == STOW_CELL:
            return out + self._stow_result(r, now)
        if r.what == "clear":
            return out + self._clear_result(r, now)
        if r.why == "halted":
            self.arm = "halted"
            self._fault_from = self.phase
            self.phase = "fault"
            self.message = "the arm was halted: Reset arm once it is clear"
            if r.released and r.cell is not None:
                self.board[r.cell] = ROBOT
                self.pending = None
            return out + self._say(self._halted_line(r), now, "sad")
        self.arm = self.arm_idle
        if r.what == "knock":
            return out + self._knock_result(r, now)
        return out + self._finish_motion(r, now)

    def _finish_motion(self, r: ArmResult, now: float) -> list[Action]:
        out: list[Action] = []
        if r.what == "home":
            if not r.ok:  # not halted: a fault, Reset arm's retreat tries again
                self._fault_from, self.phase = self.phase, "fault"
                self.message = f"going home failed: {r.why}"
                return out + self._say(failed_line(r.why), now, "sad")
            self._clear_wait = True  # the next clear from home after a fresh frame
            return out
        if r.what == "retreat":
            if not r.ok:
                self.phase = "fault"
                self.message = f"no way home: {r.why}"
                return out
            return out + self._recover(now)
        if r.what == "point":
            if not r.ok:
                self._fault_from, self.phase = self.phase, "fault"
                self.message = f"pointing failed: {r.why}"
                return out + self._say(failed_line(r.why), now, "sad")
            return out
        if r.what == "gesture":
            if self.phase == "robot" and self._step == "think":
                self._step = "gate"
                return out + self._gate(now)
            return out
        return self._place_result(r, now)

    def _place_result(self, r: ArmResult, now: float) -> list[Action]:
        out: list[Action] = []
        if r.ok and r.cell is not None:
            if self.phase == "over":  # the person gave up while it ran: the cube is there
                self.board[r.cell], self._last_placed, self.pending = ROBOT, r.cell, None
                return out
            return out + self._record_robot(r.cell, now)
        self._fault_from = self.phase
        self.phase = "fault"
        self.message = f"placing failed: {r.why}"
        if r.released and not r.holding and r.cell is not None:
            # Failed after the release (lab 2026-12-09: a protective stop on the
            # leg home): the cube is on the cell. Recorded, never placed again.
            self.board[r.cell], self._last_placed, self.pending = ROBOT, r.cell, None
            out = [*out, Log(f"placing failed after the release: my cube is on cell {r.cell}, recorded")]
        return out + self._say(failed_line(r.why), now, "sad")

    def _recover(self, now: float) -> list[Action]:
        quiet, self._reset_said = self._reset_said, False
        if self.phase != "fault":
            return []
        self.message = ""

        def say(line: str, emotion: str | None = None) -> list[Action]:
            return [] if quiet else self._say(line, now, emotion)

        if self._fault_from == "clearing":
            self.phase, self._clear_wait = "clearing", True  # the next clear after a fresh frame
            return say(CLEAR_RESUME_LINE, "thinking")
        if self._fault_from in ("over", "idle"):  # no game: a cube held is put away (tick)
            self.phase = self._fault_from
            self._stray = self._stray or self.holding
            self._clear_wait = True
            return []
        if (over := self._maybe_over(now)) is not None:
            return over
        if self._robot_to_move():
            self.phase = "robot"
            if self.pending is None or self.board[self.pending] != EMPTY:
                return self._robot_turn(now)
            self._step = "gate"
            return say(RESUME_RETRY_LINE, "thinking") + self._gate(now)
        self.phase, self.emotion = "human", "idle"
        return say(RESUME_TURN_LINE)

    def tick(self, now: float) -> list[Action]:
        said: list[Action] = []
        if (
            self.palm_hold and self._palm_in_motion and self.busy in MOTIONS and not self._palm_halted
            and now - self.palm_since >= PALM_HALT_EXTRA_S
        ):  # fmt: skip
            self._palm_halted = self._palm_said = True
            said = [Halt(PALM_HALT_WHY, PALM_HALT_LINE, PALM_LINE)]
        if self.palm_hold and not self._palm_said and self.busy not in MOTIONS:
            self._palm_said = True  # the motion ended before the halt: the hold is still on
            said = self._say(PALM_LINE, now, "waiting")
        return said + self._tick_rest(now)

    def _tick_rest(self, now: float) -> list[Action]:
        if self._react_mood is not None and now >= self._react_until:
            self._react_mood = None
        if self.emotion == "laughing" and now >= self._laugh_until and self._episode:
            self.emotion = "caught_cheating"
        if (stow := self._stow(now)) is not None:
            return stow
        late = self._startup_look is not None and now - self._startup_look[0] >= STARTUP_LOOK_S
        if late and self.observed is None and not self._startup_said and (seen := self._startup_seen(now)):
            return seen
        if (staging := self._staging_wait(now)) is not None:
            return staging
        if (held := self._held_reaction(now)) is not None:
            return held
        if (move_gesture := self._due_move_gesture(now)) is not None:
            return move_gesture
        if (stock := self._stock(now)) is not None:
            return stock
        if (stray := self._stray_cube_line(now)) is not None:
            return stray
        if (nudge := self._nudge(now)) is not None:
            return nudge
        if self.phase == "waiting_cube" and not self.busy:
            return self._gate(now)
        if self.phase == "clearing" and not self.busy:
            return self._next_clear(now)
        if self.parked and not self.busy and self.phase != "fault" and not self.hold_why():
            return self._go_home(f"tidying ended ({self.phase})")  # given up by New Game
        return []
