"""Roberto's lines, voice patterns and the text helpers around them."""
from __future__ import annotations

import math
import os
import re
from collections.abc import Collection, Sequence
from dataclasses import replace
from pathlib import Path
from typing import Any

from game import _boot  # noqa: F401

# isort: split
from core import emote, ur3e
from core import game as G  # noqa: N812
from core import place as plan
from core.speech_filter import FILLER

HRI = Path.home() / ".hri"
BOARD_REF = HRI / "board_ref.png"
PLAYER_MEMORY = Path(os.environ.get("HRI_PLAYER_MEMORY", HRI / "player_memory.json"))
HOME = ur3e.HOME_DEG
_home_tcp = ur3e.fk(tuple(math.radians(v) for v in HOME))
HOME_XY = (float(_home_tcp[0][3]), float(_home_tcp[1][3]))  # home in plan view (robot frame)
HOME_TOL_DEG = 3.0
HUMAN, ROBOT = "X", "O"
EMPTY = G.EMPTY

TICK_HZ = 5.0
SETTLE_S = 0.3  # after a place, before vision counts again
LINE_REPEAT_S = 8.0  # the same line at most this often
LAUGH_S = 2.0  # "laughing", then "caught_cheating"
VERIFY_S = 4.0  # wait this long for the camera to see a placed cube
PLAYABLE_BLUNDER = 0.25
JPEG_QUALITY = 80
GESTURE_ALIAS = {"hesitate": "think"}

CELL_NAMES = (
    "top left", "top middle", "top right",
    "middle left", "centre", "middle right",
    "bottom left", "bottom middle", "bottom right",
)  # fmt: skip


def cell_name(i: int) -> str:
    return CELL_NAMES[i]


def cells_mentioned(text: str) -> list[int]:
    """The cells a sentence names ("bottom right corner", "the centre"), in order."""
    t = text.lower()
    out = [_ROWS[m.group(1)] * 3 + _COLS[m.group(2)] for m in CELL_MENTION.finditer(t)]
    if CENTRE_MENTION.search(CELL_MENTION.sub(" ", t)):
        out.append(4)
    return out


def _who(mark: str) -> str:
    return "the person" if mark == HUMAN else "Roberto"


def cells_name(cells: Sequence[int]) -> str:
    names = [cell_name(c) for c in cells]
    if len(names) <= 1:
        return "".join(names) or "somewhere"
    return ", ".join(names[:-1]) + " and " + names[-1]


# The cube's bottom at the release sits release + RELEASE_CLEAR above the probed
# cell (core/place.py release_z, press_in); lab.json release_m -3 mm gives 0.5
# mm into the paper (place.py check, 2026-12-05). A lab.json made more negative
# later is held at MAX_PRESS_IN_M: a harder press-in at full speed is the likely
# kind of thing that trips the UR's force limit, and a cube needs no more.
MAX_PRESS_IN_M = 0.0015


def placement_heights(s: dict) -> plan.Heights:
    """lab.json heights (core/place.py lab_heights, the one source), with the
    release never pressing the cube more than MAX_PRESS_IN_M into the paper."""
    h = plan.lab_heights(s)
    floor = -MAX_PRESS_IN_M - plan.RELEASE_CLEAR  # release offset for exactly that press-in
    return replace(h, release=max(h.release, floor))


# game

CHEAT_LINES = {
    "DOUBLE_MOVE": (
        "Ha! Two moves at once? I saw the {cells}. Nice try!",
        "Hahaha, one X per turn, my friend. Take one back from the {cells}.",
        "Whoa, {cells}? That's a double helping. Put one back!",
    ),
    "OVERWROTE_ROBOT_PIECE": (
        "Ha! The {cells} is mine. You can't cover my cube!",
        "Hahaha, sneaky! That's my cube on the {cells}. Fix it, please.",
        "Nope, the {cells} was already taken. By me!",
    ),
}
# A calm player hears the same callout without the cackle (RobertoGame._styled).
CHEAT_CALM_LINES = {
    "DOUBLE_MOVE": (
        "Oh, I see two new X's, on the {cells}. Just one per turn, please.",
        "One move at a time, please. Could you take one back from the {cells}?",
        "That looks like two moves, on the {cells}. Please put one back.",
    ),
    "OVERWROTE_ROBOT_PIECE": (
        "That's my cube on the {cells}, I'm afraid. Please move yours.",
        "The {cells} was already mine. Could you fix that, please?",
        "Careful, the {cells} is taken by me. Please move your cube.",
    ),
}
# His own cube no longer seen (STOLE_ROBOT_PIECE): never an accusation. On
# the casino felt at the lab's 52° view a black cube dropped out of the
# camera's reading for seconds under light drift (lab 2026-12-05) and Roberto
# laughed "you stole my cube"; now he says he lost sight of it, no laugh, no
# gesture, and waits for it as before (vision_state GONE_FRAMES first).
LOST_SIGHT_LINES = (
    "Hmm, I can't see my cube on the {cells} anymore. Is it still there?",
    "Wait, I lost sight of my cube on the {cells}. Could you check it for me?",
    "My cube on the {cells} just vanished for me. Is it where I put it?",
)
REMOVED_LINES = (
    "Oh, your X on the {cells} disappeared. Put it back when you're ready.",
    "Hmm, I miss your X on the {cells}. Could you put it back?",
)
ROBOT_ADDED_LINE = "Hey, I place my own cubes!"
NOT_YOUR_TURN_LINE = "Hey, wait! It's my turn. Take your X off the {cells}, please."
THANKS_LINE = "Thank you! Now, where were we?"
CUBE_LINE = "Put one of my black cubes on a staging square so I can play!"
# The board camera sees the board cards off their start-up place (BoardWatch):
# the arm's targets are locked to lab.json, so nothing is placed until it is back.
BOARD_MOVED_LINE = "Whoa, the board moved! Give me a second to find it."
BOARD_BACK_LINE = "Got it, all set."
BOARD_MOVED_MESSAGE = "the board moved: he follows it once it is still and all four corner cards are in view"
# A moved board the camera will not follow (vision_state BoardFollow.limits:
# too far, turned, tilted or raised; lab 2026-12-11: a 74 mm slide left
# Roberto silent and stuck): said once while it stays moved. A board within
# the limits is followed and nothing is said.
BOARD_TOO_FAR_LINE = "Whoa, the board moved too far for me. Could you slide it back a little?"
BOARD_NOT_FLAT_LINE = "The board isn't lying flat. Could you set it down flat for me?"


def board_refused_line(why: str) -> str:
    """The line for a moved board BoardFollow refuses, "" when the reason is
    nothing the player fixes by moving it (hands over the cards, settling)."""
    if why.startswith(("moved ", "turned ")):
        return BOARD_TOO_FAR_LINE
    if why.startswith(("tilted ", "raised ")):
        return BOARD_NOT_FLAT_LINE
    return ""
BOARD_REFUSED_HOLD_S = 1.5  # the refusal this long without a break before it is said


def board_refusal_due(why: str, now: float, since: float | None) -> tuple[str, float | None]:
    """(the line to say now or "", when this refusal started). A moved board
    reads past the limit for a frame or two mid-push (desk 2026-12-17: a 27 mm
    push read 66 mm, then was followed), so a refusal is said only after
    BOARD_REFUSED_HOLD_S of frames that all give one; any other reason
    (settling, a hand over the cards) starts it again."""
    line = board_refused_line(why)
    if not line:
        return "", None
    since = now if since is None else since
    return (line if now - since >= BOARD_REFUSED_HOLD_S - 1e-9 else ""), since
BOARD_SETTLING_MESSAGE = "waiting for the board to settle"
# Following a nudged board: the arm's cell and staging
# targets move with the board at most this far in total from lab.json (the
# camera's caps, vision_state FOLLOW_MAX_M and FOLLOW_MAX_YAW_DEG).
# The arm's hard cap, 100 mm since 2026-12-05 (was 60): every cell and staging
# target must still solve inside the envelope at the shifted board
# (UrArm.reach_why), the camera must keep all four cards (camcheck's slide
# margin is 100 mm), and the turn stays 3 deg. Z never follows. The camera
# follows on its own only to vision_state.FOLLOW_MAX_M (60 mm: a bumped camera
# looks like a nudged board); 100 mm needs the operator: --follow-board-far
# (a camera that cannot be knocked) or --board-where-seen at start.
BOARD_FOLLOW_MAX_M = 0.100
BOARD_FOLLOW_MAX_YAW_DEG = 3.0
CHEAT_GESTURES = emote.OUTCOME_GESTURES["cheat"][1]  # only with --cheat-gestures
# A piece "gone" is often only a hand over it (a hand over fewer than
# SWEEP_CELLS cells is not seen as a hand): the reading must hold this long
# before Roberto says anything (lab 2026-11-24: rage at a hand resting near the
# board, both cubes "stolen" and "back" every few seconds).
MOVED_ROBOT_LINE = "Hmm, my cube on the {a} looks like it moved to the {b}. Could you put it back?"
MISSING_KINDS = ("STOLE_ROBOT_PIECE", "REMOVED_OWN_PIECE")
MISSING_HOLD_S = 2.5
# Two new red cubes at once is said only once that reading held this long with
# no hand over the board (lab 2026-12-11: a hand over cells 7 and 8 while
# putting one cube down was "Two moves at once? Nice try!").
DOUBLE_HOLD_S = 1.5
CHEATS = ("DOUBLE_MOVE", "OVERWROTE_ROBOT_PIECE")  # his cube unseen is no cheat (LOST_SIGHT_LINES)

# voice and social

WAVE_COOLDOWN_S = 10.0  # one wave back per this long, however often they wave
SOCIAL_PHASES = ("idle", "human", "over")  # Roberto may turn to the person now
VOICE_NEW = re.compile(
    r"\b(news? game|new games|restart|start again|play again|another (round|game)|one more (round|game)|rematch|go again)\b"
)
STEP_COMMANDS_MAX = 32  # UI commands handled per tick
STEP_COMMANDS_S = 0.02
# A negation or modal before a command word turns it into talk, not an order.
VOICE_NOT_ORDER = re.compile(
    r"\b(should|(?:could|would|can) (?:i|we)|cannot|can't|why|how|don't|dont|do not|do you|do i|do we|never|won't|wont"
    r"|if|not|no|shouldn't|couldn't|wouldn't|doesn't|didn't|isn't|aren't)\b"
)
# The person overrules a ghost cube: the Runner re-takes the empty-board reference
# by force (only with no piece on record) and a waiting New Game goes on.
# "board's clear", "all cleared", "it's empty now", "this board is clear"; the
# short forms only as the whole sentence ("it's clear you're winning" is not the
# board). Statements only (board_clear_said): a question with its cube still on
# the board would make the reference absorb it.
VOICE_BOARD_CLEAR = re.compile(
    r"(?<!\bis the )(?<!\bis )\b(the )?board(?: is|'s| has been)? (now )?(all )?(clear|cleared|empty)\b"
    r"|^((ok|okay|alright),? )?(it'?s|it is|all) (now )?(all )?(clear|cleared|empty)( now)?[.!]*$"
)
# A question, with or without its "?" (speech recognition drops it).
VOICE_QUESTION = re.compile(
    r"\?|^(?:(?:ok|okay|so|and|but|wait|um|uh|hey|roberto),? )*"
    r"(?:is|isn'?t|has|hasn'?t|was|are|can|could|does|did|do|will|would|should)\b"
)


def board_clear_said(t: str) -> bool:
    """The person states the board is clear (`t` lowercased), never asks it."""
    return bool(VOICE_BOARD_CLEAR.search(t)) and not VOICE_QUESTION.search(t.strip())
VOICE_MEET = re.compile(r"\b(nice|good|great|pleased) to meet you\b")
MEET_LINE = "Nice to meet you too{n}!"
VOICE_PRAISE = re.compile(
    r"\b(good move|great move|nice|well done|you'?re (so )?(smart|clever|good)|clever)\b"
)
# The whole phrase is a greeting ("hi roberto", "hello there"): "hey, that's
# mine" in the middle of a game must not make him wave.
VOICE_HELLO = re.compile(
    r"^(hello|hi|hey|hallo|hoi)( there)?(,? (roberto|robert|robot))?[.!?]*$"
)
HELLO_LINE = "Hello! Ready to play Tic-Tac-Toe?"
# Lines that come back often are said in turns (RobertoGame._vary): the first
# one first, then never the same one twice in a row. A *_POOL holds them per
# style (RobertoGame._styled): fun is punchy, normal warm, calm unhurried.
HELLO_LINES = (
    HELLO_LINE,
    "Hi there! Fancy a game of Tic-Tac-Toe?",
    "Hello! I've been practising. Want to play?",
    "Good to see you! Shall we play?",
)
HELLO_POOL = {
    "fun": (
        "Hey there! Ready to play Tic-Tac-Toe?",
        "Hey! Up for a quick game?",
        "Oh, a challenger! Want to play?",
        "Hey, perfect timing! Let's play!",
    ),
    "normal": HELLO_LINES,
    "calm": (
        "Hello, welcome! Would you like a game of Tic-Tac-Toe?",
        "Hello, nice to see you. Shall we play a game?",
        "Welcome! Whenever you're ready, we can play.",
    ),
}
# Goodbye (voice, or the person reader seeing nobody for ABSENT_NEW_PLAYER_S):
# a line and a wave, once per departure.
BYE_LINES = (
    "Bye{n}! Thanks for playing.",
    "See you{n}! Come back for a rematch.",
    "Goodbye{n}! I'll keep the board warm.",
    "Thanks for the game{n}! See you around.",
)
BYE_POOL = {
    "fun": ("Later{n}! That was fun!", "Bye{n}! Come back and beat me!", "See ya{n}! Don't be a stranger!"),
    "normal": BYE_LINES,
    "calm": (
        "Goodbye{n}, and thank you for playing.",
        "Take care{n}. It was lovely playing with you.",
        "Goodbye{n}. Come back any time.",
    ),
}
VOICE_BYE = re.compile(
    r"\b(?:good ?bye|bye(?: bye)?(?! the way)|farewell|see (?:you|ya) (?:later|soon|next time|around|tomorrow))\b"
    r"|^see (?:you|ya)(?:,? (?:roberto|robert|robot))?[.!]*$"
    r"|\b(?:i (?:have|need|got) to|i(?:'ve)? got to|i gotta|gotta|i must) (?:go|leave)(?: now| home)?[.!]*$"
    r"|\bi'?m (?:off|leaving)(?: now| home)?[.!]*$"
)
# "Rage quit", "I quit", "I give up": in a game the person resigns (Roberto
# wins); either way the ragequit gesture, the arm free. Ragequit is a bold
# gesture, but this voice opt-in plays it without --cheat-gestures (an
# explicit exception): the person asked for the drama.
# Only as a statement: the phrase ends the utterance or a clause (maybe with
# "now", "roberto", "this game", "already"), never after should, why, don't,
# if ... ("should I give up", "I quit that strategy"); a "?" anywhere: no.
VOICE_RAGEQUIT = re.compile(
    r"(?<!should )(?<!would )(?<!could )(?<!why )(?<!don't )(?<!dont )(?<!do not )(?<!do )"
    r"(?<!never )(?<!won't )(?<!wont )(?<!if )"
    r"\b(?:rage[ -]?quit|i quit|i give up)"
    r"(?:\s+(?:now|roberto|this game|already)){0,2}\s*(?:[.!,;]|$)"
)
VOICE_RAGE_DEMO = re.compile(r"\b(?:show me|do|let me see)\s+(?:your|a|the)?\s*rage[ -]?quits?\b")
RAGEQUIT_LINE = "Rage quit? Fine! Farewell, cruel board! Tell my cubes I loved them!"
# The knock-off ragequit (--knock-off): the person wins a long
# game (KNOCK_MIN_CUBES on the board at the end) or, between games, says
# "throw a tantrum" / "rage quit for real" (filming): Roberto pushes one of his
# cubes on the outer column off the sheet (RobertoGame.knock_cell).
KNOCK_LINE = "That's it! I'm done with this board!"
KNOCK_MIN_CUBES = 7
VOICE_TANTRUM = re.compile(r"\b(?:(?:throw|show me|have|do) a tantrum|rage[ -]?quits? for real)\b")  # lab 2026-12-12: "show me a tantrum", "rage quits for real"
RESIGN_LINE = "You give up{n}? Victory by forfeit! I'll take it!"
GAME_PHASES = ("human", "robot", "waiting_cube", "verify")  # a game is running
HELLO_BACK_LINES = (
    "Hey {name}! Ready for another round?",
    "Welcome back, {name}! Shall we play again?",
    "Hi {name}! I was hoping you'd come back.",
    "Good to see you, {name}! Another game?",
)
HELLO_MIDGAME_LINE = "Hey {name}! We're mid-game, your move."
HELLO_BACK_POOL = {
    "fun": ("Hey {name}! Round two?", "{name}, you're back! Let's go!", "Hey hey, {name}! Ready for a rematch?"),
    "normal": HELLO_BACK_LINES,
    "calm": (
        "Hello again, {name}. Welcome back.",
        "Welcome back, {name}. Would you like another game?",
        "Nice to see you again, {name}. Shall we play?",
    ),
}
# Open chat (anything the patterns above do not catch): the local model
# (mac/llm.py via Ollama, the first of LLM_MODELS it has) answers in a background thread; no answer
# within CHAT_TIMEOUT_S, an empty one, or no model at all: a canned line.
CHAT_TIMEOUT_S = 3.5  # 2.5 cut qwen2.5:7b off at 2.55 s on a plain question (lab 2026-12-11)
CHAT_MAX_CHARS = 200  # the web Hub refuses longer lines (server.SAY_MAX)
CHAT_PERSONA = (
    "You are Roberto, a UR3e robot arm at HSLU in Lucerne who plays tic-tac-toe "
    "on a paper board, your black cubes against the person's red ones. Speak in one or two short, "
    "natural spoken sentences: warm, a little cheeky, never preachy. Plain words "
    "only: no markdown, emoji, stage directions or written laughter (hehe, haha, "
    "lol), at the start or anywhere: every word is read aloud. Answer what the person asks "
    "(facts, jokes, small talk, questions about you) briefly and honestly; if you "
    "are not sure, say so instead of guessing. Mention the game only when it fits: "
    "do not end every answer by telling them to move. Use their name rarely, and "
    "only the one given below; never make one up. You cannot make, change or undo "
    "moves by talking: moves happen on the board. Never say that the person's move "
    "was made, accepted or placed because of what they said. If they say where they "
    "want to play, tell them to put their red cube on that cell on the board. "
    "The person plays X and you play O. The [LIVE STATE] below is the truth "
    "about the game right now: answer anything about the board, the cubes, the "
    "score or what you see only from it, never invent numbers, and if it does not "
    "say, tell them you don't know. Its 'Whose turn': when it says HUMAN, never say "
    "it is your turn or your move. Never draw a board, grid or diagram, never use | or - characters, and "
    "never describe, announce or claim your own move: your arm makes your moves "
    "on the board, not this chat. Do not claim to see or do anything else. Never talk about "
    "going home, your arm's position, cameras or other internals: keep it about the game and the person. "
    "You are a real robot arm: if asked, say yes, never deny it."
)
# No usable model reply (none, or refused): a short game line, never a
# self-introduction (lab 2026-12-11: "I'm Roberto, your UR3e..." after "Ta-da").
CHAT_FALLBACK = "Fair enough! Let's keep playing."
CHAT_FALLBACK_TURN = "Fair enough! Your move, {who}."  # the name, or X
# A model reply that draws the board or claims a move of Roberto's is not said
# (llama3.2:3b did both on "let's go", 2026-11-21); this prompt is said instead.
CHAT_TURN_PROMPT = "Your turn{n}! Put your X on the board."
# A move claim names a piece or a cell: "I've played this game a few times" and
# "I'll take my time" are none, "I'll take the centre" and "I placed my O" are.
_CELL_WORDS = (
    r"(?:(?:top|middle|bottom|upper|lower|centre|center)[ -](?:left|middle|right|centre|center)"
    r"(?:[ -]corner)?|(?:top|bottom|upper|lower) (?:row|edge)|centre|center|middle|corner"
    r"|(?:cell|square|spot|field) (?:number )?\d)"
)
_PIECE_WORDS = (
    r"(?:(?:my|a|an|the|another|one|this)\s+)?(?:(?:first|next|last|second|third)\s+)?"
    r"(?:black\s+|red\s+)?(?:cube|piece|o|token)s?"
)
_CLAIM_VERB = (
    r"(?:plac(?:e|ed|ing)|put(?:ting)?|tak(?:e|en|ing)|took|play(?:ed|ing)?|drop(?:ped|ping)?"
    r"|mov(?:e|ed|ing)|go(?:ing)?|went|start(?:ed|ing)?)"
)
_CLAIM = (
    r"\bi(?:'m going to| am going to|'m|'ve|'ll|'d| am| have| will| had| would)?\s+(?:just\s+)?"
    rf"{_CLAIM_VERB}\s+(?:{_PIECE_WORDS}\b|(?:(?:it|one|mine)\s+)?(?:(?:on|in|at|to|into|for)\s+)?"
    rf"(?:the\s+|a\s+)?{_CELL_WORDS}\b)"
)
# A pattern filter, not an understanding: it catches the usual phrasings of a model
# claiming a move or a game-difficulty change, and lets talk about software pass.
_LEVEL_WORD = r"(?:easy|normal|medium|hard|perfect|playable|calm|fun|unbeatable)"
_MODE_WORD = r"(?:difficulty|level|mode|style)"
_SOFTWARE_WORD = r"(?:config|settings|code|file|app|software|program|script|editor)"
CHAT_BAD_REPLY = re.compile(
    r"\||-{2,}|^[ \t]*[xo_][ \t]*[xo_][ \t]*[xo_][ \t]*$"  # board art: bars, rules, X/O grid rows
    rf"|{_CLAIM}|\bmy (?:first |next )?move (?:is|will be)\b"
    r"|\b(?:your|the) move (?:has been |was |is )?(?:now )?(?:accepted|registered|recorded|noted|confirmed)\b"
    r"|\b(?:accepted|registered|recorded|confirmed) your move\b"
    rf"|\bi(?:'ve| have|'ll| will|'m| am)? (?:now )?(?:switch(?:ed|ing)?|chang(?:ed|ing|e)|set(?:ting)?) (?:(?:the |my |your )?(?:difficulty|level)|(?:the |my |your |roberto's )?(?:game|roberto's) {_MODE_WORD})\b"
    rf"|\bi(?:'ve| have|'ll| will|'m| am)? (?:now )?(?:switch(?:ed|ing)?|chang(?:ed|ing|e)|set(?:ting)?) "
    rf"(?:\w+ ){{0,3}}?(?:to|into) (?:\w+ ){{0,2}}?{_LEVEL_WORD}\b(?!(?: {_MODE_WORD})? (?:in|on|for) (?:the |my |your )?{_SOFTWARE_WORD})"
    rf"|\byou(?:'re| are) (?:now )?playing (?:on |in |at )?(?:\w+ ){{0,2}}?(?:{_LEVEL_WORD} {_MODE_WORD}|{_MODE_WORD} {_LEVEL_WORD})\b"
    rf"|\b{_LEVEL_WORD} {_MODE_WORD} (?:is |has been )?(?:now )?(?:on|active|activated|enabled|set)\b"
    rf"|\b{_MODE_WORD} (?:is|has been) now {_LEVEL_WORD}\b"
    rf"|\b{_MODE_WORD} (?:is|has been|was) (?:now )?(?:set|changed|switched)\b",
    re.IGNORECASE | re.MULTILINE,
)
# Grounding guards (RobertoGame.ungrounded): a model reply that suggests a taken
# cell, praises a move nobody made, or (a reaction) offers easier play mid-game.
_ROWS = {"top": 0, "upper": 0, "middle": 1, "centre": 1, "center": 1, "bottom": 2, "lower": 2}
_COLS = {"left": 0, "middle": 1, "centre": 1, "center": 1, "right": 2}
CELL_MENTION = re.compile(r"\b(top|upper|middle|centre|center|bottom|lower)[ -](left|middle|centre|center|right)\b")
CENTRE_MENTION = re.compile(r"\b(?:centre|center)\b|\bthe middle\b(?! of)")
SUGGESTION = re.compile(
    r"\?|\b(next|try|go for|take|put|place|play|how about|what about|why not|should|could|consider|maybe)\b"
)
MOVE_PRAISE = re.compile(r"\b(nice|good|great|smart|clever) move\b|\bwell played\b")
# A reply that says where the person's (or Roberto's) pieces are: the cells
# it names are checked against the board (ungrounded).
_DONE = r"(marked|placed|put|taken|took|played|claimed)"
PLAYER_CLAIM = re.compile(
    rf"\b(you have(?! to\b)|you've got(?! to\b)|you got|you've {_DONE}|you {_DONE}|"
    r"your (x|xs|cube|cubes|piece|pieces|red))\b"
)
# Not "I put" / "I placed": his own move is said before the camera has it.
ROBOT_CLAIM = re.compile(r"\b(i have(?! to\b)|i've got(?! to\b)|my (o|os|cube|cubes|piece|pieces|black))\b")
IN_A_ROW = re.compile(r"\b(in a row|a line)\b")
# A claim about a whole line ("three in a row at the top", lab 2026-12-09 on
# an empty board): the lines it names, and how many pieces it claims there.
_NOT_CELL = r"(?![ -](left|middle|centre|center|right)\b)"
LINE_MENTION = (
    (re.compile(rf"\b(top row|upper row|(at|across|along) the top{_NOT_CELL})"), ((0, 1, 2),)),
    (re.compile(r"\b(middle|centre|center) row\b"), ((3, 4, 5),)),
    (re.compile(rf"\b(bottom row|lower row|(at|across|along) the bottom{_NOT_CELL})"), ((6, 7, 8),)),
    (re.compile(r"\b(left column|(down|on) the left side)\b"), ((0, 3, 6),)),
    (re.compile(r"\b(middle|centre|center) column\b"), ((1, 4, 7),)),
    (re.compile(r"\b(right column|(down|on) the right side)\b"), ((2, 5, 8),)),
    (re.compile(r"\bdiagonal"), ((0, 4, 8), (2, 4, 6))),
)
LINE_COUNT = {"one": 1, "1": 1, "two": 2, "three": 3, "2": 2, "3": 3}
# A direct question (not a tag question: "you've got the top left, haven't you?").
ASKING = re.compile(r"\s*(sir,? |madam,? )?(where|which|what|should|shall|how)\b")
# A plan before a line claim: "if you take the centre(,) you have three ...".
LINE_HYPOTHETICAL = re.compile(r"\b(if|unless)\b[^.!?;]*\b(take|takes|put|place|play|block|go|move)\b")
# "You have nothing on the top row yet": a line claim that says none.
LINE_NONE = re.compile(r"\b(nothing|no|none|not|zero)\b")  # within the claim, from "you have" on
# The count next to what it counts ("three in a row", "two cells"), not "three moves in".
LINE_COUNT_RX = re.compile(rf"\b({'|'.join(LINE_COUNT)})(?= (?:in a row|cells|pieces|marks|x's|xs|o's|os|on|in|along|across)\b)")
EASIER_OFFER = re.compile(r"\b(play easier|easier|simpler|go easy|easy mode)\b")
CHAT_MAX_TOKENS = 45  # one or two short sentences; a cut one ends at its last full sentence (chat_line)
# The chat answer is streamed and ends at the first sentence end past this many
# characters (Llm.quick `enough`): at ~22 tokens/s each extra sentence cost
# ~0.5 s ("I enjoy it!" alone is too short, so it goes on).
CHAT_ENOUGH = 40
REACT_MAX_TOKENS = 40  # one short line and maybe a [GESTURE: name] tag (~25 tokens)
# "let's go" / "ready" on the person's turn: answered at once, no model.
VOICE_GO = re.compile(
    r"^(ok(ay)?,? )?(let'?s go|let'?s play|ready|i'?m ready|ready when you are)[.!]*$"
)
GO_LINE = "Let's go{n}! You're X: put your cube on any free cell."
# "You start": on the person's first turn with an empty board, Roberto opens.
VOICE_YOU_START = re.compile(
    r"\b(you start|you go first|you begin|you first|let you start|you can start|you open"
    r"|you to (start|begin|go first)|(can|could|would) you (please )?(start|begin|go first))\b"  # lab 2026-12-12: "I want you to start"
)
YOU_START_LINES = ("Alright, I'll start{n}!", "My pleasure{n}, I'll open.", "Okay{n}, watch this.")
YOU_START_LATE = "Too late for that{n}, the game is already on. Your turn!"
GO_LINES = (
    GO_LINE,
    "Here we go{n}! Any free cell is yours.",
    "Ready when you are{n}. Put your X wherever you like.",
    "Let's do this{n}! Your X, your choice.",
)

# player personalization
# A wave or "hi" from someone Roberto does not know starts onboarding: he asks
# for the name and experience, picks easy / normal / hard, and remembers the
# player (~/.hri/player_memory.json) across games and restarts until a new
# player arrives ("new player", the New Player button, or the person reader
# seeing nobody for ABSENT_NEW_PLAYER_S before someone waves).
ONBOARD_LINE = "Hello! I'm Roberto. What's your name, and are you experienced at Tic-Tac-Toe?"
# Every variant asks name and experience with "yes" meaning experienced
# (EXPERIENCE_HARD): never "are you new to it?".
ONBOARD_POOL = {
    "fun": (
        "Hey there! I'm Roberto. What's your name, and are you any good at Tic-Tac-Toe?",
        "Hey! Roberto here. Who are you, and how good are you at Tic-Tac-Toe?",
        "Hey hey! I'm Roberto. What's your name, and are you a Tic-Tac-Toe pro?",
    ),
    "normal": (
        ONBOARD_LINE,
        "Hi, I'm Roberto! What should I call you, and have you played much Tic-Tac-Toe?",
        "Hello there, I'm Roberto. Who am I playing, and are you experienced at Tic-Tac-Toe?",
    ),
    "calm": (
        "Hello, welcome! I'm Roberto. What's your name, and have you played Tic-Tac-Toe before?",
        "Hello, welcome. I'm Roberto. May I ask your name, and how often you play Tic-Tac-Toe?",
        "Welcome, nice to meet you. I'm Roberto. What's your name, and do you play Tic-Tac-Toe often?",
    ),
}
ABSENT_NEW_PLAYER_S = 15.0
VOICE_NEW_PLAYER = re.compile(r"\b(?<!not )(?<!not a )new player\b")  # "I'm not a new player" is none
# Easy is checked first: "too hard" asks for easy.
VOICE_EASY = re.compile(
    r"\b(easy mode|play easier|easier|go easy|play easy|too hard|make it easier|take it easy|be gentle|less difficult|too difficult)\b"
)
VOICE_HARD = re.compile(
    r"\b(hard mode|full hard|very hard|unbeatable|hardest|impossible|full strength"
    r"|play hard|play your best|harder|no mercy|go hard|max difficulty|more difficult|trickier|tougher"  # lab 2026-12-12: "play more difficult"
    # Lab 2026-12-12: "I want you to play super hard right now" went to the model,
    # which promised it while he stayed on easy.
    r"|(?:super|really|very|extra|real|seriously) hard|as hard as you can"
    r"|play (?:for real|to win|properly|seriously)|your hardest)\b"
)
VOICE_NORMAL = re.compile(r"\b(normal mode|medium|regular|standard|play normal|normal difficulty)\b")
# "difficulty to hard", "easy level": a bare level word next to difficulty/level/mode.
VOICE_LEVEL_WORD = re.compile(
    r"\b(difficulty|level|mode)\b.*\b(easy|normal|hard)\b|\b(easy|normal|hard)\b.*\b(difficulty|level)\b"
)
# A level word alone: "easy", "hard please". Inside a sentence it changes nothing.
VOICE_LEVEL_ALONE = re.compile(r"(easy|normal|hard)( please| now)?[.!]?")
# These words make a difficulty command win over "new game" in the same sentence.
VOICE_DIFFICULTY_WORDS = re.compile(
    r"\b(difficulty|unbeatable|hard|harder|hardest|easy|easier|medium|normal)\b"
)
# The person names a move aloud: only the board makes a move, so Roberto says
# where to put the cube instead of letting the model "accept" it.
VOICE_MOVE = re.compile(
    r"\b(i('ll| will)? (take|play|go|put|place|move)( my (x|cube))? (on|in|to|at|the)\b"
    r"|my (move|x|cube) (is|goes|on|in|to)\b|put (my|an?) (x|cube)\b"
    r"|(cell|square|field) (number )?[0-9]\b"
    # "Please place it in the centre" (lab 2026-12-11: the model named the cell, was refused, fell back)
    r"|(place|put|play|move|drop|set) (it|that|this|one|mine|(my|the|an?) (x|cube|piece))( for me)?"
    r" (in|on|at|to|into|onto) (the )?(top|middle|bottom|centre|center|corner|left|right)\b)"
)
MOVE_LINE = "Put your red cube on that cell on the board. I only trust the board!"
# Questions with an exact answer: from the counters and the board camera, never the model.
VOICE_SCORE = re.compile(
    r"\b(score|who'?s winning|who is winning|who'?s ahead|who is ahead|how many (wins|games)"
    r"|how many times (did|have|has) (you|i|we) (won|win|lost|lose|played|play))\b"
)
VOICE_CUBES = re.compile(
    r"\b(enough (black )?(cubes|pieces)|how many (black )?(cubes|pieces)|(cubes|pieces) (do|have) you)\b"
)
VOICE_BOARD_Q = re.compile(r"\b(what does the board look like|describe the board|where are the cubes|what'?s on the board)\b")
CUBES_UNKNOWN_LINE = "I can't see my staging squares right now, so I don't know."

# show, teach, react, nudge
# "Show me mad": the face takes the mood, Roberto says a line, and the arm
# plays the gesture when it is free (never with --no-social-motion or --quiet).
DEMO_ASK = re.compile(
    r"\b(show|look|act|be|get|pretend|make|do|how do you look|what do you look|face)\b"
)
DEMOS: tuple[tuple[re.Pattern[str], bool, str, str, str], ...] = (
    # (pattern, needs a DEMO_ASK word, gesture, mood, line)
    (re.compile(r"\b(mad|angry|furious|cross|grumpy)\b"), True, "mad", "mad",
     "Grrr! This is my angry face. Don't make me use it for real!"),
    (re.compile(r"\b(sad|unhappy|upset|gloomy)\b"), True, "sad", "sad",
     "Sniff... this is me after losing. Please don't make it happen."),
    (re.compile(r"\b(happy|glad|joyful|excited)\b"), True, "celebrate", "happy",
     "Yay! This is me after three in a row!"),
    (re.compile(r"\b(confused|puzzled)\b"), True, "shrug", "confused",
     "Huh? Which way is up? That's my confused look."),
    (re.compile(r"\b(do a dance|dance|show me your moves|your best moves)\b"), False,
     "celebrate", "happy", "Watch this! My best dance moves."),
    (re.compile(r"\b(shrug)\b"), False, "shrug", "confused", "I don't know! That's my shrug."),
    (re.compile(r"\b(take a bow|bow)\b"), False, "bow", "happy", "Thank you, thank you!"),
    (re.compile(r"\b(nod)\b"), False, "nod", "happy", "Yes, yes, absolutely."),
    (re.compile(r"\b(shake your head)\b"), False, "no", "idle", "No, no, no!"),  # the gentle no
)  # fmt: skip
VOICE_TEACH = re.compile(
    r"\b(teach me|how do i play|how to play|explain the rules|what are the rules"
    r"|how does (this|it|tic[- ]?tac[- ]?toe) work|how do you play|explain (me )?(how )?tic[- ]?tac[- ]?toe)\b"
)
# One utterance, so the voice keeps its flow instead of two clipped lines.
TEACH_LINE = (
    "It's easy: you're X with the red cubes, I'm O with the black ones, and we "
    "take turns putting a cube on a free cell, so three in a row wins. My cubes "
    "come from Square 1, so please keep one there for me, and if you want a tip, "
    "start in the centre."
)
# Several staging squares (the shoot loads Squares 1-5): not "keep one on Square 1".
TEACH_LINE_SQUARES = (
    "It's easy: you're X with the red cubes, I'm O with the black ones, and we "
    "take turns putting a cube on a free cell, so three in a row wins. My cubes "
    "come from my staging squares, so please leave them there, and if you want a tip, "
    "start in the centre."
)
VOICE_HINT = re.compile(
    r"\b(hint|a tip|any tips|a clue|what should i do|where should i (go|play|put)|help me)\b"
)
HINT_LINES = {
    "win": "You can win right now{n}: take the {cell}!",
    "block": "Careful{n}! Block me on the {cell}, or I win next turn.",
    "centre": "Take the centre{n}: it's part of four lines at once.",
    "corner": "Try the {cell}{n}: a corner is part of three lines.",
    "edge": "The {cell} keeps you safe{n}.",
}
HINT_NOT_NOW = "Wait for your turn, then ask me for a hint."
HINT_NO_GAME = "Say new game first, then ask me for a hint."
BLOCKED_LINES = (
    "Hey! I was about to win there!",
    "Grr, you blocked me. Lucky guess?",
)
THREAT_LINE = "Ooh, two in a row. I see what you're doing!"
THREAT_LINES = (THREAT_LINE, "Two in a row? I'm keeping an eye on you.")
FORK_LINE = "Two threats at once? Now I'm worried!"
FORK_LINES = (FORK_LINE, "A fork? Okay, now I'm sweating oil.")
# Roberto's own move leaves him a win next move (two in a row, the third
# empty; or two such lines): a quip, then a nod or celebrate on the person's turn.
MY_THREAT_LINES = ("Two in a row! Your move, choose wisely.", "One more and it's mine. No pressure!")
MY_FORK_LINES = ("Two ways to win! You can only block one.", "A fork! I think I've got you now.")
# The arm's move-quality gesture (at most one a turn, the reaction rules and
# their shared cooldown): after the person's move it takes the think slot
# before his placement; after his own it waits for the person's turn.
MOVE_GESTURES = {"blocked": "shrug", "threat": "shrug", "fork": "shrug", "my_threat": "nod", "my_fork": "celebrate"}
MOVE_TAUNTS = ("threat", "fork")  # with --cheat-gestures the bold taunt instead of the shrug
MOVE_GESTURE_HOLD_S = VERIFY_S + 2.0  # his move's gesture waits this long for the person's turn
REACT_S = 2.5  # the reaction face stays this long before "thinking"
STOCK_AFTER_S = 3.0  # a new game with no staged cube: ask for them after this
STOCK_LINE = "Before we start: please put my black cubes on the staging squares."
# New Game with a board camera: no start until enough black cubes are staged
# (RobertoGame.cubes_needed); asked once, after STAGING_GRACE_S (the camera debounces).
STAGING_GRACE_S = 2.0
STAGING_LINE = "Please put my black cubes on the staging squares: I see {k} of {n}."
STAGING_LINE_ONE = "Please put my black cube on the staging square: I see {k}."
# New Game after a game: Roberto puts his own cubes back on free staging
# squares, one at a time with hands off, then asks for the red ones.
CLEAR_MINE_LINE = "Hands off the board please, I'll tidy up my cubes."
CLEAR_RED_LINE = "Now please put your red cubes aside, and let me know once the board is clear."
# Every variant invites an answer board_clear_said takes ("it's clear", "the board is empty").
CLEAR_RED_POOL = {
    "fun": (
        "My cubes are put away! Now yours: red ones off, and tell me when it's clear.",
        "Your turn to tidy up! Red cubes off, then tell me the board is clear.",
        "Done on my side! Clear off your reds and tell me when it's empty.",
    ),
    "normal": (
        CLEAR_RED_LINE,
        "Now your red cubes, please. Let me know when the board is empty.",
        "Your turn: red cubes off the board, and tell me when it's clear.",
    ),
    "calm": (
        "Thank you. Now please put your red cubes aside, and tell me when the board is clear.",
        "Now just your red cubes, please. Let me know once the board is empty.",
        "Whenever you're ready, put your red cubes aside and tell me when it's clear.",
    ),
}
CLEAR_RED_MESSAGE = "put your red cubes aside, then say the board is clear"
CLEAR_FAILED_LINE = "I couldn't put away my cube on the {cell}. Please put it on a staging square for me."
CLEAR_HAND_LINE = (
    "Please put my black cubes back on the staging squares and your red ones aside, "
    "then let me know once the board is clear."
)
CLEAR_HAND_POOL = {
    "fun": (
        "Tidy-up time! My black cubes on the staging squares, your reds aside, then tell me it's clear.",
        "Quick reset: blacks on the staging squares, reds off the board, and tell me when it's empty.",
    ),
    "normal": (
        CLEAR_HAND_LINE,
        "Could you put my black cubes on the staging squares and yours aside? Tell me when the board is clear.",
    ),
    "calm": (
        "When you're ready, please put my black cubes on the staging squares and your red ones aside, "
        "then tell me when the board is clear.",
        "Please put my black cubes back on the staging squares, and yours aside. Let me know once the board is empty.",
    ),
}
CLEAR_RESUME_LINE = "Okay, let me finish tidying up."
CLEAR_HELD_LINE = "I'm holding a cube and all my squares are taken. Could you free one for me?"
STILL_CUBE_LINE = "I still see a cube on the {cells}. Please take it off, then tell me again."
START_CLEAR_LINE = "Before we start: please take the cubes off the {cells}. My black ones go on the staging squares."
START_CLEAR_ANY_LINE = "Before we start: please clear the board, hands off, and my black cubes on the staging squares."
# Start-up with cubes on the cells: the first stable frame
# decides. His black ones are tidied by the arm (as after a game); only red
# ones or an unreadable board get START_CLEAR_LINE, at the latest this long after.
STARTUP_LOOK_S = 3.0
STILL_CUBES_LINE = "I still see cubes on the {cells}. Please take them off, then tell me again."
# The same words heard again this soon are one sentence heard twice (two
# pages' mics, or whisper on noise twice): dropped, except a stop word.
VOICE_DUP_S = 2.0
VOICE_ADDRESSED = re.compile(r"\b(?:roberto|robert|roberta|robbie|robo)\b")  # whisper's spellings of his name
VOICE_HUSH = re.compile(r"\b(?:shut up|be quiet|quiet please|stop talking|keep quiet|silence|hush)\b")
HUSH_S = 180.0  # how long "be quiet" lasts (his name ends it sooner)
HUSH_LINE = "Okay, I'll keep quiet. Say my name when you need me."
CONV_S = 8.0  # open talk without his name is answered this long after his question or the last talk (15 s let lab chatter chain on, 2026-12-12)
# One word is noise unless it is an answer or a command (RobertoGame._voice_noise).
VOICE_ONE_WORD = {
    "yes", "yeah", "yep", "yup", "sure", "no", "nope", "nah", "okay", "ok", "alright", "ready", "go",
    "hint", "help", "hello", "hi", "hey", "bye", "goodbye", "stop", "wait", "continue", "resume",
    "again", "rematch", "easy", "normal", "hard", "perfect", "score", "centre", "center", "corner",
    "tidy", "cubes", "roberto", "shrug", "dance", "bow", "nod", "wave",
}  # fmt: skip
VOICE_MOVING_MIN_WORDS = 3  # while the arm moves (its motors are heard), shorter is noise
NUDGE_AFTER_S = 25.0  # the person's turn, no move and no word: one nudge
# A cube put down over a cell line reads as no move (vision_state STRAY_SOLID):
# held STRAY_SAY_S on the person's turn, the arm idle and no hand over the
# board, Roberto asks once a turn to push it into a cell (instead of the
# nudge, which would sound as if nothing had been played).
STRAY_SAY_S = 4.0
# "The board is clear" refused (pieces on record, or still tidying): why.
CLEAR_AFTER_GAME_LINE = "My cubes are still on the board{n}. Say new game and I'll tidy them up."
CLEAR_MID_GAME_LINE = "We're still playing{n}! Say new game if you want to start over."
CLEAR_TIDYING_LINE = "One moment, I'm still putting my cubes away."
CLEAR_FRESH_LINE = "Say new game{n} and we start fresh."
# Halted or failed, the arm waits for the operator: a spoken reset or "go on"
# never moves it (lab 2026-12-09: the model promised "I'll reset my
# position" while the arm stayed halted).
VOICE_RESET_WISH = re.compile(r"\b(reset|continue|go on|go ahead|carry on|resume|keep going|move on|undo|you can go(?! first))\b")
# While halted or faulted, a spoken "continue", "reset arm", "resume", "go on",
# "undo" (an order: no negation, no question, command_heard) is Reset arm
# itself (lab 2026-12-11), with Reset arm's own refusals said aloud.
# Names the word, so a "keep going" or "it's safe" gets the way to go on, not
# the model. Its own echo is dropped by the page (mic muted while he speaks and
# 1.2 s after, the echo filter) and by _echo for a multi-word run of it.
RESET_BY_HAND_LINE = "I'm paused{n}. Just say continue when you're ready."
# The words that reset a halted arm by voice (lab 2026-12-11): fewer
# than VOICE_RESET_WISH, so "move on" or "keep going" said in passing never moves it.
VOICE_RESET_ORDER = re.compile(r"\b(reset|continue|resume|go on|undo)\b")
VOICE_RESET_LINE = "Okay{n}, let's carry on."
# Talk about it, not an order: "I reset it", "I already reset", "undo that
# move" (a game move), a bare "can you reset" (whisper drops the "?").
VOICE_RESET_TALK = re.compile(
    r"\b(?:i|we|i've|we've)\s+(?:already\s+|just\s+)?(?:reset|undid|undo|continued|resumed)\b"
    r"|\bundo\s+(?:that|this|my|the|your|it)\b|^(?:can|could|would|will) you (?:reset|continue|undo|resume|go on)$"
)
VOICE_RESET_UNCONFIRMED_LINE = "I'm not sure I really stopped{n}. Please use the emergency stop."
VOICE_RESET_BUSY_LINE = "Hang on{n}, I'm still moving."
VOICE_RESET_PALM_LINE = "I still see your hand up{n}. Lower it first, then tell me again."
VOICE_RESET_AWAY_LINE = "I can't see you{n}. Come back in view, then tell me again."
# "Tidy up", "clean your cubes", "put your cubes away": his tidy-up again
# (lab 2026-12-09: asked twice after New Game had given it up, the model
# answered "I'll clean my cubes" and nothing moved).
# Only a command to Roberto: "clear the board" is what he asks the player, and
# "let me tidy up the board" / "should I clean the board?" are the player's.
VOICE_TIDY = re.compile(
    r"\b(tidy|clean)( up)? the board\b|\b(tidy|clean|clear)( up)? your (black )?(cubes|pieces|blocks)\b"
    r"|\bput (your|the black) (cubes|pieces|blocks) (back|away)\b"
    r"|^(?:(?:roberto|please|okay|ok|now|can you|could you),? )*(tidy|clean) up(,? (please|roberto|now))*[.!?]*$"  # a bare "tidy up": the whole utterance
)
# After a game, "clear the board (please)" is a command to him (lab 2026-12-12:
# the model said "All cells are now empty" and nothing moved).
VOICE_CLEAR_CMD = re.compile(
    r"^(?:(?:roberto|please|okay|ok|now|can you|could you),? )*clear (?:up )?(?:the|your) board(?:,? (?:please|roberto|now))*[.!?]*$"
)
# Not a command to Roberto: a "no" before it ("don't tidy the board", "no need
# to"), or the player's own tidying ("let me just tidy up the board", "I'm
# going to clean the board") unless it then turns to him ("could I ask you to").
VOICE_TIDY_NOT = re.compile(r"\b(don't|do not|dont|no need|not|never|no|wait|later)\b")
VOICE_TIDY_MINE = re.compile(r"\b(i|i'll|i will|i'm|i am|let me|let's|we|we'll|we're)\b(?!.*\byou\b)")
TIDY_PLAYING_LINE = "We're still playing{n}. After the game I tidy up my cubes."
TIDY_NOTHING_LINE = "My cubes are already off the board{n}."
TIDY_BUSY_LINE = "I'm on it, putting my cubes away."
TIDY_ARM_BUSY_LINE = "One moment{n}, I'm still moving. Ask me again in a second."
TIDY_NO_ARM_LINE = "My arm is off today{n}. Please put my cubes back on the staging squares."
NEW_GAME_SKIP_S = 15.0  # New Game twice this close while tidying: skip the tidy-up
STRAY_LINE = "I can't quite see your cube{n}. Could you push it into the middle of the {cell}?"
STRAY_LINE_TWO = "I can't tell where your cube is{n}: the {a} or the {b}? Push it into the middle of one, please."
NUDGE_LINE = "Take your time{n}. Ask me for a hint if you want one."
NUDGE_LINES = (
    NUDGE_LINE,
    "No rush{n}. If you're stuck, just ask me for a hint.",
    "Thinking it over{n}? I can give you a hint if you like.",
)
NUDGE_POOL = {
    "fun": (
        "Tick tock{n}! Need a hint? Just ask.",
        "Your move{n}! Stuck? I've got hints.",
        "Still with me{n}? Ask me for a hint any time!",
    ),
    "normal": NUDGE_LINES,
    "calm": (
        "Take all the time you need{n}. I can give you a hint if you'd like.",
        "No hurry at all{n}. Just ask if you'd like a hint.",
        "Whenever you're ready{n}. A hint is there if you want one.",
    ),
}
# A new game, said in turns per style; with a player the difficulty follows as
# its own sentence (MODE_LINES), never as "Difficulty: hard".
START_POOL = {
    "fun": (
        "New game{n}, let's go! You're X, you're up first.",
        "Round on{n}! You're X, so hit me with your first move.",
        "Fresh board{n}! X is yours, and you kick it off.",
    ),
    "normal": (
        "New game{n}! You're X, you go first.",
        "Fresh board{n}! You're X, so you start.",
        "Okay{n}, new game! You're X and the first move is yours.",
        "Here we go again{n}. You're X, you start.",
    ),
    "calm": (
        "A new game{n}. You're X, so take your time with the first move.",
        "Here's a fresh board{n}. You're X, and you go first. No rush.",
        "Let's begin{n}. You're X; whenever you're ready, you start.",
    ),
}
ROBOT_START_POOL = {
    "fun": ("New game{n}! I'm opening, watch this.", "Round on{n}! I'll kick it off."),
    "normal": ("New game{n}! I'll go first.", "Fresh board{n}! This time I start.", "New game{n}! My turn to open."),
    "calm": ("A new game{n}. I'll make the first move.", "Let's begin{n}. I'll start this time."),
}
MODE_LINES = {
    "easy": ("I'll go easy on you.", "I'll keep it gentle.", "I'll take it easy this time."),
    "normal": ("I'll play a fair game.", "A fair game, no tricks.", "I'll play it straight."),
    "hard": ("I'm playing my very best!", "No holding back this time!", "Full strength, so watch out!"),
}
EXPERIENCE_EASY = re.compile(
    r"\b(beginner|novice|(?<!not )(?<!not a )new|not (very |that |really |so )?(good|experienced)|never played"
    r"|first time|no experience|not really|no)\b"
)
EXPERIENCE_HARD = re.compile(r"\b(experienced|pro|expert|good|great|yes|yeah)\b")
# A name is up to three words in a row ("Kumi Kai"), up to the first word that
# is not one (NAME_STOP, a possessive): "I'm Kai from Lucerne" is "Kai".
_NAME_RUN = r"[a-z][a-z'-]*(?:\s+[a-z][a-z'-]*){0,2}"
_EXPLICIT = r"my name is|my name's|name is|call me"
_INTRO = rf"{_EXPLICIT}|i am called|i'm called|i am|i'm|im"
NAME_INTRO = re.compile(rf"\b(?:{_INTRO}|it's|this is)\s+({_NAME_RUN})")
# "Roberto" is a stop word ("hi Roberto" is no name) unless someone says it is
# theirs: then Roberto jokes about it instead of calling them "friend".
SAME_NAME = re.compile(rf"\b(?:{_INTRO})\s+roberto\b(?!')")
SAME_NAME_EXPLICIT = re.compile(rf"\b(?:{_EXPLICIT})\s+roberto\b(?!')")
SAME_NAME_LINE = "Roberto? That's my name too! Two Robertos at one board: this could get confusing."
NAME_UNSURE_LINE = "I didn't catch your name, so I'll call you friend for now. Just tell me your name anytime."
_NAME_STOP_WORDS = (
    """a an the and but or so i im am is my name it its this that here hi hello hey roberto
    new not very pretty quite really fairly rather somewhat kind sort bit little just also
    good great experienced beginner pro expert novice decent average bad okay ok fine sure
    alright yes yeah no nope never played play playing first time at to of in on with tic
    tac toe easy normal hard mode medium ready back well um uh hmm i'm it's that's i've
    i'd don't you're name's day morning afternoon evening night there thanks thank please
    again nice meet you how are today lets let's go start game cool awesome sorry wait when if later maybe what why
    from by for who as like now too speaking actually though called
    me myself intermediate advanced amateur newbie rookie skilled terrible awful bad rubbish
    nervous scared excited sometimes often usually rarely occasionally once twice absolutely
    definitely totally certainly probably course guess suppose think much lot all make
    easier harder easiest hardest unbeatable impossible difficulty level player players
    thinking stuck done finished confused lost tired happy sad bored winning losing going trying
    waiting still glad curious calm fun funny serious sir madam miss ma'am maam mister clear
    cleared empty honestly basically oh ah wow yep yup nah kinda sorta mostly dude bro man
    buddy mate haha lol huh whatever seriously damn"""
)
NAME_STOP = frozenset(_NAME_STOP_WORDS.split())
LEAD_NAME = re.compile(r"\s*([a-z][a-z'-]*)\s*[,.;:!\u2014\u2013-](?:\s|$)")
NAME_EXPLICIT = re.compile(rf"\b(?:{_EXPLICIT})\s+({_NAME_RUN})")
WRONG_NAME = re.compile(
    r"\b(not my name|my name is not|my name isn'?t|that'?s not my name|wrong name|that is not my name)\b"
)
WRONG_NAME_LINE = "Sorry about that! What should I call you?"
# The free-chat model, best first: the first one Ollama has
# is used, so a Mac without qwen still chats; HRI_LLM_MODEL overrides.
LLM_MODELS = ("qwen2.5:7b", "llama3.2:3b")
OLLAMA_TAGS = "http://127.0.0.1:11434/api/tags"
CHAT_MEMORY = 3  # earlier exchanges the model sees, so "why?" has something to refer to
CHAT_QUEUE_MAX = 3  # the person's questions waiting for the one chat slot
NAME_PROMPT = (
    "Extract the first name the person gives for themselves from their sentence. "
    "Reply with that one name only, or NONE if there is no name."
)
DIFFICULTY_LINES = {
    "easy": "I'll go easy on you.",
    "normal": "I'll play a fair, normal game.",
    "hard": "Full hard mode: I'll play my very best!",
}
DIFFICULTY_SET = {
    "easy": "Okay{n}, easy mode. I'll go easy on you.",
    "normal": "Normal mode{n}. A fair game it is.",
    "hard": "Full hard mode{n}. I'll play my very best!",
}
PROFILE_KEYS = ("name", "difficulty", "games_played", "human_wins", "robot_wins", "draws")
# Optional in the file (older profiles lack them): how to address the person,
# the style they chose and whether they chose it (a seeded style is not kept).
PROFILE_OPTIONAL = {"address": "", "style": "normal", "style_chosen": False}

# form of address and style
TITLES = {
    "sir": "Sir", "madam": "Madam", "madame": "Madam", "ma'am": "Madam", "maam": "Madam",
    "miss": "Miss", "mister": "Mister", "mr": "Mister", "ms": "Ms", "mrs": "Mrs",
}  # fmt: skip
_NOT = r"(?<!don't )(?<!dont )(?<!do not )(?<!never )(?<!not )"
VOICE_ADDRESS = re.compile(
    rf"{_NOT}\b(?:call me|address me as)\s+(sir|madam|madame|ma'?am|miss|mister|mr|ms|mrs)\b(?!')"
)
VOICE_NO_TITLE = re.compile(
    r"\b(?:no titles?|drop the (?:sir|madam|miss|mister|title)|just (?:call me )?(?:by )?my name"
    r"|(?:don'?t|do not|never) call me (?:sir|madam|ma'?am|miss|mister))\b"
)
ADDRESS_LINE = "Very well, {title}. That's how I'll address you."
NO_TITLE_LINE = "No titles then{n}. Just us and the board."
STYLES = ("calm", "normal", "fun")
VOICE_STYLE = {
    "calm": re.compile(
        rf"{_NOT}\b(?:calm (?:style|mode)|keep it calm|talk (?:more )?(?:slowly|calmly|slower|calmer)"
        r"|speak (?:more )?(?:slowly|calmly|slower))\b"
    ),
    "fun": re.compile(rf"{_NOT}\b(?:fun (?:style|mode)|make it (?:more )?fun|be more fun|be punchy|more punchy)\b"),
    "normal": re.compile(rf"{_NOT}\b(?:normal style|usual style|default style|talk normally)\b"),
}
STYLE_LINES = {
    "calm": "Of course{n}. I'll keep it calm and take my time.",
    "normal": "Back to my usual self{n}.",
    "fun": "Oh, you want fun{n}? Buckle up!",
}
# Told to the model in [LIVE STATE]; canned lines stay as they are.
STYLE_PROMPT = {
    "calm": "Speak calmly and slowly: short, gentle, clear sentences, no jokes at the person's expense.",
    "normal": "Your usual warm, slightly cheeky voice.",
    "fun": "Be punchy, playful and full of energy, short sentences, still kind.",
}
# A coarse age bucket from the person camera (mac/person.py, smoothed over
# several face frames) seeds the style of someone who has not chosen one:
# no gender, never said aloud, never logged, gone with the
# player. A spoken style always wins and is remembered; --no-age-style: off.
# The arm only slows (STYLE_SPEED): fun never runs faster than normal.
AGE_STYLE = {"young": "fun", "adult": "normal", "senior": "calm"}
AGE_WAIT_S = 2.0  # a new face's greeting waits this long at most for its bucket


def voice_style(t: str) -> str | None:
    """'calm' / 'normal' / 'fun' for a style command in lowercase text."""
    return next((st for st, rx in VOICE_STYLE.items() if rx.search(t)), None)


def ragequit_heard(t: str) -> bool:
    """The person gives up or rage quits (`t` lowercased): VOICE_RAGEQUIT,
    no question mark, and not a hint request ("I give up, give me a hint")."""
    if VOICE_RAGE_DEMO.search(t):  # "show me your rage quit(s)" (lab 2026-12-12: went to the model)
        return True
    return "?" not in t and bool(VOICE_RAGEQUIT.search(t)) and not VOICE_HINT.search(t)


def command_heard(rx: re.Pattern[str], t: str) -> re.Match[str] | None:
    """First `rx` match in lowercase `t` that is an order: no "?", and no
    negation or modal earlier in its clause ("don't play easy", "should I reset")."""
    if "?" in t:
        return None
    for m in rx.finditer(t):
        if VOICE_NOT_ORDER.search(re.split(r"[.!,;]", t[: m.start()])[-1]) is None:
            return m
    return None


def voice_difficulty(t: str) -> str | None:
    """'easy' / 'normal' / 'hard' for a difficulty command in lowercase text."""
    if (m := VOICE_LEVEL_ALONE.fullmatch(t.strip())) is not None:
        return m.group(1)
    for d, rx in (("easy", VOICE_EASY), ("hard", VOICE_HARD), ("normal", VOICE_NORMAL)):
        if command_heard(rx, t):
            return d
    if (m := command_heard(VOICE_LEVEL_WORD, t)) is not None and VOICE_NOT_ORDER.search(m.group(0)) is None:
        return m.group(2) or m.group(3)  # a negation between "difficulty" and the level word too
    return None


NOT_A_NAME = {  # lab 2026-12-12: "Ew", "Yo", "I'm outside" were taken as names
    "ew", "eww", "yuck", "yo", "nah", "meh", "huh", "oops", "ouch", "wow", "yay", "whoa",
    "outside", "inside", "here", "there", "back", "home", "away", "out", "in", "done", "fine", "good",
    "great", "ok", "okay", "ready", "sure", "sorry", "tired", "happy", "sad", "bored", "busy", "hungry",
    "lost", "confused", "excited", "late", "early", "new", "next", "first", "still", "just", "really",
    "playing", "trying", "going", "coming", "leaving", "thinking", "looking", "waiting", "winning", "losing",
}  # fmt: skip


def _name_word(w: str) -> str | None:
    w = w.strip("'-")
    if not w or w in NAME_STOP or len(w) > 20 or w.endswith("'s"):
        return None
    if w.lower() in NOT_A_NAME or w.lower() in FILLER:
        return None
    return w[:1].upper() + w[1:]


def _name_words(words: Sequence[str]) -> str | None:
    """Up to three name words in a row, from the first; None without one."""
    out: list[str] = []
    for w in words[:3]:
        if (n := _name_word(w)) is None:
            break
        out.append(n)
    return " ".join(out) or None


def explicit_name(t: str) -> str | None:
    """A name given on purpose mid-game ("my name is ...", "call me ..."), lowercase text."""
    if SAME_NAME_EXPLICIT.search(t):
        return "Roberto"
    m = NAME_EXPLICIT.search(t)
    return _name_words(m.group(1).split()) if m else None


def parse_intro(text: str) -> tuple[str | None, str | None]:
    """(name, difficulty) from an onboarding answer, deterministic. The name
    from "I'm Anna" / "my name is Anna" or a short answer ("Anna, beginner");
    the difficulty from a difficulty command or the experience words, None
    when neither says anything."""
    t = " ".join(text.lower().split())
    # A difficulty phrase is never part of a name: "Sam, harder" is Sam.
    rest = t
    for rx in (VOICE_EASY, VOICE_HARD, VOICE_NORMAL, VOICE_LEVEL_WORD):
        rest = rx.sub(" ", rest)
    name = "Roberto" if SAME_NAME.search(t) else None
    if name is None:
        for m in NAME_INTRO.finditer(rest):
            if (name := _name_words(m.group(1).split())) is not None:
                break
    if name is None and (m := LEAD_NAME.match(rest)) is not None:
        name = _name_word(m.group(1))  # "Kai, I play a lot" / "Kai - beginner"
    if name is None:
        words = re.findall(r"[a-z][a-z'-]*", rest)
        if 1 <= len(words) <= 3:
            first = next((i for i, w in enumerate(words) if _name_word(w)), None)
            name = _name_words(words[first:]) if first is not None else None
    level = voice_difficulty(t)
    if level is None:
        if EXPERIENCE_EASY.search(t):
            level = "easy"
        elif EXPERIENCE_HARD.search(t):
            level = "hard"
    return name, level


def name_from_model(reply: str) -> str | None:
    """The model's answer to NAME_PROMPT as a name ("Kumi Kai"), or None."""
    line = (reply or "").strip().split("\n")[0]
    words = re.findall(r"[A-Za-z][A-Za-z'-]*", line)
    if not words or words[0].lower() in ("none", "unknown", "null"):
        return None
    return _name_words([w.lower() for w in words])


def load_player(path: Path | None) -> dict | None:
    """The remembered profile, or None (no file, unreadable, or not a profile)."""
    if path is None or not path.exists():
        return None
    try:
        import json

        d = json.loads(path.read_text())
        prof = {k: d[k] for k in PROFILE_KEYS}
        if not isinstance(prof["name"], str) or not prof["name"].strip():
            return None
        prof["difficulty"] = G.difficulty(str(prof["difficulty"]))
        for k in PROFILE_KEYS[2:]:
            n = prof[k]
            if isinstance(n, float) and n.is_integer() and abs(n) < 1e9:
                n = int(n)
            if isinstance(n, bool) or not isinstance(n, int) or n < 0:
                return None  # a score that is not a finite non-negative whole number: corrupt
            prof[k] = n
        address, style = d.get("address", ""), d.get("style", "normal")
        prof["address"] = address if address in TITLES.values() else ""
        prof["style"] = style if style in STYLES else "normal"
        # Before the camera seed only a spoken choice set a style: calm or fun was chosen.
        prof["style_chosen"] = bool(d.get("style_chosen", prof["style"] != "normal"))
        return prof
    except (OSError, ValueError, KeyError, TypeError, OverflowError):
        return None


def save_player(path: Path, profile: dict | None) -> None:
    """Write the profile atomically, or delete the file for None."""
    import json

    if profile is None:
        path.unlink(missing_ok=True)
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    data = {k: profile[k] for k in PROFILE_KEYS} | {k: profile.get(k, v) for k, v in PROFILE_OPTIONAL.items()}
    tmp.write_text(json.dumps(data, indent=2))
    tmp.replace(path)
WAVE_LINE = "Hey there!"
WAVE_LINES = (WAVE_LINE, "Hi! Nice wave.", "Hello to you too!", "Hey, I see you!")

# the person reader (mac/person.py)
# Roberto answers what the laptop camera sees with his body and his voice.
# The open palm is a social hold before his next move, not a safety function.
THUMBS_UP_LINES = (
    "Thanks! I like you too.",
    "Glad you approve!",
    "A thumbs up! That makes my motors happy.",
)
THUMBS_DOWN_LINES = ("Tough crowd!", "Ouch. I'll try harder.", "A thumbs down? Noted.")
PALM_LINE = "Okay, I'll wait."
# An open palm during a motion halts it PALM_HALT_EXTRA_S after the reader's
# palm event (which itself needs mac/person.py GESTURE_HOLD_S of a held palm;
# ~0.6 s in all). A courtesy stop, not a safety
# function: the E-stop stays the guard.
PALM_HALT_EXTRA_S = 0.2
PALM_HALT_LINE = "Okay, I've stopped right here. Lower your hand and say continue when it's safe."
PALM_HALT_WHY = "an open palm"
HALTED_LINE = "Whoa, I've stopped. Say continue when you're ready."
FAILED_LINE = "Oops, that didn't work. Please check my cube, then say continue."
# The UR3e's own protective stop (lab 2026-12-05: a 1.0x centre placement):
# UrArm asks the robot after a failed move and says so (PROTECTIVE_WHY).
PROTECTIVE_WHY = "protective stop"
FAILURE_ASK_S = 3  # s: the one status question after a failed move (a hung NUC must not hold the fault back)
PROTECTIVE_LINE = "Oops, my safety stop kicked in. Once it's cleared, say continue."


# Back from a fault (Reset arm or a spoken continue): no arm talk to the player.
RESUME_RETRY_LINE = "Okay, let me try that again."
RESUME_TURN_LINE = "All good. Your turn!"
# Another halt set outside the game (place.py halt): the operator's hint is logged.
OUTSIDE_HALT_LINE = "I can't move just yet. Give me a moment."
# The spatial guard (core/safety.py level): its reason stays in the log.
GUARD_WAIT_CAMERA_LINE = "Hold on, I can't see the board right now."
GUARD_WAIT_HAND_LINE = "I'll wait until your hands are off the board."
GUARD_STOP_CAMERA_LINE = "Whoa, I can't see the board, so I stopped. Say continue when it's back."
GUARD_STOP_HAND_LINE = "Whoa, hands off the board! I stopped. Say continue when you're ready."


def guard_wait_line(why: str) -> str:
    """The guard holds the next motion back: why, in the player's words."""
    return GUARD_WAIT_CAMERA_LINE if "camera" in why else GUARD_WAIT_HAND_LINE


def guard_stop_line(why: str) -> str:
    """The guard halts a running motion: why, in the player's words."""
    return GUARD_STOP_CAMERA_LINE if "camera" in why else GUARD_STOP_HAND_LINE


def failed_line(why: str) -> str:
    """What Roberto says when a move failed (not halted): the protective stop
    by name, anything else as before."""
    return PROTECTIVE_LINE if why.startswith(PROTECTIVE_WHY) else FAILED_LINE
# Said as a command and never negated ("I'm not ready", "don't go on").
VOICE_GO_ON = re.compile(
    r"^(?:(?:okay|ok|alright|yes|yeah|roberto|now|so),? )*(?:i'?m |we'?re )?"
    r"(?:go on|go ahead|carry on|continue|keep going|you can go( on)?|go|let'?s go|ready|resume)"
    r"(?:[ ,]+(?:now|please|roberto))*[.!]*$"
)
STOP_HALT_LINE = "Okay, stopped. Say continue when you're ready."
VOICE_HOLD_LINES = ("Okay, I'll wait.", "Sure, waiting for you.", "No problem, I'll hold still.")
VOICE_RESUME_LINES = ("Alright, here we go.", "Okay, carrying on.", "Back to it, then.")
# The player out of the laptop camera's view during a game or tidy-up: after
# AWAY_HOLD_S no next motion starts (silent); after AWAY_HALT_S a running
# place, clear or gesture is halted (its line says why); after AWAY_SAY_S with
# the arm still Roberto says so, at most once per AWAY_COOLDOWN_S, and says
# welcome back only after that line; under AWAY_BACK_S gone is back in view.
# absent_halt off (--no-absent-halt): no halt; with --away-go-on the hold lets
# go after AWAY_GO_S with one of AWAY_GO_LINES, until the next game, phase or
# move (_away_key; lab 2026-12-11: Roberto froze at home while Kai filmed from
# the E-stop). Spectators are not the player
# (PlayerTrack). History: the 2026-12-05 commits.
AWAY_HOLD_S = 1.5
AWAY_SAY_S = 5.0
AWAY_HALT_S = 2.0
AWAY_BACK_S = 0.5  # in view again: under this many seconds gone
AWAY_COOLDOWN_S = 45.0
AWAY_LINE = "Hey, where'd you go? I'll wait right here until you're back."
AWAY_GO_S = 5.0
AWAY_GO_LINES = {  # by phase: what Roberto goes on with (never "I'll wait")
    "robot": (
        "Hey, where'd you go? I'm taking my move!",
        "Did you step away? Watch closely, I'm going anyway!",
    ),
    "clearing": (
        "Where'd you go? I'll tidy up anyway.",
        "No one there? Fine, I'll clean up on my own.",
    ),
    "other": (
        "Hey, where'd you go? Your move whenever you're back.",
        "Did you step away? The board's waiting for you.",
    ),
}
AWAY_HALT_LINE = "You stepped away, so I paused. Say continue when you're back."
WELCOME_BACK_LINE = "Welcome back. Ready when you are."
MOTIONS = ("place", "clear", "gesture", "retreat", "home", "knock", "point")  # RobertoGame.busy while the arm moves
AWAY_HALTS = ("place", "clear", "gesture", "knock", "point")
# Spectators (the reader's other faces, 2026-12-05): one line when someone
# joins the player, once a visit; one when a spectator smiles within
# SPECTATOR_MOMENT_S of a block, a fork, a threat or an outcome, once a game.
AUDIENCE_LINES = (
    "Looks like we've got an audience!",
    "Brought a friend for backup?",
    "Oh, a spectator! No pressure.",
)
SPECTATOR_SMILE_LINES = (
    "Even your friend liked that move!",
    "Your friend sees what's coming!",
    "Ha, your friend is enjoying this.",
)
SPECTATOR_MOMENT_S = 6.0
GOOD_SPORT_LINES = (
    "Well played! That smile is earned.",
    "You won fair and square. Enjoy it!",
)
VICTORY_LINES = ("Peace to you too!", "Victory? Not so fast!")
POINT_LINES = ("Got an idea? I'm listening.", "A moment of genius coming up?")
FIST_LINES = ("Fist bump! Well, almost.", "Fighting spirit, I like it!")
LOVE_LINES = ("Aww, right back at you!", "I love you too, human!")
HAPPY_LINES = ("Someone's in a good mood!", "I like that smile.")
# A smile, by what is on the board ("I like that smile" every
# game): the model is told why the person may be smiling (smile_context), and
# the canned line fits it.
SMILE_PLAN_LINES = ("That grin says you've spotted something.", "Smiling like you've got a plan? Hmm.")
SMILE_UNDER_PRESSURE_LINES = ("Still smiling? Brave, I like it.", "Smiling under pressure. Respect!")
SMILE_FUN_LINES = ("That smile is contagious!", "Glad you're having fun.", "Nice to see you enjoying this.")
# Small talk: once a game on the person's turn, after
# SMALL_TALK_AFTER_S of quiet (before the nudge), never on the first move and
# never a line twice until all were said.
SMALL_TALK_AFTER_S = 12.0
SMALL_TALK_LINES = (
    "Take your time. I'm a robot, I've got all day.",
    "Between you and me, the centre is my favourite square.",
    "I practise this every night, you know. Against myself.",
    "No rush. I like watching people think.",
    "Corners or edges? I have a feeling about your next move.",
    "Fun fact: perfect tic-tac-toe always ends in a draw. Let's see how perfect we are.",
    "Thinking hard? I can almost hear the gears turning. Oh wait, those are mine.",
    "Go on, surprise me.",
)
SURPRISE_LINES = ("Didn't see that coming?", "Surprised? So am I, sometimes.")
CALM_LINES = ("No hard feelings, I hope!", "Easy now, it's just a game.")

# reactions through the model
# What the person shows (a hand sign, a mood) and a sharp move on the board get
# a fresh line from the local model, with the game and the person as context,
# maybe ending in one arm gesture as [GESTURE: name]; too slow (REACT_TIMEOUT_S),
# the canned line and gesture. One reaction at a time, REACT_COOLDOWN_S apart
# whatever triggered it, and the same sign or mood not again within REACT_REPEAT_S.
REACT_COOLDOWN_S = 8.0
REACT_REPEAT_S = 30.0
# Nothing spontaneous (a reaction, a nudge) while Roberto is still talking: each
# of his lines keeps him quiet REACT_GAP_S after its expected end.
REACT_GAP_S = 1.5
SPEECH_S_PER_CHAR = 0.065  # the browser's voice, roughly
# A hand sign refused only because Roberto was talking or the chat was busy is
# kept this long and answered once he is free (the cooldown and repeat rules stay).
SIGN_HOLD_S = 4.0
REACT_TIMEOUT_S = 2.5  # qwen2.5:7b answered in 1.2 to 1.9 s, warm (2026-11-28)
# A quip about the person's move (a block, a threat, a fork) is said before his
# arm starts, never on top of his own move (lab 2026-12-05: "Nice block!" came
# after "I'll take the ..."). The placement waits for it, at most this long;
# a quip later than the arm's start is dropped.
MOVE_QUIP_WAIT_S = REACT_TIMEOUT_S + 0.5
# What he says as the arm starts: anticipation, not the cell.
ANNOUNCE_POOL = {
    "fun": ("Watch this!", "Here goes nothing!", "Ooh, I've got one!", "Hold on to your cubes!"),
    "normal": ("Watch this.", "My turn. Here goes.", "I know just the spot.", "Alright, here I come."),
    "calm": ("Alright, my move.", "Let me place this one.", "Here we go, nice and steady."),
}
# Arm gestures the model may pick: the gentle ones; the bold ones only with
# --cheat-gestures, as on a cheat (a hand may be right at the board).
SOCIAL_GESTURES = ("nod", "no", "wave", "bow", "celebrate", "sad", "shrug", "think", "ready")
BOLD_GESTURES = ("mad", "shake", "taunt", "rage", "ragequit")
VALID_ARM_GESTURES = frozenset(emote.GESTURES)  # the two sets above together
# The model's own words for a gesture ([GESTURE: smile]) -> the arm gesture
# nearest to it; any other word plays nothing.
GESTURE_SYNONYMS = {
    word: gesture
    for gesture, words in {
        "nod": "smile grin happy yes agree approve ok okay thumbs_up",
        "celebrate": "laugh cheer dance joy yay victory excited party clap",
        "shrug": "confused unsure puzzled dunno",
        "wave": "greet hello hi bye goodbye",
        "bow": "thanks thank_you love heart respect",
        "think": "hmm ponder idea wonder",
        "sad": "cry sigh frown sorry disappointed",
        "no": "no disagree",  # the gentle headshake; the bold shake by name only
        "mad": "angry annoyed",  # the bold ones: only with --cheat-gestures
        "taunt": "smirk tease",
    }.items()
    for word in words.split()
}
NO_GESTURE_WORDS = frozenset(("none", "nothing", "null", "no_gesture"))
GESTURE_TAG = re.compile(r"\[\s*gesture\s*:\s*([^\]]*)\]", re.IGNORECASE)
# A chat answer that opens with yes or no: the arm nods or says a gentle "no"
# (not "No problem" or "No worries", which mean yes).
YES_ANSWER = re.compile(
    r"(?:yes|yeah|yep|yup|sure|definitely|absolutely|of course|certainly|indeed)\b"
    r"(?!\s+not\b)",  # "definitely not", "of course not" are a no
    re.IGNORECASE,
)
NO_ANSWER = re.compile(
    r"(?:(?:no|nope|nah)\b(?!\s+(?:problem|worries)\b)"
    r"|(?:definitely|absolutely|of course|certainly) not\b)",
    re.IGNORECASE,
)
# Never read aloud from a model's reaction: a bracketed span (also an unclosed
# one the token cap cut off), a short stage direction in parentheses
# ("(smiles)"), a bare "gesture: x" ending the reply.
UNSPOKEN = re.compile(
    r"\[[^\]]*(?:\]|$)|\{[^}]*(?:\}|$)|<[^<>\n]{1,30}>"
    r"|\(\s*(?:[a-z]+\s+){0,2}(?:smil|grin|laugh|chuckl|giggl|wink|nod|wav|shrug|sigh|beep|whir|bow|clap"
    r"|cheer|gasp|blush|sob|cr[iy]|frown|danc|spin|buzz)[a-z]*(?:\s+[a-z]+){0,2}\s*\)"
    r"|\bgesture\s*:\s*\S*\s*$",
    re.IGNORECASE,
)
REACT_RULES = (
    "React to that in one short spoken sentence of at most twelve words, in "
    "character and about this moment"
)
# signal -> (what the model is told, canned lines, canned gesture, face)
REACTIONS: dict[str, tuple[str, tuple[str, ...], str, str]] = {
    "thumbs_up": ("The person gives you a thumbs up.", THUMBS_UP_LINES, "nod", "happy"),
    "thumbs_down": ("The person gives you a thumbs down.", THUMBS_DOWN_LINES, "sad", "sad"),
    "victory": ("The person shows you a victory sign.", VICTORY_LINES, "celebrate", "happy"),
    "pointing_up": ("The person points a finger up, as if they had an idea.", POINT_LINES, "think", "thinking"),
    # No nod: a thumb MediaPipe misses reads as a fist (lab 2026-12-09: thumbs down nodded at).
    "closed_fist": ("The person raises a fist at you.", FIST_LINES, "", "happy"),
    "i_love_you": ("The person shows you the 'I love you' hand sign.", LOVE_LINES, "bow", "happy"),
    "good_sport": ("The person is smiling after beating you.", GOOD_SPORT_LINES, "bow", "happy"),
    "happiness": ("The person is smiling.", HAPPY_LINES, "nod", "happy"),
    "surprise": ("The person looks surprised.", SURPRISE_LINES, "shrug", "surprised"),
    "anger": ("The person looks annoyed.", CALM_LINES, "", "sad"),
    "blocked": ("The person just blocked your winning line.", BLOCKED_LINES, "", "mad"),
    "fork": ("The person just set up two ways to win at once.", FORK_LINES, "", "surprised"),
    "threat": ("The person now has two in a row.", THREAT_LINES, "", "surprised"),
    "my_threat": ("Your move just made two in a row: you win next turn unless the person blocks it.",
                  MY_THREAT_LINES, "", "happy"),
    "my_fork": ("Your move just set up two ways to win at once.", MY_FORK_LINES, "", "happy"),
}  # fmt: skip
# FER+ "sad" is mostly a neutral face looking down at the board (sim and lab,
# 2026-12-05): never reacted to, never told to the model ("I hope you feel
# better soon" to someone thinking). The reader still reports it.
MOOD_WORDS = {"happiness": "smiling", "surprise": "surprised", "anger": "annoyed"}
PRAISE_LINES = (
    "Thank you! I've been practising.",
    "Aww, thanks! You're not bad yourself.",
    "Thank you! My circuits are blushing.",
)


def gesture_word(word: str) -> str:
    """A gesture word as the tables spell it: "'Thumbs up!'" -> "thumbs_up"."""
    return re.sub(r"[^a-z]+", "_", (word or "").lower()).strip("_")


def arm_gesture(word: str, allowed: Collection[str]) -> str:
    """The arm gesture for a gesture word from the model ("Smile", "thumbs up",
    '"nod"'), or "" when it names none or the gesture is not in `allowed`."""
    w = gesture_word(word)
    if w in NO_GESTURE_WORDS:
        return ""
    w = GESTURE_ALIAS.get(w, w)
    w = GESTURE_SYNONYMS.get(w, w)
    return w if w in allowed else ""


def react_text(reply: str) -> str:
    """A model reaction without what is never read aloud (UNSPOKEN), closing
    the gap and the doubled punctuation each cut leaves."""
    t = re.sub(r"\s*\x00\s*", "\x00", UNSPOKEN.sub("\x00", reply or ""))
    t = re.sub(r"([.,!?;:])\x00+[.,!?;:]+", r"\1", t)  # "Okay. [tag]." -> "Okay."
    t = re.sub(r"\x00+([.,!?;:])", r"\1", t)  # "I got you [tag]." -> "I got you."
    return " ".join(t.replace("\x00", " ").split())


def _kind(ev: Any) -> str:
    """Anomaly name from an HriEvent (Enum member, or a plain string)."""
    k = ev.kind
    return str(getattr(k, "name", k)).upper()

HALT_RETRY_S = 1.0  # an unconfirmed guard halt is sent again this often
HALT_FAILED_LINE = "I could not confirm the stop. Use the emergency stop!"
# The board moved under a running placement or clear: halted (Runner
# _board_moved_halt), at least this many cards displaced and more displaced
# than in place in the frame.
MOVED_HALT_CARDS = 2
BOARD_MOVED_HALT_LINE = "Whoa, the board moved, so I paused. Say continue when you're ready."
BOARD_MOVED_RESUME_HALT_LINE = "Whoa, the board moved, so I paused. Hands off and I'll carry on."
BOARD_RESUME_LINE = "Hands off, please. I'll carry on."
BOARD_RESUME_S = 2.0  # the board back and nothing over it this long before he resets himself
STILL_PX = 2.0  # a card moving more than this between fresh frames: the board is not still
RESUME_GAP_S = 0.5  # a longer gap between fresh frames restarts that window
GUARD_INTRUSION_WHY = "something is in the board area"  # safety.Monitor.level, not a silent camera
BOARD_CARDS = 4  # all board cards seen: a board left in a new place may resume
RESUME_HALT_LINE = "Okay, stopping right here. Hands off and I'll carry on."
