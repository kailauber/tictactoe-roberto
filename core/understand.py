"""Working out what a person meant.

One model call decides everything: whether an utterance is a move, a command,
a request about the objects on the table, or just conversation. There is no
competing pattern layer, because two layers racing each other is what produced
"I take bottom left" being answered with "which colour?" — the word "take"
belonged to both.

Patterns survive only as an offline fallback in `moves.py`, used when the model
cannot be reached, so the robot degrades to something usable rather than
nothing.

The prompt and the parsing are here, pure and testable. The network call lives
in `mac/llm.py`; a domain package that reaches the network is a domain package
you cannot test.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass

ACTIONS = (
    "move",         # play a square; needs cell 0..8
    "new_game",
    "easier",
    "harder",
    "board",        # what is on the board
    "why",          # why did you play there
    "whose_turn",
    "help",
    "quit",
    "look",         # what can you see on the table
    "find",         # where is the <colour> one
    "point",        # point at the <colour> one
    "pick",         # pick up the <colour> one
    "drop",
    "home",
    "stop",
    "chat",         # anything else
)

COLOURS = ("red", "orange", "yellow", "green", "blue", "purple", "pink")

NEEDS_COLOUR = frozenset({"find", "point", "pick"})
GAME_ACTIONS = frozenset({"move", "new_game", "easier", "harder", "board",
                          "why", "whose_turn", "help", "quit"})
ROBOT_ACTIONS = frozenset({"look", "find", "point", "pick", "drop", "home"})

SYSTEM = (
    "Label one sentence spoken to a robot arm that plays tic-tac-toe and can "
    "also pick up coloured objects. Reply with JSON only, no prose:\n"
    '{"action": "<action>", "cell": <0-8 or null>, '
    '"colour": "<colour or null>", "confidence": <0.0-1.0>}\n\n'
    "Game actions:\n"
    "  move        naming a square to play in\n"
    "  new_game    start, restart or play again\n"
    "  easier      wants the robot to play worse, or says they are a beginner\n"
    "  harder      wants a real challenge or the robot's best play\n"
    "  board       asking what is on the board\n"
    "  why         asking why the robot made its last move\n"
    "  whose_turn  asking whose turn it is\n"
    "  help        asking how to play or what they can say\n"
    "  quit        wants to stop playing\n\n"
    "Object actions, which have nothing to do with the game:\n"
    "  look        asking what the robot can see on the table\n"
    "  find        asking whether it can see a coloured object\n"
    "  point       asking it to point at a coloured object\n"
    "  pick        asking it to pick up or grab a coloured object\n"
    "  drop        asking it to let go of what it holds\n"
    "  home        asking it to return to its home position\n"
    "  stop        asking it to stop moving right now\n\n"
    "  chat        anything else: greetings, questions about the robot, "
    "technical questions, small talk\n\n"
    "Board squares are numbered left to right, top to bottom:\n"
    "  0 1 2\n  3 4 5\n  6 7 8\n"
    "So centre is 4, top left is 0, bottom right is 8.\n\n"
    "Important: during a game, phrases like 'I take bottom left', 'I'll go "
    "centre' or just 'top right' are moves, not object actions. Only treat "
    "something as an object action when a colour or the table is mentioned.\n"
    "'board' means only the noughts and crosses grid. Asking what the "
    "robot can see, or what is on the table, is 'look' even during a "
    "game.\n"
    "Use confidence below 0.5 when unsure, and prefer chat when it is not "
    "clearly one of the others: acting on a guess is worse than answering."
)

EXAMPLES: tuple[tuple[str, str], ...] = (
    ("top right", '{"action":"move","cell":2,"colour":null,"confidence":0.95}'),
    ("I take bottom left",
     '{"action":"move","cell":6,"colour":null,"confidence":0.9}'),
    ("stick one in the middle for me",
     '{"action":"move","cell":4,"colour":null,"confidence":0.9}'),
    ("let's have a go",
     '{"action":"new_game","cell":null,"colour":null,"confidence":0.9}'),
    ("I have never played before, go gentle",
     '{"action":"easier","cell":null,"colour":null,"confidence":0.95}'),
    ("pick up the red one",
     '{"action":"pick","cell":null,"colour":"red","confidence":0.95}'),
    ("what can you see",
     '{"action":"look","cell":null,"colour":null,"confidence":0.9}'),
    ("what is on the board",
     '{"action":"board","cell":null,"colour":null,"confidence":0.95}'),
    ("what else is on the table",
     '{"action":"look","cell":null,"colour":null,"confidence":0.9}'),
    ("how does a hash map work",
     '{"action":"chat","cell":null,"colour":null,"confidence":0.95}'),
    ("why do you sound like that",
     '{"action":"chat","cell":null,"colour":null,"confidence":0.9}'),
)


@dataclass(frozen=True)
class Understanding:
    action: str = "chat"
    cell: int | None = None
    colour: str | None = None
    confidence: float = 0.0

    @property
    def is_game(self) -> bool:
        return self.action in GAME_ACTIONS

    @property
    def is_robot(self) -> bool:
        return self.action in ROBOT_ACTIONS

    @property
    def usable(self) -> bool:
        """Whether to act on this rather than simply reply.

        A move needs a real square, and an object action needs a colour;
        without them the robot would be guessing where to put a token or what
        to reach for.
        """
        if self.confidence < 0.6:
            return False
        if self.action == "move":
            return self.cell is not None and 0 <= self.cell < 9
        if self.action in NEEDS_COLOUR:
            return self.colour in COLOURS
        return self.action in ACTIONS and self.action != "chat"


def build_messages(text: str, in_game: bool = False) -> list[dict[str, str]]:
    """Prompt for one utterance.

    Whether a game is running changes what a bare square name means, so the
    model is told.
    """
    system = SYSTEM
    if in_game:
        system += ("\n\nA game is in progress right now, so a bare square "
                   "name is almost certainly a move.")
    else:
        system += ("\n\nNo game is running, so a square name is probably not "
                   "a move unless they also ask to play.")
    msgs: list[dict[str, str]] = [{"role": "system", "content": system}]
    for user, reply in EXAMPLES:
        msgs.append({"role": "user", "content": user})
        msgs.append({"role": "assistant", "content": reply})
    msgs.append({"role": "user", "content": text})
    return msgs


def parse(raw: str) -> Understanding:
    """Read the model's answer. Anything malformed becomes plain chat.

    Forgiving about wrapping prose and code fences, never about inventing an
    action: a bad reply must make the robot talk, not move.
    """
    if not raw:
        return Understanding()
    match = re.search(r"\{.*?\}", raw, re.S)
    if not match:
        return Understanding()
    try:
        d = json.loads(match.group(0))
    except (json.JSONDecodeError, TypeError):
        return Understanding()
    if not isinstance(d, dict):
        return Understanding()

    action = str(d.get("action", "chat")).strip().lower()
    if action not in ACTIONS:
        return Understanding()

    cell = d.get("cell")
    try:
        cell = int(cell) if cell is not None else None
    except (TypeError, ValueError):
        cell = None
    if cell is not None and not 0 <= cell < 9:
        cell = None

    colour = d.get("colour")
    colour = str(colour).strip().lower() if colour else None
    if colour not in COLOURS:
        colour = None

    try:
        confidence = float(d.get("confidence", 0.0))
    except (TypeError, ValueError):
        confidence = 0.0

    return Understanding(action, cell, colour, max(0.0, min(1.0, confidence)))
