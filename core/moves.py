"""Turn what a person says into a board cell.

People do not say "index four". They say "centre", "top left", "the middle one",
"row two column three", or just "five". This module maps all of those onto
0..8 and, crucially, reports when it cannot — a wrong guess puts a token in the
wrong square, which is worse than asking again.

Pure functions, no I/O, so the whole vocabulary is unit-testable.
"""

from __future__ import annotations

import re
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from .understand import Understanding

# 0 1 2
# 3 4 5
# 6 7 8
NAMES: dict[str, int] = {
    "top left": 0, "upper left": 0, "top left corner": 0, "north west": 0,
    "top": 1, "top middle": 1, "top centre": 1, "top center": 1, "north": 1,
    "top right": 2, "upper right": 2, "north east": 2,
    "left": 3, "middle left": 3, "centre left": 3, "center left": 3, "west": 3,
    "centre": 4, "center": 4, "middle": 4, "the middle": 4, "central": 4,
    "right": 5, "middle right": 5, "centre right": 5, "east": 5,
    "bottom left": 6, "lower left": 6, "south west": 6,
    "bottom": 7, "bottom middle": 7, "bottom centre": 7, "south": 7,
    "bottom right": 8, "lower right": 8, "south east": 8,
}

WORD_NUMBERS: dict[str, int] = {
    "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    "six": 6, "seven": 7, "eight": 8, "nine": 9,
    "first": 1, "second": 2, "third": 3,
}

ROW_WORDS = {"top": 0, "first": 0, "one": 0, "middle": 1, "second": 1,
             "two": 1, "centre": 1, "center": 1, "bottom": 2, "third": 2,
             "three": 2, "last": 2}
COL_WORDS = {"left": 0, "first": 0, "one": 0, "middle": 1, "second": 1,
             "two": 1, "centre": 1, "center": 1, "right": 2, "third": 2,
             "three": 2, "last": 2}

_CORNERS = {"corner": None}


def normalise(text: str) -> str:
    """Lowercase, drop punctuation, collapse spaces.

    Apostrophes are deleted rather than replaced by a space, so "let's"
    becomes "lets" and stays one word.
    """
    t = text.lower().strip()
    t = re.sub(r"['\u2019]", "", t)
    t = re.sub(r"[^\w\s]", " ", t)
    return re.sub(r"\s+", " ", t).strip()


def _row_col(text: str) -> int | None:
    """"row two column three", "r2c3", "second row third column"."""
    m = re.search(r"\br(?:ow)?\s*([1-3])\D{0,12}?c(?:ol(?:umn)?)?\s*([1-3])\b", text)
    if m:
        return (int(m.group(1)) - 1) * 3 + (int(m.group(2)) - 1)

    m = re.search(r"\b(\w+)\s+row\b.*?\b(\w+)\s+column\b", text)
    if m and m.group(1) in ROW_WORDS and m.group(2) in COL_WORDS:
        return ROW_WORDS[m.group(1)] * 3 + COL_WORDS[m.group(2)]

    m = re.search(r"\brow\s+(\w+)\b.*?\bcolumn\s+(\w+)\b", text)
    if m and m.group(1) in ROW_WORDS and m.group(2) in COL_WORDS:
        return ROW_WORDS[m.group(1)] * 3 + COL_WORDS[m.group(2)]
    return None


def parse_cell(text: str) -> int | None:
    """Return a 0..8 cell, or None when the text does not clearly name one.

    Ambiguity resolves to None on purpose. Asking again costs a sentence;
    playing the wrong square corrupts the game.
    """
    if not text:
        return None
    t = normalise(text)

    if (cell := _row_col(t)) is not None:
        return cell

    # Longest name first so "top left" wins over "top" and "left".
    for name in sorted(NAMES, key=len, reverse=True):
        if re.search(rf"\b{re.escape(name)}\b", t):
            return NAMES[name]

    # Spoken or written 1..9, as people number the squares.
    m = re.search(r"\b([1-9])\b", t)
    if m:
        return int(m.group(1)) - 1
    for word, num in WORD_NUMBERS.items():
        if re.search(rf"\b{word}\b", t) and 1 <= num <= 9:
            return num - 1
    return None


def cell_name(cell: int) -> str:
    """Human-readable name for a cell, for speech."""
    if not 0 <= cell < 9:
        raise ValueError(f"cell {cell} out of range")
    return ("top left", "top middle", "top right",
            "middle left", "the centre", "middle right",
            "bottom left", "bottom middle", "bottom right")[cell]


INTENTS = {
    "new_game": (r"\b(new game|restart|start over|play again|reset|"
                 r"start a game|lets play|begin)\b"),
    "quit": r"\b(stop playing|quit|give up|im done|thats enough)\b",
    "help": r"\b(help|how do i|what do i say|explain the rules|how does this work)\b",
    "board": r"\b(whats the board|board state|where are we|show the board|"
             r"what does the board look like)\b",
    "whose_turn": r"\b(whose turn|whos turn|is it my turn|my turn)\b",
    # Must not swallow "why do you sound odd". Only questions about a move.
    "why": (r"\b(why (did|would) you (play|take|pick|choose|go|put)|"
            r"why there|why that (square|cell|move|one)|"
            r"explain (your|that) move|what was your reasoning)\b"),
    "undo": r"\b(undo|take that back|i made a mistake)\b",
    "easier": (r"\b(i('| a)?m a (complete )?beginner|go eas(y|ier)|"
               r"play\b.{0,24}?\bbad(ly)?|play worse|too hard|"
               r"easier|let me win|i('| a)?m new|take it easy|be gentle|"
               r"worse|dumber|make it easier)\b"),
    "harder": (r"\b(play (your )?best|full strength|be an expert|harder|"
               r"stop going easy|challenge me|play properly|don'?t hold back|"
               r"i('| a)?m an expert|too easy)\b"),
}


# Difficulty the person asked for, as a blunder rate.
LEVELS: dict[str, float] = {
    "beginner": 0.55,
    "easy": 0.35,
    "normal": 0.15,
    "hard": 0.0,
}


def fallback(text: str, in_game: bool = False) -> Understanding:
    """Best-effort understanding without a model.

    Used only when the language model cannot be reached. Deliberately
    conservative: patterns alone cannot tell "I take bottom left" from "take
    the red one", so anything unclear becomes chat rather than an action.
    """
    from .understand import Understanding

    if (name := parse_intent(text)) is not None:
        return Understanding(name, confidence=0.7)
    if in_game and (cell := parse_cell(text)) is not None:
        return Understanding("move", cell=cell, confidence=0.7)
    return Understanding()


def parse_intent(text: str) -> str | None:
    """Recognise a command. Commands beat move parsing, so "restart" is never
    read as a square."""
    t = normalise(text)
    for name, pattern in INTENTS.items():
        if re.search(pattern, t):
            return name
    return None
