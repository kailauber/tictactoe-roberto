"""Tic-tac-toe rules and minimax. No ROS, no I/O — pure functions, easy to test.

The board is a 9-tuple indexed 0..8, row-major:

    0 1 2
    3 4 5
    6 7 8

Cells hold "X", "O", or "" (empty). The robot's mark is configurable.

Deliberate imperfection: `blunder_rate` makes the robot pick a non-optimal legal
move some of the time. A robot that never loses is a bad opponent and, for an
HRI module, a bad experience — losing occasionally is a feature, not a bug.
"""

from __future__ import annotations

import random
from collections.abc import Sequence

EMPTY = ""
LINES: tuple[tuple[int, int, int], ...] = (
    (0, 1, 2), (3, 4, 5), (6, 7, 8),      # rows
    (0, 3, 6), (1, 4, 7), (2, 5, 8),      # columns
    (0, 4, 8), (2, 4, 6),                 # diagonals
)

Board = list[str]


def empty_board() -> Board:
    return [EMPTY] * 9


def legal_moves(board: Sequence[str]) -> list[int]:
    return [i for i, v in enumerate(board) if v == EMPTY]


def winner(board: Sequence[str]) -> str | None:
    """Return "X"/"O" if someone has three in a row, else None."""
    for a, b, c in LINES:
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return board[a]
    return None


def winning_line(board: Sequence[str]) -> tuple[int, int, int] | None:
    for line in LINES:
        a, b, c = line
        if board[a] != EMPTY and board[a] == board[b] == board[c]:
            return line
    return None


def is_draw(board: Sequence[str]) -> bool:
    return winner(board) is None and not legal_moves(board)


def is_over(board: Sequence[str]) -> bool:
    return winner(board) is not None or not legal_moves(board)


def other(mark: str) -> str:
    return "O" if mark == "X" else "X"


def _minimax(board: Board, mark: str, me: str, depth: int) -> int:
    """Score for `me`. Prefers faster wins and slower losses via depth."""
    win = winner(board)
    if win == me:
        return 10 - depth
    if win is not None:
        return depth - 10
    moves = legal_moves(board)
    if not moves:
        return 0

    if mark == me:
        best = -100
        for m in moves:
            board[m] = mark
            best = max(best, _minimax(board, other(mark), me, depth + 1))
            board[m] = EMPTY
        return best
    best = 100
    for m in moves:
        board[m] = mark
        best = min(best, _minimax(board, other(mark), me, depth + 1))
        board[m] = EMPTY
    return best


def score_moves(board: Sequence[str], me: str) -> list[tuple[int, int]]:
    """[(cell, score)] for every legal move, best first."""
    work = list(board)
    scored = []
    for m in legal_moves(work):
        work[m] = me
        scored.append((m, _minimax(work, other(me), me, 1)))
        work[m] = EMPTY
    scored.sort(key=lambda t: -t[1])
    return scored


def best_move(board: Sequence[str], me: str) -> int | None:
    scored = score_moves(board, me)
    return scored[0][0] if scored else None


def choose_move(
    board: Sequence[str],
    me: str,
    blunder_rate: float = 0.0,
    rng: random.Random | None = None,
) -> tuple[int | None, bool]:
    """Pick a move. Returns (cell, was_blunder).

    With probability `blunder_rate` a deliberately sub-optimal legal move is
    chosen — but never when that would throw away an immediately winning move,
    because blundering an obvious win reads as broken rather than human.
    """
    chooser = rng if rng is not None else random.Random()
    scored = score_moves(board, me)
    if not scored:
        return None, False

    best_score = scored[0][1]
    if blunder_rate > 0 and chooser.random() < blunder_rate:
        worse = [m for m, s in scored if s < best_score]
        # 10 - depth == 9 means "win on this move"; never blunder that away
        if worse and best_score < 9:
            return chooser.choice(worse), True
    return scored[0][0], False


def apply_move(board: Sequence[str], cell: int, mark: str) -> Board:
    """Return a new board with `mark` placed at `cell`. Raises if illegal."""
    if not 0 <= cell < 9:
        raise ValueError(f"cell {cell} out of range")
    if board[cell] != EMPTY:
        raise ValueError(f"cell {cell} already holds {board[cell]!r}")
    out = list(board)
    out[cell] = mark
    return out


def diff(before: Sequence[str], after: Sequence[str]) -> list[tuple[int, str]]:
    """Cells that changed. Used to work out what the human just did."""
    return [(i, after[i]) for i in range(9) if before[i] != after[i]]


def describe(board: Sequence[str]) -> str:
    rows = []
    for r in range(3):
        rows.append(" ".join(board[r * 3 + c] or "." for c in range(3)))
    return "\n".join(rows)


# Three difficulty levels for the web runner. "perfect" and
# "playable" are the runner's older names for hard and normal.
DIFFICULTIES = ("easy", "normal", "hard")
LEVEL_ALIAS = {"perfect": "hard", "playable": "normal"}
DIFFICULTY_RANDOM = {"easy": 0.8, "normal": 0.5}  # share of moves that go to any legal cell


def difficulty(level: str) -> str:
    """'easy', 'normal' or 'hard' for a level name (old names included)."""
    d = LEVEL_ALIAS.get(level, level)
    if d not in DIFFICULTIES:
        raise ValueError(f"unknown difficulty {level!r}")
    return d


def choose_by_difficulty(
    board: Sequence[str], me: str, level: str, rng: random.Random
) -> tuple[int | None, bool]:
    """(cell, was_not_best).
    hard: minimax, never loses. normal and easy: DIFFICULTY_RANDOM of the moves
    go to any legal cell (a win or a block can be missed), the rest to minimax.
    """
    d = difficulty(level)
    scored = score_moves(board, me)
    if not scored:
        return None, False
    best = scored[0][0]
    if d != "hard" and rng.random() < DIFFICULTY_RANDOM[d]:
        cell = rng.choice(legal_moves(board))
        return cell, cell != best
    return best, False


CORNERS = (0, 2, 6, 8)


def winning_cells(board: Sequence[str], mark: str) -> list[int]:
    """Empty cells where `mark` completes three in a row."""
    return [m for m in legal_moves(board) if winner(apply_move(board, m, mark)) == mark]


def hint(board: Sequence[str], me: str) -> tuple[int | None, str]:
    """A move to suggest to `me` and why: "win", "block" (the other side wins
    there next), "centre", "corner" or "edge" (among the moves minimax rates
    best, centre first, then corners)."""
    if not legal_moves(board) or is_over(board):
        return None, ""
    if mine := winning_cells(board, me):
        return mine[0], "win"
    if theirs := winning_cells(board, other(me)):
        return theirs[0], "block"
    scored = score_moves(board, me)
    top = [m for m, sc in scored if sc == scored[0][1]]
    cell = 4 if 4 in top else next((c for c in CORNERS if c in top), top[0])
    return cell, "centre" if cell == 4 else "corner" if cell in CORNERS else "edge"
