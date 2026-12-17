import random

import pytest

from core import game as g


def b(s):
    """'X.O......' -> board list"""
    return [c if c in "XO" else g.EMPTY for c in s]


def test_winner_rows_cols_diags():
    assert g.winner(b("XXX......")) == "X"
    assert g.winner(b("...OOO...")) == "O"
    assert g.winner(b("X..X..X..")) == "X"
    assert g.winner(b("X...X...X")) == "X"
    assert g.winner(b("..X.X.X..")) == "X"
    assert g.winner(b("XOXOXOOXO")) is None


def test_draw_and_over():
    full_draw = b("XXOOOXXOX")
    assert g.winner(full_draw) is None
    assert g.is_draw(full_draw)
    assert g.is_over(full_draw)
    assert not g.is_over(b("X........"))


def test_takes_immediate_win():
    # X at 0,1 -> must play 2
    assert g.best_move(b("XX.OO...."), "X") == 2


def test_blocks_opponent_win():
    # O threatens 0,1 -> X must block at 2
    assert g.best_move(b("OO.X....."), "X") == 2


def test_never_loses_from_empty_board():
    """Perfect play against perfect play is always a draw."""
    board = g.empty_board()
    mark = "X"
    while not g.is_over(board):
        m = g.best_move(board, mark)
        board = g.apply_move(board, m, mark)
        mark = g.other(mark)
    assert g.winner(board) is None


def test_random_opponent_never_beats_minimax():
    rng = random.Random(1234)
    for _ in range(80):
        board = g.empty_board()
        robot, human = "O", "X"
        mark = human
        while not g.is_over(board):
            if mark == robot:
                cell = g.best_move(board, robot)
            else:
                cell = rng.choice(g.legal_moves(board))
            board = g.apply_move(board, cell, mark)
            mark = g.other(mark)
        assert g.winner(board) != human, g.describe(board)


def test_blunder_rate_zero_is_optimal():
    board = b("XX.OO....")
    for _ in range(20):
        cell, blundered = g.choose_move(board, "X", blunder_rate=0.0)
        assert cell == 2 and not blundered


def test_blunder_never_throws_away_an_immediate_win():
    """Blundering a win looks broken, not human. Must never happen."""
    board = b("XX.OO....")  # X can win at 2 right now
    rng = random.Random(0)
    for _ in range(200):
        cell, _ = g.choose_move(board, "X", blunder_rate=1.0, rng=rng)
        assert cell == 2


def test_blunder_actually_blunders_when_not_winning():
    """With blunder_rate=1.0 the chosen move must be strictly sub-optimal.

    (Asserting on *variety* would be wrong: on many boards only one move scores
    below the best, so always returning that one is correct behaviour.)
    """
    # XO....... : best moves score 5, several others score 0 -> real spread,
    # and no immediate win, so the anti-throw-away guard does not apply.
    board = b("XO.......")
    rng = random.Random(7)
    scored = dict(g.score_moves(board, "X"))
    best = max(scored.values())
    assert any(v < best for v in scored.values()), "test board has no worse move"
    for _ in range(50):
        cell, blundered = g.choose_move(board, "X", blunder_rate=1.0, rng=rng)
        assert blundered
        assert scored[cell] < best, f"cell {cell} scores {scored[cell]}, best is {best}"


def test_apply_move_rejects_illegal():
    board = b("X........")
    with pytest.raises(ValueError):
        g.apply_move(board, 0, "O")
    with pytest.raises(ValueError):
        g.apply_move(board, 9, "O")


def test_diff_detects_human_move():
    before = g.empty_board()
    after = g.apply_move(before, 4, "X")
    assert g.diff(before, after) == [(4, "X")]


def test_winning_line():
    assert g.winning_line(b("XXX......")) == (0, 1, 2)
    assert g.winning_line(b("X........")) is None


# ------------------------------------------------- easy / normal / hard


def _moves(level: str, board, n: int = 200, seed: int = 1) -> list[int]:
    rng = random.Random(seed)
    return [g.choose_by_difficulty(board, "O", level, rng)[0] for _ in range(n)]


def test_difficulty_names_and_old_aliases():
    assert [g.difficulty(x) for x in ("easy", "normal", "hard")] == ["easy", "normal", "hard"]
    assert g.difficulty("perfect") == "hard" and g.difficulty("playable") == "normal"
    with pytest.raises(ValueError, match="unknown difficulty"):
        g.difficulty("insane")


# O to move, no win or block open, six empty cells (fast minimax); the corners
# 2 and 6 lose for O, the edges hold the draw.
MID = ["X", "", "", "", "O", "", "", "", "X"]


def test_hard_is_always_minimax():
    best = g.best_move(MID, "O")
    assert set(_moves("hard", MID, 50)) == {best}
    assert set(_moves("hard", ["X", "", "", "", "", "", "", "", ""], 5)) == {
        g.best_move(["X", "", "", "", "", "", "", "", ""], "O")
    }


def _not_best_share(level: str) -> float:
    best = g.best_move(MID, "O")
    return sum(m != best for m in _moves(level, MID, 2000)) / 2000


def test_normal_is_random_half_the_time():
    # half random over 6 legal cells: about 0.5 * 5/6 of the moves are not the best
    assert 0.37 < _not_best_share("normal") < 0.46
    assert all(MID[m] == "" for m in _moves("normal", MID, 200))


def test_easy_is_random_four_times_in_five():
    assert 0.62 < _not_best_share("easy") < 0.71


def test_easy_and_normal_can_miss_a_win():
    win = ["O", "O", "", "X", "X", "", "", "", ""]
    for level in ("easy", "normal"):
        assert any(m != 2 for m in _moves(level, win))


def test_every_difficulty_handles_a_full_board():
    full = ["X", "O", "X", "X", "O", "O", "O", "X", "X"]
    for level in g.DIFFICULTIES:
        assert g.choose_by_difficulty(full, "O", level, random.Random(0)) == (None, False)


# ------------------------------------------------------------------ hints


def test_winning_cells():
    assert g.winning_cells(["X", "X", "", "", "", "", "", "", ""], "X") == [2]
    assert g.winning_cells(["X", "X", "", "", "", "", "", "", ""], "O") == []


@pytest.mark.parametrize(
    ("board", "cell", "why"),
    [
        ([""] * 9, 4, "centre"),
        (["X", "X", "", "O", "O", "", "", "", ""], 2, "win"),  # win beats block
        (["O", "O", "", "X", "", "", "", "", ""], 2, "block"),
        (["", "", "", "", "X", "", "", "", "O"], 0, "corner"),
    ],
)
def test_hint(board, cell, why):
    assert g.hint(board, "X") == (cell, why)


def test_no_hint_on_a_finished_board():
    assert g.hint(["X", "X", "X", "O", "O", "", "", "", ""], "O") == (None, "")
    assert g.hint(["X", "O", "X", "X", "O", "O", "O", "X", "X"], "X") == (None, "")


def test_a_hint_is_always_among_the_best_moves():
    board = ["X", "", "", "", "O", "", "", "", ""]
    cell, _ = g.hint(board, "X")
    scored = dict(g.score_moves(board, "X"))
    assert scored[cell] == max(scored.values())
