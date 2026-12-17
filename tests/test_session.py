"""Session rules: turn order, legality, results and feedback.

These are the tests that matter most. A wrong word is embarrassing; a duplicate
token on a square is a broken game.
"""

from __future__ import annotations

import random

import pytest

from core import game
from core.session import Reject, Session, State


@pytest.fixture
def s() -> Session:
    return Session(rng=random.Random(0))


def test_starts_empty_with_human_first(s: Session) -> None:
    out = s.start()
    assert out.ok
    assert out.board == [""] * 9
    assert s.state is State.HUMAN_TURN
    assert "You are X" in out.speech


def test_robot_can_start(s: Session) -> None:
    s.start(human_first=False)
    assert s.state is State.ROBOT_TURN


def test_human_move_places_mark_and_passes_turn(s: Session) -> None:
    s.start()
    out = s.human_move(4)
    assert out.ok
    assert out.board[4] == "X"
    assert s.state is State.ROBOT_TURN


def test_cannot_play_an_occupied_square(s: Session) -> None:
    s.start()
    s.human_move(4)
    s.robot_move()
    out = s.human_move(4)
    assert not out.ok
    assert out.reject is Reject.OCCUPIED
    assert "taken" in out.speech.lower()
    assert s.board[4] == "X", "board must be unchanged by a rejected move"


def test_cannot_overwrite_the_robots_square(s: Session) -> None:
    s.start()
    s.human_move(0)
    robot = s.robot_move()
    out = s.human_move(robot.cell)
    assert not out.ok
    assert out.reject is Reject.OCCUPIED
    assert s.board[robot.cell] == "O"


def test_cannot_move_out_of_turn(s: Session) -> None:
    s.start()
    s.human_move(0)
    out = s.human_move(1)
    assert not out.ok
    assert out.reject is Reject.NOT_YOUR_TURN
    assert s.board[1] == ""


def test_robot_cannot_move_out_of_turn(s: Session) -> None:
    s.start()
    out = s.robot_move()
    assert not out.ok
    assert out.reject is Reject.NOT_YOUR_TURN


def test_rejects_moves_before_the_game_starts(s: Session) -> None:
    out = s.human_move(4)
    assert not out.ok
    assert out.reject is Reject.NOT_STARTED


@pytest.mark.parametrize("cell", [-1, 9, 100, None])
def test_rejects_nonsense_squares(s: Session, cell: int | None) -> None:
    s.start()
    out = s.human_move(cell)
    assert not out.ok
    assert out.reject is Reject.OUT_OF_RANGE
    assert s.board == [""] * 9


def test_rejection_never_changes_the_board(s: Session) -> None:
    s.start()
    s.human_move(4)
    s.robot_move()
    before = list(s.board)
    for bad in (4, -1, 9, None):
        s.human_move(bad)
    assert s.board == before


def test_human_win_is_detected_and_announced() -> None:
    s = Session(rng=random.Random(0))
    s.start()
    s.board = ["X", "X", "", "O", "O", "", "", "", ""]
    s.state = State.HUMAN_TURN
    out = s.human_move(2)
    assert out.event == "game_over"
    assert out.winner == "X"
    assert "you win" in out.speech.lower()
    assert s.state is State.OVER


def test_draw_is_detected() -> None:
    s = Session(rng=random.Random(0))
    s.start()
    s.board = ["X", "O", "X", "X", "O", "O", "O", "X", ""]
    s.state = State.HUMAN_TURN
    out = s.human_move(8)
    assert out.event == "game_over"
    assert out.winner is None
    assert "draw" in out.speech.lower()


def test_no_moves_accepted_after_game_over() -> None:
    s = Session(rng=random.Random(0))
    s.start()
    s.board = ["X", "X", "", "O", "O", "", "", "", ""]
    s.state = State.HUMAN_TURN
    s.human_move(2)
    out = s.human_move(5)
    assert not out.ok
    assert out.reject is Reject.GAME_OVER


def test_perfect_robot_never_loses() -> None:
    """The strongest correctness check available: play every legal human line
    against a non-blundering robot and assert it never loses."""

    def play(board: list[str], turn: str) -> None:
        if game.is_over(board):
            assert game.winner(board) != "X", f"robot lost: {board}"
            return
        if turn == "X":
            for m in game.legal_moves(board):
                play(game.apply_move(board, m, "X"), "O")
        else:
            move = game.best_move(board, "O")
            assert move is not None
            play(game.apply_move(board, move, "O"), "X")

    play(game.empty_board(), "X")


def test_robot_takes_an_immediate_win(s: Session) -> None:
    s.start(human_first=False)
    s.board = ["O", "O", "", "X", "X", "", "", "", ""]
    out = s.robot_move()
    assert out.cell == 2
    assert out.winner == "O"


def test_robot_blocks_a_human_win(s: Session) -> None:
    s.start(human_first=False)
    s.board = ["X", "X", "", "O", "", "", "", "", ""]
    out = s.robot_move()
    assert out.cell == 2, "must block"


def test_blunder_never_throws_away_a_win() -> None:
    s = Session(blunder_rate=1.0, rng=random.Random(1))
    s.start(human_first=False)
    s.board = ["O", "O", "", "X", "X", "", "", "", ""]
    out = s.robot_move()
    assert out.cell == 2, "a winning move must never be blundered"


def test_explanation_is_truthful_about_blocking(s: Session) -> None:
    s.start(human_first=False)
    s.board = ["X", "X", "", "O", "", "", "", "", ""]
    s.robot_move()
    assert "would have won" in s.explain()


def test_explanation_mentions_completing_a_line(s: Session) -> None:
    s.start(human_first=False)
    s.board = ["O", "O", "", "X", "X", "", "", "", ""]
    s.robot_move()
    assert "completed my line" in s.explain()


def test_describe_board_mentions_only_occupied_squares(s: Session) -> None:
    s.start()
    assert s.describe_board() == "The board is empty."
    s.human_move(4)
    text = s.describe_board()
    assert "centre" in text
    assert "top left" not in text


def test_status_reports_turn_and_legal_moves(s: Session) -> None:
    s.start()
    st = s.status()
    assert st["turn"] == "human"
    assert len(st["legal"]) == 9
    s.human_move(0)
    assert s.status()["turn"] == "robot"
    assert 0 not in s.status()["legal"]


def test_new_game_clears_the_board(s: Session) -> None:
    s.start()
    s.human_move(0)
    s.robot_move()
    out = s.start()
    assert out.board == [""] * 9
    assert s.history == []


def test_marks_must_differ() -> None:
    with pytest.raises(ValueError):
        Session(human="X", robot="X")


def test_full_game_is_always_consistent() -> None:
    """Random legal play, repeatedly: no square is ever written twice and the
    move count always matches the number of occupied cells."""
    rng = random.Random(7)
    for _ in range(60):
        s = Session(blunder_rate=0.3, rng=rng)
        s.start(human_first=rng.random() < 0.5)
        while s.state not in (State.OVER,):
            if s.state is State.HUMAN_TURN:
                legal = game.legal_moves(s.board)
                out = s.human_move(rng.choice(legal))
            else:
                out = s.robot_move()
            assert out.ok
        occupied = sum(1 for c in s.board if c)
        assert occupied == len(s.history)
        marks = [m for m, _ in s.history]
        assert abs(marks.count("X") - marks.count("O")) <= 1
