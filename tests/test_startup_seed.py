"""Start-up over four of his cubes (lab 2026-12-11): they read as a hand
sweeping over the board, so no stable frame came and he never tidied them."""

from __future__ import annotations

from game import actions, phrases, roberto_game


def test_he_asks_once_then_keeps_looking_and_tidies_when_he_sees_them() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares, g.free_squares = [False] * 5, [0, 1, 2, 3, 4]
    g.wait_for_clear_board([-1], 1.0)
    first = g.tick(1.0 + phrases.STARTUP_LOOK_S)  # no stable frame yet (a sweep): asked
    assert [a.text for a in first if isinstance(a, actions.Say)] == [phrases.START_CLEAR_ANY_LINE]
    out = g.tick(10.0)
    assert not [a for a in out if isinstance(a, actions.Say)]  # once
    board = ["", "", "", "", "O", "", "O", "O", "X"]
    g.on_vision(board, True, True, 11.0)
    out = g.on_vision(board, True, True, 11.4)
    assert [a.text for a in out if isinstance(a, actions.Say)] == [phrases.CLEAR_MINE_LINE] and g.phase == "clearing"


def test_the_look_ends_when_a_game_starts() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares = [True] * 5
    g.wait_for_clear_board([-1], 1.0)
    g.tick(1.0 + phrases.STARTUP_LOOK_S)
    g.wait_ref = False
    g.on_vision([""] * 9, True, True, 5.0)
    assert g.phase == "human" and g._startup_look is None
