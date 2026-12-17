"""Lab 2026-12-11: spoken halt lines say what to say, not which key to
press; a smile is answered for what is on the board; light small talk once a
game while the person thinks."""

from __future__ import annotations

from game import actions, phrases, roberto_game

from core.speech_filter import VOICE_RESET

SPOKEN = (
    phrases.PALM_HALT_LINE, phrases.HALTED_LINE, phrases.FAILED_LINE, phrases.PROTECTIVE_LINE, phrases.STOP_HALT_LINE,
    phrases.AWAY_HALT_LINE, phrases.BOARD_MOVED_HALT_LINE, phrases.RESET_BY_HAND_LINE,
)  # fmt: skip


def test_halt_lines_ask_for_continue_and_name_no_button() -> None:
    for line in SPOKEN:
        assert "continue" in line, line
        assert "Reset arm" not in line and "Shift" not in line and "press" not in line.lower(), line
        assert VOICE_RESET.match("continue")  # the word they ask for resets the arm


def test_a_smile_is_answered_for_what_is_on_the_board() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    g.board = ["X", "X", "", "", "O", "", "", "", ""]
    extra, lines = g.smile_context()
    assert "winning move" in extra and lines == phrases.SMILE_PLAN_LINES
    g.board = ["O", "O", "", "X", "", "", "X", "", ""]
    assert g.smile_context()[1] == phrases.SMILE_UNDER_PRESSURE_LINES
    g.board = ["X", "", "", "", "O", "", "", "", ""]
    assert g.smile_context()[1] == phrases.SMILE_FUN_LINES


def test_the_smile_reaction_tells_the_model_why() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "human", ["X", "X", "", "", "O", "", "", "", ""]
    acts = g._mood_reaction("happiness", 100.0)
    chat = next(a for a in acts if isinstance(a, actions.Chat))
    assert chat.text.startswith("(The person is smiling. They have two in a row")
    assert chat.fallback in phrases.SMILE_PLAN_LINES


def _thinking(g: roberto_game.RobertoGame, now: float) -> list:
    return [a.text for a in g._nudge(now) or [] if isinstance(a, actions.Say)]


def test_small_talk_once_a_game_before_the_nudge_and_never_twice_in_a_row() -> None:
    g = roberto_game.RobertoGame(quiet=True, small_talk_after_s=phrases.SMALL_TALK_AFTER_S)
    g.phase, g.board, g.games_started = "human", ["X", "", "", "", "O", "", "", "", ""], 1
    assert _thinking(g, 0.0) == []  # the turn starts
    assert _thinking(g, phrases.SMALL_TALK_AFTER_S - 0.1) == []
    first = _thinking(g, phrases.SMALL_TALK_AFTER_S + 0.1)
    assert len(first) == 1 and first[0] in phrases.SMALL_TALK_LINES
    assert _thinking(g, phrases.SMALL_TALK_AFTER_S + 5.0) == []  # once a game
    g.games_started = 2
    g.board = ["X", "O", "", "", "", "", "", "", ""]
    _thinking(g, 100.0)
    second = _thinking(g, 100.0 + phrases.SMALL_TALK_AFTER_S + 0.1)
    assert len(second) == 1 and second != first


def test_no_small_talk_on_the_first_move_or_by_default() -> None:
    g = roberto_game.RobertoGame(quiet=True, small_talk_after_s=phrases.SMALL_TALK_AFTER_S)
    g.phase, g.board, g.games_started = "human", [""] * 9, 1
    _thinking(g, 0.0)
    assert _thinking(g, phrases.SMALL_TALK_AFTER_S + 1.0) == []
    d = roberto_game.RobertoGame(quiet=True)
    assert d.small_talk_after_s == 0.0
