"""Fixes from the last live run of 2026-12-09: whisper saying its prompt back
on noise, a line claim on an empty board, the same words heard twice, the
thumbs up under a stronger fist, and start refusals that named a flag that
now refuses."""

from __future__ import annotations

from pathlib import Path

import pytest
from game import actions, board_start, phrases, roberto_game
from runner_fakes import _pose

from mac import person as PR  # noqa: N812
from mac import stt

# whisper's prompt


@pytest.mark.parametrize(
    "text",
    [
        "Top left, top middle, top right.",
        "Top left, top middle, top middle, top right.",
        "Roberto. Tic-tac-toe. Cubes, board, squares.",
        "Thanks for watching.",
        "Tic-tac-toe. Cubes, board.",
        "Cubes, board.",
    ],
)
def test_whisper_saying_a_prompt_back_is_not_heard(text: str) -> None:
    assert stt.judge(text, -0.2) in ("prompt echo", "filtered")


@pytest.mark.parametrize(
    "text",
    ["Top left.", "the centre", "top left and bottom right", "new game", "I'll take the top right corner",
     "let's play tic-tac-toe", "Roberto, let's play tic-tac-toe.", "play tic tac toe", "tic tac toe new game",
     "bottom left, bottom right", "Roberto, Roberto", "Roberto, tic-tac-toe!", "top right, top right, top right", "top left, centre, bottom right", "I'm sorry.",
     "Thank you very much."],
)
def test_real_moves_and_commands_still_pass(text: str) -> None:
    assert stt.judge(text, -0.2) == ""


def test_the_prompt_lists_no_cells() -> None:
    assert not phrases.cells_mentioned(stt.PROMPT)


# line claims


def _game(board: list[str]) -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "human", board
    return g


def test_three_in_a_row_at_the_top_on_an_empty_board_is_not_said() -> None:
    ask = actions.Chat("x", "c")
    line = "Sir, you've marked three cells in a row at the top."
    assert "the top" in _game([""] * 9).ungrounded(line, ask)
    assert _game(["X", "X", "X", "", "O", "O", "", "", ""]).ungrounded(line, ask) == ""
    assert "has fewer" in _game(["X", "X", "", "", "O", "", "", "", ""]).ungrounded(line, ask)  # two, not three


def test_two_on_a_line_and_a_diagonal_are_checked() -> None:
    ask = actions.Chat("x", "c")
    g = _game(["X", "", "", "", "X", "", "", "", "O"])
    assert g.ungrounded("You have two on the diagonal.", ask) == ""
    assert "left column" in g.ungrounded("You have two in the left column.", ask)
    assert "has fewer" in g.ungrounded("I have two in the bottom row.", ask)


def test_a_cell_named_top_left_is_no_line_claim() -> None:
    g = _game(["X", "", "", "", "O", "", "", "", ""])
    assert g.ungrounded("You have the top left.", actions.Chat("x", "c")) == ""


# the same words twice


def test_the_same_words_twice_at_once_are_heard_once() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    first = g.on_voice("what's the score", 10.0)
    again = g.on_voice("what's the score", 11.0)
    assert any(isinstance(a, actions.Say) and a.text == "what's the score" for a in first)
    assert [a for a in again if not isinstance(a, actions.Log)] == []
    later = g.on_voice("what's the score", 13.5)
    assert any(isinstance(a, actions.Say) and a.text == "what's the score" for a in later)


def test_a_stop_word_is_never_dropped_as_a_repeat() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.on_voice("stop", 10.0)
    assert any(isinstance(a, actions.Say) and a.text == "stop" for a in g.on_voice("stop", 10.5))


# thumbs


def _hand(thumb_dy: float, fingers_out: bool = False) -> list[tuple[float, float, float]]:
    """21 landmarks of a fist at (0.5, 0.5), hand size 0.1, the thumb tip
    thumb_dy from its base (negative: up)."""
    pts = [(0.5, 0.5, 0.0)] * 21
    pts[9] = (0.5, 0.4, 0.0)  # middle knuckle: hand size 0.1
    for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18)):
        pts[pip] = (0.52, 0.42, 0.0)
        pts[tip] = (0.52, 0.36, 0.0) if fingers_out else (0.51, 0.47, 0.0)
    pts[2] = (0.45, 0.45, 0.0)
    pts[4] = (0.46, 0.45 + thumb_dy, 0.0)
    return pts


def test_a_thumb_the_hand_shows_wins_over_a_fist() -> None:
    scores = {"Closed_Fist": 0.55, "Thumb_Up": 0.3, "None": 0.1}
    assert PR.thumb_shape(_hand(-0.08)) == "thumbs_up"
    assert PR.choose_gesture(scores, _hand(-0.08)) == "thumbs_up"
    assert PR.choose_gesture(scores) == "closed_fist"  # without landmarks as before
    assert PR.choose_gesture(scores, _hand(-0.08, fingers_out=True)) == "closed_fist"  # fingers out: no thumb sign
    assert PR.choose_gesture({"Closed_Fist": 0.55, "Thumb_Up": 0.2}, _hand(-0.08)) == "closed_fist"  # under .25


def test_a_thumbs_down_shape_beats_a_fist_too() -> None:
    """Sim 2026-12-09 (laptop camera): thumbs down read as a fist got a nod."""
    assert PR.thumb_shape(_hand(0.08)) == "thumbs_down"
    assert PR.choose_gesture({"Closed_Fist": 0.55, "Thumb_Down": 0.3}, _hand(0.08)) == "thumbs_down"
    assert PR.choose_gesture({"Closed_Fist": 0.55, "Thumb_Down": 0.2}, _hand(0.08)) == "closed_fist"
    assert PR.thumb_shape(_hand(0.02)) is None  # the thumb barely out
    # Shape down, but the classifier's thumb up is stronger: no thumbs down.
    assert PR.choose_gesture({"Closed_Fist": 0.6, "Thumb_Up": 0.4, "Thumb_Down": 0.26}, _hand(0.08)) == "closed_fist"


def test_the_thumb_out_boundary() -> None:
    # hand size 0.1 of the height (48 px at 480): up from 0.35 (0.035), down from 0.5 (0.05)
    assert PR.thumb_shape(_hand(-0.03)) is None
    assert PR.thumb_shape(_hand(-0.04)) == "thumbs_up"
    assert PR.thumb_shape(_hand(0.04)) is None  # a fist's thumb knuckle a little low: no thumbs down
    assert PR.thumb_shape(_hand(0.06)) == "thumbs_down"


def test_a_thumbs_down_low_at_the_table_never_counts() -> None:
    face, size = (300, 100, 60, 60), (640, 480)
    assert not PR.hand_raised([(0.5, 0.85, 0.0)], "thumbs_down", face, size)  # reaching for the board


def test_a_fist_is_answered_without_a_nod() -> None:
    assert phrases.REACTIONS["closed_fist"][2] == ""
    assert phrases.REACTIONS["thumbs_up"][2] == "nod" and phrases.REACTIONS["thumbs_down"][2] == "sad"


# start refusals


def test_a_slid_sheet_refusal_names_board_where_seen_not_plain_board_at_lab(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose())
    with pytest.raises(SystemExit) as e:
        board_start.board_start(_pose(0.016), path, follow=True, at_lab=False)
    why = str(e.value)
    assert "the sheet slid" in why and "--board-where-seen" in why and "--board-checked" in why
    assert "if the camera itself was moved" not in why


def test_lab_start_turns_a_start_refusal_into_a_fix(capsys: pytest.CaptureFixture[str]) -> None:
    import lab_start as LS  # noqa: N812

    saved = {"lab_pose": _pose(), "last_pose": _pose(), "board": "v2"}
    lines = LS.seen_lines(saved, _pose(0.016))
    rep = LS.Report()
    LS.report_seen(rep, lines)
    assert any("the plain start would refuse: the board is 16 mm" in b for b in rep.bad)
    ok = LS.Report()
    LS.report_seen(ok, LS.seen_lines(saved, _pose()))
    assert not ok.bad and "back on its lab.json place" in capsys.readouterr().out


def test_a_count_far_from_the_line_is_not_the_claim() -> None:
    """"three moves in" is no three-piece claim."""
    g = _game(["X", "X", "", "", "O", "", "", "", "O"])
    assert g.ungrounded("You have the top row half covered, three moves in.", actions.Chat("x", "c")) == ""


def test_a_shaped_thumb_never_beats_another_sure_sign() -> None:
    assert PR.choose_gesture({"Victory": 0.55, "Thumb_Up": 0.3}, _hand(-0.08)) == "victory"


def test_a_one_piece_line_claim_needs_one_piece() -> None:
    """no count and no "in a row" claims one piece."""
    g = _game(["X", "", "", "", "O", "", "", "", ""])
    assert g.ungrounded("You have a cube in the top row.", actions.Chat("x", "c")) == ""
    assert "has fewer" in g.ungrounded("You have a cube in the bottom row.", actions.Chat("x", "c"))


def test_a_shaped_thumb_never_beats_the_other_thumb() -> None:
    assert PR.choose_gesture({"Thumb_Down": 0.7, "Thumb_Up": 0.26}, _hand(-0.08)) == "thumbs_down"


def test_each_line_takes_its_own_count() -> None:
    """two in one row, one in another."""
    g = _game(["X", "X", "", "", "O", "", "X", "", ""])
    line = "You have two in the top row and one in the bottom row."
    assert g.ungrounded(line, actions.Chat("x", "c")) == ""


def test_a_line_count_after_the_line_does_not_steal_the_one_before() -> None:
    g = _game(["X", "", "", "", "O", "", "X", "X", ""])
    assert g.ungrounded("You have one in the top row, two in the bottom row.", actions.Chat("x", "c")) == ""


def test_a_plan_is_no_line_claim() -> None:
    g = _game(["X", "", "", "", "O", "", "", "", ""])
    assert g.ungrounded("If you take the top middle you have two in a row at the top.", actions.Chat("x", "c")) == ""


def test_a_question_or_a_modal_aside_is_handled_as_meant() -> None:
    g = _game(["X", "", "", "", "O", "", "", "", ""])
    ask = actions.Chat("x", "c")
    assert g.ungrounded("Where should I put my cube, the bottom right?", ask) == ""
    assert "top left" in _game([""] * 9).ungrounded("You've got the top left and the centre, haven't you?", ask)
    assert "the top" in _game([""] * 9).ungrounded("You can see you have three in a row at the top.", ask)


def test_a_repeat_that_differs_in_punctuation_is_still_a_repeat() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.on_voice("What's the score?", 10.0)
    assert [a for a in g.on_voice("what's the score", 10.5) if not isinstance(a, actions.Log)] == []


def test_an_aside_before_a_comma_does_not_hide_a_false_claim() -> None:
    ask = actions.Chat("x", "c")
    assert "the top" in _game([""] * 9).ungrounded("If I may say, you have three in a row at the top.", ask)
    assert "top left" in _game(["", "", "", "", "O", "", "", "", ""]).ungrounded(
        "You should know you have the top left and the centre.", ask
    )


def test_a_plan_with_a_comma_and_a_later_lines_count() -> None:
    ask = actions.Chat("x", "c")
    assert _game([""] * 9).ungrounded("If you take the centre, you have three in a row at the top.", ask) == ""
    g = _game(["X", "", "", "", "X", "", "", "", "O"])
    assert g.ungrounded("You have the top row started and two on the diagonal.", ask) == ""


def test_his_own_move_said_is_no_claim_and_a_repeat_across_a_phase_change_is_dropped() -> None:
    g = _game(["X", "", "", "", "", "", "", "", ""])
    assert g.ungrounded("I placed one on the centre.", actions.Chat("x", "c")) == ""
    g2 = roberto_game.RobertoGame(quiet=True)
    g2.on_voice("new game", 10.0)
    assert [a for a in g2.on_voice("new game", 10.3) if not isinstance(a, actions.Log)] == []


def test_a_plan_naming_an_empty_cell_and_a_tag_question_claim() -> None:
    ask = actions.Chat("x", "c")
    assert _game(["X", "", "", "", "O", "", "", "", ""]).ungrounded(
        "If you put a cube on the top right you block me.", ask
    ) == ""
    assert "the top" in _game([""] * 9).ungrounded("You have three in a row at the top, don't you?", ask)


def test_an_aside_question_or_an_if_before_a_comma_still_checks_the_claim() -> None:
    ask = actions.Chat("x", "c")
    empty = _game([""] * 9)
    assert "top left" in empty.ungrounded("Did you notice you have the top left and the centre?", ask)
    assert "top left" in empty.ungrounded("If you want, you have the top left and can play the centre.", ask)


def test_a_none_claim_and_an_aside_if_clause() -> None:
    ask = actions.Chat("x", "c")
    empty = _game([""] * 9)
    assert empty.ungrounded("You have nothing on the top row yet.", ask) == ""
    assert "the top" in empty.ungrounded("If you want to get better, you have three in a row at the top.", ask)


def test_a_no_before_the_claim_and_a_go_plan() -> None:
    ask = actions.Chat("x", "c")
    empty = _game([""] * 9)
    assert "the top" in empty.ungrounded("No, you have three in a row at the top.", ask)
    assert empty.ungrounded("If you go to the top middle you have two in a row at the top.", ask) == ""
