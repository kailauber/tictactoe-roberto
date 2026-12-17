"""Roberto stays connected to the game (lab 2026-12-09, 11:25-11:43): a spoken
reset while halted, "tidy up" after the tidy-up was given up, New Game while
tidying, and the model promising arm actions it cannot carry out."""

from __future__ import annotations

import pytest
from game import actions, chat, phrases, roberto_game


def _said(acts: list) -> list[str]:
    return [a.text for a in acts if isinstance(a, actions.Say) and a.who == "roberto"]


def _fault_game() -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g._fault_from, g.arm = "fault", "robot", "halted"
    return g


@pytest.mark.parametrize(
    "text", ["reset arm", "mmhhh, reset arm", "you can continue now", "go on", "resume", "please reset the arm", "continue"]
)
def test_a_spoken_reset_while_halted_is_reset_arm(text: str) -> None:
    """Lab 2026-12-11: the voice resets a halted arm like Shift+R."""
    g = _fault_game()
    acts = g.on_voice(text, 1.0)
    assert any(isinstance(a, actions.Retreat) for a in acts) and not any(isinstance(a, actions.Chat) for a in acts)
    assert g.busy == "retreat" and _said(acts) == [phrases.VOICE_RESET_LINE.format(n="")]
    g.on_arm_done(actions.ArmResult("retreat", True), 5.0)
    assert g.phase != "fault"


def test_reset_by_voice_outside_a_fault_does_nothing() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    acts = g.on_voice("reset", 1.0)
    assert not any(isinstance(a, actions.Retreat) for a in acts) and _said(acts) == []
    assert any(isinstance(a, actions.Log) and "ignored" in a.text for a in acts)


def _after_game(board: list[str]) -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares, g.free_squares = [False, False, True, True, True], [0, 1]
    g.board, g.phase, g.winner = list(board), "over", None
    g.observed = g.seen = list(board)
    return g


@pytest.mark.parametrize("text", ["tidy up the board", "you clean your cubes", "put your cubes away", "clean up", "tidy up"])
def test_tidy_up_said_after_the_tidy_up_was_given_up_tidies_again(text: str) -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g._give_up_tidying(1.0)
    assert g.phase == "idle"
    acts = g.on_voice(text, 2.0)
    assert [a.cell for a in acts if isinstance(a, actions.ClearCube)] == [0] and g.phase == "clearing"
    assert not any(isinstance(a, actions.Chat) for a in acts)  # never the model


def test_tidy_up_mid_game_or_with_nothing_to_tidy_says_why() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    assert _said(g.on_voice("tidy up", 1.0)) == [phrases.TIDY_PLAYING_LINE.format(n="")]
    g2 = _after_game(["", "X", "", "", "", "", "", "X", ""])
    assert _said(g2.on_voice("clean your cubes", 1.0)) == [phrases.TIDY_NOTHING_LINE.format(n="")]


def test_new_game_while_tidying_goes_on_tidying() -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g.new_game(1.0)
    assert g.phase == "clearing"
    g.on_arm_done(actions.ArmResult("clear", True, cell=0, square=0), 20.0)
    acts = g.new_game(21.0)  # New Game between two clears
    assert g.phase == "clearing" and _said(acts) == [phrases.TIDY_BUSY_LINE]
    assert not any("given up" in getattr(a, "text", "") for a in acts)


def test_new_game_in_a_tidy_up_fault_still_gives_it_up() -> None:
    """The operator's way out of a tidy-up stuck in a fault stays."""
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g.new_game(1.0)
    g.on_arm_done(actions.ArmResult("clear", False, "did not arrive", cell=0, square=0), 20.0)
    assert g.phase == "fault"
    acts = g.new_game(21.0)
    assert any(isinstance(a, actions.Log) and "given up" in a.text for a in acts) and g.phase == "idle"


@pytest.mark.parametrize(
    "reply",
    [
        "I'll make sure to clean my black cubes, sir, before we start a new game.",
        "I'll reset my position and be ready for your next move, sir.",
        "I'm going to tidy up now.",
        "I'll put my cubes away.",
    ],
)
def test_the_model_cannot_promise_an_arm_action(reply: str) -> None:
    assert not chat.chat_reply_ok(reply)


@pytest.mark.parametrize("reply", ["I am clearly better.", "I'm ready when you are.", "I'll give you a hint.", "Clean play, sir!"])
def test_ordinary_replies_still_pass(reply: str) -> None:
    assert chat.chat_reply_ok(reply)


@pytest.mark.parametrize("text", ["let me clean up my red cubes", "I'll tidy up later", "the board is clear", "clear"])
def test_talk_about_tidying_is_not_a_tidy_command(text: str) -> None:
    assert not phrases.VOICE_TIDY.search(text)


def test_tidy_up_asked_in_a_tidy_up_fault_points_at_reset_arm() -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g.new_game(1.0)
    g.on_arm_done(actions.ArmResult("clear", False, "did not arrive", cell=0, square=0), 20.0)
    acts = g.on_voice("tidy up the board", 21.0)
    assert _said(acts) == [phrases.RESET_BY_HAND_LINE.format(n="")] and not any(isinstance(a, actions.ClearCube) for a in acts)


@pytest.mark.parametrize("text", ["let me tidy up the board", "should I clean the board", "please clear the board", "I'll put the black cubes away"])
def test_the_player_tidying_never_starts_the_arm(text: str) -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g._give_up_tidying(1.0)
    assert not any(isinstance(a, actions.ClearCube) for a in g.on_voice(text, 2.0))


def test_new_game_twice_while_tidying_skips_the_tidy_up() -> None:
    """The way out of a clear held for good (a hand that stays)."""
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g.new_game(1.0)
    g.on_arm_done(actions.ArmResult("clear", True, cell=0, square=0), 20.0)
    g.new_game(21.0)
    assert g.phase == "clearing"
    acts = g.new_game(30.0)
    assert g.phase == "idle" and any(isinstance(a, actions.Log) and "given up" in a.text for a in acts)


def test_a_late_second_new_game_still_goes_on_tidying() -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g.new_game(1.0)
    g.on_arm_done(actions.ArmResult("clear", True, cell=0, square=0), 20.0)
    g.new_game(21.0)
    g.new_game(21.0 + phrases.NEW_GAME_SKIP_S + 1)
    assert g.phase == "clearing"


@pytest.mark.parametrize("reply", ["I'm so glad you cleared it.", "I am happy you removed the cube.", "I'm sure it cleared up."])
def test_praise_for_the_player_is_not_an_arm_promise(reply: str) -> None:
    assert chat.chat_reply_ok(reply)


@pytest.mark.parametrize("reply", ["Could you put one on the top left, sir?", "Did you put it in the centre?"])
def test_a_question_to_the_player_is_not_a_claim(reply: str) -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    g.board = g.observed = g.seen = [""] * 9
    assert g.ungrounded(reply, actions.Chat("x", "c")) == ""


def test_tidy_up_said_in_any_fault_points_at_reset_arm() -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g.phase, g._fault_from = "fault", "robot"
    acts = g.on_voice("tidy up the board", 1.0)
    assert _said(acts) == [phrases.RESET_BY_HAND_LINE.format(n="")] and not any(isinstance(a, actions.ClearCube) for a in acts)


def test_asking_roberto_politely_still_tidies() -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g._give_up_tidying(1.0)
    assert [a.cell for a in g.on_voice("could I ask you to tidy up the board", 2.0) if isinstance(a, actions.ClearCube)] == [0]


def test_a_typographic_apostrophe_cannot_hide_a_promise() -> None:
    assert not chat.chat_reply_ok("I’ll reset my position, sir.")


@pytest.mark.parametrize("text", ["I can't go on, bye", "goodbye, continue another day"])
def test_bye_in_a_fault_is_still_a_bye(text: str) -> None:
    acts = _fault_game().on_voice(text, 1.0)
    assert phrases.RESET_BY_HAND_LINE.format(n="") not in _said(acts)


def test_tidy_up_while_the_arm_moves_says_wait() -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g._give_up_tidying(1.0)
    g.busy = actions.ClearCube(0, 0)
    assert _said(g.on_voice("tidy up the board", 2.0)) == [phrases.TIDY_ARM_BUSY_LINE.format(n="")]


@pytest.mark.parametrize(
    "text",
    ["I'm going to clean the board", "let me just quickly tidy up the board", "don't tidy the board",
     "you don't need to clean up your cubes", "no need to put your cubes away"],
)  # fmt: skip
def test_no_or_my_own_tidying_never_starts_the_arm(text: str) -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g._give_up_tidying(1.0)
    assert not any(isinstance(a, actions.ClearCube) for a in g.on_voice(text, 2.0))


def test_tidy_up_without_the_arm_asks_the_person() -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g._give_up_tidying(1.0)
    g.hand_placed = True
    acts = g.on_voice("tidy up the board", 2.0)
    assert _said(acts) == [phrases.TIDY_NO_ARM_LINE.format(n="")] and g.phase == "idle"


@pytest.mark.parametrize("reply", ["I'm happy to restart whenever you say new game.", "I am not going to remove anything."])
def test_a_reply_that_promises_nothing_passes(reply: str) -> None:
    assert chat.chat_reply_ok(reply)


@pytest.mark.parametrize("text", ["tidy up the board? no, not yet", "clean up your cubes later"])
def test_a_no_after_the_ask_never_starts_the_arm(text: str) -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g._give_up_tidying(1.0)
    assert not any(isinstance(a, actions.ClearCube) for a in g.on_voice(text, 2.0))


def test_new_game_during_a_palm_hold_while_tidying_gives_it_up() -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g.new_game(1.0)
    g.on_arm_done(actions.ArmResult("clear", True, cell=0, square=0), 20.0)
    g.palm_hold = True
    g.new_game(21.0)
    assert g.phase == "idle"


def test_the_model_cannot_say_it_is_putting_cubes_away() -> None:
    assert not chat.chat_reply_ok("I'm putting my cubes away now.")
    assert not chat.chat_reply_ok("I'm moving my cubes back, sir.")


def test_a_halted_tidy_up_is_not_promised_and_go_on_is_answered() -> None:
    g = _after_game(["O", "X", "", "", "O", "", "", "X", "X"])
    g.new_game(1.0)
    g.on_arm_done(actions.ArmResult("clear", True, cell=0, square=0), 20.0)
    g.arm = "halted"
    assert _said(g.on_voice("tidy up the board", 21.0)) == [phrases.RESET_BY_HAND_LINE.format(n="")]
    acts = g.on_voice("go on", 90.0)
    assert any(isinstance(a, actions.Retreat) for a in acts) and _said(acts) == [phrases.VOICE_RESET_LINE.format(n="")]


def test_a_bare_tidy_up_inside_a_sentence_is_not_a_command() -> None:
    assert not phrases.VOICE_TIDY.search("clean up after yourself next time")
    assert phrases.VOICE_TIDY.search("roberto, tidy up please")
