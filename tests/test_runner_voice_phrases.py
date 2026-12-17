"""infra/game/roberto_runner.py: Roberto talks like a person at the table, not a
voice menu, and the matchers take the natural answers his lines invite."""

from __future__ import annotations

import re

import pytest
from game import actions, chat, phrases, roberto_game, voices

MENU = re.compile(r"\bsay ['\"]", re.IGNORECASE)


def _lines(v: object) -> list[str]:
    if isinstance(v, str):
        return [v]
    if isinstance(v, dict):
        return [s for x in v.values() for s in _lines(x)]
    if isinstance(v, (tuple, list)):
        return [s for x in v for s in _lines(x)]
    return []


def test_no_canned_line_coaches_a_voice_command() -> None:
    lines = [s for module in (phrases, voices) for k, v in vars(module).items() if k.isupper() and k.endswith(("LINE", "LINES")) for s in _lines(v)]
    assert lines
    assert [s for s in lines if MENU.search(s)] == []


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("I'm Kai", "Kai"),
        ("I am Kai", "Kai"),
        ("my name's Kai", "Kai"),
        ("it's Kai", "Kai"),
        ("you can call me Kai", "Kai"),
        ("Kai, and yes", "Kai"),
        ("Kai — I play a lot", "Kai"),
        ("Kai - beginner", "Kai"),
        ("Hi, I'm Kai", "Kai"),
    ],
)
def test_natural_introductions_give_the_name(text: str, name: str) -> None:
    assert phrases.parse_intro(text)[0] == name


@pytest.mark.parametrize(
    "text",
    [
        "I'm ready", "I'm a beginner", "ready", "good", "fine", "here", "I'm back", "thinking",
        "I'm stuck", "done", "new", "beginner", "experienced", "I'm good at this", "not sure",
        "playing", "first", "Wait, what?", "Honestly, I'm not good", "Dude, I'm good",
        "it's empty now", "I'm calm",
    ],
)
def test_words_that_are_no_name_never_become_one(text: str) -> None:
    assert phrases.parse_intro(text)[0] is None


def test_a_title_is_no_name() -> None:
    assert phrases.explicit_name("call me sir") is None
    assert phrases.explicit_name("call me kai") == "Kai"


@pytest.mark.parametrize("text", ["can i get a hint?", "got a hint?", "help me out", "any tips?", "give me a clue"])
def test_natural_hint_requests(text: str) -> None:
    assert phrases.VOICE_HINT.search(text)


@pytest.mark.parametrize(
    ("text", "clear"),
    [
        ("the board is clear", True),
        ("the board's clear", True),
        ("board's clear", True),
        ("board cleared", True),
        ("the board is now empty", True),
        ("all cleared", True),
        ("it's empty now", True),
        ("okay, it's clear", True),
        ("this board is clear", True),
        ("okay, this board is empty now", True),
        ("is the board clear?", False),
        ("is the whole board clear?", False),
        ("is your board empty?", False),
        ("the board clear?", False),
        ("is this board clear", False),  # the "?" lost by speech recognition
        ("so is the board empty", False),
        ("it's clear you're winning", False),
        ("all of them are clear to me", False),
    ],
)
def test_board_clear_in_natural_words(text: str, clear: bool) -> None:
    assert phrases.board_clear_said(text) is clear


@pytest.mark.parametrize("text", ["let's play again", "another round", "another game", "one more game", "rematch"])
def test_another_round_starts_a_new_game(text: str) -> None:
    assert phrases.VOICE_NEW.search(text)


@pytest.mark.parametrize("text", ["i give up", "nice move", "good game", "that was a good round"])
def test_banter_is_no_new_game(text: str) -> None:
    assert not phrases.VOICE_NEW.search(text)


def _fault_game() -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "fault"
    return g


@pytest.mark.parametrize("text", ["don't reset arm", "should I reset the arm?", "we cannot continue", "never reset it"])
def test_talk_about_reset_is_no_reset_in_a_fault(text: str) -> None:
    g = _fault_game()
    acts = g.on_voice(text, 1.0)
    assert not any(isinstance(a, actions.Retreat) for a in acts) and g.phase == "fault"


@pytest.mark.parametrize(
    "text", ["reset", "reset the arm", "ok continue", "continue", "undo", "please reset", "can you reset the arm", "could you reset the arm"]
)
def test_a_plain_reset_in_a_fault_resets_the_arm(text: str) -> None:
    """Lab 2026-12-11: a spoken reset in a fault is Reset arm (Shift+R)."""
    g = _fault_game()
    acts = g.on_voice(text, 1.0)
    assert any(isinstance(a, actions.Retreat) for a in acts) and g.busy == "retreat"
    assert phrases.VOICE_RESET_LINE.format(n="") in [a.text for a in acts if isinstance(a, actions.Say)]


@pytest.mark.parametrize("text", ["don't continue", "do not reset", "should I reset?", "can I continue?", "never undo"])
def test_a_negated_or_asked_reset_in_a_fault_moves_nothing(text: str) -> None:
    g = _fault_game()
    acts = g.on_voice(text, 1.0)
    assert not any(isinstance(a, (actions.Retreat, actions.Chat)) for a in acts) and g.phase == "fault" and not g.busy
    assert phrases.RESET_BY_HAND_LINE.format(n="") in [a.text for a in acts if isinstance(a, actions.Say)]


def test_a_spoken_reset_says_why_it_cannot() -> None:
    g = _fault_game()
    g.stop_unconfirmed = True
    acts = g.on_voice("continue", 1.0)
    assert not any(isinstance(a, actions.Retreat) for a in acts)
    assert phrases.VOICE_RESET_UNCONFIRMED_LINE.format(n="") in [a.text for a in acts if isinstance(a, actions.Say)]
    g.stop_unconfirmed, g.busy = False, "place"
    acts = g.on_voice("resume", 30.0)
    assert not any(isinstance(a, actions.Retreat) for a in acts)
    assert phrases.VOICE_RESET_BUSY_LINE.format(n="") in [a.text for a in acts if isinstance(a, actions.Say)]


def test_bye_in_a_fault_is_still_goodbye_and_no_reset() -> None:
    g = _fault_game()
    assert not any(isinstance(a, actions.Retreat) for a in g.on_voice("bye roberto", 1.0))


def test_the_button_reset_stays_silent() -> None:
    g = _fault_game()
    acts = g.on_command({"cmd": "reset_arm"}, 1.0)
    assert any(isinstance(a, actions.Retreat) for a in acts) and not any(isinstance(a, actions.Say) for a in acts)


@pytest.mark.parametrize("text", ["I reset it", "I already reset", "undo that move", "undo my move", "undo the last move", "can you reset"])
def test_reporting_or_a_game_undo_is_no_arm_reset_in_a_fault(text: str) -> None:
    g = _fault_game()
    acts = g.on_voice(text, 1.0)
    assert not any(isinstance(a, actions.Retreat) for a in acts) and g.phase == "fault"


@pytest.mark.parametrize("text", ["new game", "start a new game", "let's play again", "new game please"])
def test_a_plain_new_game_order_is_heard(text: str) -> None:
    assert phrases.command_heard(phrases.VOICE_NEW, text)


@pytest.mark.parametrize("text", ["don't start a new game", "should we play again?", "I never want another game"])
def test_a_refused_new_game_does_not_tidy_or_erase(text: str) -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board[0], g.board[4] = "over", roberto_game.HUMAN, roberto_game.ROBOT
    g.observed = list(g.board)
    before = list(g.board)
    acts = g.on_voice(text, 1.0)
    assert not any(isinstance(a, actions.ClearCube) for a in acts) and g.board == before and g.phase == "over"


@pytest.mark.parametrize("text", ["don't start a new game", "no new game"])
def test_the_runner_does_not_treat_a_refused_new_game_as_fresh(text: str) -> None:
    assert phrases.command_heard(phrases.VOICE_NEW, text.strip().lower()) is None


@pytest.mark.parametrize(
    "text", ["difficulty is not hard", "difficulty should not be hard", "mode is not easy", "don't make it so easy", "the level isn't hard"]
)
def test_a_negation_inside_the_difficulty_clause_is_no_command(text: str) -> None:
    assert phrases.voice_difficulty(text) is None
    g = roberto_game.RobertoGame(personalize=True, quiet=True)
    g.level = "normal"
    g.on_voice(text, 1.0)
    assert g.level == "normal"


@pytest.mark.parametrize(
    "text",
    ["don't play easy", "please don't play hard", "don't go easy on me", "don't make it easier", "should I play hard?",
     "I won't go hard"],
)
def test_a_refused_difficulty_phrase_is_no_command(text: str) -> None:
    assert phrases.voice_difficulty(text) is None


@pytest.mark.parametrize("text, level", [("play easy", "easy"), ("play hard please", "hard"), ("make it easier", "easy"), ("hard", "hard")])
def test_difficulty_orders_still_work(text: str, level: str) -> None:
    assert phrases.voice_difficulty(text) == level


def test_a_refused_difficulty_changes_no_level() -> None:
    g = roberto_game.RobertoGame(personalize=True, quiet=True)
    g.level = "normal"
    g.on_voice("please don't play hard", 1.0)
    assert g.level == "normal"


def test_noise_heard_as_one_word_or_while_the_arm_moves_is_dropped() -> None:
    """Lab 2026-12-11: "Whoosh.", "Shh.", "Cube.", "Pearl.", "T-t-t-t-t." were answered."""
    g = roberto_game.RobertoGame()
    g.phase = "human"
    for noise in ("Whoosh.", "Shh.", "Phew.", "T-t-t-t-t.", "Pearl.", "Cube.", "Toe-fool."):
        acts = g.on_voice(noise, 0.0)
        assert all(isinstance(a, actions.Log) for a in acts) and "dropped" in acts[0].text, noise
    g.busy = "clear"
    assert all(isinstance(a, actions.Log) for a in g.on_voice("the board", 10.0))  # motor noise, two words
    assert any(isinstance(a, (actions.Halt, actions.Say)) for a in g.on_voice("stop", 20.0))
    g.busy = None
    for real in ("Yes.", "hint", "hello", "where should I play"):
        assert any(isinstance(a, actions.Say) for a in g.on_voice(real, 30.0 + len(real))), real


@pytest.mark.parametrize(
    "text",
    ["Please place it in the centre.", "put it in the top left", "place my cube on the bottom right",
     "can you put the cube in the middle", "place it in the center please", "put one in the corner"],
)
def test_place_it_in_a_cell_gets_the_move_line_never_the_model(text: str) -> None:
    """Lab 2026-12-11: "Please place it in the centre" got "Fair enough!"."""
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    acts = g.on_voice(text, 1.0)
    assert [a.text for a in acts if isinstance(a, actions.Say) and a.who == "roberto"] == [phrases.MOVE_LINE]
    assert not any(isinstance(a, actions.Chat) for a in acts)


@pytest.mark.parametrize("text", ["what's in the centre?", "I like the top left corner", "put it away"])
def test_talk_about_a_cell_is_not_a_move(text: str) -> None:
    assert not phrases.VOICE_MOVE.search(text.lower())


def test_super_hard_and_an_expert_name_set_hard_mode() -> None:
    """Lab 2026-12-12: 'play super hard' went to the model and he stayed on easy;
    'My name is Kai and I'm an expert' only renamed him."""
    g = roberto_game.RobertoGame(personalize=True)
    g.phase, g.level = "human", "easy"
    g.on_voice("I want you to play super hard right now.", 1.0)
    assert g.level == "hard"
    g.level, g.player = "easy", {"name": "friend"}
    g.on_voice("My name is Kai and I'm an expert at tic-tac-toe.", 10.0)
    assert g.level == "hard" and g.player["name"] == "Kai"


def test_addressed_only_answers_his_name_or_a_conversation_not_lab_chatter() -> None:
    """Lab 2026-12-12: he chatted along with everyone in the lab."""
    g = roberto_game.RobertoGame(addressed_only=True)
    g.phase = "human"
    assert not [a for a in g.on_voice("We'll see you next week.", 1.0) if isinstance(a, actions.Chat)]
    assert [a for a in g.on_voice("Roberto, are you a real robot?", 10.0) if isinstance(a, actions.Chat)]
    assert [a for a in g.on_voice("and do you ever cheat?", 15.0) if isinstance(a, actions.Chat)]  # a conversation
    assert not [a for a in g.on_voice("I'll just be shooting.", 40.0) if isinstance(a, actions.Chat)]
    g.spoke(50.0, "What's your favourite colour?")
    assert [a for a in g.on_voice("blue, I think", 55.0) if isinstance(a, actions.Chat)]  # his question
    assert any(isinstance(a, actions.Say) for a in g.on_voice("give me a hint", 90.0))  # commands always


def test_be_quiet_hushes_him_until_his_name_and_lab_claims_are_refused() -> None:
    """Lab 2026-12-12: 'Can you please shut up?' went to the model; 'I'll go with
    the top left corner' and 'All cells are now empty' were said."""
    g = roberto_game.RobertoGame()
    g.phase = "human"
    said = [a.text for a in g.on_voice("You're really annoying. Can you please shut up?", 1.0) if isinstance(a, actions.Say)]
    assert phrases.HUSH_LINE in said
    assert not [a for a in g.on_voice("how are you doing", 5.0) if isinstance(a, actions.Chat)]
    assert g._small_talk(60.0, 0.0, False) is None
    assert [a for a in g.on_voice("Roberto, how are you?", 10.0) if isinstance(a, actions.Chat)]
    for bad in ("Alright, Fabian! I'll go with the top left corner.", "Let's clear the board then. All cells are now empty.",
                "Not exactly, but I sure am fun to play with!", "How about we put my O in the top left corner?"):
        assert not chat.chat_reply_ok(bad), bad
    over = roberto_game.RobertoGame()
    over.phase, over.board = "over", ["O", "X", "", "", "", "", "", "", ""]
    acts = over.on_voice("Clear the board, please.", 1.0)
    assert not [a for a in acts if isinstance(a, actions.Chat)]  # his tidy-up, never the model
    assert phrases.TIDY_NOTHING_LINE.format(n="") in [a.text for a in acts if isinstance(a, actions.Say)]
