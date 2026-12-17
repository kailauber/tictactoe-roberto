"""End-to-end conversation flow, without audio hardware.

Exercises the path a spoken sentence actually takes: text -> intent or move ->
session -> speech. These are the tests that would have caught a token landing
on an occupied square, or "start over" being heard as a move.
"""

from __future__ import annotations

import random

import pytest

from core import dialogue
from core.moves import parse_cell, parse_intent
from core.perception import FaceReading, Gesture, GestureReading, Person
from core.session import Session, State


class Robot:
    """Minimal stand-in for the hub's routing, with speech captured."""

    def __init__(self, seed: int = 0, blunder_rate: float = 0.0) -> None:
        self.rng = random.Random(seed)
        self.session = Session(blunder_rate=blunder_rate, rng=self.rng)
        self.person = Person()
        self.said: list[str] = []

    def say(self, text: str) -> None:
        if text:
            self.said.append(text)

    @property
    def last(self) -> str:
        return self.said[-1] if self.said else ""

    def hear(self, text: str) -> None:
        if (intent := parse_intent(text)) is not None:
            self._intent(intent)
            return
        if self.session.state in (State.HUMAN_TURN, State.ROBOT_TURN):
            cell = parse_cell(text)
            if cell is not None:
                self._play(cell)
                return
        self.say("(small talk)")

    def _intent(self, intent: str) -> None:
        s = self.session
        if intent == "new_game":
            self.say(s.start().speech)
        elif intent == "help":
            self.say(dialogue.HELP)
        elif intent == "board":
            self.say(s.describe_board())
        elif intent == "why":
            self.say(s.explain())
        elif intent == "whose_turn":
            self.say(
                {"human": "It is your turn.", "robot": "It is my turn."}.get(
                    s.status()["turn"], "We have not started."
                )
            )

    def _play(self, cell: int) -> None:
        out = self.session.human_move(cell)
        self.say(dialogue.for_outcome(out, self.person, self.rng))
        if out.ok and self.session.state is State.ROBOT_TURN:
            reply = self.session.robot_move()
            self.say(dialogue.for_outcome(reply, self.person, self.rng))


@pytest.fixture
def bot() -> Robot:
    return Robot()


def test_spoken_new_game_starts_a_game(bot: Robot) -> None:
    bot.hear("let's play")
    assert bot.session.state is State.HUMAN_TURN
    assert "New game" in bot.last


def test_spoken_move_is_played_and_answered(bot: Robot) -> None:
    bot.hear("new game")
    bot.hear("centre")
    assert bot.session.board[4] == "X"
    assert sum(1 for c in bot.session.board if c) == 2, "robot replied"
    assert bot.session.state is State.HUMAN_TURN


def test_speaking_the_same_square_twice_is_refused(bot: Robot) -> None:
    bot.hear("new game")
    bot.hear("centre")
    before = list(bot.session.board)
    bot.hear("centre")
    assert bot.session.board == before
    assert "taken" in bot.last.lower()


def test_no_square_is_ever_written_twice_in_a_long_session() -> None:
    """The failure mode that matters: two marks on one cell."""
    rng = random.Random(3)
    for _ in range(40):
        bot = Robot(seed=rng.randrange(10_000), blunder_rate=0.25)
        bot.hear("new game")
        spoken = [
            "centre",
            "top left",
            "top right",
            "bottom left",
            "bottom right",
            "top",
            "bottom",
            "left",
            "right",
        ]
        rng.shuffle(spoken)
        for phrase in spoken:
            bot.hear(phrase)
        board = bot.session.board
        history = [c for _, c in bot.session.history]
        assert len(history) == len(set(history)), "a square was played twice"
        assert sum(1 for c in board if c) == len(history)


def test_commands_are_never_read_as_moves(bot: Robot) -> None:
    bot.hear("new game")
    bot.hear("centre")
    before = list(bot.session.board)
    bot.hear("start over")
    assert bot.session.board == [""] * 9
    assert before != bot.session.board


def test_why_explains_the_last_robot_move(bot: Robot) -> None:
    bot.hear("new game")
    bot.hear("centre")
    bot.hear("why did you play there")
    assert bot.last
    assert "not moved yet" not in bot.last


def test_board_description_tracks_play(bot: Robot) -> None:
    bot.hear("new game")
    bot.hear("what's the board")
    assert "empty" in bot.last.lower()
    bot.hear("centre")
    bot.hear("what's the board")
    assert "centre" in bot.last.lower()


def test_whose_turn_is_answered(bot: Robot) -> None:
    bot.hear("new game")
    bot.hear("whose turn is it")
    assert "your turn" in bot.last.lower()


def test_help_is_offered(bot: Robot) -> None:
    bot.hear("help")
    assert "centre" in bot.last


def test_unrecognised_speech_falls_through_to_conversation(bot: Robot) -> None:
    bot.hear("new game")
    bot.hear("do you like being a robot")
    assert bot.last == "(small talk)"
    assert bot.session.board == [""] * 9


def test_move_outside_a_game_is_not_played(bot: Robot) -> None:
    bot.hear("centre")
    assert bot.session.board == [""] * 9
    assert bot.last == "(small talk)"


def test_game_completes_and_refuses_further_moves(bot: Robot) -> None:
    bot.hear("new game")
    for phrase in [
        "centre",
        "top left",
        "top right",
        "bottom left",
        "bottom right",
        "top",
        "bottom",
        "left",
        "right",
    ]:
        bot.hear(phrase)
        if bot.session.state is State.OVER:
            break
    assert bot.session.state is State.OVER
    before = list(bot.session.board)
    bot.hear("top")
    assert bot.session.board == before


def test_frustration_softens_a_rejection() -> None:
    bot = Robot()
    for _ in range(10):
        bot.person.observe_face(
            FaceReading(present=True, emotion="anger", scores={"anger": 0.9})
        )
    bot.hear("new game")
    bot.hear("centre")
    bot.hear("centre")
    assert "No rush" in bot.last


def test_thumbs_up_gets_a_reply() -> None:
    bot = Robot()
    bot.hear("new game")
    bot.person.observe_gesture(GestureReading(Gesture.THUMBS_UP, 0.9))
    line = dialogue.react_to_gesture(bot.person, bot.session)
    assert line and "your turn" in line.lower()


def test_thumbs_down_gets_a_different_reply() -> None:
    bot = Robot()
    bot.hear("new game")
    bot.person.observe_gesture(GestureReading(Gesture.THUMBS_DOWN, 0.9))
    line = dialogue.react_to_gesture(bot.person, bot.session)
    assert line and "your turn" not in line.lower()


def test_no_gesture_produces_no_comment() -> None:
    bot = Robot()
    assert dialogue.react_to_gesture(bot.person, bot.session) is None


def test_mood_change_is_commented_once() -> None:
    assert dialogue.react_to_feeling("happiness", "neutral") is not None
    assert dialogue.react_to_feeling("happiness", "happiness") is None


def test_robot_never_loses_a_spoken_game() -> None:
    """Play many full games through the speech path; the robot must not lose
    when it is not blundering."""
    rng = random.Random(11)
    phrases = [
        "centre",
        "top left",
        "top right",
        "bottom left",
        "bottom right",
        "top",
        "bottom",
        "left",
        "right",
    ]
    for _ in range(30):
        bot = Robot(seed=rng.randrange(10_000), blunder_rate=0.0)
        bot.hear("new game")
        order = phrases[:]
        rng.shuffle(order)
        for phrase in order:
            bot.hear(phrase)
        assert bot.session.status()["winner"] != "X"


# --- the model must never narrate the game -------------------------------


@pytest.mark.parametrize(
    "line",
    [
        "You placed your O on the top right.",
        "I'll place my X on the middle left.",
        "The board still looks like this: I'm on the centre.",
        "Now put your X on the top right.",
        "It is your turn.",
        "I win with three in a row.",
        "Try the bottom left corner.",
    ],
)
def test_model_output_claiming_moves_is_dropped(line: str) -> None:
    """Observed live: the model announced moves it had not made and boards it
    could not see. Prompting alone did not stop it, so it is filtered."""
    assert dialogue.safe_chat(line) is None


@pytest.mark.parametrize(
    "line",
    [
        "I am a robot arm in a university lab.",
        "That is a good question, I enjoy this.",
        "Nice to meet you, Kai.",
        "I was built by Universal Robots.",
    ],
)
def test_ordinary_small_talk_survives(line: str) -> None:
    assert dialogue.safe_chat(line) == line


def test_empty_model_output_is_dropped() -> None:
    assert dialogue.safe_chat("") is None
    assert dialogue.safe_chat("   ") is None


# --- difficulty the person asked for --------------------------------------


def test_beginner_request_makes_the_robot_worse() -> None:
    from core.moves import LEVELS

    s = Session(blunder_rate=0.0, rng=random.Random(0))
    assert "easy" in s.set_difficulty(LEVELS["beginner"]).lower()
    assert s.blunder_rate >= 0.5


def test_expert_request_removes_mistakes() -> None:
    from core.moves import LEVELS

    s = Session(blunder_rate=0.5, rng=random.Random(0))
    assert "best" in s.set_difficulty(LEVELS["hard"]).lower()
    assert s.blunder_rate == 0.0


def test_difficulty_is_clamped() -> None:
    s = Session()
    s.set_difficulty(5.0)
    assert s.blunder_rate <= 0.9
    s.set_difficulty(-1.0)
    assert s.blunder_rate == 0.0


@pytest.mark.parametrize(
    "text",
    [
        "im a beginner",
        "go easy on me",
        "let me win",
        "can you play the next game really badly",
        "make it easier",
    ],
)
def test_easier_is_recognised(text: str) -> None:
    assert parse_intent(text) == "easier"


@pytest.mark.parametrize(
    "text",
    ["play your best", "be an expert", "challenge me", "don't hold back"],
)
def test_harder_is_recognised(text: str) -> None:
    assert parse_intent(text) == "harder"


@pytest.mark.parametrize(
    "text",
    ["why do you sound so unnatural", "why are you so weird", "why is the sky blue"],
)
def test_why_about_the_robot_is_not_a_move_explanation(text: str) -> None:
    """ "why do you" used to match the move explainer, so a question about the
    robot's voice was answered with its last tic-tac-toe reasoning."""
    assert parse_intent(text) != "why"


@pytest.mark.parametrize(
    "text",
    ["why did you play there", "why would you take that square", "explain your move"],
)
def test_why_about_a_move_still_works(text: str) -> None:
    assert parse_intent(text) == "why"


@pytest.mark.parametrize(
    "line",
    [
        "Each row in the table maps to one record.",
        "A REST API exposes resources over HTTP.",
        "You would mock the publisher and assert on the message.",
        "Columns in a database index are ordered.",
    ],
)
def test_technical_answers_are_not_mistaken_for_game_talk(line: str) -> None:
    """An earlier guard blocked "row", "column" and "the game", which silently
    swallowed technical answers and left the robot mute."""
    assert dialogue.safe_chat(line) == line
