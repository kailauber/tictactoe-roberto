"""Understanding utterances: prompt construction and answer parsing.

The model is not called here. What matters is that no malformed, hostile or
half-complete answer can ever make the robot act.
"""

from __future__ import annotations

import json

import pytest

from core.understand import (
    ACTIONS,
    COLOURS,
    GAME_ACTIONS,
    NEEDS_COLOUR,
    ROBOT_ACTIONS,
    Understanding,
    build_messages,
    parse,
)


def answer(**kw: object) -> str:
    base = {"action": "chat", "cell": None, "colour": None, "confidence": 0.9}
    base.update(kw)
    return json.dumps(base)


# --- the prompt -----------------------------------------------------------


def test_prompt_ends_with_the_utterance() -> None:
    msgs = build_messages("top right")
    assert msgs[0]["role"] == "system"
    assert msgs[-1] == {"role": "user", "content": "top right"}


def test_prompt_carries_worked_examples() -> None:
    msgs = build_messages("x")
    assert sum(1 for m in msgs if m["role"] == "assistant") >= 8


def test_prompt_says_whether_a_game_is_running() -> None:
    """A bare square name means different things in and out of a game."""
    assert "game is in progress" in build_messages("centre", True)[0]["content"]
    assert "No game is running" in build_messages("centre", False)[0]["content"]


def test_prompt_warns_against_the_collision_that_caused_this() -> None:
    """ "I take bottom left" was answered with "which colour?"."""
    system = build_messages("x")[0]["content"]
    assert "I take bottom left" in system


def test_every_action_is_documented_in_the_prompt() -> None:
    system = build_messages("x")[0]["content"]
    for action in ACTIONS:
        assert action in system, f"{action} is not described to the model"


# --- parsing --------------------------------------------------------------


def test_parses_a_move() -> None:
    u = parse(answer(action="move", cell=4, confidence=0.95))
    assert u.action == "move"
    assert u.cell == 4
    assert u.usable
    assert u.is_game


def test_parses_an_object_action() -> None:
    u = parse(answer(action="pick", colour="red", confidence=0.95))
    assert u.colour == "red"
    assert u.usable
    assert u.is_robot


def test_parses_json_wrapped_in_prose() -> None:
    assert parse("Sure. " + answer(action="new_game") + " ok").action == "new_game"


def test_parses_json_in_a_code_fence() -> None:
    raw = "```json\n" + answer(action="harder") + "\n```"
    assert parse(raw).action == "harder"


@pytest.mark.parametrize(
    "raw",
    [
        "",
        "no idea",
        "{not json}",
        "{}",
        "[]",
        "null",
        '{"action": "launch_missiles", "confidence": 1.0}',
    ],
)
def test_garbage_degrades_to_chat(raw: str) -> None:
    u = parse(raw)
    assert u.action == "chat"
    assert not u.usable


def test_low_confidence_is_never_acted_on() -> None:
    assert not parse(answer(action="move", cell=4, confidence=0.3)).usable
    assert not parse(answer(action="new_game", confidence=0.59)).usable


def test_a_move_needs_a_square() -> None:
    assert not parse(answer(action="move", cell=None, confidence=0.99)).usable


@pytest.mark.parametrize("cell", [-1, 9, 100, "four", 1.5, None])
def test_out_of_range_squares_are_discarded(cell: object) -> None:
    u = parse(answer(action="move", cell=cell, confidence=0.99))
    assert u.cell in (None, 1)  # 1.5 truncates to 1, still in range
    if u.cell is None:
        assert not u.usable


def test_an_object_action_needs_a_colour() -> None:
    for action in sorted(NEEDS_COLOUR):
        assert not parse(answer(action=action, colour=None, confidence=0.99)).usable
        assert parse(answer(action=action, colour="blue", confidence=0.9)).usable


def test_an_unknown_colour_is_discarded() -> None:
    u = parse(answer(action="pick", colour="taupe", confidence=0.99))
    assert u.colour is None
    assert not u.usable


@pytest.mark.parametrize("colour", COLOURS)
def test_every_known_colour_is_accepted(colour: str) -> None:
    assert parse(answer(action="pick", colour=colour, confidence=0.9)).usable


def test_colour_case_is_normalised() -> None:
    assert parse(answer(action="pick", colour="RED", confidence=0.9)).colour == "red"


def test_chat_is_never_usable_however_confident() -> None:
    assert not parse(answer(action="chat", confidence=1.0)).usable


def test_confidence_is_clamped() -> None:
    assert parse(answer(action="home", confidence=9)).confidence == 1.0
    assert parse(answer(action="home", confidence=-5)).confidence == 0.0
    assert parse(answer(action="home", confidence="high")).confidence == 0.0


def test_actions_that_need_nothing_else_are_usable_alone() -> None:
    for action in ("new_game", "board", "why", "drop", "home", "stop", "look"):
        assert parse(answer(action=action, confidence=0.9)).usable, action


def test_game_and_robot_actions_do_not_overlap() -> None:
    """A single utterance must never be both; that overlap is the bug this
    module was written to remove."""
    assert not (GAME_ACTIONS & ROBOT_ACTIONS)


def test_defaults_are_inert() -> None:
    u = Understanding()
    assert u.action == "chat"
    assert not u.usable
    assert not u.is_game
    assert not u.is_robot
