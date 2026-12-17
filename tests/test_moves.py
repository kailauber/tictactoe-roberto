"""Natural-language move and intent parsing."""

from __future__ import annotations

import pytest

from core.moves import cell_name, parse_cell, parse_intent


@pytest.mark.parametrize(
    ("text", "cell"),
    [
        ("centre", 4),
        ("center", 4),
        ("the middle", 4),
        ("middle", 4),
        ("top left", 0),
        ("upper left", 0),
        ("north west", 0),
        ("top right", 2),
        ("bottom left", 6),
        ("bottom right", 8),
        ("top", 1),
        ("bottom", 7),
        ("left", 3),
        ("right", 5),
        ("five", 4),
        ("5", 4),
        ("one", 0),
        ("nine", 8),
        ("row 1 column 1", 0),
        ("row 2 column 3", 5),
        ("r3c1", 6),
        ("second row third column", 5),
        ("put it in the centre please", 4),
        ("I'll take the top right corner", 2),
    ],
)
def test_parses_known_squares(text: str, cell: int) -> None:
    assert parse_cell(text) == cell


@pytest.mark.parametrize(
    "text", ["", "hello there", "what's the weather", "I don't know", "banana"]
)
def test_returns_none_when_unclear(text: str) -> None:
    """Refusing to guess is the point: a wrong guess corrupts the board."""
    assert parse_cell(text) is None


def test_longer_names_win_over_shorter() -> None:
    # "top left" must not be read as "top" or "left"
    assert parse_cell("top left") == 0
    assert parse_cell("bottom right") == 8


def test_cell_names_round_trip() -> None:
    for cell in range(9):
        assert parse_cell(cell_name(cell)) == cell


def test_cell_name_rejects_out_of_range() -> None:
    with pytest.raises(ValueError):
        cell_name(9)


@pytest.mark.parametrize(
    ("text", "intent"),
    [
        ("new game", "new_game"),
        ("let's play", "new_game"),
        ("start over", "new_game"),
        ("reset", "new_game"),
        ("whose turn is it", "whose_turn"),
        ("why did you play there", "why"),
        ("help", "help"),
        ("what's the board", "board"),
        ("I quit", "quit"),
        ("quit", "quit"),
    ],
)
def test_intents(text: str, intent: str | None) -> None:
    assert parse_intent(text) == intent


def test_commands_are_not_mistaken_for_moves() -> None:
    """ "start over" contains no square; it must not become a move."""
    assert parse_intent("start over") == "new_game"
    assert parse_intent("new game") == "new_game"
