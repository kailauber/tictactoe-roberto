"""Spoken reaction to a sustained change of feeling."""
from __future__ import annotations

from core.dialogue import react_to_feeling
from core.perception import EMOTIONS


def test_every_non_neutral_class_has_a_line_and_neutral_is_silent() -> None:
    for e in EMOTIONS:
        assert (react_to_feeling(e, "neutral") is None) == (e == "neutral")


def test_no_line_without_a_change_or_for_away() -> None:
    assert react_to_feeling("anger", "anger") is None
    assert react_to_feeling("away", "anger") is None
