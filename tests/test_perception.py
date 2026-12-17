"""Perception fusion: debouncing, valence, mood and gesture approval."""

from __future__ import annotations

import pytest

from core.perception import (
    EMOTIONS,
    Debounced,
    FaceReading,
    Gesture,
    GestureReading,
    Person,
)


class Clock:
    """Injected time, so debounce tests never sleep."""

    def __init__(self) -> None:
        self.t = 0.0

    def __call__(self) -> float:
        return self.t

    def advance(self, dt: float) -> None:
        self.t += dt


def test_debounce_ignores_a_single_frame() -> None:
    c = Clock()
    d = Debounced(hold=0.5, clock=c)
    assert d.update("anger") is None
    c.advance(0.2)
    assert d.update("anger") is None


def test_debounce_accepts_a_sustained_value() -> None:
    c = Clock()
    d = Debounced(hold=0.5, clock=c)
    d.update("anger")
    c.advance(0.6)
    assert d.update("anger") == "anger"


def test_debounce_restarts_when_value_flips() -> None:
    c = Clock()
    d = Debounced(hold=0.5, clock=c)
    d.update("anger")
    c.advance(0.4)
    d.update("happiness")  # flip resets the timer
    c.advance(0.4)
    assert d.update("happiness") is None
    c.advance(0.2)
    assert d.update("happiness") == "happiness"


def test_valence_is_positive_when_happy() -> None:
    f = FaceReading(
        present=True, emotion="happiness", scores={"happiness": 0.95, "neutral": 0.05}
    )
    assert f.valence > 0.9


def test_valence_is_negative_when_upset() -> None:
    f = FaceReading(
        present=True, emotion="anger", scores={"anger": 0.8, "sadness": 0.1}
    )
    assert f.valence < -0.8


def test_valence_is_neutral_without_signal() -> None:
    assert FaceReading().valence == 0.0


def test_mood_reports_away_when_nobody_is_there() -> None:
    assert Person().mood == "away"


def test_mood_is_unsure_before_any_reading() -> None:
    p = Person()
    p.observe_face(FaceReading(present=True, scores={}))
    p.valence_window.clear()
    assert p.mood == "unsure"


def test_mood_becomes_pleased_after_sustained_happiness() -> None:
    p = Person()
    for _ in range(10):
        p.observe_face(
            FaceReading(present=True, emotion="happiness", scores={"happiness": 0.9})
        )
    assert p.mood == "pleased"


def test_mood_becomes_frustrated_after_sustained_negative() -> None:
    p = Person()
    for _ in range(10):
        p.observe_face(
            FaceReading(present=True, emotion="anger", scores={"anger": 0.9})
        )
    assert p.mood == "frustrated"


def test_single_bad_frame_does_not_flip_mood() -> None:
    p = Person()
    for _ in range(20):
        p.observe_face(FaceReading(present=True, scores={"neutral": 1.0}))
    p.observe_face(FaceReading(present=True, scores={"anger": 1.0}))
    assert p.mood == "neutral"


@pytest.mark.parametrize(
    ("gesture", "expected"),
    [
        (Gesture.THUMBS_UP, True),
        (Gesture.THUMBS_DOWN, False),
        (Gesture.NONE, None),
        (Gesture.OPEN_PALM, None),
    ],
)
def test_approval_from_gesture(gesture: Gesture, expected: bool | None) -> None:
    p = Person()
    p.observe_gesture(GestureReading(gesture=gesture, confidence=0.9))
    assert p.approval() is expected


def test_context_states_absence_plainly() -> None:
    assert "nobody" in Person().context()


def test_context_mentions_gesture_and_mood() -> None:
    p = Person()
    for _ in range(10):
        p.observe_face(
            FaceReading(present=True, emotion="happiness", scores={"happiness": 0.9})
        )
    p.observe_gesture(GestureReading(gesture=Gesture.THUMBS_UP, confidence=0.9))
    ctx = p.context()
    assert "pleased" in ctx
    assert "thumbs up" in ctx


def test_context_never_invents_an_emotion() -> None:
    p = Person()
    p.observe_face(
        FaceReading(present=True, emotion="neutral", scores={"neutral": 1.0})
    )
    assert "reads as" not in p.context()


def _feel(emotion: str, n: int = 12, p: Person | None = None) -> Person:
    p = p or Person()
    for _ in range(n):
        p.observe_face(FaceReading(present=True, emotion=emotion,
                                   scores={emotion: 0.9, "neutral": 0.1}))
    return p


@pytest.mark.parametrize("emotion", EMOTIONS)
def test_feeling_names_every_fer_class(emotion: str) -> None:
    assert _feel(emotion).feeling == emotion


def test_feeling_is_unsure_before_enough_readings() -> None:
    assert _feel("anger", n=3).feeling == "unsure"


def test_feeling_is_away_without_a_face() -> None:
    assert Person().feeling == "away"


def test_one_frame_does_not_change_the_feeling() -> None:
    p = _feel("neutral", n=29)
    p.observe_face(FaceReading(present=True, scores={"fear": 1.0}))
    assert p.feeling == "neutral"


def test_a_mixed_face_is_neutral_not_a_guess() -> None:
    p = Person()
    for _ in range(12):
        p.observe_face(FaceReading(present=True, scores={
            "anger": 0.3, "sadness": 0.3, "fear": 0.2, "neutral": 0.2}))
    assert p.feeling == "neutral"
