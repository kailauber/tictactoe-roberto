"""What the robot believes about the person in front of it.

Perception nodes produce noisy per-frame guesses. This module turns those into
something a dialogue layer can act on: a stable reading that only changes when
evidence persists, plus the affect cues that make a response feel appropriate.

Pure and clock-injectable, so the debouncing is testable without sleeping.
"""

from __future__ import annotations

from collections import deque
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

# FER+ emission order. The robot reacts to feeling, not to a label, so these
# are grouped into valence rather than used one by one.
EMOTIONS = ("neutral", "happiness", "surprise", "sadness",
            "anger", "disgust", "fear", "contempt")

POSITIVE = {"happiness", "surprise"}
NEGATIVE = {"sadness", "anger", "disgust", "fear", "contempt"}


# A feeling is reported only after this many readings, and only if its average
# score is at least FEELING_MIN. Below that the face is a mixture: "neutral".
FEELING_MIN_READINGS = 10
FEELING_MIN = 0.40


class Gesture(StrEnum):
    NONE = "none"
    THUMBS_UP = "thumbs_up"
    THUMBS_DOWN = "thumbs_down"
    OPEN_PALM = "open_palm"
    POINTING = "pointing"


@dataclass(frozen=True)
class FaceReading:
    present: bool = False
    emotion: str = "neutral"
    scores: dict[str, float] = field(default_factory=dict)
    smiling: bool = False

    @property
    def valence(self) -> float:
        """-1 unhappy .. +1 happy. Collapses eight labels into one axis."""
        pos = sum(self.scores.get(e, 0.0) for e in POSITIVE)
        neg = sum(self.scores.get(e, 0.0) for e in NEGATIVE)
        return round(pos - neg, 3)


@dataclass(frozen=True)
class GestureReading:
    gesture: Gesture = Gesture.NONE
    confidence: float = 0.0


class Debounced:
    """Only report a value once it has persisted.

    A single frame of "anger" is noise; half a second of it is a person. Every
    perception signal in this project goes through this, which is why the robot
    does not flap between states.
    """

    def __init__(self, hold: float = 0.6, clock: Callable[[], float] | None = None):
        self.hold = hold
        self._clock = clock or __import__("time").monotonic
        self._candidate: object | None = None
        self._since: float = 0.0
        self._value: object | None = None

    def update(self, value: object) -> object | None:
        now = self._clock()
        if value != self._candidate:
            self._candidate, self._since = value, now
        elif self._value != value and now - self._since >= self.hold:
            self._value = value
        return self._value

    @property
    def value(self) -> object | None:
        return self._value


@dataclass
class Person:
    """Fused, debounced view of the human. This is what dialogue reads."""

    face: FaceReading = field(default_factory=FaceReading)
    gesture: Gesture = Gesture.NONE
    present: bool = False
    valence_window: deque[float] = field(default_factory=lambda: deque(maxlen=30))
    score_window: deque[dict[str, float]] = field(
        default_factory=lambda: deque(maxlen=30))

    def observe_face(self, reading: FaceReading) -> None:
        self.face = reading
        self.present = reading.present
        if reading.present:
            self.valence_window.append(reading.valence)
            self.score_window.append(reading.scores)

    def observe_gesture(self, reading: GestureReading) -> None:
        self.gesture = reading.gesture

    @property
    def mood(self) -> str:
        """Coarse, honest summary. Says "unsure" rather than inventing one."""
        if not self.present:
            return "away"
        if not self.valence_window:
            return "unsure"
        avg = sum(self.valence_window) / len(self.valence_window)
        if avg > 0.35:
            return "pleased"
        if avg < -0.35:
            return "frustrated"
        return "neutral"

    @property
    def feeling(self) -> str:
        """The sustained FER+ class: one of EMOTIONS, "away" or "unsure".

        Average of the last readings, so one frame of "anger" is not a feeling.
        """
        if not self.present:
            return "away"
        if len(self.score_window) < FEELING_MIN_READINGS:
            return "unsure"
        n = len(self.score_window)
        avg = {e: sum(w.get(e, 0.0) for w in self.score_window) / n
               for e in EMOTIONS}
        best = max(avg, key=lambda e: avg[e])
        return best if avg[best] >= FEELING_MIN else "neutral"

    def approval(self) -> bool | None:
        """True for yes, False for no, None if the person did not signal."""
        if self.gesture is Gesture.THUMBS_UP:
            return True
        if self.gesture is Gesture.THUMBS_DOWN:
            return False
        return None

    def context(self) -> str:
        """One clause for the language model. Only states what is known."""
        bits = []
        if not self.present:
            return "nobody is in front of the camera"
        bits.append(f"the person looks {self.mood}")
        if self.face.emotion != "neutral":
            bits.append(f"their expression reads as {self.face.emotion}")
        if self.gesture is not Gesture.NONE:
            bits.append(f"they are showing {self.gesture.value.replace('_', ' ')}")
        return ", ".join(bits)
