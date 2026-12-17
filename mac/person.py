"""The person reader: the laptop camera tells Roberto who is there and how they
are.

Per frame: YuNet finds the faces. The player is tracked (PlayerTrack): the
largest, most central face first, then the face nearest where the player was
(a friend leaning in does not take over; at READ_HZ a face moving less than a
face width a frame is followed); when the player is gone the seat stays
theirs, and only a face of about their size where they sat, a lone face of
about their size never seen beside them, or anyone after nobody at all was in
view, becomes the player. A friend who stays in view
never becomes the player by staying (judged 2026-12-05: a player who jumps
farther than that in one frame is away until they come back near the seat). Up to SPECTATORS_MAX
other faces are spectators (`spectators`, `spectator_mood`: happy or not, sad
never counted). FER+ (OpenCV DNN) scores the player's and the spectators' expressions;
MediaPipe's gesture recognizer gives one of its seven canned hand signs
(GESTURES) and the landmarks of up to two hands, and only the hand nearest the player's
face counts (`pick_hand`). `PersonState` turns those readings into events, so
nothing reacts to a single frame:

* arrived / left: the player appears; no player for LEFT_AFTER_S
  (`player_gone_s` says how long so far, for the runner's away hold and halt);
* spectators: how many other faces, after holding SPECTATOR_HOLD_S;
  spectator_mood: "happy" while the spectators' smile averages HAPPY_MIN or more;
* mood: the strongest of MOODS (happiness, sadness, surprise, anger) averaged
  over the last MOOD_WINDOW readings, when it reaches MOOD_MIN even next to a
  stronger "neutral" (a subtle smile counts), else neutral; happiness already
  at HAPPY_MIN when at least HAPPY_SHARE of the readings reach MOOD_MIN (a
  natural smile, which FER+ drops back to neutral between frames); reported
  only when it changes, and again for whoever comes next;
* gesture: one of MediaPipe's seven canned gestures (GESTURES) held for
  GESTURE_HOLD_S with the hand raised (a hand low
  over the board is putting a cube down, not talking to Roberto), an open palm
  only with the wrist still (a waving hand is an open palm too); "none" when a
  held gesture ends; "wave" for WAVE_SWINGS swings of the wrist. A thumb is
  read more leniently (audit 2026-11-30, C3-C6): at THUMB_SCORE even under
  "None", raised relative to the face but never with the wrist at the frame's
  bottom edge (SIGN_FLOOR_Y: a hand putting a cube down under a close face),
  and counts out to HAND_FACE_MAX face widths. Every sign survives one missed
  frame in its hold (lab 2026-12-09: a natural palm flickered and never held).
  The open palm and the thumbs up count above SIGN_Y with or without a face
  (the last face seen stands in for FACE_RECENT_S); the open palm still holds
  the arm, so it keeps PALM_FACE_MAX while a face is known (none without one:
  above SIGN_Y any raised palm counts) and a wrist moving less than
  PALM_MOVE_AMPLITUDE.

* age: one coarse bucket per arrival (AGE_BUCKETS: young, adult, senior;
  model-derived, not ages: its 25-32 range folds into young, 60-100 into senior,
  AGE_FOLD) from an optional OpenCV DNN age net on the face
  crop, the median of AGE_READINGS confident readings (AGE_MIN_CONF), so one
  bad frame never sets it; nothing after AGE_MAX_TRIES face frames without
  enough. No gender. Only seeds Roberto's style (game/phrases.py AGE_STYLE);
  never in the telemetry. Weights in AGE_MODELS (infra/tools/fetch_age_model.sh);
  without them the reader runs as before.

With `debug`, the reader keeps what it saw in the latest frame (`telemetry()`:
the face, every hand's scores and why its sign did not count, FER+, the
smoothed mood, the last event) and logs it every DEBUG_LOG_S (audit C9).

FER+ reads appearance, not feelings: the docs say so, and Roberto only uses
it for light remarks.
"""

from __future__ import annotations

import math
import os
import queue
import re
import sys
import tempfile
import threading
import time
from collections import deque
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, NamedTuple

import numpy as np

FER_LABELS = ("neutral", "happiness", "surprise", "sadness", "anger", "disgust", "fear", "contempt")
MOODS = ("happiness", "sadness", "surprise", "anger")  # reported as themselves; the rest is neutral
# Smoothing (to be checked in the lab light): 1.5 s of readings at READ_HZ.
MOOD_WINDOW = 15
MOOD_MIN_READINGS = 8
MOOD_MIN = 0.30
# A natural smile flickers: FER+ gives ~0.35-0.45 on most frames and neutral on the rest
# (lab 2026-11-30). Lowered for happiness only, and only with real smile frames.
HAPPY_MIN = 0.22
HAPPY_SHARE = 1 / 3  # of the window's readings at MOOD_MIN or more
GESTURES = ("thumbs_up", "thumbs_down", "open_palm", "victory", "pointing_up", "closed_fist", "i_love_you")
THUMBS = ("thumbs_up", "thumbs_down")
GESTURE_HOLD_S = 0.4
RAISED_Y = 0.6  # wrist above this share of the frame height (y down): a raised hand
# The open palm and the thumbs up count with the wrist above SIGN_Y whether a
# face is found or not (lab 2026-12-09: a standing player's face clipped the top
# of the laptop picture or hid behind the raised hand, and every sign died). Not
# the thumbs down: a hand reaching down to put a cube on the board has its
# shape, and a false "sad" costs more, so it still needs the face (or RAISED_Y).
# A wrist below SIGN_FLOOR_Y is a hand at the table, never a sign, whatever the
# face (review 2026-11-30: a close face's line reaches the frame's bottom).
SIGN_Y = 0.72
SIGN_FLOOR_Y = 0.78
SIGNS_WITHOUT_FACE = ("open_palm", "thumbs_up")
FACE_RECENT_S = 3.0  # the last face box stands in for this long when the hand hides it
LEFT_AFTER_S = 2.0
# Player tracking (PlayerTrack, 2026-12-05): the player's face is the one whose
# centre is within TRACK_GATE of their face widths from the last one and of a
# size ratio within TRACK_SIZE; once gone for LEFT_AFTER_S a face takes the seat
# only within SEAT_RADIUS widths of it and at SEAT_MIN_AREA of its area, or as the
# only face in view within LONE_RADIUS widths, at SEAT_MIN_AREA to TRACK_SIZE[1]
# of the seat's area, if it was never a spectator beside the player (lab 2026-12-11: Kai alone, back from the
# E-stop off his seat, read as away). Spectators are followed by TRACK_GATE and
# TRACK_SIZE, also while the player is away: whoever was seen a frame ago
# (SPECTATOR_RECENT_S) keeps their face first, and a spectator out of view longer
# never claims a face within SEAT_RADIUS of the seat; spectators are
# kept until nobody at all is in view, so one who comes back alone where they
# were is never the lone face.
TRACK_GATE = 1.0
TRACK_SIZE = (0.5, 2.0)
SEAT_RADIUS = 1.5
SEAT_MIN_AREA = 0.5
LONE_RADIUS = 3.0  # seat widths: the lone face back from the arm or the E-stop
SPECTATOR_RECENT_S = 0.3  # a spectator seen this recently is followed anywhere; else never near the seat
SPECTATORS_KEPT = 4  # spectator tracks kept (a missed match or a false face adds one)
CENTRE_WEIGHT = 0.5  # the first pick: area times (1 - this * distance from the centre / half width)
SPECTATORS_MAX = 2  # FER+ on at most the player and two more faces: the frame rate stays
SPECTATOR_HOLD_S = 1.0
SPECTATOR_WINDOW = 10
WAVE_WINDOW_S = 1.5
WAVE_SWINGS = 3
WAVE_MIN_AMPLITUDE = 0.04  # of the frame width
# An open palm is called a wave (not a hold) only past this sideways drift
# within GESTURE_HOLD_S: a held palm settles a little (lab 2026-12-09:
# "moving (a wave)" on a still-held palm).
PALM_MOVE_AMPLITUDE = 0.08
READ_HZ = 10.0
# Face widths from the player's face to their wrist: a bystander's hand is farther.
HAND_FACE_MAX = 4.0  # a thumb held out toward the robot or at the belly (audit C5)
PALM_FACE_MAX = 3.0  # the open palm holds the arm: it keeps the stricter limit
FACE_SCORE = 0.8
GESTURE_SCORE = 0.5
THUMB_SCORE = 0.35  # a thumb up or down counts from here, even with "None" on top
# A thumb the hand's own shape shows (thumb_shape) counts from this score
# even under a stronger fist or "None" (lab 2026-12-09: real thumbs up at
# .49-.54, and thumbs down, read as "Closed_Fist" and answered with a nod).
# A thumbs down still has to be raised (hand_raised, SIGN_FLOOR_Y): a hand
# reaching down for the board never counts.
THUMB_SHAPE_SCORE = 0.25
_THUMB_CATEGORY = {"thumbs_up": "Thumb_Up", "thumbs_down": "Thumb_Down"}
_THUMB_RIVALS = ("Closed_Fist", "None")
# An open palm the hand's shape shows (palm_shape: four fingers straight, the
# hand upright) counts from this Open_Palm score with "None" on top (lab
# 2026-12-11: a raised palm often failed to register; the same fix as the
# thumbs). Every other gate stays: raised, near the face, a still wrist.
PALM_SHAPE_SCORE = 0.25
PALM_STRAIGHT = 1.15  # fingertip to wrist over middle joint to wrist: a straight finger
PALM_UPRIGHT = 0.8  # middle fingertip above the wrist by this many hand sizes
# Thumb tip to its base, vertically, in hand sizes (wrist to middle knuckle);
# down stricter: a fist's thumb knuckle often sits a little low.
THUMB_OUT = {"thumbs_up": 0.35, "thumbs_down": 0.5}

DEBUG_LOG_S = 1.0  # with debug: one telemetry line through the log this often
DEBUG_PREFIX = "person debug: "
MODELS = Path.home() / "hri_models"
AGE_BUCKETS = ("young", "adult", "senior")  # three coarse model-derived buckets (AGE_FOLD), not ages
# onnx/models' age_googlenet (Levi & Hassner's ranges on Adience, ONNX, 23 MB,
# Apache-2.0; OpenCV 5 reads no Caffe): eight ranges folded into the three
# buckets, 25-32 counting as young (a coarse cut, not an age).
AGE_RANGES = ("0-2", "4-6", "8-12", "15-20", "25-32", "38-43", "48-53", "60-100")
AGE_FOLD = (0, 0, 0, 0, 0, 1, 1, 2)
AGE_MEAN = (104.0, 117.0, 123.0)  # subtracted from RGB 224x224, as levi_googlenet.py
AGE_MODELS = Path.home() / ".hri" / "age"
AGE_MODEL = "age_googlenet.onnx"
AGE_MIN_CONF = 0.55  # the folded bucket's probability for a reading to count
AGE_READINGS = 6  # confident readings, then their median bucket
AGE_MAX_TRIES = 40  # face frames (~4 s at READ_HZ) before giving up on this arrival
_CANNED = {
    "Thumb_Up": "thumbs_up", "Thumb_Down": "thumbs_down", "Open_Palm": "open_palm",
    "Victory": "victory", "Pointing_Up": "pointing_up", "Closed_Fist": "closed_fist",
    "ILoveYou": "i_love_you",
}  # fmt: skip
_LAPTOP_CAMERA = re.compile(r"macbook|facetime|built-in", re.I)

Box = tuple[int, int, int, int]
Landmarks = list[tuple[float, float, float]]


class Hand(NamedTuple):
    """One hand from MediaPipe: the sign read from it (one of GESTURES or
    "none"), its 21 landmarks (normalised 0..1, y down) and every category's
    score by MediaPipe's name ("None", "Thumb_Up", ...)."""

    gesture: str
    landmarks: Landmarks
    scores: Mapping[str, float] | None = None


@dataclass(frozen=True)
class PersonEvent:
    kind: str  # "arrived" | "left" | "mood" | "gesture"
    value: str
    t: float


@dataclass(frozen=True)
class Reading:
    face: Box | None  # the player's face (PlayerTrack), pixels
    scores: dict[str, float]  # FER+ over FER_LABELS; empty without the model
    gesture: str  # one of GESTURES, or "none"
    hand: Landmarks | None  # normalised 0..1, y down
    t: float
    size: tuple[int, int] = (640, 480)  # the frame, pixels
    player: Box | None = None  # the face the hand was measured against (the last seen)
    hands: tuple[Hand, ...] = ()  # every hand in the frame, for the telemetry
    face_score: float | None = None  # YuNet's score of `face`
    age: tuple[float, float, float] | None = None  # AGE_BUCKETS probabilities; None: not read
    others: tuple[tuple[Box, dict[str, float]], ...] = ()  # spectators' faces and FER+ scores


def largest_face(boxes: Sequence[Box]) -> Box | None:
    return max(boxes, key=lambda b: b[2] * b[3], default=None)


def _centre(b: Box) -> tuple[float, float]:
    return b[0] + b[2] / 2, b[1] + b[3] / 2


def _near(anchor: Box, boxes: Sequence[Box], radius: float, area: tuple[float, float]) -> list[Box]:
    """Faces centred within `radius` widths of `anchor`, with an area between
    `area` times the anchor's."""
    c = _centre(anchor)
    w, a = max(anchor[2], anchor[3]), max(1, anchor[2] * anchor[3])
    return [b for b in boxes if math.dist(_centre(b), c) <= radius * w and area[0] <= b[2] * b[3] / a <= area[1]]


class PlayerTrack:
    """Which face is the player, frame to frame (pure: the time comes in).
    `seat` is where the player sat (kept while they are away). Spectators
    seen beside the player are followed frame to frame, also while the
    player is away, so a friend left alone is never taken for the player."""

    def __init__(self) -> None:
        self.seat: Box | None = None
        self.last_t = -1e9
        self._empty_since: float | None = None
        self._beside: dict[int, tuple[Box, float]] = {}  # spectator id: (last box, last seen)
        self._next_id = 0

    def pick(self, boxes: Sequence[Box], width: int, t: float) -> tuple[Box | None, list[Box]]:
        """(the player's face or None, the other faces, largest first)."""
        boxes = list(boxes)
        if not boxes:
            self._empty_since = t if self._empty_since is None else self._empty_since
            if t - self._empty_since >= LEFT_AFTER_S:
                self.seat = None  # nobody at all in view: the next face is the player
                self._beside = {}
            return None, []
        self._empty_since = None
        player, known = self._match_recent(boxes, t)
        rest = [b for b in boxes if b is not player and b not in known]
        if player is None and self.seat is not None and t - self.last_t > SPECTATOR_RECENT_S:
            player = self._follow(rest)
            rest = [b for b in rest if b is not player]
        known |= self._follow_stale(rest, t)
        if player is None and self.seat is not None and t - self.last_t >= LEFT_AFTER_S:
            free = [b for b in boxes if b not in known]  # a spectator never takes the seat
            player = self._take_seat(free) or self._lone_face(boxes, free)
        if player is None and self.seat is None:
            half = width / 2
            player = max(boxes, key=lambda b: b[2] * b[3] * (1 - CENTRE_WEIGHT * min(1.0, abs(_centre(b)[0] - half) / half)))
        if player is not None:
            self.seat, self.last_t = player, t
        # Spectators only beside a player: someone in view with the player gone is no audience.
        others = sorted((b for b in boxes if b is not player), key=lambda b: -b[2] * b[3]) if player else []
        if player is not None:
            self._add_beside(others, known, t)
        return player, others

    def _match_recent(self, faces: list[Box], t: float) -> tuple[Box | None, set[Box]]:
        """Faces to whoever was seen in the last SPECTATOR_RECENT_S (the player
        at the seat, the spectators at their last boxes), nearest pair first,
        each within TRACK_GATE and TRACK_SIZE: a friend drifting onto the seat
        stays the friend, a player leaning toward a friend stays the player."""
        anchors: list[tuple[int | None, Box]] = [
            (sid, box) for sid, (box, seen) in self._beside.items() if t - seen <= SPECTATOR_RECENT_S
        ]
        if self.seat is not None and t - self.last_t <= SPECTATOR_RECENT_S:
            anchors.append((None, self.seat))  # None: the player
        pairs = sorted(
            (math.dist(_centre(f), _centre(box)), i, j)
            for i, (_, box) in enumerate(anchors)
            for j, f in enumerate(faces)
            if _near(box, [f], TRACK_GATE, TRACK_SIZE)
        )
        player: Box | None = None
        known: set[Box] = set()
        used_a: set[int] = set()
        used_f: set[int] = set()
        for _, i, j in pairs:
            if i in used_a or j in used_f:
                continue
            used_a.add(i)
            used_f.add(j)
            sid, f = anchors[i][0], faces[j]
            if sid is None:
                player = f
            else:
                self._beside[sid] = (f, t)
                known.add(f)
        return player, known

    def _follow_stale(self, faces: list[Box], t: float) -> set[Box]:
        """Each spectator out of view longer than SPECTATOR_RECENT_S to its
        nearest gated face, never one within SEAT_RADIUS of the seat (the player
        back). Spectators are kept until nobody at all is in view."""
        known: set[Box] = set()
        for sid, (box, seen) in list(self._beside.items()):
            if t - seen <= SPECTATOR_RECENT_S:
                continue  # matched (or not) by _match_recent
            near = [f for f in _near(box, faces, TRACK_GATE, TRACK_SIZE) if f not in known]
            if self.seat is not None:
                near = [f for f in near if not _near(self.seat, [f], SEAT_RADIUS, (0.0, math.inf))]
            if near:
                f = min(near, key=lambda f: math.dist(_centre(f), _centre(box)))
                self._beside[sid] = (f, t)
                known.add(f)
        return known

    def _add_beside(self, others: list[Box], known: set[Box], t: float) -> None:
        """With the player in view: a new face beside them is a spectator; at
        most SPECTATORS_KEPT are kept, the most recently seen."""
        for f in others:
            if f not in known:
                self._beside[self._next_id] = (f, t)
                self._next_id += 1
        if len(self._beside) > SPECTATORS_KEPT:
            keep = sorted(self._beside, key=lambda k: self._beside[k][1])[-SPECTATORS_KEPT:]
            self._beside = {k: self._beside[k] for k in keep}

    def _follow(self, boxes: list[Box]) -> Box | None:
        assert self.seat is not None
        c = _centre(self.seat)
        return min(_near(self.seat, boxes, TRACK_GATE, TRACK_SIZE), key=lambda b: math.dist(_centre(b), c), default=None)

    def _lone_face(self, boxes: list[Box], free: list[Box]) -> Box | None:
        """The only face in view, of about the player's size and never a spectator."""
        assert self.seat is not None
        if len(boxes) != 1 or len(free) != 1:
            return None
        return next(iter(_near(self.seat, free, LONE_RADIUS, (SEAT_MIN_AREA, TRACK_SIZE[1]))), None)

    def _take_seat(self, boxes: list[Box]) -> Box | None:
        assert self.seat is not None
        return max(_near(self.seat, boxes, SEAT_RADIUS, (SEAT_MIN_AREA, math.inf)), key=lambda b: b[2] * b[3], default=None)


def thumb_shape(marks: Landmarks | None, size_px: tuple[int, int] = (640, 480)) -> str | None:
    """"thumbs_up" or "thumbs_down" when the 21 landmarks show one: the thumb
    tip at least THUMB_OUT hand sizes above (or below) its base and more
    vertical than sideways, and every fingertip nearer the wrist than its
    middle joint (curled), measured in pixels of a `size_px` frame. Else None."""
    if not marks or len(marks) < 21:
        return None
    sx, sy = size_px
    px = [(m[0] * sx, m[1] * sy) for m in marks]
    d = lambda a, b: math.dist(px[a], px[b])  # noqa: E731
    size = d(0, 9)
    if size <= 0:
        return None
    if any(d(tip, 0) >= d(pip, 0) for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))):
        return None  # a finger is out: not a thumb sign
    dx, dy = px[4][0] - px[2][0], px[4][1] - px[2][1]
    shape = "thumbs_up" if dy < 0 else "thumbs_down"
    if abs(dy) < THUMB_OUT[shape] * size or abs(dy) <= abs(dx):
        return None
    return shape


def palm_shape(marks: Landmarks | None, size_px: tuple[int, int] = (640, 480)) -> bool:
    """The 21 landmarks show an open palm held up: every fingertip PALM_STRAIGHT
    times farther from the wrist than its middle joint, and the middle
    fingertip PALM_UPRIGHT hand sizes above the wrist (a hand flat over the
    board, reaching, is not upright), in pixels of a `size_px` frame."""
    if not marks or len(marks) < 21:
        return False
    sx, sy = size_px
    px = [(m[0] * sx, m[1] * sy) for m in marks]
    d = lambda a, b: math.dist(px[a], px[b])  # noqa: E731
    size = d(0, 9)
    if size <= 0:
        return False
    if any(d(tip, 0) < PALM_STRAIGHT * d(pip, 0) for tip, pip in ((8, 6), (12, 10), (16, 14), (20, 18))):
        return False
    return px[0][1] - px[12][1] >= PALM_UPRIGHT * size


def choose_gesture(
    scores: Mapping[str, float], marks: Landmarks | None = None, size_px: tuple[int, int] = (640, 480)
) -> str:
    """The sign MediaPipe's categories give: a thumb the hand's shape shows
    up or down (thumb_shape) at THUMB_SHAPE_SCORE or more, when a fist or "None" is on
    top; an open palm the shape shows (palm_shape) at PALM_SHAPE_SCORE with
    "None" on top; else the top category, if it
    is one of GESTURES and scores at least GESTURE_SCORE; else the stronger
    thumb at THUMB_SCORE or more, even under "None" (audit C4); else "none"."""
    if not scores:
        return "none"
    top = max(scores, key=lambda k: scores[k])
    shape = thumb_shape(marks, size_px) if top in _THUMB_RIVALS else None
    if shape is not None:
        other_shape = "thumbs_down" if shape == "thumbs_up" else "thumbs_up"
        mine = scores.get(_THUMB_CATEGORY[shape], 0.0)
        other = scores.get(_THUMB_CATEGORY[other_shape], 0.0)
        if mine >= THUMB_SHAPE_SCORE and mine > other:  # never over the other thumb's stronger score
            return shape
    if top == "None" and scores.get("Open_Palm", 0.0) >= PALM_SHAPE_SCORE and palm_shape(marks, size_px):
        return "open_palm"
    if top in _CANNED and scores[top] >= GESTURE_SCORE:
        return _CANNED[top]
    thumb = max(("Thumb_Up", "Thumb_Down"), key=lambda k: scores.get(k, 0.0))
    return _CANNED[thumb] if scores.get(thumb, 0.0) >= THUMB_SCORE else "none"


def face_widths(hand: Landmarks, face: Box, size: tuple[int, int]) -> float:
    """From the face's centre to the wrist, in face widths."""
    x, y, w, h = face
    wx, wy = hand[0][0] * size[0], hand[0][1] * size[1]
    return math.hypot(wx - (x + w / 2), wy - (y + h / 2)) / max(w, 1)


def face_limit(gesture: str) -> float:
    """How far from the player's face a hand with this sign still counts, in face widths."""
    return PALM_FACE_MAX if gesture == "open_palm" else HAND_FACE_MAX


def hand_raised(
    hand: Landmarks, gesture: str = "none", face: Box | None = None, size: tuple[int, int] = (640, 480)
) -> bool:
    """The wrist above RAISED_Y of the frame; the open palm and the thumbs up
    above SIGN_Y with or without a face; a thumb also above the face's bottom
    edge plus one face height, when the face is known (audit C6: the frame's
    share depends on the camera's tilt). Never with the wrist below
    SIGN_FLOOR_Y: a hand low over the board is putting a cube down."""
    if not hand:
        return False
    y = hand[0][1]
    if y < RAISED_Y:
        return True
    if gesture in SIGNS_WITHOUT_FACE and y < SIGN_Y:
        return True
    return y <= SIGN_FLOOR_Y and _by_face(hand, gesture, face, size)


def at_bottom_edge(hand: Landmarks, gesture: str, face: Box | None, size: tuple[int, int]) -> bool:
    """A thumb the face alone would count, refused only by SIGN_FLOOR_Y."""
    return bool(hand) and _by_face(hand, gesture, face, size) and hand[0][1] > SIGN_FLOOR_Y


def _by_face(hand: Landmarks, gesture: str, face: Box | None, size: tuple[int, int]) -> bool:
    """A thumb's wrist above the face's bottom edge plus one face height."""
    if gesture not in THUMBS or face is None:
        return False
    _, y, _, h = face
    return hand[0][1] * size[1] < y + 2 * h


def person_camera_index(cameras: Sequence[tuple[str, str]] | None) -> int | None:
    """The laptop camera's OpenCV index: OpenCV's AVFoundation backend numbers
    the cameras in the order of their unique IDs (mac/safety_eye.attach_names)."""
    if not cameras:
        return None
    for i, (name, _) in enumerate(sorted(cameras, key=lambda c: c[1])):
        if _LAPTOP_CAMERA.search(name):
            return i
    return None


@dataclass
class _Wave:
    """Wrist swings: the wrist turns back after at least WAVE_MIN_AMPLITUDE
    of travel; WAVE_SWINGS of them within WAVE_WINDOW_S are a wave."""

    swings: list[float] = field(default_factory=list)
    extreme: float | None = None
    direction: int = 0
    quiet_until: float = 0.0

    def update(self, x: float, t: float) -> bool:
        if self.extreme is None:
            self.extreme = x
            return False
        d = x - self.extreme
        way = (d > 0) - (d < 0)
        if self.direction == 0:
            if abs(d) >= WAVE_MIN_AMPLITUDE:  # the first movement sets the way
                self.direction, self.extreme = way, x
            return False
        if way == self.direction:  # still going the same way: the swing grows
            self.extreme = x
            return False
        if abs(d) < WAVE_MIN_AMPLITUDE:
            return False
        self.direction, self.extreme = -self.direction, x  # turned back: one swing
        self.swings = [s for s in self.swings if t - s <= WAVE_WINDOW_S] + [t]
        if len(self.swings) >= WAVE_SWINGS and t >= self.quiet_until:
            self.swings, self.quiet_until = [], t + WAVE_WINDOW_S
            return True
        return False

    def reset(self) -> None:
        self.swings, self.extreme, self.direction = [], None, 0


def pick_hand(
    hands: Sequence[tuple[Any, ...]], face: Box | None, size: tuple[int, int]
) -> tuple[str, Landmarks | None]:
    """The player's hand: of MediaPipe's (gesture, landmarks, ...), the one whose
    wrist is nearest the player's face, within `face_limit` face widths (a
    bystander's raised hand does not count); with no face known, the first."""
    if not hands:
        return "none", None
    if face is None:
        return hands[0][0], hands[0][1]
    best = min(hands, key=lambda h: face_widths(h[1], face, size))
    near = face_widths(best[1], face, size) <= face_limit(best[0])
    return (best[0], best[1]) if near else ("none", None)


class _Hold:
    """A sign that must persist for `hold` seconds before it counts (as
    core.perception.Debounced), except that one frame missing it inside the
    hold does not restart it (a flickering thumb, audit C3); two in a row do,
    timed from the first. The newest frame must show the sign for it to count.
    "none" and a `strict` candidate (the open palm, which holds the arm)
    restart on any change, as Debounced does."""

    def __init__(self, hold: float, strict: Sequence[str] = ()) -> None:
        self.hold = hold
        self.strict = ("none", *strict)
        self.value = "none"
        self.candidate = "none"
        self.since = 0.0
        self._missed: tuple[str, float] | None = None  # the one frame that missed: (value, t)

    def update(self, value: str, t: float) -> str:
        if value == self.candidate:
            self._missed = None
            if self.value != value and t - self.since >= self.hold:
                self.value = value
        elif self._missed is None and self.candidate not in self.strict:
            self._missed = (value, t)
        else:
            first = self._missed
            self.candidate, self.since = value, (first[1] if first and first[0] == value else t)
            self._missed = None
        return self.value


class PersonState:
    """Readings in, events out. Pure: the time comes with each reading."""

    def __init__(self, debug: bool = False) -> None:
        self._scores: deque[dict[str, float]] = deque(maxlen=MOOD_WINDOW)
        self.present = False
        self._last_face = -1e9
        self._mood = "neutral"
        # The open palm survives one missed frame like the other signs (lab
        # 2026-12-09: a one-frame MediaPipe flicker restarted a held palm).
        self._gesture = _Hold(GESTURE_HOLD_S)
        self._face_seen: tuple[Box, float] | None = None  # the last face box and when (FACE_RECENT_S)
        self._said_gesture = "none"
        self._wave = _Wave()
        self._wrist: list[tuple[float, float]] = []  # (t, x) of the raised wrist, GESTURE_HOLD_S back
        self._moving = False
        self.debug = debug
        self.snapshot: dict[str, Any] | None = None  # with debug: what the last reading showed
        self._last_event: PersonEvent | None = None
        self._ages: list[int] = []  # confident AGE_BUCKETS indexes this arrival
        self._last_t: float | None = None  # the latest reading's time
        self._seen = False  # a player was ever in view
        self.spectators = 0  # reported (held SPECTATOR_HOLD_S)
        self._spec_now, self._spec_since = 0, -1e9
        self._spec_smiles: deque[float] = deque(maxlen=SPECTATOR_WINDOW)
        self.spectator_happy = False
        self._age_tries = 0
        self.age_done = False  # this arrival's bucket is out (or given up): read no more

    def update(self, r: Reading) -> list[PersonEvent]:
        out = self._update(r)
        if out:
            self._last_event = out[-1]
        if self.debug:
            self.snapshot = self._snapshot(r)
        return out

    def player_gone_s(self, now: float | None = None) -> float | None:
        """Seconds since the player was last in view, as of the latest reading
        or `now` if later (a stalled reader counts as gone; 0.0 in view now;
        None before any reading or player)."""
        if self._last_t is None or not self._seen:
            return None
        return max(0.0, max(self._last_t, now if now is not None else self._last_t) - self._last_face)

    def _spectator_events(self, r: Reading) -> list[PersonEvent]:
        out: list[PersonEvent] = []
        n = len(r.others)
        if n != self._spec_now:
            self._spec_now, self._spec_since = n, r.t
        if n != self.spectators and r.t - self._spec_since >= SPECTATOR_HOLD_S:
            self.spectators = n
            out.append(PersonEvent("spectators", str(n), r.t))
        if n:
            self._spec_smiles.append(max(s.get("happiness", 0.0) for _, s in r.others))
        else:
            self._spec_smiles.clear()
        full = len(self._spec_smiles) >= MOOD_MIN_READINGS
        happy = full and sum(self._spec_smiles) / len(self._spec_smiles) >= HAPPY_MIN
        if happy != self.spectator_happy and (full or not n):
            self.spectator_happy = happy
            out.append(PersonEvent("spectator_mood", "happy" if happy else "neutral", r.t))
        return out

    def _update(self, r: Reading) -> list[PersonEvent]:
        out: list[PersonEvent] = []
        self._last_t = r.t
        out += self._spectator_events(r)
        if r.face is not None:
            self._seen = True
            self._last_face = r.t
            if not self.present:
                self.present = True
                out.append(PersonEvent("arrived", "", r.t))
            if r.scores:
                self._scores.append(dict(r.scores))
                out += self._mood_event(r.t)
            if r.age is not None:
                out += self._age_event(r.age, r.t)
        elif self.present and r.t - self._last_face >= LEFT_AFTER_S:
            self.present = False
            self._scores.clear()
            self._ages, self._age_tries, self.age_done = [], 0, False  # the next face is read afresh
            self._mood = "neutral"  # whoever comes next gets their own mood event
            out.append(PersonEvent("left", "", r.t))
        out += self._gesture_events(r)
        return out

    def _age_event(self, probs: Sequence[float], t: float) -> list[PersonEvent]:
        """One face frame's AGE_BUCKETS probabilities: counted when confident;
        at AGE_READINGS the median bucket goes out, once per arrival."""
        if self.age_done:
            return []
        self._age_tries += 1
        best = max(range(len(AGE_BUCKETS)), key=lambda i: probs[i])
        if probs[best] >= AGE_MIN_CONF:
            self._ages.append(best)
        if len(self._ages) >= AGE_READINGS:
            self.age_done = True
            return [PersonEvent("age", AGE_BUCKETS[sorted(self._ages)[len(self._ages) // 2]], t)]
        if self._age_tries >= AGE_MAX_TRIES:
            self.age_done = True  # too unsure: no bucket, the style stays as it is
        return []

    def mood_average(self) -> dict[str, float]:
        """Each of MOODS averaged over the window; empty without readings."""
        n = len(self._scores)
        return {m: sum(s.get(m, 0.0) for s in self._scores) / n for m in MOODS} if n else {}

    def mood(self) -> str:
        """The sustained mood, "" with fewer than MOOD_MIN_READINGS readings:
        the strongest of the moods that reach their bar, else neutral."""
        if len(self._scores) < MOOD_MIN_READINGS:
            return ""
        avg = self.mood_average()
        found = [m for m in MOODS if self._reaches(m, avg[m])]
        return max(found, key=lambda m: avg[m]) if found else "neutral"

    def _reaches(self, mood: str, avg: float) -> bool:
        """MOOD_MIN; happiness already at HAPPY_MIN with HAPPY_SHARE smile frames."""
        if avg >= MOOD_MIN:
            return True
        if mood != "happiness" or avg < HAPPY_MIN:
            return False
        smiles = sum(s.get(mood, 0.0) >= MOOD_MIN for s in self._scores)
        return smiles >= HAPPY_SHARE * len(self._scores)

    def _mood_event(self, t: float) -> list[PersonEvent]:
        mood = self.mood()
        if not mood or mood == self._mood:
            return []
        self._mood = mood
        return [PersonEvent("mood", mood, t)]

    def _gesture_events(self, r: Reading) -> list[PersonEvent]:
        out: list[PersonEvent] = []
        raised = r.hand is not None and hand_raised(r.hand)  # RAISED_Y: the palm and the wave
        if raised and r.hand is not None:
            back = r.t - GESTURE_HOLD_S
            self._wrist = [(t, x) for t, x in self._wrist if t >= back] + [(r.t, r.hand[0][0])]
        else:
            self._wrist = []
        xs = [x for _, x in self._wrist]
        moving = self._moving = bool(xs) and max(xs) - min(xs) >= PALM_MOVE_AMPLITUDE
        face = r.player or r.face
        if face is not None:
            self._face_seen = (face, r.t)
        elif self._face_seen is not None and r.t - self._face_seen[1] <= FACE_RECENT_S:
            face = self._face_seen[0]  # the hand may hide the face it belongs to
        sign_raised = r.hand is not None and hand_raised(r.hand, r.gesture, face, r.size)
        g = r.gesture if sign_raised and r.gesture in GESTURES else "none"
        if g == "open_palm" and moving:
            g = "none"  # MediaPipe calls a waving hand an open palm: a wave is not a hold
        held = self._gesture.update(g, r.t)
        if held != self._said_gesture:
            if held != "none" or self._said_gesture != "none":
                out.append(PersonEvent("gesture", str(held), r.t))
            self._said_gesture = str(held)
        if raised and r.hand is not None:
            if self._wave.update(r.hand[0][0], r.t):
                out.append(PersonEvent("gesture", "wave", r.t))
        else:
            self._wave.reset()
        return out

    # telemetry

    def _why(self, r: Reading, h: Hand, picked: bool, widths: float | None, raised: bool) -> str:
        """Why a hand's sign does not count now ("" when it does)."""
        if not picked:
            far = widths is not None and widths > face_limit(h.gesture)
            return "too far from the face" if far else "another hand is nearer"
        if r.gesture not in GESTURES:
            return "low score"
        if not raised:
            edge = at_bottom_edge(h.landmarks, h.gesture, r.player or r.face, r.size)
            return "low (bottom edge)" if edge else "not raised"
        if r.gesture == "open_palm" and self._moving:
            return "moving (a wave)"
        return "" if self._said_gesture == r.gesture else "flicker"

    def _hand_snapshot(self, r: Reading) -> list[dict[str, Any]]:
        hands = [Hand(*h) for h in r.hands] or ([Hand(r.gesture, r.hand)] if r.hand else [])
        same = [h.landmarks is r.hand for h in hands]
        equal = [r.hand is not None and h.landmarks == r.hand for h in hands]
        picked = same.index(True) if any(same) else (equal.index(True) if any(equal) else -1)
        face = r.player or r.face
        out: list[dict[str, Any]] = []
        for i, h in enumerate(hands):
            scores = dict(h.scores or {})
            top = max(scores, key=lambda k: scores[k]) if scores else h.gesture
            widths = face_widths(h.landmarks, face, r.size) if face is not None else None
            raised = hand_raised(h.landmarks, h.gesture, face, r.size)
            why = self._why(r, h, i == picked, widths, raised)
            out.append({
                "gesture": top, "score": _r2(scores.get(top)),
                "thumb_up": _r2(scores.get("Thumb_Up")), "thumb_down": _r2(scores.get("Thumb_Down")),
                "shape": thumb_shape(h.landmarks, r.size) or "-",
                "sign": h.gesture, "wrist": [round(h.landmarks[0][0], 3), round(h.landmarks[0][1], 3)],
                "raised": raised, "face_widths": _r2(widths), "counted": why == "", "why": why,
            })  # fmt: skip
        return out

    def _snapshot(self, r: Reading) -> dict[str, Any]:
        """The last reading as a small JSON-able dict (the debug telemetry)."""
        fer = sorted(r.scores.items(), key=lambda kv: -kv[1])[:3]
        ev = self._last_event
        return {
            "t": round(r.t, 2),
            "frame": [int(r.size[0]), int(r.size[1])],
            "face": None if r.face is None else {"px": int(r.face[2]), "score": _r2(r.face_score)},
            "hands": self._hand_snapshot(r),
            "fer": [[k, round(float(v), 2)] for k, v in fer],
            "mood": {"now": self.mood(), "said": self._mood,
                     "avg": {m: round(v, 2) for m, v in self.mood_average().items()}},
            "held": self._said_gesture,
            "spectators": len(r.others),
            "candidate": [self._gesture.candidate, round(max(0.0, r.t - self._gesture.since), 2)],
            "event": None if ev is None else {"kind": ev.kind, "value": ev.value, "t": round(ev.t, 2)},
        }  # fmt: skip


def _r2(v: float | None) -> float | None:
    return None if v is None else round(float(v), 2)


def _dot(v: float | None) -> str:
    """0.43 -> ".43" (a score in the debug line); None -> "-"."""
    return "-" if v is None else f"{v:.2f}".removeprefix("0")


def format_telemetry(d: Mapping[str, Any]) -> str:
    """The telemetry on one line, for the terminal."""
    parts = [f"{d['frame'][0]}x{d['frame'][1]}"]
    face = d.get("face")
    parts.append(f"face {face['px']}px {_dot(face.get('score'))}" if face else "no face")
    for h in d.get("hands") or []:
        x, y = h["wrist"]
        widths = h.get("face_widths")
        parts.append(
            f"hand {h['gesture']} {_dot(h.get('score'))} (up {_dot(h.get('thumb_up'))}"
            f" down {_dot(h.get('thumb_down'))} shape {h.get('shape', '-')}) at {x:.2f},{y:.2f}"
            f" {'raised' if h.get('raised') else 'low'} {'-' if widths is None else f'{widths:.1f}'}w:"
            f" {h.get('why') or 'counts'}"
        )
    if d.get("fer"):
        parts.append("fer " + " ".join(f"{k} {_dot(v)}" for k, v in d["fer"]))
    mood = d.get("mood") or {}
    avg = mood.get("avg") or {}
    best = max(avg, key=lambda m: avg[m]) if avg else None
    parts.append(f"mood {mood.get('now') or '-'}" + (f" ({best} {_dot(avg[best])})" if best else ""))
    parts.append(f"held {d.get('held', 'none')}")
    ev = d.get("event")
    if ev:
        parts.append(f"last {ev['kind']} {ev['value']}".rstrip())
    return " | ".join(parts)


# models


def load_yunet(path: Path) -> Callable[[np.ndarray], list[tuple[float, ...]]] | None:
    """YuNet: frame -> [(x, y, w, h, score)], pixels."""
    if not path.exists():
        return None
    import cv2

    det = cv2.FaceDetectorYN.create(str(path), "", (320, 320), FACE_SCORE, 0.3, 50)

    def faces(frame: np.ndarray) -> list[tuple[float, ...]]:
        det.setInputSize((frame.shape[1], frame.shape[0]))
        _, found = det.detect(frame)
        if found is None:
            return []
        return [(int(f[0]), int(f[1]), int(f[2]), int(f[3]), float(f[14])) for f in found]

    return faces


def load_ferplus(path: Path) -> Callable[[np.ndarray], dict[str, float]] | None:
    """FER+ on a grey face crop: 64x64, softmax over FER_LABELS."""
    if not path.exists():
        return None
    import cv2

    net = cv2.dnn.readNetFromONNX(str(path))

    def scores(grey_face: np.ndarray) -> dict[str, float]:
        face = cv2.resize(grey_face, (64, 64)).astype(np.float32)
        net.setInput(face.reshape(1, 1, 64, 64))
        x = net.forward().flatten()
        e = np.exp(x - x.max())
        p = e / e.sum()
        return {label: float(v) for label, v in zip(FER_LABELS, p, strict=True)}

    return scores


def fold_age(p: Sequence[float]) -> tuple[float, float, float]:
    """The age net's eight range probabilities as AGE_BUCKETS probabilities."""
    out = [0.0, 0.0, 0.0]
    for i, v in enumerate(p[: len(AGE_FOLD)]):
        out[AGE_FOLD[i]] += float(v)
    total = sum(out) or 1.0
    return (out[0] / total, out[1] / total, out[2] / total)


def age_crop(frame: np.ndarray, face: Box) -> np.ndarray:
    """The face box grown to a square on its shorter side, inside the frame."""
    x, y, w, h = face
    side = max(w, h)
    x, y = x - (side - w) // 2, y - (side - h) // 2
    H, W = frame.shape[:2]  # noqa: N806
    return frame[max(0, y) : min(H, y + side), max(0, x) : min(W, x + side)]


def softmax_if_needed(x: np.ndarray) -> np.ndarray:
    """Probabilities as they are; scores (negative, or not summing to 1) softmaxed."""
    if x.min() >= 0.0 and abs(float(x.sum()) - 1.0) < 1e-3:
        return x
    e = np.exp(x - x.max())
    return e / e.sum()


def load_age(
    path: Path, log: Callable[[str], None] = print
) -> Callable[[np.ndarray], tuple[float, float, float]] | None:
    """The optional age net on a BGR face crop -> AGE_BUCKETS probabilities;
    None without the file or when it does not load (said once): never the reader's end."""
    if not path.exists():
        return None
    import cv2

    try:
        net = cv2.dnn.readNetFromONNX(str(path))
    except Exception as err:
        log(f"person reader: age model {path.name} did not load ({err!r}); styles start normal")
        return None

    def probs(face_bgr: np.ndarray) -> tuple[float, float, float]:
        rgb = cv2.resize(cv2.cvtColor(face_bgr, cv2.COLOR_BGR2RGB), (224, 224)).astype(np.float32)
        net.setInput((rgb - np.asarray(AGE_MEAN, np.float32)).transpose(2, 0, 1)[None])
        return fold_age(softmax_if_needed(np.asarray(net.forward(), np.float32).flatten()).tolist())

    return probs


@contextmanager
def quiet_stderr() -> Iterator[None]:
    """fd 2 into a temporary file for the body, always put back: MediaPipe's C++
    logs go straight to fd 2, past sys.stderr. On success what was written is
    dropped; on an error it comes back (the reason a model failed). The whole
    process goes quiet (other threads' stderr too), so only around short calls;
    a hard abort inside still dies without its message."""
    sys.stderr.flush()
    saved = os.dup(2)
    with tempfile.TemporaryFile() as cap:
        try:
            os.dup2(cap.fileno(), 2)
            yield
        except BaseException:
            sys.stderr.flush()  # Python's half lines from inside are captured too
            os.dup2(saved, 2)
            cap.seek(0)
            text = cap.read()[-4000:]
            if text:
                os.write(2, text if text.endswith(b"\n") else text + b"\n")
            raise
        finally:
            sys.stderr.flush()
            os.dup2(saved, 2)
            os.close(saved)


class _Hands:
    """MediaPipe's gesture recognizer in video mode: frame -> [Hand]."""

    def __init__(self, rec: Any, image: Callable[[np.ndarray], Any]) -> None:
        self.rec, self.image, self.last_ms = rec, image, -1

    def __call__(self, rgb: np.ndarray, t: float) -> list[Hand]:
        ms = max(int(t * 1000), self.last_ms + 1)  # video mode needs rising stamps
        self.last_ms = ms
        # The first call prints one "W0000 ... landmark_projection_calculator.cc" line.
        # Left: quieting fd 2 here, in the reader thread, would swallow other threads' stderr.
        res = self.rec.recognize_for_video(self.image(rgb), ms)
        out: list[Hand] = []
        gestures = res.gestures or []
        for i, marks in enumerate(res.hand_landmarks or []):
            cats = gestures[i] if i < len(gestures) else []
            scores: dict[str, float] = {}
            for c in cats:  # every category (load_hands asks for all)
                scores[c.category_name] = max(float(c.score), scores.get(c.category_name, 0.0))
            pts = [(p.x, p.y, p.z) for p in marks]
            out.append(Hand(choose_gesture(scores, pts, (int(rgb.shape[1]), int(rgb.shape[0]))), pts, scores))
        return out

    def close(self) -> None:
        """Close it while Python still runs (its __del__ fails at shutdown)."""
        with quiet_stderr():  # four LiteRT "DestroyAccelerator" lines
            self.rec.close()


def load_hands(path: Path) -> _Hands | None:
    """MediaPipe's gesture recognizer (video mode): (gesture, landmarks)."""
    if not path.exists():
        return None
    try:
        import mediapipe as mp
        from mediapipe.tasks.python import BaseOptions
        from mediapipe.tasks.python import vision as mpv
        from mediapipe.tasks.python.components.processors.classifier_options import (
            ClassifierOptions,
        )
    except ImportError:
        return None
    # About 18 C++ INFO lines (absl, LiteRT, TFLite) on every start: only fd 2 to /dev/null
    # stops them; GLOG_minloglevel and TF_CPP_MIN_LOG_LEVEL do nothing in mediapipe 1.2.3.
    # A broken model still raises, the reason in the error (lab_start.py reports it).
    with quiet_stderr():
        rec = mpv.GestureRecognizer.create_from_options(
            mpv.GestureRecognizerOptions(
                base_options=BaseOptions(model_asset_path=str(path)),
                running_mode=mpv.RunningMode.VIDEO,
                num_hands=2,  # the player's and maybe a bystander's: pick_hand keeps the player's
                # every category with its score, not only the top one (choose_gesture, telemetry)
                canned_gesture_classifier_options=ClassifierOptions(max_results=-1, score_threshold=0.0),
            )
        )
    return _Hands(rec, lambda rgb: mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))


# reader


HANDS_REBUILD_S = 2.0  # a broken MediaPipe graph is rebuilt at most this often


class PersonReader:
    """The laptop camera in a thread: Readings -> PersonState -> events.
    A missing model only switches its part off; no camera means no events."""

    def __init__(
        self,
        index: int,
        models: Path = MODELS,
        log: Callable[[str], None] = print,
        cap: Any = None,
        debug: bool = False,
        age: bool = True,
        age_models: Path = AGE_MODELS,
    ) -> None:
        from mac.safety_eye import CameraThread

        self.faces = load_yunet(models / "yunet.onnx")
        self.emotion = load_ferplus(models / "emotion.onnx")
        self.hands = load_hands(models / "gesture_recognizer.task")
        self._hands_path = models / "gesture_recognizer.task"
        self._hands_rebuilt_at = -1e9
        self.age = load_age(age_models / AGE_MODEL, log) if age else None  # optional: never listed as missing
        missing = [n for n, f in (("faces", self.faces), ("mood", self.emotion),
                                  ("gestures", self.hands)) if f is None]  # fmt: skip
        if missing:
            log(f"person reader: no {', '.join(missing)} (models in {models}: infra/tools/fetch_models.sh)")
        self.log = log
        self.debug = debug
        self.state = PersonState(debug=debug)
        self._logged_t = -1e9
        self.track = PlayerTrack()
        self._face: Box | None = None  # the last face seen and when: a raised palm may hide it
        self._face_t = -1e9
        self._failed = False
        self._events: queue.Queue[PersonEvent] = queue.Queue()
        self._stop = threading.Event()
        self.cam = CameraThread(index, (640, 480), cap=cap)
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    @property
    def present(self) -> bool:
        return self.state.present

    def player_gone_s(self) -> float | None:
        """Seconds the player has been out of view (PersonState.player_gone_s),
        counted to now: a reader that stopped reading says gone, never here."""
        return self.state.player_gone_s(time.monotonic())

    def telemetry(self) -> dict[str, Any] | None:
        """With debug, what the latest frame showed (PersonState._snapshot); else None."""
        return self.state.snapshot if self.debug else None

    def reading(self, frame: np.ndarray, t: float) -> Reading:
        import cv2

        found = self.faces(frame) if self.faces is not None else []
        boxes = {(int(f[0]), int(f[1]), int(f[2]), int(f[3])): (float(f[4]) if len(f) > 4 else None) for f in found}
        face, spectators = self.track.pick(list(boxes), int(frame.shape[1]), t)
        face_score = boxes.get(face) if face is not None else None
        if face is not None:
            self._face, self._face_t = face, t
        player = face if face is not None else (self._face if t - self._face_t < LEFT_AFTER_S else None)
        scores: dict[str, float] = {}
        def fer(box: Box) -> dict[str, float]:
            x, y, w, h = box
            crop = frame[max(0, y) : y + h, max(0, x) : x + w]
            return self.emotion(cv2.cvtColor(crop, cv2.COLOR_BGR2GRAY)) if crop.size and self.emotion else {}

        if face is not None and self.emotion is not None:
            scores = fer(face)
        others = tuple((b, fer(b)) for b in spectators[:SPECTATORS_MAX])
        age = None
        if face is not None and self.age is not None and not self.state.age_done:
            crop = age_crop(frame, face)
            if crop.size:
                try:
                    age = self.age(crop)
                except Exception as err:
                    self.age = None
                    self.log(f"person reader: age model failed ({err!r}); off, styles start normal")
        size = (int(frame.shape[1]), int(frame.shape[0]))
        gesture, hand = ("none", None)
        hands: tuple[Hand, ...] = ()
        if self.hands is not None:
            hands = tuple(Hand(*h) for h in self.hands(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), t))
            gesture, hand = pick_hand(hands, player, size)
        return Reading(face, scores, gesture, hand, t, size, player, hands, face_score, age, others)

    def read_frame(self, frame: np.ndarray, t: float) -> None:
        """One frame: its Reading, its events queued; a failing model reads as nobody."""
        try:
            reading = self.reading(frame, t)
        except Exception as err:
            if not self._failed:
                self._failed = True
                self.log(f"person reader: {err!r}; reads as nobody in view")
            # MediaPipe's graph stays broken after "Packet isn't the sole owner"
            # (lab 2026-12-12: nobody in view for the rest of the run): rebuilt,
            # at most every HANDS_REBUILD_S.
            path = getattr(self, "_hands_path", None)
            if path is not None and "CalculatorGraph" in str(err) and t - getattr(self, "_hands_rebuilt_at", -1e9) >= HANDS_REBUILD_S:
                self._hands_rebuilt_at = t
                self.hands = load_hands(path)
                self._failed = False
                self.log("person reader: hand gestures rebuilt after a MediaPipe error")
            reading = Reading(None, {}, "none", None, t)  # held gestures end, as with no camera
        self._feed(reading)

    def _feed(self, reading: Reading) -> None:
        for ev in self.state.update(reading):
            self._events.put(ev)
        snap = self.state.snapshot
        if self.debug and snap is not None and reading.t - self._logged_t >= DEBUG_LOG_S:
            self._logged_t = reading.t
            self.log(DEBUG_PREFIX + format_telemetry(snap))

    def _run(self) -> None:
        last = None
        while not self._stop.is_set():
            t0 = time.monotonic()
            frame = self.cam.latest()
            if frame is not None and frame is not last:
                last = frame
                self.read_frame(frame, t0)
            elif frame is None:
                self._feed(Reading(None, {}, "none", None, t0))  # no camera: the person counts as gone
            self._stop.wait(max(0.0, 1 / READ_HZ - (time.monotonic() - t0)))

    def poll(self) -> list[PersonEvent]:
        out: list[PersonEvent] = []
        while not self._events.empty():
            out.append(self._events.get())
        return out

    def stop(self) -> None:
        self._stop.set()
        self._thread.join(timeout=2.0)
        self.cam.stop()
        if self.hands is not None:
            self.hands.close()
