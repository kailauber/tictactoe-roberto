"""Gestures move the real arm near people, so every one is checked."""

import math
import random

import pytest

from core import emote, trajectory, ur3e


@pytest.mark.parametrize("name", sorted(emote.GESTURES))
def test_every_gesture_is_safe(name: str) -> None:
    assert emote.problems(name) == []


@pytest.mark.parametrize("name", sorted(emote.GESTURES))
def test_every_gesture_ends_at_home_under_the_speed_cap(name: str) -> None:
    wps = emote.waypoints(name)
    assert wps[-1] == ur3e.HOME_DEG
    pts = trajectory.timed(ur3e.HOME_DEG, wps, emote.GESTURES[name].fraction)
    assert trajectory.peak_speed(ur3e.HOME_DEG, pts) <= trajectory.cap() + 1e-9


def test_every_event_names_a_gesture() -> None:
    assert set(emote.GESTURE_OF.values()) <= set(emote.GESTURES)


def test_a_gesture_beyond_the_limits_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    wild = emote.Gesture("too far", (emote._o(pan=60), emote.HOME), 0.1)
    monkeypatch.setitem(emote.GESTURES, "wild", wild)
    assert any("beyond the limit" in p for p in emote.problems("wild"))


def test_a_gesture_toward_the_wall_is_caught() -> None:
    # Inside the limits, but from a home turned 70 deg it reaches the wall.
    home = (70.0, -90.0, 0.0, -90.0, 0.0, 0.0)
    assert any("wall" in p for p in emote.problems("ragequit", home))


def test_a_gesture_that_does_not_return_home_is_caught(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        emote.GESTURES, "stuck", emote.Gesture("x", (emote._o(pan=5),), 0.1)
    )
    assert "does not end at home" in emote.problems("stuck")


def test_calm_gestures_are_slower_than_excited_ones() -> None:
    g = emote.GESTURES
    assert g["ready"].fraction < g["nod"].fraction < g["celebrate"].fraction
    assert g["bow"].fraction < g["nod"].fraction


def test_outcomes_map_to_gestures() -> None:
    assert emote.gesture_for("game_over", True, "O", robot="O") == "celebrate"
    assert emote.gesture_for("game_over", True, "X", robot="O") == "bow"
    assert emote.gesture_for("game_over", True, None, robot="O") == "bow"
    assert emote.gesture_for("rejected", False, None, robot="O") == "shake"
    assert emote.gesture_for("move", True, None, robot="O") is None


def test_the_outcome_table() -> None:
    assert emote.GESTURE_OF["robot_won"] == "celebrate"
    assert emote.GESTURE_OF["human_won"] == "bow"
    assert emote.GESTURE_OF["draw"] == "bow"
    assert emote.GESTURE_OF["human_moved"] == "nod"


@pytest.mark.parametrize("name", sorted(emote.GESTURES))
def test_no_gesture_reaches_further_toward_the_person_than_home(name: str) -> None:
    # The person and the board are on the -Y side; bold is sideways, not at them.
    home_y = ur3e.tip(ur3e.HOME_DEG)[1]
    prev = ur3e.HOME_DEG
    for q in emote.waypoints(name):
        for i in range(21):
            p = tuple(a + (b - a) * i / 20 for a, b in zip(prev, q, strict=True))
            assert ur3e.tip(p)[1] >= home_y - 0.01
            assert ur3e.flange(p)[1] >= ur3e.flange(ur3e.HOME_DEG)[1] - 0.01
        prev = q


@pytest.mark.parametrize("name", ["mad", "sad", "shrug"])
def test_the_new_expressions_are_registered_and_safe(name: str) -> None:
    assert name in emote.GESTURES and emote.problems(name) == []


def test_every_gesture_has_a_screen_mood() -> None:
    assert set(emote.MOOD_OF) == set(emote.GESTURES)
    assert set(emote.MOOD_OF.values()) <= set(emote.MOODS)
    assert emote.MOOD_OF["mad"] == "mad" and emote.MOOD_OF["sad"] == "sad"
    assert emote.MOOD_OF["celebrate"] == "happy" and emote.MOOD_OF["shrug"] == "confused"


def test_mad_is_sharp_and_stays_in_the_wrist() -> None:
    g = emote.GESTURES["mad"]
    assert g.fraction >= 0.8
    assert all(off[:3] == (0.0, 0.0, 0.0) for off in g.offsets)  # pan, shoulder, elbow still


# How a gesture looks from the player's seat (on -Y, facing the arm along +Y):
# the tool Z axis is where the "head" points. At home it points straight at
# the player, (0, -1, 0). Its elevation (asin of its z) is the pitch the player
# sees, its azimuth (atan2(x, -y)) the yaw; a turn about tool Z itself is a
# roll, a head tilt. movej follows the straight joint line, so sample that.
def _look(q: tuple[float, ...]) -> tuple[float, float]:
    x, y, z = ur3e.tool_z(q)
    pitch = math.degrees(math.asin(max(-1.0, min(1.0, z))))
    return pitch, math.degrees(math.atan2(x, -y))


def _path(name: str, steps: int = 40) -> list[tuple[float, ...]]:
    out = []
    prev = ur3e.HOME_DEG
    for q in emote.waypoints(name):
        for i in range(steps + 1):
            out.append(tuple(a + (b - a) * i / steps for a, b in zip(prev, q, strict=True)))
        prev = q
    return out


def test_the_nod_pitches_the_head_as_the_player_sees_it() -> None:
    pts = _path("nod")
    pitch = [_look(p)[0] for p in pts]
    yaw = [_look(p)[1] for p in pts]
    swing = max(pitch) - min(pitch)
    assert swing >= 20.0  # a clear down-and-up
    assert max(abs(y) for y in yaw) <= 0.2 * swing  # pitch-dominant, not a turn
    tips = [ur3e.tip(p) for p in pts]
    up = max(t[2] for t in tips) - min(t[2] for t in tips)
    side = max(t[0] for t in tips) - min(t[0] for t in tips)
    assert up >= 0.12 and up >= 2 * side  # the gripper tip bobs, not slides


def test_the_nod_rolls_first_then_bobs_twice() -> None:
    looks = [_look(q)[0] for q in emote.waypoints("nod")]
    assert abs(looks[0]) < 1.0  # the roll alone: no pitch yet
    assert emote.GESTURES["nod"].offsets[0][3] != 0.0  # wrist 1 tilts wrist 2's axis
    downs = [i for i, p in enumerate(looks) if p <= -15.0]
    assert len(downs) == 2 and any(looks[i] >= 0.0 for i in range(downs[0], downs[1]))


def test_the_bold_shake_and_the_bow_stay_as_they_were() -> None:
    assert emote.GESTURES["shake"].offsets[0] == emote._o(pan=35, w1=-15, w2=25)
    assert emote.GESTURES["shake"].fraction == 1.0
    assert emote.GESTURES["bow"].offsets == (emote._o(w1=-35), emote.HOME)
    assert emote.GESTURE_OF["illegal"] == "shake"


def _peak(name: str) -> float:
    return max(abs(v) for off in emote.GESTURES[name].offsets for v in off)


def _reach(name: str) -> float:
    home = ur3e.tip(ur3e.HOME_DEG)
    return max(math.dist(ur3e.tip(p), home) for p in _path(name))


def test_no_is_a_gentle_headshake_led_by_the_wrist() -> None:
    g, shake = emote.GESTURES["no"], emote.GESTURES["shake"]
    looks = [_look(p) for p in _path("no")]
    pitch = max(abs(p) for p, _ in looks)
    yaw = [y for _, y in looks]
    assert min(yaw) <= -20.0 and max(yaw) >= 20.0  # both ways, like a head
    assert pitch <= 0.2 * max(abs(y) for y in yaw)  # yaw-dominant
    assert all(off[:3] == (0.0, 0.0, 0.0) for off in g.offsets)  # arm stays home
    assert all(abs(off[4]) == max(map(abs, off)) for off in g.offsets)  # wrist 2 leads
    assert sum(1 for off in g.offsets if off[4]) >= 3  # a shake, not a glance
    # Smaller and slower than the bold whole-arm shake.
    assert _peak("no") < _peak("shake")
    assert _reach("no") < 0.5 * _reach("shake")
    assert g.fraction < shake.fraction
    assert emote.MOOD_OF["no"] == "idle"


def test_outcome_pools_name_real_gestures_and_keep_bold_ones_apart() -> None:
    for event, (gentle, bold) in emote.OUTCOME_GESTURES.items():
        assert set(gentle) | set(bold) <= set(emote.GESTURES), event
    assert emote.pick_outcome("cheat", None, random.Random(0)) is None  # no flag: no motion
    assert emote.pick_outcome("illegal", "shake", random.Random(0)) is None
    assert emote.pick_outcome("robot_won", None, random.Random(0)) == "celebrate"  # the default first
    assert emote.pick_outcome("cheat", None, random.Random(0), bold=True) == "rage"


@pytest.mark.parametrize("event", sorted(emote.OUTCOME_GESTURES))
def test_an_outcome_never_repeats_its_last_gesture(event: str) -> None:
    rng, last, seen = random.Random(3), None, set()
    for _ in range(40):
        g = emote.pick_outcome(event, last, rng, bold=True)
        assert g is not None and g != last
        seen.add(g)
        last = g
    gentle, bold = emote.OUTCOME_GESTURES[event]
    assert seen == set(gentle) | set(bold)  # every one gets its turn
    for _ in range(40):  # gentle only: the bold ones never come
        last = emote.pick_outcome(event, last, rng) or last
        assert last not in bold or not gentle
