"""infra/tools/gesture.py: the URScript it sends and the checks before it."""

import argparse
import math
import re

import gesture
import pytest
from conftest import FakeController

from core import emote, ur3e
from core import urscript as us


@pytest.mark.parametrize("name", sorted(emote.GESTURES))
def test_urscript_moves_through_the_gesture_at_its_speed(name: str) -> None:
    prog = gesture.urscript(name)
    moves = re.findall(
        r"movej\(\[([^\]]+)\], a=([0-9.]+), v=([0-9.]+), r=([0-9.]+)\)", prog
    )
    assert len(moves) == len(emote.GESTURES[name].offsets)
    for (joints, _, v, _), q, want in zip(
        moves, emote.waypoints(name), gesture.speeds(name), strict=True
    ):
        assert [float(x) for x in joints.split(",")] == pytest.approx(
            [math.radians(a) for a in q], abs=1e-6
        )
        assert float(v) == pytest.approx(want, abs=1e-4)
        assert float(v) <= us.WRIST_SPEED + 1e-4
    assert float(moves[-1][3]) == 0.0
    last = [float(x) for x in moves[-1][0].split(",")]
    assert last == pytest.approx([math.radians(a) for a in ur3e.HOME_DEG], abs=1e-6)


def test_run_refuses_without_both_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []
    monkeypatch.setattr(
        gesture.P, "_ssh", lambda script, timeout=60: sent.append(script) or ""
    )
    with pytest.raises(SystemExit, match="refusing"):
        gesture.cmd_run(
            argparse.Namespace(name="nod", execute=True, estop_confirmed=False)
        )
    assert sent == []


def test_run_refuses_a_gesture_that_fails_its_checks(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setitem(
        emote.GESTURES, "wild", emote.Gesture("x", (emote._o(pan=60), emote.HOME), 0.1)
    )
    with pytest.raises(SystemExit, match="beyond the limit"):
        gesture.cmd_run(
            argparse.Namespace(name="wild", execute=True, estop_confirmed=True)
        )


def run_args(name: str) -> argparse.Namespace:
    return argparse.Namespace(name=name, execute=True, estop_confirmed=True)


def test_a_gesture_that_passes_home_midway_is_not_done_early(
    fake: FakeController,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    there_and_back = (emote._o(pan=5), emote.HOME, emote._o(pan=5), emote.HOME)
    monkeypatch.setitem(
        emote.GESTURES, "twice", emote.Gesture("x", there_and_back, 0.1)
    )
    fake.dwell = 0.2
    assert gesture.cmd_run(run_args("twice")) == 0
    assert fake.visited == 4


def test_a_gesture_that_never_starts_is_halted(
    fake: FakeController,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake.frozen = True
    monkeypatch.setattr(gesture.P, "MOVE_SLACK_S", 0.0)
    monkeypatch.setattr(gesture, "duration", lambda name: 0.3)
    with pytest.raises(SystemExit, match="Sent stopj"):
        gesture.cmd_run(run_args("nod"))
    assert "stopj(" in fake.programs[-1]


def test_a_real_gesture_runs_to_the_end(
    fake: FakeController,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake.dwell = 0.1
    assert gesture.cmd_run(run_args("nod")) == 0
    assert fake.visited == len(emote.GESTURES["nod"].offsets)


def demo_args(execute: bool = True, estop: bool = True) -> argparse.Namespace:
    return argparse.Namespace(execute=execute, estop_confirmed=estop)


def test_demo_runs_slowest_first() -> None:
    order = gesture.demo_order()
    assert sorted(order) == sorted(emote.GESTURES)
    fractions = [emote.GESTURES[n].fraction for n in order]
    assert fractions == sorted(fractions)


def test_demo_refuses_without_both_flags(monkeypatch: pytest.MonkeyPatch) -> None:
    sent: list[str] = []
    monkeypatch.setattr(
        gesture.P, "_ssh", lambda script, timeout=60: sent.append(script) or ""
    )
    monkeypatch.setattr("builtins.input", lambda _: pytest.fail("asked before flags"))
    with pytest.raises(SystemExit, match="refusing"):
        gesture.cmd_demo(demo_args(estop=False))
    assert sent == []


def test_demo_stops_at_the_first_answer_that_is_not_yes(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    answers = iter(["yes", "no"])
    monkeypatch.setattr("builtins.input", lambda _: next(answers))
    fake.dwell = 0.02
    assert gesture.cmd_demo(demo_args()) == 1
    moves = [p for p in fake.programs if "movej" in p]
    assert len(moves) == 1
    assert len(re.findall("movej", moves[0])) == len(
        emote.GESTURES[gesture.demo_order()[0]].offsets
    )


def test_demo_plays_every_gesture_after_yes(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    fake.dwell = 0.02
    assert gesture.cmd_demo(demo_args()) == 0
    assert len([p for p in fake.programs if "movej" in p]) == len(emote.GESTURES)


@pytest.mark.parametrize("name", sorted(emote.GESTURES))
def test_duration_covers_the_acceleration_ramp(name: str) -> None:
    # A triangle profile at ACCEL is the fastest any segment can be.
    prev, floor = ur3e.HOME_DEG, 0.0
    for q in emote.waypoints(name):
        d = math.radians(max(abs(a - b) for a, b in zip(prev, q, strict=True)))
        floor += 2 * math.sqrt(d / gesture.ACCEL)
        prev = q
    assert gesture.duration(name) >= floor - 1e-9


def test_demo_needs_no_board_or_cube(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    gesture.P.STATE.unlink()  # no touch-offs, no supply: nothing but the arm
    monkeypatch.setattr("builtins.input", lambda _: "yes")
    fake.dwell = 0.02
    assert gesture.cmd_demo(demo_args()) == 0


@pytest.mark.parametrize("name", sorted(emote.GESTURES))
def test_gestures_stop_on_every_waypoint(name: str) -> None:
    # The NUC run checks each waypoint within 1 degree, in order. A blend sized
    # by flange distance would let a wrist 3 swing turn back degrees early.
    radii = re.findall(r"r=([0-9.]+)\)", gesture.urscript(name))
    assert radii and all(float(r) == 0.0 for r in radii)


def test_hri_speed_scale_slows_gestures(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setenv("HRI_SPEED_SCALE", "0.25")
    fake.dwell = 0.02
    assert gesture.cmd_run(run_args("shake")) == 0
    prog = next(p for p in fake.programs if "movej" in p)
    full = re.search(r"a=([0-9.]+), v=([0-9.]+)", gesture.urscript("shake"))
    slow = re.search(r"a=([0-9.]+), v=([0-9.]+)", prog)
    assert full and slow
    assert float(slow[1]) == pytest.approx(float(full[1]) * 0.25, abs=1e-4)
    assert float(slow[2]) == pytest.approx(float(full[2]) * 0.25, abs=1e-4)


@pytest.mark.parametrize("name", sorted(emote.GESTURES))
def test_every_gesture_gets_home_on_the_fake_arm(
    name: str, fake: FakeController
) -> None:
    fake.dwell = 0.02
    assert gesture.cmd_run(run_args(name)) == 0
