"""Every gesture, as the fake controller receives it, at every HRI_SPEED_SCALE:
it passes urscript's self-check, ends exactly at home, and no joint, sampled
along movej's trapezoid profile, goes faster than its cap."""

import argparse
import math

import gesture
import pytest
from conftest import FakeController

from core import emote, trajectory, ur3e
from core import urscript as us

SCALES = (0.25, 0.5, 1.0)
DT = 0.001  # s


def sent(fake: FakeController, name: str, scale: float, mp: pytest.MonkeyPatch) -> str:
    mp.setenv("HRI_SPEED_SCALE", str(scale))
    fake.dwell = 0.01
    args = argparse.Namespace(name=name, execute=True, estop_confirmed=True)
    assert gesture.cmd_run(args) == 0
    progs = [p for p in fake.programs if "movej" in p]
    assert len(progs) == 1
    return progs[0]


def peaks(start: emote.Joints, moves: tuple[us.MoveJ, ...]) -> tuple[float, float]:
    """Fastest base/shoulder/elbow and fastest wrist speed, rad/s, sampled every
    DT along each movej: the leading joint ramps at a up to v (or a triangle),
    the others follow in proportion and arrive with it."""
    big = wrist = 0.0
    prev = start
    for m in moves:
        d = [math.radians(b - a) for a, b in zip(prev, m.q, strict=True)]
        lead = max(abs(x) for x in d)
        if lead:
            top = min(m.v, math.sqrt(m.a * lead))  # a triangle never reaches v
            ramp = top / m.a
            total = 2 * ramp + (lead - top * ramp) / top
            for k in range(int(total / DT) + 2):
                t = min(k * DT, total)
                s = min(top, m.a * t, m.a * (total - t))
                big = max(big, *(abs(x) / lead * s for x in d[:3]))
                wrist = max(wrist, *(abs(x) / lead * s for x in d[3:]))
        prev = m.q
    return big, wrist


@pytest.mark.parametrize("scale", SCALES)
@pytest.mark.parametrize("name", sorted(emote.GESTURES))
def test_gesture_as_sent_is_checked_ends_home_and_stays_under_the_cap(
    name: str, scale: float, fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    prog = sent(fake, name, scale, monkeypatch)
    assert us.check(prog, ur3e.HOME_DEG, us.for_gestures()) == []
    parsed, bad = us.parse(prog)
    assert bad == []
    moves = parsed.moves
    assert len(moves) == len(emote.GESTURES[name].offsets)
    # Exactly home, to the 6 decimals of the program, stopped there.
    assert moves[-1].q == pytest.approx(ur3e.HOME_DEG, abs=1e-4)
    assert moves[-1].r == 0.0
    assert gesture.off_home(gesture.P.read_q()) < gesture.ARRIVAL_TOL_DEG
    for m in moves:
        assert m.a <= us.GESTURE_MAX_ACCEL * scale + 5e-5
    big, wrist = peaks(ur3e.HOME_DEG, moves)
    assert big <= trajectory.cap() * scale + 1e-3
    assert wrist <= us.WRIST_SPEED * scale + 1e-3


def test_the_sampler_sees_a_move_at_its_speed() -> None:
    q = (90.0, -90.0, 0.0, -90.0, 0.0, 0.0)  # 90 deg of pan: reaches v
    big, wrist = peaks(ur3e.HOME_DEG, (us.MoveJ(q, 10.0, 3.0),))
    assert big == pytest.approx(3.0, abs=1e-3)
    assert wrist == 0.0


def test_the_arrival_tolerance_is_the_one_the_run_uses() -> None:
    assert f"math.radians({gesture.ARRIVAL_TOL_DEG})" in gesture.P.RUN


def test_a_repeated_waypoint_is_refused(monkeypatch: pytest.MonkeyPatch) -> None:
    held = (emote._o(pan=5), emote._o(pan=5), emote.HOME)
    monkeypatch.setitem(emote.GESTURES, "held", emote.Gesture("x", held, 0.1))
    assert "waypoint 2 repeats the one before it" in emote.problems("held")


# Motion time at full scale (gesture.duration's trapezoid model, without upload
# or program start). The nod opens every robot turn: a roll, then two bobs the
# player reads as a yes, about 2.8 s (was one roll under 1 s).
OUTCOME_LIMITS = {"nod": 3.0, "no": 3.0, "bow": 3.0, "celebrate": 6.0}


@pytest.mark.parametrize(("name", "limit"), sorted(OUTCOME_LIMITS.items()))
def test_outcome_gestures_take_a_reasonable_time(name: str, limit: float) -> None:
    assert 0.3 < gesture.duration(name) < limit


def test_no_is_slower_than_the_bold_shake() -> None:
    # The leading joint of every "no" move is slower than any of the shake's.
    assert max(gesture.speeds("no")) < min(gesture.speeds("shake"))
