"""core/stopping.py: halt latency metrics from synthetic joint traces."""

from __future__ import annotations

import math

import pytest

from core import stopping, ur3e

HOME = [math.radians(v) for v in ur3e.HOME_DEG]
DT = 0.002  # the 500 Hz realtime stream


def trace(
    v: float = 0.3,
    t_halt: float = 1.0,
    delay: float = 0.03,
    decel: float = 2.0,
    joint: int = 1,
    end: float = 2.0,
    with_qd: bool = True,
) -> list[stopping.Sample]:
    """Cruise at `v` rad/s on one joint, then `delay` s after the halt
    decelerate at `decel` rad/s^2 to standstill."""
    out: list[stopping.Sample] = []
    q = 0.0
    t_brake = t_halt + delay
    n = round(end / DT)
    for k in range(n + 1):
        t = k * DT
        s = v if t < t_brake else max(0.0, v - decel * (t - t_brake))
        joints = list(HOME)
        joints[joint] -= q
        qd = [0.0] * 6
        qd[joint] = -s
        out.append((t, tuple(joints), tuple(qd) if with_qd else (0.0,) * 6))
        q += s * DT
    return out


def test_reaction_standstill_and_distance_of_a_clean_trace() -> None:
    m = stopping.analyse(trace(), t_halt=1.0)
    assert m.speed_at_halt == pytest.approx(math.degrees(0.3), rel=1e-3)
    assert m.reaction == pytest.approx(0.03, abs=2 * DT)
    still = math.radians(stopping.STILL_DEG_S)
    assert m.standstill == pytest.approx(0.03 + (0.3 - still) / 2.0, abs=2 * DT)
    # coast at v during the delay, then v^2 / 2a
    want = math.degrees(0.3 * 0.03 + 0.3**2 / 4.0)
    assert m.distance_deg[1] == pytest.approx(-want, rel=0.02)
    assert m.max_distance_deg == pytest.approx(want, rel=0.02)
    assert all(abs(d) < 1e-9 for i, d in enumerate(m.distance_deg) if i != 1)
    assert m.tcp_mm is not None and m.tcp_mm > 0


def test_tcp_distance_matches_forward_kinematics() -> None:
    samples = trace()
    m = stopping.analyse(samples, t_halt=1.0)
    q_halt = stopping.position_at(samples, 1.0)
    q_stop = samples[-1][1]
    a = ur3e.tip(tuple(math.degrees(v) for v in q_halt))
    b = ur3e.tip(tuple(math.degrees(v) for v in q_stop))
    assert m.tcp_mm == pytest.approx(1000 * math.dist(a, b), rel=1e-6)


def test_longer_delay_reads_longer() -> None:
    fast = stopping.analyse(trace(delay=0.01), t_halt=1.0)
    slow = stopping.analyse(trace(delay=0.10), t_halt=1.0)
    assert slow.reaction is not None and fast.reaction is not None
    assert slow.reaction - fast.reaction == pytest.approx(0.09, abs=2 * DT)


def test_halt_while_accelerating_counts_from_the_peak() -> None:
    # still speeding up at the halt: deceleration starts at the peak, not when
    # the speed drops below its value at the halt
    out: list[stopping.Sample] = []
    q = 0.0
    for k in range(1001):
        t = k * DT
        s = 0.5 * t if t < 1.05 else max(0.0, 0.525 - 2.0 * (t - 1.05))
        joints = list(HOME)
        joints[0] += q
        out.append((t, tuple(joints), (s, 0, 0, 0, 0, 0)))
        q += s * DT
    m = stopping.analyse(out, t_halt=1.0)
    assert m.reaction == pytest.approx(0.05, abs=2 * DT)


def test_speeds_derived_from_positions_when_the_stream_has_none() -> None:
    derived = stopping.derive_speeds(trace(with_qd=False))
    m = stopping.analyse(derived, t_halt=1.0)
    ref = stopping.analyse(trace(), t_halt=1.0)
    assert m.speed_at_halt == pytest.approx(ref.speed_at_halt, rel=0.02)
    assert m.reaction is not None and ref.reaction is not None
    assert m.reaction == pytest.approx(ref.reaction, abs=0.015)
    assert m.standstill == pytest.approx(ref.standstill, abs=0.015)


def test_noise_at_rest_is_not_motion() -> None:
    import random

    rng = random.Random(1)
    noisy = [
        (t, tuple(v + rng.gauss(0, 2e-5) for v in q), qd)
        for t, q, qd in trace(with_qd=False)
    ]
    m = stopping.analyse(stopping.derive_speeds(noisy), t_halt=1.0)
    assert m.standstill == pytest.approx(0.03 + 0.14, abs=0.03)


def test_no_standstill_inside_the_trace() -> None:
    m = stopping.analyse(trace(decel=0.2, end=1.5), t_halt=1.0)
    assert m.standstill is None
    assert m.reaction is not None


def test_refuses_a_halt_at_rest_or_outside_the_trace() -> None:
    with pytest.raises(ValueError, match="not moving"):
        stopping.analyse(trace(v=0.001), t_halt=1.0)
    with pytest.raises(ValueError, match="outside"):
        stopping.analyse(trace(), t_halt=5.0)
    with pytest.raises(ValueError, match="outside"):
        stopping.analyse(trace(), t_halt=-1.0)


def test_spread() -> None:
    assert stopping.spread([3.0, 1.0, 2.0]) == (1.0, 2.0, 3.0)
    assert stopping.spread([1.0, None, 3.0]) == (1.0, 2.0, 3.0)
    assert stopping.spread([None]) is None
