"""How the arm stops after a software halt, from a sampled joint trace.

Stdlib only. A sample is (t s, q rad, qd rad/s), six joints each, as the
realtime interface (port 30003) reports them. `analyse` turns a trace and the
time the halt was commanded into the numbers infra/tools/latency.py reports.
"""

from __future__ import annotations

import math
import statistics
from collections.abc import Sequence
from dataclasses import dataclass

from core import ur3e

Sample = tuple[float, Sequence[float], Sequence[float]]

STILL_DEG_S = 1.0  # every joint slower than this: standing still
MARGIN = 0.05  # a drop of this share of the peak speed is a deceleration
CONFIRM = 3  # samples the drop must last, so one noisy sample is not it
HOLD_S = 0.1  # standstill must last this long inside the trace
WINDOW_S = 0.02  # span of the position difference when speeds are derived


@dataclass(frozen=True)
class Stop:
    speed_at_halt: float  # deg/s, fastest joint
    reaction: float | None  # s, halt to the deceleration onset (extrapolated)
    standstill: float | None  # s, halt to every joint below STILL_DEG_S
    distance_deg: tuple[float, ...]  # per joint, halt to the end of the trace
    max_distance_deg: float
    tcp_mm: float | None  # gripper tip, halt to the end of the trace


def speed(qd: Sequence[float]) -> float:
    """The fastest joint, deg/s."""
    return math.degrees(max(abs(v) for v in qd))


def position_at(samples: Sequence[Sample], t: float) -> tuple[float, ...]:
    """Joints at time `t`, linearly between the samples around it."""
    for (t0, q0, _), (t1, q1, _) in zip(samples, samples[1:], strict=False):
        if t0 <= t <= t1:
            f = 0.0 if t1 == t0 else (t - t0) / (t1 - t0)
            return tuple(a + (b - a) * f for a, b in zip(q0, q1, strict=True))
    raise ValueError(f"time {t} outside the trace")


def derive_speeds(samples: Sequence[Sample], window: float = WINDOW_S) -> list[Sample]:
    """The same trace with qd from position differences across `window` s,
    for a stream that reports no speeds (the fake controller)."""
    out: list[Sample] = []
    n = len(samples)
    lo = hi = 0
    for i, (t, q, _) in enumerate(samples):
        while lo < i and t - samples[lo + 1][0] >= window / 2:
            lo += 1
        hi = max(hi, i)
        while hi < n - 1 and samples[hi][0] - t < window / 2:
            hi += 1
        ta, qa, _ = samples[lo]
        tb, qb, _ = samples[hi]
        dt = tb - ta
        qd = (
            tuple((b - a) / dt for a, b in zip(qa, qb, strict=True))
            if dt > 0
            else (0.0,) * len(q)
        )
        out.append((t, q, qd))
    return out


def analyse(
    samples: Sequence[Sample],
    t_halt: float,
    still_deg_s: float = STILL_DEG_S,
    margin: float = MARGIN,
) -> Stop:
    """The stop that follows a halt commanded at `t_halt` (same clock as the
    samples). Raises ValueError if the halt is outside the trace or the arm
    was not moving at it."""
    if not samples or not samples[0][0] <= t_halt <= samples[-1][0]:
        raise ValueError(f"halt at {t_halt} outside the trace")
    i0 = max(i for i, s in enumerate(samples) if s[0] <= t_halt)
    v0 = speed(samples[i0][2])
    if v0 < still_deg_s:
        raise ValueError(f"the arm was not moving at the halt ({v0:.2f} deg/s)")

    after = samples[i0:]
    sp = [speed(qd) for _, _, qd in after]
    reaction = None
    peak, t_peak = v0, after[0][0]
    for k, (t, _, _) in enumerate(after):
        if sp[k] > peak:
            peak, t_peak = sp[k], t
        drop = max(margin * peak, still_deg_s / 2)
        tail = sp[k : k + CONFIRM]
        if len(tail) == CONFIRM and all(s < peak - drop for s in tail):
            # Detected only after the drop: extrapolate the slope back to the
            # peak, so the onset is not read late by drop / deceleration.
            k2 = min(k + 2 * CONFIRM, len(after) - 1)
            rate = (sp[k] - sp[k2]) / (after[k2][0] - t) if k2 > k else 0.0
            onset = t - (peak - sp[k]) / rate if rate > 0 else t
            reaction = max(0.0, max(onset, t_peak) - t_halt)
            break

    standstill = None
    moving = [k for k, s in enumerate(sp) if s >= still_deg_s]
    k_still = moving[-1] + 1 if moving else 0
    if k_still < len(after) and after[-1][0] - after[k_still][0] >= HOLD_S:
        standstill = max(0.0, after[k_still][0] - t_halt)

    q_halt = position_at(samples, t_halt)
    q_end = samples[-1][1]
    dist = tuple(math.degrees(b - a) for a, b in zip(q_halt, q_end, strict=True))
    tip_a = ur3e.tip(tuple(math.degrees(v) for v in q_halt))
    tip_b = ur3e.tip(tuple(math.degrees(v) for v in q_end))
    return Stop(
        speed_at_halt=v0,
        reaction=reaction,
        standstill=standstill,
        distance_deg=dist,
        max_distance_deg=max(abs(d) for d in dist),
        tcp_mm=1000.0 * math.dist(tip_a, tip_b),
    )


def spread(values: Sequence[float | None]) -> tuple[float, float, float] | None:
    """(min, median, max) of the values that are not None."""
    v = [x for x in values if x is not None]
    if not v:
        return None
    return min(v), statistics.median(v), max(v)
