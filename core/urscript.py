"""URScript motion programs, checked after they are written.

`emit` writes a program and then `check` parses that text back and validates
what it actually says: every waypoint and every straight joint path between
waypoints against the envelope, the speed and acceleration caps, blend radii
the controller accepts, and the payload line. A program that fails is never
returned, so what reaches port 30002 is exactly what was checked.

Only the statements written here are accepted. The force probe in
infra/tools/place.py uses `speedl` and is checked there, not here.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from core import place, trajectory, ur3e

Joints = tuple[float, ...]

# The largest joint acceleration any program here uses (gestures). Not a UR
# limit: a ceiling, so a typo cannot send a 10 rad/s^2 ramp.
MAX_ACCEL = 4.0  # rad/s^2
# Hard mode's placements and clears may ramp this hard (lab 2026-12-11:
# "hard still feels slow"; the speed is already at the 180 deg/s cap, so only
# the ramp is left). The creep onto a cell keeps its own slow ramp.
HARD_MAX_ACCEL = 6.0  # rad/s^2
# Gestures swing tens of degrees around home, high above the board: at 4 rad/s^2
# they spend most of each swing ramping and never look fast.
GESTURE_MAX_ACCEL = 10.0  # rad/s^2
# UR3e wrists turn at 360 deg/s, twice the base, shoulder and elbow. Gestures
# may lead with a wrist at that speed while the big joints stay under `speed`.
WRIST_SPEED = 1.8 * trajectory.cap()  # rad/s; 324 deg/s, 10 % under the hardware
BLEND_SHARE = 0.4  # of the shorter neighbouring segment (place.py, 2026-11-12)
PATH_STEPS = 20

_NUM = r"-?\d+(?:\.\d+)?(?:e-?\d+)?"
_MOVEJ = re.compile(
    rf"^  movej\(\[({_NUM}(?:, {_NUM}){{5}})\], a=({_NUM}), v=({_NUM}), r=({_NUM})\)$"
)
_PAYLOAD = re.compile(
    rf"^  set_target_payload\(({_NUM}), \[({_NUM}), ({_NUM}), ({_NUM})\]\)$"
)
_HEAD = re.compile(r"^def kai_[a-z_]+\(\):$")


class UnsafeProgramError(ValueError):
    def __init__(self, problems: list[str]) -> None:
        super().__init__("; ".join(problems))
        self.problems = problems


@dataclass(frozen=True)
class MoveJ:
    q: Joints  # degrees
    a: float  # rad/s^2
    v: float  # rad/s, of the leading joint
    r: float = 0.0  # blend radius, m


@dataclass(frozen=True)
class Limits:
    pose: Callable[[Joints], list[str]]
    path: Callable[[Joints, Joints], list[str]]
    speed: float = trajectory.cap()  # rad/s
    accel: float = MAX_ACCEL
    wrist_speed: float | None = None  # rad/s, when a wrist leads; None: `speed`
    payload_kg: tuple[float, float] = (0.5, 2.0)  # what a 2F-85 can plausibly weigh
    # A move slower than the one before starts from an exact stop (r = 0 at
    # their shared waypoint): a blend would carry the faster speed into it.
    stop_before_slower: bool = False


def for_envelope(env: place.Envelope, accel: float = MAX_ACCEL) -> Limits:
    """Placement moves: the tool-tip envelope of core/place.py; `accel` the
    ceiling, MAX_ACCEL or at most HARD_MAX_ACCEL (hard mode)."""
    if not 0 < accel <= HARD_MAX_ACCEL:
        raise ValueError(f"placement acceleration ceiling {accel} outside (0, {HARD_MAX_ACCEL}]")
    return Limits(
        pose=lambda q: place.violations(q, env),
        path=lambda a, b: place.path_violations(a, b, env, steps=PATH_STEPS),
        accel=accel,
        stop_before_slower=True,  # the creep onto a cell (place.CREEP_M)
    )


def for_gestures() -> Limits:
    """Gestures around home: the hand-eye envelope of core/ur3e.py,
    with their own, sharper acceleration ceiling."""
    return Limits(
        pose=ur3e.violations,
        path=lambda a, b: ur3e.path_violations(a, b, steps=PATH_STEPS),
        accel=GESTURE_MAX_ACCEL,
        wrist_speed=WRIST_SPEED,
    )


def blends(waypoints: Sequence[Joints], blend: float) -> list[float]:
    """A blend radius per waypoint, never more than BLEND_SHARE of the segment
    on either side, zero at the end. The real controller aborts a program whose
    blend overlaps the next segment (2026-11-12); URSim did not."""
    flanges = [ur3e.flange(q) for q in waypoints]
    out = []
    for i in range(len(waypoints)):
        if i == len(waypoints) - 1:
            out.append(0.0)
            continue
        near = math.dist(flanges[i], flanges[i + 1])
        if i > 0:
            near = min(near, math.dist(flanges[i - 1], flanges[i]))
        r = min(blend, BLEND_SHARE * near)
        out.append(round(r, 4) if r >= 0.0005 else 0.0)
    return out


def write(
    name: str, moves: Sequence[MoveJ], payload: tuple[float, Sequence[float]]
) -> str:
    kg, cog = payload
    lines = [
        f"def kai_{name}():",
        f"  set_target_payload({kg:.3f}, [{cog[0]:.4f}, {cog[1]:.4f}, {cog[2]:.4f}])",
    ]
    for m in moves:
        joints = ", ".join(f"{math.radians(x):.6f}" for x in m.q)
        lines.append(f"  movej([{joints}], a={m.a:.4f}, v={m.v:.4f}, r={m.r:.4f})")
    return "\n".join(lines) + "\nend\n"


@dataclass(frozen=True)
class Parsed:
    moves: tuple[MoveJ, ...]
    payload_kg: float | None


def parse(text: str) -> tuple[Parsed, list[str]]:
    """The moves a program commands, and every line that is not understood."""
    bad: list[str] = []
    lines = text.split("\n")
    if lines and lines[-1] == "":
        lines = lines[:-1]
    if not lines or not _HEAD.match(lines[0]) or lines[-1] != "end":
        bad.append("not a single kai_ function")
    moves: list[MoveJ] = []
    payload: float | None = None
    for ln in lines[1:-1]:
        if m := _MOVEJ.match(ln):
            q = tuple(math.degrees(float(v)) for v in m.group(1).split(", "))
            moves.append(
                MoveJ(q, float(m.group(2)), float(m.group(3)), float(m.group(4)))
            )
        elif (p := _PAYLOAD.match(ln)) and payload is None and not moves:
            payload = float(p.group(1))
        else:
            bad.append(f"unexpected statement {ln.strip()[:40]!r}")
    return Parsed(tuple(moves), payload), bad


def speed_problem(prev: Joints, m: MoveJ, limits: Limits) -> str | None:
    """Why the move prev -> m.q is too fast, or None. movej's v is the leading
    joint's; the others move proportionally slower."""
    d = [abs(b - a) for a, b in zip(prev, m.q, strict=True)]
    lead = max(range(len(d)), key=d.__getitem__)
    cap = limits.speed
    if limits.wrist_speed is not None and lead >= 3:
        cap = limits.wrist_speed
        big = max(d[:3]) / d[lead] if d[lead] else 0.0
        if m.v * big > limits.speed + 5e-5:
            return f"a base/shoulder/elbow joint above {limits.speed:.4f} rad/s"
    # Programs carry 4 decimals; a value written as the cap rounds up by up
    # to 5e-5, which is not a breach.
    if not 0 < m.v <= cap + 5e-5:
        return f"speed {m.v:.4f} rad/s outside (0, {cap:.4f}]"
    return None


def check(text: str, start: Joints, limits: Limits) -> list[str]:
    """Everything wrong with a program, starting from joints `start` (deg)."""
    parsed, bad = parse(text)
    if parsed.payload_kg is None:
        bad.append("no set_target_payload before the first move")
    elif not limits.payload_kg[0] <= parsed.payload_kg <= limits.payload_kg[1]:
        bad.append(f"payload {parsed.payload_kg} kg outside {limits.payload_kg}")
    if not parsed.moves:
        bad.append("no moves")
    wps = [m.q for m in parsed.moves]
    allowed = blends(wps, max((m.r for m in parsed.moves), default=0.0))
    prev = start
    for i, m in enumerate(parsed.moves):
        tag = f"move {i + 1}"
        if p := speed_problem(prev, m, limits):
            bad.append(f"{tag}: {p}")
        if not 0 < m.a <= limits.accel + 5e-5:
            bad.append(f"{tag}: acceleration {m.a:.4f} outside (0, {limits.accel}]")
        if m.r < 0 or m.r > allowed[i] + 1e-4 or (i == len(wps) - 1 and m.r > 0):
            bad.append(f"{tag}: blend {m.r:.4f} m overlaps a neighbouring segment")
        nxt = parsed.moves[i + 1] if i + 1 < len(parsed.moves) else None
        if limits.stop_before_slower and nxt and nxt.v < m.v - 5e-5 and m.r > 0:
            bad.append(f"{tag}: blend {m.r:.4f} m into a slower move (needs r=0)")
        if v := limits.pose(m.q):
            bad.append(f"{tag}: {v[0]}")
        elif v := limits.path(prev, m.q):
            bad.append(f"{tag}: path {v[0]}")
        prev = m.q
    return bad


def emit(
    name: str,
    moves: Sequence[MoveJ],
    start: Joints,
    limits: Limits,
    payload: tuple[float, Sequence[float]] = (ur3e.PAYLOAD_KG, ur3e.PAYLOAD_COG),
) -> str:
    """The program text, or UnsafeProgramError listing every problem found in it."""
    text = write(name, moves, payload)
    bad = check(text, start, limits)
    if bad:
        raise UnsafeProgramError(bad)
    return text
