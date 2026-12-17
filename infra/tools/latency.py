#!/usr/bin/env python3
"""Measure how fast the software halt stops the arm. Runs on the Mac, like place.py.

    latency.py [options]                              the plan, nothing moves
    latency.py [options] --execute --estop-confirmed  N measured halts

Each run swings one joint from home (shoulder by default, so the tip moves in
pendant X and Z only, never +Y), sends the game's own halt mid-swing
(place.halt(): the halt flag, then stopj on 30002, plus the stopj of the move's
own script once it sees the flag) and records the 30003 stream on the NUC.
Reported per run and as min / median / max:

    reaction    halt flag written -> deceleration onset (slope extrapolated
                back to the peak speed)
    standstill  halt flag written -> every joint below --still deg/s
    distance    joint degrees and gripper-tip mm, halt -> rest

then the arm goes back home and the next run starts. The first runs happen
with a person at the E-stop and the pendant speed slider turned down; raise
the slider and --fraction step by step. Arm at home, pendant in Remote,
safety NORMAL, as for place.py. Nothing moves without BOTH flags.
"""

from __future__ import annotations

import argparse
import json
import math
import re
import sys
import threading
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import place as P  # noqa: N812

from core import stopping, trajectory, ur3e
from core import urscript as us

OWNER = "latency"
JOINT_INDEX = {"base": 0, "shoulder": 1, "elbow": 2}
JOINTS = ("shoulder", "elbow")  # at home both keep the tip's pendant Y
SIDE = {"plus": -1.0, "minus": 1.0}  # pendant X the tip moves to -> joint sign
LEAD_S = 0.5  # the recorder starts this long before the move
ACCEL = 1.0  # rad/s^2, capped at urscript.MAX_ACCEL

LAST: list[Result] = []  # the runs of the last main(), for the tests


@dataclass(frozen=True)
class Profile:
    peak: float  # rad/s the swing reaches
    duration: float  # s, start to stop
    cruises: bool  # reaches the commanded speed


@dataclass(frozen=True)
class Result:
    stop: stopping.Stop
    derived: bool  # speeds from positions: the stream reported none
    halt_call_s: float  # place.halt() on the Mac, ssh round trip included
    halt_after_start_s: float  # halt flag, after the swing started moving


def swing_target(joint: str, deg: float, side: str = "plus") -> tuple[float, ...]:
    """Home with one joint turned `deg`, refused if the tip goes towards +Y."""
    q = list(ur3e.HOME_DEG)
    q[JOINT_INDEX[joint]] += SIDE[side] * abs(deg)
    target = tuple(q)
    home_y = ur3e.tip(ur3e.HOME_DEG)[1]
    for k in range(21):
        p = tuple(
            a + (b - a) * k / 20 for a, b in zip(ur3e.HOME_DEG, target, strict=True)
        )
        if ur3e.tip(p)[1] > home_y + 1e-3:
            raise SystemExit(
                f"refusing: a {joint} swing moves the tip towards +Y (the wall)"
            )
    return target


def program(
    start: tuple[float, ...], goal: tuple[float, ...], fraction: float, accel: float
) -> str:
    """One checked movej (core/urscript.py, the gesture envelope)."""
    try:
        v = trajectory.cap(fraction)
        a = min(accel, us.MAX_ACCEL)
        return us.emit(
            "latency",
            [us.MoveJ(goal, a, v, 0.0)],
            start,
            us.for_gestures(),
            P.payload(),
        )
    except (ValueError, us.UnsafeProgramError) as e:
        raise SystemExit(f"refusing: {e}") from e


def profile(deg: float, fraction: float, accel: float) -> Profile:
    """The leading joint's trapezoid for a swing of `deg`."""
    d = math.radians(abs(deg))
    v = trajectory.cap(fraction)
    a = min(accel, us.MAX_ACCEL)
    if d >= v * v / a:
        return Profile(v, d / v + v / a, True)
    peak = math.sqrt(a * d)
    return Profile(peak, 2 * peak / a, False)


def halt_decel() -> float:
    """The stopj deceleration (rad/s^2) place.halt() sends, from its script."""
    m = re.search(r"stopj\(([\d.]+)\)", P.HALT)
    if m is None:
        raise SystemExit("place.HALT sends no stopj: the halt path changed")
    return float(m.group(1))


RECORD = r"""
import socket, struct, json, time, os
dur, flag = __DUR__, __FLAG__
s = socket.create_connection(("__ROBOT__", 30003), timeout=5)
def rd(k):
    b = b""
    while len(b) < k:
        c = s.recv(k - len(b))
        if not c: raise IOError("closed")
        b += c
    return b
rows = []; seen = None; t0 = time.time()
while time.time() - t0 < dur:
    n = struct.unpack(">i", rd(4))[0]; body = rd(n - 4); now = time.time()
    if seen is None and os.path.exists(flag): seen = now
    tc = struct.unpack(">d", body[0:8])[0]
    q = struct.unpack(">6d", body[248:296]); qd = struct.unpack(">6d", body[296:344])
    rows.append([round(now, 6), round(tc, 6)] + [round(v, 7) for v in q + qd])
mt = os.stat(flag).st_mtime if os.path.exists(flag) else None
print(json.dumps({"rows": rows, "seen": seen, "mtime": mt}))
"""


def samples(rows: list[list[float]]) -> list[stopping.Sample]:
    """Rows on the NUC clock. The controller's own timestamps, when it sends
    them, shifted by the smallest receive delay: no network jitter."""
    tc = [r[1] for r in rows]
    ctrl = all(b > a for a, b in zip(tc, tc[1:], strict=False)) and tc[0] > 0
    off = min(r[0] - r[1] for r in rows) if ctrl else 0.0
    return [
        ((r[1] + off) if ctrl else r[0], tuple(r[2:8]), tuple(r[8:14])) for r in rows
    ]


def send(prog: str, goal: tuple[float, ...], limit: float, what: str) -> dict[str, Any]:
    """Run one program through place.py's move script (halt flag included)."""
    script = (
        P.RUN.replace("__ROBOT__", P.ROBOT)
        .replace("__HALT__", P.HALT_FLAG)
        .replace("__PROG__", repr(prog))
        .replace("__CHECKPOINTS__", repr([[math.radians(v) for v in goal]]))
        .replace("__LIMIT__", f"{limit:.0f}")
    )
    return P._json(P._ssh(script, int(limit) + 30), what)


MAX_SKIPS_IN_A_ROW = 3  # a --halt-after that keeps missing the motion: no more swings


class SkippedRunError(Exception):
    """A run without a measurement (the arm back home, the halt cleared): the
    halt landed where the arm was not moving (before the swing got going or at
    its end). Lab 2026-12-05: two runs per session, then this stopped the tool."""


def one_run(a: argparse.Namespace, target: tuple[float, ...], prof: Profile) -> Result:
    halt_after = a.halt_after if a.halt_after is not None else prof.duration / 2
    dur = LEAD_S + halt_after + a.settle + 1.0
    rec: dict[str, Any] = {}
    moved: dict[str, Any] = {}
    record = (
        RECORD.replace("__ROBOT__", P.ROBOT)
        .replace("__FLAG__", repr(P.HALT_FLAG))
        .replace("__DUR__", f"{dur:.2f}")
    )

    def recorder() -> None:
        rec.update(P._json(P._ssh(record, int(dur) + 30), "recording 30003"))

    def mover() -> None:
        prog = program(ur3e.HOME_DEG, target, a.fraction, a.accel)
        limit = P.MOVE_SLACK_S + 3 * prof.duration
        moved.update(send(prog, target, limit, "the swing"))

    r = threading.Thread(target=recorder, daemon=True)
    m = threading.Thread(target=mover, daemon=True)
    r.start()
    time.sleep(LEAD_S)
    m.start()
    time.sleep(halt_after)
    # Accepted race: a flag set between this check and halt() is overwritten.
    if P.halt_pending():
        m.join()
        raise SystemExit(
            "someone else halted the arm during the swing: their halt stays set, "
            "the arm stays where it stopped. Nothing more is sent."
        )
    t = time.monotonic()
    try:
        P.halt(owner=OWNER)
    except P.HaltFailedError as e:
        raise SystemExit(f"HALT NOT CONFIRMED: {e}. Use the E-stop.") from e
    call = time.monotonic() - t
    m.join()
    r.join()
    if not moved.get("halted"):
        print(
            "  the swing ended before the halt reached it: try a smaller --halt-after"
        )
    if not P.clear_halt(OWNER) or P.halt_pending():
        raise SystemExit("another halt is set: stopping here, not driving home")
    home(a)

    if not rec.get("rows"):
        raise SystemExit(f"no 30003 samples recorded: {rec}")
    trace = samples(rec["rows"])
    t_halt = rec["mtime"] if rec.get("mtime") is not None else rec.get("seen")
    if t_halt is None:
        raise SystemExit("the halt flag never appeared on the recording machine")
    reported = max(stopping.speed(qd) for _, _, qd in trace)
    span = max(
        math.degrees(max(q[j] for _, q, _ in trace) - min(q[j] for _, q, _ in trace))
        for j in range(6)
    )
    derived = reported < a.still and span > 0.5
    if derived:
        trace = stopping.derive_speeds(trace)
    started = next(
        (t for t, _, qd in trace if stopping.speed(qd) >= a.still), trace[0][0]
    )
    try:
        stop = stopping.analyse(trace, t_halt, still_deg_s=a.still)
    except ValueError as e:  # only "not moving at the halt" is a skip; anything else stops the tool
        if "not moving at the halt" not in str(e):
            raise
        raise SkippedRunError(f"{e}: {t_halt - started:+.2f} s from the swing's start; try another --halt-after") from e
    if a.save:
        a.save.parent.mkdir(parents=True, exist_ok=True)
        with a.save.open("a") as f:
            f.write(json.dumps({"t_halt": t_halt, "derived": derived, **rec}) + "\n")
    return Result(stop, derived, call, t_halt - started)


def home(a: argparse.Namespace) -> None:
    here = P.read_q()
    span = max(abs(x - y) for x, y in zip(here, ur3e.HOME_DEG, strict=True))
    if span < 0.3:
        return
    prog = program(here, ur3e.HOME_DEG, a.fraction, a.accel)
    limit = P.MOVE_SLACK_S + 3 * profile(span, a.fraction, a.accel).duration
    d = send(prog, ur3e.HOME_DEG, limit, "back home")
    if not d.get("ok"):
        raise SystemExit(f"not back home: {d}")


def ms(x: float | None) -> str:
    return "   -  " if x is None else f"{1000 * x:6.0f}"


def show(i: int, r: Result) -> None:
    s = r.stop
    print(
        f"run {i}: {s.speed_at_halt:5.1f} deg/s at the halt  reaction {ms(s.reaction)} ms"
        f"  standstill {ms(s.standstill)} ms  distance {s.max_distance_deg:5.2f} deg"
        f" {s.tcp_mm or 0:5.1f} mm  (halt() call {1000 * r.halt_call_s:.0f} ms,"
        f" {r.halt_after_start_s:.2f} s into the swing)"
    )


def summary(results: list[Result]) -> None:
    print("\n               min   median    max")
    rows: list[tuple[str, list[float | None], float, str]] = [
        ("reaction", [r.stop.reaction for r in results], 1000, "ms"),
        ("standstill", [r.stop.standstill for r in results], 1000, "ms"),
        ("distance", [r.stop.max_distance_deg for r in results], 1, "deg"),
        ("tip", [r.stop.tcp_mm for r in results], 1, "mm"),
        ("halt() call", [r.halt_call_s for r in results], 1000, "ms"),
    ]
    for name, vals, k, unit in rows:
        sp = stopping.spread(vals)
        if sp is None:
            print(f"{name:12s}  none")
        else:
            print(f"{name:12s} " + " ".join(f"{k * v:7.1f}" for v in sp) + f"  {unit}")
    if any(r.derived for r in results):
        print(
            "speeds derived from positions: the 30003 stream reported none (fake controller?)"
        )
    print("reaction: onset extrapolated from the deceleration slope to the peak speed")


def parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("-n", type=int, default=5, help="runs (default 5)")
    ap.add_argument(
        "--fraction",
        type=float,
        default=0.1,
        help="of the 180 deg/s joint limit (default 0.1, low; pendant slider low too)",
    )
    ap.add_argument("--accel", type=float, default=ACCEL, help="rad/s^2 (default 1)")
    ap.add_argument("--joint", choices=JOINTS, default="shoulder")
    ap.add_argument("--swing", type=float, default=30.0, help="deg (default 30)")
    ap.add_argument(
        "--side",
        choices=sorted(SIDE),
        default="plus",
        help="pendant X the tip swings to (default plus)",
    )
    ap.add_argument(
        "--halt-after",
        type=float,
        default=None,
        help="s after the swing is sent (default: half its duration)",
    )
    ap.add_argument(
        "--settle",
        type=float,
        default=2.0,
        help="s recorded after the halt (default 2)",
    )
    ap.add_argument(
        "--still",
        type=float,
        default=stopping.STILL_DEG_S,
        help="deg/s below which a joint stands still (default 1)",
    )
    ap.add_argument(
        "--save", type=Path, default=None, help="append raw traces (JSON lines)"
    )
    ap.add_argument("--execute", action="store_true")
    ap.add_argument("--estop-confirmed", action="store_true")
    return ap


def main(argv: list[str] | None = None) -> int:
    a = parser().parse_args(argv)
    LAST.clear()
    target = swing_target(a.joint, a.swing, a.side)
    program(ur3e.HOME_DEG, target, a.fraction, a.accel)  # refuses before anything
    prof = profile(a.swing, a.fraction, a.accel)
    halt_after = a.halt_after if a.halt_after is not None else prof.duration / 2
    dec = halt_decel()
    print(
        f"plan: {a.n} runs, {a.joint} {a.swing:.0f} deg to pendant {a.side} X at "
        f"{a.fraction * 100:.0f} % ({math.degrees(prof.peak):.0f} deg/s peak), "
        f"{prof.duration:.2f} s; halt {halt_after:.2f} s after sending; "
        f"stopj({dec:g}) predicts {prof.peak / dec:.2f} s and "
        f"{math.degrees(prof.peak**2 / (2 * dec)):.1f} deg to stop"
    )
    print(
        "  tip "
        + " -> ".join(
            "(" + ", ".join(f"{v:.3f}" for v in ur3e.tip(q)) + ")"
            for q in (ur3e.HOME_DEG, target)
        )
        + " m, pendant frame"
    )
    if not prof.cruises:
        print("  the swing never reaches the commanded speed: use a larger --swing")
    if not (a.execute or a.estop_confirmed):
        return 0
    if not (a.execute and a.estop_confirmed):
        print(
            "refusing: this moves the real arm. Needs --execute AND --estop-confirmed."
        )
        return 2
    if P.halt_pending():
        raise SystemExit(f"refusing: a halt is set ({P.HALT_FLAG}); clear it first")
    P.preflight(a)
    skipped = in_a_row = 0
    for i in range(1, a.n + 1):
        try:
            r = one_run(a, target, prof)
        except SkippedRunError as e:
            print(f"run {i}: skipped ({e})")
            skipped, in_a_row = skipped + 1, in_a_row + 1
            if in_a_row >= MAX_SKIPS_IN_A_ROW:
                print(f"{in_a_row} runs in a row without a measurement: stopping (change --halt-after)")
                break
            continue
        in_a_row = 0
        LAST.append(r)
        show(i, r)
    if skipped:
        print(f"{skipped} run(s) skipped, {len(LAST)} measured")
    if not LAST:
        print("no measured run")
        return 1
    summary(LAST)
    return 0


if __name__ == "__main__":
    sys.exit(main())
