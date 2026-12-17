#!/usr/bin/env python3
"""Play an emotion gesture on the arm from home. Runs on the Mac, like place.py.

    gesture.py list                      the gestures and what they mean
    gesture.py plan NAME                 joints and timing, nothing moves
    gesture.py run NAME --execute --estop-confirmed
    gesture.py demo --execute --estop-confirmed
                                         every gesture, slowest first, each
                                         only after you type yes; no board or
                                         cube needed

Gestures are defined and checked in core/emote.py. The arm must be at
home, the pendant in Remote and safety NORMAL; same flags as place.py.
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

import place as P  # noqa: N812

from core import emote, trajectory, ur3e
from core import urscript as us

ACCEL = us.GESTURE_MAX_ACCEL  # rad/s^2; a sharp ramp, or short swings look slow
BLEND = 0.0  # m; stop on every waypoint: the run checks each within 1 deg, and
# a flange-based blend lets a big wrist swing turn back several degrees early
ARRIVAL_TOL_DEG = 0.3  # the run's arrival test (place.RUN): home means this close


def off_home(q: emote.Joints) -> float:
    """Degrees the furthest joint of `q` is from home."""
    return max(abs(a - b) for a, b in zip(q, ur3e.HOME_DEG, strict=True))


def urscript(name: str, scale: float = 1.0) -> str:
    """The checked program (core/urscript.py), from home. `scale` slows its
    speed and acceleration, like HRI_SPEED_SCALE does for place.py."""
    if not 0 < scale <= 1:
        raise ValueError(f"speed scale {scale} outside (0, 1]")
    a = ACCEL * scale
    wps = emote.waypoints(name)
    moves = [
        us.MoveJ(q, a, v * scale, r)
        for q, v, r in zip(wps, speeds(name), P.blends(wps, BLEND), strict=True)
    ]
    try:
        return us.emit("gesture", moves, ur3e.HOME_DEG, us.for_gestures(), P.payload())
    except us.UnsafeProgramError as e:
        raise SystemExit(f"refusing {name}: {e}") from e


def speeds(name: str) -> list[float]:
    """movej speed (of the leading joint) per waypoint, rad/s: the gesture's
    fraction of the cap, and of the double wrist cap when a wrist leads, as long
    as no base, shoulder or elbow joint goes above the cap."""
    f = emote.GESTURES[name].fraction
    big, wrist = trajectory.cap(f), us.WRIST_SPEED * f
    out = []
    prev = ur3e.HOME_DEG
    for q in emote.waypoints(name):
        d = [abs(a - b) for a, b in zip(prev, q, strict=True)]
        lead = max(d)
        v = big
        if lead and d.index(lead) >= 3:
            v = wrist if not max(d[:3]) else min(wrist, big * lead / max(d[:3]))
        out.append(v)
        prev = q
    return out


def duration(name: str) -> float:
    """Seconds the movej sequence needs: each segment's leading joint under a
    trapezoid (or triangle) profile at the gesture's speed and ACCEL. Short
    swings never reach full speed, so the ramp, not the cap, dominates."""
    total = 0.0
    prev = ur3e.HOME_DEG
    for q, v in zip(emote.waypoints(name), speeds(name), strict=True):
        d = math.radians(max(abs(a - b) for a, b in zip(prev, q, strict=True)))
        total += d / v + v / ACCEL if d >= v * v / ACCEL else 2 * math.sqrt(d / ACCEL)
        prev = q
    return total


def demo_order() -> list[str]:
    """Every gesture, slowest first."""
    return sorted(emote.GESTURES, key=lambda n: emote.GESTURES[n].fraction)


def cmd_list(_: argparse.Namespace) -> int:
    for name, g in emote.GESTURES.items():
        print(f"{name:9s} {g.fraction * 100:4.0f} % of max speed  {g.meaning}")
    return 0


def cmd_plan(a: argparse.Namespace) -> int:
    bad = emote.problems(a.name)
    for q in emote.waypoints(a.name):
        print("  " + " ".join(f"{v:7.1f}" for v in q))
    print(
        f"about {duration(a.name):.1f} s; checks: {'ok' if not bad else '; '.join(bad)}"
    )
    return 0 if not bad else 1


# Readiness checked on the NUC in the same call as the gesture (guard=True):
# safety NORMAL, Remote (not in URSim), home within HOME_TOL_DEG and no cube
# in the gripper (not in URSim). Done from
# the Mac it was three ssh calls (~1.5 s each), so a wave started ~5 s after
# its "Hey there!" (lab, 2026-11-18). Same checks as P.robot_ok and preflight.
HOME_TOL_DEG = 3.0
GUARD = r"""
_d = socket.create_connection(("__ROBOT__", 29999), timeout=5)
_d.recv(200); _d.sendall(b"safetystatus\nis in remote control\n"); time.sleep(0.5)
_st = _d.recv(400).decode(); _d.close()
if "NORMAL" not in _st:
    print(json.dumps({"ok": False, "refused": "safety status is not NORMAL: " + _st.strip()})); sys.exit()
if not __SIM__ and "true" not in _st:
    print(json.dumps({"ok": False, "refused": "pendant is not in Remote: commands would be silently ignored"})); sys.exit()
_q = next(packets())
if max(abs(a - b) for a, b in zip(_q, __HOME__)) > __TOL__:
    print(json.dumps({"ok": False, "refused": "the arm is not at home"})); sys.exit()
if not __SIM__:
    # Read-only (GET only, never activates or moves it): a cube held, or the
    # state unknown, is no gesture. The runner's memory alone is not enough.
    try:
        _g = socket.create_connection(("__ROBOT__", 63352), timeout=3)
        def _get(v):
            _g.sendall(("GET " + v + "\n").encode()); _r = _g.recv(1024).decode().split()
            if _r[0] != v: raise ValueError("reply %r for %s" % (_r, v))
            return int(_r[1])
        _sta, _obj = _get("STA"), _get("OBJ"); _g.close()
    except Exception as _e:
        print(json.dumps({"ok": False, "refused": "gripper state unknown: %r" % (_e,)})); sys.exit()
    if _sta != 3:
        print(json.dumps({"ok": False, "refused": "gripper not active: held state unknown"})); sys.exit()
    if _obj != 3:
        print(json.dumps({"ok": False, "refused": "gripper OBJ %s: moving, a cube held, or unknown" % _obj})); sys.exit()
"""


GRIP_ONLY = GUARD[GUARD.index("if not __SIM__:\n    # Read-only") :]


def gripper_why() -> str:
    """Read-only, on the NUC: "" when the gripper is active and empty (STA 3,
    OBJ 3), else why not. Unreadable is a refusal."""
    if P.SIM:
        return ""
    body = P.RT + GRIP_ONLY.replace("__SIM__", "False") + 'print(json.dumps({"ok": True}))\n'
    d = P._json(P._ssh(body.replace("__ROBOT__", P.ROBOT), 30), "gripper check")
    return "" if d.get("ok") else str(d.get("refused") or "gripper state unknown")


def script(name: str, scale: float = 1.0, guard: bool = False) -> tuple[str, float]:
    """The NUC script for gesture `name` and its time limit (s): the checked
    program, the halt flag and the checkpoints; with `guard` the readiness
    checks run first, on the NUC. HRI_SPEED_SCALE is applied here."""
    if name not in emote.GESTURES:
        raise SystemExit(f"refusing: no gesture {name!r}")
    bad = emote.problems(name)
    if bad:
        raise SystemExit(f"refusing: {'; '.join(bad)}")
    scale *= P.speed_scale()
    prog = urscript(name, scale)
    checkpoints = [[math.radians(v) for v in q] for q in emote.waypoints(name)]
    limit = P.MOVE_SLACK_S + 3 * duration(name) / scale
    body = P.RUN
    if guard:
        if not P.RUN.startswith(P.RT):
            raise SystemExit("place.RUN changed shape: refusing the guarded gesture")
        g = (
            GUARD.replace("__SIM__", repr(P.SIM))
            .replace("__HOME__", repr([math.radians(v) for v in ur3e.HOME_DEG]))
            .replace("__TOL__", repr(math.radians(HOME_TOL_DEG)))
        )
        body = P.RT + g + P.RUN[len(P.RT) :]
    text = (
        body.replace("__ROBOT__", P.ROBOT)
        .replace("__HALT__", P.HALT_FLAG)
        .replace("__PROG__", repr(prog))
        .replace("__CHECKPOINTS__", repr(checkpoints))
        .replace("__LIMIT__", f"{limit:.0f}")
    )
    return text, limit


def play(name: str, scale: float = 1.0, guard: bool | None = None) -> None:
    """Run a gesture from home and wait until it is back home, in one ssh call.
    The NUC checks the preconditions (`guard`, default on except in URSim);
    a refusal raises SystemExit. HRI_SPEED_SCALE
    slows it further: the pendant slider in the lab stays at 100 %."""
    text, limit = script(name, scale, not P.SIM if guard is None else guard)
    d = P._json(P._ssh(text, int(limit) + 30), f"gesture {name}")
    if d.get("refused"):
        raise SystemExit(f"refusing {name}: {d['refused']}")
    if d.get("halted"):
        raise P.halted(name, d)
    if not d["ok"]:
        raise SystemExit(f"{name}: not back home within {limit:.0f} s. Sent stopj.")


def cmd_run(a: argparse.Namespace) -> int:
    bad = emote.problems(a.name)
    if bad:
        raise SystemExit(f"refusing: {'; '.join(bad)}")
    P.preflight(a)
    play(a.name)
    print(f"{a.name}: done, back home")
    return 0


def cmd_demo(a: argparse.Namespace) -> int:
    """Every gesture from home, slowest first, each only after `yes`."""
    P.preflight(a)  # flags, Remote, safety and home before the first question
    for name in demo_order():
        bad = emote.problems(name)
        if bad:
            raise SystemExit(f"refusing {name}: {'; '.join(bad)}")
    for name in demo_order():
        g = emote.GESTURES[name]
        print(
            f"next: {name} ({g.fraction:.0%} of max speed, about "
            f"{duration(name):.1f} s): {g.meaning}"
        )
        if (
            input("  person at the E-stop, nothing near the arm? type yes: ").strip()
            != "yes"
        ):
            print("stopped; the arm stays at home")
            return 1
        P.preflight(a)
        play(name)
        print(f"  {name}: done, back home")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list")
    d = sub.add_parser("demo")
    d.add_argument("--execute", action="store_true")
    d.add_argument("--estop-confirmed", action="store_true")
    for name in ("plan", "run"):
        x = sub.add_parser(name)
        x.add_argument("name", choices=sorted(emote.GESTURES))
        if name == "run":
            x.add_argument("--execute", action="store_true")
            x.add_argument("--estop-confirmed", action="store_true")
    a = ap.parse_args()
    return {"list": cmd_list, "plan": cmd_plan, "run": cmd_run, "demo": cmd_demo}[
        a.cmd
    ](a)


if __name__ == "__main__":
    sys.exit(main())
