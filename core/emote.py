"""Emotion expressed in motion: short joint-space gestures around home.

Every gesture is a list of offsets from the home pose and ends back at home.
Offsets stay inside small per-joint limits, every point and every straight
joint path between points passes the same envelope check as the hand-eye
poses, and speed is a fraction of the cap, never more.
"""

from __future__ import annotations

import random
from dataclasses import dataclass

from core import trajectory, ur3e

Joints = tuple[float, ...]

# Largest offset from home per joint, in degrees: pan, shoulder, elbow, wrist 1,
# wrist 2, wrist 3. Bold on purpose: each bound sits at least
# 15 degrees inside the single-joint envelope around home (pan 60, shoulder 40,
# elbow 90, wrist 1 90, wrist 2 70), and every pose and path is still checked
# by ur3e.violations. At home the shoulder, elbow and wrist 1 axes all point
# at the person, so they swing the arm sideways, never toward them.
LIMITS = (45.0, 25.0, 50.0, 60.0, 50.0, 90.0)


@dataclass(frozen=True)
class Gesture:
    meaning: str
    offsets: tuple[Joints, ...]
    fraction: float  # of the maximum joint speed; slow reads calm, fast excited


def _o(pan=0.0, shoulder=0.0, elbow=0.0, w1=0.0, w2=0.0, w3=0.0) -> Joints:
    return (pan, shoulder, elbow, w1, w2, w3)


HOME = _o()

GESTURES: dict[str, Gesture] = {
    "ready": Gesture(
        "idle, waiting for the person: sways and breathes",
        (
            _o(shoulder=6, elbow=-10, w1=4, w2=10),
            _o(shoulder=-6, elbow=10, w1=-4, w2=-10),
            HOME,
        ),
        0.27,
    ),
    "think": Gesture(
        "deciding on a move: cocks its head and looks aside",
        (
            _o(pan=10, w1=25, w2=20),
            _o(pan=10, w1=25, w2=20, w3=30),
            HOME,  # straight home from the look aside: the turn waits on it
        ),
        0.33,
    ),
    "nod": Gesture(
        # At home no joint pitches the head (B10): wrist 1 first rolls wrist 2's
        # axis 48 deg off vertical (the elbow keeps the tip within 3 cm
        # sideways), then wrist 2 pitches it and pan cancels the yaw: 22 deg
        # down, 5 up, down, home. ~2.8 s at 1.0 (the old
        # one-bob roll read as a head tilt).
        "acknowledges a move: tilts its head and nods twice, yes",
        (
            _o(elbow=12, w1=-60),
            _o(pan=-21, elbow=12, w1=-60, w2=30),
            _o(pan=4.5, elbow=12, w1=-60, w2=-7),
            _o(pan=-21, elbow=12, w1=-60, w2=30),
            HOME,
        ),
        0.8,
    ),
    "taunt": Gesture(
        "teasing: leans aside and wags its wrist hard, na-na-na",
        (
            _o(shoulder=-15, elbow=25, w1=-10),
            _o(shoulder=-15, elbow=25, w1=-10, w2=15, w3=80),
            _o(shoulder=-15, elbow=25, w1=-10, w2=-15, w3=-80),
            _o(shoulder=-15, elbow=25, w1=-10, w2=15, w3=80),
            _o(shoulder=-15, elbow=25, w1=-10, w2=-15, w3=-80),
            HOME,
        ),
        0.8,
    ),
    "shake": Gesture(
        "an angry no: a draw or a refused move, the whole arm whips side to side",
        (
            _o(pan=35, w1=-15, w2=25),
            _o(pan=-35, w1=-15, w2=-25),
            _o(pan=35, w1=-15, w2=25),
            _o(pan=-35, w1=-15, w2=-25),
            HOME,
        ),
        1.0,
    ),
    "no": Gesture(
        # The social "no": wrist 2 alone, vertical at home, so
        # the head turns left and right as seen by the player while the arm
        # stays home; tip +-145 mm (shake: +-385 mm), ~2.6 s at 1.0.
        "a gentle no: shakes its head, the arm stays still",
        (_o(w2=25), _o(w2=-25), _o(w2=25), _o(w2=-25), HOME),
        0.5,
    ),
    "celebrate": Gesture(
        # Was "joy" (same motion, on the arm 2026-11-17 and URSim 2026-11-12).
        "the robot won: rears up, sways and spins its wrist",
        (
            _o(pan=15, shoulder=-15, elbow=30, w3=90),
            _o(pan=-15, shoulder=-15, elbow=30, w3=-90),
            _o(pan=15, shoulder=-15, elbow=30, w3=90),
            _o(pan=-15, shoulder=-15, elbow=30, w3=-90),
            HOME,
        ),
        1.0,
    ),
    "rage": Gesture(
        "furious at a cheat: thrashes left and right with the wrist flailing",
        (
            _o(shoulder=20, elbow=-40, w1=30, w2=30, w3=90),
            _o(shoulder=-20, elbow=40, w1=-30, w2=-30, w3=-90),
            _o(shoulder=20, elbow=-40, w1=30, w2=30, w3=90),
            _o(shoulder=-20, elbow=40, w1=-30, w2=-30, w3=-90),
            HOME,
        ),
        1.0,
    ),
    "bow": Gesture(
        # A calm, deeper version of the nod: the game is over, whoever won.
        "a draw or the robot lost: one slow, deep bow",
        (_o(w1=-35), HOME),
        0.33,
    ),
    "wave": Gesture(
        # Wrist 2 sways the hand, wrist 3 twists it, at home (web social mirror,
        # "hello roberto"; ~2.1 s at 1.0).
        "greets the person back: a small, friendly wave of the hand",
        (_o(w2=12, w3=25), _o(w2=-12, w3=-25), _o(w2=12, w3=25), HOME),
        0.4,
    ),
    "mad": Gesture(
        # Asked for ("show me mad"): tense and sharp, all in the wrist, the
        # arm stays home. Not yet run on the arm (2026-11-21).
        "angry on request: a stiff tilt and sharp wrist snaps",
        (
            _o(w1=-12, w2=22, w3=-35),
            _o(w1=-12, w2=-22, w3=35),
            _o(w1=-12, w2=22, w3=-35),
            HOME,
        ),
        0.9,
    ),
    "sad": Gesture(
        "sad on request: droops slowly, head low and turned away",
        (_o(pan=-8, w1=-30, w2=-12), HOME),
        0.27,
    ),
    "shrug": Gesture(
        "does not know: lifts up a little and tilts the hand both ways",
        (
            _o(shoulder=-8, elbow=14, w2=22),
            _o(shoulder=-8, elbow=14, w2=-22),
            HOME,
        ),
        0.5,
    ),
    "ragequit": Gesture(
        "the robot lost: whips away and leans back, sulking",
        (
            _o(pan=40, w2=40),
            _o(pan=40, shoulder=-20, elbow=35, w1=40, w2=40),
            HOME,
        ),
        1.0,
    ),
}

# The face on the screen while a gesture runs (the web UI's moods).
MOOD_OF = {
    "ready": "idle",
    "think": "idle",
    "no": "idle",  # a calm refusal: the head says it, the face stays neutral
    "nod": "happy",
    "wave": "happy",
    "celebrate": "happy",
    "taunt": "happy",
    "bow": "sad",
    "sad": "sad",
    "mad": "mad",
    "shake": "mad",
    "rage": "mad",
    "ragequit": "mad",
    "shrug": "confused",
}
MOODS = ("happy", "sad", "mad", "confused", "idle")

# Game events that have a gesture. Anything else gets none.
GESTURE_OF = {
    "robot_won": "celebrate",
    "human_won": "bow",
    "draw": "bow",
    "illegal": "shake",
    "cheat": "rage",  # the person breaks the rules on the board (core/loop.py)
    "human_moved": "nod",
    "robot_turn": "think",
    "waiting": "ready",
}


# Variety for outcomes (the runner): (gentle, bold). The first gentle one is the
# default; bold ones join only with --cheat-gestures (on in roberto.sh since
# 2026-12-12). "cheat" and "illegal" are bold only: a hand may be at the board.
# The win and loss gestures (big ones included) wait for the
# idle hand guard like any social gesture; the runner plays no "illegal" one.
OUTCOME_GESTURES: dict[str, tuple[tuple[str, ...], tuple[str, ...]]] = {
    # Happy and cheeky when he wins, mad when he loses (a long
    # loss with --knock-off pushes a cube off the board instead).
    "robot_won": (("celebrate", "taunt", "nod"), ()),
    "human_won": (("mad", "ragequit", "shake"), ()),
    "draw": (("bow", "shrug", "nod"), ()),
    "cheat": ((), ("rage", "shake", "taunt", "mad")),
    "illegal": ((), ("shake", "mad")),
}


def pick_outcome(event: str, last: str | None, rng: random.Random, bold: bool = False) -> str | None:
    """A gesture for an outcome, never `last` when there is a choice: the
    pool's first on the first call (`last` None), then a random other one."""
    gentle, loud = OUTCOME_GESTURES[event]
    pool = gentle + (loud if bold else ())
    if not pool:
        return None
    if last is None:
        return pool[0]
    return rng.choice([g for g in pool if g != last] or list(pool))


def gesture_for(event: str, ok: bool, winner: str | None, robot: str) -> str | None:
    """The gesture for a session Outcome (its event, ok and winner fields)."""
    if event == "game_over":
        if winner is None:
            return GESTURE_OF["draw"]
        return GESTURE_OF["robot_won" if winner == robot else "human_won"]
    if event == "rejected" or not ok:
        return GESTURE_OF["illegal"]
    return None


def waypoints(name: str, home: Joints = ur3e.HOME_DEG) -> list[Joints]:
    g = GESTURES[name]
    return [tuple(h + o for h, o in zip(home, off, strict=True)) for off in g.offsets]


def problems(name: str, home: Joints = ur3e.HOME_DEG) -> list[str]:
    """Why a gesture must not run. Empty means it may."""
    g = GESTURES[name]
    bad = []
    if g.offsets[-1] != HOME:
        bad.append("does not end at home")
    if not 0 < g.fraction <= trajectory.SPEED_FRACTION:
        bad.append(f"speed fraction {g.fraction} above the cap")
    for off in g.offsets:
        for j, (o, lim) in enumerate(zip(off, LIMITS, strict=True)):
            if abs(o) > lim:
                bad.append(f"joint {j} offset {o} beyond the limit {lim}")
    prev = home
    for i, q in enumerate(waypoints(name, home)):
        if q == prev:
            # A zero-length movej is no pause on the arm, and the run's
            # checkpoints collapse it: say what is meant with real motion.
            bad.append(f"waypoint {i + 1} repeats the one before it")
        v = ur3e.violations(q) or ur3e.path_violations(prev, q)
        if v:
            bad.append(v[0])
        prev = q
    return bad
