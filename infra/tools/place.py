#!/usr/bin/env python3
"""Teach the board and token supply by touch-off, then place tokens. Runs on the Mac.

The arm is driven like the hand-eye run: URScript `movej` on port 30002 and the
pose read back on 30003, both from the NUC. No ROS, no MoveIt. Every joint
target comes from core/place.py and is checked against the envelope first.

    place.py where                      tip position now (pendant and base_link)
    place.py teach table|cell0|cell2|cell6|supply
                                        store the tip position now (tool vertical)
    place.py show                       the stored state and the nine cells
    place.py plan CELL                  plan a pick-and-place, nothing moves
    place.py grip open|close|status     the gripper only
    place.py check CELL|supply --execute --estop-confirmed
                                        hover, creep to 3 cm above, back home
    place.py place CELL --execute --estop-confirmed [--step]
    place.py clear CELL SQUARE [--execute --estop-confirmed] [--step]
                                        Roberto's cube from cell 0-8 back onto
                                        staging Square 1-6; without the flags
                                        only the plan
    place.py hover X Y --execute --estop-confirmed
                                        tool vertical, tip 10 cm up at pendant X Y (m)
    place.py home --execute --estop-confirmed
    place.py goto X Y Z --execute --estop-confirmed
                                        from a vertical pose, tip straight to X Y Z (m)
    place.py over CELL|cube|mat --execute --estop-confirmed
                                        hover over a cell, the camera's cube, or
                                        bare mat beside the board
    place.py status                     Remote, safety and the arm, read-only
    place.py probe [table|board|supply|cell_zN|staging_zN] --execute --estop-confirmed
                                        creep down until the force sensor feels
                                        contact, store the tip, back up 3 cm;
                                        cell_z0..8 / staging_z1..6 store only
                                        that cell's / square's own height
    place.py tool-length M | reset-heights
    place.py shift DX_MM DY_MM [--dz MM] [--write]
                                        move the board cells by an offset seen on
                                        the board, no motion (shift --help: signs)
    place.py payload KG [CX CY CZ]      the payload every program sets (pendant Measure)
    place.py camera-check [--image F]   one frame: board markers, cells
                                        EMPTY/X/O, staging cube pose, and
                                        ~/.hri/camera_check.png; no motion
    place.py self-test [--cubes 1|2|0] [--camera] [--step]
                       [--execute --estop-confirmed]
                                        S1 -> 4 (S2 -> 1 -> S2) -> 0 -> 8 -> S1;
                                        without the flags only the plans
    place.py halt                       stopj now, and refuse further moves until
                                        `place.py clear-halt`

With the camera (infra/tools/vision.py) the board and the cube come from the
image and only the heights are probed: probe table, over 4, probe board, then
place. Nobody needs to jog.

Per-target heights (optional): `probe cell_z3` stores cell 3's contact height
in lab.json `cell_z[3]`, `probe staging_z1` Square 1's in `staging_z[0]` (with a
backup). A cell or square with its own height is grasped/released from it
instead of the board mean / the table; XY are unchanged, and cell0/2/6 keep
their meaning (the XY+z touch-offs the board is fitted to). `show` prints the
press-in per cell.

Touch-offs: pendant in Local, jog the closed fingertips down until they just
touch, then `teach`. Heights are taken with the same tool length the plans use,
so its error cancels. Cells 0, 2 and 6 are numbered as core/place.py
numbers them: row-major from the corner nearest marker 0.

Nothing moves without BOTH flags. `--estop-confirmed` means a person is at the
E-stop right now; it is never implied by an earlier session.
"""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import shutil
import subprocess
import sys
import time
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from core import place, ur3e  # noqa: E402
from core import urscript as us  # noqa: E402
from core.frames import pendant_to_base_link  # noqa: E402

TOOLS = Path(__file__).resolve().parent
STATE = Path(os.environ.get("HRI_LAB_FILE", Path.home() / ".hri" / "lab.json"))
GRIPPER_PY = ROOT / "ros2_ws/src/hri_tictactoe/hri_tictactoe/gripper.py"
# URSim on this Mac: scripts run here, not on the NUC. URSim has remote control
# switched off and no gripper URCap, so the Remote check and the gripper are
# skipped. Only ever against a loopback address, which the real arm is not.
SIM = os.environ.get("HRI_URSIM") == "1"
LOOPBACK = ("127.0.0.1", "localhost", "::1")
ROBOT = os.environ.get("HRI_ROBOT_IP", LOOPBACK[0] if SIM else "192.168.2.100")
PITCH = 0.06
FLOOR_MARGIN = 0.003  # never command the tip lower than the table plus this
HOME_TOL_DEG = 3.0
SPEED = {
    False: (4.0, math.pi),
    True: (4.0, math.pi),
}  # (a rad/s^2, v rad/s); full speed, near the table too
# The last core.place.CREEP_M (15 mm) down onto a cell (Move.creep): slow, so
# the cube meets the paper without the descent's momentum (2026-11-18: a
# PROTECTIVE_STOP at cell 0). The leading joint at 0.15 rad/s is ~4 cm/s.
# The creep starts from rest: no blend at its first waypoint (urscript()).
CREEP = (1.0, 0.15)


def speed_scale() -> float:
    """HRI_SPEED_SCALE (0, 1]: every move's speed and acceleration times this.
    The pendant slider in the lab is fixed at 100 %, so first runs at a new
    speed are slowed here and raised step by step."""
    v = float(os.environ.get("HRI_SPEED_SCALE", "1"))
    if not 0 < v <= 1:
        raise SystemExit(f"HRI_SPEED_SCALE {v} outside (0, 1]")
    return v


BLEND = 0.002  # m; waypoints are 10 mm apart
blends = us.blends
# Moves refuse to start, and stop at once, while this file exists on the
# machine that runs them (the NUC, or this Mac for URSim and the tests).
HALT_FLAG = "/tmp/kai_halt"
MOVE_SLACK_S = 15.0
# No move waits less than this before it is called stuck (stopj): the return
# home of the blended pick and place hit 17 s and stopped just short of home
# (lab, 2026-11-18, slider maybe below 100 %).
MOVE_MIN_LIMIT_S = 25.0
MOVE_TIME_FACTOR = 2.5  # of the time the move needs at its speed
# 2F-85: POS 0 is 85 mm open, about 230 is shut. 90 leaves ~52 mm, a 40 mm cube
# plus 6 mm a side, so opening at the board does not knock the neighbours.
OPEN_POS = 90
PICK_OPEN_POS = 0  # full 85 mm over the supply: no neighbours there to knock
# Release on the board: just wider than a held 40 mm cube (POS ~170), so the
# fingers do not swing into the cubes on the neighbouring cells (lab, 2026-11-18).
RELEASE_POS = 152
# With cubes on several staging squares (roberto_runner --staging-squares > 1)
# the squares are 65 mm apart and the fingers are ~20 mm thick each (POS 75 gave
# ~100 mm outside, lab 2026-11-25): any wide opening lands on the neighbour.
# The pick opens like the release on the board (RELEASE_POS):
# about 43-45 mm between the pads, so the cube on its square must sit within ~2 mm
# and square to the printed outline, or the fingers come down on its top.
STAGING_MULTI_OPEN_POS = RELEASE_POS
# The open before a pick on the board (clear_plan: Roberto's cube back to a
# square): only to RELEASE_POS, never full, the neighbours are 60 mm away.
BOARD_PICK_LABEL = "open on board"


def open_pos(label: str) -> int:
    """Gripper POS for an opening step: narrow at the release on the board and
    before a pick on it, full over the supply in place.py, OPEN_POS otherwise."""
    if label in ("release", BOARD_PICK_LABEL):
        return RELEASE_POS
    return PICK_OPEN_POS if label == "open" else OPEN_POS
MIN_HELD_POS = 120  # gripper POS below this is not a cube between the fingers
GRIP = {"speed": 255, "force": 60}
NAMES = ("table", "cell0", "cell2", "cell6", "supply")


# state


def load() -> dict:
    if STATE.exists():
        return json.loads(STATE.read_text())
    return {"tool_length": ur3e.GRIPPER_LENGTH, "supply": [], "next_supply": 0}


def save(s: dict) -> None:
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(s, indent=2))


def xyz(v: list[float]) -> place.XYZ:
    return (float(v[0]), float(v[1]), float(v[2]))


def envelope(s: dict) -> place.Envelope:
    if "table" not in s:
        raise SystemExit("teach the table first: place.py teach table")
    return place.Envelope(
        floor_z=s["table"][2] + FLOOR_MARGIN, tool_length=s["tool_length"]
    )


def cells(s: dict) -> list[place.XYZ]:
    """Touched-off cells if taught (z: lab.json `cell_z` per cell, else the
    mean), else the camera's (vision.py board) at the probed board height.
    XY from the camera, never Z."""
    if all(k in s for k in ("cell0", "cell2", "cell6")):
        errs = place.board_shape_errors(
            xyz(s["cell0"]), xyz(s["cell2"]), xyz(s["cell6"]), PITCH
        )
        if errs:
            raise SystemExit(
                "board touch-offs do not form the board: " + "; ".join(errs)
            )
        try:
            return place.board_cells(
                xyz(s["cell0"]), xyz(s["cell2"]), xyz(s["cell6"]), s
            )
        except place.PlanError as e:
            raise SystemExit(f"refusing: {e}") from e
    if "camera_cells" in s:
        if "board" not in s:
            raise SystemExit(
                "probe the board height first: place.py probe board, "
                "with the tip above the board"
            )
        z = s["board"][2]
        return [(c[0], c[1], z) for c in s["camera_cells"]]
    raise SystemExit("no board: teach cell0, cell2 and cell6, or run vision.py board")


def has_board(s: dict) -> bool:
    return all(k in s for k in ("table", "cell0", "cell2", "cell6"))


def staging_spot(s: dict, square: int = 0) -> place.XYZ:
    """Printed staging square `square` (0 = Square 1), tip on the table, laid
    out from the board touch-offs exactly as roberto_runner and play.py do.
    Height: lab.json `staging_z` for that square if probed, else the table.
    Only without a touched-off board: lab.json `supply`. The supply list is
    not moved by `place.py shift` and was 15 mm off (2026-11-18 audit)."""
    if has_board(s):
        from core import board_frame, rigid

        t = board_frame.from_touchoffs(s["cell0"], s["cell2"], s["cell6"])
        sx, sy = board_frame.STAGING[square]
        p = rigid.apply(t, (sx, sy, 0.0))
        try:
            z = place.lab_surface_z(s, "staging_z", float(s["table"][2]))[square]
        except place.PlanError as e:
            raise SystemExit(f"refusing: {e}") from e
        return (p[0], p[1], z)
    if not s.get("supply") or square >= len(s["supply"]):
        raise SystemExit(f"no staging square {square + 1}: teach the board (cell0/2/6)")
    return xyz(s["supply"][square])


def supply_spot(s: dict) -> place.XYZ:
    """Staging square 1 from the board touch-offs (staging_spot); without a
    board, a taught supply spot, else the cube vision.py found, on the table."""
    if has_board(s):
        return staging_spot(s, 0)
    if s.get("supply"):
        return xyz(s["supply"][s.get("next_supply", 0) % len(s["supply"])])
    if "camera_cube" in s:
        if "table" not in s:
            raise SystemExit("probe the table first: place.py probe table")
        c = s["camera_cube"]
        return (c[0], c[1], s["table"][2])
    raise SystemExit(
        "no supply: teach one (place.py teach supply) or run vision.py cube"
    )


# the real world (ssh)


def _ssh(script: str, timeout: int = 60) -> str:
    """Run a python script on the NUC. Base64 in the command: stdin does not
    survive the ssh helper."""
    if SIM:
        if ROBOT not in LOOPBACK:
            raise SystemExit(
                f"refusing: HRI_URSIM=1 is for URSim on this Mac, "
                f"but the robot address is {ROBOT}"
            )
        r = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return r.stdout + r.stderr
    b64 = base64.b64encode(script.encode()).decode()
    res = subprocess.run(
        [
            str(TOOLS / "sshnuc"),
            # A file per call: halt() runs while a move's script runs.
            f"f=$(mktemp /tmp/kai_place.XXXXXX); echo {b64} | base64 -d > $f; "
            "python3 $f; rc=$?; rm -f $f; exit $rc",
        ],
        capture_output=True,
        text=True,
        timeout=timeout,
        check=False,
    )
    return res.stdout + res.stderr


def _json(text: str, what: str) -> dict:
    for line in reversed(text.strip().splitlines()):
        if line.startswith("{"):
            return json.loads(line)
    raise SystemExit(
        f"{what}: no answer. Last output: {text.strip()[-300:] or 'nothing'} "
        "(is the Mac on the airobotics WiFi and the key authorised on the NUC?)"
    )


RT = r"""
import socket, struct, json, time, math, sys
def packets():
    s = socket.create_connection(("__ROBOT__", 30003), timeout=5)
    def rd(k):
        b = b""
        while len(b) < k:
            c = s.recv(k - len(b))
            if not c: raise IOError("closed")
            b += c
        return b
    while True:
        n = struct.unpack(">i", rd(4))[0]; body = rd(n - 4)
        yield struct.unpack(">6d", body[248:296])
"""

READ = (
    RT
    + r"""
print(json.dumps({"q": next(packets())}))
"""
)

LOST = r"""
def kai_lost(why):
    # Feedback gone with the program running: stopj first, then latch a halt.
    try:
        s = socket.create_connection(("__ROBOT__", 30002), timeout=5)
        s.sendall(b"def kai_stop():\n  stopj(20.0)\nend\n"); time.sleep(0.5)
        stop = "sent"
    except Exception: stop = "unconfirmed"
    try:
        import fcntl
        with open("__HALT__.lock", "w") as lk:
            fcntl.flock(lk, fcntl.LOCK_EX)
            with open("__HALT__", "a") as fh: fh.write("feedback\n")
        latched = True
    except Exception: latched = False
    print(json.dumps({"ok": False, "halted": True, "stop": stop, "latched": latched, "why": why})); sys.exit()
"""

RUN = (
    RT
    + r"""
import os
prog, checkpoints, limit = __PROG__, __CHECKPOINTS__, __LIMIT__
if os.path.exists("__HALT__"):
    print(json.dumps({"ok": False, "halted": True})); sys.exit()
feed = packets()
next(feed)  # listen before sending, so no part of the motion is missed
c = socket.create_connection(("__ROBOT__", 30002), timeout=5)
t0 = time.time(); still = 0; i = 0; n = 0
"""
    + LOST
    + r"""
try:
    c.sendall(prog.encode())
    for q in feed:
        n += 1
        if n % 25 == 0 and os.path.exists("__HALT__"):
            # Stop here too: halt()'s own stopj may have gone out before this
            # program started and been replaced by it.
            c = socket.create_connection(("__ROBOT__", 30002), timeout=5)
            c.sendall(b"def kai_stop():\n  stopj(20.0)\nend\n"); time.sleep(0.5)
            print(json.dumps({"ok": False, "halted": True, "q": q})); sys.exit()
        def err(t):
            return max(abs(a - b) for a, b in zip(q, t))
        # Checkpoints are passed in order and only the last one is arrival, so a
        # gesture crossing home midway is not done, whatever the speed slider says.
        while i < len(checkpoints) - 1 and err(checkpoints[i]) < math.radians(1.0):
            i += 1
        last = i == len(checkpoints) - 1
        still = still + 1 if last and err(checkpoints[-1]) < math.radians(0.3) else 0
        if still >= 10:
            print(json.dumps({"ok": True, "q": q})); sys.exit()
        if time.time() - t0 > limit:
            # A program sent on 30002 runs to its end without us: halt it.
            c = socket.create_connection(("__ROBOT__", 30002), timeout=5)
            c.sendall(b"def kai_stop():\n  stopj(20.0)\nend\n"); time.sleep(0.5)
            print(json.dumps({"ok": False, "q": q})); sys.exit()
    kai_lost("stream ended")
except Exception as e:
    kai_lost(repr(e))
"""
)

HALT = r"""
import socket, os
# First: no motion script starts or goes on. One owner per line, so a halt on
# top of another's adds to the flag and clear_halt(owner) lifts only its own.
import fcntl
with open("__HALT__.lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    with open("__HALT__", "a") as fh:
        fh.write("__OWNER__\n")
c = socket.create_connection(("__ROBOT__", 30002), timeout=5)
c.sendall(b"def kai_stop():\n  stopj(20.0)\nend\n")
print('{"halted": true}')
"""

# The dashboard's two answers (safety status, Remote), read as soon as both
# lines are in: a fixed 0.5 s sleep here cost every checked move (3 a
# placement, one right after the release) and every readiness check half a
# second (lab 2026-12-05: the dwell before the lift). An answer missing after
# DASH_WAIT_S reads as not NORMAL or not Remote: refused, never let through.
DASH_WAIT_S = 2.0
DASH = r"""
def _dash_status():
    _s = socket.create_connection(("__ROBOT__", 29999), timeout=5)
    _s.recv(200)
    _s.sendall(b"safetystatus\nis in remote control\n")
    _buf, _t = b"", time.time()
    while time.time() - _t < __DASH_WAIT__:
        _i = _buf.find(b"Safetystatus")
        if _i >= 0 and _buf[_i:].count(b"\n") >= 2:
            break
        _s.settimeout(max(0.05, __DASH_WAIT__ - (time.time() - _t)))
        try:
            _chunk = _s.recv(400)
        except socket.timeout:
            break
        if not _chunk:
            break
        _buf += _chunk
    _s.close()
    return _buf.decode(errors="replace")
""".replace("__DASH_WAIT__", repr(DASH_WAIT_S))

STATUS = (
    "import socket, time, json\n"
    + DASH
    + r"""
out = _dash_status()
print(json.dumps({"normal": "NORMAL" in out, "remote": "true" in out, "raw": out.strip()}))
"""
)

# Readiness in one call: safety, Remote and where the arm is (robot_ok + read_q).
READY = (
    RT
    + DASH
    + r"""
out = _dash_status()
print(json.dumps({"normal": "NORMAL" in out, "remote": "true" in out, "raw": out.strip(),
                  "q": next(packets())}))
"""
)

# A move from a planned start (run_move(start=...)): the previous move's
# arrival, not a fresh read_q. On the NUC, before the program goes out: safety
# NORMAL and Remote as robot_ok, and every joint within START_TOL_DEG of that
# start, otherwise the controller stops and refuses the move.
START_TOL_DEG = 0.5
START_GUARD = DASH + r"""
_st = _dash_status()
if "NORMAL" not in _st:
    print(json.dumps({"ok": False, "refused": "safety status is not NORMAL: " + _st.strip()})); sys.exit()
if not __SIM__ and "true" not in _st:
    print(json.dumps({"ok": False, "refused": "pendant is not in Remote: commands would be silently ignored"})); sys.exit()
_start, _tol = __START__, __START_TOL__
_q = next(packets())
_off = max(abs(a - b) for a, b in zip(_q, _start))
if _off > _tol:
    _c = socket.create_connection(("__ROBOT__", 30002), timeout=5)
    _c.sendall(b"def kai_stop():\n  stopj(20.0)\nend\n"); time.sleep(0.5)
    print(json.dumps({"ok": False, "q": _q, "refused": "the arm is not where the move starts: "
                      "%.2f deg off (limit %.2f)" % (math.degrees(_off), math.degrees(_tol))}))
    sys.exit()
"""
_FEED = "feed = packets()\n"
assert RUN.count(_FEED) == 1
CHECKED_RUN = RUN.replace(_FEED, START_GUARD.lstrip("\n") + _FEED)

GRIPPER = r"""
__GRIPPER__
import json, os
# The halt flag holds the gripper too (it is no URScript move): checked here,
# in the same call, and again before every command that moves it (activate
# can stroke and waits up to 15 s). Above, gripper.py only defines (its
# __future__ import must stay first).
class _Halted(Exception): pass
def _chk():
    if os.path.exists("__HALT__"): raise _Halted
try:
    _chk()
    with Gripper("__ROBOT__") as g:
        g.guard = _chk
        g.activate()
        action = "__ACTION__"
        if action == "open":
            g.move(__OPEN__, __SPEED__, __FORCE__)
        elif action == "close":
            g.grasp(255, __SPEED__, __FORCE__)
        print(json.dumps(g.status()))
except _Halted:
    print(json.dumps({"halted": True}))
"""


def read_q() -> place.Joints:
    q = _json(_ssh(READ.replace("__ROBOT__", ROBOT), 30), "reading the robot")["q"]
    return tuple(math.degrees(v) for v in q)


def _status_why(d: dict) -> str:
    """'' if the dashboard answer says ready, else why not."""
    if not d["remote"] and not SIM:
        return "pendant is not in Remote: commands would be silently ignored"
    if not d["normal"]:
        return f"safety status is not NORMAL: {d['raw']}"
    return ""


def robot_ok(timeout: int = 30) -> tuple[bool, str]:
    d = _json(_ssh(STATUS.replace("__ROBOT__", ROBOT), timeout), "asking the robot")
    why = _status_why(d)
    return not why, why


def ready() -> tuple[bool, str, place.Joints]:
    """robot_ok and read_q in one ssh call: (ok, why not, joints in degrees)."""
    d = _json(_ssh(READY.replace("__ROBOT__", ROBOT), 30), "asking the robot")
    why = _status_why(d)
    return not why, why, tuple(math.degrees(v) for v in d["q"])


def dedupe(waypoints: tuple[place.Joints, ...]) -> list[place.Joints]:
    """Drop waypoints within 0.05 deg of the one before; the last always stays."""
    out: list[place.Joints] = []
    for q in waypoints:
        if out and max(abs(a - b) for a, b in zip(q, out[-1], strict=True)) < 0.05:
            out[-1] = q
        else:
            out.append(q)
    return out


def payload(s: dict | None = None) -> tuple[float, tuple[float, float, float]]:
    """(kg, centre of gravity) every motion program sets: lab.json if
    measured (place.py payload), else the defaults in core/ur3e.py."""
    p = (s if s is not None else load()).get("payload")
    if p:
        return float(p[0]), (float(p[1]), float(p[2]), float(p[3]))
    return ur3e.PAYLOAD_KG, ur3e.PAYLOAD_COG


def urscript(
    m: place.Move,
    start: place.Joints,
    env: place.Envelope,
    scale: float = 1.0,
    load_: tuple[float, tuple[float, float, float]] | None = None,
    accel: float | None = None,
) -> str:
    """The checked program for one move from `start` (core/urscript.py).
    `accel`: the ramp (rad/s^2) before `scale` of every waypoint but the creep
    (every placement move is `slow`; SPEED is the same either way), default
    SPEED's; at most us.HARD_MAX_ACCEL (hard mode). The creep keeps CREEP."""
    if not 0 < scale <= 1:
        raise ValueError(f"speed scale {scale} outside (0, 1]")
    a, v = SPEED[m.slow]
    if accel is not None:
        if not a <= accel <= us.HARD_MAX_ACCEL:
            raise ValueError(f"ramp {accel} outside [{a}, {us.HARD_MAX_ACCEL}]")
        a = accel
    wps = dedupe(m.waypoints)
    first_creep = len(wps) - min(m.creep, len(wps))
    radii = blends(wps, BLEND)
    if first_creep > 0:
        # An exact stop where the creep begins: a blend there would carry the
        # fast descent's speed into the last CREEP_M onto the cell.
        radii[first_creep - 1] = 0.0
    moves = []
    for i, (q, r) in enumerate(zip(wps, radii, strict=True)):
        ai, vi = CREEP if i >= first_creep else (a, v)
        moves.append(us.MoveJ(q, ai * scale, vi * scale, r))
    try:
        ceiling = us.MAX_ACCEL if accel is None else us.HARD_MAX_ACCEL  # a fixed ceiling, not the request
        return us.emit("place", moves, start, us.for_envelope(env, ceiling), load_ or payload())
    except us.UnsafeProgramError as e:
        raise SystemExit(f"refusing {m.label}: {e}") from e


class Halted(SystemExit):
    """The move was stopped by halt(); the arm is where `q` says."""

    def __init__(
        self, label: str, q: place.Joints | None, note: str = "", unconfirmed: bool = False
    ) -> None:
        super().__init__(f"{label}: halted{note}")
        self.q = q
        self.unconfirmed = unconfirmed


def halted(label: str, d: dict) -> Halted:
    """The Halted for a RUN answer. A lost feedback stream says whether the
    stopj went out: unconfirmed means the arm may still be moving."""
    q = d.get("q")
    note = ""
    unconfirmed = False
    if d.get("stop"):
        sent = d["stop"] == "sent"
        latched = d.get("latched", True)
        note = (
            f" (lost the arm's feedback: {d.get('why')}; "
            f"stop {'sent' if sent else 'unconfirmed'}, "
            f"halt {'latched' if latched else 'NOT latched'}"
        )
        unconfirmed = not (sent and latched)
        note += ": USE THE E-STOP)" if unconfirmed else ")"
    return Halted(
        label, tuple(math.degrees(x) for x in q) if q else None, note, unconfirmed
    )


class HaltFailedError(RuntimeError):
    """The halt was not confirmed: the arm may still be moving."""


def halt(owner: str = "operator") -> None:
    """stopj on the arm now, and refuse further moves until clear_halt().
    Raises HaltFailedError unless the NUC confirmed both. `owner` is added
    to the flag, so play.py only ever lifts its own halts."""
    script = (
        HALT.replace("__ROBOT__", ROBOT)
        .replace("__HALT__", HALT_FLAG)
        .replace("__OWNER__", owner)
    )
    try:
        out = _ssh(script, 10)
    except (subprocess.TimeoutExpired, OSError) as e:
        raise HaltFailedError(f"halt not sent: {e}") from e
    if '{"halted": true}' not in out:
        raise HaltFailedError(
            f"halt not confirmed: {out.strip()[-200:] or 'no answer'}"
        )


CLEAR = r"""
import os, fcntl
f, owner = __FLAG__, __OWNER__
with open(f + ".lock", "w") as lk:
    fcntl.flock(lk, fcntl.LOCK_EX)
    if os.path.exists(f):
        left = [] if owner is None else [o for o in open(f).read().split() if o != owner]
        if left:
            open(f, "w").write("".join(o + "\n" for o in left))
        else:
            os.remove(f)
print('{"clear": %s}' % ("false" if os.path.exists(f) else "true"))
"""


def halt_pending() -> bool:
    """Whether a halt flag is set, by anyone. Checked before every gripper
    action: the gripper is not a URScript move, so nothing else stops it."""
    out = _ssh(
        f"import os\nprint('{{\"pending\": %s}}' % "
        f"('true' if os.path.exists({HALT_FLAG!r}) else 'false'))\n",
        30,
    )
    # Pending, or no answer at all: treat as halted.
    return '{"pending": false}' not in out


def clear_halt(owner: str | None = None) -> bool:
    """Lift `owner`'s halt, or every halt when None. True when none is left."""
    out = _ssh(
        CLEAR.replace("__FLAG__", repr(HALT_FLAG)).replace("__OWNER__", repr(owner)), 30
    )
    return '{"clear": true}' in out


def move_limit(m: place.Move, start: place.Joints, scale: float = 1.0) -> float:
    """Seconds a move may take before it is called stuck (stopj)."""
    _, v = SPEED[m.slow]
    steps = [
        max(abs(a - b) for a, b in zip(p, q, strict=True))
        for p, q in zip((start, *m.waypoints), m.waypoints, strict=False)
    ]
    creep = min(m.creep, len(steps))
    fast, slow = sum(steps[: len(steps) - creep]), sum(steps[len(steps) - creep :])
    need = math.radians(fast) / (v * scale) + math.radians(slow) / (CREEP[1] * scale)
    return max(MOVE_MIN_LIMIT_S, MOVE_SLACK_S + MOVE_TIME_FACTOR * need)


def run_move(
    m: place.Move,
    env: place.Envelope,
    scale: float = 1.0,
    start: place.Joints | None = None,
    accel: float | None = None,
) -> place.Joints:
    """Send one move and wait until the arm has settled on its last waypoint;
    returns where it settled (deg). Without `start` the program is planned from
    a fresh read_q. With `start` (the previous move's arrival) there is no
    read_q: the program is checked from `start`, and the NUC sends it only
    when safety is NORMAL, the pendant in Remote and the arm within
    START_TOL_DEG of `start` (else stopj and SystemExit), in the same call."""
    target = [math.radians(x) for x in m.waypoints[-1]]
    scale *= speed_scale()
    checked = start is not None
    q0 = start if start is not None else read_q()
    prog = urscript(m, q0, env, scale, accel=accel)  # accel: hard mode's ramp (urscript)
    limit = move_limit(m, q0, scale)
    body = RUN
    if checked:
        body = (
            CHECKED_RUN.replace("__SIM__", repr(SIM))
            .replace("__START__", repr([math.radians(x) for x in q0]))
            .replace("__START_TOL__", repr(math.radians(START_TOL_DEG)))
        )
    script = (
        body.replace("__ROBOT__", ROBOT)
        .replace("__HALT__", HALT_FLAG)
        .replace("__PROG__", repr(prog))
        .replace("__CHECKPOINTS__", repr([target]))
        .replace("__LIMIT__", f"{limit:.0f}")
    )
    d = _json(_ssh(script, int(limit) + 30), f"moving ({m.label})")
    if d.get("halted"):
        raise halted(m.label, d)
    if d.get("refused"):
        raise SystemExit(f"{m.label}: refused: {d['refused']}")
    if not d["ok"]:
        raise SystemExit(
            f"{m.label}: the arm did not arrive within {limit:.0f} s. Sent stopj: it "
            "decelerates and stays where it is. Check the pendant speed slider is at 100 %."
        )
    return tuple(math.degrees(x) for x in d["q"])


def gripper(action: str, open_pos: int = OPEN_POS) -> dict:
    """One gripper action in one ssh call. While a halt flag is set (anyone's)
    the NUC refuses before touching the gripper and this returns
    {"halted": True}: the halt_pending rule without its own round trip."""
    if SIM:
        if Path(HALT_FLAG).exists():
            return {"halted": True}
        print(f"[ursim] gripper {action}")
        return {
            "POS": 255 if action == "close" else open_pos,
            "OBJ": 2 if action == "close" else 3,
        }
    src = GRIPPER_PY.read_text().split("\ndef main()")[0]
    script = (
        GRIPPER.replace("__HALT__", HALT_FLAG)
        .replace("__GRIPPER__", src)
        .replace("__ROBOT__", ROBOT)
        .replace("__ACTION__", action)
        .replace("__OPEN__", str(open_pos))
        .replace("__SPEED__", str(GRIP["speed"]))
        .replace("__FORCE__", str(GRIP["force"]))
    )
    return _json(_ssh(script, 60), f"gripper {action}")


# commands


def fmt(p: tuple[float, ...]) -> str:
    return " ".join(f"{v * 1000:+7.1f}" for v in p) + " mm"


def both(p: tuple[float, ...]) -> str:
    """A pendant-frame point, also in base_link (core/frames.py)."""
    bx, by = pendant_to_base_link(p[0], p[1])
    return f"pendant {fmt(p)}   base_link {fmt((bx, by, p[2]))}"


def cmd_where(_: argparse.Namespace) -> int:
    s = load()
    q = read_q()
    t = place.tip(q, s["tool_length"])
    bx, by = pendant_to_base_link(t[0], t[1])
    print(f"joints (deg)   {' '.join(f'{v:7.1f}' for v in q)}")
    print(f"tip pendant    {fmt(t)}")
    print(f"tip base_link  {fmt((bx, by, t[2]))}")
    print(f"tool vertical  {'yes' if place.is_vertical(q) else 'NO'}")
    return 0


def cmd_teach(a: argparse.Namespace) -> int:
    s = load()
    q = read_q()
    if not place.is_vertical(q):
        print(
            f"refusing: tool is not vertical (within {place.VERTICAL_DEG} deg). "
            "Touch-offs only cancel the tool-length error with a vertical tool."
        )
        return 2
    t = list(place.tip(q, s["tool_length"]))
    if a.name == "supply":
        s.setdefault("supply", []).append(t)
        print(f"supply spot {len(s['supply']) - 1}: {both(tuple(t))}")
    else:
        s[a.name] = t
        print(f"{a.name}: {both(tuple(t))}")
    if a.name != "table" and "table" in s and t[2] < s["table"][2] - 0.005:
        print(
            "warning: this is more than 5 mm below the table touch-off. Re-teach one of them."
        )
    stale = [k for k in place.SURFACE_KEYS if s.get(k)]
    if a.name in ("table", "cell0", "cell2", "cell6") and stale:
        print(
            f"warning: {' and '.join(stale)} were probed on the old touch-offs and"
            " still apply: probe them again (cell_zN / staging_zN)"
        )
    save(s)
    return 0


def cmd_show(_: argparse.Namespace) -> int:
    s = load()
    print(f"state file {STATE}")
    print(
        f"tool length {s['tool_length']:.3f} m (assumed; touch-offs cancel its error)"
    )
    for k in ("table", "cell0", "cell2", "cell6"):
        print(f"{k:7s} {both(tuple(s[k])) if k in s else 'not taught'}")
    for i, p in enumerate(s.get("supply", [])):
        mark = "  <- next" if i == s.get("next_supply", 0) % len(s["supply"]) else ""
        print(f"supply{i} {both(tuple(p))}{mark}")
    if all(k in s for k in ("cell0", "cell2", "cell6")):
        errs = place.board_shape_errors(
            xyz(s["cell0"]), xyz(s["cell2"]), xyz(s["cell6"]), PITCH
        )
        print("board shape: " + ("ok" if not errs else "; ".join(errs)))
        try:
            board = place.board_cells(
                xyz(s["cell0"]), xyz(s["cell2"]), xyz(s["cell6"]), s
            )
        except place.PlanError as e:
            print(f"cell heights: {e}")
            board = place.board_cells(xyz(s["cell0"]), xyz(s["cell2"]), xyz(s["cell6"]))
        for i, c in enumerate(board):
            print(f"  cell {i}  {both(c)}")
        if has_board(s) and not errs:
            try:
                show_press_in(s)
            except SystemExit as e:
                print(f"no press-in: {e}")
    return 0


def press_in_table(s: dict) -> tuple[float, float, list[tuple[float, float, float]]]:
    """(Square 1 z the plan grasps at, the table z, and per cell: the z the
    plan releases on, the press-in of this plan, the press-in of a plan that
    ignores cell_z/staging_z). Probed heights are taken as the truth, the
    others as equal to the mean (core.place.press_in, the real formula)."""
    h = heights(s)
    table = float(s["table"][2])
    sq = staging_spot(s, 0)[2]
    flat = place.board_cells(xyz(s["cell0"]), xyz(s["cell2"]), xyz(s["cell6"]))
    rows = []
    for c, f in zip(cells(s), flat, strict=True):
        rows.append(
            (
                c[2],
                place.press_in(c[2], c[2], sq, sq, h),
                place.press_in(c[2], f[2], sq, table, h),
            )
        )
    return sq, table, rows


def show_press_in(s: dict) -> None:
    sq, _, rows = press_in_table(s)
    own = s.get("cell_z") or []
    src = "staging_z" if (s.get("staging_z") or [None])[0] is not None else "table"
    print(
        f"release heights, cube gripped on Square 1 at z {sq * 1000:+.1f} mm ({src}); "
        "press-in > 0 is into the paper:"
    )
    for i, (z, p_new, p_flat) in enumerate(rows):
        mark = "cell_z" if i < len(own) and own[i] is not None else "mean"
        print(
            f"  on cell {i}  z {z * 1000:+6.1f} mm ({mark})  press-in {p_new * 1000:+.1f} mm"
            f"  (flat board and table: {p_flat * 1000:+.1f} mm)"
        )


def heights(s: dict) -> place.Heights:
    """lab.json grasp and release heights: core.place.lab_heights, the one
    place their defaults live (release +RELEASE_CLEAR is added by core)."""
    return place.lab_heights(s)


def square_spot(s: dict, square: int) -> place.XYZ:
    """Staging Square `square` (1-6) for a test pick: needs the touched-off board
    and that square's probed height (a guessed one presses the cube in)."""
    from core import board_frame

    if not has_board(s):
        raise SystemExit("--square needs the touched-off board (cell0/2/6)")
    if not 1 <= square <= len(board_frame.STAGING):
        raise SystemExit(f"--square must be 1..{len(board_frame.STAGING)}")
    z = s.get("staging_z") or []
    if square > len(z) or z[square - 1] is None:
        raise SystemExit(f"Square {square} has no probed height: place.py probe staging_z{square}")
    return staging_spot(s, square - 1)


def make_plan(s: dict, cell: int, square: int | None = None) -> list[place.Step]:
    if not 0 <= cell <= 8:
        raise SystemExit("cell must be 0..8")
    src = supply_spot(s) if square is None else square_spot(s, square)
    try:
        c = cells(s)
        yaw = math.degrees(math.atan2(c[2][1] - c[0][1], c[2][0] - c[0][0]))
        return place.pick_and_place(
            ur3e.HOME_DEG,
            src,
            c[cell],
            envelope(s),
            heights(s),
            square_to=yaw,
        )
    except place.PlanError as e:
        raise SystemExit(f"no plan: {e}") from e


# A chained clear starts where the last one parked (its release), at most this
# above the next cell's hover height; within it of that height no climb first
# (the squares and cells differ by a few mm).
PARK_TOL_M = 0.005
# A chained clear's first move: up from the last square, across, down to the cube.
CHAIN_LABEL = "on to cube"


def clear_plan(
    s: dict, cell: int, square: int, start: place.Joints | None = None, park: bool = False
) -> list[place.Step]:
    """Roberto's own cube from board `cell` (0-8) back onto staging `square`
    (1-6), as pick and place runs, in three blended programs: open to
    RELEASE_POS at home; home, above the cell, the last CREEP_M down onto the
    cube from rest; grasp; lift, across, the last CREEP_M down onto the square
    from rest; release (release_m clamped at >= 0: the board's negative one
    would press the cube into the table), up, home. Heights from cells() and
    square_spot() (lab.json cell_z / staging_z; an unprobed square refuses).
    Chained tidying: `park`: the plan ends with the release
    (an exact stop, fingers open to RELEASE_POS round the cube on the square),
    no move after it. `start`, where a parked clear left the arm (vertical, at
    or below the hover height), replaces home and the open step: one blended
    program straight up to the next cell's hover height, a straight line at it
    to above the cell, and down to the creep (exact stop where it begins), so
    the arm flows from one square to the next cube without stopping above the
    square (lab 2026-12-11: "stays there ~5 seconds")."""
    if not 0 <= cell <= 8:
        raise SystemExit("cell must be 0..8")
    dst = square_spot(s, square)
    env, h, c = envelope(s), heights(s), cells(s)
    hs = replace(h, release=max(h.release, 0.0))
    cx, cy, cz = c[cell]
    sx, sy, sz = dst
    above_cell, at_cell = (cx, cy, cz + h.hover), (cx, cy, cz + h.grasp)
    above_sq, at_sq = (sx, sy, sz + hs.hover), (sx, sy, place.release_z(sz, hs))
    yaw = board_yaw(c)
    try:
        for name, p in (("cube", at_cell), ("square", at_sq)):
            if p[2] < env.floor_z:
                raise place.PlanError(f"{name} target z {p[2]:+.3f} is below the floor")
        w_c = place.square_wrist3(above_cell, env, yaw)
        w_s = place.square_wrist3(above_sq, env, yaw)
        if start is None:
            q_above = place.solve(above_cell, place.SEED, env, w_c)
            to_cell = place.travel(ur3e.HOME_DEG, q_above, env).waypoints
        else:
            here = place.tip(start, env.tool_length)
            if not place.is_vertical(start) or here[2] > above_cell[2] + PARK_TOL_M:
                raise place.PlanError(
                    f"the arm waits at tip ({here[0]:+.3f}, {here[1]:+.3f}, {here[2]:+.3f}), "
                    "not vertical at or below the hover height"
                )
            top, up = here, ()
            if here[2] < above_cell[2] - PARK_TOL_M:  # from the release: straight up first
                top = (here[0], here[1], above_cell[2])
                up = place.line(here, top, start, env, start[5])
            to_cell = (*up, *place.line(top, above_cell, up[-1] if up else start, env, start[5], w_c))
            q_above = to_cell[-1]
        down_cell = place.line(above_cell, at_cell, q_above, env, w_c)
        up_cell = place.line(at_cell, above_cell, down_cell[-1], env, w_c)
        across = place.line(above_cell, above_sq, up_cell[-1], env, w_c, w_s)
        down_sq = place.line(above_sq, at_sq, across[-1], env, w_s)
        up_sq = place.line(at_sq, above_sq, down_sq[-1], env, w_s)
        back = () if park else place.travel(up_sq[-1], ur3e.HOME_DEG, env).waypoints
    except place.PlanError as e:
        raise SystemExit(f"no plan: {e}") from e
    # Chained: the release left the fingers at RELEASE_POS, the opening this
    # pick needs (open_pos(BOARD_PICK_LABEL)): no second grip call.
    first = [] if start is not None else [place.Grip(BOARD_PICK_LABEL, close=False)]
    last = [] if park else [place.Move("home", (*up_sq, *back), slow=True)]
    return [
        *first,
        place.Move(
            CHAIN_LABEL if start is not None else "down to cube",
            (*to_cell, *down_cell),
            slow=True,
            creep=place.creep_count(len(down_cell), above_cell[2] - at_cell[2]),
        ),
        place.Grip("grasp", close=True),
        place.Move(
            "down to square",
            (*up_cell, *across, *down_sq),
            slow=True,
            creep=place.creep_count(len(down_sq), above_sq[2] - at_sq[2]),
        ),
        place.Grip("release", close=False),
        *last,
    ]


# The knock-off ragequit: Roberto pushes his own cube off the
# sheet along the board axis that points away from the staging squares.
KNOCK_PUSH_M = 0.140  # contact after ~20 mm, then the 40 mm cube fully past the sheet edge (0.100 left it half on, estimate)
# Where the closed fingertips come down, from the cube's centre toward the
# board: 20 mm clear of its inner face, inside the neighbour cell (which the
# caller checks is empty: RobertoGame.knock_cell).
KNOCK_BESIDE_M = 0.040
KNOCK_HEIGHT_M = 0.020  # fingertips at the cube's middle above the cell's own cell_z
KNOCK_CLOSE_LABEL = "close to knock"
KNOCK_DOWN_LABEL = "down beside cube"
KNOCK_PUSH_LABEL = "push and home"


def knock_axis() -> tuple[float, tuple[int, ...]]:
    from core import board_frame

    try:
        return board_frame.knock_axis()
    except ValueError as exc:
        raise place.PlanError(str(exc)) from exc


def knock_plan(s: dict, cell: int) -> list[place.Step]:
    """Roberto's own cube on the outer column (knock_axis) pushed off the sheet:
    close the fingers; home, above a point KNOCK_BESIDE_M beside the cube on its
    inner side at the hover height, down to KNOCK_HEIGHT_M above the cell's
    cell_z (the last CREEP_M creeps, exact stop where the push begins); a
    straight push of KNOCK_PUSH_M along the board axis away from the squares at
    the plain line speed (no creep), up to the hover height and home. Targets
    from the touch-offs in `s` (a followed board's copy too) like every plan.
    Refuses (PlanError) a cell off that column, a push with any component
    toward the wall (pendant +Y, core/frames.py) and anything the envelope or
    the solver refuses. The caller makes sure the inner neighbour cell is empty."""
    from core import board_frame, frames

    sign, column = knock_axis()
    if cell not in column:
        raise place.PlanError(f"cell {cell} is not on the outer column {column}")
    env, h, c = envelope(s), heights(s), cells(s)
    t = board_frame.from_touchoffs(s["cell0"], s["cell2"], s["cell6"])
    ax, ay = t[0][0], t[1][0]  # the board's x axis in the pendant frame
    cx, cy, cz = c[cell]
    z = cz + KNOCK_HEIGHT_M
    if z < cz + h.grasp or z < env.floor_z:
        raise place.PlanError(f"push height {z:+.3f} is below the grasp height or the floor")
    d0, d1 = -sign * KNOCK_BESIDE_M, -sign * KNOCK_BESIDE_M + sign * KNOCK_PUSH_M
    start, end = (cx + d0 * ax, cy + d0 * ay, z), (cx + d1 * ax, cy + d1 * ay, z)
    wall = 1.0 if frames.WALL_DIRECTION_PENDANT == "+Y" else -1.0
    if (end[1] - start[1]) * wall > 0:
        raise place.PlanError(
            f"the push would go toward the wall (pendant y {end[1] - start[1]:+.4f} m): board turned too far"
        )
    above_start, above_end = (*start[:2], cz + h.hover), (*end[:2], cz + h.hover)
    w = place.square_wrist3(above_start, env, board_yaw(c))
    q_above = place.solve(above_start, place.SEED, env, w)
    to = place.travel(ur3e.HOME_DEG, q_above, env).waypoints
    down = place.line(above_start, start, q_above, env, w)
    push = place.line(start, end, down[-1], env, w)
    up = place.line(end, above_end, push[-1], env, w)
    back = place.travel(up[-1], ur3e.HOME_DEG, env).waypoints
    return [
        place.Grip(KNOCK_CLOSE_LABEL, close=True),
        place.Move(
            KNOCK_DOWN_LABEL, (*to, *down), slow=True,
            creep=place.creep_count(len(down), above_start[2] - start[2]),
        ),  # fmt: skip
        place.Move(KNOCK_PUSH_LABEL, (*push, *up, *back), slow=True),
    ]


def describe(steps: list[place.Step], tool_length: float) -> None:
    for st in steps:
        if isinstance(st, place.Grip):
            pos = open_pos(st.label)
            print(
                f"  {st.label:15s} gripper {'close' if st.close else f'open to {pos}'}"
            )
            continue
        end = place.tip(st.waypoints[-1], tool_length)
        print(
            f"  {st.label:15s} {len(st.waypoints):3d} waypoints{' slow' if st.slow else '     '}"
            f"  ends at tip {fmt(end)}"
            + (f"  (last {st.creep} creep from rest)" if st.creep else "")
        )


def cmd_plan(a: argparse.Namespace) -> int:
    s = load()
    steps = make_plan(s, a.cell)
    src = (
        "staging square 1 (from the board touch-offs)"
        if has_board(s)
        else f"supply spot {s.get('next_supply', 0) % len(s['supply'])}"
        if s.get("supply")
        else "the cube the camera found"
    )
    print(f"cell {a.cell} from {src}, pendant frame, +Y is the wall:")
    describe(steps, s["tool_length"])
    return 0


def preflight(a: argparse.Namespace, need_home: bool = True) -> place.Joints:
    """Both flags, then Remote, safety and (need_home) home, in one ssh call.
    Returns the joints read (deg): the first move's planned start."""
    if not (a.execute and a.estop_confirmed):
        raise SystemExit(
            "refusing: this moves the real arm. Needs --execute AND --estop-confirmed."
        )
    ok, why, here = ready()
    if not ok:
        raise SystemExit(f"refusing: {why}")
    off = max(abs(x - y) for x, y in zip(here, ur3e.HOME_DEG, strict=True))
    if need_home and off > HOME_TOL_DEG:
        raise SystemExit(
            f"refusing: the arm is not at home ({[round(v) for v in here]}). "
            "place.py home, or the pendant."
        )
    return here


def execute(
    steps: list[place.Step], step_mode: bool, env: place.Envelope, scale: float = 1.0,
    pick_open: int | None = None, miss: str = "", start: place.Joints | None = None,
) -> place.Joints:
    """Run a plan's steps in order; returns where the arm settled (deg).
    `start`: the joints preflight read (else one readiness call here). Each
    move starts from the previous one's arrival, checked on the NUC
    (run_move(start=...)); each grip refuses on the NUC while halted. A
    placement is 7 ssh calls: readiness, 3 grips, 3 moves (was 14).
    `miss`: what to say after an empty grasp."""
    q = start
    if q is None:
        ok, why, q = ready()
        if not ok:
            raise SystemExit(f"stopped before {steps[0].label}: {why}")
    for st in steps:
        if step_mode:
            input(f"next: {st.label}. Enter to go, Ctrl-C to stop ")
        if isinstance(st, place.Grip):
            pos = pick_open if (pick_open is not None and st.label == "open") else open_pos(st.label)
            g = gripper("close" if st.close else "open", pos)
            if g.get("halted"):
                print(f"{st.label}: halted, the gripper did not move")
                raise Halted(st.label, q)
            # OBJ 2 alone is not enough: POS 61 (2026-11-18) was a finger on a
            # corner. A 40 mm cube stops the fingers near POS 170.
            held = g.get("OBJ") in (1, 2) and int(g.get("POS") or 0) >= MIN_HELD_POS
            print(
                f"{st.label}: POS {g.get('POS')} OBJ {g.get('OBJ')}"
                + (" (holding)" if held else "")
            )
            if st.close and not held:
                raise SystemExit(
                    miss
                    or "grasp: the fingers closed on nothing. Stopped above the "
                    "supply; check the cube and the supply touch-off."
                )
            continue
        print(f"{st.label} ...", flush=True)
        q = run_move(st, env, scale, start=q)
    return q


def cmd_place(a: argparse.Namespace) -> int:
    s = load()
    square = getattr(a, "square", None)
    steps = make_plan(s, a.cell, square)
    q = preflight(a)
    # --square: the game's pick with several squares loaded (narrow opening).
    pick_open = STAGING_MULTI_OPEN_POS if square is not None else None
    if square is not None:
        print(f"pick from Square {square}, opening to POS {pick_open}")
    execute(steps, a.step, envelope(s), pick_open=pick_open, start=q)
    if square is not None:
        print(f"placed on cell {a.cell} from Square {square}")
        return 0
    s = load()
    if s.get("supply"):
        s["next_supply"] = s.get("next_supply", 0) + 1
    else:
        s.pop("camera_cube", None)  # that cube is on the board now; look again
    save(s)
    print(f"placed on cell {a.cell}")
    return 0


def cmd_clear(a: argparse.Namespace) -> int:
    """Roberto's cube from a cell back onto a staging square (clear_plan).
    Without --execute and --estop-confirmed only the plan is printed."""
    s = load()
    steps = clear_plan(s, a.cell, a.square)
    moving = a.execute or a.estop_confirmed
    print(
        f"clear cell {a.cell} -> Square {a.square}, pendant frame, +Y is the wall"
        f"{'' if moving else ' (dry run: nothing moves)'}:"
    )
    describe(steps, s["tool_length"])
    if not moving:
        print("plan OK; add --execute --estop-confirmed to run it")
        return 0
    q = preflight(a)
    cx, cy, cz = cells(s)[a.cell]
    up = (cx, cy, cz + heights(s).hover)
    miss = (
        f"grasp on cell {a.cell}: the fingers closed on nothing (a cube holds them at "
        f"MIN_HELD_POS {MIN_HELD_POS} or more). Stopped down at the cell, fingers "
        f"closed. Open them: place.py grip open --pos {RELEASE_POS}; then straight up: "
        f"place.py goto {up[0]:.4f} {up[1]:.4f} {up[2]:.4f} --execute --estop-confirmed; "
        "then place.py home --execute --estop-confirmed"
    )
    execute(steps, a.step, envelope(s), miss=miss, start=q)
    print(f"cleared cell {a.cell} to Square {a.square}")
    return 0


def board_yaw(c: list[place.XYZ]) -> float:
    """Heading of the board's columns (cell 0 to cell 2) in the base plane, deg."""
    return math.degrees(math.atan2(c[2][1] - c[0][1], c[2][0] - c[0][0]))


def check_steps(s: dict, target_name: str) -> list[place.Step]:
    """Home, hover, down to 3 cm above, up, home. Wrist 3 squares the fingers
    to the board as `place` does, so the check shows the place's orientation."""
    env = envelope(s)
    c = cells(s)
    if target_name == "supply":
        target = supply_spot(s)
    elif target_name.lower().startswith("s") and target_name[1:].isdigit():
        target = square_spot(s, int(target_name[1:]))  # s1..s6: a staging square
    else:
        target = c[int(target_name)]
    h = place.Heights()
    above = (target[0], target[1], target[2] + h.hover)
    near = (target[0], target[1], target[2] + 0.03)
    try:
        w3 = place.square_wrist3(above, env, board_yaw(c))
        q_above = place.solve(above, place.SEED, env, w3)
        down = place.line(above, near, q_above, env, w3)
        up = place.line(near, above, down[-1], env, w3)
        return [
            place.travel(ur3e.HOME_DEG, q_above, env),
            place.Move("down to 3 cm", down, slow=True),
            place.Move("up", up, slow=True),
            place.travel(up[-1], ur3e.HOME_DEG, env),
        ]
    except place.PlanError as e:
        raise SystemExit(f"no plan: {e}") from e


def cmd_check(a: argparse.Namespace) -> int:
    """Hover over a target and creep to 3 cm above it: XY and height checked by
    eye before anything touches."""
    s = load()
    env = envelope(s)
    steps = check_steps(s, a.target)
    q = preflight(a)
    q = execute(steps[:2], step_mode=True, env=env, start=q)
    input(
        "closed fingertips should be 3 cm above the target centre (open fingers "
        "sit about 1 cm higher). Enter to go back home "
    )
    execute(steps[2:], step_mode=False, env=env, start=q)
    return 0


SHIFT_HELP = """Shift the board touch-offs by an offset measured on the board. Dry run
unless --write; nothing moves. Saves a backup lab.json.bak-<time> first.

DX_MM and DY_MM say where the true cell centre (the printed cross) is,
relative to where the tip went, in mm along the board's own axes:

  DX_MM > 0   toward the cell 2 column   (cell 0 -> cell 2 direction)
  DX_MM < 0   toward the cell 0 column
  DY_MM > 0   away from the robot        (cell 0 -> cell 6 or its reverse,
  DY_MM < 0   toward the robot            whichever points away from the base)
  --dz MM     > 0 raises every cell, < 0 lowers it (pendant Z)

The axes come from cell 0 -> 2 and cell 0 -> 6, so the signs do not depend on
how the board is turned on the table. All nine cells move together, with
their own heights (cell_z). The lab.json supply spots (place.py), staging_z
and the table height are not touched;
play.py lays its staging squares out from these cells, so those move too.
Example: the tip stopped 10 mm short of the cross on the robot's side and
5 mm too far toward the cell 2 column: place.py shift -5 10
"""

SHIFT_MAX_XY_MM = 100.0
SHIFT_MAX_Z_MM = 20.0


def board_axes(
    c0: place.XYZ, c2: place.XYZ, c6: place.XYZ
) -> tuple[tuple[float, float], tuple[float, float]]:
    """Unit XY vectors (toward the cell 2 column, away from the robot)."""
    ux, uy = c2[0] - c0[0], c2[1] - c0[1]
    vx, vy = c6[0] - c0[0], c6[1] - c0[1]
    nu, nv = math.hypot(ux, uy), math.hypot(vx, vy)
    if nu < 1e-3 or nv < 1e-3:
        raise SystemExit("cells 0, 2 and 6 coincide: no board axes")
    u, v = (ux / nu, uy / nu), (vx / nv, vy / nv)
    # Away from the robot: from the base origin out through the board centre.
    cx, cy = (c2[0] + c6[0]) / 2, (c2[1] + c6[1]) / 2
    out = (v[0] * cx + v[1] * cy) / math.hypot(cx, cy)
    if abs(out) < 0.5:
        raise SystemExit(
            "the board's rows do not run toward the robot (turned "
            f"{math.degrees(math.acos(abs(out))):.0f} deg): toward/away is ambiguous"
        )
    if out < 0:
        v = (-v[0], -v[1])
    return u, v


def shifted(s: dict, dx_mm: float, dy_mm: float, dz_mm: float = 0.0) -> dict:
    """A copy of the state with every cell source moved by the board offset."""
    if max(abs(dx_mm), abs(dy_mm)) > SHIFT_MAX_XY_MM or abs(dz_mm) > SHIFT_MAX_Z_MM:
        raise SystemExit(
            f"refusing: more than {SHIFT_MAX_XY_MM:.0f} mm across or "
            f"{SHIFT_MAX_Z_MM:.0f} mm up/down; re-teach the board instead"
        )
    out = json.loads(json.dumps(s))
    touched = all(k in s for k in ("cell0", "cell2", "cell6"))
    if touched:
        c0, c2, c6 = xyz(s["cell0"]), xyz(s["cell2"]), xyz(s["cell6"])
    elif "camera_cells" in s and "board" in s:
        cc = s["camera_cells"]
        c0, c2, c6 = xyz(cc[0]), xyz(cc[2]), xyz(cc[6])
    else:
        raise SystemExit(
            "no board to shift: teach cell0, cell2, cell6 or vision.py board"
        )
    u, v = board_axes(c0, c2, c6)
    ex = (u[0] * dx_mm + v[0] * dy_mm) / 1000
    ey = (u[1] * dx_mm + v[1] * dy_mm) / 1000
    ez = dz_mm / 1000
    if touched:
        for k in ("cell0", "cell2", "cell6"):
            x, y, z = s[k]
            out[k] = [x + ex, y + ey, z + ez]
        if isinstance(s.get("cell_z"), list):  # the cells' own heights move too
            out["cell_z"] = [None if z is None else z + ez for z in s["cell_z"]]
    else:
        out["camera_cells"] = [
            [c[0] + ex, c[1] + ey, *c[2:]] for c in s["camera_cells"]
        ]
        b = s["board"]
        out["board"] = [b[0], b[1], b[2] + ez]
    note = (
        f"then {dx_mm:+.1f} mm toward the cell 2 column, {dy_mm:+.1f} mm away "
        f"from the robot, {dz_mm:+.1f} mm up (place.py shift)"
    )
    out["cells_from"] = f"{s['cells_from']}; {note}" if s.get("cells_from") else note
    return out


def backup(path: Path) -> Path:
    """Copy the state file to <name>.bak-<time> beside it; returns the copy."""
    stamp = time.strftime("%Y%m%d-%H%M%S")
    dst = path.with_name(f"{path.name}.bak-{stamp}")
    n = 1
    while dst.exists():
        dst = path.with_name(f"{path.name}.bak-{stamp}-{n}")
        n += 1
    shutil.copy2(path, dst)
    return dst


def surface_target(name: str) -> tuple[str, int] | None:
    """A probe name for one target's own height: `cell_zN` (cell N, 0..8) or
    `staging_zN` (Square N, 1..6), as (lab.json key, 0-based index). None for
    any other name; SystemExit for one of these with a bad number."""
    for key, first in (("cell_z", 0), ("staging_z", 1)):
        if name.startswith(key):
            n = place.SURFACE_KEYS[key][1]
            num = name[len(key) :]
            if not num.isdigit() or not first <= int(num) < first + n:
                raise SystemExit(
                    f"probe name {name!r}: use {key}{first}..{key}{first + n - 1}"
                )
            return key, int(num) - first
    return None


def surface_mean(s: dict, key: str) -> float:
    """What a target without its own height uses: the board mean for cells,
    the table for staging squares."""
    if not has_board(s):
        raise SystemExit(f"{key} needs the board (table, cell0, cell2, cell6) first")
    if key == "cell_z":
        return (xyz(s["cell0"])[2] + xyz(s["cell2"])[2] + xyz(s["cell6"])[2]) / 3
    return float(s["table"][2])


SURFACE_XY_TOL = 0.015  # m: a probe for one target's height lands on it


def surface_xy_error(s: dict, name: str, tip: place.XYZ) -> str:
    """'' if `tip` is over the target the probe name stands for, else why not."""
    target = surface_target(name)
    if target is None:
        return f"{name!r} is not a cell_zN or staging_zN name"
    key, i = target
    surface_mean(s, key)
    want = cells(s)[i] if key == "cell_z" else staging_spot(s, i)
    d = math.dist(tip[:2], want[:2])
    if d > SURFACE_XY_TOL:
        what = f"cell {i}" if key == "cell_z" else f"Square {i + 1}"
        return f"the tip is {d * 1000:.0f} mm from {what} (limit {SURFACE_XY_TOL * 1000:.0f})"
    return ""


def with_surface(s: dict, name: str, tip: place.XYZ) -> dict:
    """A copy of the state with the contact height of `tip` stored for the
    probe name (surface_target); SystemExit if the tip is not over that target
    or the result fails lab_surface_z."""
    why = surface_xy_error(s, name, tip)
    target = surface_target(name)
    if why or target is None:
        raise SystemExit(f"refusing: {why}")
    key, i = target
    z = tip[2]
    out = json.loads(json.dumps(s))
    lo, n = place.SURFACE_KEYS[key]
    zs = list(out.get(key) or [])
    zs += [None] * ((n if lo == n else i + 1) - len(zs))  # null: not probed
    zs[i] = z
    out[key] = zs
    try:
        place.lab_surface_z(out, key, surface_mean(out, key))
    except place.PlanError as e:
        raise SystemExit(f"refusing: {e}") from e
    return out


def cmd_shift(a: argparse.Namespace) -> int:
    """Move the board touch-offs by an offset measured on the board. No motion."""
    s = load()
    old4 = cells(s)[4]
    new = shifted(s, a.dx_mm, a.dy_mm, a.dz)
    new4 = cells(new)[4]
    print(f"cell 4 now  {both(old4)}")
    print(f"cell 4 new  {both(new4)}")
    if "table" in new and new4[2] < new["table"][2] - 0.005:
        print("warning: the cells would be more than 5 mm below the table touch-off")
    if not a.write:
        print("dry run: nothing saved. Add --write to save.")
        return 0
    if STATE.exists():
        print(f"backup {backup(STATE)}")
    save(new)
    print(f"saved {STATE}")
    return 0


def cmd_hover(a: argparse.Namespace) -> int:
    """A vertical start for the first touch-offs: nothing is taught yet."""
    s = load()
    env = (
        envelope(s)
        if "table" in s
        else place.Envelope(floor_z=0.05, tool_length=s["tool_length"])
    )
    try:
        q = place.solve((a.x, a.y, a.z), place.SEED, env)
        m = place.travel(ur3e.HOME_DEG, q, env)
    except place.PlanError as e:
        raise SystemExit(f"no plan: {e}") from e
    preflight(a)
    run_move(m, env)
    print(
        "tool vertical. Pendant to Local, jog straight down in the Base frame, then teach."
    )
    return 0


PROBE = (
    RT
    + r"""
import os
prog, limit = __PROG__, __LIMIT__
if os.path.exists("__HALT__"):
    print(json.dumps({"ok": False, "halted": True})); sys.exit()
feed = packets()
q0 = next(feed)
c = socket.create_connection(("__ROBOT__", 30002), timeout=5)
t0 = time.time(); moved = False; hist = []; n = 0
"""
    + LOST
    + r"""try:
  c.sendall(prog.encode())
  for q in feed:
    n += 1
    if n % 25 == 0 and os.path.exists("__HALT__"):
        c = socket.create_connection(("__ROBOT__", 30002), timeout=5)
        c.sendall(b"def kai_stop():\n  stopj(20.0)\nend\n"); time.sleep(0.5)
        print(json.dumps({"ok": False, "halted": True, "q": q})); sys.exit()
    # Stopped: under 2e-4 rad over the last 0.5 s. At rest the arm drifted at
    # most 7.6e-5 rad over 0.5 s (lab recording, 2026-11-12); creeping at
    # 5 mm/s moves about 8e-3 rad in that time.
    hist = (hist + [q])[-250:]
    moved = moved or max(abs(a - b) for a, b in zip(q, q0)) > 1e-3
    drift = max(abs(a - b) for a, b in zip(q, hist[0]))
    if moved and len(hist) == 250 and drift < 2e-4:
        print(json.dumps({"ok": True, "q": q})); sys.exit()
    if time.time() - t0 > limit:
        c = socket.create_connection(("__ROBOT__", 30002), timeout=5)
        c.sendall(b"def kai_stop():\n  stopj(20.0)\nend\n"); time.sleep(0.5)
        print(json.dumps({"ok": False, "q": q})); sys.exit()
  kai_lost("stream ended")
except Exception as e:
  kai_lost(repr(e))
"""
)
PROBE_SPEED = 0.005  # m/s down
PROBE_SLACK_S = 10.0
PROBE_FORCE = 5.0  # N change; noise at rest is under 0.5 N (lab, 2026-11-12)


def probe_script(travel: float) -> str:
    """URScript: creep straight down until the force sensor feels contact or
    `travel` metres are used up, whichever comes first."""
    kg, cog = payload()
    return (
        "def kai_probe():\n"
        f"  set_target_payload({kg:.3f}, [{cog[0]:.4f}, {cog[1]:.4f}, {cog[2]:.4f}])\n"
        "  zero_ftsensor()\n  sleep(0.5)\n"
        "  f0 = get_tcp_force()\n"
        "  p0 = get_actual_tcp_pose()\n"
        "  while True:\n"
        f"    speedl([0, 0, -{PROBE_SPEED}, 0, 0, 0], 0.05, 0.02)\n"
        "    f = get_tcp_force()\n"
        "    p = get_actual_tcp_pose()\n"
        "    dx = f[0] - f0[0]\n    dy = f[1] - f0[1]\n    dz = f[2] - f0[2]\n"
        f"    if sqrt(dx * dx + dy * dy + dz * dz) > {PROBE_FORCE}:\n      break\n    end\n"
        f"    if p0[2] - p[2] > {travel:.4f}:\n      break\n    end\n"
        "  end\n  stopl(0.5)\nend\n"
    )


def cmd_probe(a: argparse.Namespace) -> int:
    """Touch off by force: creep down from here until contact, store the tip,
    then back up."""
    s = load()
    surface = surface_target(a.name) if a.name else None
    preflight(a, need_home=False)
    q = read_q()
    if not place.is_vertical(q):
        raise SystemExit("refusing: the tool is not vertical")
    start = place.tip(q, s["tool_length"])
    if surface and (why := surface_xy_error(s, a.name, start)):
        raise SystemExit(f"refusing: {why}")
    travel = start[2] - a.lowest
    if travel <= 0:
        raise SystemExit(f"refusing: the tip is already below --lowest {a.lowest}")
    if start[1] > -0.05:
        raise SystemExit("refusing: the tip is on the wall side")
    limit = PROBE_SLACK_S + travel / PROBE_SPEED * 1.5
    script = (
        PROBE.replace("__ROBOT__", ROBOT)
        .replace("__HALT__", HALT_FLAG)
        .replace("__PROG__", repr(probe_script(travel)))
        .replace("__LIMIT__", f"{limit:.0f}")
    )
    d = _json(_ssh(script, int(limit) + 30), "probing")
    if d.get("stop"):
        raise halted("probe", d)
    if d.get("halted"):
        raise SystemExit(
            "probe halted: nothing stored. place.py clear-halt, then probe again"
        )
    if not d["ok"]:
        raise SystemExit("probe did not finish in time. Sent stopj.")
    q = tuple(math.degrees(v) for v in d["q"])
    t = place.tip(q, s["tool_length"])
    contact = t[2] > a.lowest + 0.002
    print(f"{'contact' if contact else 'NO CONTACT, stopped at the limit'}: {both(t)}")
    stored = True
    if contact and a.name:
        if surface:
            # Not raised here: the retreat below must still run.
            try:
                new = with_surface(s, a.name, t)
            except SystemExit as e:
                stored = False
                print(f"NOT stored: {e}")
            else:
                if STATE.exists():
                    print(f"backup {backup(STATE)}")
                save(new)
                print(f"stored as {surface[0]}[{surface[1]}] (z only)")
        else:
            if a.name == "supply":
                s.setdefault("supply", []).append(list(t))
            else:
                s[a.name] = list(t)
            save(s)
            print(f"stored as {a.name}")
    env = place.Envelope(floor_z=t[2] - 0.01, tool_length=s["tool_length"])
    try:
        up = place.line(t, (t[0], t[1], t[2] + a.retreat), q, env)
    except place.PlanError as e:
        raise SystemExit(f"cannot retreat: {e}. Use the pendant.") from e
    run_move(place.Move("retreat", up, slow=True), env)
    return 0 if contact and stored else 1


def cmd_goto(a: argparse.Namespace) -> int:
    """From a vertical pose, move the tip straight to (x, y, z): across at the
    higher of the two heights, then down or up."""
    s = load()
    preflight(a, need_home=False)
    q = read_q()
    if not place.is_vertical(q):
        raise SystemExit("refusing: the tool is not vertical; use hover from home")
    here = place.tip(q, s["tool_length"])
    env = (
        envelope(s)
        if "table" in s
        else place.Envelope(floor_z=0.03, tool_length=s["tool_length"])
    )
    high = max(here[2], a.z)
    try:
        w1 = (
            place.line(here, (here[0], here[1], high), q, env, wrist3=q[5])
            if high > here[2] + 1e-4
            else ()
        )
        q1 = w1[-1] if w1 else q
        w2 = (
            place.line((here[0], here[1], high), (a.x, a.y, high), q1, env, wrist3=q[5])
            if math.hypot(a.x - here[0], a.y - here[1]) > 0.001
            else (q1,)
        )
        w3 = (
            place.line((a.x, a.y, high), (a.x, a.y, a.z), w2[-1], env, wrist3=q[5])
            if a.z < high - 1e-4
            else ()
        )
    except place.PlanError as e:
        raise SystemExit(f"no plan: {e}") from e
    run_move(place.Move("goto", tuple(w1) + tuple(w2) + tuple(w3)), env)
    print(both(place.tip(read_q(), s["tool_length"])))
    return 0


def cmd_over(a: argparse.Namespace) -> int:
    """Hover over a cell or the cube, from a vertical pose: before probing there
    or to look at the alignment."""
    s = load()
    if a.target == "mat":
        # Bare mat beside the board: 150 mm from the centre toward cell 5,
        # outside the marker cards (they sit at the corners, 100 mm out).
        src = s.get("camera_cells")
        if all(k in s for k in ("cell0", "cell2", "cell6")):
            src = [list(c) for c in cells(s)]
        if not src:
            raise SystemExit("no board: vision.py board")
        c4, c5 = src[4], src[5]
        x, y = c4[0] + 2.5 * (c5[0] - c4[0]), c4[1] + 2.5 * (c5[1] - c4[1])
    elif a.target == "cube":
        if "camera_cube" not in s:
            raise SystemExit("no cube: vision.py cube")
        x, y = s["camera_cube"][:2]
    else:
        cell = int(a.target)
        if not 0 <= cell <= 8:
            raise SystemExit("cell must be 0..8")
        src = s.get("camera_cells")
        if all(k in s for k in ("cell0", "cell2", "cell6")):
            src = [list(c) for c in cells(s)]
        if not src:
            raise SystemExit("no board: vision.py board")
        x, y = src[cell][:2]
    z = s["table"][2] + place.Heights().hover if "table" in s else 0.10
    return cmd_goto(
        argparse.Namespace(
            x=x, y=y, z=z, execute=a.execute, estop_confirmed=a.estop_confirmed
        )
    )


def cmd_tool_length(a: argparse.Namespace) -> int:
    """Record the measured flange-to-fingertip length (closed fingers)."""
    if not 0.15 <= a.metres <= 0.35:
        raise SystemExit("implausible: expected 0.15 to 0.35 m")
    s = load()
    if any(k in s for k in ("table", "board", "cell0", "supply", *place.SURFACE_KEYS)):
        raise SystemExit(
            "refusing: heights were touched off with the old length; "
            "reset-heights first, then probe again"
        )
    s["tool_length"] = a.metres
    save(s)
    print(f"tool length {a.metres:.3f} m")
    return 0


def cmd_reset_heights(_: argparse.Namespace) -> int:
    s = load()
    for k in ("table", "board", "cell0", "cell2", "cell6", "supply", *place.SURFACE_KEYS):
        s.pop(k, None)
    s["next_supply"] = 0
    save(s)
    print("touch-offs cleared")
    return 0


def cmd_status(_: argparse.Namespace) -> int:
    """Read-only: is the robot ready, where is the arm."""
    d = _json(_ssh(STATUS.replace("__ROBOT__", ROBOT), 30), "asking the robot")
    print(
        f"remote {'yes' if d['remote'] else 'NO (pendant in Local)'}, "
        f"safety {'NORMAL' if d['normal'] else d['raw']}"
    )
    return cmd_where(argparse.Namespace())


def cmd_payload(a: argparse.Namespace) -> int:
    """Record the payload from the pendant's Measure; every program sets it."""
    if not 0.5 <= a.kg <= 2.0:
        raise SystemExit("implausible: a 2F-85 with fingers weighs about 1 kg")
    s = load()
    s["payload"] = [a.kg, *a.cog]
    save(s)
    kg, cog = payload(s)
    print(f"payload {kg:.3f} kg, centre of gravity {cog} m (flange frame)")
    return 0


def cmd_halt(_: argparse.Namespace) -> int:
    halt()
    print(f"sent stopj; moves refuse to start until place.py clear-halt ({HALT_FLAG})")
    return 0


def cmd_clear_halt(_: argparse.Namespace) -> int:
    clear_halt()
    print("halt cleared")
    return 0


def cmd_grip(a: argparse.Namespace) -> int:
    pos = getattr(a, "pos", None)
    if pos is not None and a.action != "open":
        raise SystemExit("--pos only with open")
    if pos is not None and not 0 <= pos <= 255:
        raise SystemExit("--pos must be 0..255")
    print(json.dumps(gripper(a.action) if pos is None else gripper("open", pos)))
    return 0


def cmd_home(a: argparse.Namespace) -> int:
    preflight(a, need_home=False)
    s = load()
    here = read_q()
    env = envelope(s) if "table" in s else place.Envelope(floor_z=-0.02)
    try:
        m = place.travel(here, ur3e.HOME_DEG, env)
    except place.PlanError as e:
        raise SystemExit(f"refusing: {e}. Bring it home on the pendant.") from e
    run_move(m, env)
    return 0


# camera check and the self-test

CAMERA_CHECK_PNG = Path.home() / ".hri" / "camera_check.png"
SELFTEST_TOL_MM = 10.0  # a placed cube further off its target stops the test


def _vision():
    """vision.py (camera, intrinsics), the board cell reader and piece markers,
    imported only when a command needs the camera."""
    sys.path.insert(0, str(ROOT / "ros2_ws/src/hri_tictactoe"))
    import vision as V  # noqa: N812
    from hri_tictactoe import piece_markers as PM  # noqa: N812

    return V, PM


def camera_look(image: Path | None = None) -> dict:
    """One frame: board fix, piece markers, cell states and the staging cubes.
    Cell states from the piece markers where there are any, else from the
    occupancy diff against ~/.hri/board_ref.png (unmarked: occupied, mark ?)."""
    import cv2

    from core import board_frame

    V, PM = _vision()  # noqa: N806
    if image is not None:
        V.IMAGE = image
    from hri_tictactoe import cell_read
    from hri_tictactoe.board_find import (
        BoardConfig,
        detector,
        find_board,
    )

    frame = V.grab()
    corners, ids, _ = detector().detectMarkers(frame)
    fix = find_board(frame, V.K, V.DIST, BoardConfig(min_markers=2))
    out: dict = {
        "frame": frame,
        "corners": corners,
        "ids": [] if ids is None else sorted(int(i) for i in ids.flatten()),
        "raw_ids": ids,
        "fix": fix,
        "pieces": [],
        "states": [None] * 9,
        "staging": [],
        "read": None,
    }
    if fix is None:
        return out
    t = fix.t_cam_board
    pieces = PM.detect(frame, V.K, V.DIST, t, found=(corners, ids))
    marks = PM.cell_marks(pieces)
    occupied: list[bool | None] = [None] * 9
    staging_xy: list[tuple[float, float] | None] = [None] * len(board_frame.STAGING)
    if V.BOARD_REF.exists():
        ref = cv2.imread(str(V.BOARD_REF))
        ref_fix = find_board(ref, V.K, V.DIST)
        if ref_fix is not None:
            reader = cell_read.CellReader.from_frame(ref, V.K, V.DIST, ref_fix.t_cam_board)
            r = reader.read(frame, V.K, V.DIST, t)
            out["read"] = r
            occupied = list(r.occupied)
            staging_xy = list(r.staging)
    occupied = PM.merge(occupied, marks)
    # Unmarked cubes: the X or O recessed into the top face, where it is clear.
    marks = PM.cell_top_marks(frame, V.K, V.DIST, t, occupied, marks)
    states: list[str | None] = []
    for o, m in zip(occupied, marks, strict=True):
        states.append(None if o is None else (m or "?") if o else "EMPTY")
    out.update(pieces=pieces, states=states)
    for j, spot in enumerate(board_frame.STAGING):
        p = PM.at_spot(pieces, spot)
        out["staging"].append(
            {
                "spot": spot,
                "piece": p,
                "outline": staging_xy[j] if j < len(staging_xy) else None,
            }
        )
    return out


def _annotate(look: dict, path: Path) -> None:
    import cv2
    import numpy as np

    from core import board_frame

    V, _ = _vision()  # noqa: N806
    img = look["frame"].copy()
    if look["raw_ids"] is not None:
        cv2.aruco.drawDetectedMarkers(img, look["corners"], look["raw_ids"])
    fix = look["fix"]
    if fix is not None:
        rvec, _ = cv2.Rodrigues(fix.t_cam_board[:3, :3])
        tvec = fix.t_cam_board[:3, 3]

        def px(x: float, y: float, z: float) -> tuple[int, int]:
            p, _ = cv2.projectPoints(np.array([[x, y, z]]), rvec, tvec, V.K, V.DIST)
            return int(p[0, 0, 0]), int(p[0, 0, 1])

        colour = {"EMPTY": (90, 90, 90), "X": (0, 0, 255), "O": (255, 128, 0)}
        for i, st in enumerate(look["states"]):
            cx, cy, _ = board_frame.cell_in_board(i)
            c = px(cx, cy, board_frame.CUBE)
            col = colour.get(st or "", (0, 255, 255))
            cv2.drawMarker(img, c, col, cv2.MARKER_CROSS, 16, 2)
            cv2.putText(
                img, f"{i}:{st or 'UNSURE'}", (c[0] + 6, c[1] - 6),
                cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 2,
            )
        for j, st in enumerate(look["staging"]):
            sx, sy = st["spot"]
            cv2.circle(img, px(sx, sy, board_frame.CUBE), 6, (0, 255, 0), 1)
            cv2.putText(
                img, f"S{j + 1}", px(sx + 0.02, sy, board_frame.CUBE),
                cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 255, 0), 1,
            )
        for p in look["pieces"]:
            c = px(p.x, p.y, board_frame.CUBE)
            a = math.radians(p.yaw_deg)
            e = px(p.x + 0.025 * math.cos(a), p.y + 0.025 * math.sin(a), board_frame.CUBE)
            cv2.arrowedLine(img, c, e, (255, 0, 255), 2, tipLength=0.3)
            cv2.putText(
                img, f"id{p.marker_id} {p.mark or '-'} {p.yaw_deg:+.0f}",
                (c[0] - 30, c[1] + 22), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (255, 0, 255), 2,
            )
    path.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(path), img)


def cmd_camera_check(a: argparse.Namespace) -> int:
    """One frame, no motion: markers, cells, the staging cube, an image."""
    look = camera_look(a.image)
    V, PM = _vision()  # noqa: N806
    if V.looks_infrared(look["frame"]):
        print(f"WARNING: {V.IR_HINT}")
    print(f"markers read: {look['ids']}")
    print(
        f"piece ids: O {sorted(PM.O_IDS)}  X {sorted(PM.X_IDS)} "
        f"(HRI_ARUCO_O / HRI_ARUCO_X), cube tops at {PM.TOP_Z * 1000:.0f} mm"
    )
    fix = look["fix"]
    if fix is None:
        print("board: NOT found (need 2 of the 4 corner cards)")
        _annotate(look, a.out)
        print(f"wrote {a.out}")
        return 1
    print(
        f"board: markers {list(fix.markers)}, fit {fix.reproj_px:.2f} px, "
        f"{float((fix.t_cam_board[:3, 3] ** 2).sum()) ** 0.5:.2f} m away"
    )
    if look["read"] is None:
        print("no ~/.hri/board_ref.png: cells from piece markers only")
    print("cells:")
    st = [s or "UNSURE" for s in look["states"]]
    for r in range(3):
        print("   " + " | ".join(f"{3 * r + c}:{st[3 * r + c]:6s}" for c in range(3)))
    for p in look["pieces"]:
        cell = p.cell()
        print(
            f"piece id {p.marker_id:2d} {p.mark or '?'} "
            f"{'flat' if p.flat else 'cube'}: board x {p.x * 1000:+6.1f} "
            f"y {p.y * 1000:+6.1f} mm, yaw {p.yaw_deg:+6.1f} deg "
            f"(square {p.square_yaw_deg:+5.1f})"
            + (f", on cell {cell}" if cell is not None else "")
        )
    for j, sq in enumerate(look["staging"][:2]):
        sx, sy = sq["spot"]
        p = sq["piece"]
        if p is not None:
            print(
                f"staging square {j + 1}: marker id {p.marker_id}, "
                f"off the square dx {(p.x - sx) * 1000:+5.1f} dy {(p.y - sy) * 1000:+5.1f} mm, "
                f"yaw {p.square_yaw_deg:+5.1f} deg to the board"
            )
        elif sq["outline"] is not None:
            ox, oy = sq["outline"]
            print(
                f"staging square {j + 1}: unmarked cube (outline), off the square "
                f"dx {(ox - sx) * 1000:+5.1f} dy {(oy - sy) * 1000:+5.1f} mm, no yaw"
            )
        else:
            print(f"staging square {j + 1}: no cube seen")
    _annotate(look, a.out)
    print(f"wrote {a.out}")
    return 0


def _pick_offset(s: dict, look: dict | None, square: int) -> tuple[place.XYZ, float]:
    """The pick point at staging `square` (0-based) and the finger yaw:
    the printed square squared to the board, or the marked cube's own centre
    and turn when the camera sees its marker within 15 mm of the square."""
    spot = staging_spot(s, square)
    yaw = board_yaw(cells(s))
    if look is None or look["fix"] is None or square >= len(look["staging"]):
        return spot, yaw
    sq = look["staging"][square]
    p = sq["piece"]
    if p is None:
        print(f"  square {square + 1}: no marker within 15 mm; the printed square")
        return spot, yaw
    dx, dy = p.x - sq["spot"][0], p.y - sq["spot"][1]
    a = math.radians(yaw)  # board x in the pendant frame
    ex, ey = dx * math.cos(a) - dy * math.sin(a), dx * math.sin(a) + dy * math.cos(a)
    print(
        f"  square {square + 1}: marker id {p.marker_id} off by dx {dx * 1000:+.1f} "
        f"dy {dy * 1000:+.1f} mm, turned {p.square_yaw_deg:+.1f} deg: picking there"
    )
    return (spot[0] + ex, spot[1] + ey, spot[2]), yaw + p.square_yaw_deg


def selftest_legs(cubes: int) -> list[tuple[str, str, str]]:
    """(cube, from, to): 'S1'/'S2' staging squares, 'C4' cells. With two cubes
    the second goes on cell 1 while the first sits on cell 4: the neighbour
    check needs the neighbour there."""
    legs = [("A", "S1", "C4")]
    if cubes == 2:
        legs += [("B", "S2", "C1"), ("B", "C1", "S2")]
    legs += [("A", "C4", "C0"), ("A", "C0", "C8"), ("A", "C8", "S1")]
    return legs


def _verify_place(
    look: dict | None, target: str, cube: str, tol_mm: float
) -> str:
    """'' if fine or unknown, else why the test stops. Uses the piece marker
    when there is one, else the cell's occupancy."""
    if look is None:
        return ""
    if look["fix"] is None:
        print("    camera: board not found; not checked")
        return ""
    from core import board_frame

    _, PM = _vision()  # noqa: N806
    if target[0] == "C":
        i = int(target[1:])
        tx, ty, _ = board_frame.cell_in_board(i)
    else:
        tx, ty = board_frame.STAGING[int(target[1:]) - 1]
    near = PM.at_spot(look["pieces"], (tx, ty), radius=0.030)
    if near is not None:
        d = math.hypot(near.x - tx, near.y - ty) * 1000
        print(
            f"    camera: cube {cube} marker id {near.marker_id} at dx "
            f"{(near.x - tx) * 1000:+.1f} dy {(near.y - ty) * 1000:+.1f} mm "
            f"({d:.1f}), turned {near.square_yaw_deg:+.1f} deg"
        )
        return f"cube {cube} {d:.1f} mm off {target} (limit {tol_mm:.0f})" if d > tol_mm else ""
    if target[0] == "C":
        st = look["states"][int(target[1:])]
        print(f"    camera: cell {target[1:]} reads {st or 'UNSURE'} (no marker)")
        if st == "EMPTY":
            return f"cell {target[1:]} reads empty after the place"
    else:
        print("    camera: no marker at the square")
    return ""


def cmd_self_test(a: argparse.Namespace) -> int:
    """Pick and place one or two cubes round the board and back, using
    lab.json only (plus the camera if asked). Without --execute: the plans."""
    s = load()
    if not has_board(s):
        if len(s.get("supply") or []) < 2 and a.cubes == 2:
            raise SystemExit("two cubes need staging squares 1 and 2: supply_from_board.py --write")
        if not s.get("supply"):
            raise SystemExit("no staging squares: supply_from_board.py --write")
    c = cells(s)
    yaw = board_yaw(c)
    env = envelope(s)
    h = heights(s)
    moving = a.execute or a.estop_confirmed
    look = None
    if a.camera:
        look = camera_look()
        if look["fix"] is None:
            raise SystemExit("camera: board not found; fix the view or drop --camera")
    cubes = a.cubes
    if cubes == 0:  # auto: two if the camera sees a cube on square 2
        sq2 = look["staging"][1] if look and len(look["staging"]) > 1 else None
        cubes = 2 if sq2 and (sq2["piece"] or sq2["outline"]) else 1
        print(f"cubes: {cubes} ({'camera' if look else 'no camera: one'})")

    def point(name: str) -> place.XYZ:
        return staging_spot(s, int(name[1:]) - 1) if name[0] == "S" else c[int(name[1:])]

    legs = selftest_legs(cubes)
    q = preflight(a) if moving else None
    print(
        f"self-test, {cubes} cube(s), {len(legs)} legs; release opens to "
        f"{RELEASE_POS}, a pick on the board to {OPEN_POS}, at a square to "
        f"{PICK_OPEN_POS}{'' if moving else ' (dry run: nothing moves)'}"
    )
    for n, (cube, src, dst) in enumerate(legs, 1):
        print(f"leg {n}/{len(legs)}: cube {cube} {src} -> {dst}")
        pick_at, pick_yaw = point(src), yaw
        if src[0] == "S" and look is not None:
            pick_at, pick_yaw = _pick_offset(s, look, int(src[1:]) - 1)
        try:
            steps = place.pick_and_place(
                ur3e.HOME_DEG,
                pick_at,
                point(dst),
                env,
                # Back on a square: set down at the grasp height, no lower; the
                # board's negative release_m would push the cube into the table.
                h if dst[0] == "C" else replace(h, release=max(h.release, 0.0)),
                square_to=yaw,
                pick_square_to=pick_yaw,
                # Full open (PICK_OPEN_POS) at every staging square, as
                # roberto_runner picks: POS 90 missed the cube on square 1
                # (lab, 2026-11-18, --cubes 2). On a cell only to OPEN_POS.
                open_label="open" if src[0] == "S" else "open at cell",
            )
        except place.PlanError as e:
            raise SystemExit(f"leg {n}: no plan: {e}") from e
        if not moving:
            describe(steps, s["tool_length"])
            continue
        if a.step:
            input(f"leg {n}: cube {cube} {src} -> {dst}. Enter to start, Ctrl-C to stop ")
        q = execute(steps, a.step, env, start=q)
        if a.camera:
            time.sleep(0.5)  # the cube settles, the arm is home
            look = camera_look()
            if why := _verify_place(look, dst, cube, a.tol_mm):
                raise SystemExit(f"self-test stopped after leg {n}: {why}")
    print("self-test done" if moving else "plans OK; add --execute --estop-confirmed")
    return 0


def main() -> int:
    sys.path.insert(0, str(ROOT / "ros2_ws/src/hri_tictactoe"))
    from hri_tictactoe import board_find

    board_find.profile_or_exit()  # a bad HRI_BOARD: one line, exit 2
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("where")
    t = sub.add_parser("teach")
    t.add_argument("name", choices=NAMES)
    sub.add_parser("show")
    p = sub.add_parser("plan")
    p.add_argument("cell", type=int)
    g = sub.add_parser("grip")
    g.add_argument("action", choices=("open", "close", "status"))
    g.add_argument("--pos", type=int, default=None, help="open only to this POS (0 = full)")
    sub.add_parser("reset-heights")
    sub.add_parser("status")
    t = sub.add_parser("tool-length")
    t.add_argument("metres", type=float)
    t = sub.add_parser("payload")
    t.add_argument("kg", type=float)
    t.add_argument("cog", type=float, nargs="*", default=list(ur3e.PAYLOAD_COG))
    sub.add_parser("halt")
    sub.add_parser("clear-halt")
    for name in ("place", "check", "hover", "home", "probe", "goto", "over"):
        x = sub.add_parser(name)
        if name == "over":
            x.add_argument("target", help="0..8, cube, or mat (beside the board)")
        if name == "probe":
            x.add_argument(
                "name", nargs="?", default="",
                help="store the contact as: table, board, supply, or one target's "
                "own height only, cell_z0..cell_z8 (cell N) or staging_z1..staging_z6 "
                "(Square N); not cell0/2/6, the XY+z board touch-offs (teach)",
            )
            x.add_argument("--lowest", type=float, default=-0.03, help="tip z limit, m")
            x.add_argument("--retreat", type=float, default=0.03)
        if name == "goto":
            x.add_argument("x", type=float)
            x.add_argument("y", type=float)
            x.add_argument("z", type=float)
        if name == "hover":
            x.add_argument("x", type=float)
            x.add_argument("y", type=float)
            x.add_argument("--z", type=float, default=0.10, help="tip height, m")
        if name == "place":
            x.add_argument("cell", type=int)
            x.add_argument(
                "--square", type=int, default=None,
                help="pick from staging Square 1-6 with the narrow opening (tests the game pick)",
            )
            x.add_argument(
                "--step", action="store_true", help="Enter before every step"
            )
        if name == "check":
            x.add_argument("target", help="0..8, supply, or s1..s6 (a staging square)")
        x.add_argument("--execute", action="store_true")
        x.add_argument("--estop-confirmed", action="store_true")
    sh = sub.add_parser(
        "shift",
        help="move the board cells by a measured offset (no motion)",
        description=SHIFT_HELP,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sh.add_argument("dx_mm", type=float, help="mm, > 0 toward the cell 2 column")
    sh.add_argument("dy_mm", type=float, help="mm, > 0 away from the robot")
    sh.add_argument("--dz", type=float, default=0.0, help="mm, > 0 raises the cells")
    sh.add_argument("--write", action="store_true", help="save (default: dry run)")
    sub.add_parser("reset-supply")
    cc = sub.add_parser("camera-check", help="one frame: markers, cells, staging cube")
    cc.add_argument("--image", type=Path, help="a saved 1280x720 frame instead")
    cc.add_argument("--out", type=Path, default=CAMERA_CHECK_PNG)
    cl = sub.add_parser(
        "clear",
        help="Roberto's cube from a cell back onto a staging square; the plan "
        "only, unless --execute --estop-confirmed",
    )
    cl.add_argument("cell", type=int, help="board cell 0..8")
    cl.add_argument("square", type=int, help="staging Square 1..6 (probed staging_z)")
    cl.add_argument("--step", action="store_true", help="Enter before every step")
    cl.add_argument("--execute", action="store_true")
    cl.add_argument("--estop-confirmed", action="store_true")
    st = sub.add_parser(
        "self-test",
        help="cube(s) S1 -> 4 (-> S2 cube on 1 and back) -> 0 -> 8 -> S1",
    )
    st.add_argument(
        "--cubes", type=int, choices=(0, 1, 2), default=1,
        help="1: square 1 only; 2: also square 2; 0: ask the camera (with --camera)",
    )
    st.add_argument(
        "--camera", action="store_true",
        help="pick at the marker on the cube, and check every place",
    )
    st.add_argument("--tol-mm", type=float, default=SELFTEST_TOL_MM)
    st.add_argument("--step", action="store_true", help="Enter before every step")
    st.add_argument("--execute", action="store_true")
    st.add_argument("--estop-confirmed", action="store_true")
    a = ap.parse_args()
    if a.cmd == "reset-supply":
        s = load()
        s["next_supply"] = 0
        save(s)
        return 0
    return {
        "where": cmd_where,
        "teach": cmd_teach,
        "show": cmd_show,
        "plan": cmd_plan,
        "grip": cmd_grip,
        "place": cmd_place,
        "check": cmd_check,
        "shift": cmd_shift,
        "hover": cmd_hover,
        "probe": cmd_probe,
        "over": cmd_over,
        "status": cmd_status,
        "tool-length": cmd_tool_length,
        "payload": cmd_payload,
        "halt": cmd_halt,
        "clear-halt": cmd_clear_halt,
        "reset-heights": cmd_reset_heights,
        "goto": cmd_goto,
        "home": cmd_home,
        "camera-check": cmd_camera_check,
        "self-test": cmd_self_test,
        "clear": cmd_clear,
    }[a.cmd](a)


if __name__ == "__main__":
    sys.exit(main())
