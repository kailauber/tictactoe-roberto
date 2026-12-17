"""Pick-and-place plans for a vertical tool, in the pendant `base` frame.

Every target is a tool-tip position. Heights come from touch-offs taken with
the same tool length the plans use, so for a vertical tool an error in that
length cancels (ADR 14). Plans are dense joint waypoints, each one checked
against the envelope, so what gets commanded is exactly what was checked.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass

from core import board_frame, ur3e

XYZ = tuple[float, float, float]
Joints = tuple[float, ...]

DOWN: XYZ = (0.0, 0.0, -1.0)

# The cube pick of 2026-10-22 ran from this configuration (ADR 12). Solutions
# are kept near it so the wrist never flips into the clamping-risk poses the
# controller refuses (C403A0).
SEED: Joints = (-74.08, -129.94, -24.3, -115.38, 89.94, 0.0)

LINE_STEP = 0.01  # m between waypoints on a straight tool move
# Added to every release on the board: release_m -0.003 (lab.json) with the
# fast blended descent pressed the cube into the table at cell 0 and tripped a
# PROTECTIVE_STOP (lab, 2026-11-18); 2.5 mm left it 0.5 mm in, and places on
# cell 4 still stopped (C153A2, elbow, 2026-12-09 and 2026-12-11, while clears
# off cell 4, which grasp mid-cube, never did). +4 mm: the cube is let go 1 mm
# above the paper nominal.
RELEASE_CLEAR = 0.004
# The last this-many metres down onto a cell run at the creep speed (place.py
# CREEP): no downward momentum when the cube meets the paper.
CREEP_M = 0.015
MAX_STEP_DEG = 8.0  # joint change allowed between neighbouring waypoints
VERTICAL_DEG = 3.0  # tool axis within this of straight down


@dataclass(frozen=True)
class Envelope:
    """Where the tool may go. +Y is the wall."""

    floor_z: float  # lowest tip height that may be commanded
    tool_length: float = ur3e.GRIPPER_LENGTH
    max_y_flange: float = -0.10
    max_y_tip: float = -0.05
    min_z_flange: float = 0.12
    radius: tuple[float, float] = (0.18, 0.45)


@dataclass(frozen=True)
class Move:
    label: str
    waypoints: tuple[Joints, ...]
    slow: bool = False  # near the table: creep
    creep: int = 0  # the last `creep` waypoints at the creep speed (place.py CREEP)


@dataclass(frozen=True)
class Grip:
    label: str
    close: bool


Step = Move | Grip


class PlanError(ValueError):
    pass


def tip(q: Joints, tool_length: float) -> XYZ:
    f, z = ur3e.flange(q), ur3e.tool_z(q)
    return (
        f[0] + tool_length * z[0],
        f[1] + tool_length * z[1],
        f[2] + tool_length * z[2],
    )


def is_vertical(q: Joints) -> bool:
    return -ur3e.tool_z(q)[2] >= math.cos(math.radians(VERTICAL_DEG))


def violations(q: Joints, env: Envelope) -> list[str]:
    f, t = ur3e.flange(q), tip(q, env.tool_length)
    bad = []
    if f[1] > env.max_y_flange:
        bad.append(f"flange y {f[1]:+.3f} toward the wall")
    if t[1] > env.max_y_tip:
        bad.append(f"tip y {t[1]:+.3f} toward the wall")
    if t[2] < env.floor_z - 1e-4:
        bad.append(f"tip z {t[2]:+.3f} below the floor {env.floor_z:+.3f}")
    if f[2] < env.min_z_flange:
        bad.append(f"flange z {f[2]:+.3f} too low")
    r = math.hypot(f[0], f[1])
    if not env.radius[0] <= r <= env.radius[1]:
        bad.append(f"radius {r:.3f} outside {env.radius}")
    return bad


def path_violations(a: Joints, b: Joints, env: Envelope, steps: int = 20) -> list[str]:
    """Check the straight joint-space path a -> b, which is what movej follows."""
    for i in range(steps + 1):
        q = tuple(x + (y - x) * i / steps for x, y in zip(a, b, strict=True))
        v = violations(q, env)
        if v:
            return [f"{i / steps:.0%} of the way: {v[0]}"]
    return []


TIP_TOL = 0.0005


def _tip_ik(
    target: XYZ, seed: Joints, tool_length: float, wrist3: float
) -> Joints | None:
    """ur3e.ik accepts a tool axis up to 0.6 deg off, which moves a 0.2 m tip
    by 2 mm. Shift the flange goal by the tip error until the tip is on target."""
    goal = [target[0], target[1], target[2] + tool_length]
    q = seed
    for _ in range(5):
        sol = ur3e.ik((goal[0], goal[1], goal[2]), DOWN, q, wrist3)
        if sol is None or not is_vertical(sol):
            return None
        q = sol
        err = [a - b for a, b in zip(tip(q, tool_length), target, strict=True)]
        if max(abs(e) for e in err) < TIP_TOL:
            return q
        goal = [g - e for g, e in zip(goal, err, strict=True)]
    return None


def solve(target: XYZ, near: Joints, env: Envelope, wrist3: float = 0.0) -> Joints:
    """Joints putting the tool tip at `target`, pointing down, closest to `near`."""
    best: Joints | None = None
    best_d = math.inf
    for seed in (near, SEED):
        q = _tip_ik(target, seed, env.tool_length, wrist3)
        if q is None or violations(q, env):
            continue
        d = max(abs(a - b) for a, b in zip(q, near, strict=True))
        if d < best_d:
            best, best_d = q, d
    if best is None:
        raise PlanError(
            f"no safe vertical solution at tip "
            f"({target[0]:+.3f}, {target[1]:+.3f}, {target[2]:+.3f})"
        )
    return best


def line(
    start: XYZ,
    end: XYZ,
    near: Joints,
    env: Envelope,
    wrist3: float = 0.0,
    wrist3_end: float | None = None,
) -> tuple[Joints, ...]:
    """Waypoints moving the tip along a straight line, tool held vertical.
    With `wrist3_end`, wrist 3 turns evenly from `wrist3` to it on the way."""
    n = max(1, math.ceil(math.dist(start, end) / LINE_STEP))
    w_end = wrist3 if wrist3_end is None else wrist3_end
    out: list[Joints] = []
    prev = near
    for i in range(1, n + 1):
        p = tuple(a + (b - a) * i / n for a, b in zip(start, end, strict=True))
        q = solve(p, prev, env, wrist3 + (w_end - wrist3) * i / n)  # type: ignore[arg-type]
        if max(abs(a - b) for a, b in zip(q, prev, strict=True)) > MAX_STEP_DEG:
            raise PlanError(
                f"joint jump on the way to ({p[0]:+.3f}, {p[1]:+.3f}, {p[2]:+.3f})"
            )
        out.append(q)
        prev = q
    return tuple(out)


def travel(start: Joints, end: Joints, env: Envelope) -> Move:
    """Joint-space move, refused if any point on the way leaves the envelope."""
    v = path_violations(start, end, env, steps=60)
    if v:
        raise PlanError(f"travel unsafe: {v[0]}")
    return Move("travel", (end,))


def finger_yaw(q: Joints) -> float:
    """Heading of the tool x axis (the fingers' closing direction, up to 180
    degrees) in the base plane, degrees."""
    t = ur3e.fk(tuple(math.radians(v) for v in q))
    return math.degrees(math.atan2(t[1][0], t[0][0]))


def _wrap90(a: float) -> float:
    """An angle folded into [-45, 45): a square cube looks the same every 90."""
    return (a + 45.0) % 90.0 - 45.0


def square_wrist3(target: XYZ, env: Envelope, yaw: float) -> float:
    """Wrist 3 (degrees) that turns the fingers square to `yaw` (a board axis)
    above `target`, by the smallest turn. For a vertical tool, wrist 3 turns the
    fingers about the tool axis one for one; the sign is measured, not assumed."""
    q0 = solve(target, SEED, env, 0.0)
    q1 = solve(target, SEED, env, 10.0)
    sign = 1.0 if _wrap90(finger_yaw(q1) - finger_yaw(q0)) > 0 else -1.0
    return -sign * _wrap90(finger_yaw(q0) - yaw)


@dataclass(frozen=True)
class Heights:
    """Vertical offsets above a touched-off surface, in metres."""

    hover: float = 0.09  # carried cube clears placed ones by ~4 cm
    grasp: float = 0.02  # fingertips at half a 40 mm cube
    release: float = 0.005  # cube bottom this far above the board (+ RELEASE_CLEAR)


# The one default for lab.json `release_m`: the 5 mm Heights default lowered
# 8 mm (lab, 2026-11-18). Absolute, never lowered again on top; every board
# release also gets RELEASE_CLEAR (release_z).
DEFAULT_RELEASE_M = Heights().release - 0.008


def lab_heights(s: Mapping[str, object]) -> Heights:
    """Grasp and release heights from a lab.json dict (`grasp_m`, `release_m`),
    the one place their defaults live (place.py, play.py, roberto_runner.py)."""
    d = Heights()
    return Heights(
        grasp=float(s.get("grasp_m", d.grasp)),  # type: ignore[arg-type]
        release=float(s.get("release_m", DEFAULT_RELEASE_M)),  # type: ignore[arg-type]
    )


def release_z(cz: float, h: Heights) -> float:
    """Tip height at the release on a touched-off surface at `cz`."""
    return cz + h.grasp + h.release + RELEASE_CLEAR


# Optional lab.json per-target tip contact heights (m): `cell_z` one per cell
# (9), `staging_z` per printed staging square from Square 1 (1 to 6). A null
# entry, or no key, means the flat-board mean / the table height.
SURFACE_KEYS = {"cell_z": (9, 9), "staging_z": (1, len(board_frame.STAGING))}
SURFACE_TOL = 0.005  # a per-target height this far from the mean is a bad probe


def lab_surface_z(s: Mapping[str, object], key: str, mean_z: float) -> list[float]:
    """The one reader of lab.json `cell_z` / `staging_z`: every target's own
    contact height, else `mean_z` (the board mean for cells, the table for
    staging squares). One entry per target (9 cells, 6 squares). Raises
    PlanError on a list of the wrong length, a non-number, or a value more
    than SURFACE_TOL from `mean_z`."""
    lo, n = SURFACE_KEYS[key]
    raw = s.get(key)
    if raw is None:
        return [mean_z] * n
    if not isinstance(raw, list) or not lo <= len(raw) <= n:
        want = str(lo) if lo == n else f"{lo} to {n}"
        got = len(raw) if isinstance(raw, list) else type(raw).__name__
        raise PlanError(f"lab.json {key}: needs {want} entries, has {got}")
    out = [mean_z] * n
    for i, v in enumerate(raw):
        if v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, int | float):
            raise PlanError(f"lab.json {key}[{i}] is {v!r}, not a height in metres")
        if abs(v - mean_z) > SURFACE_TOL + 1e-9:
            raise PlanError(
                f"lab.json {key}[{i}] {v:+.4f} m is {abs(v - mean_z) * 1000:.1f} mm "
                f"from {mean_z:+.4f} (limit {SURFACE_TOL * 1000:.0f} mm): probe it again"
            )
        out[i] = float(v)
    return out


def press_in(
    cell_true: float,
    cell_plan: float,
    square_true: float,
    square_plan: float,
    h: Heights,
) -> float:
    """How far (m, > 0 into the paper) the cube's bottom goes below the cell
    at the release, for a cube gripped standing on a staging square. The plan
    heights are what the arm is told, the true ones what the surface is."""
    tip_above_bottom = square_plan + h.grasp - square_true  # at the grasp
    return cell_true - (release_z(cell_plan, h) - tip_above_bottom)


def creep_count(n: int, dist: float, creep_m: float = CREEP_M) -> int:
    """How many of the `n` evenly spaced waypoints of a `dist` m descent end
    a segment that lies (partly) in its last `creep_m`."""
    if n <= 0 or dist <= 0:
        return 0
    return min(n, math.ceil(creep_m * n / dist - 1e-9))


def pick_and_place(
    home: Joints,
    supply: XYZ,
    cell: XYZ,
    env: Envelope,
    h: Heights | None = None,
    wrist3: float = 0.0,
    square_to: float | None = None,
    pick_square_to: float | None = None,
    open_label: str = "open",
) -> list[Step]:
    """Home, pick from `supply`, place on `cell`, home.

    `supply` and `cell` are touched-off surface points (tip on the mat, tip on
    the board), so the grasp and release heights are offsets from them.
    With `square_to` (the board's yaw, degrees) the fingers are square to the
    board at the grasp and at the release; otherwise wrist 3 stays at `wrist3`
    and the cube turns with the base joint while it is carried.
    `pick_square_to` (degrees) squares the fingers to the cube itself at the
    grasp instead (a cube turned on its square); `open_label` names the open
    before the grasp, so a pick between cubes can open narrower.
    """
    h = h or Heights()
    sx, sy, sz = supply
    cx, cy, cz = cell
    above_supply = (sx, sy, sz + h.hover)
    at_supply = (sx, sy, sz + h.grasp)
    # The cube keeps its grasp offset: released, its bottom sits h.release up.
    above_cell = (cx, cy, cz + h.hover)
    at_cell = (cx, cy, release_z(cz, h))
    for name, p in (("supply", at_supply), ("cell", at_cell)):
        if p[2] < env.floor_z:
            raise PlanError(f"{name} target z {p[2]:+.3f} is below the floor")

    w_s = w_c = wrist3
    if square_to is not None:
        w_s = square_wrist3(above_supply, env, square_to)
        w_c = square_wrist3(above_cell, env, square_to)
    if pick_square_to is not None:
        w_s = square_wrist3(above_supply, env, pick_square_to)
    q_above_supply = solve(above_supply, SEED, env, w_s)
    down_supply = line(above_supply, at_supply, q_above_supply, env, w_s)
    up_supply = line(at_supply, above_supply, down_supply[-1], env, w_s)
    across = line(above_supply, above_cell, up_supply[-1], env, w_s, w_c)
    down_cell = line(above_cell, at_cell, across[-1], env, w_c)
    up_cell = line(at_cell, above_cell, down_cell[-1], env, w_c)

    to_supply = travel(home, q_above_supply, env)
    back = travel(up_cell[-1], home, env)
    # Three programs, not seven: each program ends in a full stop and the next
    # one costs an upload and a start, which made the placement stop and go
    # (lab, 2026-11-18). The fingers open at home, so the arm runs from home
    # down to the cube in one go; between the grips each leg is one blended
    # program that stops exactly only at its end (the grasp, the release, home)
    # and where the creep onto the cell begins (place.py urscript).
    # Approach and transit speeds are the same (place.py SPEED, ADR 18).
    return [
        Grip(open_label, close=False),
        Move("down to cube", (*to_supply.waypoints, *down_supply), slow=True),
        Grip("grasp", close=True),
        Move(
            "down to cell",
            (*up_supply, *across, *down_cell),
            slow=True,
            creep=creep_count(len(down_cell), above_cell[2] - at_cell[2]),
        ),
        Grip("release", close=False),
        Move("home", (*up_cell, *back.waypoints), slow=True),
    ]


def board_cells(
    c0: XYZ, c2: XYZ, c6: XYZ, s: Mapping[str, object] | None = None
) -> list[XYZ]:
    """The nine cell centres from three touched-off ones (0, 2 and 6).

    Numbering as board_perception: row-major from cell 0, the corner nearest
    marker 0. Every cell gets the mean touch-off height, unless the lab.json
    dict `s` has its own probe in `cell_z` (lab_surface_z); XY never changes.
    """
    mean = (c0[2] + c2[2] + c6[2]) / 3
    zs: Sequence[float] = [mean] * 9 if s is None else lab_surface_z(s, "cell_z", mean)
    out = []
    for i in range(9):
        r, c = divmod(i, 3)
        out.append(
            (
                c0[0] + (c2[0] - c0[0]) * c / 2 + (c6[0] - c0[0]) * r / 2,
                c0[1] + (c2[1] - c0[1]) * c / 2 + (c6[1] - c0[1]) * r / 2,
                zs[i],
            )
        )
    return out


def board_shape_errors(
    c0: XYZ, c2: XYZ, c6: XYZ, pitch: float, tol: float = 0.008
) -> list[str]:
    """Catch a mistyped or mis-touched cell: the board is a 2-pitch square."""
    bad = []
    a = math.dist(c0[:2], c2[:2])
    b = math.dist(c0[:2], c6[:2])
    for name, d in (("cell 0 to 2", a), ("cell 0 to 6", b)):
        if abs(d - 2 * pitch) > tol:
            bad.append(f"{name} is {d * 1000:.0f} mm, expected {2 * pitch * 1000:.0f}")
    ux, uy = c2[0] - c0[0], c2[1] - c0[1]
    vx, vy = c6[0] - c0[0], c6[1] - c0[1]
    if a and b:
        angle = math.degrees(
            math.acos(max(-1.0, min(1.0, (ux * vx + uy * vy) / (a * b))))
        )
        if abs(angle - 90) > 5:
            bad.append(f"rows and columns meet at {angle:.0f} deg, expected 90")
    if max(c0[2], c2[2], c6[2]) - min(c0[2], c2[2], c6[2]) > 0.006:
        bad.append(
            "touch-off heights differ by more than 6 mm: board not flat or "
            "a touch was not made"
        )
    return bad


def carry_to(
    home: Joints,
    cell: XYZ,
    env: Envelope,
    h: Heights | None = None,
    wrist3: float = 0.0,
    square_to: float | None = None,
) -> list[Step]:
    """The second half of pick_and_place, for a cube already in the fingers
    (a placement retried after the board moved)."""
    h = h or Heights()
    cx, cy, cz = cell
    above_cell = (cx, cy, cz + h.hover)
    at_cell = (cx, cy, release_z(cz, h))
    if at_cell[2] < env.floor_z:
        raise PlanError(f"cell target z {at_cell[2]:+.3f} is below the floor")
    if square_to is not None:
        wrist3 = square_wrist3(above_cell, env, square_to)
    q_above = solve(above_cell, SEED, env, wrist3)
    down_cell = line(above_cell, at_cell, q_above, env, wrist3)
    up_cell = line(at_cell, above_cell, down_cell[-1], env, wrist3)
    return [
        Move("across to cell", travel(home, q_above, env).waypoints),
        Move(
            "down to cell",
            down_cell,
            slow=True,
            creep=creep_count(len(down_cell), above_cell[2] - at_cell[2]),
        ),
        Grip("release", close=False),
        Move("up from cell", up_cell, slow=True),
        Move("home", travel(up_cell[-1], home, env).waypoints),
    ]


def retreat(q: Joints, home: Joints, env: Envelope, clear_z: float) -> list[Move]:
    """From wherever the arm stopped: straight up to `clear_z` if the tool is
    vertical and lower than that, then home, every path checked."""
    out: list[Move] = []
    here = q
    t = tip(q, env.tool_length)
    if is_vertical(q) and t[2] < clear_z:
        up = line(t, (t[0], t[1], clear_z), q, env, wrist3=q[5])  # keep the wrist
        out.append(Move("up", up, slow=True))
        here = up[-1]
    out.append(Move("home", travel(here, home, env).waypoints))
    return out


def remaining(m: Move, q: Joints) -> Move:
    """The rest of a move that stopped at `q` on its way.

    The arm stopped on the path between two waypoints; continue from the first
    waypoint it has not yet passed. The short joint path from `q` to there is
    checked again by whoever emits the program (core/urscript.py)."""
    wps = m.waypoints

    def d(a: Joints, b: Joints) -> float:
        return max(abs(x - y) for x, y in zip(a, b, strict=True))

    i = min(range(len(wps)), key=lambda k: d(wps[k], q))
    if i + 1 < len(wps) and d(q, wps[i + 1]) <= d(wps[i], wps[i + 1]):
        i += 1  # already past the nearest one
    return Move(m.label, wps[i:], m.slow, min(m.creep, len(wps) - i))
