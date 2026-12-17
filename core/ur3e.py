"""UR3e forward kinematics and the hand-eye calibration pose set.

Everything here is in the UR controller's own `base` frame, the one the pendant
and URScript use (see core/frames.py). +Y points at the wall.

The poses are joint-space perturbations of the home pose, and every one is
checked by forward kinematics against limits that keep the arm, and the
gripper hanging below it, away from the wall and the table.
"""

from __future__ import annotations

import math

Mat = list[list[float]]

# Standard UR3e DH parameters (metres, radians).
A = (0.0, -0.24355, -0.2132, 0.0, 0.0, 0.0)
D = (0.15185, 0.0, 0.0, 0.13105, 0.08535, 0.0921)
ALPHA = (math.pi / 2, 0.0, 0.0, math.pi / 2, -math.pi / 2, 0.0)

HOME_DEG = (0.0, -90.0, 0.0, -90.0, 0.0, 0.0)

# Flange to closed fingertips along tool Z. The 2026-11-12 probe put the real
# fingertips on the mat while 0.20 m read +35 mm, so about 0.25 m.
# Assuming it too short would put the real tip lower.
GRIPPER_LENGTH = 0.25

# Robotiq 2F-85 with long fingers, set by every motion program so the force
# sensor and collision detection do not run on the pendant's 0.19 kg (lab log
# 2026-11-12). Mass from the lab estimate; the centre of gravity is a guess
# along the tool axis, to be replaced by the pendant's payload Measure result.
PAYLOAD_KG = 1.0
PAYLOAD_COG = (0.0, 0.0, 0.07)

# Limits in the pendant base frame. Y negative is the mat side.
MAX_Y_FLANGE = -0.10     # flange must stay at least 10 cm away from the wall plane
MAX_Y_TIP = -0.05
MIN_Z_TIP = 0.15         # gripper tip stays above the table
MIN_Z_FLANGE = 0.25
RADIUS = (0.18, 0.42)    # reach envelope of the flange in the XY plane


def _mul(a: Mat, b: Mat) -> Mat:
    return [[sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)]


def _dh(a: float, d: float, alpha: float, theta: float) -> Mat:
    ct, st, ca, sa = math.cos(theta), math.sin(theta), math.cos(alpha), math.sin(alpha)
    return [
        [ct, -st * ca, st * sa, a * ct],
        [st, ct * ca, -ct * sa, a * st],
        [0.0, sa, ca, d],
        [0.0, 0.0, 0.0, 1.0],
    ]


def fk(q_rad: tuple[float, ...]) -> Mat:
    """Flange pose in the pendant base frame."""
    t: Mat = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    for i in range(6):
        t = _mul(t, _dh(A[i], D[i], ALPHA[i], q_rad[i]))
    return t


def joint_origins(q_deg: tuple[float, ...]) -> list[tuple[float, float, float]]:
    """Base, then the origin of every DH frame up to the flange. The UR links
    are offset from the DH axes by up to 0.13 m, so treat these as a skeleton
    with a generous radius, not as the arm's surface."""
    t: Mat = [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]
    out = [(0.0, 0.0, 0.0)]
    for i, q in enumerate(q_deg):
        # Also the point between the d and a offsets of each link, so the
        # segments follow the link instead of cutting its corner.
        mid = _mul(t, _dh(0.0, D[i], 0.0, math.radians(q)))
        out.append((mid[0][3], mid[1][3], mid[2][3]))
        t = _mul(t, _dh(A[i], D[i], ALPHA[i], math.radians(q)))
        out.append((t[0][3], t[1][3], t[2][3]))
    return out


def flange(q_deg: tuple[float, ...]) -> tuple[float, float, float]:
    t = fk(tuple(math.radians(v) for v in q_deg))
    return t[0][3], t[1][3], t[2][3]


def tool_z(q_deg: tuple[float, ...]) -> tuple[float, float, float]:
    t = fk(tuple(math.radians(v) for v in q_deg))
    return t[0][2], t[1][2], t[2][2]


def tip(q_deg: tuple[float, ...]) -> tuple[float, float, float]:
    f, z = flange(q_deg), tool_z(q_deg)
    return tuple(f[i] + GRIPPER_LENGTH * z[i] for i in range(3))  # type: ignore[return-value]


def violations(q_deg: tuple[float, ...]) -> list[str]:
    """Why this configuration is not safe to command. Empty means acceptable."""
    f, t = flange(q_deg), tip(q_deg)
    bad = []
    if f[1] > MAX_Y_FLANGE:
        bad.append(f"flange y {f[1]:+.3f} toward the wall")
    if t[1] > MAX_Y_TIP:
        bad.append(f"tip y {t[1]:+.3f} toward the wall")
    if t[2] < MIN_Z_TIP:
        bad.append(f"tip z {t[2]:.3f} too low")
    if f[2] < MIN_Z_FLANGE:
        bad.append(f"flange z {f[2]:.3f} too low")
    r = math.hypot(f[0], f[1])
    if not RADIUS[0] <= r <= RADIUS[1]:
        bad.append(f"radius {r:.3f} outside {RADIUS}")
    return bad


def _solve(a: list[list[float]], b: list[float]) -> list[float]:
    n = len(b)
    m = [row[:] + [b[i]] for i, row in enumerate(a)]
    for c in range(n):
        piv = max(range(c, n), key=lambda r: abs(m[r][c]))
        m[c], m[piv] = m[piv], m[c]
        for r in range(c + 1, n):
            f = m[r][c] / m[c][c]
            for k in range(c, n + 1):
                m[r][k] -= f * m[c][k]
    x = [0.0] * n
    for r in range(n - 1, -1, -1):
        x[r] = (m[r][n] - sum(m[r][k] * x[k] for k in range(r + 1, n))) / m[r][r]
    return x


def _residual(q: list[float], pos: tuple[float, float, float],
              zdir: tuple[float, float, float]) -> list[float]:
    t = fk(tuple(q))
    return [t[0][3] - pos[0], t[1][3] - pos[1], t[2][3] - pos[2],
            0.1 * (t[0][2] - zdir[0]), 0.1 * (t[1][2] - zdir[1]), 0.1 * (t[2][2] - zdir[2])]


def ik(pos: tuple[float, float, float], zdir: tuple[float, float, float],
       seed_deg: tuple[float, ...], q6_deg: float = 0.0) -> tuple[float, ...] | None:
    """Joints (degrees) putting the flange at `pos` with tool Z along `zdir`.

    Damped least squares from `seed_deg`, wrist 3 held at `q6_deg`. Returns None
    when it does not converge to within 0.5 mm and 0.5 degrees.
    """
    q = [math.radians(v) for v in seed_deg[:5]] + [math.radians(q6_deg)]
    lam = 1e-3
    for _ in range(60):
        r = _residual(q, pos, zdir)
        if max(abs(v) for v in r[:3]) < 5e-4 and max(abs(v) for v in r[3:]) < 1e-3 * 0.1 * 8:
            break
        jac = []
        for j in range(5):
            dq = q[:]
            dq[j] += 1e-6
            r2 = _residual(dq, pos, zdir)
            jac.append([(r2[k] - r[k]) / 1e-6 for k in range(6)])
        jtj = [[sum(jac[a][k] * jac[b][k] for k in range(6)) + (lam if a == b else 0.0)
                for b in range(5)] for a in range(5)]
        jtr = [-sum(jac[a][k] * r[k] for k in range(6)) for a in range(5)]
        step = _solve(jtj, jtr)
        for j in range(5):
            q[j] += max(-0.3, min(0.3, step[j]))
    r = _residual(q, pos, zdir)
    if max(abs(v) for v in r[:3]) > 5e-4 or max(abs(v) for v in r[3:]) > 0.1 * 0.01:
        return None
    return tuple(math.degrees(v) for v in q)


def path_violations(a: tuple[float, ...], b: tuple[float, ...], steps: int = 30) -> list[str]:
    """Check the straight joint-space path a -> b, which is what movej follows."""
    for i in range(steps + 1):
        f = i / steps
        q = tuple(x + (y - x) * f for x, y in zip(a, b, strict=True))
        v = violations(q)
        if v:
            return [f"{f:.0%} of the way: {v[0]}"]
    return []


def _dir(tilt_deg: float, azimuth_deg: float) -> tuple[float, float, float]:
    t, p = math.radians(tilt_deg), math.radians(azimuth_deg)
    return math.sin(t) * math.cos(p), math.sin(t) * math.sin(p), -math.cos(t)


# Tool-down patch in front of the camera: (tip x, tip y, tip z, tilt, azimuth).
# Azimuth is the direction the tool leans toward in the base XY plane. The
# flange must be about 0.2 m higher than the tip, and the UR3e cannot hold the
# tool vertical everywhere, so some of these are dropped by the solver.
_PATCH = (
    (0.00, -0.30, 0.16, 0, 0),
    (0.10, -0.28, 0.18, 20, 90),
    (-0.10, -0.28, 0.18, 20, -90),
    (0.00, -0.34, 0.20, 25, 180),
    (0.00, -0.24, 0.22, 25, 0),
    (0.12, -0.32, 0.24, 30, -135),
    (-0.12, -0.32, 0.24, 30, 135),
    (0.00, -0.30, 0.28, 0, 0),
)

# Snaked per position so wrist 3 never makes a large jump. The marker faced the
# camera near 0 degrees on the real arm; plus and minus 90 never saw it.
WRIST3_SWEEP = (-90.0, -45.0, 0.0, 45.0, 90.0)

MAX_JUMP_DEG = 100.0

_SEEDS = tuple((q1, q2, q3, q4, 90.0, 0.0)
               for q1 in (-60, 0, 60)
               for q2 in (-90, -120)
               for q3 in (-90, 0, 90)
               for q4 in (-120, -60))


def _solve_near(pos: tuple[float, float, float], zdir: tuple[float, float, float],
                q6: float, prev: tuple[float, ...]) -> tuple[float, ...] | None:
    """The acceptable solution closest in joint space to `prev`, or None."""
    best, best_d = None, 1e9
    for seed in _SEEDS:
        q = ik(pos, zdir, seed, q6)
        if q is None or violations(q) or path_violations(prev, q):
            continue
        d = max(abs(a - b) for a, b in zip(q, prev, strict=True))
        if d <= MAX_JUMP_DEG and d < best_d:
            best, best_d = q, d
    return best


def lookdown_poses() -> list[tuple[str, tuple[float, ...]]]:
    """(label, joints in degrees) for hand-eye capture, tool pointing roughly down.

    Wrist 3 is swept because the marker's mounting side is not known: whichever
    rotation turns it toward the camera is kept by the runner, the rest are
    skipped for lack of a detection. Every pose and the joint-space move from
    the previous one is FK-checked; anything unsafe is dropped, not clamped.
    """
    out: list[tuple[str, tuple[float, ...]]] = []
    prev: tuple[float, ...] = HOME_DEG
    for n, (x, y, z, tilt, az) in enumerate(_PATCH):
        zdir = _dir(tilt, az)
        pos = (x - GRIPPER_LENGTH * zdir[0], y - GRIPPER_LENGTH * zdir[1],
               z - GRIPPER_LENGTH * zdir[2])
        sweep = WRIST3_SWEEP if n % 2 == 0 else WRIST3_SWEEP[::-1]
        for w in sweep:
            q = _solve_near(pos, zdir, w, prev)
            if q is None:
                continue
            out.append((f"p{n}w{int(w)}", q))
            prev = q
    return out
