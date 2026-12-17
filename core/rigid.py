"""4x4 rigid transforms as nested lists, so core/ needs no numpy.

`T_a_b` maps points from frame b into frame a: p_a = T_a_b @ p_b.
"""

from __future__ import annotations

import math
from collections.abc import Sequence

Mat = list[list[float]]
Vec = tuple[float, float, float]


def identity() -> Mat:
    return [[1.0 if i == j else 0.0 for j in range(4)] for i in range(4)]


def mul(a: Sequence[Sequence[float]], b: Sequence[Sequence[float]]) -> Mat:
    return [
        [sum(a[i][k] * b[k][j] for k in range(4)) for j in range(4)] for i in range(4)
    ]


def inv(t: Sequence[Sequence[float]]) -> Mat:
    """Inverse of a rigid transform: transpose the rotation, rotate the shift."""
    r = [[t[j][i] for j in range(3)] for i in range(3)]
    p = [-sum(r[i][k] * t[k][3] for k in range(3)) for i in range(3)]
    return [r[0] + [p[0]], r[1] + [p[1]], r[2] + [p[2]], [0.0, 0.0, 0.0, 1.0]]


def apply(t: Sequence[Sequence[float]], p: Sequence[float]) -> Vec:
    return (
        t[0][0] * p[0] + t[0][1] * p[1] + t[0][2] * p[2] + t[0][3],
        t[1][0] * p[0] + t[1][1] * p[1] + t[1][2] * p[2] + t[1][3],
        t[2][0] * p[0] + t[2][1] * p[1] + t[2][2] * p[2] + t[2][3],
    )


def rot_z(angle: float) -> Mat:
    c, s = math.cos(angle), math.sin(angle)
    return [
        [c, -s, 0.0, 0.0],
        [s, c, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
    ]


def from_axes(x: Vec, y: Vec, z: Vec, origin: Vec) -> Mat:
    return [
        [x[0], y[0], z[0], origin[0]],
        [x[1], y[1], z[1], origin[1]],
        [x[2], y[2], z[2], origin[2]],
        [0.0, 0.0, 0.0, 1.0],
    ]


def sub(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (a[0] - b[0], a[1] - b[1], a[2] - b[2])


def dot(a: Sequence[float], b: Sequence[float]) -> float:
    return a[0] * b[0] + a[1] * b[1] + a[2] * b[2]


def cross(a: Sequence[float], b: Sequence[float]) -> Vec:
    return (
        a[1] * b[2] - a[2] * b[1],
        a[2] * b[0] - a[0] * b[2],
        a[0] * b[1] - a[1] * b[0],
    )


def unit(a: Sequence[float]) -> Vec:
    n = math.sqrt(dot(a, a))
    if n < 1e-12:
        raise ValueError("zero-length vector")
    return (a[0] / n, a[1] / n, a[2] / n)


def is_rigid(t: Sequence[Sequence[float]], tol: float = 1e-6) -> bool:
    """Orthonormal, right-handed rotation and a plain bottom row."""
    if len(t) != 4 or any(len(row) != 4 for row in t):
        return False
    cols = [(t[0][j], t[1][j], t[2][j]) for j in range(3)]
    for i in range(3):
        for j in range(3):
            if abs(dot(cols[i], cols[j]) - (1.0 if i == j else 0.0)) > tol:
                return False
    if dot(cross(cols[0], cols[1]), cols[2]) < 0:
        return False
    return all(
        abs(v - w) <= tol for v, w in zip(t[3], (0.0, 0.0, 0.0, 1.0), strict=True)
    )


def wrap_yaw(radians: float) -> float:
    """Signed shortest turn, preserving remainder's tie rule at ±π."""
    return math.remainder(radians, 2 * math.pi)


def yaw_error_deg(radians: float) -> float:
    return math.degrees(abs(wrap_yaw(radians)))


def yaw_of(t: Sequence[Sequence[float]]) -> float:
    """Rotation about z of a transform whose z axis is (nearly) vertical."""
    return math.atan2(t[1][0], t[0][0])
