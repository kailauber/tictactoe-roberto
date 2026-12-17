"""Which cells the arm hides from the camera, from the joints alone.

The arm's skeleton (core/ur3e.joint_origins plus the tool) is projected through
the camera, each segment widened by a link radius. A cell whose cube top lies
behind a widened segment cannot be read, so its reading must not count.
Pinhole without distortion: the D435 colour stream reports none.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

from core import board_frame, rigid, ur3e

Vec = rigid.Vec

LINK_RADIUS = 0.06  # m, upper arm and forearm with their offset housings
TOOL_RADIUS = 0.06  # m, wrist and the 2F-85 with a cube in its fingers
SAMPLES = 8  # per segment


@dataclass(frozen=True)
class Pinhole:
    fx: float
    fy: float
    cx: float
    cy: float
    width: int
    height: int


# D435 colour at 1280x720, factory intrinsics (infra/tools/vision.py).
D435_1280 = Pinhole(918.239, 916.401, 637.673, 365.800, 1280, 720)


def project(
    cam: Pinhole, t_cam_world: Sequence[Sequence[float]], p: Sequence[float]
) -> tuple[float, float, float] | None:
    """(u, v, depth) of a world point, or None behind the camera."""
    x, y, z = rigid.apply(t_cam_world, p)
    if z <= 1e-6:
        return None
    return (cam.fx * x / z + cam.cx, cam.fy * y / z + cam.cy, z)


def skeleton(
    q_deg: tuple[float, ...], tool_length: float
) -> list[tuple[Vec, Vec, float]]:
    """(start, end, radius) segments from the shoulder to the fingertips."""
    pts = ur3e.joint_origins(q_deg)
    f, z = ur3e.flange(q_deg), ur3e.tool_z(q_deg)
    tip = (
        f[0] + tool_length * z[0],
        f[1] + tool_length * z[1],
        f[2] + tool_length * z[2],
    )
    segs = [(pts[i], pts[i + 1], LINK_RADIUS) for i in range(1, len(pts) - 1)]
    segs.append((f, tip, TOOL_RADIUS))
    return [s for s in segs if s[0] != s[1]]


def hidden_cells(
    q_deg: tuple[float, ...],
    tool_length: float,
    t_pendant_cam: Sequence[Sequence[float]],
    t_pendant_board: Sequence[Sequence[float]],
    cam: Pinhole = D435_1280,
) -> set[int]:
    """Cells whose cube top is behind the arm, as seen from the camera."""
    t_cam = rigid.inv(t_pendant_cam)
    targets = []
    for i in range(9):
        cx, cy, _ = board_frame.cell_in_board(i)
        p = rigid.apply(t_pendant_board, (cx, cy, board_frame.CUBE))
        pr = project(cam, t_cam, p)
        if pr is not None:
            # Half a cube around the centre must be visible to read it.
            targets.append((i, pr, cam.fx * board_frame.CUBE / 2 / pr[2]))
    arm = []
    for a, b, radius in skeleton(q_deg, tool_length):
        for k in range(SAMPLES + 1):
            s = tuple(a[j] + (b[j] - a[j]) * k / SAMPLES for j in range(3))
            pr = project(cam, t_cam, s)
            if pr is not None:
                arm.append((pr, cam.fx * radius / pr[2]))
    out = set()
    for i, (u, v, depth), cell_r in targets:
        for (au, av, adepth), arm_r in arm:
            if adepth < depth and (au - u) ** 2 + (av - v) ** 2 < (arm_r + cell_r) ** 2:
                out.add(i)
                break
    return out


def over_board(
    q_deg: tuple[float, ...],
    tool_length: float,
    t_pendant_board: Sequence[Sequence[float]],
    margin: float = 0.06,
    height: float = 0.25,
) -> bool:
    """Whether any part of the tool is above the board or its staging rows,
    lower than `height` over it."""
    t_board = rigid.inv(t_pendant_board)
    half_x = max(abs(x) for x, _ in board_frame.STAGING) + margin
    half_y = 1.5 * board_frame.PITCH + margin
    for a, b, _ in skeleton(q_deg, tool_length)[-2:]:
        for k in range(SAMPLES + 1):
            s = tuple(a[j] + (b[j] - a[j]) * k / SAMPLES for j in range(3))
            x, y, z = rigid.apply(t_board, s)
            if abs(x) <= half_x and abs(y) <= half_y and z < height:
                return True
    return False
