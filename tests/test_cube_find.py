"""Cube finder, tested on scenes rendered through the real hand-eye geometry."""

from __future__ import annotations

import cv2
import numpy as np
import pytest
from hri_tictactoe.cube_find import (
    CubeConfig,
    find_cube,
    median_frame,
    pixel_to_plane,
    project,
)

K = np.array([[615.0, 0, 320.0], [0, 615.0, 240.0], [0, 0, 1.0]])
DIST = np.zeros(5)
T = np.array(
    [
        [-0.66615, 0.37474, -0.64484, 0.50018],
        [0.73933, 0.44560, -0.50481, 0.72509],
        [0.09817, -0.81303, -0.57389, 0.38579],
        [0.0, 0.0, 0.0, 1.0],
    ]
)
CFG = CubeConfig()


def mat_frame(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    img = np.full((480, 640, 3), 22, np.uint8)
    img[::40, :] = 200
    img[:, ::40] = 200
    noise = rng.normal(0, 2, img.shape)
    return np.clip(img + noise, 0, 255).astype(np.uint8)


def draw_box(
    img: np.ndarray,
    centre: tuple[float, float],
    size: float,
    height: float,
    value: int = 70,
) -> np.ndarray:
    out = img.copy()
    cx, cy = centre
    h = size / 2
    pts = np.array(
        [
            (cx + sx * h, cy + sy * h, CFG.table_z + z)
            for sx in (-1, 1)
            for sy in (-1, 1)
            for z in (0, height)
        ],
        np.float64,
    )
    hull = cv2.convexHull(project(pts, K, DIST, T).astype(np.float32))
    cv2.fillConvexPoly(out, hull.astype(np.int32), (value, value, value))
    return out


def test_pixel_to_plane_inverts_projection() -> None:
    p = np.array([[0.05, 0.43, CFG.table_z]])
    px = project(p, K, DIST, T)[0]
    got = pixel_to_plane((float(px[0]), float(px[1])), K, DIST, T, CFG.table_z)
    assert got is not None
    assert got == pytest.approx((0.05, 0.43, CFG.table_z), abs=1e-6)


def test_no_change_finds_nothing() -> None:
    ref = mat_frame(0)
    assert find_cube(mat_frame(1), ref, K, DIST, T) is None


@pytest.mark.parametrize(
    "centre", [(0.007, 0.454), (-0.05, 0.50), (0.08, 0.40), (0.0, 0.46)]
)
def test_cube_position_within_a_centimetre(centre: tuple[float, float]) -> None:
    ref = mat_frame(0)
    frame = draw_box(mat_frame(1), centre, 0.04, 0.04)
    fix = find_cube(frame, ref, K, DIST, T)
    assert fix is not None
    assert abs(fix.x - centre[0]) < 0.012
    assert abs(fix.y - centre[1]) < 0.012
    assert 0.03 < fix.side < 0.07


def test_large_object_is_not_a_cube() -> None:
    ref = mat_frame(0)
    frame = draw_box(mat_frame(1), (0.0, 0.454), 0.15, 0.10)
    assert find_cube(frame, ref, K, DIST, T) is None


def test_change_outside_the_region_is_ignored() -> None:
    ref = mat_frame(0)
    frame = draw_box(mat_frame(1), (0.0, 0.454), 0.04, 0.04)
    cfg = CubeConfig(region_centre=(0.0, 0.10), region_half=0.05)
    assert find_cube(frame, ref, K, DIST, T, cfg) is None


def test_median_reference_drops_a_passing_object() -> None:
    clean = mat_frame(0)
    passing = draw_box(clean, (0.0, 0.454), 0.04, 0.04)
    ref = median_frame([clean, passing, clean])
    assert find_cube(passing, ref, K, DIST, T) is not None
