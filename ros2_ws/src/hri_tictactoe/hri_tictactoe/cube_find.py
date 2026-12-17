"""Find a small object on the table by differencing against an empty-table frame.

The mat is black, so a dark cube cannot be told from it by colour. Instead the
caller keeps a reference frame of the empty table; whatever differs inside the
table region, and is the right size, is the cube. Position comes from the saved
hand-eye calibration and the table height, so no markers are needed.

Pure OpenCV and numpy: no ROS, so it is tested on synthetic scenes.
"""

from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

Mat = np.ndarray


@dataclass(frozen=True)
class CubeConfig:
    table_z: float = -0.016        # table height in base_link, m
    cube_size: float = 0.04        # edge length, m
    region_centre: tuple[float, float] = (0.0, 0.454)   # base_link xy, m
    region_half: float = 0.22      # half the side of the search square, m
    threshold: int = 28            # grey-level difference that counts as change
    min_side: float = 0.025        # accepted blob size, equivalent side in m
    max_side: float = 0.09


@dataclass(frozen=True)
class CubeFix:
    x: float
    y: float
    z: float                       # centre of the cube, base_link, m
    side: float                    # equivalent side of the blob, m
    pixel: tuple[float, float]
    area_px: int


def pixel_to_plane(px: tuple[float, float], k: Mat, dist: Mat, t_base_cam: Mat,
                   z: float) -> tuple[float, float, float] | None:
    """Intersect the camera ray through `px` with the plane at height `z`."""
    pt = np.array([[px]], np.float64)
    n = cv2.undistortPoints(pt, k, dist).reshape(2)
    ray_cam = np.array([n[0], n[1], 1.0])
    rot, origin = t_base_cam[:3, :3], t_base_cam[:3, 3]
    ray = rot @ ray_cam
    if abs(ray[2]) < 1e-9:
        return None
    s = (z - origin[2]) / ray[2]
    if s <= 0:
        return None
    p = origin + s * ray
    return float(p[0]), float(p[1]), float(p[2])


def project(points: Mat, k: Mat, dist: Mat, t_base_cam: Mat) -> Mat:
    """base_link points (N,3) -> pixels (N,2)."""
    t_cam_base = np.linalg.inv(t_base_cam)
    pc = (t_cam_base[:3, :3] @ points.T).T + t_cam_base[:3, 3]
    px, _ = cv2.projectPoints(pc.astype(np.float64), np.zeros(3), np.zeros(3), k, dist)
    return px.reshape(-1, 2)


def region_mask(shape: tuple[int, int], k: Mat, dist: Mat, t_base_cam: Mat,
                cfg: CubeConfig) -> Mat:
    """Mask of the image covered by the table square and a cube standing on it."""
    cx, cy = cfg.region_centre
    h = cfg.region_half
    corners = [(cx + sx * h, cy + sy * h) for sx in (-1, 1) for sy in (-1, 1)]
    pts = np.array([(x, y, z) for x, y in corners
                    for z in (cfg.table_z, cfg.table_z + cfg.cube_size)], np.float64)
    hull = cv2.convexHull(project(pts, k, dist, t_base_cam).astype(np.float32))
    mask = np.zeros(shape, np.uint8)
    cv2.fillConvexPoly(mask, hull.astype(np.int32), 255)
    return mask


def _grey(frame: Mat) -> Mat:
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) if frame.ndim == 3 else frame
    return cv2.GaussianBlur(g, (7, 7), 0)


def find_cube(frame: Mat, reference: Mat, k: Mat, dist: Mat, t_base_cam: Mat,
              cfg: CubeConfig | None = None) -> CubeFix | None:
    """Cube position in base_link, or None when nothing cube-sized changed."""
    cfg = cfg or CubeConfig()
    diff = cv2.absdiff(_grey(frame), _grey(reference))
    _, binary = cv2.threshold(diff, cfg.threshold, 255, cv2.THRESH_BINARY)
    binary = cv2.bitwise_and(binary, region_mask(binary.shape, k, dist, t_base_cam, cfg))
    kern = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    binary = cv2.morphologyEx(binary, cv2.MORPH_OPEN, kern)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kern)

    count, _, stats, cents = cv2.connectedComponentsWithStats(binary)
    z_mid = cfg.table_z + cfg.cube_size / 2
    fx = float(k[0, 0])
    best: CubeFix | None = None
    for i in range(1, count):
        area = int(stats[i, cv2.CC_STAT_AREA])
        px = (float(cents[i][0]), float(cents[i][1]))
        p = pixel_to_plane(px, k, dist, t_base_cam, z_mid)
        if p is None:
            continue
        depth = float(np.linalg.norm(np.array(p) - t_base_cam[:3, 3]))
        side = float(np.sqrt(area)) * depth / fx
        if not cfg.min_side <= side <= cfg.max_side:
            continue
        if best is None or area > best.area_px:
            best = CubeFix(p[0], p[1], z_mid, side, px, area)
    return best


def median_frame(frames: list[Mat]) -> Mat:
    """Per-pixel median, so a hand crossing one frame does not enter the reference."""
    return np.median(np.stack(frames), axis=0).astype(np.uint8)
