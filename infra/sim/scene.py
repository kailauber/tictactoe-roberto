"""What the two cameras would see, rendered from a small model of the table.

The board camera (micro) is a D435 at 1280x720 with factory intrinsics; the
board, its marker cards, the grid sheet, the cubes with an X or O on top, a
hand and the arm's skeleton are drawn through its pose. The social camera
(macro) is a plain picture: a face whose width encodes the distance.

Cubes follow the arm: `grip` attaches the cube under the fingertips and
releases it where they are, so a placement made by the real tool code through
the fake controller lands where the arm put it.
"""

from __future__ import annotations

import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np

_BOARD_FIND = Path(__file__).resolve().parents[2] / "ros2_ws/src/hri_tictactoe"
if str(_BOARD_FIND) not in sys.path:
    sys.path.insert(0, str(_BOARD_FIND))

from hri_tictactoe import board_find  # noqa: E402

from core import board_frame, occlusion, ur3e  # noqa: E402
from core.frames import pendant_to_base_link  # noqa: E402

K = np.array([[918.239, 0, 637.673], [0, 916.401, 365.800], [0, 0, 1.0]])
DIST = np.zeros(5)
SIZE = (1280, 720)
TABLE = -0.016  # base_link z of the mat
SPACING = board_find.BoardConfig(marker_size=0.06).spacing  # both sheets
TEX = 2000  # board texture, px per metre
TEX_HALF = (0.30, 0.20)  # m
# The A3 sheet in the board frame (make_board_a3.py: board centre 150 mm from
# the left edge, 148.5 mm from the bottom), with the staging squares on it.
SHEET = (-0.150, -0.1485, 0.270, 0.1485)  # x0, y0, x1, y1
SQUARE = 0.046
FINGER_R = 0.010  # closed 2F-85 fingertips, half their depth (m)
FINGER_LEN = 0.05


def look_at(eye: np.ndarray, target: np.ndarray) -> np.ndarray:
    """Camera pose in base_link: optical z toward target, image y roughly down."""
    z = target - eye
    z /= np.linalg.norm(z)
    x = np.cross(z, np.array([0.0, 0.0, 1.0]))
    x /= np.linalg.norm(x)
    y = np.cross(z, x)
    t = np.eye(4)
    t[:3, :3] = np.column_stack([x, y, z])
    t[:3, 3] = eye
    return t


# High on the player's side, looking down at the board: steep enough that a
# cube top leans less than cell_read.MAX_PARALLAX over its base.
CAM = look_at(np.array([0.15, 0.52, 0.70]), np.array([0.0, 0.32, TABLE]))


# As in the lab: cell 0 to cell 2 along pendant +x and
# cell 6 to cell 0 toward the robot, so board +y points at the base and the
# staging squares (board +x) are in reach. In base_link that is a half turn.
BOARD_YAW = 180.0


def board_pose(cx: float, cy: float, yaw_deg: float) -> np.ndarray:
    """Board pose in base_link."""
    a = math.radians(yaw_deg)
    t = np.eye(4)
    t[:3, :3] = [
        [math.cos(a), -math.sin(a), 0],
        [math.sin(a), math.cos(a), 0],
        [0, 0, 1],
    ]
    t[:3, 3] = (cx, cy, TABLE)
    return t


def project(points: np.ndarray, cam: np.ndarray = CAM) -> np.ndarray:
    """base_link points (N, 3) -> pixels (N, 2) and depth (N,)."""
    inv = np.linalg.inv(cam)
    pc = (inv[:3, :3] @ points.T).T + inv[:3, 3]
    px = (K @ pc.T).T
    return np.column_stack([px[:, 0] / px[:, 2], px[:, 1] / px[:, 2], pc[:, 2]])


def _texture() -> np.ndarray:
    """The board plane seen from above: black mat, grid sheet, marker cards."""
    w, h = round(2 * TEX_HALF[0] * TEX), round(2 * TEX_HALF[1] * TEX)
    img = np.full((h, w), 75, np.uint8)  # the cutting mat, dark grey
    rng = np.random.default_rng(1)
    img = np.clip(img + rng.normal(0, 3, img.shape), 0, 255).astype(np.uint8)

    def px(x: float, y: float) -> tuple[int, int]:
        return round((x + TEX_HALF[0]) * TEX), round((TEX_HALF[1] - y) * TEX)

    x0, y0, x1, y1 = SHEET
    cv2.rectangle(img, px(x0, y1), px(x1, y0), 232, -1)
    for sx, sy in board_frame.STAGING:
        h = SQUARE / 2
        cv2.rectangle(img, px(sx - h, sy + h), px(sx + h, sy - h), 25, 2)
    p = board_frame.PITCH
    for k in (-1.5, -0.5, 0.5, 1.5):
        cv2.line(img, px(k * p, 1.5 * p), px(k * p, -1.5 * p), 25, 4)
        cv2.line(img, px(-1.5 * p, k * p), px(1.5 * p, k * p), 25, 4)
    for i in range(9):
        cx, cy, _ = board_frame.cell_in_board(i)
        a, b = px(cx - 0.006, cy), px(cx + 0.006, cy)
        cv2.line(img, a, b, 25, 2)
        a, b = px(cx, cy - 0.006), px(cx, cy + 0.006)
        cv2.line(img, a, b, 25, 2)
    aruco = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)
    h_ = SPACING / 2
    marker = board_find.board_profile().marker_size  # the sheet in use (HRI_BOARD)
    for mid, (mx, my) in enumerate(((-h_, h_), (h_, h_), (h_, -h_), (-h_, -h_))):
        side = round(marker * TEX)
        tag = cv2.aruco.generateImageMarker(aruco, mid, side)
        margin = round(0.01 * TEX)
        card = cv2.copyMakeBorder(
            tag, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255
        )
        x0, y0 = px(mx - marker / 2 - 0.01, my + marker / 2 + 0.01)
        img[y0 : y0 + card.shape[0], x0 : x0 + card.shape[1]] = card
    return cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)


def on_sheet(x: float, y: float) -> bool:
    """Whether a board-frame point is on the A3 sheet."""
    x0, y0, x1, y1 = SHEET
    return bool(x0 < x < x1 and y0 < y < y1)


@dataclass
class Cube:
    pos: np.ndarray  # base_link, centre of the bottom face
    mark: str
    yaw: float = 0.0
    on_board: bool = False  # on the sheet: slides with the board
    held: bool = False


@dataclass
class World:
    board: np.ndarray = field(default_factory=lambda: board_pose(0.0, 0.32, BOARD_YAW))
    cubes: list[Cube] = field(default_factory=list)
    hand: tuple[float, float] | None = None  # board xy of a hand 8 cm above
    q: tuple[float, ...] = ur3e.HOME_DEG
    tool_length: float = ur3e.GRIPPER_LENGTH
    seed: int = 0
    _tex: np.ndarray = field(default_factory=_texture)

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    # ----------------------------------------------------------- the model

    def on_board(self, x: float, y: float, z: float = 0.0) -> np.ndarray:
        return (self.board @ np.array([x, y, z, 1.0]))[:3]

    def stage(self, n: int, mark: str = "O") -> None:
        """Put n cubes on the printed staging squares, a few mm off, as a
        person would. They sit on the sheet, so they slide with it."""
        for sx, sy in board_frame.STAGING[:n]:
            jitter = self.rng.uniform(-0.004, 0.004, 2)
            yaw = self._board_yaw() + float(self.rng.uniform(-0.1, 0.1))
            self.cubes.append(
                Cube(
                    self.on_board(sx + jitter[0], sy + jitter[1]),
                    mark,
                    yaw,
                    on_board=True,
                )
            )

    def put(self, cell: int, mark: str) -> None:
        cx, cy, _ = board_frame.cell_in_board(cell)
        jitter = self.rng.uniform(-0.004, 0.004, 2)
        p = self.on_board(cx + jitter[0], cy + jitter[1])
        yaw = self._board_yaw() + float(self.rng.uniform(-0.1, 0.1))
        self.cubes.append(Cube(p, mark, yaw, on_board=True))

    def fix_robot_token(self, cell: int, mark: str) -> bool:
        """What a person does when asked to put the robot's token on `cell`:
        move the robot's cube nearest to it (off any cell) there, or put one."""
        cx, cy, _ = board_frame.cell_in_board(cell)
        target = self.on_board(cx, cy)
        inv = np.linalg.inv(self.board)

        def off_cell(k: Cube) -> bool:
            x, y, _ = (inv @ np.append(k.pos, 1.0))[:3]
            return all(
                np.hypot(x - c[0], y - c[1]) > 0.015
                for c in (board_frame.cell_in_board(i) for i in range(9))
            )

        loose = [
            k
            for k in self.cubes
            if k.mark == mark and k.on_board and not k.held and off_cell(k)
        ]
        if loose:
            k = min(loose, key=lambda k: float(np.hypot(*(k.pos[:2] - target[:2]))))
            k.pos = np.array([target[0], target[1], TABLE])
            return True
        self.put(cell, mark)
        return True

    def take(self, cell: int) -> None:
        cx, cy, _ = board_frame.cell_in_board(cell)
        c = self.on_board(cx, cy)
        self.cubes = [
            k for k in self.cubes if k.held or np.hypot(*(k.pos[:2] - c[:2])) > 0.03
        ]

    def shift_board(self, dx: float, dy: float, dyaw_deg: float) -> None:
        """Slide the board (in its own frame); cubes on it go along."""
        delta = board_pose(dx, dy, dyaw_deg)
        delta[2, 3] = 0.0
        new = self.board @ delta
        move = new @ np.linalg.inv(self.board)
        for k in self.cubes:
            if k.on_board and not k.held:
                k.pos = (move @ np.append(k.pos, 1.0))[:3]
                k.yaw += math.radians(dyaw_deg)
        self.board = new

    def tip(self) -> np.ndarray:
        f, z = ur3e.flange(self.q), ur3e.tool_z(self.q)
        p = [f[i] + self.tool_length * z[i] for i in range(3)]
        bx, by = pendant_to_base_link(p[0], p[1])
        return np.array([bx, by, p[2]])

    def grip(self, close: bool) -> bool:
        """The fake gripper moved: True when it now holds a cube."""
        t = self.tip()
        if close:
            for k in self.cubes:
                if k.held:
                    return True
                d = np.hypot(*(k.pos[:2] - t[:2]))
                if d < 0.012 and k.pos[2] - 0.005 < t[2] < k.pos[2] + board_frame.CUBE:
                    k.held = True
                    return True
            return False
        for k in self.cubes:
            if k.held:
                k.held = False
                k.pos = np.array([t[0], t[1], TABLE])
                k.yaw = self._board_yaw()
                local = np.linalg.inv(self.board) @ np.append(k.pos, 1.0)
                k.on_board = on_sheet(local[0], local[1])
        return False

    def follow(self, q: tuple[float, ...]) -> None:
        self.q = q
        t = self.tip()
        for k in self.cubes:
            if k.held:
                k.pos = np.array([t[0], t[1], t[2] - 0.02])

    # ------------------------------------------------------------ cameras

    def micro(self) -> np.ndarray:
        """A D435 frame of the table."""
        h = self._board_homography()
        img = cv2.warpPerspective(self._tex, h, SIZE, borderValue=(75, 75, 75))
        for k in sorted(self.cubes, key=lambda c: -project(c.pos[None])[0, 2]):
            self._cube(img, k)
        self._arm(img)
        if self.hand is not None:
            c = self.on_board(self.hand[0], self.hand[1], 0.08)
            centre = project(c[None])[0]
            r = K[0, 0] * 0.05 / centre[2]
            cv2.ellipse(
                img,
                (round(centre[0]), round(centre[1])),
                (round(r * 1.4), round(r)),
                20,
                0,
                360,
                (120, 150, 205),
                -1,
            )
        noise = self.rng.normal(0, 2, img.shape)
        return np.clip(img + noise, 0, 255).astype(np.uint8)

    def _board_homography(self) -> np.ndarray:
        corners = [
            (-TEX_HALF[0], TEX_HALF[1]),
            (TEX_HALF[0], TEX_HALF[1]),
            (TEX_HALF[0], -TEX_HALF[1]),
            (-TEX_HALF[0], -TEX_HALF[1]),
        ]
        pts = np.array([self.on_board(x, y) for x, y in corners])
        dst = project(pts)[:, :2].astype(np.float32)
        w, hgt = self._tex.shape[1] - 1, self._tex.shape[0] - 1
        src = np.array([[0, 0], [w, 0], [w, hgt], [0, hgt]], np.float32)
        return cv2.getPerspectiveTransform(src, dst)

    def _cube(self, img: np.ndarray, k: Cube) -> None:
        s = board_frame.CUBE / 2
        c, sn = math.cos(k.yaw), math.sin(k.yaw)
        corners = []
        for dz in (0.0, board_frame.CUBE):
            for ex, ey in ((-s, -s), (s, -s), (s, s), (-s, s)):
                corners.append(
                    k.pos + np.array([c * ex - sn * ey, sn * ex + c * ey, dz])
                )
        px = project(np.array(corners))
        bottom, top = px[:4], px[4:]
        cam = CAM[:3, 3]
        faces = []
        for i in range(4):
            j = (i + 1) % 4
            quad = np.array([bottom[i, :2], bottom[j, :2], top[j, :2], top[i, :2]])
            mid = (corners[i] + corners[j] + corners[4 + i] + corners[4 + j]) / 4
            faces.append((np.linalg.norm(mid - cam), quad, 25 + 5 * i))
        for _, quad, shade in sorted(faces, key=lambda f: -f[0]):
            cv2.fillConvexPoly(img, quad.astype(np.int32), (shade, shade, shade))
        cv2.fillConvexPoly(img, top[:, :2].astype(np.int32), (45, 45, 45))
        # The embossed mark, lighter than the top face.
        tex = np.full((64, 64), 45, np.uint8)
        if k.mark == "X":
            cv2.line(tex, (14, 14), (50, 50), 150, 7)
            cv2.line(tex, (50, 14), (14, 50), 150, 7)
        else:
            cv2.circle(tex, (32, 32), 18, 150, 7)
        hm = cv2.getPerspectiveTransform(
            np.array([[0, 0], [63, 0], [63, 63], [0, 63]], np.float32),
            top[[0, 1, 2, 3], :2].astype(np.float32),
        )
        warped = cv2.warpPerspective(tex, hm, SIZE, borderValue=0)
        mask = warped > 100
        img[mask] = np.stack([warped[mask]] * 3, axis=1)

    def _board_yaw(self) -> float:
        return math.atan2(self.board[1, 0], self.board[0, 0])

    def _arm(self, img: np.ndarray) -> None:
        segs = occlusion.skeleton(self.q, self.tool_length)
        for n, (a, b, r) in enumerate(segs):
            pa = project(np.array([[*pendant_to_base_link(a[0], a[1]), a[2]]]))[0]
            pb = project(np.array([[*pendant_to_base_link(b[0], b[1]), b[2]]]))[0]
            if pa[2] <= 0 or pb[2] <= 0:
                continue
            width = max(2, round(K[0, 0] * r * 1.2 / max(pa[2], pb[2])))
            if n < len(segs) - 1:
                cv2.line(
                    img,
                    (round(pa[0]), round(pa[1])),
                    (round(pb[0]), round(pb[1])),
                    (150, 155, 160),
                    width,
                )
                continue
            # The gripper body as a flat-ended band (no round cap below it),
            # then the closed fingers, so the lowest point is the fingertips.
            ax = np.subtract(b, a) / np.linalg.norm(np.subtract(b, a))
            end = np.asarray(b) - FINGER_LEN * ax
            pe = project(np.array([[*pendant_to_base_link(end[0], end[1]), end[2]]]))[0]
            d = pe[:2] - pa[:2]
            nrm = np.array([-d[1], d[0]]) / max(1e-9, float(np.linalg.norm(d)))
            quad = np.array(
                [
                    pa[:2] + nrm * width / 2,
                    pe[:2] + nrm * width / 2,
                    pe[:2] - nrm * width / 2,
                    pa[:2] - nrm * width / 2,
                ]
            )
            cv2.fillConvexPoly(img, np.round(quad).astype(np.int32), (150, 155, 160))
            self._fingers(img, np.asarray(b, float), ax)

    def _fingers(self, img: np.ndarray, tip: np.ndarray, ax: np.ndarray) -> None:
        """Closed fingers: a dark cylinder FINGER_R wide up the tool axis from
        the tip (pendant frame in, drawn in base_link)."""
        e1 = np.cross(ax, [1.0, 0.0, 0.0] if abs(ax[0]) < 0.9 else [0.0, 1.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(ax, e1)
        pts = []
        for h in (0.0, FINGER_LEN):
            for a in np.linspace(0, 2 * math.pi, 32, endpoint=False):
                p = tip - h * ax + FINGER_R * (math.cos(a) * e1 + math.sin(a) * e2)
                pts.append([*pendant_to_base_link(p[0], p[1]), p[2]])
        px = project(np.array(pts))
        if (px[:, 2] <= 0).any():
            return
        hull = cv2.convexHull(px[:, :2].astype(np.float32))
        sub = np.round(hull * 16).astype(np.int32)  # 4 fractional bits
        cv2.fillConvexPoly(img, sub, (40, 40, 40), cv2.LINE_8, 4)


# ---------------------------------------------------------------- macro


MACRO_SIZE = (640, 360)
MACRO_FX = 500.0


@dataclass
class Social:
    """The social camera's view: a face at `person_m`."""

    person_m: float | None = 0.9
    silent: bool = False  # unplugged or frozen: no frames at all
    seed: int = 0

    def __post_init__(self) -> None:
        self.rng = np.random.default_rng(self.seed)

    def frame(self) -> np.ndarray | None:
        if self.silent:
            return None
        img = np.full((MACRO_SIZE[1], MACRO_SIZE[0], 3), 70, np.uint8)
        if self.person_m is not None:
            w = MACRO_FX * 0.15 / self.person_m
            cv2.rectangle(
                img,
                (round(320 - w / 2), 40),
                (round(320 + w / 2), round(40 + 1.2 * w)),
                (255, 255, 255),
                -1,
            )
        noise = self.rng.normal(0, 2, img.shape)
        return np.clip(img + noise, 0, 255).astype(np.uint8)


def bright_faces(frame: np.ndarray) -> list[float]:
    """The stand-in for YuNet here: widths of the saturated white blobs."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    n, _, stats, _ = cv2.connectedComponentsWithStats((g > 245).astype(np.uint8))
    return [
        float(stats[i, cv2.CC_STAT_WIDTH])
        for i in range(1, n)
        if stats[i, cv2.CC_STAT_AREA] > 50
    ]
