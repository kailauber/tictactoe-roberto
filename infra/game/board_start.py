"""Board start, follow, remount checks and reach margins."""
from __future__ import annotations

import json
import math
import os
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from game import _boot  # noqa: F401

# isort: split
from core import board_frame, rigid
from game.phrases import BOARD_FOLLOW_MAX_M, BOARD_FOLLOW_MAX_YAW_DEG, HRI


@dataclass(frozen=True)
class BoardAt:
    """UrArm.board_at: the moved calibration (None: refused), why not, and
    the target that left the arm's reach ("" when something else refused)."""

    s: dict | None
    why: str
    target: str = ""


# the followed board, on disk (C1)
#
# A followed nudge moves the arm's targets in memory only; lab.json is never
# written. So that a restart cannot take a nudged board for the lab.json
# place, the camera's pose of the board at lab.json ("lab_pose") and the last
# followed pose ("last_pose") are kept in ~/.hri/board_follow.json (env
# HRI_BOARD_FOLLOW), written atomically at start-up and on every follow.
# At start-up (board_start) the board must be back on its lab.json place, or
# (following on) where it was last followed, within BOARD_SAME_M and
# BOARD_SAME_DEG; anything else refuses to start (--board-at-lab trusts it).
# The file names the sheet it was written with (HRI_BOARD, board_find's
# board_profile; a file without one is the v2 sheet): another sheet refuses
# to start until --board-at-lab, since its poses are another sheet's.
BOARD_SAME_M = 0.002  # in the board plane
BOARD_SAME_DEG = 0.3  # turn about the board normal
BOARD_SAME_TILT_DEG = 2.0
BOARD_SAME_DZ_M = 0.005


def _profile() -> Any:
    """board_find.profile_or_exit(): a bad HRI_BOARD is one line and exit 2.
    None without OpenCV (--sim runs without it and reads no board)."""
    try:
        from hri_tictactoe import board_find
    except ImportError:
        return None
    return board_find.profile_or_exit()


def check_staging_squares(n: int) -> int:
    """--staging-squares `n`, refused past the squares the sheet prints."""
    p = _profile()
    if p is not None and n > p.spots:
        raise SystemExit(f"--staging-squares {n}: the {p.name} sheet has {p.spots} staging spots")
    return n


def board_sheet_line() -> str:
    """The sheet the board camera expects, for the terminal at start-up."""
    p = _profile()
    return f"board: {p.name} sheet, markers {p.marker_size * 1000:g} mm (HRI_BOARD)"


def board_follow_path() -> Path:
    """Where the followed board is kept: HRI_BOARD_FOLLOW, else ~/.hri/board_follow.json."""
    return Path(os.environ.get("HRI_BOARD_FOLLOW") or HRI / "board_follow.json")


def board_touch(s: Any) -> list[list[float]] | None:
    """The X/Y of lab.json's cell0/2/6 touch-offs, which the followed offset
    is applied to (None without them): the fingerprint a saved offset needs."""
    try:
        return [[round(float(v), 6) for v in s[k][:2]] for k in ("cell0", "cell2", "cell6")]
    except (KeyError, TypeError, ValueError):
        return None


def _matrix(pose: Any) -> list[list[float]]:
    return [[float(v) for v in row] for row in pose]


def _dz(a: Any, b: Any) -> float:
    return float(rigid.mul(rigid.inv(a), b)[2][3])


def _shift_text(sh: board_frame.Shift) -> str:
    return f"{sh.distance * 1000:.1f} mm, {math.degrees(sh.dyaw):+.2f} deg"


def save_board_follow(
    path: Path, lab_pose: Any, last_pose: Any, board: str | None = None, touch: Any = None
) -> None:
    """Write the board's camera pose at its lab.json place and the last
    followed one (t_cam_board, 4x4) and the sheet (`board`, default the
    HRI_BOARD profile's name) and the touch-offs the offset applies to
    (`board_touch`), atomically (a temporary file, then
    os.replace): a crash leaves the old file or the new one, never half."""
    lab, last = _matrix(lab_pose), _matrix(last_pose)
    sh = board_frame.shift(lab, last)
    body = {
        "version": 1,
        "board": board or _profile().name,
        "about": "roberto_runner.py: the board camera's pose of the board at its lab.json place "
        "and where it was last followed (t_cam_board, m). Not lab.json.",
        "lab_pose": lab,
        "last_pose": last,
        "touch": touch,
        "total": {
            "mm": round(sh.distance * 1000, 2),
            "dx_mm": round(sh.dx * 1000, 2),
            "dy_mm": round(sh.dy * 1000, 2),
            "deg": round(math.degrees(sh.dyaw), 3),
        },
        "saved": time.strftime("%Y-%m-%dT%H:%M:%S"),
    }
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with tmp.open("w") as f:
        json.dump(body, f, indent=2)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def load_board_follow(path: Path) -> dict | None:
    """The saved followed board, None without a file; a broken one refuses."""
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text())
        for k in ("lab_pose", "last_pose"):
            m = d[k]
            if len(m) != 4 or any(len(r) != 4 for r in m):
                raise ValueError(f"{k} is not 4x4")
            d[k] = _matrix(m)
    except (OSError, ValueError, KeyError, TypeError) as e:
        raise SystemExit(
            f"{path}: unreadable ({e}). Put the board back on the tape and start with --board-at-lab."
        ) from e
    return d


@dataclass(frozen=True)
class BoardStart:
    """Where the camera starts reading the board (board_start)."""

    t_lab: list  # the camera's pose of the board at its lab.json place
    t_now: list  # the pose the camera reads from
    total: board_frame.Shift  # the arm's offset from lab.json (board frame)
    note: str  # what was decided, for the terminal
    save_after_restore: bool = False  # --board-where-seen: written once the arm took the offset


def _same(a: Any, b: Any) -> bool:
    sh = board_frame.shift(a, b)
    yaw = rigid.yaw_error_deg(sh.dyaw)
    return (
        sh.distance <= BOARD_SAME_M
        and yaw <= BOARD_SAME_DEG
        and math.degrees(sh.tilt) <= BOARD_SAME_TILT_DEG
        and abs(_dz(a, b)) <= BOARD_SAME_DZ_M
    )


def board_at_lab_why(measured: Any, path: Path) -> str:
    """Why --board-at-lab must not re-baseline here ("" when it may): it
    takes wherever the sheet lies as the arm's place, and only place.py check
    can say the sheet is under the arm. Allowed without --board-checked only
    on the first start (no board_follow.json) or with the board on its saved
    place. Lab 2026-12-09: repeated --board-at-lab starts on a slid sheet left
    the arm 57 mm off the squares; after packing up, the camera and the sheet
    are both re-set, so a moved camera is no proof either."""
    try:
        saved = load_board_follow(path)
    except SystemExit:
        return ""  # unreadable: --board-at-lab is the documented way out
    if saved is None:
        return ""  # first start: nothing to compare with
    now = _matrix(measured)
    same_sheet = str(saved.get("board") or "v2") == _profile().name
    if same_sheet and _same(saved["lab_pose"], now):
        return ""
    if not same_sheet:
        where = "a new sheet"
    elif camera_moved(saved["lab_pose"], now):
        where = "the camera was moved or re-mounted"
    else:
        sh = board_frame.shift(saved["lab_pose"], now)
        where = f"the sheet slid {_shift_text(sh)} with the camera unmoved"
    return (
        f"--board-at-lab: {where}, so nothing shows the sheet is under the arm: {REMOUNT_STEPS}"
    )


def camera_view_change(lab_pose: Any, now: Any) -> tuple[float, float]:
    """(tilt in deg, height in m) of the board now against the saved lab place."""
    lab, m = _matrix(lab_pose), _matrix(now)
    return math.degrees(board_frame.shift(lab, m).tilt), _dz(lab, m)


def camera_moved(lab_pose: Any, now: Any) -> bool:
    """The camera's view of the table changed (tilt or height against the
    saved lab place past BOARD_SAME_*): re-mounted or bumped. A sheet that
    only slid keeps both."""
    tilt, dz = camera_view_change(lab_pose, now)
    return tilt > BOARD_SAME_TILT_DEG or abs(dz) > BOARD_SAME_DZ_M


def remount_why(measured: Any, path: Path, at_lab: bool, checked: bool) -> str:
    """The re-mount refusal, before anything else at start-up ("" none): main()
    asks this before the staging squares' board_ref.png check, so after
    packing up the first message says what to do (README.md#lab-setup)."""
    if at_lab:
        return "" if checked else board_at_lab_why(measured, path)
    try:
        saved = load_board_follow(path)
    except SystemExit:
        return ""  # board_start says it
    if saved is None or str(saved.get("board") or "v2") != _profile().name:
        return ""
    lab, now = saved["lab_pose"], _matrix(measured)
    if _same(lab, now) or _same(saved["last_pose"], now):
        return ""  # the order of board_start: on its place, or a restored offset
    return camera_moved_why(lab, now)


def camera_moved_why(lab: Any, now: Any) -> str:
    """The re-mount refusal for a moved camera ("" when it did not move)."""
    tilt, dz = camera_view_change(lab, now)
    if tilt <= BOARD_SAME_TILT_DEG and abs(dz) <= BOARD_SAME_DZ_M:
        return ""
    return (
        f"the camera was moved or re-mounted since the last run (tilt {tilt:.1f} deg, height "
        f"{dz * 1000:+.1f} mm against the saved place), so the camera cannot say where the arm's place "
        f"is: {REMOUNT_STEPS}"
    )


# What every re-mount refusal tells the operator (README.md#lab-setup).
REMOUNT_STEPS = (
    "set the sheet under the arm with place.py check 0, check s1 and check s5 (slide it under the waiting "
    "fingertips), retake board_ref.png (vision.py board-ref, board and squares empty), then start once with "
    "--board-at-lab --board-checked (README.md#lab-setup)"
)


def board_start(
    measured: Any, path: Path, follow: bool, at_lab: bool, where_seen: bool = False, touch: Any = None,
    checked: bool = False,
) -> BoardStart:
    """Decide from the start-up pose (`measured`, the average of settled
    frames) and the saved followed board where the board is:

    - `at_lab` (--board-at-lab) or no file: the board is at its lab.json
      place (the old assumption); the file is written;
    - back on its lab.json place: no offset (the file says so again);
    - following on and where it was last followed: that offset is restored;
      with --no-follow-board this refuses to start;
    - anywhere else: refuses to start, never a guess;
    - a file written with another sheet (HRI_BOARD): refuses to start;
- a file whose `touch` differs from the current cell0/2/6 (re-taught since),
  or has none with an offset to restore: that offset is refused;
- `at_lab` on a sheet that only slid (board_at_lab_why) refuses, unless
  `checked` (--board-checked: place.py check put it under the arm)."""
    if where_seen and not follow:
        raise SystemExit("--board-where-seen needs board following (not --no-follow-board)")
    if at_lab and not checked and (why := board_at_lab_why(measured, path)):
        raise SystemExit(why)
    now = _matrix(measured)
    zero = board_frame.Shift(0.0, 0.0, 0.0, 0.0)
    sheet = _profile().name
    saved = None if at_lab else load_board_follow(path)
    if saved is not None and (was := str(saved.get("board") or "v2")) != sheet:
        raise SystemExit(
            f"the board sheet changed ({was} -> {sheet}): {REMOUNT_STEPS}"
        )
    if saved is None:
        save_board_follow(path, now, now, touch=touch)
        why = "--board-at-lab" if at_lab else f"no {path.name} yet"
        return BoardStart(now, now, zero, f"board: {why}: the board is taken as at its lab.json place")
    lab, last = saved["lab_pose"], saved["last_pose"]
    was_touch = saved.get("touch")
    retaught = touch is not None and was_touch is not None and was_touch != touch
    unknown = touch is not None and was_touch is None

    def stale() -> SystemExit:
        return SystemExit(
            "the saved board offset was made for other touch-offs (cell0/2/6 were "
            f"{'re-taught' if retaught else 'saved without them'} since): put the board on the tape "
            "and re-baseline with --board-at-lab (a board moved off the new place: --board-where-seen)"
        )

    if _same(lab, now):
        save_board_follow(path, lab, lab, touch=touch)
        return BoardStart(lab, lab, zero, "board: back on its lab.json place, no offset")
    from_lab = board_frame.shift(lab, now)
    if _same(last, now):
        total = board_frame.shift(lab, last)
        if retaught or (unknown and (total.distance or total.dyaw)):
            raise stale()
        if not follow:
            raise SystemExit(
                f"the board is {from_lab.distance * 1000:.0f} mm from its lab.json place; put it back on the tape"
            )
        return BoardStart(
            lab, last, total,
            f"board offset restored: {_shift_text(total)} from the lab.json place "
            "(the board is where it was last followed)",
        )  # fmt: skip
    from_last = board_frame.shift(last, now)
    if where_seen:
        if retaught or (unknown and (from_lab.distance or from_lab.dyaw)):
            raise stale()
        # The operator says the board (not the camera) moved: start from where
        # the camera sees it, inside the follow caps; the arm's targets move
        # with it (restore_board_offset -> UrArm.follow_board, reach checked).
        yaw = rigid.yaw_error_deg(from_lab.dyaw)
        if from_lab.distance > BOARD_FOLLOW_MAX_M + 1e-9 or yaw > BOARD_FOLLOW_MAX_YAW_DEG + 1e-9:
            raise SystemExit(
                f"--board-where-seen: the board is {_shift_text(from_lab)} from its lab.json place "
                f"(limit {BOARD_FOLLOW_MAX_M * 1000:.0f} mm, {BOARD_FOLLOW_MAX_YAW_DEG:.0f} deg): put it closer to the tape"
            )
        # A bumped camera tilts or lifts the board's pose; a slid board does
        # not. Only a bump past these limits is told apart.
        tilt, dz = math.degrees(from_lab.tilt), _dz(lab, now)
        if tilt > BOARD_SAME_TILT_DEG or abs(dz) > BOARD_SAME_DZ_M:
            raise SystemExit(
                f"--board-where-seen: the board is tilted {tilt:.1f} deg or raised {dz * 1000:+.1f} mm against its "
                f"lab.json place (limits {BOARD_SAME_TILT_DEG:.0f} deg, {BOARD_SAME_DZ_M * 1000:.0f} mm): "
                f"the camera was moved or re-mounted: {REMOUNT_STEPS}"
            )
        # Saved by the caller only once the arm's targets took it (reach checked).
        return BoardStart(
            lab, now, from_lab,
            f"board: --board-where-seen: offset {_shift_text(from_lab)} from the lab.json place "
            f"(tilt {tilt:.1f} deg, height {dz * 1000:+.1f} mm against it)",
            save_after_restore=True,
        )  # fmt: skip
    if why := camera_moved_why(lab, now):
        raise SystemExit(why)
    raise SystemExit(
        f"the board is {from_lab.distance * 1000:.0f} mm from its lab.json place "
        f"({math.degrees(from_lab.dyaw):+.1f} deg) and {from_last.distance * 1000:.0f} mm from where it "
        f"was last followed ({math.degrees(from_last.dyaw):+.1f} deg), with no tilt or height change: the sheet slid "
        "(or the camera slid sideways); put the board back on the tape (plain start), or start with "
        f"--board-where-seen if the board moved and should stay (up to {BOARD_FOLLOW_MAX_M * 1000:.0f} mm, the "
        f"arm's targets move with it); if the camera moved: {REMOUNT_STEPS}"
    )


REF_RETAKE_M = 0.05  # board_ref.png farther than this from the board now: retake it, never carried


def staging_reference(
    baseline: Any, k: Any, dist: Any, t_now: Any, pose_of: Callable[..., Any], carry: Callable[..., Any]
) -> tuple[Any, str]:
    """board_ref.png (`baseline`) for the staging squares at the board's
    pose `t_now`: as it is when it was taken there, else carried to it
    (`carry`, vision_state.carry_reference); with what was done, for the
    terminal. `pose_of`: vision_state.reference_pose."""
    t_ref = pose_of(baseline, k, dist)
    if t_ref is None:  # its place unknown: never compared with it as it is
        raise SystemExit(
            "board_ref.png: the board cards are not found in it, so the staging squares cannot be compared "
            "with it: retake it (vision.py board-ref, board and squares empty, all four cards in view)"
        )
    if _same(t_ref, t_now):
        return baseline, "board: board_ref.png was taken at the board's place now"
    sh = board_frame.shift(t_ref, t_now)
    if sh.distance > REF_RETAKE_M:
        raise SystemExit(
            f"board_ref.png was taken {_shift_text(sh)} from the board's place now (limit "
            f"{REF_RETAKE_M * 1000:.0f} mm): retake it (vision.py board-ref, board and squares empty)"
        )
    note = f"board: board_ref.png was taken {_shift_text(sh)} from the board's place now: carried to it (staging squares)"
    if math.degrees(sh.tilt) > BOARD_SAME_TILT_DEG:
        note += "; the camera moved: retake it soon (vision.py board-ref, board and squares empty)"
    return carry(baseline, k, dist, t_ref, t_now), note


def restore_board_offset(arm: Any, bs: BoardStart) -> str:
    """The arm's targets moved by a restored offset (UrArm.follow_board): ""
    when done or nothing to move, else why not."""
    if bs.total.distance == 0.0 and bs.total.dyaw == 0.0:
        return ""
    follow = getattr(arm, "follow_board", None)
    return "" if follow is None else str(follow(bs.total))


@dataclass(frozen=True)
class ReachMargin:
    deg: int  # direction in the board frame: 0 = cell 0 -> cell 2, 90 = cell 6 -> cell 0
    metres: float  # the largest shift that way with every target in reach (to 1 mm)
    why: str  # what stops it 1 mm further ("" when the 100 mm cap does)
    target: str  # the target out of reach then ("" when the cap or a shape check stops it)
    pendant: tuple[float, float]  # the direction in the robot (pendant) frame
    radial: float  # +1 straight away from the base, -1 straight toward it


REACH_SAMPLE_M = 0.020  # reach_margins' straight-line samples (a 0.18 m chord dip is ~0.1 m long)


def reach_margins(arm: Any, step_deg: int = 45) -> list[ReachMargin]:
    """How far the board may slide from its lab.json place in each direction
    (no turn) before a cell or staging square in use leaves the arm's reach:
    UrArm.board_at every REACH_SAMPLE_M up to the 100 mm cap (the reach is an
    annulus: a target can pass inside 0.18 m and come out again), then halved
    to 1 mm below the first refused sample. Desk only (inverse kinematics, no
    motion)."""
    lab = arm.t_pendant_board_lab
    cx, cy = lab[0][3], lab[1][3]
    out = []
    for deg in range(0, 360, step_deg):
        c, sn = math.cos(math.radians(deg)), math.sin(math.radians(deg))

        def at(d: float, c: float = c, sn: float = sn) -> BoardAt:
            return arm.board_at(board_frame.Shift(d * c, d * sn, 0.0, 0.0))

        px, py = lab[0][0] * c + lab[0][1] * sn, lab[1][0] * c + lab[1][1] * sn
        radial = (px * cx + py * cy) / max(math.hypot(cx, cy), 1e-9)
        lo, hi, block = 0.0, 0.0, BoardAt(None, "")
        steps = round(BOARD_FOLLOW_MAX_M / REACH_SAMPLE_M)
        for k in range(1, steps + 1):  # each sample once: a full reach check
            d = BOARD_FOLLOW_MAX_M * k / steps
            if (block := at(d)).why:
                hi = d
                break
            lo = d
        if not block.why:
            out.append(ReachMargin(deg, BOARD_FOLLOW_MAX_M, "", "", (px, py), radial))
            continue
        while hi - lo > 0.001:
            mid = (lo + hi) / 2
            if (b := at(mid)).why:
                hi, block = mid, b
            else:
                lo = mid
        out.append(ReachMargin(deg, lo, block.why, block.target, (px, py), radial))
    return out


def unprobed_squares(s: dict, n: int) -> list[int]:
    """Squares 1..n (1-based) without a probed lab.json staging_z. With one
    square nothing is required (Square 1 falls back to the table z, as before)."""
    if n <= 1:
        return []
    z = s.get("staging_z") or []
    return [i + 1 for i in range(n) if i >= len(z) or z[i] is None]
