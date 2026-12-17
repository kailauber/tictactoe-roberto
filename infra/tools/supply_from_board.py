#!/usr/bin/env python3
"""Store the printed staging squares as place.py's supply spots (six on the
v2 sheet, five on the casino sheet: HRI_BOARD), from the touched-off board
pose in ~/.hri/lab.json. No motion, no camera.

    infra/tools/supply_from_board.py           print them
    infra/tools/supply_from_board.py --write   store them (next_supply = 0)

Run after the touch-offs (cell0, cell2, cell6) and the table probe.
"""

from __future__ import annotations

import argparse
import math
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT), str(Path(__file__).resolve().parent), str(ROOT / "ros2_ws/src/hri_tictactoe")]

import place as P  # noqa: E402, N812
from hri_tictactoe import board_find  # noqa: E402

from core import board_frame  # noqa: E402


def use_camera(s: dict) -> None:
    """Make the camera's cells (vision.py board, through hand-eye) the board:
    the touched-off cell0/2/6 are kept as touchoff_cell0/2/6, so place.py
    falls back to camera_cells."""
    if "camera_cells" not in s:
        raise SystemExit("no camera_cells: handeye.py run, then vision.py board")
    z = s["table"][2]
    s["board"] = list(s["table"])  # place.py takes the camera cells' height from here
    for i in (0, 2, 6):
        if f"cell{i}" in s:
            s[f"touchoff_cell{i}"] = s.pop(f"cell{i}")
        s[f"cam_cell{i}"] = [s["camera_cells"][i][0], s["camera_cells"][i][1], z]


def spots(s: dict) -> list[board_frame.Vec]:
    """The sheet's squares on the table, pendant frame; prints each reach."""
    src = "cell" if all(f"cell{i}" in s for i in (0, 2, 6)) else "cam_cell"
    if not all(f"{src}{i}" in s for i in (0, 2, 6)) or "table" not in s:
        raise SystemExit(
            "touch off cell0, cell2, cell6 (or --from-camera) and probe the table first"
        )
    t = board_frame.from_touchoffs(s[f"{src}0"], s[f"{src}2"], s[f"{src}6"])
    out = board_frame.staging(t, s["table"][2])[: board_find.board_profile().spots]
    for n, p in enumerate(out, start=1):
        r = math.hypot(p[0], p[1])
        print(
            f"square {n}: pendant ({p[0] * 1000:+.1f}, {p[1] * 1000:+.1f}) mm, reach {r:.3f} m"
        )
    return out


def store(s: dict, found: list[board_frame.Vec]) -> None:
    """Set them as place.py's supply, next_supply = 0 (the caller saves)."""
    s["supply"] = [list(p) for p in found]
    s["next_supply"] = 0


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--write", action="store_true")
    ap.add_argument(
        "--from-camera",
        action="store_true",
        help="board from camera_cells (hand-eye); keeps the touch-offs aside",
    )
    a = ap.parse_args()
    s = P.load()
    if a.from_camera:
        use_camera(s)
    found = spots(s)
    if a.write:
        shutil.copy(P.STATE, P.STATE.with_suffix(".json.bak"))
        store(s, found)
        P.save(s)
        print(
            f"stored {len(found)} supply spots in {P.STATE} (backup {P.STATE.with_suffix('.json.bak')})"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
