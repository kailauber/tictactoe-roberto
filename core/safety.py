"""Whether the arm may move now, from what the board camera reports.

The board camera (micro) watches the workspace with the arm masked out. Each
frame becomes an Observation; the Monitor turns them into one Level.

It is biased toward stopping: one intruding frame halts, a silent camera halts,
and only several clear frames in a row release a halt. None of this is a
safety-rated function. The person at the E-stop stays the guard.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Sequence
from dataclasses import dataclass, field
from enum import StrEnum
from typing import Protocol

from core.game import EMPTY

REACH_CELLS = 2
START_HAND_S = 0.6
HAND_CLEAR_FRAMES = 3
REF_HAND_CLEAR_S = 1.0
MIDMOVE_LAT_M = 0.045
MIDMOVE_BEHIND_M = 0.03
MIDMOVE_STEP_M = 0.01
# Two frames produced a false halt on the arm's shadow during clearing.
MIDMOVE_HOLD_FRAMES = 4


class CellReading(Protocol):
    @property
    def raw(self) -> str: ...

    @property
    def mark(self) -> str: ...


class Level(StrEnum):
    CLEAR = "clear"
    HALT = "halt"  # stop now, do not start


@dataclass(frozen=True)
class Observation:
    t: float  # s, monotonic
    source: str  # "micro"
    ok: bool = True  # a frame arrived and was processed
    intrusion: bool = False  # something other than the arm in the workspace


@dataclass
class _Source:
    last_ok: float | None = None
    intruding: int = 0
    clear: int = 0
    latched: bool = False


@dataclass
class Monitor:
    sources: tuple[str, ...] = ("micro",)
    max_age: float = 0.5  # s without a processed frame: halt
    halt_frames: int = 1  # intruding frames that halt
    clear_frames: int = 5  # clear frames in a row that release a halt
    _state: dict[str, _Source] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self._state = {s: _Source() for s in self.sources}

    def observe(self, obs: Observation) -> None:
        st = self._state.get(obs.source)
        if st is None:
            raise ValueError(f"unknown camera {obs.source!r}")
        if not obs.ok:
            return  # staleness handles it
        st.last_ok = obs.t
        if obs.intrusion:
            st.intruding += 1
            st.clear = 0
            if st.intruding >= self.halt_frames:
                st.latched = True
        else:
            st.intruding = 0
            st.clear += 1
            if st.clear >= self.clear_frames:
                st.latched = False

    def observe_all(self, observations: Iterable[Observation]) -> None:
        for o in observations:
            self.observe(o)

    def level(self, now: float) -> tuple[Level, str]:
        """The level and, unless CLEAR, why."""
        for name, st in self._state.items():
            if st.last_ok is None or now - st.last_ok > self.max_age:
                return Level.HALT, f"the {name} camera has gone quiet"
        for st in self._state.values():
            if st.latched:
                return Level.HALT, "something is in the board area"
        return Level.CLEAR, ""

    def speed(self, now: float) -> float:
        """Speed multiplier for the next motion: 0 means do not start."""
        lvl, _ = self.level(now)
        return {Level.CLEAR: 1.0, Level.HALT: 0.0}[lvl]


def reaching_cells(cells: Sequence[CellReading]) -> list[int]:
    """The cells whose occupancy this frame differs from their debounced mark
    (VisionFrame.cells: raw vs mark), [] when every one of them goes empty
    (cubes taken off, as when the board is cleared)."""
    off = [j for j, c in enumerate(cells) if (c.raw != EMPTY) != (c.mark != EMPTY)]
    return [] if all(cells[j].raw == EMPTY for j in off) else off


def job_path(cell_xy: Sequence[float], square_xy: Sequence[float] | None) -> list[tuple[float, float]]:
    """Sample the low part of the approach in the robot frame, including both ends."""
    bx, by = float(cell_xy[0]), float(cell_xy[1])
    if square_xy is None:
        return [(bx, by)]
    ax, ay = float(square_xy[0]), float(square_xy[1])
    n = max(1, math.ceil(math.hypot(bx - ax, by - ay) / MIDMOVE_STEP_M))
    return [(ax + (bx - ax) * i / n, ay + (by - ay) * i / n) for i in range(n + 1)]


def arm_shadow(cells_xy: Sequence[Sequence[float]], path: Sequence[Sequence[float]]) -> set[int]:
    """The cells the arm may cross or hide during a job along `path`: a cell
    within MIDMOVE_LAT_M sideways of a path point (across the base-to-board
    direction) and no farther from the base along it than that point plus
    MIDMOVE_BEHIND_M."""
    cx = sum(c[0] for c in cells_xy) / len(cells_xy)
    cy = sum(c[1] for c in cells_xy) / len(cells_xy)
    norm = math.hypot(cx, cy) or 1.0
    ux, uy = cx / norm, cy / norm  # from the base toward the board

    def depth_lat(x: float, y: float) -> tuple[float, float]:
        return x * ux + y * uy, -x * uy + y * ux

    marks = [depth_lat(p[0], p[1]) for p in path]
    out: set[int] = set()
    for j, c in enumerate(cells_xy):
        d, lat = depth_lat(c[0], c[1])
        if any(abs(lat - pl) < MIDMOVE_LAT_M and d <= pd + MIDMOVE_BEHIND_M for pd, pl in marks):
            out.add(j)
    return out
