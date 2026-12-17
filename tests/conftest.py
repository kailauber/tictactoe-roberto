"""The fake UR controller (infra/sim/fake_ur.py) as a fixture for the lab tools.

The scripts the tools would run on the NUC run here instead, against local
fakes of the realtime (30003), secondary (30002), dashboard (29999) and
gripper (63352) interfaces.
"""

from __future__ import annotations

import os
from pathlib import Path

import pytest

# The default sheet (v2) before anything is imported: module-scoped fixtures
# and import-time code (the camera poses fitted at import, test_cell_read's model)
# would otherwise see the shell's HRI_BOARD. Tests set it themselves.
os.environ.pop("HRI_BOARD", None)


import place as tool
from sim.fake_ur import FakeController, local_runner

from core import ur3e

__all__ = ["TABLE", "FakeController", "fake"]

TABLE = -0.016


@pytest.fixture
def fake(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> FakeController:
    ctl = FakeController()
    monkeypatch.setattr(tool, "_ssh", local_runner(ctl, tool.ROBOT))
    monkeypatch.setattr(tool, "STATE", tmp_path / "lab.json")
    monkeypatch.setattr(tool, "HALT_FLAG", str(tmp_path / "kai_halt"))
    tool.save(
        {
            "tool_length": ur3e.GRIPPER_LENGTH,
            "table": [0.0, -0.32, TABLE],
            "cell0": [-0.06, -0.26, TABLE + 0.003],
            "cell2": [0.06, -0.26, TABLE + 0.003],
            "cell6": [-0.06, -0.38, TABLE + 0.003],
            "supply": [[0.20, -0.25, TABLE]],
            "next_supply": 0,
        }
    )
    return ctl


@pytest.fixture(autouse=True)
def _v2_board_sheet(monkeypatch: pytest.MonkeyPatch) -> None:
    """Every test sees the default sheet (v2) unless it sets HRI_BOARD itself:
    a shell with HRI_BOARD=casino must not change the other tests' markers."""
    monkeypatch.delenv("HRI_BOARD", raising=False)


def pytest_configure(config: pytest.Config) -> None:
    os.environ.pop("HRI_BOARD", None)


@pytest.fixture
def no_hardware(monkeypatch: pytest.MonkeyPatch) -> None:
    """roberto_runner in sim mode: any arm, gripper or gesture call fails the test."""
    import gesture
    from game import arm as arm_bridge

    def boom(*a, **k):
        raise AssertionError("hardware call in sim mode")

    for name in ("run_move", "gripper", "ready", "robot_ok", "read_q", "halt", "halt_pending",
                 "clear_halt", "_ssh", "preflight"):  # fmt: skip
        monkeypatch.setattr(arm_bridge.P, name, boom)
    monkeypatch.setattr(gesture, "play", boom)
