"""infra/tools/latency.py: a run whose halt lands where the arm is not
moving is skipped and the next one goes on (lab 2026-12-05: the third run
stopped the tool with "the arm was not moving at the halt (0.57 deg/s)")."""

from __future__ import annotations

import latency as L  # noqa: N812
import pytest

from core import stopping


def test_a_run_without_motion_at_the_halt_is_skipped_not_fatal(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    stop = stopping.Stop(speed_at_halt=10.0, reaction=0.1, standstill=0.4, distance_deg=(5.0,) * 6, max_distance_deg=5.0,
                         tcp_mm=50.0)
    calls = iter([L.Result(stop, False, 0.3, 0.2), L.SkippedRunError("not moving (0.57 deg/s)"),
                  L.Result(stop, False, 0.3, 0.2)])  # fmt: skip

    def one_run(*_: object) -> L.Result:
        r = next(calls)
        if isinstance(r, Exception):
            raise r
        return r

    monkeypatch.setattr(L, "one_run", one_run)
    monkeypatch.setattr(L.P, "halt_pending", lambda: False)
    monkeypatch.setattr(L.P, "preflight", lambda a: None)
    L.LAST.clear()
    assert L.main(["-n", "3", "--execute", "--estop-confirmed"]) == 0
    out = capsys.readouterr().out
    assert "run 2: skipped (not moving (0.57 deg/s))" in out and len(L.LAST) == 2


def test_three_skips_in_a_row_stop_the_swings_and_none_measured_fails(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    runs: list[int] = []

    def one_run(*_: object) -> L.Result:
        runs.append(1)
        raise L.SkippedRunError("not moving")

    monkeypatch.setattr(L, "one_run", one_run)
    monkeypatch.setattr(L.P, "halt_pending", lambda: False)
    monkeypatch.setattr(L.P, "preflight", lambda a: None)
    L.LAST.clear()
    assert L.main(["-n", "5", "--execute", "--estop-confirmed"]) == 1
    assert len(runs) == L.MAX_SKIPS_IN_A_ROW and "no measured run" in capsys.readouterr().out
