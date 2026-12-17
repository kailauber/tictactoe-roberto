"""infra/tools/supply_from_board.py: the staging squares the sheet in use prints."""

from __future__ import annotations

import pytest
import supply_from_board as S  # noqa: N812

LAB = {
    "table": [-0.0115, -0.3394, -0.0149],
    "cell0": [-0.1242, -0.2717, -0.0149],
    "cell2": [-0.0043, -0.2706, -0.0149],
    "cell6": [-0.1231, -0.3917, -0.0149],
}


def test_v2_writes_six_spots_and_the_casino_sheet_five(monkeypatch: pytest.MonkeyPatch) -> None:
    six = S.spots(dict(LAB))
    assert len(six) == 6
    monkeypatch.setenv("HRI_BOARD", "casino")
    five = S.spots(dict(LAB))
    assert five == six[:5]
    s = dict(LAB)
    S.store(s, five)
    assert len(s["supply"]) == 5 and s["next_supply"] == 0
