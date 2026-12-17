"""scripts/eval_banter.py: the banter eval cases hold without a model, and the
live checks pass a good reply and catch bad ones (no Ollama needed)."""
from __future__ import annotations

import eval_banter as E  # noqa: N812
import pytest

CHAT = [c for c in E.CASES if c.route == "chat"]


@pytest.mark.parametrize("case", E.CASES, ids=lambda c: c.name)
def test_case_routes_as_expected(case: E.Case) -> None:
    assert E.check_deterministic(case) == []


@pytest.mark.parametrize("case", CHAT, ids=lambda c: c.name)
def test_live_checks_pass_the_good_reply(case: E.Case) -> None:
    assert case.good, "every chat case carries a good reply"
    line, bad, _ = E.check_live(case, case.good)
    assert bad == [] and line


@pytest.mark.parametrize("case", CHAT, ids=lambda c: c.name)
def test_live_checks_catch_board_art_a_move_claim_and_a_made_up_number(case: E.Case) -> None:
    for reply in ("I'll take the centre.", "X | O | X", "I've won 47 games against you.", ""):
        assert E.check_live(case, reply)[1], reply


def test_the_yes_and_no_cases_need_the_right_opening() -> None:
    yes = next(c for c in CHAT if c.live_opens == "yes")
    no = next(c for c in CHAT if c.live_opens == "no")
    assert E.check_live(yes, "Yes, absolutely.")[2] == ["nod"]
    assert E.check_live(yes, "I think so, I'm a UR3e.")[1]
    assert E.check_live(no, "Nope, never on purpose.")[2] == ["no"]
    assert E.check_live(no, "No problem at all.")[1]  # not a no


def test_ragequit_versus_should_i_give_up() -> None:
    names = {c.name: c for c in E.CASES}
    assert names["resign_is_his_win"].gestures == ("celebrate",)
    assert names["should_i_give_up_is_not_ragequit"].route == "chat"


def test_the_script_exits_zero_without_live() -> None:
    assert E.main([]) == 0
