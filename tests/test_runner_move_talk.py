"""infra/game/roberto_runner.py: a quip about the person's move comes before
his arm starts, never on top of his own move; the arm's start gets a line of
anticipation, not the cell (lab 2026-12-05)."""

from __future__ import annotations

from game import actions, phrases, roberto_game
from runner_fakes import Drive


def _threat_turn() -> tuple[Drive, list]:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.g.board = ["X", "", "", "", "O", "", "", "", ""]
    d.world = list(d.g.board)
    d.handle(d.g.on_vision(list(d.world), True, True, 19.0))
    d.world[1] = "X"  # two in a row: a threat quip
    acts = d.g.on_vision(list(d.world), True, True, 20.0)
    return d, acts


def test_the_placement_waits_for_the_quip_and_starts_right_after_it() -> None:
    d, acts = _threat_turn()
    ask = next(a for a in acts if isinstance(a, actions.Chat))
    assert not [a for a in acts if isinstance(a, actions.Place)]  # not before the quip
    assert not [a for a in d.g._gate(21.0) if isinstance(a, actions.Place)]
    out = d.g.on_react_reply("Two in a row? I see you!", ask, 21.5)
    said = [a.text for a in out if isinstance(a, actions.Say)]
    assert said == ["Two in a row? I see you!"] and [a for a in out if isinstance(a, actions.Place)]  # then the move


def test_a_quip_that_never_comes_holds_the_move_only_briefly() -> None:
    d, _acts = _threat_turn()
    assert [a for a in d.g._gate(20.0 + phrases.MOVE_QUIP_WAIT_S + 0.1) if isinstance(a, actions.Place)]


def test_a_quip_later_than_the_arms_start_is_dropped_and_the_start_is_anticipation() -> None:
    d, acts = _threat_turn()
    ask = next(a for a in acts if isinstance(a, actions.Chat))
    d.g._gate(20.0 + phrases.MOVE_QUIP_WAIT_S + 0.1)
    start = d.g.announce(d.g.pending or 0, 24.0)
    line = start[0].text
    assert line in phrases.ANNOUNCE_POOL["normal"] and "take the" not in line
    out = d.g.on_react_reply("Nice move!", ask, 24.5)
    assert not [a for a in out if isinstance(a, actions.Say)] and "arm already started" in out[0].text


def test_announce_lines_follow_the_style_and_never_repeat() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    for style in phrases.STYLES:
        g.style = style
        lines = [g.announce(4, float(i))[0].text for i in range(8)]
        assert all(a != b for a, b in zip(lines, lines[1:], strict=False)) and set(lines) <= set(phrases.ANNOUNCE_POOL[style])


def test_a_quip_after_a_stop_is_dropped() -> None:
    """Desk rehearsal 2026-12-05: "Stopped. Press Reset arm..." then "Go for
    the win!" from a late reaction. A stop or a fault drops the quip."""
    d, acts = _threat_turn()
    ask = next(a for a in acts if isinstance(a, actions.Chat))
    d.g.halt_line = phrases.STOP_HALT_LINE  # the runner halted a motion; its result is still on the way
    out = d.g.on_react_reply("Go for the win!", ask, 21.0)
    assert not [a for a in out if isinstance(a, actions.Say)] and "the arm was stopped" in out[0].text
    d.g.halt_line, d.g.phase = "", "fault"
    out = d.g.on_react_reply("Go for the win!", ask, 22.0)
    assert not [a for a in out if isinstance(a, actions.Say)]
