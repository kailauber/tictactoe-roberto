"""core/loop.py: the taunt after the robot makes a threat."""

from __future__ import annotations

from test_loop import (
    E,
    feed,
    finish,
    human_plays,
    motions,
    ready,
    robot_token_seen,
    said,
    seen,
)

from core import loop
from core.safety import Level

QUIET = loop.Style(nod=False, think=False)


def gestures(actions: list[loop.Action]) -> list[str]:
    return [a.name for a in actions if isinstance(a, loop.Gesture)]


def play(g: loop.GameLoop, cells: tuple[int, ...]) -> list[list[str]]:
    """Gestures seen after each of the robot's moves is verified."""
    per_move = []
    for c in cells:
        human_plays(g, c)
        per_move.append(gestures(robot_token_seen(g)))
    return per_move


def test_a_move_that_makes_a_threat_is_taunted() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    first, second = play(g, (0, 8))
    assert g.session.board[1] == g.session.board[4] == g.robot  # 1-4-7 open
    assert g.session.board[7] == E
    assert first == []  # one token on the board is no threat
    assert second == [loop.TAUNT]


def taunting(g: loop.GameLoop) -> list[loop.Action]:
    """Play to the robot's threat; return what verifying its token gave."""
    play(g, (0,))
    human_plays(g, 8)
    return feed(g, seen(g.session.board), 3)


def test_your_turn_is_said_only_after_the_taunt() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    out = taunting(g)
    assert motions(out) == [loop.Gesture(loop.TAUNT, 1.0)]
    assert "Your turn." not in said(out)
    assert not g.queue
    assert "Your turn." in said(g.handle(loop.Done("gesture", True)))
    assert g.phase is loop.Phase.HUMAN


def test_a_token_put_down_during_the_taunt_is_not_counted() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    taunting(g)
    before = list(g.session.board)
    board = list(before)
    board[7] = g.human
    feed(g, seen(board), 5)
    assert g.session.board == before
    out = g.handle(loop.Done("gesture", True))
    assert "Your turn." in said(out)
    feed(g, seen(board), 3)  # now it counts, from fresh readings
    assert g.session.board[7] == g.human


def test_a_halted_taunt_goes_home_then_hands_over_the_turn() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    taunting(g)
    out = g.handle(loop.SafetyLevel(Level.HALT, "a hand", zone="social"))
    assert any(isinstance(a, loop.Halt) for a in out)
    out += g.handle(loop.Done("gesture", False, "halted", at_home=False))
    assert "Your turn." not in said(out)
    out = g.handle(loop.SafetyLevel(Level.CLEAR))
    assert any(isinstance(a, loop.Retreat) for a in out)
    out = g.handle(loop.Done("retreat", True))
    assert "Your turn." in said(out)
    assert not motions(out) and g.phase is loop.Phase.HUMAN


def test_a_failed_taunt_at_home_still_hands_over_the_turn() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    taunting(g)
    assert "Your turn." in said(g.handle(loop.Done("gesture", False, "refused")))


def test_only_once_a_game() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    per_move = play(g, (0, 8, 7, 2))  # the robot threatens after 8, 7 and 2
    assert [loop.TAUNT in m for m in per_move] == [False, True, False, False]
    g.handle(loop.Heard("new game"))
    assert play(g, (0, 8))[1] == [loop.TAUNT]  # a new game may taunt again


def test_no_taunt_while_halted() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    play(g, (0,))
    human_plays(g, 8)
    g.handle(loop.SafetyLevel(Level.HALT, "someone is at the table", zone="social"))
    robot_token_seen(g)
    assert not g.queue  # nothing waits to run once the halt lifts
    assert gestures(finish(g, g.handle(loop.SafetyLevel(Level.CLEAR)))) == []


def test_no_taunt_when_the_person_said_stop() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    play(g, (0,))
    human_plays(g, 8)
    g.handle(loop.Heard("stop"))
    robot_token_seen(g)
    assert not g.queue


def test_it_can_be_switched_off() -> None:
    g = ready(style=loop.Style(nod=False, think=False, taunt=False))
    g.handle(loop.NewGame())
    assert play(g, (0, 8)) == [[], []]


def test_a_winning_move_is_not_taunted() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    per_move = play(g, (0, 8, 6))  # 6 leaves 1-4-7 open: the robot wins
    assert g.phase is loop.Phase.OVER
    assert per_move[-1] == ["celebrate"]


def test_default_style_taunts_too() -> None:
    g = ready()
    g.handle(loop.NewGame())
    per_move = play(g, (0, 8))
    assert per_move[1] == [loop.TAUNT]


def test_quitting_during_the_taunt_says_no_turn() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    taunting(g)
    g.handle(loop.Heard("quit"))
    assert "Your turn." not in said(g.handle(loop.Done("gesture", True)))
