"""core/loop.py: rage at a cheating board change in the person's turn."""

from __future__ import annotations

from test_loop import E, feed, human_plays, motions, ready, robot_token_seen, said, seen

from core import emote, loop
from core.safety import Level

QUIET = loop.Style(nod=False, think=False)


def two_tokens(g: loop.GameLoop) -> list[str]:
    board = list(g.session.board)
    free = [i for i in range(9) if board[i] == E]
    board[free[0]] = board[free[1]] = g.human
    return board


def test_the_cheat_gesture_is_rage() -> None:
    assert emote.GESTURE_OF["cheat"] == loop.RAGE == "rage"
    assert emote.GESTURE_OF["draw"] == "bow"


def test_two_tokens_at_once_make_it_rage_then_say_why() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    out = feed(g, seen(two_tokens(g)), 3)
    assert motions(out) == [loop.Gesture(loop.RAGE, 1.0)]
    assert not said(out)  # the person is not asked to reach during the rage
    assert g.session.board == [E] * 9
    out = g.handle(loop.Done("gesture", True))
    assert "more than one new token" in said(out)
    assert not motions(out)


def test_the_robots_mark_put_down_makes_it_rage() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = g.robot
    out = feed(g, seen(board), 3)
    assert motions(out) == [loop.Gesture(loop.RAGE, 1.0)]
    assert "my token" in said(g.handle(loop.Done("gesture", True)))


def test_a_token_taken_away_makes_it_rage() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    human_plays(g, 4)
    robot_token_seen(g)
    board = list(g.session.board)
    board[4] = E
    out = feed(g, seen(board), 3)
    assert motions(out) == [loop.Gesture(loop.RAGE, 1.0)]
    assert "gone missing" in said(g.handle(loop.Done("gesture", True)))


def test_readings_during_the_rage_do_not_count() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    feed(g, seen(two_tokens(g)), 3)
    one = [E] * 9
    one[4] = g.human
    feed(g, seen(one), 5)  # fixed during the rage: not counted yet
    assert g.session.board == [E] * 9
    g.handle(loop.Done("gesture", True))
    feed(g, seen(one), 3)
    assert g.session.board[4] == g.human


def test_a_halted_rage_goes_home_then_says_why() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    feed(g, seen(two_tokens(g)), 3)
    out = g.handle(loop.SafetyLevel(Level.HALT, "a hand", zone="social"))
    assert any(isinstance(a, loop.Halt) for a in out)
    out = g.handle(loop.Done("gesture", False, "halted", at_home=False))
    assert "more than one" not in said(out)
    assert any(isinstance(a, loop.Retreat) for a in g.handle(loop.SafetyLevel(Level.CLEAR)))
    assert "more than one new token" in said(g.handle(loop.Done("retreat", True)))


def test_no_rage_unless_clear() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    g.handle(loop.SafetyLevel(Level.HALT, "a hand", zone="social"))
    out = feed(g, seen(two_tokens(g)), 3)
    assert "more than one new token" in said(out)  # said at once, as before
    assert all(m.name != loop.RAGE for m in g.queue if isinstance(m, loop.Gesture))
    assert all(
        a.name != loop.RAGE for a in motions(out) if isinstance(a, loop.Gesture)
    )


def test_no_rage_when_the_person_said_stop() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    g.handle(loop.Heard("stop"))
    feed(g, seen(two_tokens(g)), 3)
    assert not any(isinstance(m, loop.Gesture) and m.name == loop.RAGE for m in g.queue)


def test_no_rage_in_the_robots_turn() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    human_plays(g, 4)  # robot placed, verifying
    out = feed(g, seen(two_tokens(g)), 6)
    assert not motions(out) and not g.queue


def test_switched_off_it_shakes_instead() -> None:
    g = ready(style=loop.Style(nod=False, think=False, taunt=False, rage=False))
    g.handle(loop.NewGame())
    out = feed(g, seen(two_tokens(g)), 3)
    assert "more than one new token" in said(out)
    assert motions(out) == [loop.Gesture("shake", 1.0)]


def test_not_repeated_every_three_frames() -> None:
    g = ready(style=QUIET)
    g.handle(loop.NewGame())
    board = two_tokens(g)
    feed(g, seen(board), 3)
    g.handle(loop.Done("gesture", True))
    out = feed(g, seen(board), 9)
    assert not motions(out) and not said(out)


def test_rage_passes_the_urscript_self_check() -> None:
    assert not emote.problems(loop.RAGE)
