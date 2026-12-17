"""core/loop.py: the physical game, driven by events, with no hardware."""

from __future__ import annotations

import pytest

from core import loop
from core.board_frame import ShiftKind
from core.reconcile import Reading
from core.safety import Level

E = ""


def seen(
    board: list[str], occluded: bool = False, kind: str = ShiftKind.STILL
) -> loop.Seen:
    return loop.Seen(Reading(list(board), 1.0, occluded), kind, True)


def feed(g: loop.GameLoop, ev: loop.Event, n: int = 1) -> list[loop.Action]:
    out: list[loop.Action] = []
    for _ in range(n):
        out += g.handle(ev)
    return out


def said(actions: list[loop.Action]) -> str:
    return " | ".join(a.text for a in actions if isinstance(a, loop.Say))


def motions(actions: list[loop.Action]) -> list[loop.Action]:
    return [
        a
        for a in actions
        if isinstance(a, loop.Gesture | loop.Place | loop.Resume | loop.Retreat)
    ]


def ready(**kw: object) -> loop.GameLoop:
    g = loop.GameLoop(blunder_rate=0.0, seed=1, **kw)  # type: ignore[arg-type]
    g.handle(loop.SafetyLevel(Level.CLEAR, zone="away"))  # no greeting gesture
    return g


def finish(g: loop.GameLoop, out: list[loop.Action]) -> list[loop.Action]:
    """Complete every motion the loop starts, until it waits for the board."""
    acts = list(out)
    for _ in range(10):
        m = motions(acts)
        if not m:
            break
        acts = g.handle(loop.Done("x", True))
        out += acts
    return out


def human_plays(g: loop.GameLoop, cell: int) -> list[loop.Action]:
    board = list(g.session.board)
    board[cell] = g.human
    return finish(g, feed(g, seen(board), 3))


def robot_token_seen(g: loop.GameLoop) -> list[loop.Action]:
    return finish(g, feed(g, seen(g.session.board), 3))


def test_a_move_counts_after_three_agreeing_readings() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    assert not motions(feed(g, seen(board), 2))
    out = g.handle(seen(board))
    assert "got it" in said(out)
    assert [type(m).__name__ for m in motions(out)] == ["Place"]
    assert g.phase is loop.Phase.ROBOT


def test_occluded_readings_never_count() -> None:
    g = ready()
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    feed(g, seen(board, occluded=True), 10)
    assert g.session.board == [E] * 9


def test_the_robot_nods_thinks_then_places() -> None:
    g = ready()
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    out = feed(g, seen(board), 3)
    assert motions(out) == [loop.Gesture("nod", 1.0)]
    assert motions(g.handle(loop.Done("gesture", True))) == [loop.Gesture("think", 1.0)]
    m = motions(g.handle(loop.Done("gesture", True)))
    assert len(m) == 1 and isinstance(m[0], loop.Place)


def test_its_own_token_counts_only_once_seen() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    human_plays(g, 4)
    assert g.phase is loop.Phase.VERIFY
    out = feed(g, seen(g.session.board), 2)
    assert g.phase is loop.Phase.VERIFY and not said(out)
    assert "Your turn" in said(g.handle(seen(g.session.board)))
    assert g.phase is loop.Phase.HUMAN


def test_it_asks_when_its_token_does_not_appear() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    human_plays(g, 4)
    before = [E] * 9
    before[4] = "X"
    feed(g, seen(before), 3)
    out = feed(g, loop.Tick(), g.timing.verify + 2)
    assert "Could you put it there" in said(out)


def test_a_failed_placement_at_home_asks_the_person() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    feed(g, seen(board), 3)
    out = g.handle(
        loop.Done("place", False, "no cube in the staging rows", at_home=True)
    )
    assert "no cube left" in said(out)
    assert "put my token on" in said(out)
    assert g.phase is loop.Phase.VERIFY


def test_a_failed_grasp_at_home_asks_the_person() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    feed(g, seen(board), 3)
    out = g.handle(loop.Done("place", False, "the grasp found no cube", at_home=True))
    assert "Could you put it there for me" in said(out)
    assert g.phase is loop.Phase.VERIFY


def test_an_arm_that_is_not_home_after_a_failure_stops_everything() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    feed(g, seen(board), 3)
    out = g.handle(loop.Done("place", False, "timeout", at_home=False))
    assert g.phase is loop.Phase.FAULT and "pendant" in said(out)
    assert "checking" in said(g.handle(loop.NewGame()))


def test_nothing_starts_while_the_safety_level_is_halt() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.SafetyLevel(Level.HALT, "something is in my workspace"))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    out = feed(g, seen(board), 3)
    assert not motions(out)
    out = feed(g, loop.Tick(), g.timing.blocked + 2)
    assert "I am waiting: something is in my workspace" in said(out)
    out = g.handle(loop.SafetyLevel(Level.CLEAR))
    assert len(motions(out)) == 1


def start_placing(g: loop.GameLoop) -> None:
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    feed(g, seen(board), 3)
    assert isinstance(g.moving, loop.Place)


def test_an_intrusion_halts_the_placement_and_clear_resumes_it() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    start_placing(g)
    out = g.handle(loop.SafetyLevel(Level.HALT, "something is in my workspace"))
    assert loop.Halt("something is in my workspace") in out
    assert not motions(g.handle(loop.Done("place", False, "halted", at_home=False)))
    out = g.handle(loop.SafetyLevel(Level.CLEAR))
    assert motions(out) == [loop.Resume(1.0)] and "Carrying on" in said(out)


def test_a_board_moved_mid_motion_sends_the_arm_home_and_retries() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    start_placing(g)
    cell = g.target
    out = g.handle(seen(g.session.board, kind=ShiftKind.MOVED))
    assert any(isinstance(a, loop.Halt) for a in out)
    out = g.handle(loop.Done("place", False, "halted", at_home=False))
    assert motions(out) == [loop.Retreat(1.0)]
    assert not motions(g.handle(loop.Done("retreat", True)))  # not before re-anchoring
    out = g.handle(seen(g.session.board, kind=ShiftKind.MOVED))
    assert loop.Reanchor() in out and "moved the board" in said(out)
    assert motions(out) == [loop.Place(cell or 0, 1.0)]


def test_a_lost_board_blocks_motion_until_it_is_back() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    out = g.handle(seen([E] * 9, kind=ShiftKind.LOST))
    assert "cannot see the board" in said(out)
    board = [E] * 9
    board[4] = "X"
    assert not motions(feed(g, seen(board, kind=ShiftKind.LOST), 3))
    out = feed(g, seen(board), 3)
    assert "see the board again" in said(out)
    assert len(motions(out)) == 1


def test_stop_and_continue() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    start_placing(g)
    out = g.handle(loop.Heard("stop"))
    assert loop.Halt("you asked me to") in out
    g.handle(loop.Done("place", False, "halted", at_home=False))
    assert not motions(g.handle(loop.SafetyLevel(Level.CLEAR)))
    out = g.handle(loop.Heard("ok, continue"))
    assert motions(out) == [loop.Resume(1.0)]


def test_two_tokens_at_once_are_refused_with_a_shake_when_rage_is_off() -> None:
    g = ready(style=loop.Style(nod=False, think=False, rage=False))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[0] = board[4] = "X"
    out = feed(g, seen(board), 3)
    assert "more than one new token" in said(out)
    assert motions(out) == [loop.Gesture("shake", 1.0)]
    assert g.session.board == [E] * 9
    # The same complaint is not repeated every three frames.
    g.handle(loop.Done("gesture", True))
    assert not said(feed(g, seen(board), 9))


def test_the_robots_mark_put_down_by_the_person_is_refused() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "O"
    out = feed(g, seen(board), 3)
    assert motions(out) == [loop.Gesture("rage", 1.0)]
    assert "my token" in said(g.handle(loop.Done("gesture", True)))
    assert g.session.board == [E] * 9


def test_a_token_during_the_robots_turn_is_not_counted() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    human_plays(g, 4)
    board = list(g.session.board)
    board[[i for i in range(9) if board[i] == E][0]] = "O"
    extra = list(board)
    free = [i for i in range(9) if extra[i] == E]
    extra[free[0]] = "X"
    out = feed(g, seen(extra), 6)
    assert g.phase is loop.Phase.VERIFY
    assert "Your turn" not in said(out)


def test_speech_and_board_disagree_and_the_board_wins() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    g.handle(loop.Heard("top left"))
    board = [E] * 9
    board[4] = "X"
    out = feed(g, seen(board), 3)
    assert "You said top left, but your token is on the centre" in said(out)
    assert g.session.board[4] == "X"


def test_a_named_square_without_a_token_is_mentioned() -> None:
    g = ready()
    g.handle(loop.NewGame())
    g.handle(loop.Heard("centre"))
    out = feed(g, loop.Tick(), g.timing.claim + 2)
    assert "I do not see your token there yet" in said(out)


@pytest.mark.parametrize(
    ("human", "expect"),
    [
        ((0, 1, 2), "bow"),  # robot plays perfectly: it never lets this win
    ],
)
def test_game_end_gestures(human: tuple[int, ...], expect: str) -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    out: list[loop.Action] = []
    for cell in (4, 0, 8, 2, 6, 1, 3, 5, 7):
        if g.phase is loop.Phase.OVER:
            break
        if g.session.board[cell] != E:
            continue
        out = human_plays(g, cell)
        if g.phase is loop.Phase.VERIFY:
            out = robot_token_seen(g)
    assert g.phase is loop.Phase.OVER
    w = g.session.status()["winner"]
    gestures = [a.name for a in out if isinstance(a, loop.Gesture)]
    assert gestures[-1:] == (
        ["celebrate"] if w == g.robot else ["bow"] if w is None else [expect]
    )


def test_a_person_walking_up_is_greeted() -> None:
    g = loop.GameLoop()
    g.handle(loop.SafetyLevel(Level.CLEAR, zone="away"))
    out = g.handle(loop.SafetyLevel(Level.CLEAR, zone="social"))
    assert "Hello" in said(out) and motions(out) == [loop.Gesture("ready", 1.0)]


def test_a_new_game_is_refused_mid_placement() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    start_placing(g)
    assert "finish this move" in said(g.handle(loop.Heard("new game")))


def test_a_halted_think_gesture_goes_home_and_places_once() -> None:
    g = ready(style=loop.Style(nod=False, think=True))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    out = feed(g, seen(board), 3)
    assert motions(out) == [loop.Gesture("think", 1.0)]
    g.handle(loop.SafetyLevel(Level.HALT, "you are very close to me"))
    g.handle(loop.Done("gesture", False, "halted", at_home=False))
    out = g.handle(loop.SafetyLevel(Level.CLEAR))
    assert motions(out) == [loop.Retreat(1.0)]
    out = g.handle(loop.Done("retreat", True))
    assert len(motions(out)) == 1 and isinstance(motions(out)[0], loop.Place)
    assert not g.queue
    assert not motions(g.handle(loop.Done("place", True)))
    assert g.phase is loop.Phase.VERIFY


def test_a_board_moved_while_going_home_does_not_halt_the_retreat() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    start_placing(g)
    g.handle(seen(g.session.board, kind=ShiftKind.MOVED))
    g.handle(loop.Done("place", False, "halted", at_home=False))
    assert isinstance(g.moving, loop.Retreat)
    out = feed(g, seen(g.session.board, kind=ShiftKind.MOVED), 3)
    assert not any(isinstance(a, loop.Halt) for a in out)
    assert isinstance(g.moving, loop.Retreat)


def test_a_cube_already_released_is_not_placed_again() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    start_placing(g)
    g.handle(seen(g.session.board, kind=ShiftKind.MOVED))
    g.handle(loop.Done("place", False, "halted", at_home=False))
    out = g.handle(loop.Done("retreat", True, "released"))
    assert not motions(out) and not g.queue
    assert g.phase is loop.Phase.VERIFY


def test_an_outside_halt_holds_without_a_halt_of_its_own() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    start_placing(g)
    out = g.handle(loop.Hold("someone halted me from outside the game"))
    assert not any(isinstance(a, loop.Halt) for a in out)
    assert g.hold and g.halted
    assert not motions(g.handle(loop.Done("place", False, "halted", at_home=False)))
    assert not motions(g.handle(loop.SafetyLevel(Level.CLEAR)))
    assert not motions(feed(g, loop.Tick(), 10))
    assert motions(g.handle(loop.Heard("continue"))) == [loop.Resume(1.0)]


def test_a_slide_restarts_the_three_readings() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    feed(g, seen(board), 2)
    out = g.handle(seen(board, kind=ShiftKind.MOVED))
    assert loop.Reanchor() in out
    assert not motions(feed(g, seen(board), 2)) and g.session.board[4] == E
    assert motions(g.handle(seen(board))) and g.session.board[4] == "X"


def test_frames_of_a_board_in_motion_never_count() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    g.handle(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    unsteady = loop.Seen(Reading(board, 1.0, False), ShiftKind.STILL, False)
    feed(g, unsteady, 10)
    assert g.session.board[4] == E
    feed(g, seen(board), 2)
    assert g.session.board[4] == E
    g.handle(seen(board))
    assert g.session.board[4] == "X"


def test_one_jumpy_frame_does_not_halt_a_motion_but_a_held_shift_does() -> None:
    g = ready(style=loop.Style(nod=False, think=False))
    start_placing(g)
    jump = loop.Seen(Reading(g.session.board, 0.0, True), ShiftKind.MOVED, False)
    assert not any(isinstance(a, loop.Halt) for a in g.handle(jump))
    assert not g.halted
    held = loop.Seen(Reading(g.session.board, 0.0, True), ShiftKind.MOVED, True)
    assert any(isinstance(a, loop.Halt) for a in g.handle(held))
    lost = loop.Seen(Reading(g.session.board, 0.0, True), ShiftKind.LOST, False)
    g2 = ready(style=loop.Style(nod=False, think=False))
    start_placing(g2)
    assert any(isinstance(a, loop.Halt) for a in g2.handle(lost))
