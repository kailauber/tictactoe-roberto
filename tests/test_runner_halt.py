"""infra/tools/play.py Runner: a halt set from outside play.py holds the game.

The operator's `place.py halt` writes the halt flag while the arm moves. The
real RUN script (through the fake controller) must see the flag and stop, and
the Runner must hold: no resume, no retreat, the flag left in place, until the
person says "continue".
"""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import place as tool
import play
import pytest
from conftest import TABLE, FakeController

from core import loop, place, rigid, safety
from core.reconcile import Reading

E = ""


class SlowArm:
    """Arm stand-in: each placement is one real, slow move through place.py."""

    def __init__(self, env: place.Envelope, move: place.Move) -> None:
        self.env, self.move = env, move
        self.staging: list = []
        self.holding = False
        self.stop = threading.Event()
        self.calls: list[str] = []

    def pick_spot(self, cell: int) -> None:
        return None

    def place(self, cell: int, scale: float) -> loop.Done:
        self.calls.append("place")
        try:
            tool.run_move(self.move, self.env, scale)
        except tool.Halted:
            return loop.Done("place", False, "halted", at_home=False)
        return loop.Done("place", True)

    def resume(self, scale: float) -> loop.Done:
        self.calls.append("resume")
        return loop.Done("place", True)

    def retreat(self, scale: float) -> loop.Done:
        self.calls.append("retreat")
        return loop.Done("retreat", True)

    def gesture(self, name: str, scale: float) -> loop.Done:
        self.calls.append(f"gesture {name}")
        return loop.Done("gesture", True)


def eye() -> SimpleNamespace:
    return SimpleNamespace(
        anchor=SimpleNamespace(t_pendant_board=rigid.identity()),
        begin_motion=lambda spots, q: None,
        end_motion=lambda: None,
        reanchor=lambda: None,
        clock=time.monotonic,
        _spots=[],
    )


def wait_for_done(run: play.Runner, timeout: float = 15.0) -> loop.Done:
    t0 = time.monotonic()
    while time.monotonic() - t0 < timeout:
        if not run.events.empty():
            ev = run.events.get()
            assert isinstance(ev, loop.Done)
            return ev
        time.sleep(0.02)
    raise TimeoutError("the move never reported back")


@pytest.fixture
def placing(fake: FakeController) -> tuple[play.Runner, SlowArm, FakeController]:
    env = place.Envelope(floor_z=TABLE)
    q = place.solve((0.0, -0.32, 0.12), place.SEED, env)
    fake.q = [math.radians(v) for v in q]
    fake.dwell = 0.3  # 8 waypoints, about 2.4 s
    move = place.Move(
        "down", place.line((0.0, -0.32, 0.12), (0.0, -0.32, 0.04), q, env)
    )
    arm = SlowArm(env, move)
    said: list[str] = []
    game = loop.GameLoop(
        blunder_rate=0.0, seed=1, style=loop.Style(nod=False, think=False)
    )
    run = play.Runner(
        game, eye(), arm, safety.Monitor(), said.append, log=lambda _: None
    )  # type: ignore[arg-type]
    run.feed(loop.SafetyLevel(safety.Level.CLEAR, zone="away"))
    run.feed(loop.NewGame())
    board = [E] * 9
    board[4] = "X"
    for _ in range(3):
        run.feed(loop.Seen(Reading(board, 1.0, False)))
    assert isinstance(game.moving, loop.Place) and arm.calls == ["place"]
    run.said = said  # type: ignore[attr-defined]
    return run, arm, fake


def test_an_operator_halt_stops_the_move_and_the_runner_holds(
    placing: tuple[play.Runner, SlowArm, FakeController],
) -> None:
    run, arm, fake = placing
    flag = Path(tool.HALT_FLAG)
    # The operator, in another terminal, while the arm moves.
    threading.Timer(0.8, tool.halt).start()
    done = wait_for_done(run)

    # The NUC script read the flag file, sent stopj and reported the halt.
    assert done.why == "halted"
    assert "stopj(" in fake.programs[-1]
    assert flag.exists() and flag.read_text().split() == ["operator"]
    sent = len(fake.programs)

    run.feed(done)
    assert run.game.hold and run.game.halted
    assert run.game.moving is None

    # Everything that would otherwise let it carry on: clear safety, ticks.
    run.feed(loop.SafetyLevel(safety.Level.CLEAR, zone="away"))
    for _ in range(20):
        run.feed(loop.Tick())
    assert run.game.moving is None and arm.calls == ["place"]
    assert flag.exists()  # not lifted by the runner
    assert not any("movej" in p for p in fake.programs[sent:])  # no motion sent


def test_an_operator_halt_keeps_its_owner_and_is_named_as_such(
    placing: tuple[play.Runner, SlowArm, FakeController],
) -> None:
    run, _, fake = placing
    flag = Path(tool.HALT_FLAG)
    threading.Timer(0.8, tool.halt).start()
    done = wait_for_done(run)
    stops = sum("stopj(" in p for p in fake.programs)
    run.feed(done)
    assert flag.read_text().split() == ["operator"]
    assert run.halts == 0  # the runner commanded no halt of its own
    assert sum("stopj(" in p for p in fake.programs) == stops  # no second stopj
    said = " ".join(run.said)  # type: ignore[attr-defined]
    assert "you asked me to" not in said
    assert "someone halted me from outside the game" in said


def test_the_runners_own_clear_leaves_the_operators_flag(
    placing: tuple[play.Runner, SlowArm, FakeController],
) -> None:
    """The runner had halted itself; the operator halts on top. Starting the
    next motion clears only the runner's own flag, so the operator's stays."""
    run, arm, fake = placing
    flag = Path(tool.HALT_FLAG)
    run.execute(loop.Halt("something is in my workspace"))  # owner "play"
    assert flag.read_text().split() == ["play"]
    done = wait_for_done(run)
    assert done.why == "halted"
    tool.halt()  # the operator, on top
    run.feed(done)  # the runner's own halt: no hold, it may try to resume
    run.feed(loop.SafetyLevel(safety.Level.CLEAR, zone="away"))
    assert flag.exists() and flag.read_text().split() == ["operator"]


def test_a_runner_halt_on_top_of_the_operators_does_not_take_it_over(
    placing: tuple[play.Runner, SlowArm, FakeController],
) -> None:
    """The operator halted first; the runner halts too. Clearing the runner's
    own halt leaves the operator's in place."""
    flag = Path(tool.HALT_FLAG)
    tool.halt()  # the operator
    tool.halt(owner="play")
    assert flag.read_text().split() == ["operator", "play"]
    assert not tool.clear_halt(owner="play")
    assert flag.read_text().split() == ["operator"]


def test_only_continue_lifts_an_external_halt(
    placing: tuple[play.Runner, SlowArm, FakeController],
) -> None:
    run, arm, _ = placing
    flag = Path(tool.HALT_FLAG)
    threading.Timer(0.8, tool.halt).start()
    run.feed(wait_for_done(run))
    assert run.game.hold and flag.exists()

    run.feed(loop.Heard("continue"))
    assert not flag.exists()
    assert not run.game.hold
    assert isinstance(run.game.moving, loop.Resume)
    run.feed(wait_for_done(run))
    assert arm.calls == ["place", "resume"]


def test_a_pending_halt_stops_the_release_before_the_fingers_open(
    fake: FakeController,
) -> None:
    """The slide that hung the simulated game: halted with the arm down at the
    old cell, the next step was the release. It must not run."""
    env = place.Envelope(floor_z=TABLE)
    q = place.solve((0.0, -0.32, 0.03), place.SEED, env)
    fake.q = [math.radians(v) for v in q]
    arm = play.Arm(env, eye())  # type: ignore[arg-type]
    arm.steps = [place.Grip("release", close=False), place.Move("up", (q,))]
    tool.halt()  # the flag alone, as the NUC would hold it
    fake.gripper_pos = 255
    d = arm._run("place", 1.0)
    assert d.why == "halted" and arm.idx == 0
    assert fake.gripper_pos == 255  # the fingers never opened
    tool.clear_halt()
    arm.stop.set()  # the runner's own halt, before it reaches the NUC
    d = arm._run("place", 1.0)
    assert d.why == "halted" and arm.idx == 0 and fake.gripper_pos == 255
    arm.stop.clear()
    assert arm._run("place", 1.0).ok  # resumed: release, then up
    assert fake.gripper_pos != 255


def test_a_staged_cube_out_of_reach_is_skipped(fake: FakeController) -> None:
    """A slid board can put the first printed square beyond reach: the arm
    picks the next staged cube instead of giving up the placement."""
    env = place.Envelope(floor_z=TABLE)
    board = rigid.mul(
        [[1, 0, 0, 0.0], [0, 1, 0, -0.32], [0, 0, 1, TABLE], [0, 0, 0, 1]],
        rigid.identity(),
    )
    e = eye()
    e.anchor = SimpleNamespace(t_pendant_board=board)
    arm = play.Arm(env, e)  # type: ignore[arg-type]
    far, near = (0.40, -0.40, TABLE), (0.17, -0.25, TABLE)
    arm.staging = [far, None, near]
    with pytest.raises(place.PlanError):
        place.pick_and_place(play.HOME, far, arm.cell_xyz(4), env)
    spot, steps = arm.plan_pick(4)
    assert spot == near and steps[-1].label == "home"
    assert arm.pick_spot(4) == near
    arm.staging = [far]
    assert arm.pick_spot(4) is None


# workspace guard


class GuardEye:
    """Board camera stand-in for Runner.tick: a fixed reading and a fixed
    intrusion flag (a stray share, a hand, a shadow while the arm moves)."""

    def __init__(self, board: list[str], intrusion: bool, occluded: bool = False):
        self.board, self.intrusion, self.occluded = board, intrusion, occluded
        self.anchor = SimpleNamespace(t_pendant_board=rigid.identity())
        self._spots: list = []
        self.clock = time.monotonic

    def begin_motion(self, spots: list, q: tuple) -> None:
        pass

    def end_motion(self) -> None:
        pass

    def reanchor(self) -> None:
        pass

    def look(self, q, moving, mover, known, halted=False) -> play.Look:
        seen = loop.Seen(Reading(list(self.board), 1.0, self.occluded))
        obs = safety.Observation(self.clock(), "micro", intrusion=self.intrusion)
        return play.Look(None if moving else seen, obs, None)


class HeldArm:
    """Arm stand-in whose motions run until released: the game stays moving."""

    def __init__(self) -> None:
        self.staging: list = []
        self.holding = False
        self.stop = threading.Event()
        self.go = threading.Event()
        self.calls: list[str] = []

    def pick_spot(self, cell: int) -> None:
        return None

    def _held(self, what: str) -> loop.Done:
        self.calls.append(what)
        self.go.wait(5.0)
        return loop.Done(what.split()[0], True)

    def place(self, cell: int, scale: float) -> loop.Done:
        return self._held("place")

    def resume(self, scale: float) -> loop.Done:
        return self._held("resume")

    def retreat(self, scale: float) -> loop.Done:
        return self._held("retreat")

    def gesture(self, name: str, scale: float) -> loop.Done:
        return self._held(f"gesture {name}")


def guard_runner(
    eye: GuardEye, nod: bool, monkeypatch: pytest.MonkeyPatch
) -> tuple[play.Runner, HeldArm, list[str]]:
    halts: list[str] = []
    monkeypatch.setattr(play.P, "halt", lambda owner="operator": halts.append(owner))
    monkeypatch.setattr(play.P, "clear_halt", lambda owner=None: True)
    arm = HeldArm()
    game = loop.GameLoop(
        blunder_rate=0.0,
        seed=1,
        style=loop.Style(nod=nod, think=False, taunt=False, rage=False),
    )
    run = play.Runner(
        game, eye, arm, safety.Monitor(("micro",)), lambda _: None, log=lambda _: None
    )  # type: ignore[arg-type]
    return run, arm, halts


def x_on_centre() -> list[str]:
    board = [E] * 9
    board[4] = "X"
    return board


def wait_calls(arm: HeldArm, n: int = 1, timeout: float = 2.0) -> None:
    t0 = time.monotonic()
    while len(arm.calls) < n and time.monotonic() - t0 < timeout:
        time.sleep(0.01)


def test_guard_defaults_off_and_says_so(monkeypatch: pytest.MonkeyPatch) -> None:
    import os

    # The sim harness turns play.HRI_GUARD on when imported (test_cell_read,
    # test_sim): check the default as play.py reads it from the environment.
    assert os.environ.get("HRI_GUARD", "0") != "1"  # the tests set no HRI_GUARD
    monkeypatch.setattr(play, "HRI_GUARD", os.environ.get("HRI_GUARD", "0") == "1")
    assert not play.HRI_GUARD
    assert "keep a person at the E-stop" in play.guard_line()


def test_guard_off_drops_intrusion_but_nothing_else(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(play, "HRI_GUARD", False)
    hit = safety.Observation(1.0, "micro", intrusion=True)
    assert play.guarded(hit) == safety.Observation(1.0, "micro")
    stale = safety.Observation(1.0, "micro", ok=False)
    assert play.guarded(stale) is stale
    monkeypatch.setattr(play, "HRI_GUARD", True)
    assert play.guarded(hit) is hit
    assert "ON" in play.guard_line()


@pytest.mark.parametrize("guard", [False, True])
def test_a_stray_look_blocks_the_nod_only_with_the_guard_on(
    guard: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(play, "HRI_GUARD", guard)
    eye = GuardEye([E] * 9, intrusion=True)  # the stray share over its limit
    run, arm, halts = guard_runner(eye, nod=True, monkeypatch=monkeypatch)
    try:
        run.feed(loop.NewGame())
        eye.board = x_on_centre()
        for _ in range(15):
            run.tick()
        wait_calls(arm)
        if guard:
            assert arm.calls == [] and run.game.moving is None
            assert run.game.level is safety.Level.HALT
            assert "board area" in run.game.level_reason
        else:
            assert arm.calls == ["gesture nod"]
            assert isinstance(run.game.moving, loop.Gesture)
            assert run.game.level is safety.Level.CLEAR
        assert halts == []
    finally:
        arm.go.set()


@pytest.mark.parametrize("guard", [False, True])
def test_an_intrusion_during_a_motion_halts_only_with_the_guard_on(
    guard: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(play, "HRI_GUARD", guard)
    eye = GuardEye([E] * 9, intrusion=False)
    run, arm, halts = guard_runner(eye, nod=False, monkeypatch=monkeypatch)
    try:
        run.feed(loop.NewGame())
        eye.board = x_on_centre()
        for _ in range(5):
            run.tick()
        wait_calls(arm)
        assert arm.calls == ["place"] and isinstance(run.game.moving, loop.Place)
        eye.intrusion = True  # a shadow or a hand while the arm reaches
        for _ in range(3):
            run.tick()
        if guard:
            assert halts == ["play"] and run.halts == 1
            assert arm.stop.is_set() and run.game.halted
        else:
            assert halts == [] and run.halts == 0
            assert not arm.stop.is_set() and not run.game.halted
            assert isinstance(run.game.moving, loop.Place)
    finally:
        arm.go.set()


def test_guard_off_a_hand_over_the_cells_is_still_not_a_move(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Only the waits go: an occluded reading still never counts as a move."""
    monkeypatch.setattr(play, "HRI_GUARD", False)
    eye = GuardEye([E] * 9, intrusion=True, occluded=True)
    run, arm, _ = guard_runner(eye, nod=True, monkeypatch=monkeypatch)
    try:
        run.feed(loop.NewGame())
        eye.board = x_on_centre()  # the hand is still there
        for _ in range(15):
            run.tick()
        wait_calls(arm, timeout=0.3)
        assert arm.calls == [] and run.game.moving is None
        assert list(run.game.session.board) == [E] * 9
        eye.occluded = False  # the hand has gone; the light still differs
        for _ in range(5):
            run.tick()
        wait_calls(arm)
        assert arm.calls == ["gesture nod"]
    finally:
        arm.go.set()


@pytest.mark.parametrize("guard", [False, True])
def test_begin_motion_takes_a_baseline_only_with_the_guard_on(
    guard: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(play, "HRI_GUARD", guard)
    grabs: list[int] = []

    def grab() -> None:
        grabs.append(1)

    eye = play.MicroEye(grab, None, None, None, None, 0.2, 0.0)  # type: ignore[arg-type]
    eye.begin_motion([(0.01, 0.02)], play.HOME)
    assert eye._before is None
    assert grabs == ([1] if guard else [])  # off: no wait for a still board
    if not guard:
        assert eye._spots == [(0.01, 0.02)]


def test_the_nod_is_a_roll_then_two_bobs_under_three_seconds() -> None:
    import gesture

    from core import emote

    #: a nod the player reads as a yes (roll, down, up, down,
    # home) replaces the one-bob roll that took 0.78 s.
    assert len(emote.GESTURES["nod"].offsets) == 5
    assert gesture.duration("nod") < 3.0


def test_play_does_not_nod_after_every_human_move() -> None:
    #: the nod takes ~2.8 s now, too long for every move.
    loud = play.game_style(quiet=False, think=False)
    assert not loud.nod and not loud.think and loud.taunt and loud.rage
    assert play.game_style(quiet=False, think=True).think
    q = play.game_style(quiet=True, think=True)
    assert not (q.nod or q.think or q.taunt or q.rage)
