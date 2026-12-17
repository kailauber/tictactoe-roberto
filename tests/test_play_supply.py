"""infra/tools/play.py with few cubes: the staging supply is what the camera
last read, and only an actual read can say a square is empty.

Kai plays with two cubes (staging squares 1 and 2), so the supply runs out
mid-game and is refilled by hand.
"""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import play
import pytest
from conftest import TABLE

from core import loop, place, rigid, safety

SQ1, SQ2 = (0.17, -0.25, TABLE), (0.17, -0.31, TABLE)


def eye(look: play.Look | None = None) -> SimpleNamespace:
    board = rigid.mul(
        [[1, 0, 0, 0.0], [0, 1, 0, -0.32], [0, 0, 1, TABLE], [0, 0, 0, 1]],
        rigid.identity(),
    )
    return SimpleNamespace(
        anchor=SimpleNamespace(t_pendant_board=board),
        begin_motion=lambda spots, q: None,
        end_motion=lambda: None,
        reanchor=lambda: None,
        look=lambda *a, **k: look,
        clock=lambda: 0.0,
        _spots=[],
    )


@pytest.fixture
def arm(monkeypatch: pytest.MonkeyPatch) -> play.Arm:
    monkeypatch.setattr(play.P, "robot_ok", lambda: (True, ""))
    monkeypatch.setattr(play.P, "read_q", lambda: play.HOME)
    monkeypatch.setattr(play.P, "halt_pending", lambda: False)
    a = play.Arm(place.Envelope(floor_z=TABLE), eye())  # type: ignore[arg-type]
    a.ran = []  # type: ignore[attr-defined]

    def run(what: str, scale: float) -> loop.Done:
        a.ran.append([st.label for st in a.steps])  # type: ignore[attr-defined]
        a.steps, a.idx = [], 0
        return loop.Done(what, True)

    a._run = run  # type: ignore[method-assign]
    return a


def test_two_cubes_are_used_in_turn_then_the_squares_are_empty(arm: play.Arm) -> None:
    arm.staging = [SQ1, SQ2, None, None, None, None]
    assert arm.place(4, 1.0).ok and arm.spot == SQ1
    arm.staging = [None, SQ2, None, None, None, None]  # the camera after the pick
    assert arm.place(0, 1.0).ok and arm.spot == SQ2
    arm.staging = [None] * 6
    d = arm.place(8, 1.0)
    assert not d.ok and d.why.startswith("no cube in the staging") and d.at_home


def test_a_cube_in_the_fingers_needs_no_staged_cube(arm: play.Arm) -> None:
    """A retried placement after a halt carries the cube it holds."""
    arm.staging = [None] * 6
    arm.holding = True
    assert arm.place(4, 1.0).ok
    assert arm.ran[-1][0] == "across to cell"  # type: ignore[attr-defined]
    assert "grasp" not in arm.ran[-1]  # type: ignore[attr-defined]


def test_a_finger_on_a_corner_is_not_a_held_cube(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """OBJ 2 at POS 61 (lab, 2026-11-18): place.py stops there, play.py must too."""
    monkeypatch.setattr(play.P, "halt_pending", lambda: False)
    calls: list[str] = []

    def gripper(action: str, pos: int | None = None) -> dict:
        calls.append(action)
        return {"POS": 61, "OBJ": 2} if action == "close" else {"POS": 90, "OBJ": 3}

    monkeypatch.setattr(play.P, "gripper", gripper)
    a = play.Arm(place.Envelope(floor_z=TABLE), eye())  # type: ignore[arg-type]
    a.retreat = lambda scale: loop.Done("retreat", True)  # type: ignore[method-assign]
    a.steps = [place.Grip("grasp", close=True)]
    d = a._run("place", 1.0)
    assert not d.ok and d.why == "the grasp found no cube" and d.at_home
    assert calls == ["close", "open"] and not a.holding


def runner(look: play.Look, staging: list) -> play.Runner:
    a = play.Arm(place.Envelope(floor_z=TABLE), eye())  # type: ignore[arg-type]
    a.staging = staging
    game = loop.GameLoop(
        blunder_rate=0.0, seed=1, style=loop.Style(nod=False, think=False)
    )
    return play.Runner(
        game, eye(look), a, safety.Monitor(), lambda _: None, log=lambda _: None
    )  # type: ignore[arg-type]


def test_a_dropped_frame_keeps_the_staged_cubes() -> None:
    staged = [SQ1, SQ2, None, None, None, None]
    run = runner(
        play.Look(None, safety.Observation(0.0, "micro", ok=False), None), staged
    )
    run.tick()
    assert run.arm.staging == staged


def test_a_read_with_empty_squares_empties_the_supply() -> None:
    obs = safety.Observation(0.0, "micro")
    run = runner(play.Look(None, obs, [None, SQ2, None, None, None, None]), [SQ1, SQ2])
    run.tick()
    assert run.arm.staging == [None, SQ2, None, None, None, None]


def test_micro_eye_without_a_frame_reads_no_staging() -> None:
    e = play.MicroEye(
        lambda: None,
        np.eye(3),
        np.zeros(5),
        None,  # type: ignore[arg-type]
        None,  # type: ignore[arg-type]
        0.25,
        TABLE,
    )
    assert e.look(play.HOME, False, "X", []).staging is None


def test_no_answer_from_the_nuc_still_reports_back() -> None:
    """place.py raises SystemExit on "no answer"; the worker must still send a
    Done, or the game waits on a motion that has ended."""
    run = runner(play.Look(None, safety.Observation(0.0, "micro"), None), [])

    def lost() -> loop.Done:
        raise SystemExit("reading the robot: no answer")

    run._start(lost, [])
    assert run.worker is not None
    run.worker.join(5)
    d = run.events.get_nowait()
    assert not d.ok and not d.at_home and "no answer" in d.why


def test_cubes_out_of_reach_are_not_called_none_left() -> None:
    g = loop.GameLoop(
        blunder_rate=0.0, seed=1, style=loop.Style(nod=False, think=False)
    )
    g.handle(loop.SafetyLevel(safety.Level.CLEAR, zone="away"))
    g.handle(loop.NewGame(human_first=False))
    assert isinstance(g.moving, loop.Place)
    out = g.handle(
        loop.Done("place", False, "no staged cube in reach: x", at_home=True)
    )
    text = " ".join(a.text for a in out if isinstance(a, loop.Say))
    assert "cannot reach the cubes" in text and "no cube left" not in text


def test_a_wandering_pose_at_rest_is_not_a_slide() -> None:
    from core import board_frame

    def sh(dx: float) -> board_frame.Shift:
        return board_frame.Shift(dx, 0.0, 0.0, 0.0)

    # One pose of five wanders 6 mm (past the 4 mm jitter): the median stays.
    m = play.median_shift([sh(0.001), sh(0.006), sh(-0.001), sh(0.0), sh(0.002)])
    assert board_frame.classify(m) == board_frame.ShiftKind.STILL
    # A real slide moves them all.
    m = play.median_shift([sh(0.02)] * 3 + [sh(0.0)] * 2)
    assert board_frame.classify(m) == board_frame.ShiftKind.MOVED
