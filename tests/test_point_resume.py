"""--board-moved-resume on a board left in its new place,
--auto-resume after his own palm or mid-move guard halt, --point-gestures."""

from __future__ import annotations

from types import SimpleNamespace

from game import actions, phrases, roberto_game
from game import arm as arm_bridge
from game import runner as web_runner
from runner_fakes import FakeHub, FollowEye, SlowArm, _tick

from core import board_frame, safety


class _Watch:
    def __init__(self, last: tuple[int, int]) -> None:
        self.last = last
        self.errs = dict.fromkeys(range(4), 20.0)  # four cards, steady


class _Eye(FollowEye):
    """FollowEye whose follow also resets BoardWatch (a fresh one at the new pose)."""

    def observe(self, frame):
        vf = super().observe(frame)
        if vf.reanchored is not None:
            self.board_moved, self.shifting, self.watch.last = False, False, (4, 0)
            vf.board_moved, vf.board_shifting = False, False
        return vf


class _Arm(SlowArm):
    def __init__(self, eye: _Eye) -> None:
        super().__init__()
        self.eye = eye
        self.places: list[tuple[int, bool]] = []  # (cell, board followed when it started)
        self.points: list[int] = []

    def place(self, cell: int, square: int = 0) -> actions.ArmResult:
        self.places.append((cell, self.eye.total is not None))
        return super().place(cell, square)

    def point(self, cell: int) -> actions.ArmResult:
        self.points.append(cell)
        return actions.ArmResult("point", True, cell=cell)


def _runner(**game):
    t = [100.0]
    eye = _Eye()
    eye.watch = _Watch((4, 0))
    arm, hub = _Arm(eye), FakeHub([])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm", **game), hub, arm,
        vision=eye, grab=lambda: "frame", clock=lambda: t[0], log=lambda s: None,
        monitor=safety.Monitor(("micro",)),
    )  # fmt: skip
    seq = [0]

    def stamp() -> tuple[int, float]:
        seq[0] += 1
        return seq[0], t[0]

    run.grab_stamp = stamp
    return run, hub, eye, arm, t


def _placing(**game):
    run, hub, eye, arm, t = _runner(**game)
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 6)
    eye.board[4] = "X"
    _tick(run, t, 1)
    assert run.moving() and run.game.busy == "place"
    return run, hub, eye, arm, t


def _said(hub: FakeHub, line: str) -> bool:
    return line in [text for _, text, _ in hub.lines]


def _halted(run, t) -> None:
    run.worker.join(3.0)
    _tick(run, t, 1)
    assert run.game.arm == "halted"


def _moved_away(run, eye, t) -> None:
    """The board slid under the placement and stays in its new place, all four cards seen."""
    eye.board_moved, eye.shifting, eye.watch.last = True, True, (0, 4)
    _tick(run, t, 1)
    _halted(run, t)


def test_a_board_left_in_its_new_place_resumes_then_places_on_the_followed_targets() -> None:
    run, hub, eye, arm, t = _placing()
    run.board_resume = True
    _moved_away(run, eye, t)
    _tick(run, t, 14)
    assert _said(hub, phrases.BOARD_RESUME_LINE)
    for _ in range(10):
        if run.worker is not None:
            run.worker.join(1.0)
        _tick(run, t, 1)
    assert run.game.arm != "halted" and run.game.board_moved
    assert len(arm.places) == 1  # the gate holds: nothing on the old targets
    eye.nudge = board_frame.Shift(0.01, 0.0, 0.0, 0.0)
    _tick(run, t, 5)
    assert eye.total is not None and not run.game.board_moved
    assert len(arm.places) == 2 and arm.places[1][1]  # only after the follow
    arm.stop.set()
    run.worker.join(3.0)


def test_a_board_not_followed_stays_held_and_nothing_moves() -> None:
    run, hub, eye, arm, t = _placing()
    run.board_resume = True
    _moved_away(run, eye, t)
    _tick(run, t, 40)
    assert _said(hub, phrases.BOARD_RESUME_LINE)
    assert run.game.board_moved and len(arm.places) == 1 and not run.moving()


def test_three_cards_seen_in_a_new_place_do_not_resume() -> None:
    run, hub, eye, arm, t = _placing()
    run.board_resume = True
    eye.board_moved, eye.watch.last = True, (0, 3)
    _tick(run, t, 1)
    _halted(run, t)
    _tick(run, t, 20)
    assert not _said(hub, phrases.BOARD_RESUME_LINE) and run.game.arm == "halted"


def _palm_halt(run, t) -> None:
    run._halt_for(actions.Halt(phrases.PALM_HALT_WHY, phrases.PALM_HALT_LINE, phrases.PALM_LINE))
    _halted(run, t)


def test_auto_resume_after_a_palm_halt() -> None:
    run, hub, eye, arm, t = _placing()
    run.auto_resume = True
    run.game.palm_hold = True
    _palm_halt(run, t)
    assert _said(hub, phrases.RESUME_HALT_LINE)
    _tick(run, t, 20)
    assert not _said(hub, phrases.BOARD_RESUME_LINE)  # the hand is still up
    run.game.palm_hold = False
    _tick(run, t, 13)
    assert _said(hub, phrases.BOARD_RESUME_LINE)


def test_a_palm_halt_stays_manual_without_auto_resume() -> None:
    run, hub, eye, arm, t = _placing()
    _palm_halt(run, t)
    _tick(run, t, 20)
    assert run.game.arm == "halted" and not _said(hub, phrases.BOARD_RESUME_LINE)


def test_a_spoken_stop_stays_manual_with_auto_resume() -> None:
    run, hub, eye, arm, t = _placing()
    run.auto_resume = True
    run._halt_for(actions.Halt("asked to stop", phrases.STOP_HALT_LINE))
    _halted(run, t)
    _tick(run, t, 20)
    assert run.game.arm == "halted" and not _said(hub, phrases.BOARD_RESUME_LINE)


def test_auto_resume_after_a_midmove_guard_halt_but_not_a_silent_camera() -> None:
    for silent in (False, True):
        run, hub, eye, arm, t = _placing()
        run.auto_resume, run.midmove_xy = True, ([(0.0, 0.0)] * 9, [(0.0, 0.0)] * 5)
        real = run._intrusion
        if silent:
            run.grab = lambda: None  # no frames: the guard's silent-camera halt
            _tick(run, t, 5)
            run.grab = lambda: "frame"
        else:
            run._intrusion = lambda vf, busy: True
            _tick(run, t, 2)
            run._intrusion = real
        _halted(run, t)
        _tick(run, t, 30)
        assert _said(hub, phrases.BOARD_RESUME_LINE) is not silent


def _human_turn(**game):
    run, hub, eye, arm, t = _runner(**game)
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 6)
    assert run.game.phase == "human"
    return run, hub, eye, arm, t


def test_a_hint_points_at_its_cell_only_with_the_flag() -> None:
    for flag in (True, False):
        run, hub, eye, arm, t = _human_turn(point_gestures=flag)
        run.run_actions(run.game.give_hint(t[0]))
        _tick(run, t, 2)
        cell = run.game.hint_cell
        assert arm.points == ([cell] if flag else [])
        assert any(phrases.cell_name(cell) in text for _, text, _ in hub.lines)


def test_a_point_is_refused_with_a_hand_a_held_cube_or_a_hold() -> None:
    def hand(run, eye) -> None:
        eye.occluded = True

    def cube(run, eye) -> None:
        run.game.holding = True

    def palm(run, eye) -> None:
        run.game.palm_hold = True

    for block in (hand, cube, palm):
        run, hub, eye, arm, t = _human_turn(point_gestures=True)
        block(run, eye)
        _tick(run, t, 1)
        run.run_actions(run.game.give_hint(t[0]))
        _tick(run, t, 3)
        assert arm.points == [] and run.game.point_due is None, block.__name__


def _double_move(run, t, cells=(1, 2)) -> None:
    """The vision reports the double move every frame; the line comes after DOUBLE_HOLD_S."""
    ev = SimpleNamespace(kind="DOUBLE_MOVE", cells=cells, cell=None)
    for _ in range(20):
        run.run_actions(run.game._anomaly(ev, t[0]))
        if run.game.point_due is not None:
            return
        t[0] += 0.2
    raise AssertionError("no double-move line")


def test_a_cheat_point_waits_for_the_guard_clear_a_second() -> None:
    run, hub, eye, arm, t = _human_turn(point_gestures=True)
    run.game.hand_seen_at = -1e9
    _double_move(run, t)
    assert run.game.point_due[1] is True  # waits for a clear guard
    eye.occluded = True
    _tick(run, t, 5)
    assert arm.points == []
    eye.occluded = False
    _tick(run, t, 3)
    assert arm.points == []
    _tick(run, t, 10)
    assert arm.points == [1]

def test_a_stray_cube_line_points_at_its_cell() -> None:
    g = roberto_game.RobertoGame(quiet=True, point_gestures=True)
    g.phase, g.stray_cells, g.staged = "human", (3,), True
    g.tick(1.0)
    g.tick(1.0 + phrases.STRAY_SAY_S + 0.1)
    assert g.point_due is not None and g.point_due[:2] == (3, False)


def test_ur_arm_point_plan_stays_above_hover_and_ends_home(monkeypatch) -> None:
    import gesture as GS  # noqa: N812
    from runner_fakes import LAB_1125, _one_call_nuc

    rec = _one_call_nuc(monkeypatch)
    monkeypatch.setattr(GS, "gripper_why", lambda: "")
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=1)
    r = arm.point(4)
    assert r.ok, r.why
    assert [m for m, _ in rec["starts"]] == ["across", "down", "up", "home"] and rec["grips"] == []
    low = min(arm_bridge.plan.tip(q, arm.env.tool_length)[2] for m in arm.plan_point(4) for q in m.waypoints)
    assert low >= arm.cell_xyz(4)[2] + arm_bridge.POINT_Z - 1e-3
    arm.holding = True
    assert arm.point(4).why == "a cube in my gripper"


def test_a_board_still_sliding_does_not_resume() -> None:
    run, hub, eye, arm, t = _placing()
    run.board_resume = True
    _moved_away(run, eye, t)
    for k in range(20):
        eye.watch.errs = dict.fromkeys(range(4), 20.0 + 5.0 * k)  # the cards keep moving
        _tick(run, t, 1)
    assert run.game.arm == "halted" and not _said(hub, phrases.BOARD_RESUME_LINE)
    arm.stop.set()


def test_no_point_while_the_board_is_moved() -> None:
    run, hub, eye, arm, t = _human_turn(point_gestures=True)
    eye.board_moved, eye.shifting, eye.watch.last = True, True, (0, 4)
    _tick(run, t, 2)
    run.run_actions(run.game.give_hint(t[0]))
    _tick(run, t, 3)
    assert arm.points == []


def test_a_waiting_cheat_point_is_dropped_by_new_game() -> None:
    run, hub, eye, arm, t = _human_turn(point_gestures=True)
    run.game.hand_seen_at = -1e9
    _double_move(run, t, (7, 2))
    eye.occluded = True
    _tick(run, t, 2)
    run.run_actions(run.game.new_game(t[0]))
    eye.occluded = False
    _tick(run, t, 20)
    assert 7 not in arm.points


def test_gripper_check_refuses_a_held_or_unreadable_gripper(monkeypatch) -> None:
    import gesture as GS  # noqa: N812

    monkeypatch.setattr(GS.P, "SIM", False)
    for reply, ok in (
        ('{"ok": true}', True),
        ('{"ok": false, "refused": "gripper OBJ 2: moving, a cube held, or unknown"}', False),
        ('{"ok": false, "refused": "gripper state unknown: timeout"}', False),
    ):
        monkeypatch.setattr(GS.P, "_ssh", lambda s, t=60, r=reply: r)
        assert (GS.gripper_why() == "") is ok
    monkeypatch.setattr(GS.P, "_ssh", lambda s, t=60: "")
    try:
        GS.gripper_why()
        raise AssertionError("no answer must refuse")
    except SystemExit:
        pass


def test_urarm_point_refuses_without_an_empty_gripper(monkeypatch) -> None:
    import gesture as GS  # noqa: N812
    from runner_fakes import LAB_1125

    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=1)
    monkeypatch.setattr(arm, "_ready", lambda need_home=True: ("", [0.0] * 6))
    monkeypatch.setattr(GS, "gripper_why", lambda: "gripper OBJ 2: moving, a cube held, or unknown")
    ran = []
    monkeypatch.setattr(arm_bridge.P, "run_move", lambda *a, **k: ran.append(a))
    r = arm.point(4)
    assert not r.ok and "OBJ 2" in r.why and ran == []


def test_an_unanswered_gripper_check_is_a_failed_point_not_a_dead_worker(monkeypatch) -> None:
    import gesture as GS  # noqa: N812
    from runner_fakes import LAB_1125

    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=1)
    monkeypatch.setattr(arm, "_ready", lambda need_home=True: ("", [0.0] * 6))
    monkeypatch.setattr(GS.P, "SIM", False)
    monkeypatch.setattr(GS.P, "_ssh", lambda s, t=60: "")
    run, hub, eye, _, t = _human_turn(point_gestures=True)
    run.arm = arm
    done = []
    real = run.game.on_arm_done
    monkeypatch.setattr(run.game, "on_arm_done", lambda r, now: done.append(r) or real(r, now))
    run.run_actions(run.game.give_hint(t[0]))
    for _ in range(5):
        _tick(run, t, 1)
        if run.worker is not None:
            run.worker.join(2.0)
    assert done and done[0].what == "point" and not done[0].ok and "unknown" in done[0].why
    assert run.game.busy is None


def test_an_unanswered_readiness_check_is_a_failed_point_not_a_dead_worker(monkeypatch) -> None:
    from runner_fakes import LAB_1125

    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=1)
    monkeypatch.setattr(arm_bridge.P, "SIM", False)
    monkeypatch.setattr(arm_bridge.P, "_ssh", lambda s, t=60: "")
    run, hub, eye, _, t = _human_turn(point_gestures=True)
    run.arm = arm
    done = []
    real = run.game.on_arm_done
    monkeypatch.setattr(run.game, "on_arm_done", lambda r, now: done.append(r) or real(r, now))
    run.run_actions(run.game.give_hint(t[0]))
    for _ in range(5):
        _tick(run, t, 1)
        if run.worker is not None:
            run.worker.join(2.0)
    assert done and done[0].what == "point" and not done[0].ok
    assert run.game.busy is None
