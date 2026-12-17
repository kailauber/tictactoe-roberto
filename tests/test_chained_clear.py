"""Chained tidying: every clear but the last ends with the
release on its square, and the next one flows from there in one blended
program (up, a straight line at the hover height, down to its creep); home
only after the last one, or as soon as the chain breaks. Lab 2026-12-11: the
arm stood above the square ~5 s between clears (an exact stop, the gap
between jobs, ready and the open grip)."""

from __future__ import annotations

import math
from dataclasses import replace

import place as tool
import pytest
from game import actions, phrases, roberto_game
from game import arm as arm_bridge
from game import runner as web_runner
from runner_fakes import LAB_1125, _clears, _finished, _frame, _tick, _tidy_runner

from core import place as plan
from core import ur3e
from core import urscript as us

# A real tidy-up's order (cells of record) with the squares as they fill.
CHAINS = [
    [(0, 1), (4, 2), (8, 3)],
    [(8, 1), (6, 2), (2, 3), (0, 4), (4, 5)],
    [(6, 5), (2, 1), (5, 4), (3, 2)],
]


def _chain(s: dict, chain: list[tuple[int, int]]) -> list[tuple[list[plan.Step], plan.Joints | None]]:
    """Each clear's plan with where it starts: home first, then the park."""
    out, start = [], None
    for i, (cell, sq) in enumerate(chain):
        park = i < len(chain) - 1
        steps = tool.clear_plan(s, cell, sq, start=start, park=park)
        out.append((steps, start))
        start = [st for st in steps if isinstance(st, plan.Move)][-1].waypoints[-1]
    return out


@pytest.mark.parametrize("chain", CHAINS)
def test_every_chained_program_passes_and_stops_only_where_it_must(chain: list) -> None:
    s, env = LAB_1125, tool.envelope(LAB_1125)
    h = tool.heights(s)
    plans = _chain(s, chain)
    start = ur3e.HOME_DEG
    for i, ((steps, _), (cell, sq)) in enumerate(zip(plans, chain, strict=True)):
        moves = [st for st in steps if isinstance(st, plan.Move)]
        grips = [st.label for st in steps if isinstance(st, plan.Grip)]
        first, last = i == 0, i == len(chain) - 1
        assert [m.label for m in moves] == [
            "down to cube" if first else tool.CHAIN_LABEL, "down to square", *(["home"] if last else [])
        ]
        # Chained: no open step (the release left the fingers at the pick's opening).
        assert grips == ([tool.BOARD_PICK_LABEL] if first else []) + ["grasp", "release"]
        assert tool.open_pos(tool.BOARD_PICK_LABEL) == tool.open_pos("release") == tool.RELEASE_POS
        if not last:
            assert isinstance(steps[-1], plan.Grip) and steps[-1].label == "release"  # nothing after it
        for m in moves:
            prog = tool.urscript(m, start, env)  # emit checks every movej (core/urscript.py)
            assert us.check(prog, start, us.for_envelope(env)) == []
            parsed = us.parse(prog)[0].moves
            stops = {k for k, x in enumerate(parsed) if x.r == 0.0}
            want = {len(parsed) - 1}
            if m.creep:
                want.add(len(parsed) - min(m.creep, len(parsed)) - 1)
            assert stops <= want | {0}, (cell, sq, m.label, stops)
            start = m.waypoints[-1]
        end = plan.tip(start, env.tool_length)
        if last:
            assert start == ur3e.HOME_DEG
        else:  # waiting at the release on the square
            sx, sy, sz = tool.square_spot(s, sq)
            assert end == pytest.approx((sx, sy, plan.release_z(sz, replace(h, release=max(h.release, 0.0)))), abs=1e-3)


@pytest.mark.parametrize("chain", CHAINS)
def test_the_way_from_a_release_to_the_next_cube_is_up_straight_across_and_down(chain: list) -> None:
    s, env = LAB_1125, tool.envelope(LAB_1125)
    h = tool.heights(s)
    for (steps, start), (cell, _) in zip(_chain(s, chain)[1:], chain[1:], strict=True):
        on = next(st for st in steps if isinstance(st, plan.Move))
        assert on.label == tool.CHAIN_LABEL and on.creep
        tips = [plan.tip(q, env.tool_length) for q in (start, *on.waypoints)]
        hover = tool.cells(s)[cell][2] + h.hover
        k = next(i for i, p in enumerate(tips) if p[2] >= hover - 1e-4)  # the top of the climb
        # Straight up: x, y stay put while it climbs.
        assert all(p[:2] == pytest.approx(tips[0][:2], abs=1e-3) for p in tips[:k + 1])
        assert all(b[2] >= a[2] - 1e-6 for a, b in zip(tips[:k], tips[1:k + 1], strict=True))
        # Then across at the hover height until the descent, and only down from there.
        j = next(i for i in range(k, len(tips)) if tips[i][2] < hover - tool.PARK_TOL_M)
        assert all(abs(p[2] - hover) <= 1e-3 for p in tips[k:j])
        assert all(b[2] <= a[2] + 1e-6 for a, b in zip(tips[j - 1:], tips[j:], strict=False))
        cx, cy, _ = tool.cells(s)[cell]
        assert tips[j - 1][:2] == pytest.approx((cx, cy), abs=1e-3)  # straight down onto the cube
        # A straight line across in x, y (no joint-space swing).
        a, b = tips[k], tips[j - 1]
        for p in tips[k:j]:
            cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
            assert abs(cross) / max(math.dist(a[:2], b[:2]), 1e-9) <= 1e-3


def test_a_start_above_the_hover_height_or_not_vertical_refuses() -> None:
    with pytest.raises(SystemExit, match="not vertical at or below the hover height"):
        tool.clear_plan(LAB_1125, 4, 2, start=ur3e.HOME_DEG)


# UrArm


def _nuc(monkeypatch: pytest.MonkeyPatch) -> dict:
    """ready() reports where the last move arrived; run_move records its start
    and refuses one that is not where the arm is, as the NUC's start check."""
    rec: dict = {"q": tuple(phrases.HOME), "starts": [], "ready": 0, "grips": []}

    def ready() -> tuple:
        rec["ready"] += 1
        return (True, "", rec["q"])

    def run_move(m, env, scale=1.0, start=None, accel=None):
        if start is not None and max(abs(a - b) for a, b in zip(start, rec["q"], strict=True)) > tool.START_TOL_DEG:
            raise SystemExit(f"{m.label}: refused: the arm is not at the planned start")
        rec["starts"].append((m.label, start))
        rec["q"] = tuple(m.waypoints[-1])
        return rec["q"]

    def gripper(a: str, p: int = 90) -> dict:
        rec["grips"].append((a, p))
        return {"OBJ": 2, "POS": 170} if a == "close" else {"OBJ": 3, "POS": p}

    monkeypatch.setattr(arm_bridge.P, "ready", ready)
    monkeypatch.setattr(arm_bridge.P, "run_move", run_move)
    monkeypatch.setattr(arm_bridge.P, "gripper", gripper)
    monkeypatch.setattr(arm_bridge.P, "robot_ok", lambda timeout=30: (True, ""))
    return rec


def test_urarm_parks_at_the_release_then_flows_on_from_there(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch)
    logs: list[str] = []
    arm = arm_bridge.UrArm(LAB_1125, log=logs.append, staging_squares=5)
    r1 = arm.clear(0, 1, park=True)
    assert r1.ok and r1.parked and arm.parked == rec["q"]
    assert [lbl for lbl, _ in rec["starts"]] == ["down to cube", "down to square"]  # nothing after the release
    assert rec["grips"] == [("open", tool.RELEASE_POS), ("close", 90), ("open", tool.RELEASE_POS)]
    assert rec["ready"] == 1
    r2 = arm.clear(4, 2)
    assert r2.ok and not r2.parked and arm.parked is None and rec["q"] == tuple(phrases.HOME)
    # The chained clear: no ready call and no open grip, its first move starts at the release.
    assert rec["ready"] == 1 and rec["grips"][3:] == [("close", 90), ("open", tool.RELEASE_POS)]
    release = [st for st in arm.plan_clear(0, 1, park=True) if isinstance(st, plan.Move)][-1].waypoints[-1]
    assert rec["starts"][2][0] == tool.CHAIN_LABEL and rec["starts"][2][1] == pytest.approx(release)
    assert [lbl for lbl, _ in rec["starts"][2:]] == [tool.CHAIN_LABEL, "down to square", "home"]
    timing = [s for s in logs if s.startswith("arm timing: clear cell 4")]
    assert timing and "ready" not in timing[0] and "open on board" not in timing[0] and "plan " in timing[0]


def test_urarm_refuses_a_chained_clear_when_the_arm_is_not_at_the_release(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch)
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    assert arm.clear(0, 1, park=True).parked
    rec["q"] = tuple(phrases.HOME)  # moved meanwhile (by hand, the pendant): the NUC's start check refuses
    r = arm.clear(4, 2)
    assert not r.ok and not r.skip and "refused" in r.why and arm.parked is None
    assert len(rec["starts"]) == 2 and len(rec["grips"]) == 3  # nothing more sent


def test_urarm_a_halt_stops_the_chained_move(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch)
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    assert arm.clear(0, 1, park=True).parked

    def halted(m, env, scale=1.0, start=None, accel=None):
        raise arm_bridge.P.Halted(m.label, None)

    monkeypatch.setattr(arm_bridge.P, "run_move", halted)
    r = arm.clear(4, 2)
    assert not r.ok and r.why == "halted" and arm.parked is None and len(rec["grips"]) == 3


def test_urarm_retreat_forgets_the_park(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch)
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    arm.clear(0, 1, park=True)
    assert arm.retreat().ok and arm.parked is None and rec["q"] == tuple(phrases.HOME)
    assert arm.clear(4, 2).ok  # from home again


# the game


def _parked(g: roberto_game.RobertoGame, cell: int, square: int, now: float) -> list:
    return g.on_arm_done(actions.ArmResult("clear", True, cell=cell, square=square, parked=True), now)


def test_every_clear_but_the_last_parks_and_no_home_in_between() -> None:
    g = _finished()
    first = [a for a in g.new_game(10.0) if isinstance(a, actions.ClearCube)]
    assert _clears(first) == [(0, 1)] and first[0].park
    out = _parked(g, 0, 1, 11.0) + _frame(g, 11.4)
    c = [a for a in out if isinstance(a, actions.ClearCube)]
    assert _clears(c) == [(4, 2)] and c[0].park and not any(isinstance(a, actions.Home) for a in out)
    out = _parked(g, 4, 2, 12.0) + _frame(g, 12.4)
    c = [a for a in out if isinstance(a, actions.ClearCube)]
    assert _clears(c) == [(8, 3)] and not c[0].park  # the last one goes home itself
    g.on_arm_done(actions.ArmResult("clear", True, cell=8, square=3), 13.0)
    out = _frame(g, 13.4)
    assert not g.parked and g.phase == "idle" and not any(isinstance(a, actions.Home) for a in out)


def test_a_moved_board_sends_the_parked_arm_home_first() -> None:
    g = _finished()
    g.new_game(10.0)
    _parked(g, 0, 1, 11.0)
    g.board_moved = True
    out = _frame(g, 11.4)
    assert [a for a in out if isinstance(a, actions.Home)] and g.busy == "home" and not _clears(out)
    g.board_moved = False
    g.on_arm_done(actions.ArmResult("home", True), 12.0)
    out = _frame(g, 12.4)
    assert not g.parked and _clears(out) == [(4, 2)]  # from home


def test_a_palm_keeps_the_parked_arm_still_then_home_before_the_next_clear() -> None:
    g = _finished()
    g.new_game(10.0)
    _parked(g, 0, 1, 11.0)
    g.palm_hold = True
    out = _frame(g, 11.4)
    assert not [a for a in out if isinstance(a, (actions.Home, actions.ClearCube))]  # a hold: nothing moves
    g.palm_hold = False
    out = _frame(g, 12.0)
    assert [a for a in out if isinstance(a, actions.Home)] and not _clears(out)


def test_the_end_of_tidying_with_the_arm_parked_goes_home() -> None:
    g = _finished()
    g.new_game(10.0)
    _parked(g, 0, 1, 11.0)
    g._clear_cells = [4]  # the next cell reads empty by now: dropped, nothing left
    g.observed[4] = ""
    g.seen = list(g.observed)
    out = _frame(g, 11.4)
    assert [a for a in out if isinstance(a, actions.Home)] and not _clears(out) and g.phase == "clearing"


def test_new_game_while_parked_gives_up_tidying_and_goes_home_before_anything() -> None:
    g = _finished()
    g.new_game(10.0)
    _parked(g, 0, 1, 11.0)
    out = g.new_game(11.5) + g.new_game(12.0) + g.tick(12.1)  # twice: give up tidying
    assert g.phase == "idle" and [a for a in out if isinstance(a, actions.Home)]
    assert g.busy == "home" and g._arm_still()  # no gesture before it is home


def test_a_halted_home_is_a_fault_and_reset_arm_resumes_tidying() -> None:
    g = _finished()
    g.new_game(10.0)
    _parked(g, 0, 1, 11.0)
    g.board_moved = True
    _frame(g, 11.4)
    g.board_moved = False
    g.on_arm_done(actions.ArmResult("home", False, "halted"), 12.0)
    assert g.phase == "fault" and g.tidying() and not g.parked
    acts = g.on_command({"cmd": "reset_arm"}, 13.0)
    assert [a for a in acts if isinstance(a, actions.Retreat)]
    out = g.on_arm_done(actions.ArmResult("retreat", True), 14.0) + _frame(g, 14.4)
    c = [a for a in out if isinstance(a, actions.ClearCube)]
    assert _clears(c) == [(4, 2)] and c[0].park  # from home, chaining again


def test_no_chain_clear_sends_every_clear_home() -> None:
    g = _finished(chain_clear=False)
    first = [a for a in g.new_game(10.0) if isinstance(a, actions.ClearCube)]
    assert _clears(first) == [(0, 1)] and not first[0].park


def test_the_runner_runs_a_whole_chain_with_one_way_home(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()
    hub.cmds.append({"cmd": "new_game"})
    for _ in range(40):
        _tick(run, t, 1)
        if run.worker is not None:
            run.worker.join(2.0)
        if arm.clears and arm.clears[-1][0] in (0, 4):
            eye.board[arm.clears[-1][0]] = ""
        if len(arm.clears) == 3 and not run.moving() and run.game.phase == "idle":
            break
    assert arm.clears == [(0, 1), (4, 2), (8, 3)] and arm.parks == [True, True, False]
    assert arm.homes == 0 and not run.game.parked


def test_a_palm_with_a_moved_board_keeps_the_parked_arm_still() -> None:
    g = _finished()
    g.new_game(10.0)
    _parked(g, 0, 1, 11.0)
    g.board_moved, g.palm_hold = True, True
    assert not [a for a in _frame(g, 11.4) if isinstance(a, (actions.Home, actions.ClearCube))]
    g.palm_hold = False
    assert [a for a in _frame(g, 12.0) if isinstance(a, actions.Home)]


def test_a_park_above_the_hover_height_refuses_too() -> None:
    env = tool.envelope(LAB_1125)
    high = plan.solve((0.11, -0.235, -0.017 + 0.15), plan.SEED, env)
    with pytest.raises(SystemExit, match="not vertical at or below the hover height"):
        tool.clear_plan(LAB_1125, 4, 2, start=high)


def test_the_guard_holds_the_way_home_too(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()
    eye.occluded = True  # a hand over the board: the guard holds every motion
    _tick(run, t, 6)
    run.execute(actions.Home("the board moved"))
    assert isinstance(run.deferred, actions.Home) and not run.moving() and arm.homes == 0
    eye.occluded = False
    for _ in range(run.monitor.clear_frames + 4):
        _tick(run, t, 1)
        if run.worker is not None:
            run.worker.join(2.0)
    assert arm.homes == 1 and run.deferred is None


# the runner


def _first_clear_done(run: web_runner.Runner, hub, arm, t: list) -> None:
    hub.cmds.append({"cmd": "new_game"})
    for _ in range(20):
        _tick(run, t, 1)
        if arm.clears:
            break
    run.worker.join(2.0)


def test_a_parked_clear_flows_on_at_the_first_frame_after_it_no_settle(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()
    logs: list[str] = []
    run.log = logs.append
    stamp = [(1, t[0])]
    run.grab_stamp = lambda: stamp[0]
    _first_clear_done(run, hub, arm, t)
    assert arm.clears == [(0, 1)] and arm.parks == [True] and run._arm_free_at is not None
    eye.board[0] = ""
    stamp[0] = (2, run._arm_free_at - 0.01)  # captured before the clear ended: no news
    _tick(run, t, 1)
    assert len(arm.clears) == 1 and run.settle_until < t[0]  # no settle after a park, but it waits
    stamp[0] = (3, t[0] + 0.1)  # the first frame after it: the guard sees it, the next clear goes
    _tick(run, t, 1)
    assert arm.clears == [(0, 1), (4, 2)]
    idle = [s for s in logs if s.startswith("arm idle ")]
    assert idle and idle[-1].endswith(" s before clear cell 4")
    assert float(idle[-1].split()[2]) == pytest.approx(0.4, abs=1e-6)  # two ticks on the fake clock


def test_the_guard_still_holds_the_chained_clear(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()
    arm.go.clear()  # the first clear runs until released
    hub.cmds.append({"cmd": "new_game"})
    for _ in range(20):
        _tick(run, t, 1)
        if arm.clears:
            break
    eye.board[0], eye.occluded = "", True  # a hand over the board during the release
    arm.go.set()
    run.worker.join(2.0)
    _tick(run, t, 3)
    assert arm.clears == [(0, 1)] and run.game.parked and arm.homes == 0  # held: it stays on the square
    eye.occluded = False
    for _ in range(run.monitor.clear_frames + 6):
        _tick(run, t, 1)
        if run.worker is not None:
            run.worker.join(2.0)
    assert arm.homes == 1  # once clear: home first (as before), then from home
    assert arm.clears[1:2] == [(4, 2)]
