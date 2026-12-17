"""The knock-off ragequit (--knock-off): Roberto loses a long
game and pushes one of his own cubes off the sheet, along the board axis away
from the staging squares (place.knock_plan, UrArm.knock_off, RobertoGame)."""

from __future__ import annotations

import math

import place as tool
import pytest
from game import actions, phrases, roberto_game
from game import arm as arm_bridge
from runner_fakes import LAB_1125, _clears, _runner, _says, _steps, _tick, _tidy_runner

from core import board_frame, frames, ur3e
from core import place as plan
from core import urscript as us

OUTER = (0, 3, 6)
PLANNED = (0, 3)  # LAB_1125: cell 6's 140 mm push ends out of reach (refused, the plain ragequit)


def _turned(s: dict, deg: float) -> dict:
    """`s` with the board touch-offs turned `deg` about the board centre."""
    t = board_frame.from_touchoffs(s["cell0"], s["cell2"], s["cell6"])
    ox, oy = t[0][3], t[1][3]
    c, sn = math.cos(math.radians(deg)), math.sin(math.radians(deg))
    out = dict(s)
    for k in ("cell0", "cell2", "cell6"):
        x, y, z = s[k]
        out[k] = [ox + c * (x - ox) - sn * (y - oy), oy + sn * (x - ox) + c * (y - oy), z]
    return out


def _shifted(s: dict, dy: float) -> dict:
    out = dict(s)
    for k in ("table", "cell0", "cell2", "cell6"):
        out[k] = [s[k][0], s[k][1] + dy, s[k][2]]
    return out


def _moves(steps: list) -> list[plan.Move]:
    return [st for st in steps if isinstance(st, plan.Move)]


# the plan


def test_the_outer_column_is_the_one_away_from_the_squares() -> None:
    assert all(sx > 0 for sx, _ in board_frame.STAGING)  # the squares lie toward +x (cell 2's side)
    assert tool.knock_axis() == (-1.0, OUTER)


@pytest.mark.parametrize("cell", PLANNED)
def test_the_push_is_straight_axis_aligned_away_from_the_squares_and_never_toward_the_wall(cell: int) -> None:
    s, env = LAB_1125, tool.envelope(LAB_1125)
    steps = tool.knock_plan(s, cell)
    assert isinstance(steps[0], plan.Grip) and steps[0].close and steps[0].label == tool.KNOCK_CLOSE_LABEL
    down, push = _moves(steps)
    assert [down.label, push.label] == [tool.KNOCK_DOWN_LABEL, tool.KNOCK_PUSH_LABEL]
    assert down.creep > 0 and push.creep == 0  # the push never creeps
    cx, cy, cz = tool.cells(s)[cell]
    z = cz + tool.KNOCK_HEIGHT_M
    assert z >= cz + tool.heights(s).grasp
    tips = [plan.tip(q, env.tool_length) for q in push.waypoints]
    line = [p for p in tips if abs(p[2] - z) < 1e-3]
    start = plan.tip(down.waypoints[-1], env.tool_length)  # the descent ends where the push begins
    assert start == pytest.approx((*start[:2], z), abs=1e-3)
    pts = [start, *line]
    t = board_frame.from_touchoffs(s["cell0"], s["cell2"], s["cell6"])
    ax, ay = t[0][0], t[1][0]
    # Beside the cube on its inner side (toward cell + 1), KNOCK_BESIDE_M from its centre.
    assert (start[0] - cx) * ax + (start[1] - cy) * ay == pytest.approx(tool.KNOCK_BESIDE_M, abs=1e-3)
    a, b = pts[0], pts[-1]
    assert math.dist(a[:2], b[:2]) == pytest.approx(tool.KNOCK_PUSH_M, abs=1e-3)
    n = math.dist(a[:2], b[:2])
    assert ((b[0] - a[0]) * ax + (b[1] - a[1]) * ay) / n == pytest.approx(-1.0, abs=1e-4)  # the board's -x axis
    for p in pts:  # straight
        cross = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0])
        assert abs(cross) / tool.KNOCK_PUSH_M <= 1e-3
    assert b[1] - a[1] <= 0  # never toward the wall (pendant +Y)
    for p, q in zip(pts, pts[1:], strict=False):  # each step too, within the solver's tip tolerance
        assert q[1] - p[1] <= 2 * plan.TIP_TOL
    assert frames.WALL_DIRECTION_PENDANT == "+Y"
    for sq in range(len(board_frame.STAGING)):
        sx, sy, _ = tool.staging_spot(s, sq)
        assert math.dist(b[:2], (sx, sy)) > math.dist(a[:2], (sx, sy)) + 0.05  # away from every square
    # Then up and home in the same program.
    assert push.waypoints[-1] == ur3e.HOME_DEG and tips[-2][2] == pytest.approx(cz + tool.heights(s).hover, abs=1e-3)


@pytest.mark.parametrize("cell", PLANNED)
def test_every_waypoint_is_in_the_envelope_and_the_programs_pass(cell: int) -> None:
    s, env = LAB_1125, tool.envelope(LAB_1125)
    start = ur3e.HOME_DEG
    for m in _moves(tool.knock_plan(s, cell)):
        assert all(plan.violations(q, env) == [] for q in m.waypoints)
        prog = tool.urscript(m, start, env)
        assert us.check(prog, start, us.for_envelope(env)) == []
        # Hard mode's ramp as a placement: accepted up to HARD_MAX_ACCEL, never more.
        tool.urscript(m, start, env, accel=us.HARD_MAX_ACCEL)
        with pytest.raises(ValueError, match="ramp"):
            tool.urscript(m, start, env, accel=us.HARD_MAX_ACCEL + 1)
        parsed = us.parse(prog)[0].moves
        stops = {k for k, x in enumerate(parsed) if x.r == 0.0}
        want = {len(parsed) - 1}
        if m.creep:
            want.add(len(parsed) - min(m.creep, len(parsed)) - 1)
        assert stops <= want | {0}, (m.label, stops)
        # The push and the climb run at the plain line speed, no creep in them.
        if m.label == tool.KNOCK_PUSH_LABEL:
            assert all(x.v == pytest.approx(tool.SPEED[True][1], abs=1e-3) for x in parsed)
        start = m.waypoints[-1]


@pytest.mark.parametrize("cell", [1, 2, 4, 5, 7, 8])
def test_a_cell_off_the_outer_column_refuses(cell: int) -> None:
    with pytest.raises(plan.PlanError, match="outer column"):
        tool.knock_plan(LAB_1125, cell)


def test_a_push_toward_the_wall_refuses() -> None:
    turned = _turned(LAB_1125, -3.0)  # the board's -x axis now has a pendant +Y part
    with pytest.raises(plan.PlanError, match="toward the wall"):
        tool.knock_plan(turned, 0)
    assert tool.knock_plan(_turned(LAB_1125, 3.0), 0)  # turned the other way: away from it


def test_an_out_of_reach_target_refuses() -> None:
    with pytest.raises(plan.PlanError):
        tool.knock_plan(LAB_1125, 6)  # its push ends beyond the reach


# UrArm


def _nuc(monkeypatch: pytest.MonkeyPatch, grip: dict | None = None) -> dict:
    rec: dict = {"q": tuple(phrases.HOME), "starts": [], "ready": 0, "grips": []}

    def ready() -> tuple:
        rec["ready"] += 1
        return (True, "", rec["q"])

    def run_move(m, env, scale=1.0, start=None, accel=None):
        rec["starts"].append((m.label, start, accel))
        rec["q"] = tuple(m.waypoints[-1])
        return rec["q"]

    def gripper(a: str, p: int = 90) -> dict:
        rec["grips"].append((a, p))
        return grip if grip is not None else {"OBJ": 3, "POS": 227}

    monkeypatch.setattr(arm_bridge.P, "ready", ready)
    monkeypatch.setattr(arm_bridge.P, "run_move", run_move)
    monkeypatch.setattr(arm_bridge.P, "gripper", gripper)
    monkeypatch.setattr(arm_bridge.P, "robot_ok", lambda timeout=30: (True, ""))
    return rec


def test_urarm_closes_the_fingers_then_pushes_from_home_and_back(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch)
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    arm.accel = us.HARD_MAX_ACCEL
    r = arm.knock_off(0)
    assert r.ok and r.what == "knock" and r.cell == 0 and not r.holding
    assert rec["ready"] == 1 and [g[0] for g in rec["grips"]] == ["close"]
    assert [lbl for lbl, _, _ in rec["starts"]] == [tool.KNOCK_DOWN_LABEL, tool.KNOCK_PUSH_LABEL]
    assert rec["starts"][0][1] == tuple(phrases.HOME) and rec["q"] == tuple(phrases.HOME)
    assert all(acc == us.HARD_MAX_ACCEL for _, _, acc in rec["starts"])  # hard mode's ramp, as a placement


def test_urarm_plans_on_the_followed_board(monkeypatch: pytest.MonkeyPatch) -> None:
    _nuc(monkeypatch)
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    assert arm.follow_board(board_frame.Shift(0.01, 0.0, 0.0, 0.0)) == ""
    want = _moves(tool.knock_plan(arm.s, 3))
    assert want != _moves(tool.knock_plan(LAB_1125, 3))
    seen: list = []
    real = tool.knock_plan
    monkeypatch.setattr(arm_bridge.P, "knock_plan", lambda s, cell: seen.append(s) or real(s, cell))
    assert arm.knock_off(3).ok and seen == [arm.s]


def test_urarm_refuses_while_holding_and_sends_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch)
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    arm.holding = True
    r = arm.knock_off(0)
    assert not r.ok and r.skip and r.holding and "gripper" in r.why
    assert rec["ready"] == 0 and rec["grips"] == [] and rec["starts"] == []


def test_urarm_refuses_when_the_close_finds_a_cube(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch, grip={"OBJ": 2, "POS": 170})
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    r = arm.knock_off(0)
    assert not r.ok and r.skip and r.holding and arm.holding and rec["starts"] == []


def test_urarm_a_refused_plan_is_a_skip_before_anything_is_sent(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch)
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    r = arm.knock_off(4)
    assert not r.ok and r.skip and r.why.startswith("no plan:")
    assert rec["ready"] == 0 and rec["grips"] == [] and rec["starts"] == []


def test_urarm_a_halt_during_the_push_stops_it(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch)
    sent = arm_bridge.P.run_move

    def halted_on_push(m, env, scale=1.0, start=None, accel=None):
        if m.label == tool.KNOCK_PUSH_LABEL:
            rec["starts"].append((m.label, start, accel))
            raise arm_bridge.P.Halted(m.label, None)
        return sent(m, env, scale, start, accel)

    monkeypatch.setattr(arm_bridge.P, "run_move", halted_on_push)
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    r = arm.knock_off(3)
    assert not r.ok and r.why == "halted" and not r.skip
    assert [lbl for lbl, _, _ in rec["starts"]] == [tool.KNOCK_DOWN_LABEL, tool.KNOCK_PUSH_LABEL]


def test_urarm_a_halt_before_the_close_moves_nothing(monkeypatch: pytest.MonkeyPatch) -> None:
    rec = _nuc(monkeypatch, grip={"halted": True})
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    r = arm.knock_off(0)
    assert not r.ok and r.why == "halted" and rec["starts"] == []


# the game

# X won column 2 on the seventh cube; his O on cell 3 (the middle of the outer
# column, the only one knocked) with cell 4 empty.
BEFORE = ["O", "X", "X", "O", "", "X", "", "O", ""]
LONG_WIN = ["O", "X", "X", "O", "", "X", "", "O", "X"]


def _about_to_lose(before: list[str] = BEFORE, **game) -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(**game)
    g.board, g.observed, g.phase = list(before), list(before), "human"
    return g


def _x_wins(g: roberto_game.RobertoGame, after: list[str] = LONG_WIN) -> list:
    acts = g.on_vision(after, True, True, 10.0)
    assert g.phase == "over" and g.winner == "X"
    return acts


def test_a_long_loss_knocks_his_outer_cube_off_instead_of_the_losing_gesture() -> None:
    g = _about_to_lose(knock_off=True)
    acts = _x_wins(g)
    assert [a for a in acts if isinstance(a, actions.KnockOff)] == [actions.KnockOff(3)]
    assert not [a for a in acts if isinstance(a, actions.Gesture)] and g.busy == "knock"
    # The line comes from the Runner as the job starts (kind announce).
    said = g.knock_started(11.0)
    assert said == [actions.Say(phrases.KNOCK_LINE, "mad", kind="announce")]
    out = g.on_arm_done(actions.ArmResult("knock", True, cell=3), 14.0)
    assert g.board[3] == "" and g.busy is None and g.phase == "over" and g.score["human"] == 1
    assert not [a for a in out if isinstance(a, (actions.Gesture, actions.KnockOff))]


@pytest.mark.parametrize(
    ("before", "after", "game"),
    [
        (BEFORE, LONG_WIN, {}),  # no --knock-off
        # Only 5 cubes when X wins: not a long game.
        (["O", "", "X", "O", "", "X", "", "", ""], ["O", "", "X", "O", "", "X", "", "", "X"], {"knock_off": True}),
        # No cube of his on 0/3/6 with its inner neighbour empty (cell 4 is X).
        (["", "O", "X", "O", "X", "X", "", "O", ""], ["", "O", "X", "O", "X", "X", "", "O", "X"], {"knock_off": True}),
        (BEFORE, LONG_WIN, {"knock_off": True, "hand_placed": True}),  # --no-arm
    ],
)
def test_otherwise_the_losing_gesture_as_before(before: list, after: list, game: dict) -> None:
    g = _about_to_lose(before, **game)
    acts = _x_wins(g, after)
    assert not [a for a in acts if isinstance(a, actions.KnockOff)]
    assert [a.name for a in acts if isinstance(a, actions.Gesture)][0] in phrases.emote.OUTCOME_GESTURES["human_won"][0]


def test_a_refused_plan_falls_back_to_the_plain_ragequit() -> None:
    g = _about_to_lose(knock_off=True)
    _x_wins(g)
    out = g.on_arm_done(actions.ArmResult("knock", False, "no plan: cell 3 is out of reach", 3, skip=True), 11.0)
    assert phrases.RAGEQUIT_LINE in _says(out)
    assert [a.name for a in out if isinstance(a, actions.Gesture)] == ["ragequit"]
    assert g.board[3] == "O" and g.phase == "over"


def test_a_halted_knock_is_a_fault_and_reset_arm_ends_it() -> None:
    g = _about_to_lose(knock_off=True)
    _x_wins(g)
    g.on_arm_done(actions.ArmResult("knock", False, "halted", 3), 11.0)
    assert g.phase == "fault" and g.board[3] == "O"  # where the cube is now, only the camera knows
    g.on_arm_done(actions.ArmResult("retreat", True), 12.0)
    assert g.phase == "over"


def test_a_failed_knock_is_a_fault() -> None:
    g = _about_to_lose(knock_off=True)
    _x_wins(g)
    out = g.on_arm_done(actions.ArmResult("knock", False, "the arm did not arrive", 3), 11.0)
    assert g.phase == "fault" and _says(out) and "knocking" in g.message


def _over(board: list[str] | None = None, **game) -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(knock_off=True, **game)
    b = list(LONG_WIN if board is None else board)
    g.board, g.observed, g.phase, g.winner = list(b), list(b), "over", "X"
    return g


@pytest.mark.parametrize("words", ["Throw a tantrum!", "Okay Roberto, rage quit for real"])
def test_between_games_a_tantrum_knocks_it_off(words: str) -> None:
    g = _over()
    acts = g.on_voice(words, 20.0)
    assert [a for a in acts if isinstance(a, actions.KnockOff)] == [actions.KnockOff(3)] and g.busy == "knock"


def test_a_tantrum_finds_a_cube_put_down_for_filming_on_an_empty_record() -> None:
    g = roberto_game.RobertoGame(knock_off=True)
    g.observed = ["", "", "", "O", "", "", "", "", ""]  # idle, nothing on record, his cube on cell 3
    acts = g.on_voice("throw a tantrum", 20.0)
    assert [a for a in acts if isinstance(a, actions.KnockOff)] == [actions.KnockOff(3)]


def test_a_tantrum_without_a_cube_there_is_the_plain_ragequit() -> None:
    g = _over(["", "O", "X", "", "X", "X", "", "O", "X"])
    acts = g.on_voice("throw a tantrum", 20.0)
    assert not [a for a in acts if isinstance(a, actions.KnockOff)]
    assert phrases.RAGEQUIT_LINE in _says(acts) and [a.name for a in acts if isinstance(a, actions.Gesture)] == ["ragequit"]


def test_a_tantrum_never_starts_with_the_arm_busy_held_or_a_cube_held() -> None:
    for setup in ({"busy": "gesture"}, {"palm_hold": True}, {"holding": True}, {"parked": True}):
        g = _over()
        for k, v in setup.items():
            setattr(g, k, v)
        acts = g.on_voice("throw a tantrum", 20.0)
        assert not [a for a in acts if isinstance(a, actions.KnockOff)], setup


def test_a_tantrum_in_a_game_resigns_like_rage_quit() -> None:
    g = _about_to_lose(knock_off=True)
    acts = g.on_voice("rage quit for real", 20.0)
    assert not [a for a in acts if isinstance(a, actions.KnockOff)]
    assert g.phase == "over" and g.winner == "O"


def test_without_knock_off_a_tantrum_is_just_talk() -> None:
    g = _over()
    g.knock_off = False
    acts = g.on_voice("throw a tantrum", 20.0)
    assert not [a for a in acts if isinstance(a, (actions.KnockOff, actions.Gesture))]


def test_the_tidy_up_after_a_knock_never_reaches_for_that_cell() -> None:
    g = _over()
    g.on_voice("throw a tantrum", 20.0)
    g.on_arm_done(actions.ArmResult("knock", True, cell=3), 22.0)
    g.observed = ["O", "X", "X", "", "", "X", "", "O", "X"]  # the camera: cell 3 empty
    g.staged_squares, g.free_squares = [True, False, False, False, False], [1, 2, 3, 4]
    first = g.new_game(30.0)
    assert g.phase == "clearing" and _clears(first) == [(0, 1)]
    assert 3 not in g._clear_cells


def test_after_a_halted_knock_the_cube_the_camera_no_longer_sees_is_skipped() -> None:
    g = _over()
    g.on_voice("throw a tantrum", 20.0)
    g.on_arm_done(actions.ArmResult("knock", False, "halted", 3), 22.0)
    g.on_arm_done(actions.ArmResult("retreat", True), 23.0)
    g.observed = ["O", "X", "X", "", "", "X", "", "O", "X"]  # pushed off before the halt
    g.staged_squares, g.free_squares = [True, False, False, False, False], [1, 2, 3, 4]
    first = g.new_game(30.0)
    assert _clears(first) == [(0, 1)] and 3 not in g._clear_cells


# the runner


def test_sim_runner_a_tantrum_knocks_the_cube_off_the_world(no_hardware: None) -> None:
    run, hub = _runner([{"cmd": "voice", "text": "throw a tantrum"}], knock_off=True)
    run.world.board = list(LONG_WIN)
    g = run.game
    g.board, g.observed, g.phase, g.winner = list(LONG_WIN), list(LONG_WIN), "over", "X"
    _steps(run, 1)
    assert run._target_cell == 3 and run._target_square is None  # the mid-move hand guard's target
    assert ("roberto", phrases.KNOCK_LINE, "mad") in hub.lines
    _steps(run, 2)
    assert run.world.board[3] == "" and g.board[3] == "" and g.busy is None and g.phase == "over"


def test_runner_a_long_loss_knocks_it_off_in_sim(no_hardware: None) -> None:
    run, hub = _runner([{"cmd": "set_cell", "cell": 8, "mark": "X"}], knock_off=True)
    g = run.game
    g.board, g.observed, g.phase = list(BEFORE), list(BEFORE), "human"
    run.world.board = list(BEFORE)
    for _ in range(6):
        _steps(run, 1)
        if g.phase == "over" and g.busy is None and g.board[3] == "":
            break
    assert run.world.board[3] == "" and g.board[3] == "" and g.winner == "X"
    assert [t for _, t, _ in hub.lines].count(phrases.KNOCK_LINE) == 1


def test_runner_the_guard_holds_the_knock_until_the_hand_is_gone(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()
    knocks: list[int] = []
    arm.knock_off = lambda cell: knocks.append(cell) or actions.ArmResult("knock", True, cell=cell)
    eye.occluded = True
    _tick(run, t, 6)
    run.game.busy = "knock"
    run.execute(actions.KnockOff(3))
    assert isinstance(run.deferred, actions.KnockOff) and knocks == []
    assert phrases.KNOCK_LINE not in [x for _, x, _ in hub.lines]  # said only when it really starts
    eye.occluded = False
    for _ in range(run.monitor.clear_frames + 4):
        _tick(run, t, 1)
        if run.worker is not None:
            run.worker.join(2.0)
    assert knocks == [3] and run.deferred is None
    assert phrases.KNOCK_LINE in [x for _, x, _ in hub.lines]
