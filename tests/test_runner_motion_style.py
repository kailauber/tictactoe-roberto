"""infra/game/roberto_runner.py: gestures, arm speed, board following, restarts, the board sheet, outcome gestures, address and style, Kokoro speed. Fakes only: no arm, camera, vision or hub."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pytest
from game import actions, board_start, cli, phrases, roberto_game, voices
from game import arm as arm_bridge
from game import runner as web_runner
from runner_fakes import (
    ANNA,
    BAD_SHEET,
    LAB_1125,
    PROF,
    Drive,
    FakeHub,
    FollowEye,
    _after_one_round,
    _camera,
    _eye_runner,
    _finished,
    _ghost_runner,
    _human_turn,
    _idle_seen,
    _job,
    _kokoro,
    _Log,
    _moves,
    _nudge_shift,
    _one_call_nuc,
    _own_threat_on_persons_turn,
    _p,
    _pose,
    _Proc,
    _react_chat,
    _remembered,
    _runner,
    _said,
    _says,
    _speed_runner,
    _steps,
    _stow_of,
    _tick,
    _turn_about,
)

from core import game as G  # noqa: N812


def test_a_forced_retake_needs_the_arm_idle_at_home(no_hardware: None) -> None:
    run, hub, eye, logs, t = _ghost_runner()
    run.game.arm = "halted"  # stopped out there: the frame may show the arm
    hub.cmds.append({"cmd": "board_clear"})
    _tick(run, t, 2)
    assert True not in eye.resets and any("board clear ignored" in s for s in logs)


def test_a_person_appearing_is_greeted_with_a_wave_once() -> None:
    g = roberto_game.RobertoGame()
    g.presence_live = True
    acts = g.on_presence(True, 0.0)
    assert _says(acts) == [phrases.HELLO_LINE] and _moves(acts) == ["wave"]
    g.on_arm_done(actions.ArmResult("gesture", True), 3.0)
    assert g.on_presence(True, 3.5) == []  # still here: no second greeting
    for t in (20.0, 25.0, 30.0):  # a 10 s dropout is no departure
        g.on_presence(False, t)
    assert g.on_presence(True, 30.5) == []


def test_no_arrival_greeting_mid_game_or_with_the_arm_busy() -> None:
    g = _human_turn()
    g.presence_live = True
    acts = g.on_presence(True, 0.0)
    assert _says(acts) == [] and _moves(acts) == []
    g2 = roberto_game.RobertoGame()
    g2.presence_live, g2.busy = True, "clear"
    acts = g2.on_presence(True, 0.0)
    assert _says(acts) == [] and _moves(acts) == []


def test_stepping_away_waves_goodbye_once_and_the_return_is_greeted() -> None:
    g = _idle_seen()
    g.on_presence(False, 100.0)
    assert g.on_presence(False, 110.0) == []  # 10 s: maybe only a dropout
    acts = g.on_presence(False, 100.0 + phrases.ABSENT_NEW_PLAYER_S)
    assert _says(acts) and _says(acts)[0] in [s.format(n="") for s in phrases.BYE_LINES]
    assert _moves(acts) == ["wave"]
    g.on_arm_done(actions.ArmResult("gesture", True), 118.0)
    for t in (120.0, 140.0, 200.0):  # still away: once per departure
        assert g.on_presence(False, t) == []
    back = g.on_presence(True, 210.0)
    assert any(s in phrases.HELLO_LINES for s in _says(back)) and _moves(back) == ["wave"]


def test_stepping_away_mid_game_gets_no_goodbye() -> None:
    """Fetching cubes takes a player out of view: no "Bye!" during a game."""
    g = _idle_seen()
    g.phase = "human"
    g.on_presence(False, 100.0)
    acts = g.on_presence(False, 100.0 + phrases.ABSENT_NEW_PLAYER_S)
    assert _says(acts) == [] and _moves(acts) == []
    assert any(isinstance(a, actions.Log) and "no goodbye" in a.text for a in acts)


def test_no_goodbye_without_anyone_seen() -> None:
    g = roberto_game.RobertoGame()
    g.presence_live = True
    g.on_presence(False, 0.0)
    assert g.on_presence(False, 100.0) == []


def test_a_voice_goodbye_waves_and_the_step_away_does_not_repeat_it() -> None:
    g = _idle_seen()
    acts = g.on_voice("Bye Roberto!", 20.0)
    assert _says(acts)[0] in [s.format(n="") for s in phrases.BYE_LINES] and _moves(acts) == ["wave"]
    assert not any(isinstance(a, actions.Chat) for a in acts)
    g.on_arm_done(actions.ArmResult("gesture", True), 23.0)
    g.on_presence(False, 30.0)
    acts = g.on_presence(False, 30.0 + phrases.ABSENT_NEW_PLAYER_S)
    assert _says(acts) == [] and _moves(acts) == []


def test_a_goodbye_right_after_a_reaction_still_waves() -> None:
    """Shot 15 (desk rehearsal 2026-12-05): "bye" a few seconds after an
    answer's nod kept the line but lost the wave to the reaction cooldown."""
    g = _idle_seen()
    assert _moves(g.answer_gesture("Yes, I'm real.", "Yes, I'm real.", 17.0)) == ["nod"]
    g.on_arm_done(actions.ArmResult("gesture", True), 19.0)
    acts = g.on_voice("bye Roberto", 20.0)  # 3 s after the nod, inside REACT_COOLDOWN_S
    assert _says(acts) and _moves(acts) == ["wave"]
    # The wave counts as a reaction: a sign right after it gets no second gesture.
    g.on_arm_done(actions.ArmResult("gesture", True), 22.0)
    assert _moves(g.answer_gesture("Yes!", "Yes!", 23.0)) == []


def test_a_goodbye_after_a_halt_does_not_wave_until_reset() -> None:
    """the goodbye skips the cooldown, not the fault: after
    a stop the arm stays still (_arm_still: the fault phase)."""
    g = _idle_seen()
    g.phase = "fault"
    acts = g.on_voice("bye Roberto", 20.0)
    assert _says(acts) and _moves(acts) == []
    assert any(isinstance(a, actions.Log) and "not now (fault)" in a.text for a in acts)


def test_a_goodbye_while_the_arm_is_busy_is_said_without_the_wave() -> None:
    g = _idle_seen()
    g.busy = "place"
    acts = g.on_voice("goodbye", 20.0)
    assert _says(acts) and _moves(acts) == []
    assert any(isinstance(a, actions.Log) and "farewell gesture wave skipped" in a.text for a in acts)


@pytest.mark.parametrize(
    ("text", "bye"),
    [
        ("bye", True), ("goodbye roberto", True), ("bye bye", True), ("see you later", True),
        ("see you", True), ("I have to go", True), ("I gotta go now", True), ("I'm leaving.", True),
        ("do I have to go first", False), ("I see you took the centre", False),
        ("I see your cube", False), ("maybe", False),
    ],
)  # fmt: skip
def test_voice_goodbye_words(text: str, bye: bool) -> None:
    assert bool(phrases.VOICE_BYE.search(text.lower())) is bye


def test_a_new_player_bows_when_onboarding_ends() -> None:
    g = roberto_game.RobertoGame(personalize=True)
    acts = g.on_voice("hi", 0.0)
    assert phrases.ONBOARD_LINE in _says(acts) and _moves(acts) == ["wave"]
    g.on_arm_done(actions.ArmResult("gesture", True), 3.0)
    acts = g.on_voice("I'm Anna, a beginner", 6.0)
    assert any(s.startswith("Nice to meet you, Anna") for s in _says(acts)) and _moves(acts) == ["bow"]


def test_the_welcome_bow_waits_for_a_free_arm() -> None:
    g = roberto_game.RobertoGame(personalize=True)
    g.on_voice("hi", 0.0)  # the wave is still running
    acts = g.on_voice("I'm Anna, a beginner", 2.0)
    assert any(s.startswith("Nice to meet you, Anna") for s in _says(acts)) and _moves(acts) == []
    assert any(isinstance(a, actions.Log) and "welcome gesture bow skipped" in a.text for a in acts)


@pytest.mark.parametrize(
    ("text", "quits"),
    [
        ("ragequit", True), ("rage quit", True), ("rage-quit", True), ("I quit", True),
        ("okay, I give up!", True), ("this is quite hard", False), ("never give up", False),
    ],
)  # fmt: skip
def test_voice_ragequit_words(text: str, quits: bool) -> None:
    assert bool(phrases.VOICE_RAGEQUIT.search(text.lower())) is quits


def test_ragequit_outside_a_game_plays_without_cheat_gestures() -> None:
    g = roberto_game.RobertoGame()  # no --cheat-gestures: the voice opt-in is the exception
    acts = g.on_voice("rage quit", 0.0)
    assert _says(acts) == [phrases.RAGEQUIT_LINE] and _moves(acts) == ["ragequit"]
    assert g.phase == "idle" and g.score == {"human": 0, "robot": 0, "draw": 0}


def test_i_give_up_mid_game_is_a_resignation_roberto_wins() -> None:
    d = _p(player=dict(PROF))
    d.g.quiet = False
    d.human(4)
    assert d.g.phase == "human"
    acts = d.g.on_voice("I give up", d.now)
    assert d.g.phase == "over" and d.g.winner == "O" and d.g.winning_line is None
    assert d.g.score["robot"] == PROF["robot_wins"] + 1 and d.g.session_score["robot"] == 1
    assert _remembered(acts)[-1]["robot_wins"] == PROF["robot_wins"] + 1
    assert _says(acts) == [phrases.RESIGN_LINE.format(n=", Anna")] and _moves(acts) == ["celebrate"]  # his win: happy


def test_a_ragequit_while_the_arm_places_says_the_line_and_keeps_the_cube() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.board = "robot", ["X", "", "", "", "", "", "", "", ""]
    g.pending, g.busy, g._step = 4, "place", "place"
    acts = g.on_voice("I quit", 1.0)
    assert _says(acts) == [phrases.RESIGN_LINE.format(n="")] and _moves(acts) == []
    assert any(isinstance(a, actions.Log) and "win gesture skipped" in a.text for a in acts)
    assert g.phase == "over" and g.score["robot"] == 1
    acts = g.on_arm_done(actions.ArmResult("place", True, cell=4), 5.0)
    assert g.board[4] == "O" and g.phase == "over" and g.score["robot"] == 1
    assert "Your turn!" not in _says(acts)


def test_a_ragequit_in_a_fault_ends_the_game_after_reset_arm() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.board, g._fault_from = "fault", ["X", "", "", "", "", "", "", "", ""], "robot"
    acts = g.on_voice("I give up", 1.0)
    assert g.phase == "fault" and g.winner == "O" and _moves(acts) == []
    g.on_command({"cmd": "reset_arm"}, 2.0)
    g.on_arm_done(actions.ArmResult("retreat", True), 3.0)
    assert g.phase == "over" and g.score["robot"] == 1


def test_a_threat_move_shrugs_before_his_move() -> None:
    g = roberto_game.RobertoGame(staged=True)
    g.phase, g.board = "human", ["X", "", "", "", "O", "", "", "", ""]
    acts = g._accept_human(1, 10.0)
    assert _react_chat(acts).fallback in phrases.THREAT_LINES
    assert _moves(acts) == ["shrug"] and not any(isinstance(a, actions.Place) for a in acts)
    assert g.phase == "robot" and g.busy == "gesture"
    acts = g.on_arm_done(actions.ArmResult("gesture", True), 13.0)
    assert [a.cell for a in acts if isinstance(a, actions.Place)] == [2]  # then the block


def test_with_cheat_gestures_a_threat_taunts_and_a_block_shrugs() -> None:
    g = roberto_game.RobertoGame(cheat_gestures=True, staged=True)
    g.phase, g.board = "human", ["X", "", "", "", "O", "", "", "", ""]
    assert _moves(g._accept_human(1, 10.0)) == ["taunt"]
    g2 = roberto_game.RobertoGame(cheat_gestures=True, staged=True)
    g2.phase, g2.board = "human", ["O", "O", "", "X", "", "", "", "", ""]
    assert _moves(g2._accept_human(2, 10.0)) == ["shrug"]
    g3 = roberto_game.RobertoGame(staged=True)  # no --cheat-gestures: never the taunt
    g3.phase, g3.board = "human", ["X", "", "", "", "", "", "O", "O", "X"]
    assert _moves(g3._accept_human(2, 10.0)) == ["shrug"]


def test_a_move_gesture_follows_the_reaction_rules() -> None:
    for why, setup in (
        ("cooldown", lambda g: setattr(g, "_reacted_at", 5.0)),
        ("palm", lambda g: setattr(g, "palm_hold", True)),
        ("no social motion", lambda g: setattr(g, "social_motion", False)),
        ("quiet", lambda g: setattr(g, "quiet", True)),
    ):
        g = roberto_game.RobertoGame(staged=True)
        g.phase, g.board = "human", ["X", "", "", "", "O", "", "", "", ""]
        setup(g)
        acts = g._accept_human(1, 10.0)
        assert "shrug" not in _moves(acts) and "taunt" not in _moves(acts), why


def test_roberto_s_two_in_a_row_nods_once_it_is_the_persons_turn() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.board = "robot", ["O", "", "", "", "X", "", "", "", "X"]
    g.pending, g.busy = 1, "place"
    acts = g.on_arm_done(actions.ArmResult("place", True, cell=1), 20.0)
    ask = _react_chat(acts)
    assert ask.fallback in phrases.MY_THREAT_LINES and "Your turn!" in _says(acts)
    assert _moves(acts) == [] and g.phase == "verify"  # not while the camera checks the cube
    assert _moves(g.tick(20.2)) == []
    g.on_vision(list(g.board), True, True, 20.5)
    assert g.phase == "human"
    assert _moves(g.tick(20.6)) == ["nod"]
    g.on_arm_done(actions.ArmResult("gesture", True), 23.0)
    assert _moves(g.tick(23.5)) == []  # once


def test_roberto_s_fork_celebrates() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.board = "robot", ["O", "X", "X", "", "X", "", "", "", "O"]
    g.pending, g.busy = 6, "place"
    acts = g.on_arm_done(actions.ArmResult("place", True, cell=6), 20.0)
    assert _react_chat(acts).fallback in phrases.MY_FORK_LINES
    g.on_vision(list(g.board), True, True, 20.5)
    assert _moves(g.tick(20.6)) == ["celebrate"]


def test_a_pending_move_gesture_is_dropped_once_the_person_moved() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.board = "robot", ["O", "", "", "", "X", "", "", "", "X"]
    g.pending, g.busy = 1, "place"
    g.on_arm_done(actions.ArmResult("place", True, cell=1), 20.0)
    g.board[2] = "X"  # the person blocked before the gesture could run
    acts = g.tick(20.6)
    assert _moves(acts) == [] and any(isinstance(a, actions.Log) and "move gesture nod dropped" in a.text for a in acts)


def test_the_move_that_ends_the_game_gets_no_move_reaction() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.board = "robot", ["O", "O", "", "X", "X", "", "", "", ""]
    g.pending, g.busy = 2, "place"
    acts = g.on_arm_done(actions.ArmResult("place", True, cell=2), 20.0)
    assert g.phase == "over" and _moves(acts) == ["celebrate"]
    assert not [a for a in acts if isinstance(a, actions.Chat)]
    g2 = roberto_game.RobertoGame(staged=True)
    g2.phase, g2.board = "human", ["X", "X", "", "O", "O", "", "", "", ""]
    acts = g2._accept_human(2, 10.0)
    assert g2.phase == "over" and _moves(acts) == ["mad"]


def test_one_move_reaction_per_turn_under_the_shared_cooldown() -> None:
    g = roberto_game.RobertoGame(staged=True)
    g.phase, g.board = "human", ["X", "", "", "", "O", "", "", "", ""]
    g._accept_human(1, 10.0)
    g.on_arm_done(actions.ArmResult("gesture", True), 12.0)  # then he blocks on 2
    acts = g.on_arm_done(actions.ArmResult("place", True, cell=2), 14.0)  # 4 s later: O 2-4-6 threat
    assert not [a for a in acts if isinstance(a, actions.Chat)]


def test_shake_your_head_plays_the_gentle_no() -> None:
    g = roberto_game.RobertoGame()
    acts = g.on_voice("shake your head", 0.0)
    assert _moves(acts) == ["no"]


def test_i_give_up_with_a_hint_request_asks_for_the_hint() -> None:
    g = _human_turn()
    g.board = ["X", "", "", "", "O", "", "", "", ""]
    acts = g.on_voice("I give up, give me a hint", 0.0)
    assert g.phase == "human" and g.winner is None and _moves(acts) == []


def test_a_ragequit_drops_a_placement_the_guard_holds() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.board = "robot", ["X", "", "", "", "", "", "", "", ""]
    g.pending, g.busy, g._step = 4, "place", "place"
    g.on_voice("I give up", 1.0)
    acts = g.resume_held_place()  # the guard clears
    assert g.phase == "over" and g.busy is None and not any(isinstance(a, actions.Place) for a in acts)


# arm speed by difficulty


@pytest.mark.parametrize(
    ("level", "base", "want"),
    [
        ("easy", 1.0, 0.85), ("normal", 1.0, 1.0), ("hard", 1.0, 1.0),  # hard = normal at full speed
        ("easy", 0.5, 0.425), ("normal", 0.5, 0.5), ("hard", 0.5, 0.575),
        ("perfect", 0.5, 0.575), ("playable", 0.5, 0.5),  # the old level names
    ],
)  # fmt: skip
def test_the_arm_speed_follows_the_difficulty(level: str, base: float, want: float) -> None:
    assert arm_bridge.arm_speed(level, base) == pytest.approx(want)


def test_the_arm_speed_is_clamped_to_the_cap_and_a_floor() -> None:
    assert arm_bridge.arm_speed("hard", 0.95) == 1.0  # never above the speed cap
    assert arm_bridge.SPEED_FLOOR == 0.1
    assert arm_bridge.arm_speed("easy", 0.11) == pytest.approx(0.1)  # 0.0935 raised to the floor
    assert arm_bridge.arm_speed("easy", 0.05) == 0.05  # the floor never above HRI_SPEED_SCALE
    for i in range(1, 101):  # never faster than HRI_SPEED_SCALE allows, except hard's own factor
        base = i / 100
        assert arm_bridge.arm_speed("easy", base) <= base and arm_bridge.arm_speed("normal", base) == pytest.approx(base)
    for i in range(1, 101):  # what UrArm hands run_move, times HRI_SPEED_SCALE there, never over 1
        base = i / 100
        for level in ("easy", "normal", "hard"):
            f = arm_bridge.speed_factor(level, base)
            assert f * base <= 1.0
            assert f * base == pytest.approx(arm_bridge.arm_speed(level, base), abs=1e-9)


@pytest.mark.parametrize("base", ["1.0", "0.5"])
def test_placements_reach_run_move_at_the_difficulty_speed(monkeypatch: pytest.MonkeyPatch, base: str) -> None:
    run, moves, _ = _speed_runner(monkeypatch, base)
    b = float(base)
    for level in ("easy", "normal", "hard"):
        run.game.level = level  # a change between moves counts from the next job
        moves.clear()
        _job(run, actions.Place(4))
        assert moves and {round(s * b, 9) for s in moves} == {round(arm_bridge.arm_speed(level, b), 9)}, level


def test_a_clear_runs_at_the_difficulty_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    run, moves, _ = _speed_runner(monkeypatch, "0.5")
    run.game.level = "hard"
    monkeypatch.setattr(run.game, "recheck_clear", lambda a, now: (a, []))
    _job(run, actions.ClearCube(4, 2))
    assert moves and {round(s * 0.5, 9) for s in moves} == {0.575}


def test_gestures_keep_the_base_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    run, moves, played = _speed_runner(monkeypatch, "0.5")
    run.game.level = "easy"
    _job(run, actions.Place(4))
    _job(run, actions.Gesture("nod"))
    assert played == [1.0]  # gesture.play applies HRI_SPEED_SCALE itself
    run.game.level = "hard"
    _job(run, actions.Gesture("nod"))
    assert played == [1.0, 1.0]


def test_the_place_log_line_names_the_speed(monkeypatch: pytest.MonkeyPatch) -> None:
    run, _, _ = _speed_runner(monkeypatch, "1.0")
    logs: list[str] = []
    run.arm.log = logs.append
    run.game.level = "easy"
    _job(run, actions.Place(4))
    assert any(s.startswith("arm: place on cell 4") and s.endswith("speed 0.85 (easy)") for s in logs), logs


@pytest.mark.parametrize("hand_eye", [(0.3, 0.4, 0.8, 0.5, 2.4), (-0.6, -0.1, 0.5, -1.2, 2.0)])
def test_ur_arm_follows_a_nudge_by_the_camera_delta_whatever_the_hand_eye(hand_eye: tuple) -> None:
    import copy

    import numpy as np

    lab = copy.deepcopy(LAB_1125)
    arm = arm_bridge.UrArm(lab, log=lambda s: None, staging_squares=6)
    cells = [arm.cell_xyz(i) for i in range(9)]
    squares = [arm.staging_spot(i) for i in range(6)]
    yaw = arm.board_yaw()
    centre = arm.t_pendant_board[0][3], arm.t_pendant_board[1][3]
    d = _turn_about(centre, 2.0, 0.021, -0.0214)  # 30 mm and 2 deg in the robot frame
    assert arm.follow_board(_nudge_shift(lab, d, _camera(*hand_eye))) == ""
    for before, after in zip(cells + squares, [arm.cell_xyz(i) for i in range(9)]
                             + [arm.staging_spot(i) for i in range(6)], strict=True):  # fmt: skip
        want = d @ np.array([before[0], before[1], before[2], 1.0])
        assert abs(after[0] - want[0]) < 0.0005 and abs(after[1] - want[1]) < 0.0005
        assert after[2] == before[2]  # Z unchanged
    assert arm.board_yaw() == pytest.approx(yaw + 2.0, abs=0.01)
    # place.py's own reader of the board (clear_plan) moved the same way.
    for before, after in zip(arm_bridge.P.cells(LAB_1125), arm_bridge.P.cells(arm.s), strict=True):
        want = d @ np.array([before[0], before[1], before[2], 1.0])
        assert after == pytest.approx((want[0], want[1], before[2]), abs=1e-6)
    dx, dy, dyaw = arm.board_offset()
    assert (dx, dy) == pytest.approx((0.021, -0.0214), abs=0.0005) and dyaw == pytest.approx(2.0, abs=0.01)
    assert lab == LAB_1125  # lab.json itself is never touched
    assert arm.plan_place(4, 0) and arm.plan_clear(8, 1)  # still planned (reach and envelope)


def test_ur_arm_refuses_an_offset_past_the_cap_and_returns_to_lab_json() -> None:
    from core import board_frame

    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None)
    cell4 = arm.cell_xyz(4)
    assert "101 mm" in arm.follow_board(board_frame.Shift(0.101, 0.0, 0.0, 0.0))
    assert "3.5 deg" in arm.follow_board(board_frame.Shift(0.0, 0.0, 0.061, 0.0))
    assert arm.cell_xyz(4) == cell4 and arm.board_offset() == (0.0, 0.0, 0.0)
    assert arm.follow_board(board_frame.Shift(0.04, 0.0, 0.0, 0.0)) == ""
    assert arm.cell_xyz(4) != cell4
    assert arm.follow_board(board_frame.Shift(0.0, 0.0, 0.0, 0.0)) == ""  # the total, not a step
    assert arm.cell_xyz(4) == pytest.approx(cell4, abs=1e-12)
    assert (phrases.BOARD_FOLLOW_MAX_M, phrases.BOARD_FOLLOW_MAX_YAW_DEG) == (0.100, 3.0)


def test_the_runner_caps_match_the_camera_caps() -> None:
    from game import vision_state as vs

    assert (vs.FOLLOW_MAX_M, vs.FOLLOW_FAR_M) == (0.060, 0.100)
    assert phrases.BOARD_FOLLOW_MAX_M == vs.FOLLOW_FAR_M  # the arm's hard cap: the far follow and --board-where-seen
    assert phrases.BOARD_FOLLOW_MAX_YAW_DEG == vs.FOLLOW_MAX_YAW_DEG
    assert cli.build_parser().parse_args(["--no-arm", "--follow-board-far"]).follow_board_far
    with pytest.raises(SystemExit, match="not with --no-follow-board"):
        cli.main(["--no-arm", "--follow-board-far", "--no-follow-board"])


def test_the_runner_moves_the_arm_targets_when_the_camera_follows(no_hardware: None) -> None:
    from core import board_frame, safety

    t, logs = [100.0], []
    hub, eye = FakeHub([]), FollowEye()
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None)
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm,
        vision=eye, grab=lambda: "frame", clock=lambda: t[0], log=logs.append,
        monitor=safety.Monitor(("micro",)),
    )  # fmt: skip
    run.vision.follow_check = run.follow_board
    _tick(run, t, 8)
    assert eye.ok[-1] is True  # idle at home, the guard clear
    assert hub.states[-1]["board_offset"] is None
    cell4 = arm.cell_xyz(4)
    eye.nudge = board_frame.Shift(0.03, 0.0, 0.0, 0.0)
    _tick(run, t, 1)
    assert arm.cell_xyz(4) != cell4
    moved = ((arm.cell_xyz(4)[0] - cell4[0]) ** 2 + (arm.cell_xyz(4)[1] - cell4[1]) ** 2) ** 0.5
    assert moved == pytest.approx(0.03, abs=1e-6) and arm.cell_xyz(4)[2] == cell4[2]
    line = next(s for s in logs if s.startswith("board followed:"))
    assert "30.0 mm" in line and "Z unchanged" in line and "robot frame" in line
    off = hub.states[-1]["board_offset"]
    assert off["mm"] == pytest.approx(30.0) and off["count"] == 1 and off["deg"] == pytest.approx(0.0)
    assert off["arm_dx_mm"] ** 2 + off["arm_dy_mm"] ** 2 == pytest.approx(900.0, abs=3.0)


def test_the_follow_waits_while_the_arm_works(no_hardware: None) -> None:
    from core import board_frame

    run, hub, _, arm, t = _eye_runner()
    eye = FollowEye()
    run.vision = eye
    eye.follow_check = run.follow_board
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 6)
    eye.board[4] = "X"
    _tick(run, t, 1)
    assert run.moving()
    eye.nudge = board_frame.Shift(0.03, 0.0, 0.0, 0.0)
    _tick(run, t, 3)
    assert eye.ok[-3:] == [False] * 3 and eye.total is None  # never during a job
    assert "not idle at home" in run.follow_board(eye.nudge)
    run.worker.join(3.0)  # the placement ends by itself
    _tick(run, t, 1)
    eye.board[run.game._last_placed] = "O"
    _tick(run, t, 3)
    assert eye.ok[-1] is True and eye.total is not None  # followed between the jobs


def test_a_shifting_board_reads_nothing_and_starts_nothing(no_hardware: None) -> None:
    run, hub, _, arm, t = _eye_runner()
    eye = FollowEye()
    run.vision = eye
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 6)
    eye.shifting = True  # the cards are off in these frames, before any debounce
    eye.board[4] = "X"
    _tick(run, t, 5)
    assert run.game.board[4] == "" and not run.moving() and arm.scales == []
    assert _said(hub, phrases.BOARD_MOVED_LINE) == 0 and run.game.board_settling
    eye.shifting = False
    _tick(run, t, 3)
    assert run.game.board[4] == "X" and run.moving()
    arm.stop.set()
    run.worker.join(2.0)


def test_a_settling_board_holds_the_gate() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True), staged=False)
    d.start()
    d.human(4)
    assert d.g.phase == "waiting_cube" and d.places == []
    d.g.board_settling = True
    d.staged = True
    d.see()
    d.see()
    assert d.places == []
    d.g.board_settling = False
    d.see()
    assert len(d.places) == 1


def test_no_follow_board_flag() -> None:
    assert cli.build_parser().parse_args(["--no-arm", "--no-follow-board"]).no_follow_board
    assert not cli.build_parser().parse_args(["--no-arm"]).no_follow_board


def test_no_gesture_of_any_kind_with_a_cube_in_the_gripper(no_hardware: None) -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.holding = "over", True
    assert _moves(g._gesture("nod")) == []
    assert "gripper" in g._arm_still()
    assert _moves(g.answer_gesture("Yes.", "Yes.", 20.0)) == []
    assert _moves(g.on_voice("show me happy", 21.0)) == []
    assert _moves(g.on_voice("hello", 22.0)) == []
    run, _ = _runner([])
    run.game.holding, run.game.busy = True, "gesture"
    run.execute(actions.Gesture("wave"))
    assert run.worker is None and run.game.busy is None


def test_a_resign_with_a_held_cube_puts_it_away_before_the_win_gesture() -> None:
    g = roberto_game.RobertoGame()
    g.board = ["X", "", "", "", "", "", "", "", ""]
    g.phase, g.pending, g.busy = "robot", 4, "place"
    g.on_arm_done(actions.ArmResult("place", False, "move: the arm did not arrive", cell=4, holding=True), 1.0)
    g.on_command({"cmd": "reset_arm"}, 2.0)
    g.palm_hold = True  # the gate waits with the cube in the gripper, the arm home
    g.on_arm_done(actions.ArmResult("retreat", True, holding=True), 3.0)
    assert g.phase == "robot" and g.holding and not g.busy
    acts = g.on_voice("I give up", 4.0)
    assert _says(acts) == [phrases.RESIGN_LINE.format(n="")] and _moves(acts) == []  # the line at once
    assert g.phase == "over" and g.score["robot"] == 1
    g.palm_hold = False
    assert not [a for a in g.tick(4.5) if isinstance(a, actions.ClearCube)]  # a fresh frame first
    g.on_vision(list(g.board), True, True, 5.0)
    stow = _stow_of(g.tick(5.1))
    assert stow.square == 0 and g.busy == "clear" and _moves(g.tick(5.2)) == []
    acts = g.on_arm_done(actions.ArmResult("clear", True, cell=actions.STOW_CELL, square=0), 15.0)
    assert not g.holding and _moves(acts) == ["celebrate"] and g.phase == "over"
    g.on_arm_done(actions.ArmResult("gesture", True), 18.0)
    g.on_vision(list(g.board), True, True, 18.5)
    assert not [a for a in g.tick(18.6) if isinstance(a, actions.ClearCube)]  # once


def test_a_resign_in_a_fault_with_a_held_cube_puts_it_away_after_reset_arm() -> None:
    g = roberto_game.RobertoGame()
    g.board = ["X", "", "", "", "", "", "", "", ""]
    g.phase, g._fault_from, g.holding = "fault", "robot", True
    acts = g.on_voice("I give up", 1.0)
    assert _says(acts) == [phrases.RESIGN_LINE.format(n="")] and _moves(acts) == []
    g.on_command({"cmd": "reset_arm"}, 2.0)
    g.on_arm_done(actions.ArmResult("retreat", True, holding=True), 3.0)
    assert g.phase == "over" and g.holding
    g.on_vision(list(g.board), True, True, 3.5)
    _stow_of(g.tick(3.6))
    acts = g.on_arm_done(actions.ArmResult("clear", True, cell=actions.STOW_CELL, square=0), 13.0)
    assert _moves(acts) == ["celebrate"] and not g.holding


def test_a_held_cube_with_no_free_square_waits_and_asks_once() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.holding, g._stray, g.free_squares = "over", True, True, []
    g.staged_squares = [True]
    assert _says(g.tick(1.0)) == [phrases.CLEAR_HELD_LINE]
    assert g.tick(2.0) == [] and not g.busy
    g.free_squares = [0]
    assert _stow_of(g.tick(3.0)).square == 0


def test_a_failed_stow_is_a_fault_and_goes_on_after_reset_arm() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.holding, g._stray = "over", True, True
    _stow_of(g.tick(1.0))
    acts = g.on_arm_done(actions.ArmResult("clear", False, "move: refused", cell=actions.STOW_CELL, holding=True, square=0), 5.0)
    assert g.phase == "fault" and "say continue" in " ".join(_says(acts))
    g.on_command({"cmd": "reset_arm"}, 6.0)
    g.on_arm_done(actions.ArmResult("retreat", True, holding=True), 7.0)
    assert g.phase == "over"
    g.on_vision(list(g.board), True, True, 7.5)
    _stow_of(g.tick(7.6))


def test_new_game_puts_a_held_cube_away_first_then_clears_the_cells() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.winner, g.holding = "over", "O", True
    g.board = ["O", "X", "", "", "O", "X", "", "X", ""]
    g.observed = list(g.board)
    g.staged_squares, g.free_squares = [False, False, False], [0, 1, 2]
    acts = g.new_game(10.0)
    assert phrases.CLEAR_MINE_LINE in _says(acts)
    stow = _stow_of(acts)  # its own step, before any cell
    assert [a for a in acts if isinstance(a, actions.ClearCube)] == [stow] and g._clear_cells == [0, 4]
    g.on_arm_done(actions.ArmResult("clear", True, cell=actions.STOW_CELL, square=stow.square), 20.0)
    assert g._clear_cells == [0, 4] and not g.holding
    g.free_squares = [1, 2]
    g.on_vision(list(g.observed), True, True, 20.5)
    clears = [a for a in g.tick(20.6) if isinstance(a, actions.ClearCube)]
    assert clears == [actions.ClearCube(0, 1)]


def test_new_game_with_a_held_cube_and_a_clear_board_starts_after_the_stow() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.holding = "over", True
    g.observed = G.empty_board()
    acts = g.new_game(10.0)
    _stow_of(acts)
    assert g.phase != "human"
    g.on_arm_done(actions.ArmResult("clear", True, cell=actions.STOW_CELL, square=0), 20.0)
    g.on_vision(G.empty_board(), True, True, 20.5)
    g.tick(20.6)
    assert g.phase == "human"


def test_the_sim_world_keeps_its_cells_when_a_held_cube_is_put_away(no_hardware: None) -> None:
    run, _ = _runner([])
    run.world.board[8] = "O"
    run.game.phase, run.game.holding, run.game._stray = "over", True, True
    _steps(run, 4)
    assert run.world.board[8] == "O" and not run.game.holding


def test_ur_arm_puts_a_held_cube_away_and_refuses_without_one(monkeypatch: pytest.MonkeyPatch) -> None:
    logs: list[str] = []
    arm = arm_bridge.UrArm(LAB_1125, log=logs.append, staging_squares=5)
    _one_call_nuc(monkeypatch)
    r = arm.clear(actions.STOW_CELL, 2)
    assert not r.ok and r.skip  # nothing in the gripper: nothing to put away, no plan for "cell -1"
    arm.holding = True
    assert arm.clear(actions.STOW_CELL, 2).ok and not arm.holding
    assert any("the cube in the gripper to Square 3" in s for s in logs), logs


def test_giving_up_tidying_with_a_cube_held_puts_it_away_on_its_own() -> None:
    g = _finished()
    g.new_game(10.0)
    assert g.phase == "clearing"
    g.phase, g._fault_from, g.holding, g.busy = "fault", "clearing", True, None
    g.new_game(12.0)  # gives up tidying: the person puts the rest away
    assert g.phase == "idle" and g._clear_cells == []
    g.on_vision(list(g.observed), True, True, 12.5)
    _stow_of(g.tick(12.6))


def test_a_new_game_waiting_on_a_held_cube_logs_it_once() -> None:
    g = roberto_game.RobertoGame()
    g.phase, g.holding, g.free_squares = "over", True, []
    g.staged_squares = [True]
    g.new_game(10.0)
    logs = []
    for i in range(5):
        logs += [a.text for a in g.on_vision(G.empty_board(), True, True, 11.0 + i) if isinstance(a, actions.Log)]
    assert len([s for s in logs if s.startswith("new game waits")]) <= 1, logs


@pytest.mark.parametrize(
    ("text", "resigns"),
    [
        ("should i give up?", False), ("why would i give up", False), ("i quit that strategy", False),
        ("don't rage quit on me", False), ("i quit smoking last year", False), ("do i give up now?", False),
        ("if i give up you win", False), ("i won't quit", False), ("never i give up", False),
        ("I give up!", True), ("ok I quit", True), ("rage quit", True), ("I give up, you win", True),
        ("fine, I quit this game", True), ("I give up already", True), ("i quit roberto", True),
        ("ragequit now!", True),
    ],
)  # fmt: skip
def test_only_a_real_resignation_ends_the_game(text: str, resigns: bool) -> None:
    g = _human_turn()
    g.board = ["X", "", "", "", "O", "", "", "", ""]
    g.on_voice(text, 0.0)
    assert (g.phase == "over" and g.winner == "O") is resigns
    assert phrases.ragequit_heard(text.lower()) is resigns


@pytest.mark.parametrize(
    ("text", "bye"),
    [
        ("see you lose", False), ("bye the way", False), ("see you're going down", False),
        ("see, you're going down", False), ("you can't see you are losing", False),
        ("see you!", True), ("see ya, roberto", True), ("see you later", True), ("bye", True),
        ("bye bye roberto", True), ("goodbye", True),
    ],
)  # fmt: skip
def test_goodbye_words_do_not_fire_mid_sentence(text: str, bye: bool) -> None:
    assert bool(phrases.VOICE_BYE.search(text.lower())) is bye


def test_a_reaction_tag_gesture_drops_the_queued_move_gesture() -> None:
    g, ask = _own_threat_on_persons_turn()
    acts = g.on_react_reply("Two in a row, watch out! [GESTURE: wave]", ask, 21.0)
    assert _moves(acts) == ["wave"]
    g.on_arm_done(actions.ArmResult("gesture", True), 24.0)
    assert _moves(g.tick(24.5)) == []  # one move-related gesture this turn


def test_a_played_move_gesture_skips_the_reaction_tag() -> None:
    g, ask = _own_threat_on_persons_turn()
    assert _moves(g.tick(20.6)) == ["nod"]
    g.on_arm_done(actions.ArmResult("gesture", True), 23.0)
    acts = g.on_react_reply("Two in a row, watch out! [GESTURE: wave]", ask, 23.5)
    assert _moves(acts) == [] and "Two in a row, watch out!" in _says(acts)
    assert any(isinstance(a, actions.Log) and "one move gesture a turn" in a.text for a in acts)


@pytest.mark.parametrize("wait", ["_wait_stock", "_wait_clear"])
def test_no_arrival_greeting_while_new_game_waits_for_the_board_or_cubes(wait: str) -> None:
    g = roberto_game.RobertoGame(personalize=True)
    g.presence_live = True
    setattr(g, wait, True)
    acts = g.on_presence(True, 0.0)
    assert _says(acts) == [] and _moves(acts) == [] and not g._onboarding
    assert any(isinstance(a, actions.Log) and "not greeted" in a.text for a in acts)


def test_no_follow_file_takes_the_board_as_at_lab_json_and_writes_it(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    bs = board_start.board_start(_pose(), path, follow=True, at_lab=False)
    assert bs.total.distance == 0.0 and bs.t_lab == bs.t_now == _pose()
    assert "lab.json place" in bs.note
    saved = board_start.load_board_follow(path)
    assert saved["lab_pose"] == _pose() and saved["last_pose"] == _pose()


def test_back_on_the_tape_is_offset_zero(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose(0.03))
    bs = board_start.board_start(_pose(0.0012, -0.001, 0.2), path, follow=True, at_lab=False)
    assert bs.total.distance == 0.0 and bs.t_now == _pose()  # the saved lab pose
    assert "back on its lab.json place" in bs.note
    assert board_start.load_board_follow(path)["last_pose"] == _pose()  # the offset is gone


def test_where_it_was_last_followed_restores_the_offset(tmp_path: Path) -> None:
    import math

    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose(0.03, 0.0, 1.0))
    bs = board_start.board_start(_pose(0.031, 0.001, 1.1), path, follow=True, at_lab=False)
    assert bs.total.distance == pytest.approx(0.03, abs=1e-9)
    assert math.degrees(bs.total.dyaw) == pytest.approx(1.0, abs=1e-6)
    assert bs.t_lab == _pose() and bs.t_now == _pose(0.03, 0.0, 1.0)
    assert "restored" in bs.note and "30.0 mm" in bs.note
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None)
    cell4 = arm.cell_xyz(4)
    assert board_start.restore_board_offset(arm, bs) == ""
    moved = math.dist(arm.cell_xyz(4)[:2], cell4[:2])
    assert moved == pytest.approx(math.dist((0, 0), (0.03, 0.06 * math.radians(1.0))), abs=0.002)
    with pytest.raises(SystemExit, match=r"the board is 31 mm from its lab.json place; put it back on the tape"):
        board_start.board_start(_pose(0.031, 0.001, 1.1), path, follow=False, at_lab=False)


def test_anywhere_else_refuses_to_start_and_names_both_distances(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose(0.03))
    for follow in (True, False):
        with pytest.raises(SystemExit) as e:
            board_start.board_start(_pose(0.015), path, follow=follow, at_lab=False)
        msg = str(e.value)
        assert "15 mm from its lab.json place" in msg and "15 mm from where it was last followed" in msg
        assert "put the board back on the tape (plain start), or start with --board-where-seen" in msg
        assert "--board-at-lab --board-checked" in msg
    assert board_start.load_board_follow(path)["last_pose"] == _pose(0.03)  # untouched


def test_a_shift_that_puts_a_target_out_of_reach_is_refused_and_nothing_moves() -> None:
    from core import board_frame

    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None)
    cell6 = arm.cell_xyz(6)
    why = arm.follow_board(board_frame.Shift(-0.1, 0.0, 0.0, 0.0))  # toward -X: cell 6 past the 0.45 m reach
    assert "out of the arm's reach" in why and "cell 6" in why
    assert arm.cell_xyz(6) == cell6 and arm.board_offset() == (0.0, 0.0, 0.0)
    assert arm.follow_board(board_frame.Shift(0.1, 0.0, 0.0, 0.0)) == ""  # 100 mm the other way: in reach
    assert arm.reach_why(arm.s) == ("", "")


def test_reach_why_stays_inside_its_time_budget() -> None:
    """Every follow and lab_start's reach table call it: all nine cells and
    five squares solved (the slowest, in-reach case) in under 0.5 s."""
    import time

    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    took = []
    for _ in range(3):  # best of three: a busy machine must not fail it
        t0 = time.perf_counter()
        assert arm.reach_why(arm.s) == ("", "")
        took.append(time.perf_counter() - t0)
    assert min(took) < 0.5, took


# lab.json on 2026-12-05: the 11-25 touch-offs with the probed heights.
LAB_1205 = {
    **LAB_1125,
    "cell_z": [-0.016914, -0.01692, -0.016853, -0.016887, -0.016995, -0.016659, -0.01678, -0.016803, -0.016034],
    "staging_z": [-0.017235, -0.017289, -0.017202, -0.017328, -0.016916, -0.016846],
}


@pytest.mark.parametrize("mm", [2, 20])
def test_reach_is_not_refused_at_an_isolated_point(mm: int) -> None:
    """lab_start's table: from the seed alone the IK
    missed cell 1's contact at 2 mm and cell 8's at 20 mm toward 225 deg, while
    43 mm passed. Solved as a plan goes (carry from home, contact from the
    carry), the refusal starts only where the reach really ends."""
    import math

    from core import board_frame

    arm = arm_bridge.UrArm(LAB_1205, log=lambda s: None, staging_squares=5)
    a = math.radians(225)
    assert arm.board_at(board_frame.Shift(mm / 1000 * math.cos(a), mm / 1000 * math.sin(a), 0.0, 0.0)).why == ""


def test_a_shift_reach_accepts_also_plans_with_the_runtime_planner() -> None:
    """the reach check seeds as a plan goes (home, then the
    carry height); every board it accepts must also plan every placement
    from every square in use with the real planner (pick_and_place)."""
    import math

    from core import board_frame

    a = math.radians(225)
    for mm in (2, 20, 43):
        arm = arm_bridge.UrArm(LAB_1205, log=lambda s: None, staging_squares=5)
        assert arm.follow_board(board_frame.Shift(mm / 1000 * math.cos(a), mm / 1000 * math.sin(a), 0.0, 0.0)) == ""
        for cell in range(9):
            assert arm.plan_place(cell, cell % 5), (mm, cell)  # raises PlanError when it cannot


def test_a_staging_square_can_be_the_first_target_out_of_reach() -> None:
    """Toward the base Square 1 comes inside the 0.18 m minimum reach while
    every cell is still playable: refused by the square, nothing moves."""
    import math

    from core import board_frame

    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    a, d = math.radians(120), 0.085
    shift = board_frame.Shift(d * math.cos(a), d * math.sin(a), 0.0, 0.0)
    at = arm.board_at(shift)
    why = at.why
    assert at.s is None and at.target == "Square 1" and why.startswith("Square 1 would be out of the arm's reach")
    assert arm.follow_board(shift) == why and arm.board_offset() == (0.0, 0.0, 0.0)
    m = next(m for m in board_start.reach_margins(arm, 120) if m.deg == 120)
    assert m.target == "Square 1" and 0.07 < m.metres < 0.085


def _lifted(dx: float, dz: float = 0.0, tilt_deg: float = 0.0) -> list:
    """_pose(dx) raised dz along the board normal and tilted about its x axis:
    what a bumped camera shows (a slid board shows neither)."""
    import math

    import numpy as np

    a = math.radians(tilt_deg)
    m = np.eye(4)
    m[1:3, 1:3] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    m[2, 3] = dz
    return (np.array(_pose(dx)) @ m).tolist()


@pytest.mark.parametrize(("dz", "tilt", "ok"), [(0.004, 1.5, True), (0.006, 0.0, False), (0.0, 2.5, False)])
def test_board_where_seen_refuses_a_pose_a_bumped_camera_gives(tmp_path: Path, dz: float, tilt: float, ok: bool) -> None:
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose())
    if ok:
        bs = board_start.board_start(_lifted(0.05, dz, tilt), path, follow=True, at_lab=False, where_seen=True)
        assert "(tilt 1.5 deg, height +4.0 mm against it)" in bs.note
        return
    with pytest.raises(SystemExit) as e:
        board_start.board_start(_lifted(0.05, dz, tilt), path, follow=True, at_lab=False, where_seen=True)
    assert "the camera was moved or re-mounted" in str(e.value) and "--board-checked" in str(e.value)
    assert "(limits 2 deg, 5 mm)" in str(e.value)


def test_board_where_seen_starts_from_the_camera_inside_the_caps(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose())
    bs = board_start.board_start(_pose(0.08, 0.0, 1.0), path, follow=True, at_lab=False, where_seen=True)
    assert bs.total.distance == pytest.approx(0.08, abs=1e-9) and bs.t_now == _pose(0.08, 0.0, 1.0)
    assert "--board-where-seen" in bs.note and bs.save_after_restore
    assert board_start.load_board_follow(path)["last_pose"] == _pose()  # saved only once the arm took it (main)
    with pytest.raises(SystemExit, match="limit 100 mm"):
        board_start.board_start(_pose(0.12), path, follow=True, at_lab=False, where_seen=True)
    with pytest.raises(SystemExit, match="--board-where-seen if the board moved"):
        board_start.board_start(_pose(0.05), path, follow=True, at_lab=False)  # without the flag: still refused
    assert cli.build_parser().parse_args(["--no-arm", "--board-where-seen"]).board_where_seen
    with pytest.raises(SystemExit):  # the camera moved and the board moved: never both
        cli.build_parser().parse_args(["--no-arm", "--board-where-seen", "--board-at-lab"])
    with pytest.raises(SystemExit, match="not with --no-follow-board"):
        cli.main(["--no-arm", "--board-where-seen", "--no-follow-board"])


def test_board_at_lab_trusts_the_board_and_rewrites_the_file(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose(0.03))
    with pytest.raises(SystemExit, match="the sheet slid"):  # an unmoved camera: board_at_lab_why
        board_start.board_start(_pose(0.015), path, follow=True, at_lab=True)
    bs = board_start.board_start(_pose(0.015), path, follow=True, at_lab=True, checked=True)
    assert bs.total.distance == 0.0 and bs.t_lab == _pose(0.015)
    assert board_start.load_board_follow(path)["lab_pose"] == _pose(0.015)
    assert cli.build_parser().parse_args(["--no-arm", "--board-at-lab"]).board_at_lab
    assert not cli.build_parser().parse_args(["--no-arm"]).board_at_lab


def test_a_broken_follow_file_refuses_to_start(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    path.write_text("{not json")
    with pytest.raises(SystemExit, match="--board-at-lab"):
        board_start.board_start(_pose(), path, follow=True, at_lab=False)


def test_the_follow_file_path_comes_from_the_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setenv("HRI_BOARD_FOLLOW", str(tmp_path / "x.json"))
    assert board_start.board_follow_path() == tmp_path / "x.json"
    monkeypatch.delenv("HRI_BOARD_FOLLOW")
    assert board_start.board_follow_path() == phrases.HRI / "board_follow.json"


def test_every_follow_is_written_atomically_and_the_offset_said_at_exit(no_hardware: None, tmp_path: Path) -> None:
    from core import board_frame, safety

    t, logs = [100.0], []
    hub, eye = FakeHub([]), FollowEye()
    eye.poses = (_pose(), _pose())
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None)
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm,
        vision=eye, grab=lambda: "frame", clock=lambda: t[0], log=logs.append,
        monitor=safety.Monitor(("micro",)), board_store=tmp_path / "board_follow.json",
    )  # fmt: skip
    eye.follow_check = run.follow_board
    _tick(run, t, 8)
    assert "0.0 mm" in run.board_offset_line()
    eye.nudge = board_frame.Shift(0.03, 0.0, 0.0, 0.0)
    eye.poses = (_pose(), _pose(0.03))
    _tick(run, t, 1)
    saved = board_start.load_board_follow(tmp_path / "board_follow.json")
    assert saved["lab_pose"] == _pose() and saved["last_pose"] == _pose(0.03)
    assert saved["total"]["mm"] == pytest.approx(30.0, abs=0.05)
    assert not list(tmp_path.glob("*.tmp"))  # replaced, not left half-written
    line = run.board_offset_line()
    assert line.startswith("board offset at exit:") and "30.0 mm" in line


# the board sheet (HRI_BOARD)


def test_the_start_up_line_names_the_board_sheet(monkeypatch: pytest.MonkeyPatch) -> None:
    assert board_start.board_sheet_line() == "board: v2 sheet, markers 60 mm (HRI_BOARD)"
    monkeypatch.setenv("HRI_BOARD", "casino")
    assert board_start.board_sheet_line() == "board: casino sheet, markers 27 mm (HRI_BOARD)"
    monkeypatch.setenv("HRI_BOARD", "felt")
    with pytest.raises(SystemExit) as e:
        board_start.board_sheet_line()
    assert e.value.code == 2


def test_a_bad_hri_board_stops_the_runner_at_once_with_one_line(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.setenv("HRI_BOARD", "felt")
    with pytest.raises(SystemExit) as e:
        cli.main(["--sim"])
    assert e.value.code == 2
    out = capsys.readouterr()
    assert out.err == BAD_SHEET and out.out == ""


def test_the_follow_file_records_the_board_sheet(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    monkeypatch.setenv("HRI_BOARD", "casino")
    board_start.board_start(_pose(), path, follow=True, at_lab=False)
    assert board_start.load_board_follow(path)["board"] == "casino"
    board_start.save_board_follow(path, _pose(), _pose(0.03))
    assert board_start.load_board_follow(path)["board"] == "casino"
    bs = board_start.board_start(_pose(), path, follow=True, at_lab=False)  # same sheet: as before
    assert bs.total.distance == 0.0


def test_a_changed_board_sheet_refuses_to_start_until_board_at_lab(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose())  # written with the v2 sheet
    monkeypatch.setenv("HRI_BOARD", "casino")
    msg = (
        f"the board sheet changed (v2 -> casino): {board_start.REMOUNT_STEPS}"
    )
    for follow in (True, False):
        with pytest.raises(SystemExit) as e:
            board_start.board_start(_pose(), path, follow=follow, at_lab=False)
        assert str(e.value) == msg
    assert board_start.load_board_follow(path)["board"] == "v2"  # untouched
    with pytest.raises(SystemExit, match="a new sheet"):  # nothing shows the new sheet is under the arm
        board_start.board_start(_pose(0.001), path, follow=True, at_lab=True)
    bs = board_start.board_start(_pose(0.001), path, follow=True, at_lab=True, checked=True)
    assert bs.t_lab == _pose(0.001)
    assert board_start.load_board_follow(path)["board"] == "casino"
    monkeypatch.delenv("HRI_BOARD")
    with pytest.raises(SystemExit, match=r"\(casino -> v2\)"):
        board_start.board_start(_pose(0.001), path, follow=True, at_lab=False)


def test_a_follow_file_from_before_the_sheet_was_recorded_counts_as_v2(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    import json

    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose())
    old = json.loads(path.read_text())
    del old["board"]
    path.write_text(json.dumps(old))
    assert board_start.board_start(_pose(), path, follow=True, at_lab=False).total.distance == 0.0
    monkeypatch.setenv("HRI_BOARD", "casino")
    with pytest.raises(SystemExit, match=r"\(v2 -> casino\)"):
        board_start.board_start(_pose(), path, follow=True, at_lab=False)


def test_the_casino_sheet_refuses_more_than_its_five_staging_spots(monkeypatch: pytest.MonkeyPatch) -> None:
    assert board_start.check_staging_squares(6) == 6  # v2 prints six
    monkeypatch.setenv("HRI_BOARD", "casino")
    assert board_start.check_staging_squares(5) == 5
    with pytest.raises(SystemExit) as e:
        board_start.check_staging_squares(6)
    assert str(e.value) == "--staging-squares 6: the casino sheet has 5 staging spots"


def test_the_runner_stops_the_whisper_server_lab_start_handed_it() -> None:
    import signal

    killed: list[tuple[int, int]] = []
    voices.stop_lab_whisper({"HRI_WHISPER_PID": "4242"}, kill=lambda pid, sig: killed.append((pid, sig)))
    voices.stop_lab_whisper({}, kill=lambda pid, sig: killed.append((pid, sig)))  # not started by lab_start
    voices.stop_lab_whisper({"HRI_WHISPER_PID": "junk"}, kill=lambda pid, sig: killed.append((pid, sig)))

    def gone(pid: int, sig: int) -> None:
        raise ProcessLookupError

    voices.stop_lab_whisper({"HRI_WHISPER_PID": "4242"}, kill=gone)  # already gone: no error
    assert killed == [(4242, signal.SIGTERM)]


# varied outcome gestures


def test_outcome_gestures_vary_game_to_game_and_never_repeat() -> None:
    g = roberto_game.RobertoGame()
    for winner, board, pool in (
        ("O", ["O", "O", "O", "X", "X", "", "", "", ""], {"celebrate", "taunt", "nod"}),
        ("X", ["X", "X", "X", "O", "O", "", "", "", ""], {"mad", "ragequit", "shake"}),
        ("draw", ["X", "O", "X", "X", "O", "O", "O", "X", "X"], {"bow", "shrug", "nod"}),
    ):
        got: list[str] = []
        for k in range(8):
            g.phase, g.board = "robot", list(board)
            got += _moves(g._maybe_over(float(k)))
            assert g.winner == winner
            g.on_arm_done(actions.ArmResult("gesture", True), float(k))
        assert len(got) == 8 and set(got) <= pool, (winner, got)  # gentle only without --cheat-gestures
        assert all(a != b for a, b in zip(got, got[1:], strict=False)), got
    assert roberto_game.RobertoGame()._maybe_over(0.0) is None


def test_bold_outcome_gestures_only_with_cheat_gestures() -> None:
    g = roberto_game.RobertoGame(cheat_gestures=True)
    seen = set()
    for _ in range(30):
        acts = g._outcome("robot_won")
        seen |= set(_moves(acts))
        g.on_arm_done(actions.ArmResult("gesture", True), 0.0)
    assert "taunt" in seen
    plain = roberto_game.RobertoGame()
    assert plain._outcome("cheat") == [] and plain._outcome("illegal") == []


def test_not_your_turn_never_moves_the_arm() -> None:
    for flag, want in ((False, []), (True, [])):  # the hand is most likely still at the board
        d = _after_one_round(cheat_gestures=flag)
        n = len(d.gestures)
        d.g.phase = "robot"  # Roberto's turn: a red X now is out of turn
        from types import SimpleNamespace

        c = G.legal_moves(d.g.board)[0]
        d.handle(d.g._anomaly(SimpleNamespace(kind="VALID_MOVE", cell=c, cells=(c,)), d.now))
        assert d.gestures[n:] == want, flag


# self-declared form of address and style
#: no age or gender guessing from the face; the player says how
# to be addressed and which style they want. Calm only ever slows the arm.


@pytest.mark.parametrize(
    ("said", "title"),
    [("call me sir", "Sir"), ("Please call me Madam.", "Madam"), ("you can call me ma'am", "Madam"),
     ("call me miss", "Miss"), ("address me as mister", "Mister"), ("call me Mrs", "Mrs")],
)  # fmt: skip
def test_a_title_the_person_asks_for_is_used_and_remembered(said: str, title: str) -> None:
    g = roberto_game.RobertoGame(personalize=True, player=dict(ANNA))
    acts = g.on_voice(said, 1.0)
    assert g.address == title and g.name == "Anna"  # the name stays
    assert any(title in s for s in _says(acts))
    assert g._n() == f", {title}"
    assert g.profile()["address"] == title
    assert any(isinstance(a, actions.Remember) and a.profile["address"] == title for a in acts)
    assert f"Address them as: {title}" in g.live_state()


def test_no_title_goes_back_to_the_name_and_call_me_a_name_still_renames() -> None:
    g = roberto_game.RobertoGame(personalize=True, player=dict(ANNA))
    g.on_voice("call me sir", 1.0)
    g.on_voice("just call me by my name", 2.0)
    assert g.address == "" and g._n() == ", Anna"
    g.on_voice("call me Lena", 3.0)
    assert g.name == "Lena" and g.address == ""


@pytest.mark.parametrize(
    ("said", "style"),
    [("keep it calm please", "calm"), ("can you talk more slowly", "calm"), ("calm style", "calm"),
     ("make it fun", "fun"), ("be more fun", "fun"), ("fun mode please", "fun"),
     ("normal style", "normal")],
)  # fmt: skip
def test_a_style_the_person_asks_for_is_set_said_and_remembered(said: str, style: str) -> None:
    g = roberto_game.RobertoGame(personalize=True, player=dict(ANNA))
    if style == "normal":
        g.style = "fun"
    acts = g.on_voice(said, 1.0)
    assert g.style == style and _says(acts) == [phrases.STYLE_LINES[style].format(n=", Anna")]
    assert g.profile()["style"] == style
    assert f"Style: {style}" in g.live_state()
    assert G.difficulty(g.level) == "hard"  # a style is not a difficulty


@pytest.mark.parametrize("said", [
    "have fun", "that was fun", "I'm calmer now", "calm down", "take it easy", "don't be funny",
    "be calm, it's just a game", "don't make it fun", "never talk slowly", "be yourself",
])  # fmt: skip
def test_ordinary_words_are_no_style_command(said: str) -> None:
    g = roberto_game.RobertoGame(personalize=True, player=dict(ANNA))
    g.on_voice(said, 1.0)
    assert g.style == "normal"


def test_the_style_reaches_the_model_prompt() -> None:
    g = roberto_game.RobertoGame(personalize=True, player=dict(ANNA))
    g.on_voice("keep it calm", 1.0)
    assert phrases.STYLE_PROMPT["calm"] in g.live_state()
    g.on_voice("make it fun", 2.0)
    assert phrases.STYLE_PROMPT["fun"] in g.live_state()


@pytest.mark.parametrize(("level", "style", "base", "want"), [
    ("normal", "calm", 1.0, 0.8), ("hard", "calm", 1.0, 0.92), ("easy", "calm", 1.0, 0.68),
    ("normal", "fun", 1.0, 1.0), ("hard", "fun", 1.0, 1.0), ("easy", "fun", 1.0, 0.85),
    ("normal", "calm", 0.5, 0.4), ("normal", "calm", 0.05, 0.05),
])  # fmt: skip
def test_calm_only_ever_slows_the_arm(level: str, style: str, base: float, want: float) -> None:
    got = arm_bridge.arm_speed(level, base, style)
    assert got == pytest.approx(want) and got <= arm_bridge.arm_speed(level, base) + 1e-12
    assert arm_bridge.speed_factor(level, base, style) * base <= 1.0


def test_the_runner_hands_the_style_to_the_arm(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arm_bridge.P, "speed_scale", lambda: 1.0)
    run, _ = _runner([])
    run.game.level, run.game.style = "normal", "calm"
    run._job_speed()
    assert run.arm.speed == pytest.approx(0.8) and run.arm.speed_why == "normal, calm"


def test_a_profile_without_address_or_style_still_loads(tmp_path: Path) -> None:
    old = tmp_path / "player.json"
    old.write_text('{"name": "Anna", "difficulty": "hard", "games_played": 8, "human_wins": 2, "robot_wins": 5, "draws": 1}')
    prof = phrases.load_player(old)
    assert prof is not None and prof["address"] == "" and prof["style"] == "normal"
    g = roberto_game.RobertoGame(personalize=True)
    g.use_player(prof)
    g.on_voice("call me sir", 1.0)
    g.on_voice("keep it calm", 2.0)
    phrases.save_player(old, g.profile())
    back = phrases.load_player(old)
    assert back["address"] == "Sir" and back["style"] == "calm"
    bad = tmp_path / "bad.json"
    bad.write_text('{"name": "Anna", "difficulty": "hard", "games_played": 1, "human_wins": 0, "robot_wins": 1, "draws": 0, "address": "Lord", "style": "wild"}')
    prof = phrases.load_player(bad)
    assert prof["address"] == "" and prof["style"] == "normal"  # unknown values fall back


def test_a_new_player_starts_with_no_title_and_the_normal_style() -> None:
    g = roberto_game.RobertoGame(personalize=True, player=dict(ANNA))
    g.on_voice("call me madam", 1.0)
    g.on_voice("keep it calm", 2.0)
    g.new_player(3.0)
    assert g.address == "" and g.style == "normal"


def test_dont_call_me_sir_drops_the_title_and_never_sets_it() -> None:
    g = roberto_game.RobertoGame(personalize=True, player=dict(ANNA))
    g.on_voice("please don't call me sir", 1.0)
    assert g.address == ""
    g.on_voice("call me sir", 2.0)
    g.on_voice("do not call me sir", 3.0)
    assert g.address == ""


@pytest.mark.parametrize("level", ["easy", "normal", "hard"])
@pytest.mark.parametrize("style", phrases.STYLES)
@pytest.mark.parametrize("base", [0.05, 0.3, 1.0])
def test_no_style_ever_raises_the_arm_speed(level: str, style: str, base: float) -> None:
    assert arm_bridge.arm_speed(level, base, style) <= arm_bridge.arm_speed(level, base) + 1e-12
    assert arm_bridge.arm_speed(level, base, style) >= min(arm_bridge.SPEED_FLOOR, base)
    assert arm_bridge.speed_factor(level, base, style) * base <= 1.0
    assert max(arm_bridge.STYLE_SPEED.values()) <= 1.0


# Kokoro: text with the voice, speed


def test_with_kokoro_the_line_shows_when_its_audio_starts() -> None:
    import threading

    log = _Log()
    hold = threading.Event()
    voice = _kokoro(log, hold=hold)
    voices.speak_on_mac(log.hub, voice)
    log.hub.say("Three in a row! I win, Anna!", "celebrate")
    log.hub.say("hello roberto", who="human")  # the person's line: at once
    assert [d["text"] for d in log.hub.state()["dialogue"]] == ["hello roberto"]  # not yet heard
    hold.set()
    assert voice.wait_idle()
    st = log.hub.state()
    assert [d["text"] for d in st["dialogue"]] == ["hello roberto", "Three in a row! I win, Anna!"]
    assert st["emotion"] == "celebrate"
    voice.close()


def test_a_line_kokoro_fails_on_or_drops_still_shows() -> None:
    log = _Log()
    said: list[str] = []
    voice = _kokoro(log, synth=lambda text: (_ for _ in ()).throw(RuntimeError("no model")),
                    fallback=said.append)  # fmt: skip
    voices.speak_on_mac(log.hub, voice)
    log.hub.say("Your turn!")
    assert voice.wait_idle()
    assert [d["text"] for d in log.hub.state()["dialogue"]] == ["Your turn!"] and said == ["Your turn!"]
    voice.close()
    log.hub.say("After close.")
    assert [d["text"] for d in log.hub.state()["dialogue"]][-1] == "After close."


def test_a_late_first_audio_is_logged() -> None:
    log = _Log()
    lines: list[str] = []
    clock = [0.0]

    def slow(text: str) -> tuple[Any, int]:
        import numpy as np

        clock[0] += 2.0  # synthesis took 2 s
        return np.zeros(1200, np.float32), 24000

    voice = _kokoro(log, synth=slow, voice_log=lines.append, clock=lambda: clock[0],
                    play=lambda p: _Proc(1))  # fmt: skip
    voice.speak("Your turn!", on_start=lambda: None)
    assert voice.wait_idle()
    assert any(s.startswith("speech: first audio 2.0 s after the line") for s in lines)
    voice.close()


def test_the_calm_style_slows_kokoros_voice_only_a_little() -> None:
    log = _Log()
    got: list[tuple] = []

    def synth(text: str, speed: float = 1.0) -> tuple[Any, int]:
        import numpy as np

        got.append((text, speed))
        return np.zeros(1200, np.float32), 24000

    voice = _kokoro(log, synth=synth, play=lambda p: _Proc(1))
    style = ["normal"]
    voice.speed_of = lambda: arm_bridge.STYLE_SPEECH.get(style[0], 1.0)
    voice.speak("Your turn!")
    assert voice.wait_idle()
    style[0] = "calm"
    voice.speak("Take your time.")
    assert voice.wait_idle()
    assert got == [("Your turn!", 1.0), ("Take your time.", 0.95)]
    assert 0.9 <= arm_bridge.STYLE_SPEECH["calm"] < 1.0 and 1.0 < arm_bridge.STYLE_SPEECH["fun"] <= 1.05
    voice.close()


def test_the_voice_thread_warms_itself_before_the_first_line() -> None:
    log = _Log()
    seen: list[str] = []

    def synth(text: str) -> tuple[Any, int]:
        import numpy as np

        seen.append(text)
        return np.zeros(1200, np.float32), 24000

    plays: list[Any] = []
    voice = _kokoro(log, synth=synth, play=lambda p: plays.append(p) or _Proc(1), warm=voices.KOKORO_WARM_UP)
    voice.speak("Your turn!")
    assert voice.wait_idle()
    assert seen == [voices.KOKORO_WARM_UP, "Your turn!"] and len(plays) == 1  # the warm-up is never played
    voice.close()


def test_a_stuck_synth_still_shows_the_line_after_the_deadline(monkeypatch: pytest.MonkeyPatch) -> None:
    import threading

    log = _Log()
    gate = threading.Event()

    def stuck(text: str) -> tuple[Any, int]:
        import numpy as np

        gate.wait(5.0)
        return np.zeros(1200, np.float32), 24000

    monkeypatch.setattr(voices.KokoroVoice, "TEXT_DEADLINE_S", 0.1)
    voice = _kokoro(log, synth=stuck, play=lambda p: _Proc(1))
    voices.speak_on_mac(log.hub, voice)
    log.hub.say("Your turn!")
    for _ in range(100):
        if log.hub.state()["dialogue"]:
            break
        threading.Event().wait(0.02)
    assert [d["text"] for d in log.hub.state()["dialogue"]] == ["Your turn!"]
    gate.set()
    assert voice.wait_idle()
    assert [d["text"] for d in log.hub.state()["dialogue"]] == ["Your turn!"]  # shown once
    voice.close()


def test_the_release_never_presses_a_cube_more_than_the_cap_into_the_paper() -> None:
    from core import place as C  # noqa: N812

    h = phrases.placement_heights({"release_m": -0.003})  # the lab's: 1 mm above the paper, unchanged
    assert h.release == -0.003 and C.press_in(0, 0, 0, 0, h) == pytest.approx(-0.001)
    deep = phrases.placement_heights({"release_m": -0.010})  # a lab.json made too deep later
    assert C.press_in(0, 0, 0, 0, deep) == pytest.approx(phrases.MAX_PRESS_IN_M)
    assert phrases.placement_heights({"release_m": 0.002}).release == 0.002  # above the paper: as given


def test_a_held_release_is_said_at_start() -> None:
    logs: list[str] = []
    arm_bridge.UrArm(dict(LAB_1125, release_m=-0.010), log=logs.append)
    assert any("release held at 1.5 mm" in x for x in logs)


def test_a_saved_offset_made_for_other_touch_offs_is_refused(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    old = board_start.board_touch(LAB_1125)
    taught = {**LAB_1125, "cell0": [LAB_1125["cell0"][0] + 0.001, *LAB_1125["cell0"][1:]]}
    new = board_start.board_touch(taught)
    assert old != new
    board_start.save_board_follow(path, _pose(), _pose(0.03), touch=old)
    kw = {"follow": True, "at_lab": False}
    assert board_start.board_start(_pose(0.03), path, touch=old, **kw).total.distance == pytest.approx(0.03, abs=1e-9)
    for extra in ({}, {"where_seen": True}):
        with pytest.raises(SystemExit, match=r"other touch-offs.*--board-at-lab"):
            board_start.board_start(_pose(0.03), path, touch=new, **kw, **extra)
    assert board_start.load_board_follow(path)["touch"] == old  # untouched
    assert board_start.board_start(_pose(), path, touch=new, **kw).total.distance == 0.0  # on the tape: no offset


def test_a_file_without_a_touch_fingerprint_refuses_only_a_non_zero_offset(tmp_path: Path) -> None:
    touch = board_start.board_touch(LAB_1125)
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose(0.03))
    with pytest.raises(SystemExit, match="other touch-offs"):
        board_start.board_start(_pose(0.03), path, follow=True, at_lab=False, touch=touch)
    board_start.save_board_follow(path, _pose(), _pose())
    bs = board_start.board_start(_pose(), path, follow=True, at_lab=False, touch=touch)
    assert bs.total.distance == 0.0
    assert board_start.load_board_follow(path)["touch"] == touch  # written from now on
def test_board_where_seen_refuses_an_offset_for_a_file_without_touch(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose(0.01), touch=None)
    now = [[0, 0], [1, 1], [2, 2]]
    with pytest.raises(SystemExit, match="saved without them"):
        board_start.board_start(_pose(0.05), path, follow=True, at_lab=False, where_seen=True, touch=now)
    bs = board_start.board_start(_pose(), path, follow=True, at_lab=False, where_seen=True, touch=now)  # no offset: fine
    assert bs.total.distance == 0.0


def test_five_staging_squares_by_default() -> None:
    # Kai has 5 black cubes: every start stages on Squares 1-5 (2026-12-17).
    assert cli.build_parser().parse_args(["--no-arm"]).staging_squares == 5
    assert cli.build_parser().parse_args(["--sim", "--staging-squares", "2"]).staging_squares == 2
