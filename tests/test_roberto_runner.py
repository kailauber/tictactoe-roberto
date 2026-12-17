"""infra/game/roberto_runner.py: the game of record, staging, cheating, commands, the runner, the UR arm, voice and the New Game reference. Fakes only: no arm, camera, vision or hub."""

from __future__ import annotations

import os
import random
import subprocess
import sys
from pathlib import Path

import pytest
from game import (
    actions,
    phrases,
    roberto_game,
)
from game import arm as arm_bridge
from game import runner as web_runner
from runner_fakes import (
    TABLE,
    Drive,
    FakeHub,
    RefVision,
    _after_one_round,
    _gone,
    _lab,
    _one_call_nuc,
    _ref_runner,
    _runner,
    _steps,
    arm_q_over_cell,
    first_legal,
    play_out,
)

from core import game as G  # noqa: N812
from core import place as plan

ROOT = Path(__file__).resolve().parents[1]

# full games


def test_robot_wins_and_celebrates() -> None:
    d = Drive(roberto_game.RobertoGame())
    assert play_out(d, first_legal) == "O"
    st = d.g.state()
    assert st["phase"] == "over" and st["emotion"] == "celebrate"
    assert st["winning_line"] and st["score"] == {"human": 0, "robot": 1, "draw": 0}
    assert d.gestures[-1] == "celebrate"
    assert "think" in d.gestures


def test_human_wins_robot_is_mad(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(roberto_game, "choose_robot_move", lambda b, lv, rng: (first_legal(b), False))
    d = Drive(roberto_game.RobertoGame())
    d.start()
    for c in (0, 3, 6):  # robot takes 1 and 2
        d.human(c)
    assert d.g.winner == "X" and d.g.emotion == "mad"  # mad when he loses
    assert d.gestures[-1] == "mad"
    assert d.g.score["human"] == 1
    assert d.g.state()["winning_line"] == [0, 3, 6]


def test_draw_bows() -> None:
    d = Drive(roberto_game.RobertoGame())
    assert play_out(d, lambda b: G.best_move(b, "X")) == "draw"
    assert d.gestures[-1] == "bow" and d.g.score["draw"] == 1


def test_robot_first_and_new_game_keeps_score() -> None:
    d = Drive(roberto_game.RobertoGame(robot_first=True))
    d.start()
    assert d.places and d.g.board.count("O") == 1 and d.g.phase == "human"
    while d.g.phase != "over":
        d.human(first_legal(d.g.board))
    d.world = G.empty_board()
    d.cmd(cmd="new_game")
    assert d.g.board == G.empty_board() and sum(d.g.score.values()) == 1


def test_new_game_waits_for_a_clear_board() -> None:
    d = Drive(roberto_game.RobertoGame())
    d.world[4] = "X"
    d.see()
    d.cmd(cmd="new_game")
    assert d.g.phase == "idle" and "Clear the board" in d.said[-1]
    d.world = G.empty_board()
    d.see()
    assert d.g.phase == "human"


def test_quiet_has_no_gestures() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    play_out(d, first_legal)
    assert d.gestures == [] and d.places


def test_perfect_never_loses_to_random_players() -> None:
    for seed in range(6):
        rng = random.Random(seed)
        d = Drive(roberto_game.RobertoGame(level="perfect", rng=random.Random(seed)))
        assert play_out(d, lambda b, r=rng: r.choice(G.legal_moves(b))) != "X"


def test_difficulty_random_shares() -> None:
    rng = random.Random(1)
    board = ["X", "", "", "", "O", "", "", "", "X"]
    best = G.best_move(board, "O")
    picks = [roberto_game.choose_robot_move(board, "normal", rng)[0] for _ in range(200)]
    assert 70 < sum(p != best for p in picks) < 130  # about 50 %
    easy = [roberto_game.choose_robot_move(board, "easy", rng)[0] for _ in range(200)]
    assert 130 < sum(p != best for p in easy) < 190  # about 80 % (some random picks hit best)
    assert all(roberto_game.choose_robot_move(board, "perfect", rng)[0] == best for _ in range(50))


# staging and arm


def test_staging_gate_blocks_and_says_once() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True), staged=False)
    d.start()
    d.human(4)
    for _ in range(30):
        d.see()
    assert d.places == [] and d.g.phase == "waiting_cube"
    assert d.g.emotion == "waiting" and d.said.count(phrases.CUBE_LINE) == 1
    assert d.g.state()["staging_ready"] is False
    d.staged = True
    d.see()
    assert len(d.places) == 1 and d.g.board.count("O") == 1


def test_o_recorded_after_place_without_vision() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.new_game(0.0)
    acts = g.on_vision(["", "", "", "", "X", "", "", "", ""], True, True, 1.0)
    place = [a for a in acts if isinstance(a, actions.Place)]
    assert place and g.board[place[0].cell] == ""
    g.on_arm_done(actions.ArmResult("place", True, cell=place[0].cell), 2.0)
    assert g.board[place[0].cell] == "O" and g.phase == "verify"


def test_halt_faults_until_reset_arm() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.arm_ok = False
    d.human(4)
    assert d.g.phase == "fault" and d.g.arm == "halted" and d.g.emotion == "sad"
    assert d.g.board.count("O") == 0
    n = len(d.places)
    for _ in range(5):
        d.see()
    assert len(d.places) == n
    d.arm_ok = True
    d.cmd(cmd="reset_arm")
    assert len(d.places) == n + 1 and d.g.board.count("O") == 1


def test_his_cube_unseen_is_no_accusation_and_he_waits_for_it() -> None:
    # Lab 2026-12-05, casino felt: a black cube dropped out of the reading for
    # seconds; Roberto laughed "you stole my cube". Now: lost sight, no laugh.
    d = _after_one_round(cheat_gestures=True)
    o = d.g.board.index("O")
    saved = list(d.world)
    d.world[o] = ""
    places, gestures = len(d.places), len(d.gestures)
    d.see()
    _gone(d)
    assert d.g.emotion == "confused" and d.g.emotion != "laughing"
    assert any(d.said[-1] == line.format(cells=phrases.cell_name(o)) for line in phrases.LOST_SIGHT_LINES)
    assert "stole" not in d.said[-1].lower() and d.gestures[gestures:] == []
    for _ in range(20):
        d.see()
    assert len(d.places) == places  # still waits for it
    d.world = saved
    d.see()
    assert d.said[-1] == phrases.THANKS_LINE


@pytest.mark.parametrize("kind", ["double", "overwrote"])
def test_cheats_make_roberto_laugh_and_wait(kind: str) -> None:
    d = _after_one_round(cheat_gestures=True)
    o = d.g.board.index("O")
    free = list(G.legal_moves(d.g.board))
    saved = list(d.world)
    if kind == "double":
        d.world[free[0]] = d.world[free[1]] = "X"
    else:
        d.world[o] = "X"
    places, gestures = len(d.places), len(d.gestures)
    d.see()
    if kind == "double":  # said once the reading held DOUBLE_HOLD_S
        d.see(dt=phrases.DOUBLE_HOLD_S)
    assert d.g.emotion == "laughing" and d.g.phase == "human"
    assert phrases.cell_name(o if kind != "double" else free[0]) in d.said[-1]
    assert d.gestures[gestures:] and d.gestures[-1] in phrases.CHEAT_GESTURES
    for _ in range(20):
        d.see()
    assert len(d.gestures) == gestures + 1  # once per episode
    assert len(d.places) == places  # refuses to move
    assert d.g.emotion == "caught_cheating"
    d.world = saved
    d.see()
    assert d.said[-1] == phrases.THANKS_LINE
    d.human(free[2])
    assert len(d.places) == places + 1


def test_removed_own_piece_and_robot_piece_added() -> None:
    d = _after_one_round()
    d.world[0] = ""
    d.see()
    _gone(d)
    assert "put it back" in d.said[-1].lower() or "your x" in d.said[-1].lower()
    d.world[0] = "X"
    d.see()
    assert d.said[-1] == phrases.THANKS_LINE
    free = G.legal_moves(d.g.board)[0]
    d.world[free] = "O"
    d.now += 10
    d.see()
    assert d.said[-1] == phrases.ROBOT_ADDED_LINE
    n = len(d.places)
    d.see()
    assert len(d.places) == n


def test_lines_rate_limited() -> None:
    d = _after_one_round()
    o = d.g.board.index("O")
    d.world[o] = ""
    d.see()
    d.see(dt=phrases.MISSING_HOLD_S)
    n = len(d.said)
    d.world[o] = "O"
    d.see()  # thanks
    d.world[o] = ""
    d.see()
    d.see(dt=phrases.MISSING_HOLD_S)  # same cheat again within 8 s: no new line
    assert len(d.said) == n + 1
    d.world[o] = "O"
    d.see()  # thanks again within 8 s: not repeated
    assert len(d.said) == n + 1
    d.now += phrases.LINE_REPEAT_S
    d.world[o] = ""
    d.see()
    d.see(dt=phrases.MISSING_HOLD_S)
    assert len(d.said) == n + 2


def test_human_moving_in_robots_turn_is_refused() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True), staged=False)
    d.start()
    d.human(4)
    assert d.g.phase == "waiting_cube"
    d.world[G.legal_moves(d.world)[0]] = "X"
    d.see()
    d.staged = True
    d.see()
    assert d.places == [] and "my turn" in d.said[-1]


# commands


def test_set_cell_overrides_a_misread() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.cmd(cmd="set_cell", cell=4, mark="X")  # camera never sees this X
    d.see()
    assert d.g.board[4] == "X" and len(d.places) == 1
    for _ in range(5):
        d.see()
    assert d.g._episode is None
    assert d.g.phase == "human"


def test_confirm_move_accepts_the_observed_board() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.world[4] = "X"
    d.see(stable=False)
    assert d.places == []
    d.cmd(cmd="confirm_move")
    assert d.g.board[4] == "X" and len(d.places) == 1
    d.see()
    assert d.g.phase == "human"
    free = G.legal_moves(d.world)
    d.world[free[0]] = d.world[free[1]] = "X"
    d.see(stable=False)
    d.cmd(cmd="confirm_move")
    assert "not one new X" in d.g.message


def test_say_command_is_from_the_human() -> None:
    g = roberto_game.RobertoGame()
    acts = g.on_command({"cmd": "say", "text": "hi"}, 0.0)
    assert acts[0] == actions.Say("hi", None, "human")
    assert any(isinstance(a, actions.Say) and a.text == phrases.HELLO_LINE for a in acts)
    assert not any(isinstance(a, actions.Chat) for a in acts)  # a greeting, not a question


# heights, env


def test_placement_heights_release_is_absolute() -> None:
    h = phrases.placement_heights({"release_m": -0.003, "grasp_m": 0.015})
    assert h.release == -0.003 and h.grasp == 0.015
    d = phrases.placement_heights({})
    assert d.release == pytest.approx(plan.Heights().release - 0.008)
    assert d.grasp == plan.Heights().grasp


def test_env_defaults() -> None:
    env = {k: v for k, v in os.environ.items() if k not in ("HRI_SPEED_SCALE", "HRI_GUARD")}
    out = subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; sys.path.insert(0, 'infra'); import game.roberto_runner, os; "
            "print(os.environ['HRI_SPEED_SCALE'], os.environ['HRI_GUARD'])",
        ],
        cwd=ROOT,
        env=env,
        capture_output=True,
        text=True,
        timeout=20,
        check=True,
    )
    assert out.stdout.split() == ["1.0", "0"]


def test_sim_runner_plays_a_game_without_hardware(no_hardware: None) -> None:
    run, hub = _runner([{"cmd": "new_game"}, {"cmd": "say", "text": "hello"}])
    _steps(run, 3)
    assert hub.states[-1]["phase"] == "human" and hub.states[-1]["arm"] == "sim"
    assert ("human", "hello", None) in hub.lines
    for _ in range(5):
        if run.game.phase == "over":
            break
        cell = first_legal(run.world.board)
        hub.cmds.append({"cmd": "set_cell", "cell": cell, "mark": "X"})
        _steps(run, 12)
    assert run.game.phase == "over" and run.game.winner == "O"
    assert run.world.board.count("O") == run.game.board.count("O")
    assert hub.states[-1]["score"]["robot"] == 1 and hub.frames == []
    hub.cmds.append({"cmd": "reset_arm"})
    _steps(run, 3)
    hub.cmds.append({"cmd": "new_game"})
    _steps(run, 8)  # Roberto puts his cubes back, one frame apart, then asks for the red ones
    assert "O" not in run.world.board and run.game.phase == "idle"
    hub.cmds.append({"cmd": "board_clear"})
    _steps(run, 3)
    assert run.world.board == G.empty_board() and run.game.phase == "human"


def test_sim_runner_no_cube_waits(no_hardware: None) -> None:
    run, hub = _runner([{"cmd": "new_game"}], quiet=True)
    run.world.staged = False
    _steps(run, 2)
    hub.cmds.append({"cmd": "set_cell", "cell": 4, "mark": "X"})
    _steps(run, 10)
    assert hub.states[-1]["phase"] == "waiting_cube"
    assert [t for _, t, _ in hub.lines].count(phrases.CUBE_LINE) == 1
    assert run.world.board.count("O") == 0


def test_sim_runner_feeds_camera_vision(no_hardware: None) -> None:
    class FakeVision:
        def __init__(self) -> None:
            self.board = G.empty_board()

        def observe(self, frame):
            from types import SimpleNamespace

            return SimpleNamespace(board=list(self.board), staged=[True], stable=True, t=0.0)

        def has_staged_cube(self, square: int = 0) -> bool:
            return True

        def set_expected(self, known, mover) -> None:
            self.expected.append((list(known), mover))

    hub = FakeHub([{"cmd": "new_game"}])
    v = FakeVision()
    v.expected = []
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        vision=v, grab=lambda: "frame", render=lambda f, vf: f, encode=lambda img: b"jpg",
        log=lambda s: None,
    )  # fmt: skip
    _steps(run, 2)
    v.board[4] = "X"
    _steps(run, 4)
    assert run.game.board[4] == "X" and run.game.board.count("O") == 1
    assert hub.frames and hub.frames[0] == b"jpg"
    # Same cubes for X and O: the runner hands over the board and the mover.
    assert v.expected[0] == ([""] * 9, "X")
    assert any(m == "O" for _, m in v.expected)


def test_ur_arm_picks_square_1_and_checks_the_grip(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = arm_bridge.UrArm(_lab(), log=lambda s: None)
    spot = arm.staging_spot()
    assert spot == pytest.approx((0.175, -0.225, TABLE))
    calls: list = []
    monkeypatch.setattr(arm_bridge.P, "ready", lambda: (True, "", phrases.HOME))
    monkeypatch.setattr(arm_bridge.P, "run_move", lambda m, env, scale=1.0, start=None, accel=None: calls.append(m.label) or m.waypoints[-1])

    def grip(action: str, open_pos: int = 90) -> dict:
        calls.append((action, open_pos))
        return {"OBJ": 2, "POS": 60} if action == "close" else {"OBJ": 3, "POS": open_pos}

    monkeypatch.setattr(arm_bridge.P, "gripper", grip)
    r = arm.place(4)
    assert not r.ok and r.why.startswith("the grasp found no cube")  # POS 60 < MIN_HELD_POS
    assert ("open", arm_bridge.P.PICK_OPEN_POS) in calls
    calls.clear()
    opens: list[int] = []

    def grip(a: str, p: int = 90) -> dict:
        if a == "open":
            opens.append(p)
        return {"OBJ": 2, "POS": 170} if a == "close" else {"OBJ": 3, "POS": p}

    monkeypatch.setattr(arm_bridge.P, "gripper", grip)
    r = arm.place(4)
    assert r.ok and r.cell == 4 and arm.heights.release == -0.003
    # Full open at square 1, the release on the board narrow (RELEASE_POS).
    assert opens == [arm_bridge.P.PICK_OPEN_POS, arm_bridge.P.RELEASE_POS]


def test_ur_arm_place_asks_ready_once_and_starts_each_move_where_the_last_arrived(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    arm = arm_bridge.UrArm(_lab(), log=lambda s: None)
    rec = _one_call_nuc(monkeypatch)
    steps = arm.plan_place(4, 0)
    assert arm.place(4, 0).ok
    assert rec["ready"] == 1
    moves = [s for s in steps if isinstance(s, plan.Move)]
    # The first from the joints ready() read; a grip does not move the arm.
    assert [s for _, s in rec["starts"]] == [phrases.HOME] + [m.waypoints[-1] for m in moves[:-1]]


def test_ur_arm_home_check_comes_from_the_ready_joints(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = arm_bridge.UrArm(_lab(), log=lambda s: None)
    off = (phrases.HOME[0] + 10.0, *phrases.HOME[1:])
    rec = _one_call_nuc(monkeypatch, q=off)
    r = arm.place(4, 0)
    assert not r.ok and r.why == "the arm is not at home"
    assert rec["starts"] == [] and rec["grips"] == []


@pytest.mark.parametrize(("halted_at", "holding"), [("close", False), ("release", True)])
def test_ur_arm_a_halted_gripper_reply_is_a_halt(
    halted_at: str, holding: bool, monkeypatch: pytest.MonkeyPatch
) -> None:
    def grip(a: str, p: int = 90) -> dict:
        if (a == "close" and halted_at == "close") or (a == "open" and p == arm_bridge.P.RELEASE_POS and halted_at == "release"):
            return {"halted": True}
        return {"OBJ": 2, "POS": 170} if a == "close" else {"OBJ": 3, "POS": p}

    arm = arm_bridge.UrArm(_lab(), log=lambda s: None)
    _one_call_nuc(monkeypatch, grip=grip)
    r = arm.place(4, 0)
    assert not r.ok and r.why == "halted" and r.cell == 4
    assert r.holding is holding and arm.holding is holding and not r.released


def test_ur_arm_a_refused_move_fails_with_its_text(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = arm_bridge.UrArm(_lab(), log=lambda s: None)
    _one_call_nuc(monkeypatch)
    why = "down to cube: refused: the arm is not where the move starts: 0.80 deg off (limit 0.50)"

    def refuse(m, env, scale=1.0, start=None, accel=None):
        raise SystemExit(why)

    monkeypatch.setattr(arm_bridge.P, "run_move", refuse)
    asked: list[int] = []
    monkeypatch.setattr(arm_bridge.P, "robot_ok", lambda timeout=30: asked.append(timeout) or (True, ""))  # one short question
    r = arm.place(4, 0)
    assert not r.ok and r.why == why and "refused" in r.why and asked == [phrases.FAILURE_ASK_S]

    def unreachable(timeout: int = 30) -> tuple[bool, str]:
        raise SystemExit("asking the robot: no answer")

    monkeypatch.setattr(arm_bridge.P, "robot_ok", unreachable)
    assert arm.place(4, 0).why == why  # the failure itself is never lost over the question


def test_ur_arm_names_a_protective_stop_after_a_failed_move(monkeypatch: pytest.MonkeyPatch) -> None:
    # Lab 2026-12-05: a 1.0x centre placement tripped the UR3e's protective stop.
    arm = arm_bridge.UrArm(_lab(), log=lambda s: None)
    _one_call_nuc(monkeypatch)

    def stuck(m, env, scale=1.0, start=None, accel=None):
        raise SystemExit("down to cell: the arm did not arrive within 40 s")

    monkeypatch.setattr(arm_bridge.P, "run_move", stuck)
    monkeypatch.setattr(arm_bridge.P, "robot_ok", lambda timeout=30: (False, "safety status is not NORMAL: Safetystatus: PROTECTIVE_STOP"))
    r = arm.place(4, 0)
    assert not r.ok and r.why.startswith(phrases.PROTECTIVE_WHY) and "did not arrive" in r.why
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.busy = "robot", "place"
    said = [a.text for a in g.on_arm_done(r, 0.0) if isinstance(a, actions.Say)]
    assert said == [phrases.PROTECTIVE_LINE] and g.phase == "fault"
    assert phrases.failed_line("down to cell: refused") == phrases.FAILED_LINE


def test_ur_arm_retreat_asks_ready_once_and_chains_its_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = arm_bridge.UrArm(_lab(), log=lambda s: None)
    q = arm_q_over_cell(arm, 4)
    rec = _one_call_nuc(monkeypatch, q=q)
    assert arm.retreat().ok
    assert rec["ready"] == 1 and rec["starts"]
    moves = plan.retreat(q, phrases.HOME, arm.env, arm.cell_xyz(4)[2] + plan.Heights().hover)
    assert [s for _, s in rec["starts"]] == [q] + [m.waypoints[-1] for m in moves[:-1]]
    monkeypatch.setattr(arm_bridge.P, "ready", lambda: (False, "pendant is not in Remote", q))
    r = arm.retreat()
    assert not r.ok and r.why == "pendant is not in Remote"


def test_state_leaves_the_hub_dialogue_list_alone() -> None:
    from web.server import Hub

    g = roberto_game.RobertoGame()
    hub = Hub()
    hub.say("hello", emotion="happy")
    hub.publish_state(**g.state())
    hub.say("again")
    assert [d["text"] for d in hub.state()["dialogue"]] == ["hello", "again"]


# voice and social


def test_voice_hello_waves_once_per_cooldown() -> None:
    d = Drive(roberto_game.RobertoGame())
    d.start()
    d.cmd(cmd="voice", text="Hello Roberto!")
    assert phrases.HELLO_LINE in d.said and d.gestures.count("wave") == 1
    d.cmd(cmd="voice", text="hi")  # within the cooldown: nothing more
    assert d.gestures.count("wave") == 1
    d.now += phrases.WAVE_COOLDOWN_S + 1
    d.cmd(cmd="social", event="wave")
    assert d.gestures.count("wave") == 2 and phrases.WAVE_LINE in d.said


def test_a_greeting_inside_a_sentence_is_not_a_wave() -> None:
    d = Drive(roberto_game.RobertoGame())
    d.start()
    d.cmd(cmd="voice", text="hey, that one is mine")
    assert "wave" not in d.gestures


def test_voice_new_game_and_reset_only_in_a_fault() -> None:
    d = _after_one_round()
    d.cmd(cmd="voice", text="let's play again")
    assert d.g.board == G.empty_board()
    acts = d.g.on_command({"cmd": "voice", "text": "reset"}, d.now)
    assert not any(isinstance(a, actions.Retreat) for a in acts)  # not in a fault


def test_no_social_gesture_while_the_arm_is_busy() -> None:
    d = Drive(roberto_game.RobertoGame())
    d.start()
    d.g.busy = "place"
    for acts in (
        d.g.on_social("wave", d.now),
        d.g.on_voice("hello roberto", d.now),
        d.g._gesture("celebrate"),
    ):
        assert not any(isinstance(a, actions.Gesture) for a in acts)
    assert not any(t in d.said for t in (phrases.WAVE_LINE, phrases.HELLO_LINE))
    assert d.g.busy == "place"  # untouched
    d.g.busy = None
    acts = d.g.on_social("wave", d.now)  # the cooldown was not used up
    assert any(isinstance(a, actions.Gesture) for a in acts)


def test_smile_is_not_an_event_and_quiet_mode_has_no_wave() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    assert d.g.on_social("smile", d.now) == []  # no smile detector: the button is gone
    d.cmd(cmd="voice", text="hello")
    assert "wave" not in d.gestures


def test_wave_gesture_is_registered_and_bounded() -> None:
    assert "wave" in phrases.emote.GESTURES
    assert phrases.emote.problems("wave") == []


def test_new_game_retakes_the_reference_and_starts_at_once(no_hardware: None) -> None:
    v = RefVision()
    run, hub = _ref_runner(v, [])
    _steps(run, 3)  # the stale reading is now on record
    hub.cmds.append({"cmd": "new_game"})
    _steps(run, 1)
    texts = [t for _, t, _ in hub.lines]
    assert v.resets == 1 and run.game.phase == "human"
    assert "New game! You're X, you go first." in texts
    assert "Clear the board, then we start!" not in texts[-1:]


def test_voice_new_game_also_retakes_it(no_hardware: None) -> None:
    v = RefVision()
    run, hub = _ref_runner(v, [])
    _steps(run, 2)
    hub.cmds.append({"cmd": "voice", "text": "new game please"})
    _steps(run, 1)
    assert v.resets == 1 and run.game.phase == "human"


def test_a_refused_reset_waits_for_a_clear_board(no_hardware: None) -> None:
    v = RefVision(allow=False)
    run, hub = _ref_runner(v, [])
    _steps(run, 2)
    hub.cmds.append({"cmd": "new_game"})
    _steps(run, 2)
    assert run.game.phase == "idle" and run.refresh_ref  # retried each frame
    v.allow, v.board = True, [""] * 9
    _steps(run, 3)
    assert run.game.phase == "human" and not run.refresh_ref


def test_reset_arm_mid_game_keeps_the_reference(no_hardware: None) -> None:
    v = RefVision()
    run, hub = _ref_runner(v, [])
    run.game.board = ["O"] + [""] * 8
    hub.cmds.append({"cmd": "reset_arm"})
    _steps(run, 1)
    assert v.resets == 0


def test_reset_arm_with_an_empty_record_retakes_it_once_home(no_hardware: None) -> None:
    v = RefVision()
    run, hub = _ref_runner(v, [{"cmd": "reset_arm"}])
    _steps(run, 3)
    assert v.resets >= 1 and not run.refresh_ref


def test_ur_arm_gesture_is_one_ssh_call(monkeypatch: pytest.MonkeyPatch) -> None:
    # Readiness is checked on the NUC in the same call that runs the gesture:
    # no robot_ok / read_q round trips before the arm starts waving.
    arm = arm_bridge.UrArm(_lab(), log=lambda s: None)

    def boom(*a, **k):
        raise AssertionError("extra round trip")

    monkeypatch.setattr(arm_bridge.P, "robot_ok", boom)
    monkeypatch.setattr(arm_bridge.P, "read_q", boom)
    sent: list[str] = []
    answer = ['{"ok": true}']
    monkeypatch.setattr(arm_bridge.P, "_ssh", lambda script, timeout=60: sent.append(script) or answer[0])
    assert arm.gesture("wave").ok
    assert len(sent) == 1
    s = sent[0]
    compile(s, "nuc", "exec")
    assert s.index("safetystatus") < s.index("next(packets())") < s.index("c.sendall(prog")
    assert s.index('os.path.exists("/tmp/kai_halt")') < s.index("c.sendall(prog")
    answer[0] = '{"ok": false, "refused": "the arm is not at home"}'
    r = arm.gesture("wave")
    assert not r.ok and r.why.endswith("the arm is not at home")
    answer[0] = '{"ok": false, "halted": true}'
    assert arm.gesture("nod").why == "halted"
    assert not arm.gesture("no-such-gesture").ok


def test_runner_drops_a_gesture_while_the_arm_moves(no_hardware: None) -> None:
    import threading

    hub = FakeHub([])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=False), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        world=web_runner.SimWorld(staged=True), log=lambda s: None,
    )  # fmt: skip
    gate = threading.Event()
    run.worker = threading.Thread(target=gate.wait, daemon=True)
    run.worker.start()
    run.game.busy = "gesture"
    run.execute(actions.Gesture("wave"))
    assert run.results.empty()  # no fake "busy" result that frees the game
    assert run.game.busy is None
    gate.set()
    run.worker.join(1.0)
