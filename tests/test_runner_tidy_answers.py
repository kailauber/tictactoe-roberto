"""infra/game/roberto_runner.py: the 2026-11-30 audit fixes, the self-tidying New Game and yes/no answers. Fakes only: no arm, camera, vision or hub."""

from __future__ import annotations

import pytest
from game import actions, chat, cli, phrases, roberto_game
from game import arm as arm_bridge
from game import runner as web_runner
from runner_fakes import (
    CUT_REPLY,
    FINISHED,
    LAB_1125,
    CubeEye,
    Drive,
    FakeHub,
    HandRefVision,
    RecArm,
    RefVision,
    _arm_back,
    _chat_runner,
    _cleared,
    _clears,
    _finished,
    _frame,
    _gated,
    _ghost_runner,
    _guarded,
    _held_place,
    _human_turn,
    _lab,
    _live_game,
    _moves,
    _one_call_nuc,
    _person_runner,
    _plan_refused,
    _react_chat,
    _reader,
    _roberto_said,
    _runner,
    _says,
    _step_until,
    _steps,
    _stock_ticks,
    _tick,
    _tidy_runner,
    _voice,
    arm_q_over_cell,
    ev,
    first_legal,
)

from core import game as G  # noqa: N812
from core import place as plan


def test_reaction_text_keeps_real_words() -> None:
    assert phrases.react_text("Score: Roberto 2 < person 3, keep going!") == "Score: Roberto 2 < person 3, keep going!"
    assert phrases.react_text("Wow (really)!") == "Wow (really)!"
    assert phrases.react_text("Yay (smiles) [GESTURE: nod]") == "Yay"
    assert phrases.react_text("Nice <happy> move!") == "Nice move!"


def test_a_place_with_no_cube_anywhere_never_reaches_the_arm(no_hardware: None) -> None:
    arm, eye = RecArm(), CubeEye(2)
    run, hub, logs = _gated(arm, eye)
    acts = run.game._gate(50.0)
    assert [a for a in acts if isinstance(a, actions.Place)] == [actions.Place(0)]
    run.run_actions(acts)
    assert arm.calls == [] and not run.moving() and run.results.empty()
    g = run.game
    assert g.busy is None and g.phase == "waiting_cube" and g.pending == 0
    assert phrases.CUBE_LINE in _roberto_said(hub)
    eye.cubes[1] = True  # a cube on Square 2: the game goes on by itself
    g.staged = True
    run.run_actions(g.tick(51.0))
    if run.worker is not None:
        run.worker.join(2.0)
    assert arm.calls == [(0, 1)]


def test_a_cube_in_the_gripper_needs_no_square(no_hardware: None) -> None:
    arm, eye = RecArm(holding=True), CubeEye(2)
    run, hub, logs = _gated(arm, eye)
    run.game.holding = True
    run.run_actions(run.game._gate(50.0))
    run.worker.join(2.0)
    assert arm.calls == [(0, None)]
    assert arm_bridge.SimArm(0.0, log=lambda s: None).place(3, None).ok


def test_ur_arm_place_takes_square_none_only_when_holding(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = arm_bridge.UrArm(_lab(), log=lambda s: None)
    monkeypatch.setattr(arm_bridge.P, "ready", lambda: (True, "", phrases.HOME))
    monkeypatch.setattr(arm_bridge.P, "run_move", lambda m, env, scale=1.0, start=None, accel=None: m.waypoints[-1])
    monkeypatch.setattr(arm_bridge.P, "gripper", lambda a, p=90: {"OBJ": 3, "POS": p})
    r = arm.place(4, None)
    assert not r.ok and "no cube" in r.why  # nothing to pick from, nothing in the hand
    arm.holding = True
    assert arm.place(4, None).ok


def test_board_reference_kept_is_logged_once_per_reason(no_hardware: None) -> None:
    v, logs = RefVision(allow=False), []
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), FakeHub([]), arm_bridge.SimArm(0.0, log=lambda s: None),
        vision=v, grab=lambda: "frame", log=logs.append,
    )  # fmt: skip
    _steps(run, 2)
    run.hub.cmds.append({"cmd": "new_game"})
    _steps(run, 25)  # five seconds of a waiting New Game
    kept = [s for s in logs if s.startswith("board reference kept")]
    assert kept == ["board reference kept: a cube on cell(s) [7]"] and v.resets > 2
    v.reset_refused = "a cube on cell(s) [6, 7]"
    _steps(run, 3)
    kept = [s for s in logs if s.startswith("board reference kept")]
    assert kept[-1].endswith("[6, 7]") and len(kept) == 2
    run.hub.cmds.append({"cmd": "new_game"})  # each New Game says it again
    _steps(run, 3)
    assert len([s for s in logs if s.startswith("board reference kept")]) == 3


def test_live_state_says_the_board_turn_cubes_score_and_person() -> None:
    g = _live_game()
    g.phase, g.busy, g.pending = "human", None, None  # as if back on Anna's turn
    g.staged_squares = [True, True, False, True, False]
    g.presence_live, g.person_present, g.person_mood = True, True, "happiness"
    g.on_person(ev("gesture", "thumbs_up"), 100.0)
    s = g.live_state()
    assert s.startswith("[LIVE STATE]")
    for want in (
        "0 top left: red X", "1 top middle: empty", "4 centre: black O", "8 bottom right: red X",
        "Empty cells: 1 top middle, 2 top right, 3 middle left, 5 middle right, 6 bottom left, 7 bottom middle",
        "Last move: Anna's red X on cell 8 (bottom right)",
        "Whose turn: HUMAN",
        "Staging squares with a black cube: 3 of 5 (squares 1, 2, 4)",
        "Score today (this session): Roberto 0, Anna 0, draws 0",
        "All-time score with Anna: Roberto 5, Anna 2, draws 1 (8 games)",
        "Difficulty: Roberto plays hard",
        "Person camera: a person is in view, looks smiling, last hand sign: thumbs up, no spectators",
        "The person is called Anna",
    ):  # fmt: skip
        assert want in s, (want, s)
    assert "|" not in s  # nothing for the model to copy as board art


def test_live_state_after_your_turn_and_without_cameras() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.new_game(0.0)
    s = g.live_state()
    assert "Last move: none yet" in s and "Staging squares: unknown" in s
    assert "Person camera: no person reader" in s and "Empty cells: 0 top left" in s
    g.phase = "verify"  # Roberto just said "Your turn!", the camera has not caught up
    assert "Whose turn: HUMAN" in g.live_state()
    c = g.chat("where should I go next")
    assert c.human_turn and "[LIVE STATE]" in c.context


def test_today_and_all_time_scores_both_count_a_game() -> None:
    g = _live_game()
    g.board = ["X", "O", "", "", "O", "", "X", "", "X"]
    g._record_robot(7, 2.0)
    s = g.live_state()
    assert "Score today (this session): Roberto 1, Anna 0, draws 0" in s
    assert "All-time score with Anna: Roberto 6, Anna 2, draws 1 (9 games)" in s
    assert "Last move: Roberto's black O on cell 7 (bottom middle)" in s
    g.new_player(3.0)
    assert "Score today (this session): Roberto 0, the person 0, draws 0" in g.live_state()


def test_every_chat_and_reaction_prompt_has_the_live_state() -> None:
    asked: list[str] = []
    run, hub, t = _chat_runner(lambda text, system: asked.append(system) or "Sure!")
    run.hub.cmds.append({"cmd": "voice", "text": "how are you"})
    run.step()
    _step_until(run, t, lambda: run._chat_pending is None)
    system = asked[-1]
    assert system.startswith(phrases.CHAT_PERSONA) and "[LIVE STATE]" in system  # the persona first: cached
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0))
    assert "[LIVE STATE]" in ask.context and "Empty cells" in ask.context


def test_the_runner_tells_the_game_which_squares_hold_a_cube(no_hardware: None) -> None:
    eye = CubeEye(3, [True, False, True])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), FakeHub([]), arm_bridge.SimArm(0.0, log=lambda s: None),
        vision=eye, grab=lambda: "frame", log=lambda s: None,
    )  # fmt: skip
    run.step()
    assert run.game.staged_squares == [True, False, True]
    sim, _ = _runner([])
    sim.step()
    assert sim.game.staged_squares is None  # --sim: unknown


def test_the_persona_grounds_numbers_in_the_live_state() -> None:
    p = phrases.CHAT_PERSONA
    assert "[LIVE STATE]" in p and "never invent numbers" in p and "you don't know" in p


def test_the_model_is_warmed_with_the_chat_persona_and_answers_cooler() -> None:
    from mac import llm as L  # noqa: N812

    sent: list[dict] = []

    class Reply:
        def read(self) -> bytes:
            return b'{"message": {"content": "Hi!"}}'

    m = L.Llm.__new__(L.Llm)  # no warm-up thread
    m.model, m.keep_alive, m.persona = "qwen2.5:7b", "60m", phrases.CHAT_PERSONA
    m._post = lambda payload, timeout=30.0: sent.append(payload) or Reply()
    m._warm()
    assert sent[0]["messages"][0]["content"] == phrases.CHAT_PERSONA
    assert m.quick("hi", "sys") == "Hi!" and sent[1]["options"]["temperature"] == 0.4
    made: list[dict] = []
    real = L.Llm
    try:
        L.Llm = lambda **k: made.append(k) or "llm"  # type: ignore[assignment,misc]
        assert chat.chat_llm("qwen2.5:7b") == "llm"
    finally:
        L.Llm = real  # type: ignore[misc]
    assert made == [{"model": "qwen2.5:7b", "persona": phrases.CHAT_PERSONA}]


@pytest.mark.parametrize(
    "text", ["What's the score?", "how many times did you win", "who is winning", "how many games have we played"],
)  # fmt: skip
def test_score_questions_are_answered_from_the_counters(text: str) -> None:
    g = _live_game()
    g.session_score = {"human": 1, "robot": 2, "draw": 0}
    acts = g.on_voice(text, 5.0)
    assert not any(isinstance(a, actions.Chat) for a in acts)
    assert _says(acts) == [
        "Today I have 2 wins, you have 1, and there were 0 draws. All-time, Anna: I have 5 wins, "
        "you have 2, and there was 1 draw, in 8 games. I'm ahead today."
    ]
    g2 = roberto_game.RobertoGame(quiet=True)  # nobody known: today's score only
    assert _says(g2.on_voice("what is the score", 1.0)) == [
        "Today I have 0 wins, you have 0, and there were 0 draws. We're level today."
    ]


def test_cube_questions_are_answered_from_the_staging_squares() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.new_game(0.0)
    g.staged_squares = [True, True, False, True, False]
    acts = g.on_voice("do you have enough cubes?", 1.0)
    assert not any(isinstance(a, actions.Chat) for a in acts)
    assert _says(acts) == [
        "I see 3 black cubes on my staging squares, but I need 4. Please put them on my staging squares."
    ]
    g.staged_squares[2] = True
    assert _says(g.on_voice("how many cubes do you have", 20.0)) == [
        "Yes, I see 4 black cubes on my staging squares, and I need 4."
    ]
    g.board[0], g.board[4] = "X", "O"  # mid-game: one O already on the board
    g.staged_squares = [True, True, True, False, False]
    assert "and I need 3" in _says(g.on_voice("have you got enough cubes", 40.0))[0]
    g.robot_first, g.board = True, G.empty_board()  # Roberto opens: five
    g.staged_squares = [True] * 4 + [False]
    assert "but I need 5" in _says(g.on_voice("enough cubes?", 60.0))[0]
    one = roberto_game.RobertoGame(quiet=True)  # one square: refilled, so one is enough
    one.staged_squares = [False]
    assert _says(one.on_voice("enough cubes?", 1.0)) == [
        "I see 0 black cubes on my staging squares, but I need 1. Please put one on my staging square."
    ]
    sim = roberto_game.RobertoGame(quiet=True)  # no board camera
    assert _says(sim.on_voice("how many cubes", 1.0)) == [phrases.CUBES_UNKNOWN_LINE]


@pytest.mark.parametrize(
    "reply",
    [CUT_REPLY, "I'll take my time.", "I'm taking it easy today!", "I'll go easy on you.",
     "I've put a lot of thought into tic-tac-toe.", "I'll play my best!", "I'll start thinking."],
)  # fmt: skip
def test_replies_that_claim_no_move_pass(reply: str) -> None:
    assert chat.chat_reply_ok(reply)


@pytest.mark.parametrize(
    "reply",
    ["I'll take the centre.", "I'm putting my cube on the top left.", "I'll place an O in the corner.",
     "I took the bottom right!", "My move is the corner.", "I'm taking cell 4.", "I'll go in the middle.",
     "X O X\nO X O\n_ _ X", "I'll take the top-left corner, your turn."],
)  # fmt: skip
def test_real_move_claims_and_grid_rows_are_still_rejected(reply: str) -> None:
    assert not chat.chat_reply_ok(reply)


def test_a_reply_cut_by_the_token_cap_ends_at_its_last_sentence() -> None:
    assert chat.chat_line(CUT_REPLY) == "I've played this game a few times, but I always enjoy it."
    assert chat.chat_line("Sure thing") == "Sure thing"  # one fragment only: kept
    assert chat.chat_line('He said "hi." And then') == 'He said "hi."'
    run, hub, t = _chat_runner(lambda text, system: CUT_REPLY)
    run.hub.cmds.append({"cmd": "voice", "text": "have you played this before"})
    run.step()
    _step_until(run, t, lambda: run._chat_pending is None)
    assert _roberto_said(hub)[-1] == "I've played this game a few times, but I always enjoy it."


def test_chat_asks_for_45_tokens_and_reactions_for_fewer() -> None:
    caps: list[tuple[str, int]] = []

    def model(text: str, system: str, max_tokens: int = 0) -> str:
        caps.append((text, max_tokens))
        return "Okay!"

    reader = _reader()
    run, hub, t = _person_runner(model, reader=reader)
    run.chat_takes_tokens = True
    t[0] += 8.0
    reader.events.append(ev("gesture", "thumbs_up"))
    run.step()
    _step_until(run, t, lambda: run._chat_pending is None)
    _voice(run, hub, t, "tell me a joke")
    assert caps[0] == ("(The person gives you a thumbs up.)", phrases.REACT_MAX_TOKENS)
    assert caps[-1] == ("tell me a joke", phrases.CHAT_MAX_TOKENS) and phrases.CHAT_MAX_TOKENS == 45
    assert phrases.REACT_MAX_TOKENS < phrases.CHAT_MAX_TOKENS


def test_a_reaction_suggesting_a_taken_cell_is_not_said() -> None:
    g = _human_turn()
    g.board = ["X", "", "", "", "O", "", "", "", "X"]
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0))
    out = g.on_react_reply("Thanks! Bottom right corner next?", ask, 1.0)
    assert _says(out) == [ask.fallback] and any(isinstance(a, actions.Log) and "bottom right" in a.text for a in out)
    g2 = _human_turn()
    g2.board = list(g.board)
    ask2 = _react_chat(g2.on_person(ev("gesture", "thumbs_up"), 0.0))
    assert _says(g2.on_react_reply("Thanks! The top right next?", ask2, 1.0)) == ["Thanks! The top right next?"]


def test_praise_for_a_move_needs_a_new_red_x() -> None:
    g = _human_turn()
    g.spoke(0.0, "Your turn!")  # Roberto's last line; no X since
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 10.0))
    assert _says(g.on_react_reply("Great move, Kai!", ask, 11.0)) == [ask.fallback]
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.g.board = ["X", "", "", "", "O", "", "", "", ""]
    d.world = list(d.g.board)
    ask = _react_chat(d.g._accept_human(1, 20.0))
    assert _says(d.g.on_react_reply("Nice move, sneaky!", ask, 21.0)) == ["Nice move, sneaky!"]
    over = _human_turn()
    over.phase, over.winner = "over", "X"  # a good sport's "well played" after a win is fine
    over.spoke(0.0, "You beat me. Well played!")
    ask = _react_chat(over.on_person(ev("mood", "happiness"), 10.0))
    assert _says(over.on_react_reply("Well played, champ!", ask, 11.0)) == ["Well played, champ!"]


def test_no_reaction_offers_easier_play_on_a_sad_face() -> None:
    g = _human_turn(quiet=True, level="hard", personalize=True)
    g.phase, g.winner = "over", "O"
    assert g.on_person(ev("mood", "sadness"), 40.0) == []  # FER+ "sad": no comfort, no offer


def test_a_chat_reply_suggesting_a_taken_cell_gets_the_canned_line() -> None:
    run, hub, t = _chat_runner(lambda text, system: "Good question! Try the centre next?")
    run.game.board[4], run.game.board[0] = "O", "X"
    run.hub.cmds.append({"cmd": "voice", "text": "where now"})
    run.step()
    _step_until(run, t, lambda: run._chat_pending is None)
    assert _roberto_said(hub)[-1] == phrases.CHAT_FALLBACK_TURN.format(who="X")


def test_chat_memory_is_cleared_at_new_game() -> None:
    asked: list[str] = []
    run, hub, t = _chat_runner(lambda text, system: asked.append(system) or "Sure thing!")
    _voice(run, hub, t, "tell me a joke")
    _voice(run, hub, t, "another one")
    assert "Earlier: Person: tell me a joke" in asked[-1]
    run.hub.cmds.append({"cmd": "new_game"})
    run.step()
    _voice(run, hub, t, "and a third")
    assert "Earlier:" not in asked[-1]


def test_new_game_starts_only_with_enough_black_cubes() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares = [True, True, False, False, False]
    assert _says(g.new_game(0.0)) == [] and g.phase == "idle"
    said = _stock_ticks(g, 0.0, 10.0)
    assert said == ["Please put my black cubes on the staging squares: I see 2 of 5."] and g.phase == "idle"
    g.staged_squares = [True, True, True, True, False]  # four: enough when the person starts
    said = _stock_ticks(g, 10.0, 10.4)
    assert g.phase == "human" and said == ["New game! You're X, you go first."]


def test_roberto_opening_needs_five_and_few_squares_need_fewer() -> None:
    g = roberto_game.RobertoGame(quiet=True, robot_first=True)
    g.staged_squares = [True, True, True, True, False]
    g.new_game(0.0)
    assert g.phase == "idle"
    assert _stock_ticks(g, 0.0, 5.0) == ["Please put my black cubes on the staging squares: I see 4 of 5."]
    two = roberto_game.RobertoGame(quiet=True)
    two.staged_squares = [True, True]
    two.new_game(0.0)
    assert two.phase == "human"  # at most N: two squares, two cubes
    one = roberto_game.RobertoGame(quiet=True)
    one.staged_squares = [False]
    one.new_game(0.0)
    assert _stock_ticks(one, 0.0, 5.0) == ["Please put my black cube on the staging square: I see 0."]
    sim = roberto_game.RobertoGame(quiet=True)  # no board camera: no check
    sim.new_game(0.0)
    assert sim.phase == "human"


def test_the_staging_check_comes_after_the_clear_board(no_hardware: None) -> None:
    eye = CubeEye(5, [True, False, False, False, False])
    eye.board[4] = "X"  # last game's cube still on the board
    hub, t = FakeHub([]), [0.0]
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        vision=eye, grab=lambda: "frame", clock=lambda: t[0], log=lambda s: None,
    )  # fmt: skip
    eye.allow = False  # the reference refuses: a cube is on cell 4
    _tick(run, t)
    hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 3)
    assert run.game.phase == "idle" and "Clear the board, then we start!" in _roberto_said(hub)
    eye.board[4] = ""
    _tick(run, t, 15)
    assert run.game.phase == "idle"
    assert _roberto_said(hub)[-1] == "Please put my black cubes on the staging squares: I see 1 of 5."
    eye.cubes = [True] * 4 + [False]
    _tick(run, t, 2)
    assert run.game.phase == "human" and _roberto_said(hub)[-1].startswith("New game!")


def test_roberto_announces_his_move_when_the_arm_starts(no_hardware: None) -> None:
    run, hub = _runner([{"cmd": "new_game"}], quiet=True)
    _steps(run, 2)
    hub.cmds.append({"cmd": "set_cell", "cell": 4, "mark": "X"})
    _steps(run, 1)  # the X is seen and the placement starts in this step
    said = _roberto_said(hub)
    cell = run.game.pending
    assert cell is not None
    assert said[-1] in phrases.ANNOUNCE_POOL["normal"]  # as the arm starts, before it is home
    _steps(run, 4)
    said = _roberto_said(hub)
    assert said[-1] == "Your turn!" and not any(s.endswith(". Your turn!") for s in said)


def test_a_held_or_cubeless_place_says_nothing_yet(no_hardware: None) -> None:
    run, hub, eye, arm, t = _guarded()
    assert _held_place(run, eye, t) is not None
    assert not set(_roberto_said(hub)) & set(phrases.ANNOUNCE_POOL["normal"])
    _tick(run, t, run.monitor.clear_frames + 1)
    assert run.moving() and _roberto_said(hub)[-1] in phrases.ANNOUNCE_POOL["normal"]
    arm.stop.set()
    run.worker.join(2.0)
    arm2, eye2 = RecArm(), CubeEye(2)
    run2, hub2, _ = _gated(arm2, eye2)
    run2.run_actions(run2.game._gate(50.0))
    assert not any(s.startswith("I'll take") for s in _roberto_said(hub2))


def test_no_think_after_a_quip_or_for_a_forced_move() -> None:
    d = Drive(roberto_game.RobertoGame())  # gestures on
    d.start()
    d.human(4)
    assert d.gestures.count("think") == 1  # a free choice: he thinks
    d2 = Drive(roberto_game.RobertoGame())
    d2.start()
    d2.g.board = ["O", "O", "", "", "X", "", "", "", ""]
    d2.world = list(d2.g.board)
    d2.human(2)  # blocks his line: a "blocked" quip, then his move
    assert "think" not in d2.gestures and d2.places
    d3 = Drive(roberto_game.RobertoGame())
    d3.start()
    d3.g.board = ["O", "O", "", "X", "", "", "", "", "X"]
    d3.world = list(d3.g.board)
    d3.human(7)  # no threat, no quip: he wins on cell 2 at once
    assert "think" not in d3.gestures and d3.places == [2]


@pytest.mark.parametrize(
    "cmd", [{"cmd": "board_clear"}, {"cmd": "voice", "text": "The board is clear!"},
            {"cmd": "voice", "text": "the board is empty now"}],
)  # fmt: skip
def test_the_board_is_clear_retakes_the_reference_by_force(no_hardware: None, cmd: dict) -> None:
    run, hub, eye, logs, t = _ghost_runner()
    hub.cmds.append(cmd)
    _tick(run, t, 2)
    assert eye.resets.count(True) == 1
    assert any("board reference re-taken" in s and "board is clear" in s for s in logs)
    assert run.game.phase == "human" and _roberto_said(hub)[-1].startswith("New game!")


def test_the_board_is_clear_never_wipes_a_game_on_record(no_hardware: None) -> None:
    run, hub, eye, logs, t = _ghost_runner()
    run.game.board[0] = "X"  # a piece on record: the cubes would become background
    hub.cmds.append({"cmd": "voice", "text": "the board is clear"})
    _tick(run, t, 2)
    assert True not in eye.resets and any("board clear ignored" in s for s in logs)
    acts = roberto_game.RobertoGame(quiet=True).on_voice("the board is clear", 0.0)
    assert not any(isinstance(a, actions.Chat) for a in acts)  # never a question for the model


def test_ur_arm_logs_one_timing_line_per_job(monkeypatch: pytest.MonkeyPatch) -> None:
    import gesture

    logs: list[str] = []
    arm = arm_bridge.UrArm(_lab(), log=logs.append)
    t = [0.0]

    def tick() -> float:
        t[0] += 0.25
        return t[0]

    arm.clock = tick
    moves: list[str] = []
    monkeypatch.setattr(arm_bridge.P, "ready", lambda: (True, "", phrases.HOME))
    monkeypatch.setattr(arm_bridge.P, "run_move", lambda m, env, scale=1.0, start=None, accel=None: moves.append(m.label) or m.waypoints[-1])
    monkeypatch.setattr(arm_bridge.P, "gripper", lambda a, p=90: {"OBJ": 2, "POS": 170} if a == "close" else {"OBJ": 3, "POS": p})
    steps = arm.plan_place(4, 0)
    assert arm.place(4, 0).ok
    timing = [s for s in logs if s.startswith("arm timing:")]
    assert len(timing) == 1, logs
    line = timing[0]
    assert line.startswith("arm timing: place on cell 4: total ") and "ready 0.25 s" in line
    assert line.count(" 0.25 s") == len(steps) + 1  # ready and every move and grip
    for st in steps:
        assert f"{st.label} 0.25 s" in line
    monkeypatch.setattr(gesture, "play", lambda name, scale, guard=True: None)
    logs.clear()
    assert arm.gesture("nod").ok
    assert [s for s in logs if s.startswith("arm timing:")] == ["arm timing: gesture nod: total 0.25 s"]
    logs.clear()
    monkeypatch.setattr(arm_bridge.P, "ready", lambda: (False, "not in Remote", phrases.HOME))
    assert not arm.place(4, 0).ok  # a refused job still gets its line
    assert [s for s in logs if s.startswith("arm timing:")] == [
        "arm timing: place on cell 4: total 0.75 s; ready 0.25 s"
    ]


def test_a_hand_sign_while_roberto_talks_is_answered_when_he_is_free() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.new_game(0.0)
    g.spoke(20.0, "I'll take the top left. Your turn!")  # quiet until about 23.7 s
    assert g.on_person(ev("gesture", "thumbs_up"), 21.0) == []
    assert not any(isinstance(a, actions.Chat) for a in g.tick(22.0))
    ask = _react_chat(g.tick(23.8))
    assert "thumbs up" in ask.text
    assert not any(isinstance(a, actions.Chat) for a in g.tick(30.0))  # answered once


def test_a_kept_hand_sign_expires_after_four_seconds() -> None:
    g = _human_turn(quiet=True)
    g.spoke(20.0, "x" * 100)  # quiet until 28 s
    g.on_person(ev("gesture", "victory"), 21.0)
    out = g.tick(25.2)
    assert not any(isinstance(a, actions.Chat) for a in out) and any(isinstance(a, actions.Log) for a in out)
    assert not any(isinstance(a, actions.Chat) for a in g.tick(29.0))


def test_a_hand_sign_waits_for_a_busy_chat_but_not_for_the_cooldown() -> None:
    g = _human_turn(quiet=True)
    g.chat_busy = True
    assert g.on_person(ev("gesture", "thumbs_up"), 10.0) == []
    g.tick(11.0)
    g.chat_busy = False
    assert "thumbs up" in _react_chat(g.tick(12.0)).text
    g2 = _human_turn(quiet=True)
    assert _react_chat(g2.on_person(ev("gesture", "thumbs_down"), 0.0))
    assert g2.on_person(ev("gesture", "thumbs_up"), 2.0) == []  # the cooldown: dropped, not kept
    assert not any(isinstance(a, actions.Chat) for a in g2.tick(phrases.REACT_COOLDOWN_S + 0.5))
    g3 = _human_turn(quiet=True)
    g3.spoke(0.0, "Hello there!")
    g3.on_person(ev("mood", "happiness"), 0.5)  # a mood is never kept
    assert not any(isinstance(a, actions.Chat) for a in g3.tick(3.0))


def test_the_ui_gets_the_staging_squares_and_the_next_pick(no_hardware: None) -> None:
    eye = CubeEye(3, [False, True, True])
    hub = FakeHub([])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        vision=eye, grab=lambda: "frame", log=lambda s: None,
    )  # fmt: skip
    run.step()
    assert hub.states[-1]["staging"] == [False, True, True] and hub.states[-1]["next_square"] == 2
    eye.cubes = [False] * 3
    run.step()
    assert hub.states[-1]["staging"] == [False] * 3 and hub.states[-1]["next_square"] is None
    assert "person_debug" not in hub.states[-1]
    sim, simhub = _runner([])
    sim.step()
    assert simhub.states[-1]["staging"] == [True] and simhub.states[-1]["next_square"] == 1
    sim.world.staged = False
    sim.step()
    assert simhub.states[-1]["staging"] == [False] and simhub.states[-1]["next_square"] is None


def test_person_debug_publishes_the_readers_telemetry(monkeypatch: pytest.MonkeyPatch) -> None:
    from mac import person as PR  # noqa: N812

    made: list[tuple] = []

    class Fake:
        present = True

        def __init__(self, index: int, **kw) -> None:
            made.append((index, kw))

        def poll(self) -> list:
            return []

        def telemetry(self) -> dict:
            return {"fps": 5.0, "face": True}

    monkeypatch.setattr(PR, "PersonReader", Fake)
    parse = cli.build_parser().parse_args
    assert parse(["--sim"]).person_debug is False
    reader = web_runner.start_person_reader(parse(["--sim", "--person-camera", "1", "--person-debug"]))
    assert made == [(1, {"debug": True, "age": True})]
    web_runner.start_person_reader(parse(["--sim", "--person-camera", "1"]))
    assert made[-1] == (1, {"debug": False, "age": True})  # no debug: the reader as before
    run, hub = _runner([])
    run.person, run.person_debug = reader, True
    run.step()
    assert hub.states[-1]["person_debug"] == {"fps": 5.0, "face": True}


def test_new_game_tidies_from_a_snapshot_taken_before_the_record_is_reset() -> None:
    g = _finished()
    g.observed[8] = "X"  # the camera reads that cube red: not his
    g.observed[4] = ""  # no cube seen there
    acts = g.new_game(10.0)
    assert _says(acts) == [phrases.CLEAR_MINE_LINE]
    assert _clears(acts) == [(0, 1)]  # the lowest free square
    assert g.board == G.empty_board() and g.phase == "clearing" and g.busy == "clear"
    # The camera still gets the finished board: an unsure black cube reads O, not X (A5).
    assert g.expected_board() == FINISHED
    _cleared(g, 0, 1, 11.0)
    assert g.expected_board() == G.empty_board() and g.phase == "idle"


def test_tidying_goes_one_cube_at_a_time_and_never_records_an_o() -> None:
    g = _finished()
    acts = g.new_game(10.0)
    assert _clears(acts) == [(0, 1)]
    assert not _clears(g.tick(10.5)) and not _clears(g.new_game(10.6))  # the arm is busy
    assert _clears(_cleared(g, 0, 1, 11.0)) == [(4, 2)]
    assert g.board == G.empty_board() and g.busy == "clear"
    assert _clears(_cleared(g, 4, 2, 12.0)) == [(8, 3)]
    out = _cleared(g, 8, 3, 13.0)
    assert not _clears(out) and _says(out) == [phrases.CLEAR_RED_LINE]
    assert g.board == G.empty_board() and g.phase == "idle" and g.busy is None
    assert g.message == "put your red cubes aside, then say the board is clear"


def test_tidying_uses_only_free_squares_within_the_staging_squares() -> None:
    g = _finished()
    g.free_squares = [3, 5]  # Square 6 is free but not in use (five squares)
    assert _clears(g.new_game(10.0)) == [(0, 3)]
    out = _cleared(g, 0, 3, 11.0)
    # No free square for the centre or the bottom right: each skipped, the person asked.
    assert not _clears(out)
    said = _says(out)
    assert said == [
        phrases.CLEAR_FAILED_LINE.format(cell=phrases.cell_name(4)),
        phrases.CLEAR_FAILED_LINE.format(cell=phrases.cell_name(8)),
        phrases.CLEAR_RED_LINE,
    ]
    assert any(isinstance(a, actions.Log) and "no free staging square" in a.text for a in out)
    sim = _finished()
    sim.staged_squares = sim.free_squares = None  # --sim: no camera reads the squares
    assert _clears(sim.new_game(10.0)) == [(0, 0)]


def test_new_game_without_roberto_cubes_on_the_board_tidies_nothing() -> None:
    g = _finished()
    g.observed = ["X", "X", "X", "", "", "", "", "", ""]  # his cubes gone or read red
    acts = g.new_game(10.0)
    assert not _clears(acts) and _says(acts) == [phrases.CLEAR_RED_LINE]
    assert g.phase == "idle" and g._wait_clear
    fresh = roberto_game.RobertoGame(quiet=True)  # nothing on record: leftovers at start-up
    fresh.observed = ["", "O", "", "", "", "", "", "", ""]
    assert _says(fresh.new_game(1.0)) == ["Clear the board, then we start!"]
    empty = _finished()
    empty.observed = G.empty_board()
    empty.staged_squares = [True] * 5
    assert not _clears(acts := empty.new_game(10.0)) and empty.phase == "human"
    assert _says(acts) == ["New game! You're X, you go first."]


def test_a_clean_grasp_miss_is_skipped_and_the_person_asked() -> None:
    g = _finished()
    g.new_game(10.0)
    why = "the grasp found no cube"  # the retreat home went fine: the arm says skip
    out = _arm_back(g, actions.ArmResult("clear", False, why, cell=0, square=1, skip=True), 11.0)
    assert any(isinstance(a, actions.Log) and why in a.text for a in out)
    assert _says(out) == [phrases.CLEAR_FAILED_LINE.format(cell=phrases.cell_name(0))]
    assert _clears(out) == [(4, 1)]  # Square 2 never got that cube: still free
    assert g.board == G.empty_board() and g.phase == "clearing"


@pytest.mark.parametrize(
    "why",
    [
        "pendant is not in Remote: commands would be silently ignored", "the arm is not at home",
        "down to cube: the arm did not arrive within 25 s. Sent stopj: it decelerates and stays where it is.",
        "down to square: refused: the arm is not where the move starts: 0.80 deg off (limit 0.50)",
        "the grasp found no cube; halted", "crashed: TimeoutExpired",
    ],
)  # fmt: skip
def test_any_other_failed_clear_is_a_fault_and_the_cube_stays_targeted(why: str) -> None:
    g = _finished()
    g.new_game(10.0)
    out = _arm_back(g, actions.ArmResult("clear", False, why, cell=0, square=1), 11.0)
    assert g.phase == "fault" and g.tidying() and not _clears(out)
    assert _says(out) == [phrases.FAILED_LINE]
    g.on_command({"cmd": "reset_arm"}, 12.0)
    assert _clears(_arm_back(g, actions.ArmResult("retreat", True), 13.0)) == [(0, 1)]


def test_a_crashed_clear_takes_holding_from_the_arm(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()

    def crash(cell: int, square: int, park: bool = False) -> actions.ArmResult:
        arm.holding = True  # it got the cube, then the ssh call blew up
        raise RuntimeError("TimeoutExpired")

    arm.clear = crash
    hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 1)
    run.worker.join(2.0)
    _tick(run, t, 1)
    assert run.game.phase == "fault" and run.game.holding and run.game.board == G.empty_board()


def test_the_same_plan_refusal_for_every_cube_is_said_once() -> None:
    g = _finished()
    g.staged_squares, g.free_squares = [False], [0]  # the default one square, no staging_z
    said = _plan_refused(g, g.new_game(10.0))
    assert said == [phrases.CLEAR_MINE_LINE, phrases.CLEAR_HAND_LINE]
    assert g.phase == "idle" and g._wait_clear and not g.tidying()
    mixed = _finished()
    said = _plan_refused(mixed, mixed.new_game(10.0), ok_cells=(0, 8))
    assert said == [phrases.CLEAR_MINE_LINE, phrases.CLEAR_HAND_LINE]  # one cube left: one line, not the red one


def test_a_clear_halted_with_the_cube_held_puts_it_on_its_square_after_reset() -> None:
    g = _finished()
    g.new_game(10.0)
    out = g.on_arm_done(actions.ArmResult("clear", False, "halted", cell=0, square=1, holding=True), 11.0)
    assert g.phase == "fault" and g.holding and g.board == G.empty_board()
    out = g.on_command({"cmd": "reset_arm"}, 12.0)
    assert any(isinstance(a, actions.Retreat) for a in out)
    out = _arm_back(g, actions.ArmResult("retreat", True, holding=True), 13.0)
    assert _clears(out) == [(0, 1)] and g.phase == "clearing"  # carried to the same square
    out = _cleared(g, 0, 1, 14.0)
    assert _clears(out) == [(4, 2)] and g.board == G.empty_board() and not g.holding


def test_a_clear_halted_after_the_release_goes_on_with_the_next_cube() -> None:
    g = _finished()
    g.new_game(10.0)
    g.on_arm_done(actions.ArmResult("clear", False, "halted", cell=0, square=1, released=True), 11.0)
    g.on_command({"cmd": "reset_arm"}, 12.0)
    out = _arm_back(g, actions.ArmResult("retreat", True), 13.0)
    assert _clears(out) == [(4, 2)] and g.board == G.empty_board()


def test_tidying_waits_for_an_open_palm_and_a_moved_board() -> None:
    g = _finished()
    g.new_game(10.0)
    g.on_person(ev("gesture", "open_palm"), 10.5)  # New Game itself drops a stale palm hold
    out = _cleared(g, 0, 1, 11.0)
    assert not _clears(out) and g.busy is None and g.message == "waiting: open palm"
    assert not _clears(g.tick(11.5))
    g.on_person(ev("gesture", "none"), 12.0)
    assert _clears(g.tick(12.2)) == [(4, 2)]
    m = _finished()
    m.board_moved = True
    assert not _clears(m.new_game(10.0))
    m.board_moved = False
    assert _clears(m.tick(11.0)) == [(0, 1)]


def test_after_tidying_the_red_prompt_then_the_staging_check_then_the_start() -> None:
    g = _finished()
    g.new_game(10.0)
    _cleared(g, 0, 1, 11.0)
    _cleared(g, 4, 2, 12.0)
    assert _says(_cleared(g, 8, 3, 13.0)) == [phrases.CLEAR_RED_LINE]
    g.staged_squares = [True, True, True, False, False]  # one cube short
    assert _says(g.on_vision(G.empty_board(), True, True, 20.0)) == [] and g.phase == "idle"
    said = _stock_ticks(g, 20.0, 23.0)
    assert said == ["Please put my black cubes on the staging squares: I see 3 of 5."]
    g.staged_squares = [True, True, True, True, False]
    assert _stock_ticks(g, 23.0, 23.4) == ["New game! You're X, you go first."] and g.phase == "human"


def test_hand_placed_asks_the_person_to_put_the_black_cubes_back() -> None:
    g = _finished(hand_placed=True)  # --no-arm: the arm never moves
    acts = g.new_game(10.0)
    assert not _clears(acts) and _says(acts) == [phrases.CLEAR_HAND_LINE] and g.phase == "idle"


def test_sim_arm_clears_and_ur_arm_clear_refuses_an_unprobed_square() -> None:
    r = arm_bridge.SimArm(0.0, log=lambda s: None).clear(4, 2)
    assert r.ok and r.what == "clear" and r.cell == 4 and r.square == 2
    one = arm_bridge.UrArm(_lab(), log=lambda s: None).clear(4, 0)  # no staging_z: clear_plan refuses
    assert not one.ok and "no probed height" in one.why and one.skip
    assert arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5).clear(4, 5).skip  # Square 6 not in use


def test_ur_arm_clear_runs_the_clear_plan_once_ready(monkeypatch: pytest.MonkeyPatch) -> None:
    logs: list[str] = []
    arm = arm_bridge.UrArm(LAB_1125, log=logs.append, staging_squares=5)
    rec = _one_call_nuc(monkeypatch)
    steps = arm_bridge.P.clear_plan(LAB_1125, 4, 3)  # place.py squares are 1-based
    r = arm.clear(4, 2)
    assert r.ok and r.what == "clear" and r.cell == 4 and r.square == 2 and not arm.holding
    moves = [s for s in steps if isinstance(s, plan.Move)]
    assert rec["ready"] == 1
    assert [label for label, _ in rec["starts"]] == [m.label for m in moves]
    assert [s for _, s in rec["starts"]] == [phrases.HOME] + [m.waypoints[-1] for m in moves[:-1]]
    assert rec["grips"] == [("open", arm_bridge.P.RELEASE_POS), ("close", arm_bridge.P.OPEN_POS), ("open", arm_bridge.P.RELEASE_POS)]
    assert [s for s in logs if s.startswith("arm timing: clear cell 4 to Square 3: total ")]
    assert not arm.clear(4, 5).ok  # Square 6 not in use


def test_ur_arm_clear_grasp_miss_halt_and_a_held_cube(monkeypatch: pytest.MonkeyPatch) -> None:
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    rec = _one_call_nuc(monkeypatch, grip=lambda a, p=90: {"OBJ": 2, "POS": 60} if a == "close" else {"OBJ": 3, "POS": p})
    r = arm.clear(4, 2)
    assert not r.ok and r.why == "the grasp found no cube" and not r.holding and r.skip
    assert rec["ready"] == 2  # the clear and the retreat home
    def halt_the_way_up(m, env, scale=1.0, start=None, accel=None):
        if m.label == "up":  # the retreat's first move, straight up from the cell
            raise arm_bridge.P.Halted(m.label, None)
        return tuple(m.waypoints[-1])

    monkeypatch.setattr(arm_bridge.P, "run_move", halt_the_way_up)
    low = arm_q_over_cell(arm, 4)
    readies = iter([phrases.HOME, low])  # the clear starts at home; the miss leaves the arm down at the cell
    monkeypatch.setattr(arm_bridge.P, "ready", lambda: (True, "", next(readies)))
    r = arm.clear(4, 2)  # a miss whose retreat was halted: not a skip
    assert r.why == "the grasp found no cube; halted" and not r.skip
    monkeypatch.setattr(arm_bridge.P, "ready", lambda: (False, "pendant is not in Remote", phrases.HOME))
    assert not arm.clear(4, 2).skip
    halt_at_release = lambda a, p=90: (  # noqa: E731
        {"halted": True} if (a, p) == ("open", arm_bridge.P.RELEASE_POS) and arm.holding
        else {"OBJ": 2, "POS": 170} if a == "close" else {"OBJ": 3, "POS": p}
    )
    _one_call_nuc(monkeypatch, grip=halt_at_release)
    r = arm.clear(4, 2)
    assert r.why == "halted" and r.holding and arm.holding and not r.released
    rec = _one_call_nuc(monkeypatch)
    r = arm.clear(4, 2)  # the held cube: no pick, straight onto the square
    assert r.ok and not arm.holding
    assert rec["grips"] == [("open", arm_bridge.P.RELEASE_POS)]
    assert "down to cube" not in [label for label, _ in rec["starts"]]


def test_a_hand_over_the_board_holds_the_next_clear(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()
    eye.occluded = True
    _tick(run, t, 2)
    hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 1)
    assert isinstance(run.deferred, actions.ClearCube) and not run.moving() and arm.clears == []
    assert run.game.busy == "clear" and run.game.phase == "clearing"
    eye.occluded = False
    _tick(run, t, run.monitor.clear_frames + 1)
    run.worker.join(2.0)
    assert arm.clears[0] == (0, 1)


def test_new_game_during_a_held_clear_keeps_tidying(no_hardware: None) -> None:
    """Lab 2026-12-09 11:42: a hand over the board held the first clear, New
    Game gave the tidy-up up for good. Now he says he is on it and clears
    once the hand is gone."""
    run, hub, eye, arm, t = _tidy_runner()
    eye.occluded = True
    _tick(run, t, 2)
    hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 1)
    assert isinstance(run.deferred, actions.ClearCube)
    hub.cmds.append({"cmd": "new_game"})  # the arm stands (held)
    _tick(run, t, 1)
    assert run.game.phase == "clearing" and _roberto_said(hub)[-1] == phrases.TIDY_BUSY_LINE
    eye.occluded = False
    _tick(run, t, run.monitor.clear_frames + 2)
    assert run.worker is not None  # the clear went to the arm
    run.worker.join(2.0)
    assert arm.clears and arm.clears[0][0] == 0


def test_the_runner_tidies_with_the_snapshot_and_keeps_the_reference(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()
    arm.go.clear()  # the first clear runs until released
    hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 1)
    assert run.game.phase == "clearing" and run.moving()
    assert eye.expected[-1] == FINISHED  # A5: unsure black cubes still read O
    hub.cmds.append({"cmd": "voice", "text": "the board is clear"})  # not while tidying
    _tick(run, t, 2)
    assert eye.resets == [False] and not run.force_ref  # only New Game's own try, before tidying
    arm.go.set()
    for _ in range(12):
        if run.worker is not None:
            run.worker.join(2.0)
        for c, _ in arm.clears:  # the arm moved them: the camera sees them gone
            eye.board[c] = ""
        _tick(run, t, 1)
    assert arm.clears == [(0, 1), (4, 2), (8, 3)] and True not in eye.resets
    assert run.game.board == G.empty_board()
    said = [text for _, text, _ in hub.lines]
    assert said.index(phrases.CLEAR_MINE_LINE) < said.index(phrases.CLEAR_RED_LINE)
    assert not any(s in said for s in (phrases.ROBOT_ADDED_LINE, *phrases.REMOVED_LINES)), said
    eye.board = G.empty_board()  # the person puts the red cubes aside
    _tick(run, t, 4)
    assert run.game.phase == "human" and said.index(phrases.CLEAR_RED_LINE) < len(said)
    assert "New game! You're X, you go first." in [text for _, text, _ in hub.lines]


def test_sim_new_game_tidies_black_then_asks_for_red_then_starts(no_hardware: None) -> None:
    run, hub = _runner([], quiet=True)
    run.world.board = list(FINISHED)
    run.game.board, run.game.phase, run.game.winner = list(FINISHED), "over", "O"
    _steps(run, 2)
    hub.cmds.append({"cmd": "new_game"})
    _steps(run, 10)
    assert run.world.board == ["", "X", "X", "", "", "", "", "", ""]  # his cubes on the squares
    assert run.world.staged and run.game.phase == "idle" and run.game.board == G.empty_board()
    said = [text for _, text, _ in hub.lines]
    assert said.index(phrases.CLEAR_MINE_LINE) < said.index(phrases.CLEAR_RED_LINE)
    hub.cmds.append({"cmd": "board_clear"})  # --sim: the person cleared the red ones
    _steps(run, 3)
    assert run.world.board == G.empty_board() and run.game.phase == "human"


# yes and no answers move the arm


@pytest.mark.parametrize(
    ("line", "gesture"),
    [
        ("Yes, I really am a robot arm.", "nod"), ("Yeah, that was close!", "nod"), ("Sure thing!", "nod"),
        ("yes.", "nod"), ("No, I never cheat.", "no"), ("Nope, not today.", "no"),
        ("I think so.", None), ("No problem, take your time.", None), ("No worries!", None),
        ("Yesterday I won three games.", None), ("Nobody beats me.", None), ("Surely you jest.", None),
        ("Yep, I'm a real robot arm.", "nod"), ("Yup!", "nod"), ("Definitely, every day.", "nod"),
        ("Of course I can see the board.", "nod"), ("Absolutely.", "nod"), ("Nah, not today.", "no"),
        ("Definitely not, I never cheat.", "no"), ("Of course not!", "no"), ("Nachos sound great.", None),
        ("Yepper", None), ("Indeed I am.", "nod"), ("Course you can.", None),
    ],
)  # fmt: skip
def test_a_yes_or_no_answer_nods_or_says_no(line: str, gesture: str | None) -> None:
    g = _human_turn()
    acts = g.answer_gesture(line, line, 20.0)
    assert _moves(acts) == ([gesture] if gesture else [])
    if gesture:
        assert g.busy == "gesture"


def test_an_answer_gesture_follows_the_reaction_rules() -> None:
    tagged = _human_turn()
    assert tagged.answer_gesture("Yes! [GESTURE: wave]", "Yes!", 20.0) == []  # it chose its own
    for why, setup in (
        ("busy", lambda g: setattr(g, "busy", "place")),
        ("not now", lambda g: setattr(g, "phase", "robot")),
        ("palm", lambda g: setattr(g, "palm_hold", True)),
        ("no social motion", lambda g: setattr(g, "social_motion", False)),
        ("cooldown", lambda g: setattr(g, "_reacted_at", 15.0)),  # a reaction 5 s ago
    ):
        g = _human_turn()
        setup(g)
        acts = g.answer_gesture("Yes, of course.", "Yes, of course.", 20.0)
        assert _moves(acts) == [], why
        assert any(isinstance(a, actions.Log) and "answer gesture nod skipped" in a.text for a in acts), why
    assert _human_turn(quiet=True).answer_gesture("Yes.", "Yes.", 20.0) == []
    g = _human_turn()
    assert _moves(g.answer_gesture("No.", "No.", 20.0)) == ["no"]
    g.on_arm_done(actions.ArmResult("gesture", True), 23.0)
    assert _moves(g.answer_gesture("Yes.", "Yes.", 24.0)) == []  # the shared cooldown


def test_the_models_yes_moves_the_arm_but_a_canned_line_does_not(no_hardware: None) -> None:
    arm: list[str] = []
    run, hub, t = _chat_runner(lambda text, ctx: "Yes, I'm a real UR3e arm.")
    run.game.quiet = False
    run.arm = arm_bridge.SimArm(0.0, log=arm.append)
    _voice(run, hub, t, "are you a real robot")
    if run.worker is not None:
        run.worker.join(2.0)
    assert _roberto_said(hub)[-1] == "Yes, I'm a real UR3e arm." and "[sim arm] gesture nod" in arm
    run2, hub2, t2 = _chat_runner(None)  # no model: the canned line, no gesture
    run2.game.quiet = False
    arm2: list[str] = []
    run2.arm = arm_bridge.SimArm(0.0, log=arm2.append)
    _voice(run2, hub2, t2, "are you a real robot")
    assert arm2 == []


def test_a_human_move_is_never_acknowledged_with_a_nod() -> None:
    #: the nod takes ~2.8 s, too long for every move; it stays
    # for yes answers, praise and reactions.
    d = Drive(roberto_game.RobertoGame(quiet=False))
    d.start()
    for _ in range(4):
        if d.g.phase == "over":
            break
        d.world[first_legal(d.world)] = "X"
        for _ in range(6):
            d.see()
    assert d.places and "nod" not in d.gestures


def test_the_next_clear_waits_for_a_fresh_board_frame_with_the_arm_idle() -> None:
    # F1: a clear chained in the same step never let the guard see the board.
    g = _finished()
    g.new_game(10.0)
    assert not _clears(g.on_arm_done(actions.ArmResult("clear", True, cell=0, square=1), 11.0))
    assert not _clears(g.tick(11.1)) and g.busy is None  # no frame yet
    assert _clears(_frame(g, 11.4)) == [(4, 2)]
    g.on_arm_done(actions.ArmResult("clear", False, "halted", cell=4, square=2), 12.0)
    g.on_command({"cmd": "reset_arm"}, 13.0)
    out = g.on_arm_done(actions.ArmResult("retreat", True), 14.0)
    assert _says(out) == [phrases.CLEAR_RESUME_LINE] and not _clears(out)  # after Reset arm too
    assert not _clears(g.tick(14.1))
    assert _clears(_frame(g, 14.4)) == [(4, 2)]


def test_a_hand_over_the_board_during_a_clear_holds_the_next_one(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()
    arm.go.clear()  # the first clear runs until released
    hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 1)
    assert run.moving() and arm.clears == [(0, 1)]
    eye.occluded = True  # a hand reaches over the board while the arm is out
    _tick(run, t, 5)
    arm.go.set()
    run.worker.join(2.0)
    eye.board[0] = ""
    _tick(run, t, 5)  # the result (parked above Square 2), the settle, frames with the hand
    assert arm.parks == [True] and arm.homes == 0  # held: the parked arm stays still
    assert arm.clears == [(0, 1)] and isinstance(run.deferred, actions.ClearCube) and not run.moving()
    eye.occluded = False
    for _ in range(run.monitor.clear_frames + 8):  # the guard lets it go: home first, then the clear
        _tick(run, t, 1)
        if run.worker is not None:
            run.worker.join(2.0)
    assert arm.homes == 1 and arm.clears[:2] == [(0, 1), (4, 2)]


def test_clear_uses_staging_from_the_same_frame_as_the_board(monkeypatch) -> None:
    run, _, eye, _, t = _tidy_runner()
    observe = eye.observe

    def full_staging(frame):
        eye.free = []
        return observe(frame)

    monkeypatch.setattr(eye, "observe", full_staging)
    run.step()
    assert not _clears(run.game.new_game(t[0]))


def test_a_clear_is_checked_again_when_it_really_starts() -> None:
    # F5: a held ClearCube kept its issue-time square and cell.
    g = _finished()
    assert _clears(g.new_game(10.0)) == [(0, 1)]
    g.free_squares = [2, 3, 4]  # a cube went onto Square 2 meanwhile
    c, acts = g.recheck_clear(actions.ClearCube(0, 1), 10.5)
    assert c == actions.ClearCube(0, 2) and _says(acts) == []
    moved = _finished()
    moved.new_game(10.0)
    moved.observed[0] = ""  # the person took that cube away
    c, acts = moved.recheck_clear(actions.ClearCube(0, 1), 10.5)
    assert c is None and _says(acts) == [] and _clears(acts) == [(4, 1)]  # silently on to the next
    full = _finished()
    full.new_game(10.0)
    full.free_squares = []  # every square taken now
    c, acts = full.recheck_clear(actions.ClearCube(0, 1), 10.5)
    assert c is None and _says(acts)[0] == phrases.CLEAR_FAILED_LINE.format(cell=phrases.cell_name(0))
    assert _says(acts)[-1] == phrases.CLEAR_RED_LINE and full.phase == "idle"


def test_a_cube_in_the_gripper_waits_for_a_free_square() -> None:
    g = _finished()
    g.new_game(10.0)
    g.on_arm_done(actions.ArmResult("clear", False, "halted", cell=0, square=1, holding=True), 11.0)
    g.on_command({"cmd": "reset_arm"}, 12.0)
    g.free_squares = []  # nowhere to put it down
    out = _arm_back(g, actions.ArmResult("retreat", True, holding=True), 13.0)
    assert not _clears(out) and _says(out)[-1] == phrases.CLEAR_HELD_LINE and g.phase == "clearing"
    assert not _says(_frame(g, 14.0))  # said once
    g.free_squares = [3]
    assert _clears(_frame(g, 15.0)) == [(0, 3)]


def test_a_held_clear_starts_with_the_square_and_cell_as_they_are_then(no_hardware: None) -> None:
    run, hub, eye, arm, t = _tidy_runner()
    for st in run.monitor._state.values():
        st.latched, st.clear = True, 0
    hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 1)
    assert run.deferred == actions.ClearCube(0, 1)
    eye.free = [3, 4]  # cubes put on squares 2 and 3 during the hold
    eye.board[0] = ""  # and his cube on the top left taken away
    _tick(run, t, run.monitor.clear_frames + 2)
    if run.worker is not None:
        run.worker.join(2.0)
    assert arm.clears[0] == (4, 3)


def test_new_game_while_tidying_gives_up_only_in_a_fault() -> None:
    # F9: the way out when tidying is stuck (a fault it cannot clear itself).
    g = _finished()
    g.new_game(10.0)
    assert g.busy == "clear" and _says(g.new_game(10.5)) == [] and g.phase == "clearing"  # arm busy: ignored
    g.on_arm_done(actions.ArmResult("clear", False, "halted", cell=0, square=1), 11.0)
    assert g.phase == "fault" and g.tidying()
    g.palm_hold = True
    out = g.new_game(12.0)
    assert _says(out) == [phrases.CLEAR_HAND_LINE] and not _clears(out)
    assert g.phase == "idle" and g._wait_clear and not g.tidying() and not g.palm_hold
    assert g.expected_board() == G.empty_board() and g.board == G.empty_board()
    between = _finished()
    between.new_game(10.0)
    between.on_arm_done(actions.ArmResult("clear", True, cell=0, square=1), 11.0)  # waiting for a frame
    assert _says(between.new_game(11.2)) == [phrases.TIDY_BUSY_LINE] and between.tidying()  # goes on tidying


def test_reset_arm_retakes_the_reference_only_after_the_retreat(no_hardware: None) -> None:
    # F3: the re-take ran in the command itself, before the arm went home.
    import threading

    gate = threading.Event()

    class SlowRetreat(arm_bridge.SimArm):
        def retreat(self) -> actions.ArmResult:
            gate.wait(2.0)
            return actions.ArmResult("retreat", True)

    v = RefVision()
    run = web_runner.Runner(roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), FakeHub([{"cmd": "reset_arm"}]),
                   SlowRetreat(0.0, log=lambda s: None), vision=v, grab=lambda: "frame",
                   log=lambda s: None)  # fmt: skip
    run.step()
    run.step()
    assert run.moving() and v.resets == 0
    gate.set()
    run.worker.join(2.0)
    _steps(run, 3)
    assert v.resets >= 1


def test_new_game_retakes_the_reference_only_with_the_guard_clear(no_hardware: None) -> None:
    from core import safety

    t = [100.0]
    v = HandRefVision()
    run = web_runner.Runner(roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), FakeHub([]), arm_bridge.SimArm(0.0, log=lambda s: None),
                   vision=v, grab=lambda: "frame", clock=lambda: t[0], log=lambda s: None,
                   monitor=safety.Monitor(("micro",)))  # fmt: skip
    _tick(run, t, 3)
    v.occluded = True
    _tick(run, t, 2)
    run.hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 3)
    assert v.resets == 0 and run.refresh_ref  # a hand over the board: kept, retried later
    v.occluded = False
    _tick(run, t, run.monitor.clear_frames + 2)
    assert v.resets >= 1 and run.game.phase == "human"


def test_a_refused_forced_retake_says_which_cells_still_hold_a_cube(no_hardware: None) -> None:
    run, hub, eye, logs, t = _ghost_runner()
    eye.force_ok, eye.reset_occupied, eye.reset_refused = False, [4], "a cube on cell(s) [4] (4 black)"
    hub.cmds.append({"cmd": "voice", "text": "the board is clear"})
    _tick(run, t, 2)
    assert eye.resets.count(True) == 1 and run.game.phase == "idle"
    assert _roberto_said(hub)[-1] == "I still see a cube on the centre. Please take it off, then tell me again."
    eye.reset_occupied = [0, 8]
    hub.cmds.append({"cmd": "board_clear"})
    _tick(run, t, 2)
    assert _roberto_said(hub)[-1] == (
        "I still see cubes on the top left and bottom right. Please take them off, then tell me again."
    )


# "the board is clear" refused, said why (2026-12-08)


@pytest.mark.parametrize(
    ("phase", "tidying", "line"),
    [("over", False, phrases.CLEAR_AFTER_GAME_LINE), ("human", False, phrases.CLEAR_MID_GAME_LINE), ("idle", True, phrases.CLEAR_TIDYING_LINE)],
)
def test_a_refused_board_clear_says_why(monkeypatch: pytest.MonkeyPatch, phase: str, tidying: bool, line: str) -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = phase
    if not tidying:
        g.board = ["O", "", "", "", "X", "", "", "", ""]
    monkeypatch.setattr(g, "tidying", lambda: tidying)
    acts = g.on_voice("the board is clear", 10.0)
    said = [a.text for a in acts if isinstance(a, actions.Say) and a.who == "roberto"]
    assert said == [line.format(n="")]
    assert any(isinstance(a, actions.Log) and "board clear ignored" in a.text for a in acts)


def test_an_accepted_board_clear_still_says_nothing_itself() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "idle"
    acts = g.board_clear_heard(1.0)
    assert [a for a in acts if isinstance(a, actions.Say)] == []


def test_a_board_clear_after_an_aborted_game_never_claims_a_game_is_on(monkeypatch: pytest.MonkeyPatch) -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "idle", ["O", "", "", "", "X", "", "", "", ""]
    monkeypatch.setattr(g, "tidying", lambda: False)
    said = [a.text for a in g.on_voice("the board is clear", 5.0) if isinstance(a, actions.Say) and a.who == "roberto"]
    assert said == [phrases.CLEAR_AFTER_GAME_LINE.format(n="")]


def test_a_board_clear_with_only_the_persons_cubes_on_record_promises_no_tidy(monkeypatch: pytest.MonkeyPatch) -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "over", ["X", "", "", "", "X", "", "", "", ""]
    monkeypatch.setattr(g, "tidying", lambda: False)
    said = [a.text for a in g.on_voice("the board is clear", 5.0) if isinstance(a, actions.Say) and a.who == "roberto"]
    assert said == [phrases.CLEAR_FRESH_LINE.format(n="")]
