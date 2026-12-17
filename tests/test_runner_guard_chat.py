"""infra/game/roberto_runner.py: the spatial guard, open chat, player personalization, difficulty phrases, hints, nudges and presence. Fakes only: no arm, camera, vision or hub."""

from __future__ import annotations

from pathlib import Path

import pytest
from game import actions, chat, cli, phrases, roberto_game
from game import arm as arm_bridge
from game import runner as web_runner
from runner_fakes import (
    GRID_REPLY,
    PROF,
    Drive,
    FakeHub,
    SlowArm,
    _chat_runner,
    _eye_runner,
    _guarded,
    _held_place,
    _is_nudge,
    _moving,
    _p,
    _remembered,
    _roberto_said,
    _said,
    _said_with,
    _step_until,
    _tick,
)

from core import game as G  # noqa: N812


def test_a_silent_board_camera_halts_a_move(no_hardware: None) -> None:
    run, hub, eye, arm, t = _guarded()
    _moving(run, eye, t)
    eye.valid = False  # no usable frames: after 0.5 s the camera counts as quiet
    _tick(run, t, 3)
    assert arm.halted
    run.worker.join(2.0)
    _tick(run, t, 1)
    assert run.game.phase == "fault"
    assert hub.states[-1]["safety"] == "halt"


# The social camera's SLOW (a close person) went with the social guard on
# 2026-11-26: there is no slow-down to test any more.


def test_spatial_guard_guards_with_the_board_camera_only() -> None:
    for argv in (["--execute", "--estop-confirmed"], ["--no-arm"]):
        assert web_runner.spatial_guard(cli.build_parser().parse_args(argv)).sources == ("micro",)


def test_a_held_move_checks_the_board_again_before_it_starts(no_hardware: None) -> None:
    run, hub, eye, arm, t = _guarded()
    cell = _held_place(run, eye, t)
    eye.board[cell] = "X"  # a piece lands on Roberto's cell while he waits
    _tick(run, t, run.monitor.clear_frames + 3)
    assert arm.scales == [] and not run.moving() and run.deferred is None
    assert run.game.busy is None


def test_a_held_move_still_starts_when_nothing_changed(no_hardware: None) -> None:
    run, hub, eye, arm, t = _guarded()
    cell = _held_place(run, eye, t)
    _tick(run, t, run.monitor.clear_frames + 1)
    assert run.moving() and arm.scales == [1.0] and run.game.pending == cell
    arm.stop.set()
    run.worker.join(2.0)


def test_new_game_cancels_a_held_move(no_hardware: None) -> None:
    run, hub, eye, arm, t = _guarded()
    _held_place(run, eye, t)
    eye.board = web_runner.G.empty_board()
    hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 1)
    assert run.deferred is None and run.game.busy is None
    _tick(run, t, run.monitor.clear_frames + 1)
    assert arm.scales == [] and not run.moving() and run.game.phase == "human"


def test_an_unconfirmed_halt_is_said_aloud_and_sent_again(no_hardware: None) -> None:
    class StubbornArm(SlowArm):
        def __init__(self) -> None:
            super().__init__()
            self.calls = 0

        def halt(self) -> None:
            self.calls += 1
            if self.calls == 1:
                raise arm_bridge.P.HaltFailedError("halt not sent: timeout")
            super().halt()

    run, hub, eye, _, t = _guarded()
    arm = run.arm = StubbornArm()
    _moving(run, eye, t)
    eye.valid = False
    _tick(run, t, 3)  # quiet past 0.5 s: the first halt, unconfirmed
    assert arm.calls == 1 and run.moving() and not run._guard_halted
    assert any(text == phrases.HALT_FAILED_LINE for _, text, _ in hub.lines)
    _tick(run, t, 2)  # 0.4 s: not yet sent again
    assert arm.calls == 1
    _tick(run, t, 4)  # past HALT_RETRY_S
    assert arm.calls == 2 and arm.halted
    run.worker.join(2.0)
    lines = [text for _, text, _ in hub.lines]
    assert sum(text in (phrases.GUARD_STOP_CAMERA_LINE, phrases.GUARD_STOP_HAND_LINE) for text in lines) <= 1
    assert lines.count(phrases.HALT_FAILED_LINE) == 1


def test_a_held_move_waits_for_the_camera_to_settle(no_hardware: None) -> None:
    """A cube put on Roberto's cell during the hold is still debouncing (not
    stable) when the guard clears: the last stable board does not show it, so
    the placement must wait for a stable look."""
    run, hub, eye, arm, t = _guarded()
    cell = _held_place(run, eye, t)
    eye.board[cell], eye.stable = "X", False  # put down, not debounced yet
    _tick(run, t, run.monitor.clear_frames + 3)
    assert run.deferred is None and not run.moving() and arm.scales == []
    eye.stable = True  # the camera settles on the extra piece
    _tick(run, t, 3)
    assert not run.moving() and arm.scales == []
    eye.board[cell] = ""  # taken back: the board is as recorded again
    _tick(run, t, 3)
    assert run.moving() and arm.scales == [1.0]
    arm.stop.set()
    run.worker.join(2.0)


def test_reset_arm_lifts_only_its_own_halt(monkeypatch: pytest.MonkeyPatch) -> None:
    owners: list = []
    left = [False]
    monkeypatch.setattr(arm_bridge.P, "clear_halt", lambda owner=None: owners.append(owner) or left[0])
    hub = FakeHub([])
    run = web_runner.Runner(roberto_game.RobertoGame(quiet=True), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
                   world=web_runner.SimWorld(), log=lambda s: None, live=True)  # fmt: skip
    run.execute(actions.Retreat())
    assert owners == ["roberto"] and run.worker is None
    r = run.results.get_nowait()
    assert not r.ok and "outside" in r.why
    left[0] = True
    run.execute(actions.Retreat())
    assert run.worker is not None
    run.worker.join(1.0)


def test_no_social_motion_speaks_without_moving() -> None:
    d = Drive(roberto_game.RobertoGame(social_motion=False))
    d.start()
    d.cmd(cmd="voice", text="hello roberto")
    d.cmd(cmd="voice", text="nice move")
    assert phrases.HELLO_LINE in d.said and "wave" not in d.gestures and "nod" not in d.gestures


def test_a_moved_board_blocks_the_placement_and_is_said_once(no_hardware: None) -> None:
    run, hub, eye, arm, t = _eye_runner()
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 3)
    eye.board_moved = True
    eye.board[4] = "X"
    _tick(run, t, 15)
    assert not run.moving() and arm.scales == [] and run.game.board[4] == ""
    assert _said(hub, phrases.BOARD_MOVED_LINE) == 0  # log only (--say-board-moved says it)
    st = hub.states[-1]
    assert st["board_moved"] is True and st["message"] == phrases.BOARD_MOVED_MESSAGE and st["emotion"] == "confused"
    eye.board_moved = False  # put back: the X is read and Roberto answers
    _tick(run, t, 4)
    assert _said(hub, phrases.BOARD_BACK_LINE) == 0 and _said(hub, phrases.BOARD_MOVED_LINE) == 0
    assert hub.states[-1]["board_moved"] is False
    assert run.game.board[4] == "X" and run.moving() and arm.scales == [1.0]
    arm.stop.set()
    run.worker.join(2.0)


def test_a_robot_turn_waits_for_the_board_to_come_back(no_hardware: None) -> None:
    run, hub, eye, arm, t = _eye_runner()
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 3)
    eye.board[4] = "X"
    _tick(run, t, 1)  # accepted; the placement starts at once
    assert run.moving()
    eye.board_moved = True  # moved during the motion: it is not halted
    _tick(run, t, 3)
    assert run.moving() and not arm.halted
    arm.stop.set()  # the placement ends (here: as halted, a fault)
    run.worker.join(2.0)
    _tick(run, t, 3)
    assert run.game.board_moved and _said(hub, phrases.BOARD_MOVED_LINE) == 0


def test_a_hand_while_the_arm_is_idle_holds_nothing(no_hardware: None) -> None:
    """Lab 2026-12-11: hand detection only while the arm moves; the
    player's own move (a hand over the board) never holds the next motion."""
    run, hub, eye, arm, t = _eye_runner()
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 3)
    eye.occluded = True  # the player's hand over the board while the X lands
    _tick(run, t, 2)
    assert run.monitor.level(t[0])[0] is not web_runner.safety.Level.HALT
    eye.occluded, eye.board[4] = False, "X"
    _tick(run, t, 2)  # the hand only just left: no motion starts into it (START_HAND_S)
    assert not run.moving()
    _tick(run, t, 4)  # no latch, no clear-frame count: it goes once the hand is gone
    assert run.moving() and run.deferred is None
    arm.stop.set()
    run.worker.join(2.0)


def test_board_moved_is_logged_not_said_by_default() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.emotion = "caught_cheating"
    for moved, face in ((True, "confused"), (False, "caught_cheating")):
        out = g.on_board_moved(moved)
        assert not [a for a in out if isinstance(a, actions.Say)] and [a for a in out if isinstance(a, actions.Log)]
        assert g.emotion == face  # shown while moved, the face before it once back
    assert g.dialogue != phrases.BOARD_MOVED_LINE


def test_board_moved_is_said_once_per_change_with_say_board_moved() -> None:
    g = roberto_game.RobertoGame(quiet=True, say_board_moved=True)
    assert g.state()["board_moved"] is False
    first = g.on_board_moved(True)
    assert [a.text for a in first if isinstance(a, actions.Say)] == [phrases.BOARD_MOVED_LINE]
    assert g.on_board_moved(True) == [] and g.state()["board_moved"] is True
    back = g.on_board_moved(False)
    assert [a.text for a in back if isinstance(a, actions.Say)] == [phrases.BOARD_BACK_LINE]
    # A second move soon after is still said (not rate-limited): a new episode.
    again = g.on_board_moved(True)
    assert [a.text for a in again if isinstance(a, actions.Say)] == [phrases.BOARD_MOVED_LINE]


def test_an_open_question_gets_the_models_answer_without_blocking() -> None:
    import threading

    asked: list[tuple[str, str]] = []
    gate = threading.Event()

    def model(text: str, context: str) -> str:
        asked.append((text, context))
        gate.wait(2.0)
        return "*whirs* I'm Roberto! I never lose. Well, almost never. Trust me."

    run, hub, t = _chat_runner(model)
    run.hub.cmds.append({"cmd": "voice", "text": "What is your name"})
    run.step()  # returns at once: the model still thinks
    assert run._chat_pending is not None
    assert "Roberto! I never lose" not in " ".join(_roberto_said(hub))
    gate.set()
    _step_until(run, t, lambda: run._chat_pending is None)
    assert _roberto_said(hub)[-1] == "I'm Roberto! I never lose."  # two sentences, no *whirs*
    text, context = asked[0]
    assert text == "What is your name"
    assert "Whose turn: HUMAN" in context and "Score today (this session): Roberto 0" in context


def test_ollama_offline_gives_the_canned_line_at_once() -> None:
    from mac import llm as L  # noqa: N812

    m = L.Llm.__new__(L.Llm)  # no warm-up thread
    m.model, m.keep_alive = "llama3.2:3b", "60m"

    def refused(*a, **k):
        raise ConnectionRefusedError("Ollama is not running")

    m._post = refused
    run, hub, t = _chat_runner(lambda text, ctx: m.quick(text, ctx, timeout=2.5))
    run.hub.cmds.append({"cmd": "voice", "text": "what is your name"})
    run.step()
    _step_until(run, t, lambda: run._chat_pending is None)
    assert t[0] == 100.0  # no waiting on the clock: the failure came back at once
    assert _roberto_said(hub)[-1] == phrases.CHAT_FALLBACK_TURN.format(who="X")


def test_the_canned_turn_line_keeps_the_space_before_the_name() -> None:
    run, hub, _ = _chat_runner(lambda text, ctx: "")
    run.game.player = {"name": "Kai"}
    run._chat_say("", True)
    assert _roberto_said(hub)[-1] == "Fair enough! Your move, Kai."


def test_a_slow_model_is_cut_off_and_its_late_answer_dropped() -> None:
    import threading

    gate = threading.Event()

    def slow(text: str, context: str) -> str:
        gate.wait(2.0)
        return "Sorry, I was thinking."

    run, hub, t = _chat_runner(slow)
    run.hub.cmds.append({"cmd": "say", "text": "tell me a joke"})
    run.step()
    t[0] += phrases.CHAT_TIMEOUT_S
    run.step()
    assert _roberto_said(hub)[-1] == phrases.CHAT_FALLBACK_TURN.format(who="X") and run._chat_pending is None
    gate.set()
    import time

    time.sleep(0.05)
    run.step()
    assert "Sorry, I was thinking." not in _roberto_said(hub)


def test_commands_greetings_and_praise_never_wait_for_the_model() -> None:
    called: list[str] = []
    run, hub, t = _chat_runner(lambda text, ctx: called.append(text) or "x")
    for text in ("hello roberto", "nice move", "reset", "new game"):
        run.hub.cmds.append({"cmd": "voice", "text": text})
        run.step()
    assert called == [] and run._chat_pending is None
    assert phrases.HELLO_LINE in _roberto_said(hub)


def test_no_model_means_canned_lines_only() -> None:
    run, hub, t = _chat_runner(None)
    run.game.phase = "over"
    run.hub.cmds.append({"cmd": "voice", "text": "are you a robot"})
    run.step()
    assert _roberto_said(hub)[-1] == phrases.CHAT_FALLBACK


def test_llm_quick_reads_ollamas_reply_and_fails_quietly() -> None:
    import io
    import json as js

    from mac import llm as L  # noqa: N812

    m = L.Llm.__new__(L.Llm)
    m.model, m.keep_alive = "llama3.2:3b", "60m"
    sent: list[tuple[dict, float]] = []

    def ollama(payload: dict, timeout: float = 30.0):
        sent.append((payload, timeout))
        return io.BytesIO(js.dumps({"message": {"content": " I'm Roberto. "}}).encode())

    m._post = ollama
    assert m.quick("what is your name", "You are Roberto.", timeout=2.5) == "I'm Roberto."
    payload, timeout = sent[0]
    assert timeout == 2.5 and payload["stream"] is False
    assert payload["messages"][0] == {"role": "system", "content": "You are Roberto."}
    m._post = lambda *a, **k: io.BytesIO(b"not json")
    assert m.quick("hi", "x") == ""


def test_chat_line_trims_the_reply() -> None:
    assert chat.chat_line("") == ""
    assert chat.chat_line("**Hi!** I'm _Roberto_. Third one.") == "Hi! I'm Roberto."
    assert len(chat.chat_line("word " * 100)) <= phrases.CHAT_MAX_CHARS


@pytest.mark.parametrize(
    ("text", "name", "level"),
    [
        ("I'm Anna and I'm a beginner", "Anna", "easy"),
        ("my name is Kai, I'm pretty experienced", "Kai", "hard"),
        ("Lena", "Lena", None),
        ("Max, pro", "Max", "hard"),
        ("I am Jo and I'm new to this", "Jo", "easy"),
        ("call me Sam, I'm not very good", "Sam", "easy"),
        ("I'm Nora. Play your best!", "Nora", "hard"),
        ("I'm new", None, "easy"),
        ("well the thing is that I play sometimes", None, None),
    ],
)
def test_parse_intro(text: str, name: str | None, level: str | None) -> None:
    assert phrases.parse_intro(text) == (name, level)


def test_name_from_model() -> None:
    assert phrases.name_from_model(" Anna.") == "Anna"
    assert phrases.name_from_model("NONE") is None
    assert phrases.name_from_model("") is None


def test_a_wave_from_an_unknown_player_starts_onboarding() -> None:
    d = _p()
    acts = d.g.on_social("wave", d.now)
    assert any(isinstance(a, actions.Say) and a.text == phrases.ONBOARD_LINE for a in acts)
    assert any(isinstance(a, actions.Gesture) and a.name == "wave" for a in acts) is False  # quiet
    acts = d.g.on_voice("I'm Anna and I'm a beginner", d.now)
    assert d.g.name == "Anna" and d.g.level == "easy"
    assert any(isinstance(a, actions.Say) and "Nice to meet you, Anna" in a.text for a in acts)
    assert _remembered(acts)[-1] == {
        "name": "Anna", "difficulty": "easy", "games_played": 0,
        "human_wins": 0, "robot_wins": 0, "draws": 0, "address": "", "style": "normal", "style_chosen": False,
    }  # fmt: skip
    st = d.g.state()
    assert st["player_name"] == "Anna" and st["difficulty"] == "easy"


def test_onboarding_without_a_name_asks_the_model_then_says_friend() -> None:
    d = _p()
    d.g.on_voice("hello", d.now)
    acts = d.g.on_voice("I'm new", d.now)
    chat = [a for a in acts if isinstance(a, actions.Chat)]
    assert chat and chat[0].purpose == "name"
    acts = d.g.on_name_reply("Pia", d.now)
    assert d.g.name == "Pia" and d.g.level == "easy"  # "new" from the first answer
    d2 = _p()
    d2.g.on_voice("hello", d2.now)
    d2.g.on_voice("hmm well I don't know really", d2.now)
    d2.g.on_name_reply("", d2.now)  # no model or no answer
    assert d2.g.name == "friend" and d2.g.level == "normal"


def test_the_runner_asks_the_model_for_the_name_off_the_tick() -> None:
    asked: list[tuple[str, str]] = []
    t = [100.0]
    hub = FakeHub([{"cmd": "voice", "text": "hello"}, {"cmd": "voice", "text": "um, it is me"}])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, personalize=True), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        world=web_runner.SimWorld(), clock=lambda: t[0], log=lambda s: None,
        chat=lambda text, system: asked.append((text, system)) or "Ines",
    )  # fmt: skip
    _step_until(run, t, lambda: run.game.name != "")
    assert run.game.name == "Ines" and asked[0][1] == phrases.NAME_PROMPT


@pytest.mark.parametrize(
    ("text", "name"),
    [
        ("my name is Kumi Kai", "Kumi Kai"),
        ("I'm Kai Lauber and I'm a beginner", "Kai Lauber"),
        ("my name is Kai, nice to meet you", "Kai"),
        ("call me Kai please", "Kai"),
        ("I'm Kai from Lucerne", "Kai"),
        ("I am called Ana Maria", "Ana Maria"),
        ("Hey my name is Roberto", "Roberto"),  # the same name as his: a joke, not "friend"
        ("I'm Roberto's biggest fan", None),
        ("hi roberto", None),
    ],
)
def test_names_of_more_than_one_word(text: str, name: str | None) -> None:
    assert phrases.parse_intro(text)[0] == name


def test_the_model_may_give_a_full_name() -> None:
    assert phrases.name_from_model("Kumi Kai") == "Kumi Kai"
    assert phrases.name_from_model("Kumi Kai.\nThat is the name.") == "Kumi Kai"


def test_a_player_called_roberto_gets_a_joke() -> None:
    d = _p()
    d.g.on_voice("hello", d.now)
    acts = d.g.on_voice("Hey my name is Roberto", d.now)
    said = " ".join(a.text for a in acts if isinstance(a, actions.Say) and a.who == "roberto")
    assert d.g.name == "Roberto" and "my name too" in said
    d2 = _p()
    d2.g.on_voice("hi", d2.now)
    d2.g.on_voice("I'm Dan", d2.now)
    acts = d2.g.on_voice("my name is Roberto", d2.now)  # mid-game
    said = " ".join(a.text for a in acts if isinstance(a, actions.Say) and a.who == "roberto")
    assert d2.g.name == "Roberto" and "my name too" in said


def test_an_unclear_name_is_explained_not_silently_friend() -> None:
    d = _p()
    d.g.on_voice("hello", d.now)
    d.g.on_voice("hmm well I don't know really", d.now)
    acts = d.g.on_name_reply("NONE", d.now)
    said = " ".join(a.text for a in acts if isinstance(a, actions.Say))
    assert d.g.name == "friend" and "didn't catch your name" in said and "tell me your name" in said


def test_a_greeting_with_a_name_is_not_asked_again() -> None:
    d = _p()
    d.g.on_voice("hello", d.now)
    d.g.on_voice("hi roberto, I'm Kai", d.now)
    assert d.g.name == "Kai"


def test_a_greeting_is_not_a_name() -> None:
    assert phrases.parse_intro("good day")[0] is None
    assert phrases.parse_intro("good morning")[0] is None
    assert phrases.parse_intro("hello there")[0] is None


def test_the_name_can_be_corrected_mid_game() -> None:
    d = _p()
    d.g.on_voice("hi", d.now)
    d.g.on_voice("I'm Dan", d.now)
    d.g.on_voice("full hard mode", d.now)
    acts = d.g.on_voice("my name is tony", d.now)
    assert d.g.name == "Tony" and d.g.level == "hard"
    assert any(isinstance(a, actions.Say) and "Tony" in a.text for a in acts)
    d.g.on_voice("call me when you win", d.now)
    assert d.g.name == "Tony"


def test_a_wrong_name_is_asked_again() -> None:
    d = _p()
    d.g.on_voice("hi", d.now)
    d.g.on_voice("I'm Dan", d.now)
    acts = d.g.on_voice("no my name is not dan", d.now)
    assert any(isinstance(a, actions.Say) and a.text == phrases.WRONG_NAME_LINE for a in acts)
    d.g.on_voice("Tony", d.now)
    assert d.g.name == "Tony"


def test_difficulty_commands_any_time() -> None:
    d = _p()
    d.g.on_voice("hi", d.now)
    d.g.on_voice("I'm Ben", d.now)
    assert d.g.level == "normal"
    for text, want in (
        ("can you play easier", "easy"),
        ("normal mode please", "normal"),
        ("full hard mode", "hard"),
        ("go easy on me", "easy"),
        ("play your best", "hard"),
        ("play easy", "easy"),
        ("hard please", "hard"),
    ):
        acts = d.g.on_voice(text, d.now)
        assert d.g.level == want and _remembered(acts)[-1]["difficulty"] == want
        assert any(isinstance(a, actions.Say) and "Ben" in a.text for a in acts)


def test_the_chosen_difficulty_picks_the_robots_moves(monkeypatch: pytest.MonkeyPatch) -> None:
    seen: list[str] = []
    real = web_runner.G.choose_by_difficulty
    monkeypatch.setattr(
        web_runner.G, "choose_by_difficulty", lambda b, me, lvl, rng: seen.append(lvl) or real(b, me, lvl, rng)
    )
    d = _p()
    d.g.on_voice("easy mode", d.now)
    d.human(4)
    assert seen[-1] == "easy"


def test_name_and_difficulty_reach_the_lines_and_the_model() -> None:
    g = roberto_game.RobertoGame(personalize=True, quiet=True, player={
        "name": "Anna", "difficulty": "hard", "games_played": 0,
        "human_wins": 0, "robot_wins": 0, "draws": 0})  # fmt: skip
    acts = g.new_game(0.0)
    said = [a.text for a in acts if isinstance(a, actions.Say)]
    assert any("Anna" in t and any(m in t for m in phrases.MODE_LINES["hard"]) for t in said)
    assert not [t for t in said if "Difficulty" in t]  # a sentence, never "Difficulty: hard."
    chat = g.chat("what is your name")
    assert "called Anna" in chat.context and "plays hard" in chat.context


def test_the_score_is_remembered_after_each_game() -> None:
    d = _p()
    d.g.on_voice("hi", d.now)
    d.g.on_voice("I'm Anna, beginner", d.now)
    before = len(d.said)
    d.g.board = ["X", "X", "", "O", "O", "", "", "", ""]
    d.g.phase = "human"
    acts = d.g._accept_human(2, d.now)
    prof = _remembered(acts)[-1]
    assert prof["human_wins"] == 1 and prof["games_played"] == 1
    assert len(d.said) == before  # nothing extra was said by the profile


def test_a_player_survives_a_runner_restart(tmp_path: Path) -> None:
    mem = tmp_path / "player_memory.json"
    hub = FakeHub([{"cmd": "voice", "text": "hello"},
                   {"cmd": "voice", "text": "I'm Anna and I'm experienced"}])  # fmt: skip
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, personalize=True), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        world=web_runner.SimWorld(), log=lambda s: None, memory_path=mem,
    )  # fmt: skip
    run.step()
    prof = phrases.load_player(mem)
    assert prof is not None and prof["name"] == "Anna" and prof["difficulty"] == "hard"
    prof = {**prof, "human_wins": 2, "robot_wins": 1, "draws": 3, "games_played": 6}
    phrases.save_player(mem, prof)
    # a new runner process: main() loads the file into the game
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player=phrases.load_player(mem))
    assert g.name == "Anna" and g.level == "hard"
    assert g.score == {"human": 2, "robot": 1, "draw": 3}
    acts = g.on_voice("hi", 0.0)
    assert any(isinstance(a, actions.Say) and a.text.startswith("Hey Anna") for a in acts)


def test_a_bad_memory_file_is_ignored(tmp_path: Path) -> None:
    mem = tmp_path / "player_memory.json"
    mem.write_text("{not json")
    assert phrases.load_player(mem) is None
    mem.write_text('{"name": "Anna"}')
    assert phrases.load_player(mem) is None
    assert phrases.load_player(tmp_path / "missing.json") is None


def test_new_player_forgets_and_asks_at_once(tmp_path: Path) -> None:
    mem = tmp_path / "player_memory.json"
    prof = {"name": "Anna", "difficulty": "easy", "games_played": 2,
            "human_wins": 1, "robot_wins": 1, "draws": 0}  # fmt: skip
    phrases.save_player(mem, prof)
    hub = FakeHub([{"cmd": "new_player"}])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, personalize=True, player=prof, level="perfect"), hub,
        arm_bridge.SimArm(0.0, log=lambda s: None), world=web_runner.SimWorld(), log=lambda s: None,
        memory_path=mem,
    )  # fmt: skip
    run.step()
    assert not mem.exists() and run.game.player is None
    assert run.game.score == {"human": 0, "robot": 0, "draw": 0} and run.game.level == "perfect"
    assert phrases.ONBOARD_LINE in [text for _, text, _ in hub.lines]
    assert hub.states[-1]["player_name"] is None


def test_voice_new_player() -> None:
    d = _p(player={"name": "Anna", "difficulty": "easy", "games_played": 0,
                   "human_wins": 0, "robot_wins": 0, "draws": 0})  # fmt: skip
    acts = d.g.on_voice("new player please", d.now)
    assert d.g.player is None and _remembered(acts) == [None]
    d.g.on_voice("I'm Tom", d.now)
    assert d.g.name == "Tom"


def test_away_then_a_wave_is_a_new_player_but_a_short_absence_is_not() -> None:
    prof = {"name": "Anna", "difficulty": "easy", "games_played": 3,
            "human_wins": 1, "robot_wins": 1, "draws": 1}  # fmt: skip
    d = _p(player=dict(prof))
    d.g.presence_live = True  # as the runner sets it with a social camera
    d.g.on_presence(False, 100.0)
    d.g.on_presence(False, 110.0)  # 10 s: still Anna
    d.g.on_presence(True, 111.0)
    acts = d.g.on_social("wave", 112.0)
    assert d.g.name == "Anna" and any(isinstance(a, actions.Say) and "Anna" in a.text for a in acts)
    d.g.on_presence(False, 200.0)
    d.g.on_presence(False, 216.0)  # away more than 15 s
    assert d.g.name == "Anna"  # not forgotten until someone arrives and waves
    d.g.on_presence(True, 230.0)
    acts = d.g.on_social("wave", 231.0)
    assert d.g.player is None and _remembered(acts) == [None]
    assert any(isinstance(a, actions.Say) and a.text == phrases.ONBOARD_LINE for a in acts)
    # the same person back: their stats return
    d.g.on_voice("I'm Anna", 232.0)
    assert d.g.score == {"human": 1, "robot": 1, "draw": 1} and d.g.level == "easy"


def test_personalize_off_keeps_the_plain_greeting() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.cmd(cmd="voice", text="hello")
    d.cmd(cmd="voice", text="hard mode")
    assert phrases.HELLO_LINE in d.said and phrases.ONBOARD_LINE not in d.said
    assert d.g.level == "perfect" and d.g.state()["player_name"] is None


# natural difficulty phrases, move talk


@pytest.mark.parametrize(
    ("text", "want"),
    [
        ("Please play very hard", "hard"),
        ("change difficulty to unbeatable", "hard"),
        ("make it impossible", "hard"),
        ("full strength please", "hard"),
        ("hardest you can", "hard"),
        ("this is too hard", "easy"),
        ("can you make it easier", "easy"),
        ("medium please", "normal"),
        ("regular difficulty", "normal"),
        ("set the difficulty to easy", "easy"),
        ("hard level", "hard"),
        ("play easy", "easy"),
        ("play hard", "hard"),
        ("easy", "easy"),
        ("hard please", "hard"),
        ("Normal.", "normal"),
    ],
)
def test_natural_difficulty_phrases(text: str, want: str) -> None:
    assert phrases.voice_difficulty(text.lower()) == want


@pytest.mark.parametrize("text", ["that was easy", "it's normal", "this is hard to say"])
def test_a_level_word_in_a_sentence_sets_nothing(text: str) -> None:
    assert phrases.voice_difficulty(text) is None


def test_please_play_very_hard() -> None:
    d = _p()
    d.g.on_voice("hi", d.now)
    d.g.on_voice("I'm Ben", d.now)
    acts = d.g.on_voice("Please play very hard", d.now)
    assert d.g.level == "hard" and _remembered(acts)[-1]["difficulty"] == "hard"
    assert not any(isinstance(a, actions.Chat) for a in acts)


def test_change_difficulty_to_unbeatable_is_not_swallowed_by_new_game() -> None:
    d = _p()
    d.g.on_voice("hi", d.now)
    d.g.on_voice("I'm Ben, beginner", d.now)
    assert d.g.level == "easy"
    acts = d.g.on_voice("change difficulty to unbeatable", d.now)
    assert d.g.level == "hard"
    acts = d.g.on_voice("new game and change the difficulty to unbeatable", d.now)
    assert d.g.level == "hard"
    assert any(isinstance(a, actions.Say) and a.text.startswith("Full hard mode") for a in acts)
    assert d.g.phase == "human" and not any(d.g.board)  # the new game started too


def test_it_is_hard_is_not_a_difficulty_command() -> None:
    d = _p()
    d.g.on_voice("hi", d.now)
    d.g.on_voice("I'm Ben", d.now)
    acts = d.g.on_voice("wow this game is hard to win", d.now)
    assert d.g.level == "normal" and any(isinstance(a, actions.Chat) for a in acts)


@pytest.mark.parametrize(
    "text", ["I'll take the center", "I will put my X on the top left", "my move is cell 4",
             "put my cube in the corner"],
)  # fmt: skip
def test_a_spoken_move_is_not_a_move(text: str) -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    acts = d.g.on_voice(text, d.now)
    assert any(isinstance(a, actions.Say) and a.text == phrases.MOVE_LINE for a in acts)
    assert not any(isinstance(a, (actions.Chat, actions.Place)) for a in acts)
    assert d.g.board == G.empty_board() and d.g.phase == "human"


def test_the_persona_forbids_confirming_a_spoken_move() -> None:
    p = phrases.CHAT_PERSONA
    assert "Never say that the person's move was made" in p and "put their red cube on that cell" in p


def test_roberto_never_points_the_player_at_a_screen() -> None:
    # 2026-11-28: the player has a screenless voice box; the board is the only
    # way to play. Every string in the runner but docstrings: lines, persona, prompts.
    import ast

    texts = []
    for f in sorted(Path(web_runner.__file__).parent.glob("*.py")):
        if f.name == "vision_state.py":
            continue
        tree = ast.parse(f.read_text())
        docs = {
            id(n.body[0].value) for n in ast.walk(tree)
            if isinstance(n, (ast.Module, ast.ClassDef, ast.FunctionDef, ast.AsyncFunctionDef))
            and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant)
        }  # fmt: skip
        texts += [n.value for n in ast.walk(tree)
                  if isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in docs]  # fmt: skip
    assert [t for t in texts if "screen" in t.lower() or "click" in t.lower()] == []
    assert "red cube" in phrases.MOVE_LINE and "board" in phrases.MOVE_LINE


def test_the_chat_model_is_one_ollama_has() -> None:
    assert chat.chat_model(["llama3.2:3b"]) == "llama3.2:3b"  # qwen not pulled on this Mac
    assert chat.chat_model(["llama3.2:3b", "qwen2.5:7b"]) == "qwen2.5:7b"  # the better one
    assert chat.chat_model(None) == "qwen2.5:7b" and chat.chat_model([]) == "qwen2.5:7b"  # canned lines then
    assert chat.chat_model(["llama3.2:3b"], wanted="mistral:7b") == "mistral:7b"  # HRI_LLM_MODEL wins


def test_ollama_models_lists_the_installed_ones(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import json
    import urllib.request

    assert chat.ollama_models("http://127.0.0.1:9/api/tags") is None  # nothing listening: None, at once
    body = json.dumps({"models": [{"name": "llama3.2:3b"}, {"name": "qwen2.5:7b"}]}).encode()
    monkeypatch.setattr(urllib.request, "urlopen", lambda url, timeout: io.BytesIO(body))
    assert chat.ollama_models() == ["llama3.2:3b", "qwen2.5:7b"]


def test_llm_warmup_names_a_missing_model(capsys: pytest.CaptureFixture[str]) -> None:
    import urllib.error

    from mac import llm as L  # noqa: N812

    m = L.Llm.__new__(L.Llm)  # no warm-up thread
    m.model, m.keep_alive = "qwen2.5:7b", "60m"

    def missing(*a, **k):
        raise urllib.error.HTTPError(L.OLLAMA, 404, "Not Found", None, None)  # type: ignore[arg-type]

    m._post = missing
    m._warm()
    assert "ollama pull qwen2.5:7b" in capsys.readouterr().err


@pytest.mark.parametrize(
    "reply",
    [GRID_REPLY, " 1 | 2 | 3 ", "Here we go:\n---------", "I've placed my O in the centre!",
     "I placed mine top left.", "I'll start in the corner.", "My first move is the middle."],
)  # fmt: skip
def test_board_art_and_move_claims_are_rejected(reply: str) -> None:
    assert not chat.chat_reply_ok(reply)


def test_a_normal_reply_passes() -> None:
    assert chat.chat_reply_ok("I'm Roberto, and I never get tired of tic-tac-toe!")
    assert chat.chat_reply_ok("")


def test_an_ascii_grid_from_the_model_is_replaced_by_the_turn_prompt() -> None:
    run, hub, t = _chat_runner(lambda text, system: GRID_REPLY)
    run.hub.cmds.append({"cmd": "voice", "text": "tell me something fun"})
    run.step()
    _step_until(run, t, lambda: run._chat_pending is None)
    said = _roberto_said(hub)
    assert said[-1] == "Your turn! Put your X on the board."
    assert not any("|" in line or "placed" in line for line in said)


def test_the_turn_prompt_uses_the_players_name() -> None:
    prof = {"name": "Anna", "difficulty": "easy", "games_played": 0,
            "human_wins": 0, "robot_wins": 0, "draws": 0}  # fmt: skip
    run, hub, t = _chat_runner(lambda text, system: "I've placed my first O.")
    run.game.use_player(prof)
    run.hub.cmds.append({"cmd": "voice", "text": "what now"})
    run.step()
    _step_until(run, t, lambda: run._chat_pending is None)
    assert _roberto_said(hub)[-1] == "Your turn, Anna! Put your X on the board."


@pytest.mark.parametrize("text", ["Let's go", "let's go!", "ready", "I'm ready", "okay let's play"])
def test_lets_go_on_the_humans_turn_is_answered_at_once(text: str) -> None:
    called: list[str] = []
    run, hub, t = _chat_runner(lambda q, system: called.append(q) or "x")
    run.hub.cmds.append({"cmd": "voice", "text": text})
    run.step()
    assert called == [] and run._chat_pending is None
    assert _roberto_said(hub)[-1] == "Let's go! You're X: put your cube on any free cell."


def test_the_persona_forbids_grids_and_own_moves() -> None:
    p = phrases.CHAT_PERSONA
    assert "Never draw a board, grid or diagram" in p and "The person plays X and you play O" in p


@pytest.mark.parametrize(
    ("text", "gesture", "mood"),
    [
        ("show me how you look when you're mad", "mad", "mad"),
        ("look angry", "mad", "mad"),
        ("can you look sad", "sad", "sad"),
        ("show me happy", "celebrate", "happy"),
        ("do a dance", "celebrate", "happy"),
        ("shrug", "shrug", "confused"),
        ("take a bow", "bow", "happy"),
        ("show me your moves", "celebrate", "happy"),
    ],
)
def test_emotions_on_demand(text: str, gesture: str, mood: str) -> None:
    g = roberto_game.RobertoGame()
    g.phase = "human"
    acts = g.on_voice(text, 0.0)
    assert [a.name for a in acts if isinstance(a, actions.Gesture)] == [gesture]
    said = _said_with(acts)
    assert said and said[0][1] == mood
    assert g.state()["emotion"] == mood
    g.tick(0.1)
    assert g.state()["emotion"] == mood
    g.on_arm_done(actions.ArmResult("gesture", True), 0.2)
    g.tick(phrases.REACT_S + 0.1)
    assert g.state()["emotion"] == "idle"  # the face goes back after the show


def test_are_you_mad_is_a_question_not_a_demo() -> None:
    g = roberto_game.RobertoGame()
    g.phase = "human"
    acts = g.on_voice("are you mad at me", 0.0)
    assert not any(isinstance(a, actions.Gesture) for a in acts) and any(isinstance(a, actions.Chat) for a in acts)


def test_a_demo_is_face_only_without_social_motion_or_while_busy() -> None:
    g = roberto_game.RobertoGame(social_motion=False)
    g.phase = "human"
    acts = g.on_voice("look angry", 0.0)
    assert not any(isinstance(a, actions.Gesture) for a in acts)
    assert g.state()["emotion"] == "mad"
    g2 = roberto_game.RobertoGame()
    g2.phase, g2.busy = "human", "place"
    acts = g2.on_voice("look angry", 0.0)
    assert not any(isinstance(a, actions.Gesture) for a in acts) and g2.busy == "place"
    g3 = roberto_game.RobertoGame()
    g3.phase = "robot"  # mid turn: the arm is Roberto's for the move
    assert not any(isinstance(a, actions.Gesture) for a in g3.on_voice("show me mad", 0.0))


def test_teach_me_explains_and_lights_the_centre() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.handle(d.g.on_voice("teach me how to play", d.now))
    assert d.said.count(phrases.TEACH_LINE) == 1  # one utterance, not two
    assert "Square 1" in phrases.TEACH_LINE and d.g.state()["hint_cell"] == 4


def test_teach_with_several_staging_squares_does_not_ask_for_square_1_only() -> None:
    """The shoot loads Squares 1-5 (desk rehearsal 2026-12-05): "How do I
    play?" must not say "keep one on Square 1"."""
    assert phrases.TEACH_LINE_SQUARES != phrases.TEACH_LINE and "Square 1" not in phrases.TEACH_LINE_SQUARES
    assert phrases.TEACH_LINE_SQUARES.count(". ") <= 1 and len(phrases.TEACH_LINE_SQUARES) < 260
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.staged_squares = "human", [True] * 5
    says = [a.text for a in g.on_voice("how do I play?", 0.0) if isinstance(a, actions.Say) and a.who == "roberto"]
    assert says == [phrases.TEACH_LINE_SQUARES] and "staging squares" in says[0]
    g.staged_squares = [True]
    assert [a.text for a in g.on_voice("teach me", 10.0) if isinstance(a, actions.Say) and a.who == "roberto"] == [phrases.TEACH_LINE]


def test_teach_before_a_game_lights_the_centre_at_the_start() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.on_voice("how do I play", 0.0)
    assert g.state()["hint_cell"] is None
    g.new_game(1.0)
    assert g.state()["hint_cell"] == 4


def test_a_hint_names_the_cell_and_the_reason_until_the_move() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.handle(d.g.on_voice("give me a hint", d.now))
    assert d.said[-1] == "Take the centre: it's part of four lines at once."
    assert d.g.state()["hint_cell"] == 4
    d.human(0)  # the person plays elsewhere: the highlight goes
    assert d.g.state()["hint_cell"] is None


def test_hint_reasons_block_and_win() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    g.board = ["O", "O", "", "X", "", "", "X", "", ""]
    acts = g.on_voice("what should I do", 0.0)
    assert _said_with(acts)[0][0] == "Careful! Block me on the top right, or I win next turn."
    assert g.hint_cell == 2
    g.board = ["X", "X", "", "O", "O", "", "", "", ""]
    acts = g.on_voice("any tips?", 1.0)
    assert _said_with(acts)[0][0] == "You can win right now: take the top right!"


def test_no_hint_on_roberto_s_turn_or_without_a_game() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    assert _said_with(g.on_voice("give me a hint", 0.0))[0][0] == phrases.HINT_NO_GAME
    g.phase = "robot"
    assert _said_with(g.on_voice("give me a hint", 3.0))[0][0] == phrases.HINT_NOT_NOW
    assert g.hint_cell is None


def test_hint_uses_the_players_name() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player={
        "name": "Anna", "difficulty": "easy", "games_played": 0,
        "human_wins": 0, "robot_wins": 0, "draws": 0})  # fmt: skip
    g.phase = "human"
    assert "Anna" in _said_with(g.on_voice("give me a hint", 0.0))[0][0]


def test_a_silent_turn_gets_one_nudge() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True, nudge_after_s=25.0))
    d.start()
    for _ in range(24):
        d.see(dt=1.0)
    assert not any(_is_nudge(t) for t in d.said)
    for _ in range(3):
        d.see(dt=1.0)
    assert sum(_is_nudge(t) for t in d.said) == 1
    assert d.g.state()["emotion"] == "waiting"
    for _ in range(60):
        d.see(dt=1.0)
    assert sum(_is_nudge(t) for t in d.said) == 1  # once per turn


def test_talking_resets_the_nudge_and_a_new_turn_gets_its_own() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True, nudge_after_s=25.0))
    d.start()
    for _ in range(20):
        d.see(dt=1.0)
    d.handle(d.g.on_voice("hmm let me think", d.now))
    for _ in range(20):
        d.see(dt=1.0)
    assert not any(_is_nudge(t) for t in d.said)
    for _ in range(6):
        d.see(dt=1.0)
    assert sum(_is_nudge(t) for t in d.said) == 1
    d.human(4)
    d.see()
    assert d.g.phase == "human"
    for _ in range(27):
        d.see(dt=1.0)
    assert sum(_is_nudge(t) for t in d.said) == 2


def test_nudge_off_and_cli_flag() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True, nudge_after_s=0))
    d.start()
    for _ in range(60):
        d.see(dt=1.0)
    assert not any(_is_nudge(t) for t in d.said)
    a = cli.build_parser().parse_args(["--sim", "--nudge-after", "40"])
    assert a.nudge_after == 40.0


# natural phrasing, turn context


def test_greetings_rotate_without_repeating() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    said = []
    for i in range(8):
        acts = g.on_voice("hello", i * (phrases.WAVE_COOLDOWN_S + phrases.LINE_REPEAT_S + 1))
        said += [a.text for a in acts if isinstance(a, actions.Say) and a.who == "roberto"]
    assert said[0] == phrases.HELLO_LINE and len(said) == 8
    assert all(a != b for a, b in zip(said, said[1:], strict=False))
    assert set(said) <= set(phrases.HELLO_LINES) and len(set(said)) >= 3


def test_a_known_player_gets_varied_greetings_with_the_name() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player={
        "name": "Anna", "difficulty": "easy", "games_played": 0,
        "human_wins": 0, "robot_wins": 0, "draws": 0})  # fmt: skip
    said = []
    for i in range(6):
        acts = g.on_social("wave", i * (phrases.WAVE_COOLDOWN_S + phrases.LINE_REPEAT_S + 1))
        said += [a.text for a in acts if isinstance(a, actions.Say)]
    assert said[0] == "Hey Anna! Ready for another round?"
    assert all("Anna" in t for t in said) and all(a != b for a, b in zip(said, said[1:], strict=False))


def test_lets_go_varies_after_the_first() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    for _ in range(4):
        d.now += phrases.LINE_REPEAT_S + 1
        d.handle(d.g.on_voice("let's go", d.now))
    go = [t for t in d.said if t in {x.format(n="") for x in phrases.GO_LINES}]
    assert go[0] == phrases.GO_LINE.format(n="") and len(go) == 4 and all(a != b for a, b in zip(go, go[1:], strict=False))


def test_teach_is_one_flowing_line() -> None:
    assert phrases.TEACH_LINE.count(". ") <= 1 and len(phrases.TEACH_LINE) < 260
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    says = [a for a in g.on_voice("teach me", 0.0) if isinstance(a, actions.Say) and a.who == "roberto"]
    assert [a.text for a in says] == [phrases.TEACH_LINE]


@pytest.mark.parametrize(
    ("phase", "want"),
    [
        ("human", "Whose turn: HUMAN (Anna must put a red X on the board now, not you)"),
        ("robot", "Whose turn: ROBERTO (your arm is about to place your black O)"),
        ("waiting_cube", "Whose turn: ROBERTO (waiting for a black cube on a staging square)"),
        ("idle", "Whose turn: NOBODY (no game is running)"),
    ],
)
def test_the_model_is_told_whose_turn_it_is(phase: str, want: str) -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player={
        "name": "Anna", "difficulty": "easy", "games_played": 0,
        "human_wins": 0, "robot_wins": 0, "draws": 0})  # fmt: skip
    g.phase = phase
    c = g.chat("tell me a joke")
    assert f"\n{want}\n" in c.context and c.human_turn == (phase == "human")


def test_the_persona_says_whose_turn_is_the_truth() -> None:
    assert "when it says HUMAN, never say it is your turn" in phrases.CHAT_PERSONA


def test_no_absence_reset_without_a_social_camera() -> None:
    d = _p(player=dict(PROF))  # presence_live is off: --sim
    for t in (100.0, 130.0, 200.0):
        assert d.g.on_presence(False, t) == []
    acts = d.g.on_social("wave", 201.0)
    assert d.g.name == "Anna" and not any(isinstance(a, actions.Remember) and a.profile is None for a in acts)


def test_the_sim_runner_never_feeds_presence() -> None:
    t = [100.0]
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, personalize=True, player=dict(PROF)), FakeHub([]),
        arm_bridge.SimArm(0.0, log=lambda s: None), world=web_runner.SimWorld(), clock=lambda: t[0],
        log=lambda s: None,
    )  # fmt: skip
    for _ in range(200):  # 40 s
        t[0] += 0.2
        run.step()
    assert not run.game.presence_live and not run.game._new_arrival


@pytest.mark.parametrize("how", ["speak", "type", "button", "move"])
def test_any_sign_of_the_person_cancels_the_absence(how: str) -> None:
    d = _p(player=dict(PROF))
    d.g.presence_live = True
    d.g.on_presence(False, 100.0)
    d.g.on_presence(False, 120.0)  # away 20 s: the next greeting would be new
    assert d.g._new_arrival
    if how == "speak":
        d.g.on_voice("what's the score", 121.0)
    elif how == "type":
        d.g.on_command({"cmd": "say", "text": "what's the score"}, 121.0)
    elif how == "button":
        d.g.on_command({"cmd": "confirm_move"}, 121.0)
    else:
        d.g.phase = "human"
        d.g._accept_human(4, 121.0)
    assert not d.g._new_arrival
    d.g.on_social("wave", 122.0)
    assert d.g.name == "Anna"


def test_the_forget_log_names_the_trigger() -> None:
    d = _p(player=dict(PROF))
    acts = d.g.on_voice("new player", 0.0)
    assert any(isinstance(a, actions.Log) and a.text == "player forgotten (new player)" for a in acts)


@pytest.mark.parametrize("text", ["you start", "You go first", "I'll let you start", "you begin"])
def test_you_start_lets_roberto_open(text: str) -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    assert d.g.phase == "human" and not any(d.g.board)
    d.handle(d.g.on_voice(text, d.now))
    assert d.places and d.g.board.count("O") == 1 and d.g.board.count("X") == 0
    d.see()
    d.see()
    assert d.g.phase == "human" and d.g.turn() == "human"
    d.human(G.legal_moves(d.g.board)[0])  # X answers
    assert d.g.board.count("O") == 2 and d.g.board.count("X") == 1  # Roberto moved again


def test_you_start_only_before_the_first_move_and_for_one_game() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.human(4)
    acts = d.g.on_voice("you start", d.now)
    assert any(isinstance(a, actions.Say) and a.text.startswith("Too late") for a in acts)
    d2 = Drive(roberto_game.RobertoGame(quiet=True))
    d2.start()
    d2.handle(d2.g.on_voice("you go first", d2.now))
    assert d2.g.robot_first
    d2.handle(d2.g.new_game(d2.now))
    assert not d2.g.robot_first  # the next game is back to the default


def test_you_start_never_reaches_the_model() -> None:
    called: list[str] = []
    run, hub, t = _chat_runner(lambda q, system: called.append(q) or "x")
    run.hub.cmds.append({"cmd": "voice", "text": "you start"})
    run.step()
    _step_until(run, t, lambda: run.game.board.count("O") == 1)
    assert called == [] and run.game.board.count("O") == 1 and run._chat_pending is None
@pytest.mark.parametrize(
    "reply",
    ["Your move has been accepted, well done.", "I've switched to easy mode for you.", "Done, the difficulty is now set.",
     "Hard mode is now on!"],
)
def test_a_model_claim_of_a_move_or_level_change_falls_back(reply: str) -> None:
    run, hub, _ = _chat_runner(lambda text, ctx: "")
    level, board = run.game.level, list(run.game.board)
    run._chat_say(reply, True)
    assert _roberto_said(hub)[-1] == phrases.CHAT_TURN_PROMPT.format(n="") and reply not in _roberto_said(hub)
    assert run.game.level == level and run.game.board == board


def test_a_late_answer_about_the_old_game_is_dropped_after_new_game() -> None:
    import threading
    import time
    gate = threading.Event()
    def slow(text: str, context: str) -> str:
        gate.wait(2.0)
        return "The old board looked fine."
    run, hub, t = _chat_runner(slow)
    run.hub.cmds.append({"cmd": "say", "text": "how is the board"})
    run.step()
    assert run._chat_pending is not None
    run.hub.cmds.append({"cmd": "new_game"})
    run.step()
    run.step()
    assert run._chat_pending is None
    gate.set()
    time.sleep(0.05)
    run.step()
    assert "The old board looked fine." not in _roberto_said(hub)
def test_a_pending_answer_is_dropped_at_new_game_while_it_waits_for_the_board() -> None:
    import threading
    import time
    gate = threading.Event()
    def slow(text: str, context: str) -> str:
        gate.wait(2.0)
        return "The old board looked fine."
    run, hub, t = _chat_runner(slow)
    g = run.game
    g.phase, g.board[0], g.observed = "over", roberto_game.HUMAN, [roberto_game.HUMAN] + [phrases.EMPTY] * 8
    g.new_game = lambda now: []  # type: ignore[method-assign]  # New Game waits for the board: no play starts
    started = g.games_started
    run.hub.cmds.append({"cmd": "say", "text": "how is the board"})
    run.step()
    assert run._chat_pending is not None
    run._command({"cmd": "new_game"}, run.clock())
    assert g.games_started == started and run._chat_pending is None
    gate.set()
    time.sleep(0.05)
    run.step()
    assert "The old board looked fine." not in _roberto_said(hub)


@pytest.mark.parametrize(
    "reply",
    ["Accepted your move!", "You're now playing on hard difficulty.", "I've set the difficulty to medium.",
     "Difficulty is now hard.", "Your move is confirmed.", "I've switched to easy mode.", "I've changed the level to perfect."],
)
def test_more_move_and_level_claims_are_rejected(reply: str) -> None:
    assert not chat.chat_reply_ok(reply)


@pytest.mark.parametrize(
    "reply",
    ["I've switched to easy mode in the config.", "I've set the timeout to three seconds.", "I've set the volume low.",
     "Your turn, take your time!"],
)
def test_engineering_talk_is_not_a_game_claim(reply: str) -> None:
    assert chat.chat_reply_ok(reply)


@pytest.mark.parametrize(
    "score", ['1e999', '-1', '1.5', 'true', '"3"', 'null', '[]', '1e400', '1e20'],
)
def test_a_malformed_score_rejects_the_profile(tmp_path: Path, score: str) -> None:
    mem = tmp_path / "p.json"
    mem.write_text('{"name": "Anna", "difficulty": "hard", "games_played": ' + score + ', "human_wins": 0, "robot_wins": 0, "draws": 0}')
    assert phrases.load_player(mem) is None


def test_a_flood_of_commands_never_starves_the_camera_and_guard(no_hardware: None) -> None:
    flood = [{"cmd": "set_cell", "cell": 8, "mark": ""}] * 1000
    run, hub, eye, arm, t = _guarded(flood)
    seen = []
    real = eye.observe
    eye.observe = lambda frame: seen.append(1) or real(frame)  # type: ignore[method-assign]
    for _ in range(5):
        before = len(hub.cmds)
        _tick(run, t, 1)
        assert before - len(hub.cmds) <= phrases.STEP_COMMANDS_MAX
    assert len(seen) >= 5 and hub.cmds


# a cube over a cell line (2026-12-08)


def _stray_game() -> roberto_game.RobertoGame:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()  # the person's turn of a started game, cubes staged
    assert d.g.phase == "human"
    return d.g


def _stray_says(g: roberto_game.RobertoGame, t: float) -> list[str]:
    return [a.text for a in g.tick(t) if isinstance(a, actions.Say) and a.who == "roberto"]


def test_a_stray_cube_held_on_the_persons_turn_is_named_once() -> None:
    g = _stray_game()
    g.stray_cells = (4,)
    assert _stray_says(g, 10.0) == []  # starts the clock
    assert _stray_says(g, 10.0 + phrases.STRAY_SAY_S - 0.1) == []
    said = _stray_says(g, 10.0 + phrases.STRAY_SAY_S + 0.1)
    assert said == [phrases.STRAY_LINE.format(n="", cell="centre")]
    assert _stray_says(g, 30.0) == []  # once a turn
    later = _stray_says(g, 10.0 + phrases.STRAY_SAY_S + phrases.NUDGE_AFTER_S + 30.0)
    nudges = {line.format(n="") for pool in phrases.NUDGE_POOL.values() for line in pool}
    assert len(later) == 1 and later[0] in nudges  # the nudge follows the line, nudge_after_s later


def test_the_stray_hold_survives_the_cells_reordering() -> None:
    """(1, 4) and (4, 7) flicker: the hold is on any stray."""
    g = _stray_game()
    g.stray_cells = (1, 4)
    _stray_says(g, 0.0)
    g.stray_cells = (4, 7)
    _stray_says(g, 2.0)
    assert _stray_says(g, phrases.STRAY_SAY_S + 0.5)


def test_two_stray_cells_are_named_as_a_choice() -> None:
    g = _stray_game()
    g.stray_cells = (1, 4)
    _stray_says(g, 0.0)
    said = _stray_says(g, phrases.STRAY_SAY_S + 0.5)
    assert said == [phrases.STRAY_LINE_TWO.format(n="", a=phrases.cell_name(1), b="centre")]


@pytest.mark.parametrize("why", ["robot turn", "busy", "palm", "flicker"])
def test_a_stray_cube_is_not_named_when_it_should_not_be(why: str) -> None:
    g = _stray_game()
    g.stray_cells = (4,)
    if why == "robot turn":
        g.phase = "robot"
    elif why == "busy":
        g.busy = "place"
    elif why == "palm":
        g.palm_hold = True
    _stray_says(g, 0.0)
    if why == "flicker":  # the stray gone for a moment before the hold time: the clock starts again
        g.stray_cells = ()
        _stray_says(g, phrases.STRAY_SAY_S - 1.0)
        g.stray_cells = (4,)
        _stray_says(g, phrases.STRAY_SAY_S - 0.9)
    assert _stray_says(g, phrases.STRAY_SAY_S + 0.5) == []


def test_the_stray_line_comes_again_in_the_next_game_on_the_same_board() -> None:
    """once a turn, not once per board position for good."""
    g = _stray_game()
    g.stray_cells = (4,)
    _stray_says(g, 0.0)
    assert _stray_says(g, phrases.STRAY_SAY_S + 0.5)
    g.stray_cells = ()  # the cube taken away, then a new game on the same empty board
    _stray_says(g, 50.0)
    g.games_started += 1
    g.stray_cells = (4,)
    _stray_says(g, 100.0)
    assert _stray_says(g, 100.0 + phrases.STRAY_SAY_S + 0.5)


def test_a_stray_blocked_by_a_hold_does_not_block_the_nudge() -> None:
    """the nudge waits only for a stray line that can come."""
    g = _stray_game()
    g.stray_cells, g.palm_hold = (4,), True
    _stray_says(g, 0.0)
    assert g._stray_key is None
