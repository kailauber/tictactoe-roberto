"""infra/game/roberto_runner.py: --mac-say, Kokoro, unseen cubes, six staging squares, the person reader, model reactions and the 2026-11-28 audits. Fakes only: no arm, camera, vision or hub."""

from __future__ import annotations

import random
from pathlib import Path
from typing import Any

import pytest
from game import actions, board_start, chat, cli, phrases, roberto_game, voices
from game import arm as arm_bridge
from game import runner as web_runner
from runner_fakes import (
    DAN,
    KUMI,
    LAB_1125,
    LAUGH_CASES,
    SAY_LISTING,
    SYNONYMS,
    BlindCell,
    Drive,
    FakeHub,
    SquareArm,
    SquaresEye,
    _after_one_round,
    _choose,
    _gated_model,
    _human_turn,
    _kokoro,
    _Log,
    _moves,
    _nudged,
    _p,
    _person_runner,
    _Proc,
    _react_chat,
    _reader,
    _remembered,
    _roberto_said,
    _says,
    _settle,
    _step_until,
    _until_free,
    _voice,
    _wav_frames,
    ev,
)

from core import game as G  # noqa: N812


def test_mac_voice_prefers_nathan_enhanced() -> None:
    assert voices.mac_voice(SAY_LISTING) == "Nathan (Enhanced)"
    plain = "\n".join(ln for ln in SAY_LISTING.splitlines() if "Enhanced" not in ln)
    assert voices.mac_voice(plain) == "Nathan"
    assert voices.mac_voice("Daniel              en_GB    # Hello!") is None  # system voice


def test_mac_say_speaks_roberto_lines_in_order_with_native_prosody() -> None:
    from web.server import Hub

    hub = Hub()
    spoken: list[list[str]] = []
    states: list[bool] = []

    def run(cmd: list[str]) -> None:
        states.append(hub.state()["speaking"])
        spoken.append(cmd)

    voice = voices.MacVoice(hub, "Nathan (Enhanced)", run=run, log=lambda s: None)
    voices.speak_on_mac(hub, voice)
    assert hub.state()["tts"] == "mac" and hub.state()["tts_voice"] == "Nathan (Enhanced)"
    hub.say("I'll take the centre. Your turn!", "happy")
    hub.say("hello roberto", who="human")  # the person's line is not spoken
    hub.say("--rate 500 is not an option")  # text after -- cannot become a flag
    assert voice.wait_idle()
    assert spoken == [
        [voices.SAY, "-v", "Nathan (Enhanced)", "--", "I'll take the centre. Your turn!"],
        [voices.SAY, "-v", "Nathan (Enhanced)", "--", "--rate 500 is not an option"],
    ]
    assert not any("-r" in c or "--rate=" in c for c in spoken)  # no rate, no pitch
    assert states == [True, True] and hub.state()["speaking"] is False
    assert [d["text"] for d in hub.state()["dialogue"]][-1] == "--rate 500 is not an option"
    voice.close()


def test_mac_say_without_nathan_uses_the_system_voice_and_survives_errors() -> None:
    from web.server import Hub

    hub = Hub()
    calls: list[list[str]] = []

    def run(cmd: list[str]) -> None:
        calls.append(cmd)
        raise OSError("no audio device")

    voice = voices.MacVoice(hub, None, run=run, log=lambda s: None)
    voice.speak("Hello!")
    voice.speak("Still here.")
    assert voice.wait_idle()
    assert calls == [[voices.SAY, "--", "Hello!"], [voices.SAY, "--", "Still here."]]
    assert hub.state()["speaking"] is False
    voice.close()


def test_mac_say_flag() -> None:
    assert cli.build_parser().parse_args(["--sim", "--mac-say"]).mac_say
    assert not cli.build_parser().parse_args(["--sim"]).mac_say


def test_kokoro_speaks_through_afplay_and_mutes_the_mic_the_whole_time() -> None:
    import threading

    log = _Log()
    hold = threading.Event()  # both lines queued before the first plays
    voice = _kokoro(log, hold=hold)
    s = log.hub.state()
    assert (s["tts"], s["tts_voice"], s["speaking"]) == ("kokoro", "am_michael", False)
    voices.speak_on_mac(log.hub, voice)
    log.hub.say("I'll take the centre. Your turn!", "happy")
    log.hub.say("hello roberto", who="human")  # the person's line is not spoken
    log.hub.say("Hmm, you blocked my line on the left, and that was a properly clever move. Let me think about this one for a moment, because I really did not see it coming at all.")
    hold.set()
    assert voice.wait_idle()
    ev = [e for e in log.events if e[0] != "level"]
    plays = [e[1] for e in ev if e[0] == "play"]
    assert plays == ["I'll take the centre. Your turn!", "Hmm, you blocked my line on the left, and that was a properly clever move.",
                     "Let me think about this one for a moment, because I really did not see it coming at all."]  # fmt: skip
    # Echo: speaking before the first sample, never off between lines or
    # chunks, off only once the last playback ended.
    speaking = [(i, e[1]) for i, e in enumerate(ev) if e[0] == "speaking"]
    first_play = next(i for i, e in enumerate(ev) if e[0] == "play")
    last_played = max(i for i, e in enumerate(ev) if e[0] == "played")
    assert [v for _, v in speaking] == [False, True, False]  # init, then one stretch
    assert speaking[1][0] < first_play and speaking[2][0] > last_played
    assert log.hub.state()["speaking"] is False
    voice.close()


def test_kokoro_synthesises_the_next_chunk_while_one_plays() -> None:
    import threading

    import numpy as np

    log = _Log()
    second = threading.Event()
    texts: list[str] = []

    def synth(text: str) -> tuple[Any, int]:
        texts.append(text)
        log.add("synth", text)
        if len(texts) == 2:
            second.set()
        return 0.4 * np.ones(1200 * len(texts), np.float32), 24000

    def play(path: Any) -> _Proc:
        text = texts[_wav_frames(path) // 1200 - 1]
        log.add("play", text)
        if text == texts[0]:
            assert second.wait(2.0)  # chunk 2 is made while chunk 1 plays
        return _Proc(1, on_done=lambda: log.add("played", text))

    voice = _kokoro(log, synth=synth, play=play)
    voice.speak("Hmm, you blocked my line on the left, and that was a properly clever move. Let me think about this one for a moment, because I really did not see it coming at all.")
    assert voice.wait_idle()
    ev = [e[:2] for e in log.events if e[0] in ("synth", "play", "played")]
    a, b = "Hmm, you blocked my line on the left, and that was a properly clever move.", "Let me think about this one for a moment, because I really did not see it coming at all."
    assert ev.index(("synth", b)) < ev.index(("played", a))
    assert [e[1] for e in ev if e[0] == "play"] == [a, b]
    voice.close()


def test_kokoro_publishes_his_loudness_while_it_plays_then_zero() -> None:
    import numpy as np

    log = _Log()
    loud_then_quiet = np.concatenate([0.5 * np.ones(2400), 0.1 * np.ones(2400)]).astype(np.float32)

    def play(path: Any) -> _Proc:
        log.add("play", "x")
        return _Proc(4)

    voice = _kokoro(log, synth=lambda text: (loud_then_quiet, 24000), play=play)
    voice.speak("Your turn!")
    assert voice.wait_idle()
    levels = [e[1] for e in log.events if e[0] == "level"]
    from mac import tts as KT  # noqa: N812

    env = KT.envelope(loud_then_quiet, 24000)  # 4 frames of 50 ms
    assert levels[0] == 0.0  # at start-up
    assert levels[1:5] == env and env[0] > 0.5 and env[3] < env[1]  # one per 50 ms, from the samples
    assert levels[-1] == 0.0 and log.hub.state()["speech_level"] == 0.0  # reset at the end
    voice.close()


def test_a_kokoro_failure_mid_game_says_that_line_through_say_and_logs_once() -> None:
    import numpy as np

    log = _Log()
    said: list[str] = []
    lines: list[str] = []

    def synth(text: str) -> tuple[Any, int]:
        if "broken" in text:
            raise RuntimeError("onnx session died")
        return 0.4 * np.ones(1200, np.float32), 24000

    def fallback(text: str) -> None:
        assert log.hub.state()["speaking"] is True  # still muted while say speaks
        said.append(text)

    voice = _kokoro(log, synth=synth, play=lambda path: _Proc(0), fallback=fallback, voice_log=lines.append)
    voice.speak("A broken line.")
    voice.speak("Fine again.")
    voice.speak("Another broken one.")
    assert voice.wait_idle()
    assert said == ["A broken line.", "Another broken one."]  # Kokoro again for the next line
    assert lines == ["kokoro failed (RuntimeError: onnx session died): that line through macOS say"]
    assert log.hub.state()["speaking"] is False
    voice.close()


def test_a_failed_afplay_also_falls_back_to_say() -> None:
    log = _Log()
    said: list[str] = []
    voice = _kokoro(log, play=lambda path: _Proc(0, code=1), fallback=said.append)
    voice.speak("Your turn!")
    assert voice.wait_idle()
    assert said == ["Your turn!"]
    voice.close()


def test_close_mid_chunk_stops_afplay_and_says_nothing_after() -> None:
    """Review repro (close_repro.py): main()'s finally closes the voice while a
    chunk plays: no say fallback, no later chunk starts afplay."""
    import time

    import numpy as np

    class Playing:
        def __init__(self) -> None:
            self.code: int | None = None

        def poll(self) -> int | None:
            return self.code

        def terminate(self) -> None:
            self.code = -15

        def wait(self) -> int | None:
            return self.code

    log = _Log()
    said: list[str] = []
    lines: list[str] = []
    plays: list[Playing] = []

    def play(path: Any) -> Playing:
        plays.append(Playing())
        return plays[-1]

    voice = _kokoro(log, synth=lambda t: (0.3 * np.ones(24000, np.float32), 24000), play=play,
                    fallback=said.append, voice_log=lines.append, clock=time.monotonic, sleep=time.sleep)  # fmt: skip
    voice.speak("First sentence of a long line here. Second sentence that follows it now. Third one too, please.")
    end = time.monotonic() + 2.0
    while not plays and time.monotonic() < end:
        time.sleep(0.01)
    voice.close()
    time.sleep(0.4)
    assert said == [] and lines == []
    assert [p.code for p in plays] == [-15]  # the one that played was stopped, none started after


def test_close_stops_the_say_fallback_too() -> None:
    import threading
    import time

    log = _Log()
    started = threading.Event()

    class Saying:
        code: int | None = None

        def poll(self) -> int | None:
            return self.code

        def terminate(self) -> None:
            self.code = -15
            done.set()

        def wait(self) -> int | None:
            done.wait(2.0)
            return self.code

    done = threading.Event()
    saying = Saying()

    def spawn(cmd: list[str]) -> Saying:
        started.set()
        return saying

    def broken(text: str) -> tuple[Any, int]:
        raise RuntimeError("no model")

    voice = voices.KokoroVoice(log.hub, broken, "am_michael", fallback=lambda t: [voices.SAY, "--", t],
                          spawn=spawn, log=lambda s: None)  # fmt: skip
    voice.speak("Your turn!")
    assert started.wait(2.0)
    voice.close()
    time.sleep(0.05)
    assert saying.code == -15  # say does not outlive the runner


def test_afplay_stopped_by_a_signal_is_not_repeated() -> None:
    """Review repro (sigint_repro.py): Ctrl-C reaches afplay first (-2)."""
    log = _Log()
    said: list[str] = []
    lines: list[str] = []
    voice = _kokoro(log, play=lambda path: _Proc(1, code=-2), fallback=said.append, voice_log=lines.append)
    voice.speak("Your turn, clever human!")
    assert voice.wait_idle()
    assert said == [] and lines == [] and log.hub.state()["speaking"] is False
    voice.close()


def test_afplay_failing_after_it_played_a_while_is_not_repeated() -> None:
    log = _Log()
    said: list[str] = []
    lines: list[str] = []
    voice = _kokoro(log, play=lambda path: _Proc(10, code=1), fallback=said.append, voice_log=lines.append)
    voice.speak("Your turn!")
    voice.speak("Still your turn!")
    assert voice.wait_idle()
    assert said == []  # 0.5 s of it was heard: no say repeat
    assert lines == ["afplay exited 1 after 0.5 s: that chunk is not repeated"]  # once
    voice.close()


def test_kokoro_never_reads_laughter_aloud() -> None:
    log = _Log()
    voice = _kokoro(log)
    voice.speak("Hehe, I'll take the centre!")
    voice.speak("Haha")  # nothing left to say
    assert voice.wait_idle()
    assert [e[1] for e in log.events if e[0] == "synth"] == ["I'll take the centre!"]
    voice.close()


def test_auto_speaks_with_kokoro_when_it_imports_has_its_files_and_warms_up(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    voice, line, hub = _choose(monkeypatch, tmp_path)
    assert isinstance(voice, voices.KokoroVoice) and hub.state()["tts"] == "kokoro"
    assert line == f"speech out: kokoro am_michael ({tmp_path / 'kokoro'}, kokoro-v1.0.onnx)"
    assert voice.fallback is not None  # a failed line goes through say
    voice.close()


def test_the_speech_line_names_kokoros_threads(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from mac import tts as KT  # noqa: N812

    class Synth:
        threads = 2

        def __call__(self, text: str) -> tuple:
            import numpy as np

            return np.zeros(240, np.float32), 24000

    monkeypatch.setattr(KT, "kokoro_engine", lambda d, voice: Synth())
    voice, line, _ = _choose(monkeypatch, tmp_path)
    assert line == f"speech out: kokoro am_michael ({tmp_path / 'kokoro'}, kokoro-v1.0.onnx, 2 threads)"
    voice.close()


@pytest.mark.parametrize(
    ("kw", "why"),
    [
        ({"module": False}, "kokoro_onnx not installed"),
        ({"files": False}, "kokoro-v1.0.onnx, voices-v1.0.bin missing in {d}"),
        ({"fail": RuntimeError("bad model")}, "warm-up failed (RuntimeError: bad model)"),
    ],
)
def test_auto_falls_back_to_say_and_says_why(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, kw: dict, why: str
) -> None:
    voice, line, hub = _choose(monkeypatch, tmp_path, **kw)
    assert isinstance(voice, voices.MacVoice) and hub.state()["tts"] == "mac"
    why = why.format(d=tmp_path / "kokoro")
    assert line == f"speech out: macOS say, Nathan (Enhanced) (kokoro: {why})"
    voice.close()


def test_auto_without_say_leaves_the_voice_to_the_browser(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    voice, line, hub = _choose(monkeypatch, tmp_path, module=False, say=False)
    assert voice is None and hub.state()["tts"] == "browser"
    assert line == f"speech out: the browser's voice (kokoro: kokoro_onnx not installed; say: no {tmp_path / 'say'})"


def test_tts_say_and_browser_skip_kokoro_and_kokoro_refuses_without_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    voice, line, _ = _choose(monkeypatch, tmp_path, "say")
    assert isinstance(voice, voices.MacVoice) and line == "speech out: macOS say, Nathan (Enhanced) (--tts say)"
    voice.close()
    voice, line, hub = _choose(monkeypatch, tmp_path, "browser")
    assert voice is None and line == "speech out: the browser's voice (--tts browser)"
    with pytest.raises(SystemExit, match="--tts kokoro: kokoro_onnx not installed"):
        _choose(monkeypatch, tmp_path / "b", "kokoro", module=False)
    with pytest.raises(SystemExit, match="--tts say needs macOS"):
        _choose(monkeypatch, tmp_path / "c", "say", say=False)


def test_the_tts_flags_and_the_mac_say_alias() -> None:
    parse = cli.build_parser().parse_args
    a = parse(["--sim"])
    assert a.tts == "auto" and a.kokoro_voice == "am_michael" and voices.tts_mode(a) == "auto"
    assert voices.tts_mode(parse(["--sim", "--mac-say"])) == "say"
    assert voices.tts_mode(parse(["--sim", "--tts", "browser"])) == "browser"
    assert voices.tts_mode(parse(["--sim", "--mac-say", "--tts", "say"])) == "say"
    with pytest.raises(SystemExit, match="--mac-say is --tts say"):
        voices.tts_mode(parse(["--sim", "--mac-say", "--tts", "kokoro"]))
    with pytest.raises(SystemExit):
        parse(["--sim", "--tts", "espeak"])


def test_an_unseen_placed_cube_is_not_called_a_theft() -> None:
    probe = roberto_game.RobertoGame(quiet=True, rng=random.Random(0))
    probe.board[7] = "X"
    first, _ = roberto_game.choose_robot_move(probe.board, probe.level, random.Random(0))
    d = BlindCell(roberto_game.RobertoGame(quiet=True, rng=random.Random(0)), blind=first)
    d.start()
    d.human(7)
    assert d.places == [first] and d.g.phase == "verify"
    for _ in range(30):  # 6 s: past VERIFY_S, the camera still blind on that cell
        d.see()
    assert d.g.phase == "human" and d.g._episode is None
    assert not any("stole" in x for x in d.said)
    assert "rage" not in d.gestures and "I can't see my cube" in d.g.message
    free = [c for c in G.legal_moves(d.g.board) if c != first][0]
    d.human(free)  # the game goes on: Roberto answers the next X
    assert len(d.places) == 2


def test_the_trust_ends_once_the_camera_sees_the_cube() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.board = ["", "O", "", "", "", "", "", "X", ""]
    g._unseen = 1
    assert g._view(["", "", "", "", "", "", "", "X", ""])[1] == "O"
    assert g._view(["", "O", "", "", "", "", "", "X", ""])[1] == "O"
    assert g._unseen is None
    # trust is gone: a real removal now shows
    assert g._view(["", "", "", "", "", "", "", "X", ""])[1] == ""
    g._unseen = 1
    g.new_game(0.0)
    assert g._unseen is None


# a hand near the board (lab 2026-11-24): no accusation, no rage


def test_a_hand_hiding_cubes_for_a_moment_is_not_a_cheat() -> None:
    d = _after_one_round(cheat_gestures=True)
    o = d.g.board.index("O")
    said, gestures = len(d.said), len(d.gestures)
    for _ in range(5):  # a hand covers Roberto's cube for 1 s, then moves on
        saved = list(d.world)
        d.world[o] = ""
        d.see()
        d.see()
        d.world = saved
        d.see()
    assert len(d.said) == said and len(d.gestures) == gestures and d.g._episode is None


def test_a_cheat_moves_no_arm_by_default() -> None:
    d = _after_one_round()  # cheat_gestures off: the lab default
    free = list(G.legal_moves(d.g.board))
    gestures = len(d.gestures)
    d.world[free[0]] = d.world[free[1]] = "X"  # a double move: reacts once it held DOUBLE_HOLD_S
    d.see()
    d.see(dt=phrases.DOUBLE_HOLD_S)
    assert d.g.emotion == "laughing" and len(d.gestures) == gestures
    assert cli.build_parser().parse_args(["--sim", "--cheat-gestures"]).cheat_gestures
    assert not cli.build_parser().parse_args(["--sim"]).cheat_gestures


def test_more_squares_need_their_probed_heights() -> None:
    lab = {**LAB_1125, "staging_z": [-0.0172]}  # only Square 1 probed
    arm_bridge.UrArm(lab, log=lambda s: None, staging_squares=1)
    with pytest.raises(SystemExit, match="Square 2, 3"):
        arm_bridge.UrArm(lab, log=lambda s: None, staging_squares=3)
    assert board_start.unprobed_squares({"staging_z": [-0.017, None, -0.017]}, 3) == [2]
    assert board_start.unprobed_squares({}, 1) == []  # one square: as before


def test_every_square_reaches_every_cell() -> None:
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=6)
    for sq in range(6):
        spot = arm.staging_spot(sq)
        assert spot[2] == pytest.approx(-0.0172)
        for cell in range(9):
            steps = arm.plan_place(cell, sq)  # PlanError if out of reach or envelope
            assert steps
    far = arm.staging_spot(5)
    assert (far[0] ** 2 + far[1] ** 2) ** 0.5 < 0.45  # inside the reach limit


def test_several_squares_open_narrow_at_the_pick(monkeypatch: pytest.MonkeyPatch) -> None:
    one = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=1)
    six = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=6)
    assert one.open_pos("open") == arm_bridge.P.PICK_OPEN_POS
    assert six.open_pos("open") == arm_bridge.P.STAGING_MULTI_OPEN_POS
    assert six.open_pos("release") == arm_bridge.P.RELEASE_POS
    monkeypatch.setattr(arm_bridge.P, "ready", lambda: (True, "", phrases.HOME))
    moves: list = []
    monkeypatch.setattr(arm_bridge.P, "run_move", lambda m, env, scale=1.0, start=None, accel=None: moves.append(m) or m.waypoints[-1])
    opens: list[int] = []

    def grip(a: str, p: int = 90) -> dict:
        if a == "open":
            opens.append(p)
        return {"OBJ": 2, "POS": 170} if a == "close" else {"OBJ": 3, "POS": p}

    monkeypatch.setattr(arm_bridge.P, "gripper", grip)
    r = six.place(4, 3)
    assert r.ok and opens == [arm_bridge.P.STAGING_MULTI_OPEN_POS, arm_bridge.P.RELEASE_POS]
    assert not six.place(4, 6).ok  # Square 7 does not exist
    assert not one.place(4, 1).ok  # Square 2 not in use with one square


def test_roberto_picks_the_lowest_square_holding_a_cube() -> None:
    eye, arm = SquaresEye(6, {2, 4}), SquareArm()
    run = web_runner.Runner(roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), FakeHub([]), arm,
                   vision=eye, grab=lambda: "frame", log=lambda s: None)  # fmt: skip
    assert run.pick_square() == 2
    run.execute(actions.Place(4))
    run.worker.join(2.0)
    assert arm.picked == [2]
    eye.staged = set()
    assert run.pick_square() is None
    assert web_runner.Runner(roberto_game.RobertoGame(), FakeHub([]), arm).pick_square() == 0  # --sim: Square 1


def test_staging_squares_flag_takes_one_to_six() -> None:
    assert cli.build_parser().parse_args(["--sim", "--staging-squares", "6"]).staging_squares == 6
    with pytest.raises(SystemExit):
        cli.build_parser().parse_args(["--sim", "--staging-squares", "7"])


def test_a_new_game_without_staged_cubes_asks_for_them_once() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True), staged=False)
    d.start()
    for _ in range(30):
        d.see()
    assert d.said.count(phrases.STOCK_LINE) == 1
    d2 = Drive(roberto_game.RobertoGame(quiet=True), staged=True)
    d2.start()
    for _ in range(30):
        d2.see()
    assert phrases.STOCK_LINE not in d2.said


def test_a_thumbs_face_passes() -> None:
    g = _human_turn()
    g.on_person(ev("gesture", "thumbs_down"), 0.0)
    g.tick(phrases.REACT_S + 0.1)
    assert g.state()["emotion"] != "sad"  # the turn's own face again, as after a quip


def test_open_palm_holds_the_next_move() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    acts = d.g.on_person(ev("gesture", "open_palm"), d.now)
    assert _says(acts) == [phrases.PALM_LINE] and d.g.palm_hold
    d.human(4)  # the X lands while the palm is up: Roberto waits
    assert d.places == [] and d.g.phase == "robot"
    d.handle(d.g.on_person(ev("gesture", "none"), d.now))
    d.see()
    assert len(d.places) == 1 and not d.g.palm_hold


def test_palm_hold_released_when_camera_quiet() -> None:
    g = _human_turn()
    g.on_person(ev("gesture", "open_palm"), 0.0)
    g.on_person(ev("gesture", "none"), 1.2)  # what the reader sends once frames stop
    assert not g.palm_hold


def test_a_lost_face_keeps_a_raised_palm() -> None:
    g = _human_turn()
    g.on_person(ev("gesture", "open_palm"), 0.0)
    g.on_person(ev("left"), 2.5)  # the raised palm hides the face; the hand is still up
    assert g.palm_hold


def test_open_palm_held_during_a_motion_halts_it() -> None:
    g = _human_turn(quiet=True)
    g.busy = "place"
    acts = g.on_person(ev("gesture", "open_palm"), 0.0)  # held 0.4 s by the reader already
    assert _says(acts) == [] and g.palm_hold and _moves(acts) == []
    assert not [a for a in g.tick(0.1) if isinstance(a, actions.Halt)]  # not yet PALM_HALT_S in all
    halt = [a for a in g.tick(phrases.PALM_HALT_EXTRA_S + 0.01) if isinstance(a, actions.Halt)]
    assert halt and halt[0].line == phrases.PALM_HALT_LINE
    assert not [a for a in g.tick(1.0) if isinstance(a, actions.Halt)]  # once
    from mac.person import GESTURE_HOLD_S

    assert pytest.approx(GESTURE_HOLD_S + phrases.PALM_HALT_EXTRA_S) == 0.6  # 0.6 s in all


def test_new_game_and_reset_arm_clear_a_palm_hold() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    d.handle(d.g.on_person(ev("gesture", "open_palm"), d.now))
    d.human(4)
    assert d.g.palm_hold and "palm" in d.g.message  # the operator sees why he waits
    d.cmd(cmd="reset_arm")
    assert not d.g.palm_hold
    d2 = Drive(roberto_game.RobertoGame(quiet=True))
    d2.start()
    d2.handle(d2.g.on_person(ev("gesture", "open_palm"), d2.now))
    d2.cmd(cmd="new_game")
    assert not d2.g.palm_hold


def test_no_think_gesture_while_the_palm_is_up() -> None:
    d = Drive(roberto_game.RobertoGame())  # social motion on: he would "think" with the arm
    d.start()
    d.handle(d.g.on_person(ev("gesture", "open_palm"), d.now))
    d.human(4)
    assert "think" not in d.gestures and d.places == []
    d.handle(d.g.on_person(ev("gesture", "none"), d.now))
    d.see()
    assert len(d.places) == 1


def test_wave_event_greets() -> None:
    acts = _human_turn().on_person(ev("gesture", "wave"), 0.0)
    assert phrases.HELLO_LINE in _says(acts) or any(t in phrases.WAVE_LINES for t in _says(acts))


def test_a_camera_wave_after_an_absence_is_a_new_player() -> None:
    prof = {"name": "Anna", "difficulty": "easy", "games_played": 3,
            "human_wins": 1, "robot_wins": 1, "draws": 1}  # fmt: skip
    d = _p(player=dict(prof))
    d.g.presence_live = True
    d.g.on_presence(False, 200.0)
    d.g.on_presence(False, 216.0)  # away more than 15 s
    d.g.on_presence(True, 230.0)
    acts = d.g.on_person(ev("gesture", "wave"), 231.0)
    assert d.g.player is None and phrases.ONBOARD_LINE in _says(acts)


def test_runner_feeds_person_events() -> None:
    class Reader:
        present = True

        def __init__(self) -> None:
            self.events = [ev("gesture", "thumbs_up")]

        def poll(self) -> list:
            out, self.events = self.events, []
            return out

    hub = FakeHub([])
    t = [100.0]
    run = web_runner.Runner(roberto_game.RobertoGame(quiet=True), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
                   world=web_runner.SimWorld(), clock=lambda: t[0], log=lambda s: None, person=Reader())  # fmt: skip
    run.run_actions(run.game.new_game(t[0]))
    t[0] += 5.0  # "New game! ..." is over
    run.step()
    assert run.game.presence_live and any(t in phrases.THUMBS_UP_LINES for _, t, _ in hub.lines)


def test_cli_person_flags() -> None:
    assert cli.build_parser().parse_args(["--sim", "--no-person"]).no_person
    assert cli.build_parser().parse_args(["--sim", "--person-camera", "1"]).person_camera == 1
    assert cli.build_parser().parse_args(["--sim"]).person_camera is None


def test_the_runner_feeds_presence_from_the_person_reader() -> None:
    class Away:
        present = False

        def poll(self) -> list:
            return []

    t = [100.0]
    prof = {"name": "Anna", "difficulty": "easy", "games_played": 0,
            "human_wins": 0, "robot_wins": 0, "draws": 0}  # fmt: skip
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, personalize=True, player=prof), FakeHub([]),
        arm_bridge.SimArm(0.0, log=lambda s: None), world=web_runner.SimWorld(), clock=lambda: t[0],
        log=lambda s: None, person=Away(),
    )  # fmt: skip
    for _ in range(90):  # 18 s with nobody in view
        t[0] += 0.2
        run.step()
    assert run.game._new_arrival


def test_start_person_reader(monkeypatch: pytest.MonkeyPatch) -> None:
    from mac import person as PR  # noqa: N812
    from mac import safety_eye as SE  # noqa: N812

    made: list[int] = []
    asked: list[bool] = []

    class Fake:
        age = None

        def __init__(self, index: int, debug: bool = False, age: bool = True) -> None:
            made.append(index)
            asked.append(age)

    laptop, d435 = ("MacBook Air Camera", "6C707041"), ("Intel RealSense RGB", "0x1100")
    monkeypatch.setattr(PR, "PersonReader", Fake)
    monkeypatch.setattr(SE, "system_cameras", lambda: [laptop, d435])
    parse = cli.build_parser().parse_args
    assert web_runner.start_person_reader(parse(["--sim", "--no-person"])) is None
    assert isinstance(web_runner.start_person_reader(parse(["--sim"])), Fake) and made == [1]
    assert isinstance(web_runner.start_person_reader(parse(["--sim", "--person-camera", "2"])), Fake)
    assert made[-1] == 2 and asked[-1] is True
    web_runner.start_person_reader(parse(["--sim", "--no-age-style"]))
    assert asked[-1] is False  # the kill-switch: the age model is never even loaded
    assert web_runner.start_person_reader(parse(["--no-arm"]), board_index=1) is None  # never the D435
    monkeypatch.setattr(SE, "system_cameras", lambda: [d435])
    assert web_runner.start_person_reader(parse(["--sim"])) is None  # no laptop camera

    def broken(index: int, **_: object) -> None:
        raise RuntimeError("emotion.onnx: truncated")

    monkeypatch.setattr(PR, "PersonReader", broken)
    monkeypatch.setattr(SE, "system_cameras", lambda: [laptop])
    assert web_runner.start_person_reader(parse(["--sim"])) is None  # the game runs without it


def test_speakable_drops_written_laughter() -> None:
    assert [chat.speakable(said) for said, _ in LAUGH_CASES] == [want for _, want in LAUGH_CASES]


def test_the_models_laughter_is_neither_shown_nor_said() -> None:
    assert chat.chat_line("Hehe, the capital is Bern.") == "The capital is Bern."
    assert chat.chat_line("Haha!") == ""  # nothing left: the canned line instead
    p = phrases.CHAT_PERSONA
    assert "hehe" in p and "haha" in p and "lol" in p  # the model is told first


def test_mac_say_never_reads_laughter_aloud() -> None:
    from web.server import Hub

    hub = Hub()
    calls: list[list[str]] = []
    voice = voices.MacVoice(hub, None, run=calls.append, log=lambda s: None)
    voice.speak("Hehe, I'll take the centre!")
    voice.speak("Haha")  # nothing left to say
    assert voice.wait_idle()
    assert calls == [[voices.SAY, "--", "I'll take the centre!"]]
    voice.close()


def test_thumbs_up_nods_and_thanks() -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0))
    assert g.state()["emotion"] == "happy"  # the face at once; the words from the model
    acts = g.on_react_reply("", ask, 1.0)  # the model was too slow: the canned reaction
    assert _moves(acts) == ["nod"] and _says(acts)[0] in phrases.THUMBS_UP_LINES


def test_thumbs_down_droops() -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_down"), 0.0))
    assert g.state()["emotion"] == "sad"
    acts = g.on_react_reply("", ask, 1.0)
    assert _moves(acts) == ["sad"] and _says(acts)[0] in phrases.THUMBS_DOWN_LINES


def test_a_reaction_asks_the_model_with_the_game_and_the_person() -> None:
    g = _human_turn()
    g.board = ["X", "", "", "", "O", "", "", "", ""]
    g.person_mood = "happiness"
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_down"), 0.0))
    assert "thumbs down" in ask.text
    assert "Whose turn: HUMAN" in ask.context and "0 top left: red X" in ask.context
    assert "4 centre: black O" in ask.context and "smiling" in ask.context
    assert "[GESTURE: name]" in ask.context and "shrug" in ask.context and "rage" not in ask.context


def test_the_models_reaction_is_said_and_its_gesture_played() -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_down"), 0.0))
    acts = g.on_react_reply("Hehe, tough crowd! [GESTURE: shrug]", ask, 1.0)
    assert _says(acts) == ["Tough crowd!"] and _moves(acts) == ["shrug"]


def test_a_gesture_tag_inside_the_sentence_leaves_no_gap() -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "i_love_you"), 0.0))
    acts = g.on_react_reply("I got you [GESTURE: wave]. Let's focus on the game.", ask, 1.0)
    assert _says(acts) == ["I got you. Let's focus on the game."] and _moves(acts) == ["wave"]


def test_a_bold_gesture_from_the_model_needs_the_opt_in() -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_down"), 0.0))
    acts = g.on_react_reply("Grr! [GESTURE: rage]", ask, 1.0)
    assert _says(acts) == ["Grr!"] and _moves(acts) == []  # a hand may be right at the board
    g2 = _human_turn(cheat_gestures=True)
    ask2 = _react_chat(g2.on_person(ev("gesture", "thumbs_down"), 0.0))
    assert "rage" in ask2.context and _moves(g2.on_react_reply("Grr! [GESTURE: rage]", ask2, 1.0)) == ["rage"]


def test_no_arm_gesture_while_busy() -> None:
    g = _human_turn()
    g.busy = "place"
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0))
    acts = g.on_react_reply("Thanks! [GESTURE: nod]", ask, 1.0)
    assert _says(acts) == ["Thanks!"] and _moves(acts) == [] and g.busy == "place"


def test_one_reaction_at_a_time_whatever_the_signal() -> None:
    g = _human_turn()
    assert _react_chat(g.on_person(ev("gesture", "thumbs_down"), 0.0))
    assert g.on_person(ev("gesture", "thumbs_down"), 1.0) == []  # the same expression again
    assert g.on_person(ev("gesture", "thumbs_up"), 3.0) == []  # anything else, too soon
    assert g.on_person(ev("mood", "anger"), 5.0) == []
    t = phrases.REACT_COOLDOWN_S + 0.5
    assert g.on_person(ev("gesture", "thumbs_down"), t) == []  # the same one: REACT_REPEAT_S
    assert _react_chat(g.on_person(ev("gesture", "victory"), t))
    assert _react_chat(g.on_person(ev("mood", "anger"), t + phrases.REACT_COOLDOWN_S + 0.5))  # not used up at 5.0


@pytest.mark.parametrize("gesture", ["thumbs_up", "thumbs_down", "victory", "pointing_up", "closed_fist", "i_love_you"])
def test_every_hand_sign_gets_a_reaction(gesture: str) -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", gesture), 0.0))
    assert ask.fallback and _says(g.on_react_reply("", ask, 1.0)) == [ask.fallback]


def test_moods_react_once_a_game() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    t = d.now
    for i, mood in enumerate(("happiness", "surprise", "anger")):
        assert _react_chat(d.g.on_person(ev("mood", mood), t + i * 10)), mood
    assert d.g.on_person(ev("mood", "neutral"), t + 50) == []
    assert d.g.on_person(ev("mood", "surprise"), t + 100) == []  # once a game
    d.now = t + 200
    d.cmd(cmd="new_game")
    d.see()
    assert _react_chat(d.g.on_person(ev("mood", "surprise"), d.now))


def test_a_sad_face_never_gets_a_reaction_or_reaches_the_model() -> None:
    # FER+ "sad" is mostly a neutral face looking down at the board (2026-12-05).
    g = _human_turn(quiet=True, level="hard", personalize=True)
    assert g.on_person(ev("mood", "sadness"), 0.0) == []
    g.phase, g.winner = "over", "O"
    assert g.on_person(ev("mood", "sadness"), 40.0) == []  # not after a loss either
    assert g.person_mood == "sadness" and "sad" not in g.live_state()
    assert "sad" not in " ".join(v[0] for v in phrases.REACTIONS.values()).lower()


def test_good_sport_on_happy_after_loss() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.winner = "over", "X"
    ask = _react_chat(g.on_person(ev("mood", "happiness"), 0.0))
    assert ask.fallback in phrases.GOOD_SPORT_LINES and "beat" in ask.text


def test_blocking_roberto_makes_him_mad_for_a_moment() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    g.board = ["O", "O", "", "X", "", "", "", "", ""]
    ask = _react_chat(g._accept_human(2, 10.0))
    assert ask.fallback in phrases.BLOCKED_LINES and "blocked" in ask.text and "GESTURE" not in ask.context
    assert g.state()["emotion"] == "mad"
    g.tick(10.0 + phrases.REACT_S + 0.1)
    assert g.state()["emotion"] != "mad"


def test_a_two_in_a_row_surprises_him() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    g.board = ["X", "", "", "", "O", "", "", "", ""]
    assert _react_chat(g._accept_human(1, 0.0)).fallback in phrases.THREAT_LINES
    assert g.state()["emotion"] == "surprised"
    g2 = roberto_game.RobertoGame(quiet=True)
    g2.phase = "human"
    g2.board = ["X", "", "", "", "", "", "O", "O", "X"]
    assert _react_chat(g2._accept_human(2, 0.0)).fallback in phrases.FORK_LINES


def test_a_quiet_move_gets_no_reaction() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    acts = g._accept_human(4, 0.0)
    assert not [a for a in acts if isinstance(a, actions.Chat) and a.purpose == "react"]


def test_a_late_quip_is_dropped_once_roberto_has_moved() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    g.board = ["O", "O", "", "X", "", "", "", "", ""]
    ask = _react_chat(g._accept_human(2, 10.0))
    g.board[5] = "O"  # Roberto placed before the model answered
    assert _says(g.on_react_reply("You blocked me!", ask, 12.0)) == []


def test_the_runner_asks_the_model_for_a_reaction_and_moves_the_arm() -> None:
    asked: list[tuple[str, str]] = []
    arm: list[str] = []
    t = [100.0]
    hub = FakeHub([])
    run = web_runner.Runner(
        roberto_game.RobertoGame(), hub, arm_bridge.SimArm(0.0, log=arm.append), world=web_runner.SimWorld(),
        clock=lambda: t[0], log=lambda s: None, person=_reader(ev("gesture", "thumbs_down")),
        chat=lambda text, system: asked.append((text, system)) or "Fair enough! [GESTURE: shrug]",
    )  # fmt: skip
    run.run_actions(run.game.new_game(t[0]))
    t[0] += 5.0  # "New game! ..." is over
    _step_until(run, t, lambda: "Fair enough!" in _roberto_said(hub) and any("gesture shrug" in a for a in arm))
    assert "Fair enough!" in _roberto_said(hub) and any("gesture shrug" in a for a in arm)
    text, system = asked[0]
    assert "thumbs down" in text and system.startswith(phrases.CHAT_PERSONA) and "[GESTURE: name]" in system


def test_a_slow_model_gets_the_canned_reaction_in_time() -> None:
    import threading

    gate = threading.Event()

    def slow(text: str, system: str) -> str:
        gate.wait(3.0)
        return "Too late!"

    t = [100.0]
    hub = FakeHub([])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True), hub, arm_bridge.SimArm(0.0, log=lambda s: None), world=web_runner.SimWorld(),
        clock=lambda: t[0], log=lambda s: None, person=_reader(ev("gesture", "thumbs_up")), chat=slow,
    )  # fmt: skip
    run.run_actions(run.game.new_game(t[0]))
    t[0] += 5.0  # "New game! ..." is over
    run.step()
    t[0] += phrases.REACT_TIMEOUT_S
    run.step()
    assert any(s in phrases.THUMBS_UP_LINES for s in _roberto_said(hub))
    gate.set()


def test_the_gesture_tables_agree() -> None:
    assert frozenset(phrases.emote.GESTURES) == phrases.VALID_ARM_GESTURES
    assert set(phrases.SOCIAL_GESTURES) | set(phrases.BOLD_GESTURES) == phrases.VALID_ARM_GESTURES
    assert not set(phrases.SOCIAL_GESTURES) & set(phrases.BOLD_GESTURES)
    assert set(phrases.GESTURE_SYNONYMS.values()) | set(phrases.GESTURE_ALIAS.values()) <= phrases.VALID_ARM_GESTURES
    assert all(r[2] in ("", *phrases.SOCIAL_GESTURES) for r in phrases.REACTIONS.values())  # canned: gentle only


def test_gesture_words_map_to_arm_gestures_and_bold_ones_need_the_opt_in() -> None:
    every = phrases.SOCIAL_GESTURES + phrases.BOLD_GESTURES
    for want, words in SYNONYMS.items():
        for word in words.split():
            assert phrases.arm_gesture(word, every) == want, word
            assert phrases.arm_gesture(word, phrases.SOCIAL_GESTURES) == (want if want in phrases.SOCIAL_GESTURES else ""), word
    assert phrases.arm_gesture(" 'Thumbs Up!' ", phrases.SOCIAL_GESTURES) == "nod"
    assert phrases.arm_gesture("Thank-you.", phrases.SOCIAL_GESTURES) == "bow"
    for nothing in ("none", "Nothing", "null", "no gesture", "", "moonwalk", "nod-wave"):
        assert phrases.arm_gesture(nothing, every) == "", nothing


@pytest.mark.parametrize(
    ("word", "want"),
    [
        ("nod", "nod"), ("Smile", "nod"), ("grin", "nod"), ("thumbs up", "nod"), ("thumbs-up", "nod"),
        ('"nod"', "nod"), ("nod.", "nod"), ("laugh", "celebrate"), ("dance", "celebrate"),
        ("confused", "shrug"), ("greet", "wave"), ("thank you", "bow"), ("hmm", "think"),
        ("hesitate", "think"), ("sigh", "sad"),
        ("none", None), ("no gesture", None), ("moonwalk", None), ("nod-wave", None),
        ("angry", None), ("rage", None),  # bold: only with --cheat-gestures
    ],
)  # fmt: skip
def test_a_models_gesture_word_is_mapped_to_an_arm_gesture(word: str, want: str | None) -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0))
    acts = g.on_react_reply(f"Thanks! [GESTURE: {word}]", ask, 1.0)
    assert _says(acts) == ["Thanks!"] and _moves(acts) == ([want] if want else [])
    assert not any(isinstance(a, actions.Log) and "not played" in a.text for a in acts)


def test_the_log_tells_an_unknown_word_from_an_arm_that_may_not_move() -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0))
    acts = g.on_react_reply("Thanks! [GESTURE: moonwalk]", ask, 1.0)
    assert actions.Log("reaction gesture 'moonwalk': no arm gesture for it") in acts
    g2 = _human_turn()
    g2.busy = "place"
    ask2 = _react_chat(g2.on_person(ev("gesture", "thumbs_up"), 0.0))
    acts2 = g2.on_react_reply("Thanks! [GESTURE: smile]", ask2, 1.0)
    assert _moves(acts2) == [] and g2.busy == "place"
    logs = [a.text for a in acts2 if isinstance(a, actions.Log)]
    assert logs and logs[0].startswith("reaction gesture nod skipped: ") and "not played" not in logs[0]


@pytest.mark.parametrize(
    ("reply", "said", "moves"),
    [
        ("Nice! [GESTURE: thumbs up]", "Nice!", ["nod"]),
        ('Nice! [GESTURE: "nod"]', "Nice!", ["nod"]),
        ("Nice! [GESTURE: nod-wave]", "Nice!", []),
        ("Nice! [GESTURE: wave, nod]", "Nice!", []),
        ("Okay. [Gesture: Nod].", "Okay.", ["nod"]),
        ("Thanks, [GESTURE: nod], buddy!", "Thanks, buddy!", ["nod"]),
        ("Sure. GESTURE: nod", "Sure.", []),
        ("Thanks, that means a lot to me! [GESTURE: cele", "Thanks, that means a lot to me!", []),
        ("Yay (smiles) [GESTURE: nod]", "Yay", ["nod"]),
        ("(laughs) Good one! [GESTURE: celebrate]", "Good one!", ["celebrate"]),
        ("Right back at you! [ACTION: nod]", "Right back at you!", []),
        ("Hi there! <GESTURE: nod>", "Hi there!", []),
        ("Hi there! {GESTURE: nod}", "Hi there!", []),
        ("Well... okay then. [GESTURE: shrug]", "Well... okay then.", ["shrug"]),
        ("Aww, what a sweet gesture!", "Aww, what a sweet gesture!", []),  # the word alone is fine
    ],
)  # fmt: skip
def test_tag_text_is_never_said(reply: str, said: str, moves: list[str]) -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0))
    acts = g.on_react_reply(reply, ask, 1.0)
    assert _says(acts) == [said] and _moves(acts) == moves


def test_a_reply_that_is_only_a_tag_gets_the_canned_line() -> None:
    g = _human_turn()
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0))
    acts = g.on_react_reply("[GESTURE: smile] (smiles)", ask, 1.0)
    assert _says(acts) == [ask.fallback] and _moves(acts) == ["nod"]


def test_every_player_change_moves_the_player_epoch_and_every_ask_carries_it() -> None:
    g = _human_turn(quiet=True, personalize=True, player=dict(KUMI))
    e0 = g.player_epoch
    assert g.chat("hi").player_epoch == e0
    assert _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0)).player_epoch == e0
    g.on_voice("my name is Kai", 1.0)  # a rename
    e1 = g.player_epoch
    g.on_voice("new player", 2.0)  # forgotten
    e2 = g.player_epoch
    asks = [a for a in g.on_voice("um, it is me", 3.0) if isinstance(a, actions.Chat)]
    assert asks[0].purpose == "name" and asks[0].player_epoch == e2
    g.on_voice("I'm Lena", 4.0)  # welcomed
    assert e0 < e1 < e2 < g.player_epoch


def test_kumi_new_player_kai_never_hears_kumi_again(tmp_path: Path) -> None:
    asked: list[str] = []

    def model(text: str, system: str) -> str:
        asked.append(system)
        return "Sure thing, Kumi! Put your X in any corner." if "Kumi" in system else "Go for it, Kai."

    run, hub, t = _person_runner(model, KUMI, memory=tmp_path / "pm.json")
    for text in ("where should I start?", "I'm a new player", "My name's Kai", "so what now?"):
        _voice(run, hub, t, text)
    assert run.game.name == "Kai" and len(asked) == 2
    assert "The person is called Kai" in asked[-1] and "Kumi" not in asked[-1]
    said = _roberto_said(hub)
    assert "Sure thing, Kumi! Put your X in any corner." in said  # still Kumi then
    assert not any("Kumi" in s for s in said[said.index(phrases.ONBOARD_LINE):])


def test_a_rename_mid_game_starts_the_chat_memory_afresh() -> None:
    asked: list[str] = []

    def model(text: str, system: str) -> str:
        asked.append(system)
        return "Nice one, Kumi!" if "Kumi" in system else "Nice one, Kai!"

    run, hub, t = _person_runner(model, KUMI)
    for text in ("tell me a joke", "my name is Kai", "and another one"):
        _voice(run, hub, t, text)
    assert "called Kai" in asked[-1] and "Kumi" not in asked[-1]
    assert _roberto_said(hub)[-1] == "Nice one, Kai!"


def test_an_answer_asked_for_the_last_player_is_not_said() -> None:
    import threading

    gate = threading.Event()

    def model(text: str, system: str) -> str:
        gate.wait(3.0)
        return "Good question, Kumi!" if "called Kumi" in system else "Good question!"

    run, hub, t = _person_runner(model, KUMI)
    logs: list[str] = []
    run.log = logs.append
    hub.cmds.append({"cmd": "voice", "text": "why is the sky blue"})
    run.step()
    t[0] += 0.5
    hub.cmds.append({"cmd": "voice", "text": "new player"})
    run.step()
    gate.set()
    _settle(run)
    said = _roberto_said(hub)
    assert phrases.ONBOARD_LINE in said and not any("Kumi" in s for s in said[said.index(phrases.ONBOARD_LINE):])
    assert any("chat" in s and "dropped" in s for s in logs)  # logged, not said


def test_a_name_asked_in_the_last_onboarding_is_dropped() -> None:
    import threading

    gate = threading.Event()

    def model(text: str, system: str) -> str:
        gate.wait(3.0)
        return "Ines"

    run, hub, t = _person_runner(model)
    for text in ("hello", "um, it is me", "new player"):  # the name is still with the model
        t[0] += 1.0
        hub.cmds.append({"cmd": "voice", "text": text})
        run.step()
    gate.set()
    _settle(run)
    assert run.game.name == "" and run.game._onboarding


def test_a_reaction_asked_for_the_last_player_is_dropped() -> None:
    for change in ("I am a new player", "my name is Kai"):
        g = _human_turn(quiet=True, personalize=True, player=dict(KUMI))
        ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 0.0))
        assert "called Kumi" in ask.context
        g.on_voice(change, 1.0)
        out = g.on_react_reply("Thanks, Kumi! [GESTURE: nod]", ask, 2.0)
        assert _says(out) == [] and any(isinstance(a, actions.Log) and "dropped" in a.text for a in out), change


def test_a_reaction_is_not_said_while_roberto_asks_for_a_name() -> None:
    g = _human_turn(quiet=True, personalize=True, player=dict(KUMI))
    ask = _react_chat(g.on_person(ev("mood", "surprise"), 9.0))
    g.on_voice("that is not my name", 10.0)  # asks again: the same player, onboarding
    assert g._onboarding
    out = g.on_react_reply("Oh, what a surprise!", ask, 10.5)
    assert _says(out) == [] and any(isinstance(a, actions.Log) and "dropped" in a.text for a in out)


def test_a_question_back_while_onboarding_is_still_answered() -> None:
    run, hub, t = _person_runner(lambda text, system: "I'm Roberto, the robot arm.")
    for text in ("hello", "who are you?"):
        _voice(run, hub, t, text)
    assert run.game._onboarding and _roberto_said(hub)[-1] == "I'm Roberto, the robot arm."


# onboarding is left alone, lines are spaced (audit 2026-11-28)


def test_no_reaction_while_onboarding_and_nothing_is_used_up() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player=dict(KUMI))
    g.new_game(0.0)
    assert phrases.ONBOARD_LINE in _says(g.on_voice("I'm a new player", 10.0))
    now = 10.4
    for kind, value in (("mood", "sadness"), ("gesture", "thumbs_down"), ("mood", "happiness"),
                        ("gesture", "victory")):  # fmt: skip
        assert not [a for a in g.on_person(ev(kind, value), now) if isinstance(a, (actions.Chat, actions.Say))], value
        now += phrases.REACT_REPEAT_S + 1  # past every cooldown: only onboarding holds them
    assert g._moods_reacted == set() and g._signal_at == {} and g._reacted_at == -1e9
    assert set(_says(g.on_person(ev("gesture", "wave"), now))) & set(phrases.ONBOARD_POOL["normal"])  # a wave still greets
    g.on_voice("My name's Kai", now + 1)
    assert g.name == "Kai"
    assert "looks surprised" in _react_chat(g.on_person(ev("mood", "surprise"), now + 2)).text


def test_an_open_palm_while_onboarding_holds_without_a_word() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True)
    g.new_game(0.0)
    g.on_voice("hello", 1.0)
    assert g._onboarding
    acts = g.on_person(ev("gesture", "open_palm"), 2.0)
    assert g.palm_hold and _says(acts) == []


def test_a_move_while_onboarding_changes_the_face_but_gets_no_quip() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True)
    g.phase = "human"
    g.board = ["O", "O", "", "X", "", "", "", "", ""]
    g.on_voice("hello", 1.0)  # ONBOARD_LINE: Roberto asks for the name
    acts = g._accept_human(2, 10.0)
    assert not [a for a in acts if isinstance(a, actions.Chat)] and g.state()["emotion"] == "mad"
    assert g._reacted_at == -1e9


def test_spontaneous_reactions_wait_until_roberto_has_finished_his_line() -> None:
    asked: list[str] = []
    reader = _reader()
    run, hub, t = _person_runner(lambda text, system: asked.append(text) or "Nice!", reader=reader)

    def shows(kind: str, value: str, dt: float) -> None:
        t[0] += dt
        reader.events.append(ev(kind, value))
        run.step()
        _step_until(run, t, lambda: run._chat_pending is None)

    shows("gesture", "thumbs_up", 0.5)  # "New game! ..." is still being said
    assert asked == []
    _voice(run, hub, t, "teach me how to play")  # TEACH_LINE: a long one
    shows("mood", "happiness", 0.5)
    assert asked == []
    shows("mood", "happiness", phrases.REACT_GAP_S + phrases.SPEECH_S_PER_CHAR * len(phrases.TEACH_LINE))
    assert len(asked) == 1 and asked[0].startswith("(The person is smiling.")  # nothing used up while he talked


def test_a_chat_answer_holds_the_next_reaction_too() -> None:
    asked: list[str] = []
    reader = _reader()

    def model(text: str, system: str) -> str:
        asked.append(text)
        return "The capital of Switzerland is Bern."

    run, hub, t = _person_runner(model, reader=reader)
    _voice(run, hub, t, "what is the capital of Switzerland", dt=10.0)
    assert _roberto_said(hub)[-1] == "The capital of Switzerland is Bern."
    t[0] += 0.5
    reader.events.append(ev("gesture", "thumbs_up"))
    run.step()
    assert not any("thumbs up" in q for q in asked)


def test_the_runners_own_lines_hold_the_next_reaction(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(arm_bridge.P, "clear_halt", lambda owner=None: False)
    t = [100.0]
    hub = FakeHub([])
    run = web_runner.Runner(roberto_game.RobertoGame(quiet=True), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
                   world=web_runner.SimWorld(), clock=lambda: t[0], log=lambda s: None, live=True)  # fmt: skip
    run.game.phase = "human"
    run.execute(actions.Retreat())  # "Someone else stopped me. ...", straight to the hub
    assert any(text == phrases.OUTSIDE_HALT_LINE for _, text, _ in hub.lines)
    assert run.game.on_person(ev("gesture", "thumbs_up"), t[0] + 0.5) == []


def test_a_move_quip_is_not_held_by_roberto_s_last_line() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    g.board = ["O", "O", "", "X", "", "", "", "", ""]
    g.spoke(9.0, "I'll take the top middle. Your turn!")
    assert g.on_person(ev("mood", "surprise"), 9.5) == []  # spontaneous: waits for the line
    assert "blocked" in _react_chat(g._accept_human(2, 10.0)).text


def test_no_nudge_while_onboarding_or_right_after_it() -> None:
    def game() -> roberto_game.RobertoGame:
        g = roberto_game.RobertoGame(quiet=True, personalize=True, player=dict(KUMI))
        g.staged = True
        g.new_game(0.0)
        g.tick(0.2)
        return g

    g = game()
    g.on_voice("I am a new player", 20.0)
    assert not _nudged(_says(g.tick(25.3)))
    assert not _nudged(_says(g.tick(46.0)))  # still asking for the name, 26 s on
    g2 = game()
    g2.on_voice("new player", 15.0)
    g2.on_voice("My name is Kai", 24.0)
    assert not _nudged(_says(g2.tick(25.3)))  # 1.3 s after "Nice to meet you, Kai!"
    assert _nudged(_says(g2.tick(49.5)))  # the turn's own nudge, 25 s after the last word
    g3 = roberto_game.RobertoGame(quiet=True)
    g3.staged = True
    g3.new_game(0.0)
    g3.tick(0.2)
    g3.on_voice("new game", 20.0)
    assert not _nudged(_says(g3.tick(25.3)))  # 5 s into the new game


def test_no_nudge_while_roberto_is_still_talking() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged = True
    g.new_game(0.0)
    g.tick(0.2)
    g.spoke(25.0, phrases.HAPPY_LINES[0])
    end = 25.0 + phrases.REACT_GAP_S + phrases.SPEECH_S_PER_CHAR * len(phrases.HAPPY_LINES[0])
    assert not _nudged(_says(g.tick(25.3)))
    assert not _nudged(_says(g.tick(end + 1.0)))  # never on the heels of his line (a chat reply)
    assert _nudged(_says(g.tick(end + g.nudge_after_s + 0.1)))  # silence counts from its end


def test_a_reaction_is_not_asked_while_the_chat_is_busy_and_nothing_is_used_up() -> None:
    g = _human_turn(quiet=True)
    g.chat_busy = True
    assert g.on_person(ev("gesture", "thumbs_up"), 10.0) == []
    assert g.on_person(ev("mood", "surprise"), 10.5) == []
    assert g._reacted_at == -1e9 and g._signal_at == {} and g._moods_reacted == set()
    g.chat_busy = False
    assert "thumbs up" in _react_chat(g.on_person(ev("gesture", "thumbs_up"), 11.0)).text


def test_a_pending_reaction_never_swallows_the_persons_question() -> None:
    import threading

    gate, asked = threading.Event(), []
    reader = _reader()
    model = _gated_model(gate, asked, {"thumbs up": "Thanks!", "colour": "Blue, like the sky!"}, wait_for="thumbs up")
    run, hub, t = _person_runner(model, player=KUMI, reader=reader)
    t[0] += 8.0  # "New game! ..." is over
    reader.events.append(ev("gesture", "thumbs_up"))
    run.step()
    assert run._chat_pending is not None and run.game.chat_busy
    t[0] += 0.5
    hub.cmds.append({"cmd": "voice", "text": "what is your favourite colour?"})
    run.step()
    gate.set()
    _until_free(run, t)
    _settle(run)
    assert any("colour" in q for q in asked)
    said = _roberto_said(hub)
    assert "Blue, like the sky!" in said and "Thanks!" not in said
    assert not any(s in phrases.THUMBS_UP_LINES for s in said)  # the dropped reaction is not said late


def test_a_pending_reaction_never_turns_a_name_into_friend() -> None:
    import threading

    gate, asked = threading.Event(), []
    reader = _reader()
    model = _gated_model(gate, asked, {"friends": "Kai", "thumbs up": "Thanks!"}, wait_for="thumbs up")
    run, hub, t = _person_runner(model, reader=reader)
    t[0] += 8.0  # "New game! ..." is over
    reader.events.append(ev("gesture", "thumbs_up"))
    run.step()  # a reaction is in flight
    t[0] += 0.5
    hub.cmds.append({"cmd": "voice", "text": "hello"})
    run.step()
    assert run.game._onboarding
    t[0] += 3.0
    hub.cmds.append({"cmd": "voice", "text": "Kai is what my friends say"})
    run.step()
    gate.set()
    _until_free(run, t)
    _settle(run)
    assert run.game.name == "Kai"
    said = _roberto_said(hub)
    assert not any(phrases.NAME_UNSURE_LINE in s for s in said)
    assert said[-1].startswith("Nice to meet you, Kai!")  # no reaction after the welcome


def test_a_pending_chat_never_turns_a_name_into_friend() -> None:
    import threading

    gate, asked = threading.Event(), []
    model = _gated_model(gate, asked, {"who are you": "I'm Roberto, the robot arm.", "friends": "Kai"},
                         wait_for="who are you")  # fmt: skip
    run, hub, t = _person_runner(model)
    _voice(run, hub, t, "hello")
    t[0] += 2.0
    hub.cmds.append({"cmd": "voice", "text": "who are you?"})
    run.step()  # the question back is with the model
    t[0] += 1.0
    hub.cmds.append({"cmd": "voice", "text": "Kai is what my friends say"})
    run.step()  # the name waits for the slot
    assert run.game.chat_busy
    gate.set()
    _until_free(run, t)
    assert run.game.name == "Kai"
    said = _roberto_said(hub)
    assert "I'm Roberto, the robot arm." in said and not any(phrases.NAME_UNSURE_LINE in s for s in said)
    assert said.index("I'm Roberto, the robot arm.") < len(said) - 1 and said[-1].startswith("Nice to meet you, Kai!")


def test_questions_behind_a_pending_one_are_answered_in_turn_at_most_three() -> None:
    import threading

    gate, asked = threading.Event(), []
    answers = {f"number {n}": f"Answer {n}." for n in range(1, 6)}
    run, hub, t = _person_runner(_gated_model(gate, asked, answers, wait_for="number 1"), player=KUMI)
    t[0] += 8.0  # "New game! ..." is over
    for n in range(1, 6):
        hub.cmds.append({"cmd": "voice", "text": f"tell me about number {n}"})
    run.step()
    gate.set()
    _step_until(run, t, lambda: "Answer 4." in _roberto_said(hub), limit=3.0)
    _settle(run)
    said = [s for s in _roberto_said(hub) if s.startswith("Answer")]
    assert said == ["Answer 1.", "Answer 2.", "Answer 3.", "Answer 4."]  # the fifth found no room
    assert not run.game.chat_busy


def test_a_reaction_skipped_for_a_pending_chat_is_not_used_up() -> None:
    import threading

    gate, asked = threading.Event(), []
    reader = _reader()
    model = _gated_model(gate, asked, {"joke": "Why did the robot cross the road?", "looks surprised": "Chin up!"},
                         wait_for="joke")  # fmt: skip
    run, hub, t = _person_runner(model, player=KUMI, reader=reader)
    t[0] += 8.0  # "New game! ..." is over
    hub.cmds.append({"cmd": "voice", "text": "tell me a joke"})
    run.step()
    t[0] += 0.5
    reader.events.append(ev("mood", "surprise"))
    run.step()  # the joke holds the slot: no reaction, nothing used up
    assert run.game._moods_reacted == set() and run.game._reacted_at == -1e9
    gate.set()
    _until_free(run, t)
    t[0] += 10.0
    reader.events.extend([ev("mood", "neutral"), ev("mood", "surprise")])
    run.step()
    _until_free(run, t)
    assert any("looks surprised" in q for q in asked) and "Chin up!" in _roberto_said(hub)


def test_a_wrong_name_keeps_score_and_difficulty() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player=dict(DAN))
    g.new_game(0.0)
    assert phrases.WRONG_NAME_LINE in _says(g.on_voice("that is not my name", 1.0))
    acts = g.on_voice("Tony", 2.0)
    assert g.name == "Tony" and g.level == "hard" and g.score == {"human": 1, "robot": 3, "draw": 1}
    assert _remembered(acts)[-1] == {**DAN, "name": "Tony", "address": "", "style": "normal", "style_chosen": False}
    assert not g._onboarding


def test_no_reaction_gesture_while_the_palm_is_up() -> None:
    g = _human_turn()
    assert _says(g.on_person(ev("gesture", "open_palm"), 0.0)) == [phrases.PALM_LINE]
    ask = _react_chat(g.on_person(ev("gesture", "thumbs_up"), 10.0))  # the sign changed, the palm holds on
    assert "[GESTURE: name]" not in ask.context and ask.gesture == ""
    acts = g.on_react_reply("Thanks! [GESTURE: nod]", ask, 11.0)
    assert _says(acts) == ["Thanks!"] and _moves(acts) == [] and g.busy is None
    g2 = _human_turn()
    ask = _react_chat(g2.on_person(ev("gesture", "thumbs_up"), 0.0))  # asked before the palm went up
    g2.on_person(ev("gesture", "open_palm"), 1.0)
    acts = g2.on_react_reply("", ask, 2.5)  # too slow: the canned line, its nod held back
    assert _says(acts) and _moves(acts) == [] and g2.busy is None
    acts = g2.on_person(ev("gesture", "wave"), 3.0)
    assert _says(acts) and _moves(acts) == []  # a wave back is words only while the palm is up


def test_a_new_face_starts_with_no_mood() -> None:
    g = _human_turn(quiet=True)
    g.on_person(ev("mood", "surprise"), 0.0)
    g.on_person(ev("left"), 20.0)
    assert g.person_mood == "neutral"
    g.on_person(ev("arrived"), 30.0)
    assert "looks" not in _react_chat(g.on_person(ev("gesture", "thumbs_up"), 31.0)).context
    g2 = roberto_game.RobertoGame(quiet=True, personalize=True, player=dict(KUMI))
    g2.on_person(ev("mood", "surprise"), 0.0)
    g2.new_player(1.0)
    assert g2.person_mood == "neutral"


@pytest.mark.parametrize(
    ("text", "name", "level"),
    [
        ("I'm intermediate", None, None),
        ("I'm terrible at this", None, None),
        ("I'm nervous", None, None),
        ("I play sometimes", None, None),
        ("sometimes", None, None),
        ("it's me", None, None),
        ("it is me", None, None),
        ("Absolutely", None, None),
        ("Of course", None, None),
        ("I guess so", None, None),
        ("Not at all", None, None),
        ("play easier", None, "easy"),
        ("harder please", None, "hard"),
        ("make it harder", None, "hard"),
        ("unbeatable", None, "hard"),
        ("max difficulty", None, "hard"),
        ("Kai, easy mode", "Kai", "easy"),
        ("Lena, hard", "Lena", None),  # the name is kept; a bare "hard" sets no level (as before)
        ("Sam, harder", "Sam", "hard"),
        ("Max", "Max", None),
    ],
)
def test_an_answer_without_a_name_gives_none(text: str, name: str | None, level: str | None) -> None:
    assert phrases.parse_intro(text) == (name, level)


def test_an_onboarding_answer_without_a_name_is_never_welcomed_as_one() -> None:
    for text in ("play easier", "I'm intermediate", "it's me", "unbeatable", "I play sometimes"):
        g = roberto_game.RobertoGame(quiet=True, personalize=True, level="hard")
        g.new_game(0.0)
        g.new_player(1.0)
        acts = g.on_voice(text, 3.0)
        assert g.player is None and g._onboarding, text
        assert _remembered(acts) == [] and not any("Nice to meet you" in s for s in _says(acts)), text
        assert any(isinstance(a, actions.Chat) and a.purpose == "name" for a in acts), text  # the model is asked


def test_not_a_new_player_is_an_answer() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True)
    g.new_game(0.0)
    g.on_voice("hello", 1.0)
    g.on_voice("I am Kai and I am not a new player", 3.0)
    assert g.name == "Kai" and not g._onboarding and g.level != "easy"
    g2 = roberto_game.RobertoGame(quiet=True, personalize=True, player=dict(KUMI))
    g2.new_game(0.0)
    acts = g2.on_voice("I'm not a new player", 3.0)
    assert g2.name == "Kumi" and _remembered(acts) == [] and not g2._onboarding


def test_a_name_with_new_player_while_onboarding_is_the_answer() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True)
    g.new_game(0.0)
    g.on_voice("hello", 1.0)
    g.on_voice("Hi, I am Kai, a new player", 3.0)
    assert g.name == "Kai" and not g._onboarding
    assert phrases.parse_intro("new player") == (None, "easy")


# the person reader's startup line (audit 2026-11-28)


def test_the_startup_line_says_what_the_person_reader_loaded(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    from mac import person as PR  # noqa: N812
    from mac import safety_eye as SE  # noqa: N812

    loaded = {"faces": object(), "emotion": object(), "hands": object(), "age": object()}

    class Fake:
        def __init__(self, index: int, debug: bool = False, age: bool = True) -> None:
            self.faces, self.emotion, self.hands = loaded["faces"], loaded["emotion"], loaded["hands"]
            self.age = loaded["age"] if age else None

    monkeypatch.setattr(PR, "PersonReader", Fake)
    monkeypatch.setattr(SE, "system_cameras", lambda: [("MacBook Air Camera", "6C707041")])
    parse = cli.build_parser().parse_args
    web_runner.start_person_reader(parse(["--sim"]))
    signs = ", ".join(g.replace("_", " ") for g in PR.GESTURES)
    want = f"person reader on camera 0: faces, mood (FER+), hand signs ({signs}) and wave, age (style seed)"
    assert capsys.readouterr().out.strip() == want  # the lab sees at a glance that the age model is active
    loaded["hands"] = None
    web_runner.start_person_reader(parse(["--sim"]))
    out = capsys.readouterr().out.strip()
    assert out.startswith("person reader on camera 0: faces, mood (FER+), age (style seed); missing: hand signs and wave")
    assert "victory" not in out
    loaded["faces"] = loaded["emotion"] = None
    web_runner.start_person_reader(parse(["--sim"]))
    out = capsys.readouterr().out.strip()
    assert out.startswith("person reader on camera 0: age (style seed); missing: faces, mood, hand signs and wave")
    loaded["age"] = None  # the optional age model: its own line, never "missing"
    web_runner.start_person_reader(parse(["--sim"]))
    out = capsys.readouterr().out
    assert "no age model" in out and "fetch_age_model.sh" in out and "hand signs and wave (models: infra/tools/fetch_models.sh)\n" in out
    web_runner.start_person_reader(parse(["--sim", "--no-age-style"]))
    assert "age" not in capsys.readouterr().out


# the independent review (2026-11-30)


def test_an_unanswered_name_question_ends_when_a_game_starts() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True, personalize=True))
    d.start()
    d.handle(d.g.on_social("wave", d.now))
    assert d.g._onboarding
    d.now += 2.0
    d.cmd(cmd="new_game")  # New Game in the UI instead
    d.see()
    assert not d.g._onboarding
    d.now += 10.0
    assert _react_chat(d.g.on_person(ev("gesture", "thumbs_up"), d.now))  # reactions are back
    assert _says(d.g.on_person(ev("gesture", "open_palm"), d.now + 1.0)) == [phrases.PALM_LINE]


def test_a_question_waiting_behind_the_name_is_still_answered() -> None:
    import threading

    gate, asked = threading.Event(), []
    model = _gated_model(gate, asked, {"friends": "Kai", "rules": "Three in a row wins."}, wait_for="friends")
    run, hub, t = _person_runner(model)
    _voice(run, hub, t, "hello")
    t[0] += 2.0
    hub.cmds.append({"cmd": "voice", "text": "Kai is what my friends say"})
    run.step()  # the name is with the model
    t[0] += 0.5
    hub.cmds.append({"cmd": "voice", "text": "what are the rules?"})
    run.step()  # the question waits behind it
    gate.set()
    _step_until(run, t, lambda: "Three in a row wins." in _roberto_said(hub), limit=3.0)
    _settle(run)
    assert run.game.name == "Kai" and "Three in a row wins." in _roberto_said(hub)


def test_a_question_that_takes_the_slot_from_a_reaction_gets_the_reactions_time_too() -> None:
    import threading

    reaction, colour = threading.Event(), threading.Event()

    def model(text: str, system: str) -> str:  # one at a time, as Ollama on this Mac
        if "thumbs up" in text:
            reaction.wait(5.0)
            return "Thanks!"
        colour.wait(5.0)
        return "Blue, like the sky!"

    reader = _reader()
    run, hub, t = _person_runner(model, player=KUMI, reader=reader)
    t[0] += 8.0  # "New game! ..." is over
    reader.events.append(ev("gesture", "thumbs_up"))
    run.step()  # the reaction is with the model
    t[0] += 0.5
    hub.cmds.append({"cmd": "voice", "text": "what is your favourite colour?"})
    run.step()  # the question takes the slot
    t[0] += phrases.CHAT_TIMEOUT_S + 0.1  # Ollama still finishes the dropped reaction first
    run.step()
    assert not any(s.startswith("I'm Roberto") for s in _roberto_said(hub))  # no canned line yet
    colour.set()
    _step_until(run, t, lambda: "Blue, like the sky!" in _roberto_said(hub), limit=3.0)
    reaction.set()
    assert "Blue, like the sky!" in _roberto_said(hub)


def test_a_new_player_gets_their_own_reactions() -> None:
    g = _human_turn(quiet=True, personalize=True, player=dict(KUMI))
    assert _react_chat(g.on_person(ev("mood", "surprise"), 10.0))
    assert _react_chat(g.on_person(ev("gesture", "thumbs_up"), 20.0))
    g.new_player(25.0)
    g.on_voice("I'm Kai", 26.0)
    assert g.name == "Kai"
    assert _react_chat(g.on_person(ev("gesture", "thumbs_up"), 40.0))  # not Kumi's 30 s
    assert _react_chat(g.on_person(ev("mood", "surprise"), 50.0))  # not Kumi's once a game


def test_walk_in_after_an_uncaught_name_asks_again_and_hi_comma_roberto_is_a_hello() -> None:
    """Lab 2026-12-12: 'Hey there, Roberto.' was taken as the name answer
    ('friend'), and the next walk-in said 'Welcome back, friend!'."""
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player={"name": "friend", "difficulty": "normal"})
    acts = g._hello(phrases.HELLO_POOL, 100.0)
    assert g._onboarding and g.player is None
    assert any(isinstance(a, actions.Say) and "name" in a.text.lower() for a in acts)
    again = g._onboard_reply("Hey there, Roberto.", 101.0)
    assert g._onboarding and not any(isinstance(a, actions.Chat) for a in again)
    g._previous = {"name": "friend"}
    out = g._welcome("friend", None, 102.0, caught=False)
    assert not any(isinstance(a, actions.Say) and "welcome back" in a.text.lower() for a in out)


def test_lab_1212_phrases_tantrum_rules_and_name_with_rules_question() -> None:
    assert phrases.VOICE_TANTRUM.search("show me a tantrum") and phrases.VOICE_TANTRUM.search("rage quits for real")
    assert phrases.VOICE_TEACH.search("how does tic-tac-toe work?")
    g = roberto_game.RobertoGame(quiet=True, personalize=True)
    g._onboarding = True
    acts = g._onboard_reply("My name is Kai. Can you explain me how tic-tac-toe works?", 100.0)
    said = " ".join(a.text for a in acts if isinstance(a, actions.Say))
    assert "Kai" in said and len([a for a in acts if isinstance(a, actions.Say)]) >= 2


def test_nice_to_meet_you_is_answered_in_kind_not_as_praise() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player={"name": "Kai", "difficulty": "easy"})
    said = [a.text for a in g.on_voice("Nice to meet you, Roberto.", 100.0) if isinstance(a, actions.Say) and a.who == "roberto"]
    assert said == ["Nice to meet you too, Kai!"]


def test_more_difficult_and_too_difficult_set_the_level() -> None:
    assert phrases.voice_difficulty("play more difficult") == "hard"  # lab 2026-12-12: the model promised it
    assert phrases.voice_difficulty("this is too difficult") == "easy"


def test_i_want_you_to_start_is_you_start() -> None:
    assert phrases.VOICE_YOU_START.search("i want you to start, roberto.")  # lab 2026-12-12: 'Fair enough!'


def test_what_does_the_board_look_like_is_answered_from_the_record() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.board = [roberto_game.ROBOT, phrases.EMPTY, phrases.EMPTY, phrases.EMPTY, roberto_game.HUMAN] + [phrases.EMPTY] * 4
    assert phrases.VOICE_BOARD_Q.search("what does the board look like right now?")
    assert g.board_answer() == "Your red cubes: centre. My black ones: top left."


def test_a_black_cube_gone_here_and_seen_there_reads_as_moved() -> None:
    """Lab 2026-12-12: 'I can't see my cube on the middle right and top right'
    (only the middle right was his; the top right was where it slid)."""
    from types import SimpleNamespace

    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    g.board = [phrases.EMPTY] * 5 + [roberto_game.ROBOT] + [phrases.EMPTY] * 3
    ev = SimpleNamespace(kind="STOLE_ROBOT_PIECE", cells=(5, 2), cell=5)
    g._missing = (("STOLE_ROBOT_PIECE", (5, 2)), 0.0)
    said = " ".join(a.text for a in g._anomaly(ev, 10.0) if isinstance(a, actions.Say))
    assert "moved to the top right" in said


def test_show_me_your_rage_quit_mid_game_is_a_demo_not_a_forfeit() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase = "human"
    acts = g.on_voice("Can you show me your rage quit?", 100.0)
    assert g.phase == "human" and g.winner is None  # it resigned the game
    assert any(isinstance(a, actions.Say) and a.text == phrases.RAGEQUIT_LINE for a in acts)
    assert all(isinstance(a, (actions.Say, actions.Log)) for a in acts)  # no arm on the person's turn
