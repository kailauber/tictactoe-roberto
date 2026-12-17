"""infra/game/roberto_runner.py and mac/llm.py: a chat turn's timing is logged
([turn timing] stt / llm / tts), open chat stops at its first full sentence,
no nudge on the heels of a reply (2026-12-05)."""

from __future__ import annotations

import io
import json

import pytest
from game import actions, phrases, roberto_game, voices
from game import arm as arm_bridge
from game import runner as web_runner
from runner_fakes import FakeHub, _step_until

from mac import llm as L  # noqa: N812


def _runner(chat):
    t = [100.0]
    logs: list[str] = []
    hub = FakeHub([])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True), hub, arm_bridge.SimArm(0.0, log=lambda s: None), world=web_runner.SimWorld(),
        clock=lambda: t[0], log=logs.append, chat=chat,
    )  # fmt: skip
    run.run_actions(run.game.new_game(t[0]))
    return run, hub, t, logs


def _ask(run, hub, t, cmd: dict) -> None:
    t[0] += 5.0
    hub.cmds.append(cmd)
    run.step()
    _step_until(run, t, lambda: run._chat_pending is None)


def test_a_voice_turn_logs_stt_llm_and_tts() -> None:
    run, hub, t, logs = _runner(lambda text, system: "I'm great, thanks for asking!")
    _ask(run, hub, t, {"cmd": "voice", "text": "how are you?", "stt_ms": 310})
    line = [x for x in logs if x.startswith("[turn timing]")]
    assert len(line) == 1 and line[0].startswith("[turn timing] stt=310ms llm=") and line[0].endswith("tts=-")
    run.tts_timed = True  # with Kokoro: logged when the audio starts
    _ask(run, hub, t, {"cmd": "voice", "text": "what's your favourite colour?"})
    assert len([x for x in logs if x.startswith("[turn timing]")]) == 1
    run.turn_heard("I'm great, thanks for asking!", 287.0)
    assert [x for x in logs if x.startswith("[turn timing]")][-1].startswith("[turn timing] stt=? llm=")
    assert logs[-1].endswith("tts=287ms")


def test_a_line_answered_by_a_rule_leaves_no_timing_for_the_next_chat() -> None:
    run, hub, t, logs = _runner(lambda text, system: "Blue, like the sky!")
    _ask(run, hub, t, {"cmd": "voice", "text": "let's go", "stt_ms": 999})  # a rule answers
    _ask(run, hub, t, {"cmd": "say", "text": "what's your favourite colour?"})  # typed: no stt
    assert not [x for x in logs if x.startswith("[turn timing]")]  # never the stale 999 ms


def test_kokoro_reports_when_a_line_is_heard() -> None:
    heard: list[tuple[str, float]] = []

    class Voice:
        defers_text = True

        def __init__(self) -> None:
            self.on_heard = lambda text, ms: heard.append((text, ms))

        def speak(self, text: str, on_start=None) -> None:
            on_start()

    hub = FakeHub([])
    voices.speak_on_mac(hub, Voice())
    hub.say("Your turn!")
    assert heard and heard[0][0] == "Your turn!" and heard[0][1] >= 0


class _Stream(io.BytesIO):
    def __enter__(self):
        return self

    def __exit__(self, *a: object) -> None:
        self.closed_early = True


def _llm(monkeypatch: pytest.MonkeyPatch, tokens: list[str]) -> tuple[L.Llm, list[dict]]:
    monkeypatch.setattr(L.Llm, "_warm", lambda self: None)
    sent: list[dict] = []
    lines = b"".join(json.dumps({"message": {"content": tok}, "done": False}).encode() + b"\n" for tok in tokens)
    lines += json.dumps({"message": {"content": ""}, "done": True}).encode() + b"\n"

    def post(self, payload: dict, timeout: float = 30.0):
        sent.append(payload)
        return _Stream(lines)

    monkeypatch.setattr(L.Llm, "_post", post)
    return L.Llm(model="qwen2.5:7b"), sent


def test_open_chat_stops_at_the_first_sentence_past_enough(monkeypatch: pytest.MonkeyPatch) -> None:
    llm, sent = _llm(monkeypatch, ["I enjoy it!", " It's a fun way to spend", " an afternoon.", " Also, more."])
    assert llm.quick("do you like it?", "sys", enough=phrases.CHAT_ENOUGH) == "I enjoy it! It's a fun way to spend an afternoon."
    assert sent[0]["stream"] is True and sent[0]["keep_alive"] == "60m"
    llm3, _ = _llm(monkeypatch, ['He said "that was fun!"', " And then more words follow."])
    assert llm3.quick("q", "sys", enough=10) == 'He said "that was fun!"'  # a closing quote ends it too
    llm2, _ = _llm(monkeypatch, ["Sure", " thing"])
    assert llm2.quick("ok?", "sys", enough=40) == "Sure thing"  # no sentence end: all of it


def test_no_nudge_while_a_chat_answer_is_pending() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged = True
    g.new_game(0.0)
    g.tick(0.2)
    g.chat_busy = True
    assert not [a for a in g.tick(0.2 + g.nudge_after_s + 5) if isinstance(a, actions.Say)]
    g.chat_busy = False
    assert [a for a in g.tick(0.2 + g.nudge_after_s + 5.1) if isinstance(a, actions.Say)]
