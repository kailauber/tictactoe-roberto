"""KokoroVoice's cache of canned lines (lab 2026-12-11: lines started 1.7-5 s
late). Fakes only: the synthesiser is mocked, the real model never loads."""

from __future__ import annotations

import threading
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from game import phrases, voices
from runner_fakes import _choose, _kokoro, _Log, _runner

from mac import tts as KT  # noqa: N812


class Synth:
    """A mocked Kokoro: records each call and its thread."""

    voice, speed = "am_michael", 1.0

    def __init__(self, gate: threading.Event | None = None) -> None:
        self.calls: list[tuple[str, float]] = []
        self.threads: list[threading.Thread] = []
        self.gate = gate

    def __call__(self, text: str, factor: float = 1.0) -> tuple[Any, int]:
        if self.gate is not None:
            assert self.gate.wait(2.0)
        self.calls.append((text, factor))
        self.threads.append(threading.current_thread())
        return 0.4 * np.ones(1200, np.float32), 24000


def _voice(log: _Log, synth: Synth, cache: Any, **kw: Any) -> Any:
    plays: list[str] = []
    voice = _kokoro(log, synth=synth, cache=cache, play=lambda path: plays.append(str(path)) or _Played(), **kw)
    return voice, plays


class _Played:
    def poll(self) -> int:
        return 0

    def terminate(self) -> None: ...


def _wait(cond: Any, timeout: float = 2.0) -> bool:
    import time

    end = time.monotonic() + timeout
    while time.monotonic() < end:
        if cond():
            return True
        time.sleep(0.01)
    return False


def test_a_cached_line_starts_without_a_synthesis_and_keeps_speaking_around_it() -> None:
    log, synth = _Log(), Synth()
    cache = KT.SpeechCache(None, "m")
    cache.put("Watch this!", "am_michael", 1.0, 0.4 * np.ones(1200, np.float32), 24000)
    voice, plays = _voice(log, synth, cache)
    started: list[bool] = []
    voice.speak("Watch this!", on_start=lambda: started.append(True))
    assert voice.wait_idle()
    assert synth.calls == [] and len(plays) == 1 and started == [True]
    speaking = [e[1] for e in log.events if e[0] == "speaking"]
    assert speaking[-2:] == [True, False]  # True before the sample, False after
    voice.close()


def test_a_miss_synthesises_and_keeps_only_a_canned_line() -> None:
    log, synth = _Log(), Synth()
    cache = KT.SpeechCache(None, "m")
    cache.want("Your turn!")
    voice, plays = _voice(log, synth, cache)
    voice.speak("Your turn!")
    voice.speak("Nice weather in Lucerne today.")  # a chat reply: never stored
    assert voice.wait_idle()
    assert [t for t, _ in synth.calls] == ["Your turn!", "Nice weather in Lucerne today."] and len(plays) == 2
    assert cache.get("Your turn!", "am_michael", 1.0) is not None
    assert cache.get("Nice weather in Lucerne today.", "am_michael", 1.0) is None
    voice.speak("Your turn!")  # the second time: from the cache
    assert voice.wait_idle()
    assert len(synth.calls) == 2 and len(plays) == 3
    voice.close()


def test_the_cache_holds_a_line_per_speed() -> None:
    log, synth = _Log(), Synth()
    cache = KT.SpeechCache(None, "m")
    cache.put("Watch this!", "am_michael", 1.0, np.ones(1200, np.float32), 24000)
    voice, _ = _voice(log, synth, cache)
    voice.speed_of = lambda: 0.95  # a calm player
    voice.speak("Watch this!")
    assert voice.wait_idle()
    assert synth.calls == [("Watch this!", 0.95)]
    voice.close()


def test_without_a_cache_every_line_synthesises_as_before() -> None:
    log, synth = _Log(), Synth()
    voice, _ = _voice(log, synth, None)
    assert voice.warm(["Watch this!"]) == 0
    voice.speak("Watch this!")
    voice.speak("Watch this!")
    assert voice.wait_idle()
    assert [t for t, _ in synth.calls] == ["Watch this!", "Watch this!"]
    voice.close()


def test_warm_up_returns_at_once_and_synthesises_on_the_voice_thread() -> None:
    log, gate = _Log(), threading.Event()
    synth = Synth(gate)
    cache = KT.SpeechCache(None, "m")
    voice, plays = _voice(log, synth, cache)
    assert voice.warm(["Watch this!", "Your turn!"], [1.0, 0.95]) == 4  # the synth is still blocked
    gate.set()
    assert _wait(lambda: len(synth.calls) == 4)
    assert synth.calls == [("Watch this!", 1.0), ("Your turn!", 1.0), ("Watch this!", 0.95), ("Your turn!", 0.95)]
    assert threading.current_thread() not in synth.threads
    assert voice.warm(["Watch this!"]) == 0  # queued once
    voice.speak("Your turn!", on_start=lambda: None)
    assert voice.wait_idle()
    assert len(synth.calls) == 4 and len(plays) == 1  # warmed: no synthesis
    voice.close()


def test_a_live_line_goes_before_the_rest_of_the_warm_up() -> None:
    log, gate = _Log(), threading.Event()
    synth = Synth(gate)
    voice, _ = _voice(log, synth, KT.SpeechCache(None, "m"))
    voice.warm([f"Line number {i}." for i in range(20)])
    voice.speak("Stop! Hands off the board, please.")
    gate.set()
    assert voice.wait_idle()
    said = [t for t, _ in synth.calls]
    assert said.index("Stop! Hands off the board, please.") <= 1  # at most one warm chunk before it
    voice.close()


def test_a_disk_cache_survives_a_restart(tmp_path: Path) -> None:
    log, synth = _Log(), Synth()
    voice, _ = _voice(log, synth, KT.SpeechCache(tmp_path, "m"))
    voice.warm(["Here goes nothing!"])
    assert _wait(lambda: len(list(tmp_path.glob("*.npz"))) == 1)
    voice.close()
    synth2 = Synth()
    again, plays = _voice(_Log(), synth2, KT.SpeechCache(tmp_path, "m"))
    again.speak("Here goes nothing!")
    assert again.wait_idle()
    assert synth2.calls == [] and len(plays) == 1
    again.close()


def test_speech_out_gives_kokoro_a_disk_cache_beside_its_models(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HRI_KOKORO_CACHE", raising=False)
    monkeypatch.setattr(KT, "engine_version", lambda: "0.6.1")
    voice, _, _ = _choose(monkeypatch, tmp_path)
    assert voice.cache.root == tmp_path / "kokoro_cache"
    assert voice.cache.model == "kokoro-v1.0.onnx:1:kokoro-onnx 0.6.1"  # a kokoro-onnx upgrade: a new cache
    voice.close()


def test_the_engine_version_is_empty_when_unknown(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib.metadata

    def gone(name: str) -> str:
        raise importlib.metadata.PackageNotFoundError(name)

    monkeypatch.setattr(importlib.metadata, "version", gone)
    assert KT.engine_version() == ""


def test_named_lines_stay_in_memory_never_on_disk(tmp_path: Path) -> None:
    log, synth = _Log(), Synth()
    cache = KT.SpeechCache(tmp_path, "m")
    voice, plays = _voice(log, synth, cache)
    voice.warm(["Bye, Anna! Thanks for playing."], disk=False)
    voice.warm(["Your turn!"])
    assert _wait(lambda: len(synth.calls) == 2)
    assert _wait(lambda: len(list(tmp_path.glob("*.npz"))) == 1)  # only the name-free line
    voice.speak("Bye, Anna! Thanks for playing.")
    assert voice.wait_idle()
    assert len(synth.calls) == 2 and len(plays) == 1  # from memory
    voice.close()


def test_warm_up_waits_while_the_arm_moves() -> None:
    import time

    log, synth = _Log(), Synth()
    voice, _ = _voice(log, synth, KT.SpeechCache(None, "m"))
    moving = [True]
    voice.warm_paused = lambda: moving[0]
    voice.warm(["Watch this!", "Your turn!"])
    time.sleep(0.4)  # several warm polls
    assert synth.calls == []
    voice.speak("Stop! Hands off the board, please.")  # a live line still speaks
    assert voice.wait_idle() and [t for t, _ in synth.calls] == ["Stop! Hands off the board, please."]
    moving[0] = False
    assert _wait(lambda: len(synth.calls) == 3)  # resumed after the move
    voice.close()


def test_the_canned_lines_are_the_fixed_ones_name_free_and_then_named() -> None:
    free = voices.canned_lines()
    assert free[:4] == list(phrases.ANNOUNCE_POOL["fun"])  # said as the arm starts: first
    assert "Your turn!" in free and "Bye! Thanks for playing." in free
    assert phrases.HALTED_LINE in free and phrases.CHAT_FALLBACK in free
    assert not any("{" in s for s in free)  # {cell}, {k}, {name} lines are not guessed
    named = voices.canned_lines(", Anna", "Anna")
    assert "Bye, Anna! Thanks for playing." in named and "Hey Anna! Ready for another round?" in named
    assert "Watch this!" not in named  # no name in it: warmed already


def test_the_runner_warms_name_free_lines_to_disk_and_named_ones_to_memory() -> None:
    run, _ = _runner([])
    got: list[tuple[list[str], bool]] = []
    run.warm_lines = lambda lines, disk: got.append((lines, disk))
    run.warm_voice()  # start-up
    assert len(got) == 1 and got[0][1] is True and "Watch this!" in got[0][0]
    run.run_actions([])
    assert len(got) == 1  # nothing new
    run.game.use_player({"name": "Anna", "difficulty": "normal"})
    run.run_actions([])
    run.run_actions([])
    assert len(got) == 2 and got[1][1] is False and "Bye, Anna! Thanks for playing." in got[1][0]
    run.game.style = "calm"  # a new speed: both again, at its speed
    run.run_actions([])
    assert [d for _, d in got[2:]] == [True, False]
