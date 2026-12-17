"""mac/stt.py: whisper-server first, then mlx-whisper or faster-whisper in
process. The libraries are fakes in sys.modules: no real model is loaded."""

from __future__ import annotations

import sys
import types
from typing import Any

import pytest

from mac import stt


def _wav(seconds: float = 0.5) -> bytes:
    return stt.wav_from_pcm(b"\x10\x00" * int(stt.RATE * seconds))


def _server_down(monkeypatch: pytest.MonkeyPatch) -> None:
    def refused(*_a: Any, **_k: Any) -> tuple[str, float]:
        raise OSError("connection refused")

    monkeypatch.setattr(stt, "available", lambda *_a, **_k: False)
    monkeypatch.setattr(stt, "transcribe", refused)


def _fake_mlx(monkeypatch: pytest.MonkeyPatch, segments: list[dict]) -> list[tuple[Any, dict]]:
    calls: list[tuple[Any, dict]] = []
    m = types.ModuleType("mlx_whisper")

    def transcribe(audio: Any, **kw: Any) -> dict:
        calls.append((audio, kw))
        return {"text": "".join(s["text"] for s in segments), "segments": segments, "language": "en"}

    m.transcribe = transcribe  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", m)
    return calls


class _Seg:
    def __init__(self, text: str, avg_logprob: float, no_speech_prob: float = 0.05) -> None:
        self.text, self.avg_logprob, self.no_speech_prob = text, avg_logprob, no_speech_prob


def _fake_faster(monkeypatch: pytest.MonkeyPatch, segments: list[_Seg]) -> dict[str, Any]:
    seen: dict[str, Any] = {"loads": [], "calls": []}
    m = types.ModuleType("faster_whisper")

    class WhisperModel:
        def __init__(self, name: str, **kw: Any) -> None:
            seen["loads"].append((name, kw))

        def transcribe(self, audio: Any, **kw: Any) -> tuple[Any, Any]:
            seen["calls"].append((audio, kw))
            return iter(segments), types.SimpleNamespace(language="en")

    m.WhisperModel = WhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", m)
    return seen


@pytest.fixture(autouse=True)
def _no_real_libraries(monkeypatch: pytest.MonkeyPatch) -> None:
    """None in sys.modules: `import` raises ImportError, whatever is installed."""
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    for var in ("HRI_WHISPER_MODEL", "HRI_MLX_WHISPER_MODEL", "HRI_FASTER_WHISPER_MODEL"):
        monkeypatch.delenv(var, raising=False)
    monkeypatch.setattr(stt, "_FASTER", {})
    monkeypatch.setattr(stt, "_FAILED", {"until": float("-inf"), "why": ""})
    monkeypatch.setattr(stt, "_WORKER", stt._Worker())  # a slow job of another test never blocks this one


def test_the_engine_is_the_server_first_then_mlx_then_faster_whisper(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(stt, "available", lambda *_a, **_k: True)
    _fake_mlx(monkeypatch, [])
    assert stt.engine() == "whisper-server"
    monkeypatch.setattr(stt, "available", lambda *_a, **_k: False)
    assert stt.engine() == "mlx-whisper"
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    _fake_faster(monkeypatch, [])
    assert stt.engine() == "faster-whisper"
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    assert stt.engine() is None  # the page uses the browser's Web Speech API


def test_the_server_answers_when_it_is_up(monkeypatch: pytest.MonkeyPatch) -> None:
    calls = _fake_mlx(monkeypatch, [{"text": "x", "avg_logprob": -0.1, "no_speech_prob": 0.0}])
    monkeypatch.setattr(stt, "transcribe", lambda wav, url=stt.STT_URL: ("new game", -0.2))
    assert stt.transcribe_any(_wav()) == ("new game", -0.2, "whisper-server")
    assert calls == []  # no model loaded while the server answers


def test_mlx_whisper_transcribes_when_the_server_is_down(monkeypatch: pytest.MonkeyPatch) -> None:
    _server_down(monkeypatch)
    calls = _fake_mlx(monkeypatch, [{"text": " Top left.", "avg_logprob": -0.2, "no_speech_prob": 0.1}])
    assert stt.transcribe_any(_wav(0.5)) == ("Top left.", -0.2, "mlx-whisper")
    audio, kw = calls[0]
    assert str(audio.dtype) == "float32" and audio.shape == (8000,)  # 16 kHz mono, -1..1
    assert 0 < float(audio.max()) < 0.01
    assert kw["path_or_hf_repo"] == "mlx-community/whisper-small.en-mlx"
    assert kw["initial_prompt"] == stt.PROMPT and kw["temperature"] == 0.0 and kw["language"] == "en"
    assert kw["no_speech_threshold"] == stt.NO_SPEECH and kw["logprob_threshold"] == stt.MIN_LOGPROB


def test_each_engine_has_its_own_model_variable(monkeypatch: pytest.MonkeyPatch) -> None:
    _server_down(monkeypatch)
    calls = _fake_mlx(monkeypatch, [{"text": "centre", "avg_logprob": -0.1, "no_speech_prob": 0.0}])
    monkeypatch.setenv("HRI_WHISPER_MODEL", "ignored")
    monkeypatch.setenv("HRI_FASTER_WHISPER_MODEL", "base.en")  # not mlx's
    stt.transcribe_any(_wav())
    assert calls[0][1]["path_or_hf_repo"] == "mlx-community/whisper-small.en-mlx"
    monkeypatch.setenv("HRI_MLX_WHISPER_MODEL", "mlx-community/whisper-base.en-mlx")
    stt.transcribe_any(_wav())
    assert calls[1][1]["path_or_hf_repo"] == "mlx-community/whisper-base.en-mlx"
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    seen = _fake_faster(monkeypatch, [_Seg(" centre", -0.1)])
    stt.transcribe_any(_wav())
    assert seen["loads"][0][0] == "base.en"


def test_every_in_process_load_and_transcription_runs_on_one_worker_thread(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """MLX keeps a stream per thread: the model is loaded and used on one."""
    import threading

    _server_down(monkeypatch)
    names: list[str] = []
    m = types.ModuleType("faster_whisper")

    class WhisperModel:
        def __init__(self, name: str, **kw: Any) -> None:
            names.append(threading.current_thread().name)

        def transcribe(self, audio: Any, **kw: Any) -> tuple[Any, Any]:
            names.append(threading.current_thread().name)
            return iter([_Seg(" centre", -0.1)]), None

    m.WhisperModel = WhisperModel  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "faster_whisper", m)
    callers = [threading.Thread(target=stt.transcribe_any, args=(_wav(),)) for _ in range(3)]
    for t in callers:
        t.start()
    for t in callers:
        t.join(5)
    assert len(names) == 4 and set(names) == {"stt-in-process"}  # one load, three transcriptions


def test_a_slow_load_times_out_and_is_not_held_against_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    import time

    _server_down(monkeypatch)
    m = types.ModuleType("mlx_whisper")

    def slow(audio: Any, **kw: Any) -> dict:
        time.sleep(0.5)  # loading the model
        return {"text": "centre", "segments": []}

    m.transcribe = slow  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", m)
    t0 = time.monotonic()
    with pytest.raises(OSError, match="mlx-whisper: no answer in 0.1 s"):
        stt.transcribe_any(_wav(), timeout=0.1)
    assert time.monotonic() - t0 < 0.4
    assert stt.engine() == "mlx-whisper"  # it may still be loading: not a failure


def test_a_failed_engine_is_remembered_for_60_s(monkeypatch: pytest.MonkeyPatch) -> None:
    _server_down(monkeypatch)
    now = [1000.0]
    monkeypatch.setattr(stt, "_now", lambda: now[0])
    tries: list[int] = []
    m = types.ModuleType("mlx_whisper")

    def broken(audio: Any, **kw: Any) -> dict:
        tries.append(1)
        raise RuntimeError("repository not found")

    m.transcribe = broken  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", m)
    with pytest.raises(OSError, match="mlx-whisper: repository not found"):
        stt.transcribe_any(_wav())
    assert stt.engine() is None  # GET /voice: not local, the page uses Web Speech
    with pytest.raises(OSError, match="failed 0 s ago: mlx-whisper: repository not found"):
        stt.transcribe_any(_wav())
    assert len(tries) == 1  # not tried again while held
    now[0] += 61
    assert stt.engine() == "mlx-whisper"


def test_faster_whisper_without_mlx_loads_its_model_once(monkeypatch: pytest.MonkeyPatch) -> None:
    _server_down(monkeypatch)
    seen = _fake_faster(monkeypatch, [_Seg(" I want to play", -0.1), _Seg(" a new game.", -0.3)])
    text, lp, kind = stt.transcribe_any(_wav())
    stt.transcribe_any(_wav())
    assert (text, kind) == ("I want to play a new game.", "faster-whisper")
    assert lp == pytest.approx((-0.1 * 14 + -0.3 * 11) / 25)  # weighted by length, as the server
    assert seen["loads"] == [("small.en", {"device": "cpu", "compute_type": "int8"})]  # lazily, once
    kw = seen["calls"][0][1]
    assert kw["initial_prompt"] == stt.PROMPT and kw["language"] == "en"
    assert kw["no_speech_threshold"] == stt.NO_SPEECH and kw["log_prob_threshold"] == stt.MIN_LOGPROB


def test_the_gate_applies_to_the_in_process_engines(monkeypatch: pytest.MonkeyPatch) -> None:
    _server_down(monkeypatch)
    _fake_mlx(monkeypatch, [{"text": " top right", "avg_logprob": -1.3, "no_speech_prob": 0.2}])
    text, lp, _ = stt.transcribe_any(_wav())
    assert stt.judge(text, lp).startswith("unsure")
    _fake_mlx(monkeypatch, [{"text": " Thank you.", "avg_logprob": -0.2, "no_speech_prob": 0.1}])
    assert stt.judge(*stt.transcribe_any(_wav())[:2]) == "filtered"
    # whisper's own no-speech rule (whisper-server -nth 0.7): silent and unsure is dropped
    _fake_mlx(monkeypatch, [
        {"text": " bottom left", "avg_logprob": -0.2, "no_speech_prob": 0.1},
        {"text": " you", "avg_logprob": -1.2, "no_speech_prob": 0.9},
    ])  # fmt: skip
    text, lp, _ = stt.transcribe_any(_wav())
    assert (text, lp) == ("bottom left", -0.2) and stt.judge(text, lp) == ""


def test_no_engine_at_all_is_an_oserror(monkeypatch: pytest.MonkeyPatch) -> None:
    _server_down(monkeypatch)
    with pytest.raises(OSError, match="mlx_whisper"):
        stt.transcribe_any(_wav())


def test_a_broken_model_is_an_oserror_naming_the_engine(monkeypatch: pytest.MonkeyPatch) -> None:
    _server_down(monkeypatch)
    m = types.ModuleType("mlx_whisper")

    def broken(*_a: Any, **_k: Any) -> dict:
        raise RuntimeError("repository not found")

    m.transcribe = broken  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "mlx_whisper", m)
    with pytest.raises(OSError, match="mlx-whisper: repository not found"):
        stt.transcribe_any(_wav())


def test_a_wav_at_another_rate_is_resampled_to_16k() -> None:
    audio = stt.samples(stt.wav_from_pcm(b"\x00\x40" * 4800, rate=48000))
    assert audio.shape == (1600,) and float(audio[0]) == pytest.approx(0.5)


def _raw_wav(rate: int = 16000, channels: int = 1, width: int = 2, nbytes: int = 4000) -> bytes:
    import io
    import wave

    b = io.BytesIO()
    with wave.open(b, "wb") as f:
        f.setnchannels(channels)
        f.setsampwidth(width)
        f.setframerate(rate)
        f.writeframes(b"\x01" * nbytes)
    return b.getvalue()


@pytest.mark.parametrize(
    ("kw", "why"),
    [
        ({"width": 1, "nbytes": 4001}, "16-bit"),  # 8-bit
        ({"width": 3, "nbytes": 3000}, "16-bit"),  # 24-bit
        ({"rate": 1}, "8000-48000 Hz"),
        ({"rate": 96000}, "8000-48000 Hz"),
        ({"channels": 3, "nbytes": 6000}, "1 or 2 channels"),
    ],
)
def test_an_unsupported_wav_is_refused_by_name(kw: dict, why: str) -> None:
    with pytest.raises(stt.UnsupportedWavError, match=why):
        stt.samples(_raw_wav(**kw))
    with pytest.raises(stt.UnsupportedWavError):
        stt.as_16k(_raw_wav(**kw))


def test_stereo_is_mixed_down_even_with_a_torn_last_frame() -> None:
    assert stt.samples(_raw_wav(channels=2, nbytes=4000)).shape == (1000,)
    assert stt.samples(_raw_wav(channels=2, nbytes=4002)).shape == (1000,)


def test_a_broken_wav_is_unreadable() -> None:
    with pytest.raises(stt.UnreadableWavError):
        stt.samples(b"RIFF\x00\x00\x00\x00WAVEjunk")


def test_the_resampled_length_is_capped() -> None:
    audio = stt.samples(_raw_wav(rate=8000, nbytes=2 * 8000 * 90))  # 90 s at 8 kHz
    assert audio.shape == (stt.MAX_SAMPLES,) and stt.MAX_SAMPLES == 60 * 16000


def test_as_16k_passes_the_pages_wav_and_converts_others() -> None:
    import io
    import wave

    page = stt.wav_from_pcm(b"\x10\x00" * 1600)
    assert stt.as_16k(page) is page  # 16 kHz mono 16-bit: untouched
    with wave.open(io.BytesIO(stt.as_16k(_raw_wav(rate=24000, nbytes=4800)))) as f:
        assert (f.getframerate(), f.getnchannels(), f.getsampwidth(), f.getnframes()) == (16000, 1, 2, 1600)


def test_subtitle_credits_and_filler_sounds_are_junk() -> None:
    """Lab 2026-12-11: "Subs by www.zeoranger.co.uk" and "Oh, oh, oh." were answered."""
    assert stt.junk("Subs by www.zeoranger.co.uk") == "filtered"
    assert stt.junk("Subtitles by the Amara.org community") == "filtered"
    assert stt.junk("Oh, oh, oh.") == "filler"
    assert stt.judge("Oh, oh, oh.", 0.0) == "filler"
    for real in ("Yes.", "my name is Kai", "hard mode, Kai", "oh, I see", "stop", "top left"):
        assert stt.junk(real) == "", real
