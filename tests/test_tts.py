"""mac/tts.py: Kokoro's adapter, the sentence chunks, the loudness envelope and
the WAV. kokoro_onnx is a fake in sys.modules: no model is loaded."""

from __future__ import annotations

import sys
import types
import wave
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from mac import tts as KT  # noqa: N812


def fake_kokoro(monkeypatch: pytest.MonkeyPatch, voices: tuple[str, ...] = ("am_michael", "af_heart"),
                fail: Exception | None = None) -> list[tuple]:  # fmt: skip
    """kokoro_onnx with a Kokoro that returns 0.1 s of a tone per call."""
    calls: list[tuple] = []
    m = types.ModuleType("kokoro_onnx")

    class Kokoro:
        def __init__(self, model_path: str, voices_path: str) -> None:
            calls.append(("init", model_path, voices_path))

        def get_voices(self) -> list[str]:
            return sorted(voices)

        def create(self, text: str, voice: str, speed: float = 1.0, lang: str = "en-us") -> tuple[Any, int]:
            calls.append(("create", text, voice, speed, lang))
            if fail is not None:
                raise fail
            return 0.3 * np.sin(np.arange(2400, dtype=np.float64) / 5.0), 24000

    m.Kokoro = Kokoro  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "kokoro_onnx", m)
    return calls


def model_files(d: Path) -> Path:
    d.mkdir(parents=True, exist_ok=True)
    (d / KT.MODEL_FILE).write_bytes(b"onnx")
    (d / KT.VOICES_FILE).write_bytes(b"voices")
    return d


def test_the_model_files_and_their_dir(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    assert (KT.MODEL_FILE, KT.VOICES_FILE) == ("kokoro-v1.0.onnx", "voices-v1.0.bin")
    monkeypatch.delenv("HRI_KOKORO_DIR", raising=False)
    assert KT.kokoro_dir() == Path.home() / ".hri" / "kokoro"
    assert KT.shown(KT.kokoro_dir()) == "~/.hri/kokoro"
    monkeypatch.setenv("HRI_KOKORO_DIR", str(tmp_path))
    assert KT.kokoro_dir() == tmp_path and KT.shown(tmp_path) == str(tmp_path)


def test_why_kokoro_cannot_run(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    assert KT.missing(tmp_path) == "kokoro_onnx not installed"
    fake_kokoro(monkeypatch)
    assert KT.missing(tmp_path) == f"kokoro-v1.0.onnx, voices-v1.0.bin missing in {tmp_path}"
    (tmp_path / KT.MODEL_FILE).write_bytes(b"x")
    assert KT.missing(tmp_path) == f"voices-v1.0.bin missing in {tmp_path}"
    model_files(tmp_path)
    assert KT.missing(tmp_path) == ""


def test_the_adapter_calls_kokoro_onnx_as_documented(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = fake_kokoro(monkeypatch)
    synth = KT.kokoro_engine(model_files(tmp_path), "am_michael")
    samples, rate = synth("Your turn!")
    assert calls == [
        ("init", str(tmp_path / KT.MODEL_FILE), str(tmp_path / KT.VOICES_FILE)),
        ("create", "Your turn!", "am_michael", 1.0, "en-us"),
    ]
    assert rate == 24000 and samples.dtype == np.float32 and samples.shape == (2400,)


def test_an_unknown_voice_is_refused_by_name(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    fake_kokoro(monkeypatch)
    with pytest.raises(ValueError, match="am_nobody is not in voices-v1.0.bin"):
        KT.kokoro_engine(model_files(tmp_path), "am_nobody")


LONG_A = "Hmm, you blocked my line on the left, and that was a properly clever move."
LONG_B = "Let me think about this one for a moment, because I really did not see it coming at all."


@pytest.mark.parametrize(
    ("line", "want"),
    [
        ("Your turn!", ["Your turn!"]),
        ("Great! Let's make it happen!", ["Great! Let's make it happen!"]),  # one call: one prosody
        ("Hey friend! Round two?", ["Hey friend! Round two?"]),
        ("Hmm, you blocked my line on the left. Clever human! Let me think about this one.",
         ["Hmm, you blocked my line on the left. Clever human! Let me think about this one."]),
        (f"{LONG_A} {LONG_B}", [LONG_A, LONG_B]),  # over 150: cut at the sentence end
        (f"Great! {LONG_A} {LONG_B}", [f"Great! {LONG_A}", LONG_B]),  # no orphan "Great!"
        (f"{LONG_A} {LONG_B} Wow!", [LONG_A, f"{LONG_B} Wow!"]),
        ("", []),
    ],
)  # fmt: skip
def test_a_line_is_one_call_up_to_150_chars_and_never_leaves_a_fragment(line: str, want: list[str]) -> None:
    assert KT.chunks(line) == want
    assert len(want) < 2 or all(len(c) >= KT.MIN_CHUNK for c in KT.chunks(line))


def test_edge_silence_is_trimmed_to_a_short_pad() -> None:
    rate = 24000
    voice = 0.5 * np.sin(np.linspace(0, 200, rate // 2)).astype(np.float32)
    x = np.concatenate([np.zeros(rate // 4, np.float32), 0.001 * np.ones(100, np.float32), voice,
                        np.zeros(rate // 3, np.float32)])  # fmt: skip
    y = KT.trim_silence(x, rate)
    pad = int(rate * KT.EDGE_PAD_S)
    assert len(voice) <= len(y) <= len(voice) + 2 * pad + 2
    assert np.allclose(KT.trim_silence(np.zeros(500, np.float32), rate), 0) and len(KT.trim_silence(np.zeros(500), rate)) == 500


def test_the_envelope_follows_the_loudness_per_50_ms() -> None:
    rate = 24000
    loud = 0.5 * np.sin(np.arange(rate // 10) / 3.0)  # 0.1 s loud
    quiet = np.zeros(rate // 5)  # 0.2 s silence
    env = KT.envelope(np.concatenate([loud, quiet]).astype(np.float32), rate)
    assert len(env) == 6  # one value per 50 ms frame
    assert all(0.0 <= v <= 1.0 for v in env)
    assert env[1] == pytest.approx(1.0, abs=0.1)  # the loudest frame
    assert env[1] > env[2] > env[3] > env[4] > env[5]  # eased down, not cut
    assert env[5] < 0.1
    assert KT.envelope(np.zeros(rate, np.float32), rate) == [0.0] * 20  # silence stays flat
    assert KT.envelope(np.zeros(0, np.float32), rate) == []


def test_the_wav_is_16_bit_mono_at_kokoros_rate(tmp_path: Path) -> None:
    path = tmp_path / "a.wav"
    KT.write_wav(path, np.array([0.0, 0.5, -0.5, 2.0], np.float32), 24000)
    with wave.open(str(path)) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate(), f.getnframes()) == (1, 2, 24000, 4)
        pcm = np.frombuffer(f.readframes(4), np.int16)
    assert pcm.tolist() == [0, 16383, -16383, 32767]  # clipped, not wrapped


def test_afplay_plays_the_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    got: list[list[str]] = []
    monkeypatch.setattr(KT.subprocess, "Popen", lambda cmd: got.append(cmd) or "proc")
    assert KT.afplay(tmp_path / "a.wav") == "proc"
    assert got == [["/usr/bin/afplay", str(tmp_path / "a.wav")]]


def fake_session_api(monkeypatch: pytest.MonkeyPatch) -> dict:
    """kokoro-onnx with Kokoro.from_session and a fake onnxruntime."""
    seen: dict = {}
    ort = types.ModuleType("onnxruntime")

    class SessionOptions:
        intra_op_num_threads = 0
        inter_op_num_threads = 0

        def add_session_config_entry(self, key: str, value: str) -> None:
            seen.setdefault("config", {})[key] = value

    class InferenceSession:
        def __init__(self, path: str, sess_options: Any = None, providers: Any = None) -> None:
            seen["session"] = (path, sess_options.intra_op_num_threads, sess_options.inter_op_num_threads, providers)

    ort.SessionOptions, ort.InferenceSession = SessionOptions, InferenceSession  # type: ignore[attr-defined]
    m = types.ModuleType("kokoro_onnx")

    class Kokoro:
        def __init__(self, *_a: Any) -> None:
            seen["plain"] = True

        @classmethod
        def from_session(cls, session: Any, voices_path: str) -> Kokoro:
            seen["from_session"] = (type(session).__name__, voices_path)
            return cls.__new__(cls)

        def get_voices(self) -> list[str]:
            return ["am_michael"]

        def create(self, text: str, **_k: Any) -> tuple[Any, int]:
            return np.zeros(240, np.float32), 24000

    m.Kokoro = Kokoro  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "onnxruntime", ort)
    monkeypatch.setitem(sys.modules, "kokoro_onnx", m)
    return seen


def test_kokoro_runs_on_four_threads_by_default_and_the_environment_can_change_it(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    seen = fake_session_api(monkeypatch)
    monkeypatch.delenv("HRI_KOKORO_THREADS", raising=False)
    synth = KT.kokoro_engine(model_files(tmp_path), "am_michael")
    assert seen["session"] == (str(tmp_path / KT.MODEL_FILE), 4, 1, ["CPUExecutionProvider"])
    assert seen["from_session"] == ("InferenceSession", str(tmp_path / KT.VOICES_FILE)) and "plain" not in seen
    assert synth.threads == 4 and synth("Hi.")[1] == 24000
    assert seen["config"] == {"session.intra_op.allow_spinning": "0"}  # idle pool threads sleep
    monkeypatch.setenv("HRI_KOKORO_THREADS", "3")
    assert KT.kokoro_engine(tmp_path, "am_michael").threads == 3
    assert seen["session"][1] == 3


def test_an_older_kokoro_onnx_without_from_session_uses_its_own_session(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    calls = fake_kokoro(monkeypatch)
    synth = KT.kokoro_engine(model_files(tmp_path), "am_michael")
    assert calls[0][0] == "init" and synth.threads is None


def test_the_int8_model_is_preferred_and_the_environment_can_pick(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HRI_KOKORO_MODEL", raising=False)
    model_files(tmp_path)
    assert KT.model_file(tmp_path) == KT.MODEL_FILE
    (tmp_path / KT.INT8_FILE).write_bytes(b"onnx")
    assert KT.model_file(tmp_path) == KT.INT8_FILE
    calls = fake_kokoro(monkeypatch)
    assert KT.kokoro_engine(tmp_path, "am_michael").model == KT.INT8_FILE
    assert calls[0][1] == str(tmp_path / KT.INT8_FILE)
    monkeypatch.setenv("HRI_KOKORO_MODEL", KT.MODEL_FILE)
    assert KT.model_file(tmp_path) == KT.MODEL_FILE
    monkeypatch.setenv("HRI_KOKORO_MODEL", "nope.onnx")
    assert KT.missing(tmp_path) == f"nope.onnx missing in {tmp_path}"


class _PhonemeKokoro:
    """espeak-ng's phonemes for Roberto, as kokoro-onnx 0.6 gives them."""

    def __init__(self) -> None:
        self.calls: list[tuple] = []
        outer = self

        class Tok:
            def phonemize(self, text: str, lang: str = "en-us") -> str:
                return text.lower().replace("roberto", "ɹˈɑːbɚtˌoʊ").replace("hi", "hˈaɪ")

        self.tokenizer = Tok()
        self.outer = outer

    def create(self, text: str, voice: str, speed: float = 1.0, lang: str = "en-us", is_phonemes: bool = False) -> tuple[Any, int]:
        self.calls.append((text, speed, is_phonemes))
        return np.zeros(240, np.float32), 24000


def test_roberto_is_spoken_with_the_second_syllable_stressed() -> None:
    k = _PhonemeKokoro()
    synth = KT.KokoroSynth(k, "am_michael", 1.0, "en-us", None)
    synth("Hi, I'm Roberto. Roberto's turn!")
    ph, speed, is_ph = k.calls[-1]
    assert is_ph and speed == 1.0
    assert ph.count(KT.LEXICON["Roberto"]) == 2 and "ɹˈɑːbɚtˌoʊ" not in ph
    synth("Your turn!", 0.95)  # no lexicon word: plain text, own speed
    assert k.calls[-1] == ("Your turn!", 0.95, False)
    assert KT.LEXICON["Roberto"] == "ɹoʊbˈɛɹtoʊ"


def test_without_a_tokenizer_the_text_goes_in_unchanged(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    calls = fake_kokoro(monkeypatch)
    synth = KT.kokoro_engine(model_files(tmp_path), "am_michael")
    synth("I'm Roberto.")
    assert calls[-1] == ("create", "I'm Roberto.", "am_michael", 1.0, "en-us")


def test_the_real_espeak_spells_roberto_the_same_inside_a_sentence() -> None:
    tok = pytest.importorskip("kokoro_onnx.tokenizer").Tokenizer()

    class K:
        tokenizer = tok

        def create(self, text: str, **k: Any) -> tuple[Any, int]:
            return np.zeros(24, np.float32), 24000

    synth = KT.KokoroSynth(K(), "am_michael", 1.0, "en-us", None)
    for line in ("I'm Roberto, let's play.", "Hey there! I'm Roberto.", "Roberto's turn!", "ROBERTO wins."):
        ph = synth.phonemes(line)
        assert ph is not None and KT.LEXICON["Roberto"] in ph, (line, ph)


# ------------------------------------------------------------ SpeechCache


def test_the_cache_key_holds_the_text_voice_speed_and_model() -> None:
    c = KT.SpeechCache(None, "kokoro-v1.0.int8.onnx:88")
    k = c.key("Watch this!", "am_michael", 1.0)
    assert k == c.key("Watch this!", "am_michael", 1.0)
    assert k != c.key("Watch this.", "am_michael", 1.0)
    assert k != c.key("Watch this!", "af_heart", 1.0)
    assert k != c.key("Watch this!", "am_michael", 0.95)
    assert k != KT.SpeechCache(None, "kokoro-v1.0.onnx:300").key("Watch this!", "am_michael", 1.0)


def test_the_cache_keeps_lines_on_disk_and_a_broken_file_is_a_miss(tmp_path: Path) -> None:
    c = KT.SpeechCache(tmp_path / "cache", "m")
    assert c.get("Your turn!", "am_michael", 1.0) is None
    c.put("Your turn!", "am_michael", 1.0, np.array([0.1, -0.2], np.float32), 24000)
    fresh = KT.SpeechCache(tmp_path / "cache", "m")  # the next run
    samples, rate = fresh.get("Your turn!", "am_michael", 1.0)
    assert rate == 24000 and samples.dtype == np.float32 and np.allclose(samples, [0.1, -0.2], atol=1e-4)
    assert fresh.get("Your turn!", "am_michael", 1.04) is None
    assert not list((tmp_path / "cache").glob("*.tmp"))
    (f,) = (tmp_path / "cache").glob("*.npz")
    f.write_bytes(b"not a zip")
    assert KT.SpeechCache(tmp_path / "cache", "m").get("Your turn!", "am_michael", 1.0) is None
    assert not f.exists()


def test_the_cache_dir_sits_beside_the_model_folder(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.delenv("HRI_KOKORO_CACHE", raising=False)
    assert KT.cache_dir(tmp_path / "kokoro") == tmp_path / "kokoro_cache"
    monkeypatch.setenv("HRI_KOKORO_CACHE", str(tmp_path / "elsewhere"))
    assert KT.cache_dir(tmp_path / "kokoro") == tmp_path / "elsewhere"
