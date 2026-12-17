"""Speech to text with the local whisper.cpp server, no audio deps.

`infra/web/server.py` (`POST /voice`, the page's local speech) sends its
audio here. whisper-server is started by `scripts/lab_start.py`
(127.0.0.1:8178); nothing leaves the Mac. When it is not running, `/voice`
transcribes in process with mlx-whisper (Apple silicon) or faster-whisper,
whichever imports (`transcribe_any`), with the same gate, on one worker
thread that loads the model on first use and serves every request (MLX keeps
a stream per thread). An engine that failed is not offered for FAIL_HOLD_S.
"""

from __future__ import annotations

import importlib
import io
import json
import os
import queue
import re
import threading
import time
import urllib.request
import wave
from concurrent.futures import Future
from pathlib import Path
from typing import Any

from core.speech_filter import FILLER as FILLER
from core.speech_filter import JUNK as JUNK
from core.speech_filter import JUNK_RE as JUNK_RE
from core.speech_filter import _words, junk

STT_URL = "http://127.0.0.1:8178/inference"
# whisper-server as scripts/lab_start.py starts it.
SERVER_BIN = "/opt/homebrew/bin/whisper-server"
SERVER_HOST, SERVER_PORT = "127.0.0.1", 8178
SERVER_FLAGS = ("-nt", "-sns", "-nth", "0.7")


def server_model() -> Path:
    """The ggml model lab_start.py gives whisper-server: HRI_WHISPER, else
    ggml-small.en.bin in HRI_MODELS (~/Development/hslu/hri/local/models)."""
    if env := os.environ.get("HRI_WHISPER"):
        return Path(env).expanduser()
    models = os.environ.get("HRI_MODELS") or str(Path.home() / "Development/hslu/hri/local/models")
    return Path(models).expanduser() / "ggml-small.en.bin"


def server_command(model: Path, binary: str | Path = SERVER_BIN) -> list[str]:
    return [str(binary), "-m", str(model), "--host", SERVER_HOST, "--port", str(SERVER_PORT), *SERVER_FLAGS]

RATE = 16000
# No cell list in the prompt: on noise (the arm, the room) whisper says its
# prompt back verbatim, and "Top left, top middle, top right." was heard as
# the person (lab 2026-12-09, four times). Cell names are plain English.
# Nobody says it verbatim (a whole-prompt echo is dropped: prompt_echo).
PROMPT = "Roberto. Tic-tac-toe. Cubes, board, squares."
_CELL_WORDS = {
    "top", "upper", "middle", "centre", "center", "bottom", "lower", "left", "right",
    "the", "and", "a", "corner", "row", "column", "line",
}  # fmt: skip
# Whisper's own confidence: real speech -0.06 to -0.50, hallucinated fragments
# on silence -0.69 to -0.90 (measured).
MIN_LOGPROB = -1.0
# whisper-server's -nth: in process, a segment more likely
# silence than this and under MIN_LOGPROB is dropped (whisper's own rule).
NO_SPEECH = 0.7
SERVER, MLX, FASTER = "whisper-server", "mlx-whisper", "faster-whisper"
MLX_MODEL = "mlx-community/whisper-small.en-mlx"  # HRI_MLX_WHISPER_MODEL overrides
FASTER_MODEL = "small.en"  # HRI_FASTER_WHISPER_MODEL overrides
MODEL_ENV = {MLX: "HRI_MLX_WHISPER_MODEL", FASTER: "HRI_FASTER_WHISPER_MODEL"}
IN_PROCESS_TIMEOUT_S = 15.0  # as long as the server gets (transcribe)
FAIL_HOLD_S = 60.0  # a failed in-process engine is not offered again for this long
_FASTER: dict[str, Any] = {}  # faster-whisper models, loaded once (mlx_whisper caches its own)
_FAILED: dict[str, Any] = {"until": float("-inf"), "why": ""}
_now = time.monotonic


class _Worker:
    """One thread for every in-process load and transcription, started on
    the first request; a request whose caller gave up is skipped."""

    def __init__(self) -> None:
        self._q: queue.Queue[tuple[Future, Any, tuple]] = queue.Queue()
        self._lock = threading.Lock()
        self._thread: threading.Thread | None = None

    def submit(self, fn: Any, *args: Any) -> Future:
        fut: Future = Future()
        with self._lock:
            if self._thread is None or not self._thread.is_alive():
                self._thread = threading.Thread(target=self._run, name="stt-in-process", daemon=True)
                self._thread.start()
        self._q.put((fut, fn, args))
        return fut

    def _run(self) -> None:
        while True:
            fut, fn, args = self._q.get()
            if not fut.set_running_or_notify_cancel():
                continue
            try:
                fut.set_result(fn(*args))
            except BaseException as e:
                fut.set_exception(e)


_WORKER = _Worker()


def prompt_echo(text: str) -> bool:
    """Whisper saying its prompt back on noise: a run of the prompt's words
    that reaches its tail of nouns ("Roberto, tic-tac-toe!" is a person), or
    nothing but cell names that include the old prompt's top row ("Top left,
    top middle, top right.", heard four times on 2026-12-09)."""
    w = _words(text)
    if len(w) < 2:
        return False
    pw = _words(PROMPT)
    run = any(pw[i : i + len(w)] == w for i in range(len(pw) - len(w) + 1))
    if run and set(w) & {"cubes", "board", "squares"}:  # a run of the prompt into its tail ("Tic-tac-toe. Cubes, board.")
        return True
    if not set(w) <= _CELL_WORDS:
        return False
    names = set(re.findall(r"\b(?:top|upper|middle|bottom|lower)[ -](?:left|middle|right)\b|\bcent(?:re|er)\b", text.lower()))
    return {"top left", "top middle", "top right"} <= names  # the old prompt's list ("top left, centre, bottom right" is a person)


def wav_from_pcm(pcm: bytes, rate: int = RATE) -> bytes:
    """16-bit mono PCM to a WAV file."""
    w = io.BytesIO()
    with wave.open(w, "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(rate)
        f.writeframes(pcm)
    return w.getvalue()


def available(url: str = STT_URL, timeout: float = 0.5) -> bool:
    """True when a whisper-server answers on `url`'s host and port."""
    base = url.rsplit("/", 1)[0] + "/"
    try:
        urllib.request.urlopen(base, timeout=timeout).close()
    except urllib.error.HTTPError:
        return True  # it answered, just not with 200
    except OSError:
        return False
    return True


def transcribe(
    wav_bytes: bytes, url: str = STT_URL, prompt: str = PROMPT, timeout: float = 15.0
) -> tuple[str, float]:
    """(text, mean avg_logprob weighted by segment length) for a WAV file.
    Raises OSError when the server cannot be reached."""
    bound = "----hri"
    body = (
        f'--{bound}\r\nContent-Disposition: form-data; name="file"; '
        f'filename="a.wav"\r\n\r\n'
    ).encode() + wav_bytes + b"\r\n"
    for k, v in (("response_format", "verbose_json"), ("temperature", "0.0"), ("prompt", prompt)):
        body += (f'--{bound}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n').encode()
    body += f"--{bound}--\r\n".encode()
    req = urllib.request.Request(
        url, body, {"Content-Type": f"multipart/form-data; boundary={bound}"}
    )
    raw = urllib.request.urlopen(req, timeout=timeout).read().decode()
    try:
        d = json.loads(raw)
    except json.JSONDecodeError:
        return raw.strip(), 0.0
    text = (d.get("text") or "").strip()
    segs = d.get("segments") or []
    return text, logprob(segs)


def logprob(segs: list[dict]) -> float:
    """Mean avg_logprob weighted by segment length: the worst segment alone
    rejected whole sentences for one short trailing fragment ("it ignored me")."""
    weights = [max(1, len((sg.get("text") or "").strip())) for sg in segs]
    total = sum(weights) or 1
    return sum(sg.get("avg_logprob", 0.0) * w for sg, w in zip(segs, weights, strict=False)) / total


def _module(name: str) -> Any:
    try:
        return importlib.import_module(name)
    except Exception:
        return None


def held() -> str:
    """Why the in-process engine is not offered now ("" when it is)."""
    left = _FAILED["until"] - _now()
    return f"failed {FAIL_HOLD_S - left:.0f} s ago: {_FAILED['why']}" if left > 0 else ""


def in_process_engine() -> str | None:
    """mlx-whisper if it imports, else faster-whisper, else None (also for
    FAIL_HOLD_S after one failed)."""
    if held():
        return None
    if _module("mlx_whisper") is not None:
        return MLX
    return FASTER if _module("faster_whisper") is not None else None


def engine(url: str = STT_URL) -> str | None:
    """Who transcribes /voice now: the server, an in-process library or None
    (the page then uses the browser's Web Speech API)."""
    return SERVER if available(url) else in_process_engine()


def whisper_model(kind: str) -> str:
    return os.environ.get(MODEL_ENV[kind]) or (MLX_MODEL if kind == MLX else FASTER_MODEL)


MAX_SAMPLES = 60 * RATE  # at most 60 s goes to whisper
MIN_RATE, MAX_RATE = 8000, 48000


class UnreadableWavError(ValueError):
    """Not a WAV file (POST /voice: 400)."""


class UnsupportedWavError(ValueError):
    """A WAV this cannot take (POST /voice: 415)."""


def _wav(wav_bytes: bytes) -> tuple[int, int, bytes]:
    """(rate, channels, 16-bit frames) of a WAV this takes, else an error."""
    try:
        with wave.open(io.BytesIO(wav_bytes)) as f:
            rate, channels, width = f.getframerate(), f.getnchannels(), f.getsampwidth()
            frames = f.readframes(f.getnframes())
    except (wave.Error, EOFError) as e:
        raise UnreadableWavError(f"not a readable WAV ({e})") from e
    if width != 2:
        raise UnsupportedWavError(f"send 16-bit PCM, not {8 * width}-bit")
    if not 1 <= channels <= 2:
        raise UnsupportedWavError(f"send 1 or 2 channels, not {channels}")
    if not MIN_RATE <= rate <= MAX_RATE:
        raise UnsupportedWavError(f"send {MIN_RATE}-{MAX_RATE} Hz, not {rate}")
    whole = len(frames) // (2 * channels) * 2 * channels  # a torn last frame is dropped
    return rate, channels, frames[:whole]


def samples(wav_bytes: bytes) -> Any:
    """A 16-bit WAV (mono or stereo, 8-48 kHz) as float32 mono at 16 kHz
    (numpy), at most MAX_SAMPLES, as whisper takes it."""
    import numpy as np

    rate, channels, frames = _wav(wav_bytes)
    pcm = np.frombuffer(frames, np.int16)
    x = pcm.reshape(-1, channels).mean(axis=1).astype(np.float32) / 32768.0
    if rate != RATE and len(x):
        n = min(round(len(x) * RATE / rate), MAX_SAMPLES)
        x = np.interp(np.arange(n) * rate / RATE, np.arange(len(x)), x).astype(np.float32)
    return x[:MAX_SAMPLES]


def as_16k(wav_bytes: bytes) -> bytes:
    """The upload as whisper-server takes it (16 kHz mono 16-bit): the page's
    own WAV untouched, any other this takes converted."""
    rate, channels, _ = _wav(wav_bytes)
    if (rate, channels) == (RATE, 1):
        return wav_bytes
    import numpy as np

    x = samples(wav_bytes)
    return wav_from_pcm((np.clip(x, -1.0, 1.0) * 32767).astype(np.int16).tobytes())


def _kept(segs: list[dict]) -> list[dict]:
    return [
        sg for sg in segs
        if not (sg["no_speech_prob"] > NO_SPEECH and sg["avg_logprob"] < MIN_LOGPROB)
    ]  # fmt: skip


def transcribe_in_process(wav_bytes: bytes, kind: str, prompt: str = PROMPT) -> tuple[str, float]:
    """(text, logprob) from mlx-whisper or faster-whisper, on the calling
    thread (`transcribe_any` runs it on the worker); the model loads lazily on
    the first call (and downloads then if it is not cached)."""
    audio = samples(wav_bytes)
    model = whisper_model(kind)
    opts = {"language": "en", "initial_prompt": prompt, "temperature": 0.0,
            "condition_on_previous_text": False, "no_speech_threshold": NO_SPEECH}  # fmt: skip
    if kind == MLX:
        d = importlib.import_module("mlx_whisper").transcribe(
            audio, path_or_hf_repo=model, logprob_threshold=MIN_LOGPROB, **opts
        )
        raw = [(sg.get("text") or "", sg.get("avg_logprob", 0.0), sg.get("no_speech_prob", 0.0))
               for sg in d.get("segments") or []]  # fmt: skip
    else:
        if model not in _FASTER:
            fw = importlib.import_module("faster_whisper")
            _FASTER[model] = fw.WhisperModel(model, device="cpu", compute_type="int8")
        it, _info = _FASTER[model].transcribe(audio, beam_size=1, log_prob_threshold=MIN_LOGPROB, **opts)
        raw = [(sg.text, sg.avg_logprob, sg.no_speech_prob) for sg in it]
    segs = _kept([{"text": t, "avg_logprob": lp, "no_speech_prob": ns} for t, lp, ns in raw])
    text = " ".join(t for sg in segs if (t := sg["text"].strip()))
    return text, logprob(segs)


def transcribe_any(
    wav_bytes: bytes, url: str = STT_URL, timeout: float = IN_PROCESS_TIMEOUT_S
) -> tuple[str, float, str]:
    """(text, logprob, engine): whisper-server, else in process on the worker
    thread, waited for at most `timeout` s. Raises OSError when nothing can
    transcribe; an in-process failure (not a timeout) holds the engine back
    for FAIL_HOLD_S."""
    try:
        text, lp = transcribe(wav_bytes, url)
    except OSError as e:
        kind = in_process_engine()
        if kind is None:
            why = held() or "neither mlx_whisper nor faster_whisper is installed"
            raise OSError(f"whisper-server is down ({e}) and the in-process engine {why}") from e
        fut = _WORKER.submit(transcribe_in_process, wav_bytes, kind)
        try:
            text, lp = fut.result(timeout=timeout)
            return text, lp, kind
        except TimeoutError as err:  # still loading, or slow: not held against it
            fut.cancel()
            raise OSError(f"{kind}: no answer in {timeout:g} s") from err
        except Exception as err:
            _FAILED.update(until=_now() + FAIL_HOLD_S, why=f"{kind}: {err}")
            raise OSError(f"{kind}: {err}") from err
    return text, lp, SERVER


def judge(text: str, logprob: float, min_logprob: float = MIN_LOGPROB) -> str:
    """'' when `text` is worth acting on, else why not."""
    if logprob < min_logprob:
        return f"unsure (logprob {logprob:.2f})"
    t = text.strip().lower()
    if why := junk(t):
        return why
    if prompt_echo(t):
        return "prompt echo"
    return ""
