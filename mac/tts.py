"""Roberto's voice from Kokoro (kokoro-onnx), played with macOS afplay.

The runner's `KokoroVoice` (infra/game/voices.py, `--tts`) uses these
parts: the one adapter to kokoro_onnx (`kokoro_engine`), a line as one
synthesis (a long one cut at sentence ends), its edge silence trimmed, the loudness envelope the voice
box's waveform follows, and the WAV afplay plays. No new audio dependencies:
the stdlib `wave` writes the file, /usr/bin/afplay plays it.
"""

from __future__ import annotations

import contextlib
import hashlib
import importlib
import importlib.metadata
import math
import os
import re
import subprocess
import threading
import wave
from collections.abc import Callable
from pathlib import Path
from typing import Any

import numpy as np

MODEL_FILE = "kokoro-v1.0.onnx"
INT8_FILE = "kokoro-v1.0.int8.onnx"  # 2-2.5x faster on the M4, same voices (2026-12-03)
MODEL_FILES = (INT8_FILE, MODEL_FILE)  # the first one present is used; HRI_KOKORO_MODEL overrides
VOICES_FILE = "voices-v1.0.bin"
# Words espeak-ng says wrong, as Kokoro phonemes. espeak gives "Roberto" as
# ɹˈɑːbɚtˌoʊ (RAA-ber-toe); this stresses the second syllable with a clean t.
# Only the audio changes: the text everywhere stays "Roberto".
LEXICON = {"Roberto": "ɹoʊbˈɛɹtoʊ"}
DEFAULT_VOICE = "am_michael"  # American English male, grade C+ (Kokoro-82M VOICES.md)
SPEED = 1.0
LANG = "en-us"
AFPLAY = "/usr/bin/afplay"
FRAME_S = 0.05  # one loudness value per 50 ms, published at 20 Hz
# A line up to ONE_CALL_MAX characters is one Kokoro call: cut at every
# sentence, "Great! Let's make it happen!" came out as a rushed fragment, a
# dragged sentence and uneven afplay gaps (sim, 2026-12-05); a whole reply is
# ~0.35-0.5 s on int8 and 4 threads. Longer lines are cut at sentence ends into
# pieces of at most ONE_CALL_MAX where possible, none shorter than MIN_CHUNK.
ONE_CALL_MAX = 150
MIN_CHUNK = 20  # a shorter sentence ("Great!", "Hey friend!") goes with the next one
EDGE_PAD_S = 0.025  # silence kept before and after the voice: consonants never clip
EDGE_LEVEL = 0.01  # of the peak: quieter samples at the edges are dead air
ATTACK, RELEASE = 0.8, 0.45  # the envelope eases up fast and down softer
MIN_REF = 0.02  # near-silence is not scaled up to full loudness

Synth = Callable[[str], tuple[Any, int]]


def kokoro_dir() -> Path:
    """~/.hri/kokoro, or HRI_KOKORO_DIR."""
    env = os.environ.get("HRI_KOKORO_DIR")
    return Path(env).expanduser() if env else Path.home() / ".hri" / "kokoro"


def shown(d: Path) -> str:
    """`d` with the home directory as ~."""
    try:
        return "~/" + str(d.relative_to(Path.home()))
    except ValueError:
        return str(d)


def model_file(d: Path) -> str:
    """The model to load from `d`: HRI_KOKORO_MODEL, else the first of
    MODEL_FILES present, else MODEL_FILE (then reported missing)."""
    if env := os.environ.get("HRI_KOKORO_MODEL"):
        return env
    return next((f for f in MODEL_FILES if (d / f).is_file()), MODEL_FILE)


def missing(d: Path) -> str:
    """Why Kokoro cannot run from `d`, or "" when it can be tried."""
    try:
        importlib.import_module("kokoro_onnx")
    except ImportError:
        return "kokoro_onnx not installed"
    except Exception as e:
        return f"kokoro_onnx does not import ({e})"
    gone = [f for f in (model_file(d), VOICES_FILE) if not (d / f).is_file()]
    return f"{', '.join(gone)} missing in {shown(d)}" if gone else ""


THREADS = 4  # the M4's performance cores; a 10 ms loop still woke within 18 ms (2026-12-03)


def kokoro_threads() -> int:
    """onnxruntime threads for Kokoro: HRI_KOKORO_THREADS, default THREADS. At
    4, int8 made a 5 s line in 0.7 s while a Python loop beside it woke within
    18 ms, far inside the runner's 0.5 s camera watchdog."""
    try:
        return max(1, int(os.environ.get("HRI_KOKORO_THREADS", str(THREADS))))
    except ValueError:
        return THREADS


class KokoroSynth:
    """text -> (float32 samples, sample rate); `threads` is the onnxruntime
    thread count, None when kokoro-onnx made its own session. A line with a
    LEXICON word is phonemized here, the word's espeak phonemes swapped for
    LEXICON's, and passed as phonemes; any other line goes in as text."""

    def __init__(
        self, kokoro: Any, voice: str, speed: float, lang: str, threads: int | None, model: str = MODEL_FILE
    ) -> None:
        self.kokoro, self.voice, self.speed, self.lang, self.threads = kokoro, voice, speed, lang, threads
        self.model = model
        self._swaps: list[tuple[re.Pattern[str], str, str]] = []
        phonemize = getattr(getattr(kokoro, "tokenizer", None), "phonemize", None)
        if phonemize is not None:
            for word, ours in LEXICON.items():
                theirs = str(phonemize(word, lang)).strip()
                if theirs and theirs != ours:
                    self._swaps.append((re.compile(rf"\b{re.escape(word)}", re.IGNORECASE), theirs, ours))

    def phonemes(self, text: str) -> str | None:
        """`text` as phonemes with LEXICON's words fixed; None without such a
        word, or when espeak spelled it differently in the sentence (as text then)."""
        if not any(rx.search(text) for rx, _, _ in self._swaps):
            return None
        ph = fixed = str(self.kokoro.tokenizer.phonemize(text, self.lang))
        for _, theirs, ours in self._swaps:
            fixed = fixed.replace(theirs, ours)
        return fixed if fixed != ph else None

    def __call__(self, text: str, factor: float = 1.0) -> tuple[Any, int]:
        """`factor` scales the configured speed (the person's style)."""
        sp = self.speed * factor
        if (ph := self.phonemes(text)) is not None:
            samples, rate = self.kokoro.create(ph, voice=self.voice, speed=sp, lang=self.lang, is_phonemes=True)
        else:
            samples, rate = self.kokoro.create(text, voice=self.voice, speed=sp, lang=self.lang)
        return np.asarray(samples, np.float32).ravel(), int(rate)


def kokoro_engine(d: Path, voice: str, speed: float = SPEED, lang: str = LANG) -> KokoroSynth:
    """The only caller of kokoro_onnx (0.4+: `Kokoro(model_path, voices_path)
    .create(text, voice, speed, lang)`). Where it has `Kokoro.from_session`, the
    session is made here on the CPU with kokoro_threads() threads."""
    k = importlib.import_module("kokoro_onnx").Kokoro
    name = model_file(d)
    model, voices = str(d / name), str(d / VOICES_FILE)
    threads: int | None = None
    if hasattr(k, "from_session"):
        ort = importlib.import_module("onnxruntime")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads = kokoro_threads()
        opts.inter_op_num_threads = 1
        # Idle pool threads sleep instead of spinning: with 10 busy processes beside
        # it a short line took 0.44-0.46 s, not 0.60-0.63 s (M4, int8, 2026-12-11).
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")
        kokoro = k.from_session(ort.InferenceSession(model, sess_options=opts, providers=["CPUExecutionProvider"]), voices)
    else:
        kokoro = k(model, voices)
    names = kokoro.get_voices() if hasattr(kokoro, "get_voices") else None
    if names is not None and voice not in names:
        like = [n for n in names if n[:2] == voice[:2]] or list(names)
        raise ValueError(f"{voice} is not in {VOICES_FILE} (try {', '.join(like[:8])})")
    return KokoroSynth(kokoro, voice, speed, lang, threads, name)


SENTENCE_END = re.compile(r"(?<=[.!?][\"')\]])\s+|(?<=[.!?])\s+")


def chunks(text: str) -> list[str]:
    """A line as the pieces synthesised one after the other: the whole line up
    to ONE_CALL_MAX characters (one smooth prosody), else its sentences packed
    up to ONE_CALL_MAX, a short one (MIN_CHUNK) always joined to its neighbour,
    so the first plays while the next is made."""
    text = " ".join((text or "").split())
    if len(text) <= ONE_CALL_MAX:
        return [text] if text else []
    sentences: list[str] = []
    carry = ""
    for part in SENTENCE_END.split(text):
        piece = f"{carry} {part}".strip()
        if len(piece) < MIN_CHUNK:
            carry = piece  # an opening like "Great!" goes with what follows
            continue
        sentences.append(piece)
        carry = ""
    if carry:
        if sentences:
            sentences[-1] += " " + carry
        else:
            sentences.append(carry)
    out: list[str] = []
    for sent in sentences:
        if out and len(out[-1]) + 1 + len(sent) <= ONE_CALL_MAX:
            out[-1] += " " + sent
        else:
            out.append(sent)
    return out


def trim_silence(samples: Any, rate: int, pad_s: float = EDGE_PAD_S, level: float = EDGE_LEVEL) -> Any:
    """`samples` without the near-silent start and end Kokoro adds, EDGE_PAD_S
    kept on each side; as they are when all of it is that quiet."""
    x = np.asarray(samples, np.float32).ravel()
    if x.size == 0:
        return x
    peak = float(np.abs(x).max())
    loud = np.flatnonzero(np.abs(x) >= max(peak * level, 1e-4))
    if peak < 1e-4 or loud.size == 0:
        return x
    pad = int(rate * pad_s)
    return x[max(0, int(loud[0]) - pad) : min(x.size, int(loud[-1]) + 1 + pad)]


def envelope(samples: Any, rate: int, frame_s: float = FRAME_S) -> list[float]:
    """Loudness 0..1 per `frame_s` frame: RMS against the chunk's loudest
    frame, eased (ATTACK up, RELEASE down)."""
    x = np.asarray(samples, np.float32).ravel()
    n = max(1, round(rate * frame_s))
    frames = math.ceil(len(x) / n)
    if frames == 0:
        return []
    padded = np.zeros(frames * n, np.float32)
    padded[: len(x)] = x
    rms = np.sqrt((padded.reshape(frames, n).astype(np.float64) ** 2).mean(axis=1))
    peak = float(rms.max())
    if peak < 1e-4:
        return [0.0] * frames
    out: list[float] = []
    level = 0.0
    for v in np.clip(rms / max(peak, MIN_REF), 0.0, 1.0):
        level += (float(v) - level) * (ATTACK if v > level else RELEASE)
        out.append(round(level, 3))
    return out


def write_wav(path: Path, samples: Any, rate: int) -> None:
    """float samples (-1..1) as a 16-bit mono WAV."""
    pcm = (np.clip(np.asarray(samples, np.float32).ravel(), -1.0, 1.0) * 32767).astype(np.int16)
    with wave.open(str(path), "wb") as f:
        f.setnchannels(1)
        f.setsampwidth(2)
        f.setframerate(int(rate))
        f.writeframes(pcm.tobytes())


def afplay(path: Path) -> Any:
    """Start playing `path` on the Mac; the Popen (poll, wait, terminate)."""
    return subprocess.Popen([AFPLAY, str(path)])


def engine_version() -> str:
    """The installed kokoro-onnx version (part of the cache key), "" if unknown."""
    try:
        return importlib.metadata.version("kokoro-onnx")
    except Exception:
        return ""


def cache_dir(kokoro: Path) -> Path:
    """Where synthesised canned lines are kept: HRI_KOKORO_CACHE, else
    kokoro_cache beside the model folder (~/.hri/kokoro_cache)."""
    env = os.environ.get("HRI_KOKORO_CACHE")
    return Path(env).expanduser() if env else kokoro.parent / "kokoro_cache"


class SpeechCache:
    """Synthesised chunks (trimmed samples, rate) by text, voice, speed, model
    (with the kokoro-onnx version) and LEXICON, as 16-bit PCM (what afplay
    gets anyway): .npz files under `root`, read again on each use (~0.1 MB a
    line), or in memory when `root` is None or the text was wanted with
    disk=False (a line with a visitor's name). Only `want`ed texts (the canned
    lines) are stored; any text is looked up. Disk trouble is a miss, never an error."""

    def __init__(self, root: Path | None, model: str = "") -> None:
        self.root, self.model = root, model
        self._mem: dict[str, tuple[Any, int]] = {}
        self._wanted: dict[str, bool] = {}  # text -> on disk (False: memory only, a name)
        self._lock = threading.Lock()

    def key(self, text: str, voice: str, speed: float) -> str:
        lex = ";".join(f"{w}={p}" for w, p in sorted(LEXICON.items()))
        raw = f"{self.model}\n{voice}\n{speed:.3f}\n{lex}\n{text}"
        return hashlib.sha1(raw.encode()).hexdigest()

    def want(self, text: str, disk: bool = True) -> None:
        with self._lock:
            self._wanted[text] = self._wanted.get(text, False) or disk

    def wanted(self, text: str) -> bool:
        with self._lock:
            return text in self._wanted

    def has(self, text: str, voice: str, speed: float) -> bool:
        """Cached, without reading the samples (the warm-up's check)."""
        k = self.key(text, voice, speed)
        with self._lock:
            if k in self._mem:
                return True
        return self.root is not None and (self.root / f"{k}.npz").is_file()

    def get(self, text: str, voice: str, speed: float) -> tuple[Any, int] | None:
        """(float32 samples, rate), or None when not cached."""
        k = self.key(text, voice, speed)
        with self._lock:
            hit = self._mem.get(k)
        if hit is None and self.root is not None:
            path = self.root / f"{k}.npz"
            if not path.is_file():
                return None
            try:
                with np.load(path, allow_pickle=False) as z:
                    hit = (np.asarray(z["pcm"], np.int16), int(z["rate"]))
            except Exception:
                with contextlib.suppress(OSError):  # disk trouble is a miss, never an error
                    path.unlink(missing_ok=True)
                return None
        return None if hit is None else (hit[0].astype(np.float32) / 32767, hit[1])

    def put(self, text: str, voice: str, speed: float, samples: Any, rate: int) -> None:
        k = self.key(text, voice, speed)
        pcm = (np.clip(np.asarray(samples, np.float32).ravel(), -1.0, 1.0) * 32767).astype(np.int16)
        with self._lock:
            disk = self._wanted.get(text, True)
        if self.root is None or not disk:
            with self._lock:
                self._mem[k] = (pcm, int(rate))
            return
        path = self.root / f"{k}.npz"
        tmp = path.with_suffix(f".{os.getpid()}.{threading.get_ident()}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            with tmp.open("wb") as f:
                np.savez(f, pcm=pcm, rate=np.int32(rate))
            tmp.replace(path)
        except OSError:
            tmp.unlink(missing_ok=True)
