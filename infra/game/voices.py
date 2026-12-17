"""Speech out: macOS say, Kokoro, canned lines."""
from __future__ import annotations

import argparse
import collections
import itertools
import os
import queue
import re
import string
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from game import _boot  # noqa: F401

# isort: split
from game import phrases
from game.chat import speakable
from game.phrases import CHAT_FALLBACK, HINT_NO_GAME, HINT_NOT_NOW, YOU_START_LATE

# mac voice (--tts)

SAY = "/usr/bin/say"
MAC_VOICES = ("Nathan (Enhanced)", "Nathan")  # first installed wins, else the system voice


def mac_voice(listing: str, wanted: Sequence[str] = MAC_VOICES) -> str | None:
    """The first wanted voice in `say -v '?'` output, or None (system default).
    Matched by listing, not by trying: say exits 0 for an unknown voice."""
    names = {re.split(r"\s{2,}", ln.strip())[0] for ln in listing.splitlines() if ln.strip()}
    return next((v for v in wanted if v in names), None)


def say_command(voice: str | None, text: str, say: str = SAY) -> list[str]:
    """say with the voice, the text after -- so it cannot become a flag."""
    return [say, *(["-v", voice] if voice else []), "--", text]


class MacVoice:
    """--mac-say: Roberto's lines through macOS `say`, native prosody (no rate or
    pitch), one at a time in a thread. state.speaking tells the page when the Mac
    talks, so the mic mute window and the mouth follow it."""

    def __init__(
        self,
        hub: Any,
        voice: str | None,
        run: Callable[[list[str]], Any] | None = None,
        log: Callable[[str], None] = print,
    ) -> None:
        self.hub, self.voice, self.log = hub, voice, log
        self._run = run or self._spawn
        self._lines: queue.Queue[str | None] = queue.Queue()
        self._proc: Any = None
        self._busy = False
        hub.publish_state(tts="mac", tts_voice=voice, speaking=False)
        self._thread = threading.Thread(target=self._loop, daemon=True)
        self._thread.start()

    def command(self, text: str) -> list[str]:
        return say_command(self.voice, text)

    def _spawn(self, cmd: list[str]) -> None:
        import subprocess

        self._proc = subprocess.Popen(cmd)
        self._proc.wait()
        self._proc = None

    def speak(self, text: str) -> None:
        text = speakable(text)  # never "hee-hee", whatever the line
        if text.strip():
            self._lines.put(text)

    def _loop(self) -> None:
        while (text := self._lines.get()) is not None:
            self._busy = True
            self.hub.publish_state(speaking=True)
            try:
                self._run(self.command(text))
            except Exception as e:
                self.log(f"mac say failed: {e}")
            if self._lines.empty():
                self.hub.publish_state(speaking=False)
            self._busy = False

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Tests: True once every queued line was spoken."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            if self._lines.empty() and not self._busy:
                return True
            time.sleep(0.01)
        return False

    def close(self) -> None:
        self._lines.put(None)
        if self._proc is not None:
            self._proc.terminate()


class KokoroVoice:
    """--tts kokoro (or auto): Roberto's lines through Kokoro, played with
    afplay; the same interface as MacVoice. A line up to KT.ONE_CALL_MAX
    characters is one synthesis (smooth pace); a longer one is cut at sentence
    ends (KT.chunks): one thread synthesises the next chunk while the other
    plays this one. Edge silence is trimmed (KT.trim_silence). state.speaking is True
    before the first sample plays and False only after the last chunk queued
    has played (the page's mute window then adds its tail), and while a chunk
    plays its loudness envelope goes out as speech_level at 20 Hz, then 0.
    A chunk Kokoro fails on, or afplay fails on within REPEAT_BEFORE_S, is
    said by macOS say (`fallback` builds the command), logged once; the next
    chunk tries Kokoro again. Never after close() or an afplay stopped by a
    signal (Ctrl-C): close() stops whatever plays, afplay or say, and drops
    every queued chunk. A line tagged "react" (`tag`) whose audio has not
    started is dropped when a line tagged "announce" is queued (it shows at
    once, unheard), so the arm's line is not late behind banter; the line
    playing always finishes. With a `cache` (KT.SpeechCache) a chunk synthesised
    before plays without a synthesis; `warm` fills it with the canned lines on
    the synth thread, one chunk at a time, only while nothing is queued or playing
    and `warm_paused` (the arm moves) is not True."""

    REPEAT_BEFORE_S = 0.3  # afplay failing later than this was heard: not said again
    LAG_LOG_S = 1.5  # a line whose first audio starts later than this is logged
    TEXT_DEADLINE_S = 4.0  # a line not heard by then is shown anyway (a stuck synth)
    WARM_GAP_S = 0.1  # between two warm-up syntheses: the CPU breathes, a live line comes first
    defers_text = True  # speak_on_mac shows the line when its audio starts (on_start)

    def __init__(
        self,
        hub: Any,
        synth: Callable[[str], tuple[Any, int]],
        voice: str,
        fallback: Callable[[str], list[str]] | None = None,
        play: Callable[[Path], Any] | None = None,
        spawn: Callable[[list[str]], Any] | None = None,
        log: Callable[[str], None] = print,
        clock: Callable[[], float] = time.monotonic,
        sleep: Callable[[float], None] = time.sleep,
        warm: str = "",
        cache: Any = None,
    ) -> None:
        from mac import tts as KT  # noqa: N812

        self.KT = KT
        # onnxruntime's first run on a new thread took ~0.5-0.7 s more than the
        # next (M4, 2026-12-03): the synth thread warms itself before any line.
        self._warm = warm
        self.hub, self.synth, self.voice, self.fallback, self.log = hub, synth, voice, fallback, log
        self._play = play or KT.afplay
        self._spawn = spawn or self._popen
        self._clock, self._sleep = clock, sleep
        self.cache = cache
        self._warm_q: collections.deque[tuple[str, float]] = collections.deque()  # (chunk, speed)
        self._warm_seen: set[tuple[str, float]] = set()
        self.warm_paused: Callable[[], bool] | None = None  # True: the arm moves, no warm-up now
        # (chunk, speed, on_start for a line's first chunk, when the line came);
        # _WAKE only wakes the synth thread for the warm-up
        self._texts: queue.Queue[Any] = queue.Queue()
        # (chunk, samples, rate, error, on_start, came, audio ready at, cached)
        self._audio: queue.Queue[Any] = queue.Queue()
        self.speed_of: Callable[[], float] | None = None  # the line's speech speed (the person's style)
        self.on_heard: Callable[[str, float], None] | None = None  # speak_on_mac: a line's audio started
        self._lock = threading.Lock()
        self._pending = 0  # chunks queued and not yet played
        self._speaking = False
        self._warned: set[str] = set()
        self._proc: Any = None  # the afplay or say that plays now
        self._closed = False
        self._ids = itertools.count(1)  # one per line: its chunks share it
        self._tag: tuple[str, str] | None = None  # (text, kind) for the next speak
        self._droppable: dict[int, tuple[str, int]] = {}  # "react" lines queued, audio not started: (text, chunks)
        self._dropped: dict[int, int] = {}  # dropped line -> its chunks not yet skipped
        hub.publish_state(tts="kokoro", tts_voice=voice, speaking=False)
        hub.publish_level(0.0)
        for target in (self._synth_loop, self._play_loop):
            threading.Thread(target=target, daemon=True).start()

    def tag(self, text: str, kind: str) -> None:
        """The next speak of `text` is of `kind` ("react" or "announce")."""
        self._tag = (text, kind)

    def speak(self, text: str, on_start: Callable[[], None] | None = None) -> None:
        """Queue a line; `on_start` runs when its first chunk starts playing
        (or is dropped or fails), so the page shows the text with the voice."""
        tag, self._tag = self._tag, None
        kind = tag[1] if tag is not None and tag[0] == text else ""
        if self._closed:
            if on_start is not None:
                on_start()
            return
        parts = self.KT.chunks(speakable(text))  # never "hee-hee", whatever the line
        if not parts:
            if on_start is not None:
                on_start()
            return
        speed = self.speed_of() if self.speed_of is not None else 1.0
        if on_start is not None:
            on_start = self._once(on_start)
        lid, gone = next(self._ids), []
        with self._lock:
            self._pending += len(parts)
            if kind == "announce":
                gone = [line for line, _ in self._droppable.values()]
                self._dropped.update({k: n for k, (_, n) in self._droppable.items()})
                self._droppable.clear()
            elif kind == "react":
                self._droppable[lid] = (text, len(parts))
        for line in gone:
            self.log(f'speech: dropped "{line}" for the announce')
        now = self._clock()
        for i, part in enumerate(parts):
            self._texts.put((part, speed, on_start if i == 0 else None, now, lid))

    def _once(self, fn: Callable[[], None]) -> Callable[[], None]:
        """`fn` run at most once: when the audio starts, or TEXT_DEADLINE_S later."""
        lock, done = threading.Lock(), [False]

        def run() -> None:
            with lock:
                if done[0]:
                    return
                done[0] = True
            fn()

        timer = threading.Timer(self.TEXT_DEADLINE_S, run)
        timer.daemon = True
        timer.start()
        return run

    _WAKE = object()

    def warm(self, lines: Sequence[str], speeds: Sequence[float] = (1.0,), disk: bool = True) -> int:
        """Queue `lines` (at each of `speeds`, the first first) for the cache and
        return at once: the synth thread makes them while the voice is idle and
        warm_paused is not True. `disk` False: kept in memory only (a name).
        The number of chunks queued; 0 without a cache."""
        if self.cache is None or self._closed:
            return 0
        n = 0
        parts = [p for line in lines for p in self.KT.chunks(speakable(line))]
        for part in parts:
            self.cache.want(part, disk=disk)
        with self._lock:  # the main thread at start-up, the runner's later
            for speed in speeds:
                for part in parts:
                    if (part, speed) not in self._warm_seen:
                        self._warm_seen.add((part, speed))
                        self._warm_q.append((part, speed))
                        n += 1
        if n:
            self._texts.put(self._WAKE)
        return n

    def _cache_at(self, speed: float) -> tuple[str, float]:
        """(voice, Kokoro's speed) the chunk is synthesised with: the cache key."""
        return str(getattr(self.synth, "voice", self.voice)), float(getattr(self.synth, "speed", 1.0)) * speed

    def _make(self, text: str, speed: float) -> tuple[Any, int, bool]:
        """(trimmed samples, rate, from the cache) for a chunk."""
        voice, at = self._cache_at(speed)
        if self.cache is not None and (hit := self.cache.get(text, voice, at)) is not None:
            return hit[0], hit[1], True
        samples, rate = self.synth(text) if speed == 1.0 else self.synth(text, speed)
        samples = self.KT.trim_silence(samples, rate)  # no dead air at either end
        if self.cache is not None and self.cache.wanted(text):
            self.cache.put(text, voice, at, samples, rate)
        return samples, rate, False

    def _paused(self) -> bool:
        try:
            return bool(self.warm_paused is not None and self.warm_paused())
        except Exception:
            return True

    def _warm_step(self) -> None:
        """Warm the next chunk not cached yet, unless a line is queued or plays
        or the arm moves (then the next poll tries again)."""
        while self._warm_q and not self._closed and self._texts.empty() and not self._paused():
            with self._lock:
                if self._pending:
                    return
            text, speed = self._warm_q.popleft()
            if self.cache is not None and self.cache.has(text, *self._cache_at(speed)):
                continue  # on disk already: nothing read, nothing made
            try:
                if not self._make(text, speed)[2]:
                    return  # one synthesis per step: a live line waits at most this one
            except Exception as e:
                self._warn("warm", f"speech: warming the cache failed ({type(e).__name__}: {e})")
                return

    def _synth_loop(self) -> None:
        if self._warm:
            try:
                self.synth(self._warm)
            except Exception as e:
                self.log(f"speech: warm-up on the voice thread failed: {e}")
        while True:
            try:
                item = self._texts.get(timeout=self.WARM_GAP_S) if self._warm_q else self._texts.get()
            except queue.Empty:
                self._warm_step()
                continue
            if item is None:
                break
            if item is self._WAKE:
                continue
            text, speed, on_start, came, lid = item
            with self._lock:
                dropped = self._skip(lid)
            if self._closed or dropped:
                self._started(on_start)
                self._chunk_done()  # dropped
                continue
            try:
                samples, rate, cached = self._make(text, speed)
                self._audio.put((text, samples, rate, None, on_start, came, self._clock(), cached, lid))
            except Exception as e:
                self._audio.put((text, None, 0, e, on_start, came, self._clock(), False, lid))
        self._warm_q.clear()
        self._audio.put(None)

    def _started(
        self, on_start: Callable[[], None] | None, came: float | None = None, ready: float | None = None,
        cached: bool = False,
    ) -> None:
        if on_start is None:
            return
        if came is not None and (lag := self._clock() - came) > self.LAG_LOG_S:
            # ready: when its audio was made; the rest of the lag is the line before still playing
            how = "" if ready is None else f" (audio ready after {ready - came:.1f} s{', cached' if cached else ''})"
            self.log(f"speech: first audio {lag:.1f} s after the line{how}")
        try:
            on_start()
        except Exception as e:
            self.log(f"speech: showing the line failed: {e}")

    def _play_loop(self) -> None:
        while (item := self._audio.get()) is not None:
            text, samples, rate, err, on_start, came, ready, cached, lid = item
            with self._lock:  # dropped, or from now on never (its audio starts)
                dropped = self._skip(lid)
                if not dropped:
                    self._droppable.pop(lid, None)
            if self._closed or dropped:
                self._started(on_start)
                self._chunk_done()
                continue
            self._started(on_start, came, ready, cached)
            if not self._speaking:
                self._speaking = True
                self.hub.publish_state(speaking=True)  # before the first sample
            try:
                if err is not None:
                    raise err
                self._play_chunk(samples, rate)
            except Exception as e:
                self._fall_back(text, e)
            self._chunk_done()

    def _skip(self, lid: int) -> bool:
        """A chunk of a dropped line (under _lock): counted off, the line forgotten after its last."""
        left = self._dropped.get(lid)
        if left is None:
            return False
        if left <= 1:
            del self._dropped[lid]
        else:
            self._dropped[lid] = left - 1
        return True

    def _chunk_done(self) -> None:
        with self._lock:
            self._pending -= 1
            done = self._pending == 0
        if done and self._speaking:
            self.hub.publish_level(0.0)
            self._speaking = False
            self.hub.publish_state(speaking=False)

    def _start(self, proc: Any) -> Any:
        self._proc = proc
        if self._closed:  # close() came while it started
            proc.terminate()
        return proc

    def _play_chunk(self, samples: Any, rate: int) -> None:
        import tempfile

        env = self.KT.envelope(samples, rate)
        fd, name = tempfile.mkstemp(prefix="roberto-", suffix=".wav")
        os.close(fd)
        path = Path(name)
        try:
            self.KT.write_wav(path, samples, rate)
            proc = self._start(self._play(path))
            t0 = self._clock()
            while (code := proc.poll()) is None and not self._closed:
                i = int((self._clock() - t0 + 1e-6) / self.KT.FRAME_S)
                self.hub.publish_level(env[min(i, len(env) - 1)] if env else 0.0)
                self._sleep(self.KT.FRAME_S)
            played = self._clock() - t0
            self._proc = None
            self.hub.publish_level(0.0)
            if self._closed or not code or code < 0:
                return  # done, closed, or stopped by a signal (Ctrl-C): never repeated
            if played < self.REPEAT_BEFORE_S:
                raise OSError(f"afplay exited {code}")
            self._warn("afplay", f"afplay exited {code} after {played:.1f} s: that chunk is not repeated")
        finally:
            path.unlink(missing_ok=True)

    def _warn(self, kind: str, line: str) -> None:
        if kind not in self._warned:
            self._warned.add(kind)
            self.log(line)

    def _fall_back(self, text: str, e: Exception) -> None:
        if self._closed:
            return
        how = "that line through macOS say" if self.fallback else "that line is lost (no say)"
        self._warn("kokoro", f"kokoro failed ({type(e).__name__}: {e}): {how}")
        if self.fallback is None:
            return
        try:
            self._start(self._spawn(self.fallback(text))).wait()
        except Exception as err:
            self.log(f"mac say failed: {err}")
        finally:
            self._proc = None

    @staticmethod
    def _popen(cmd: list[str]) -> Any:
        import subprocess

        return subprocess.Popen(cmd)

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Tests: True once every queued line was spoken."""
        end = time.monotonic() + timeout
        while time.monotonic() < end:
            with self._lock:
                if self._pending == 0:
                    return True
            time.sleep(0.01)
        return False

    def close(self) -> None:
        """Stop what plays (afplay or say) and drop every queued chunk."""
        self._closed = True
        self._texts.put(None)
        if (p := self._proc) is not None:
            p.terminate()


KOKORO_WARM_UP = "Ready."
# The fixed lines Kokoro keeps synthesised (KokoroVoice.warm): every *_LINE,
# *_LINES and *_POOL string whose only blanks are {n} and {name}, the ones said
# as the arm moves first, and the few said inline.
CANNED_NAME = re.compile(r"_(LINE|LINES|POOL)(_[A-Z]+)?$")
CANNED_FIRST = ("ANNOUNCE_POOL", "RESUME_TURN_LINE", "HALTED_LINE", "PALM_HALT_LINE", "STOP_HALT_LINE",
                "GUARD_STOP_HAND_LINE", "GUARD_STOP_CAMERA_LINE", "GUARD_WAIT_HAND_LINE", "GUARD_WAIT_CAMERA_LINE")  # fmt: skip
CANNED_INLINE = ("Your turn!", CHAT_FALLBACK, HINT_NOT_NOW, HINT_NO_GAME, YOU_START_LATE)


def canned_lines(n: str = "", name: str = "") -> list[str]:
    """The canned lines as said: name-free ({n} = "", no {name} lines) when
    both are empty, else only the lines with {n} or {name}, filled in."""
    def strings(v: Any) -> list[str]:
        if isinstance(v, str):
            return [v]
        if isinstance(v, Mapping):
            v = list(v.values())
        if isinstance(v, (tuple, list)):
            return [x for item in v for x in strings(item)]
        return []

    g = vars(phrases)
    rest = sorted(k for k in g if CANNED_NAME.search(k) and k not in CANNED_FIRST)
    raw = [*strings([g[k] for k in CANNED_FIRST]), *CANNED_INLINE, *strings([g[k] for k in rest])]
    named = bool(n or name)
    out: list[str] = []
    for line in raw:
        try:
            fields = {f for _, f, _, _ in string.Formatter().parse(line) if f is not None}
        except ValueError:
            continue
        if not fields <= {"n", "name"} or ("name" in fields and not name) or (named and not fields):
            continue
        said = line.format(n=n, name=name) if fields else line
        if said not in out:
            out.append(said)
    return out


def speech_out(
    hub: Any,
    mode: str,
    kokoro_voice: str,
    say: str = SAY,
    kokoro_dir: Path | None = None,
    listing: Callable[[], str] | None = None,
) -> tuple[Any, str]:
    """(the voice that speaks Roberto's lines, or None for the browser's; the
    start-up line). auto: Kokoro if kokoro_onnx imports, both model files
    exist and a warm-up synthesis works, else macOS say, else the browser.
    kokoro and say refuse to start without theirs; browser is the page's voice."""
    import subprocess

    from mac import tts as KT  # noqa: N812

    if mode == "browser":
        return None, "speech out: the browser's voice (--tts browser)"
    has_say = Path(say).exists()

    def mac_voice_name() -> str | None:
        out = listing() if listing else subprocess.run([say, "-v", "?"], capture_output=True, text=True, check=False).stdout
        return mac_voice(out)

    why = ""
    if mode in ("auto", "kokoro"):
        d = kokoro_dir or KT.kokoro_dir()
        why = KT.missing(d)
        if not why:
            try:
                synth = KT.kokoro_engine(d, kokoro_voice)
                synth(KOKORO_WARM_UP)
            except Exception as e:
                why = f"warm-up failed ({type(e).__name__}: {e})"
        if not why:
            fallback = None
            if has_say:
                name = mac_voice_name()

                def fallback(text: str) -> list[str]:
                    return say_command(name, text, say)

            threads = getattr(synth, "threads", None)
            model = str(getattr(synth, "model", KT.MODEL_FILE))
            where = KT.shown(d) + f", {model}" + (f", {threads} threads" if threads else "")
            size = (d / model).stat().st_size if (d / model).is_file() else 0
            # a new model file under the same name, or a new kokoro-onnx, is a new cache
            cache = KT.SpeechCache(KT.cache_dir(d), f"{model}:{size}:kokoro-onnx {KT.engine_version()}")
            voice = KokoroVoice(hub, synth, kokoro_voice, fallback=fallback, warm=KOKORO_WARM_UP, cache=cache)
            return voice, f"speech out: kokoro {kokoro_voice} ({where})"
        if mode == "kokoro":
            raise SystemExit(f"--tts kokoro: {why} (check the local Kokoro model files)")
    if has_say:
        mac = MacVoice(hub, mac_voice_name())
        note = f"kokoro: {why}" if why else "--tts say"
        return mac, f"speech out: macOS say, {mac.voice or 'the system voice'} ({note})"
    if mode == "say":
        raise SystemExit(f"--tts say needs macOS ({say})")
    return None, f"speech out: the browser's voice (kokoro: {why}; say: no {say})"


def stop_lab_whisper(env: Any = os.environ, kill: Callable[[int, int], None] = os.kill) -> None:
    """The whisper-server lab_start.py started and handed over (HRI_WHISPER_PID)
    is stopped when the runner ends."""
    import contextlib
    import signal

    pid = str(env.get("HRI_WHISPER_PID", ""))
    if pid.isdigit():
        with contextlib.suppress(OSError):  # already gone
            kill(int(pid), signal.SIGTERM)


def tts_mode(a: argparse.Namespace) -> str:
    """--tts, with --mac-say as the old spelling of --tts say."""
    if a.mac_say and a.tts not in ("auto", "say"):
        raise SystemExit(f"--mac-say is --tts say: drop one of --mac-say and --tts {a.tts}")
    return "say" if a.mac_say else str(a.tts)


def speak_on_mac(hub: Any, voice: Any) -> None:
    """Every Roberto line said through the hub is also spoken by the Mac."""
    say = hub.say

    def say_and_speak(text: str, emotion: str | None = None, who: str = "roberto") -> None:
        if who == "roberto" and getattr(voice, "defers_text", False):
            # Kokoro needs a moment to synthesise: the line shows when it is heard.
            t0 = time.monotonic()

            def start() -> None:
                say(text, emotion=emotion, who=who)
                if (heard := getattr(voice, "on_heard", None)) is not None:  # [turn timing]
                    heard(text, (time.monotonic() - t0) * 1000)

            voice.speak(text, on_start=start)
            return
        say(text, emotion=emotion, who=who)
        if who == "roberto":
            voice.speak(text)

    hub.say = say_and_speak
