"""Roberto's Tic-Tac-Toe Arena: a small web UI for the game.

The game thread talks to the browser through a :class:`Hub`. It publishes
state (board, phase, emotion, dialogue...) and annotated camera frames; the
browser sends commands back (new game, confirm move, manual overrides), which
the game thread pulls with :meth:`Hub.next_command`.

Routes (see :func:`create_app`):

    GET /            the voice box (static/voicebox.html): Roberto's voice and
                     ears for the player, a full-screen waveform, no camera
    GET /operator    the game page (static/index.html), the operator's view
    GET /play        the same page in show mode
    GET /static/voice.js   speech, mute window, echo filter, mic (both pages)
    GET /state       the state as JSON
    GET /video_feed  MJPEG of the latest annotated frame
    WS  /ws          state pushes out (and {"speech_level": x} while Kokoro
                     plays), commands in

Run ``python infra/web/server.py --demo`` to look at the UI with a fake game
and no robot or camera. The server binds 127.0.0.1 unless ``--host`` says
otherwise.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import copy
import json
import queue
import socket
import sys
import threading
import time
from collections.abc import AsyncIterator, Collection, Iterator
from pathlib import Path
from typing import Any
from urllib.parse import urlparse

from fastapi import FastAPI, Request, WebSocket, WebSocketDisconnect
from fastapi.responses import FileResponse, JSONResponse, StreamingResponse

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from core.speech_filter import VOICE_RESET, VOICE_STOP_ANYWHERE, VOICE_STOP_COMMAND

EMOTIONS = (
    "idle",
    "waiting",
    "thinking",
    "laughing",
    "caught_cheating",
    "celebrate",
    "sad",
    "happy",
    "mad",
    "confused",
    "surprised",
)
MARKS = ("", "X", "O")
SOCIAL_EVENTS = ("wave",)  # the browser's social mirror: webcam motion or the demo button
DIALOGUE_KEEP = 50
SAY_MAX = 200
CAMERA_FRESH_S = 3.0
FPS_CAP = 25.0
KEEPALIVE_S = 1.0  # resend the current frame this often if nothing new arrives

STATIC = Path(__file__).resolve().parent / "static"
COMMANDS_MAX = 256  # pending UI commands; the newest overflow is dropped
VOICE_MAX_BYTES = 2_000_000  # ~60 s of 16 kHz mono WAV; an utterance is a few s
VOICE_STALE_S = 8.0  # a transcription done later than this after its upload is dropped
_now = time.monotonic


def local_stt() -> Any:
    """mac/stt.py, the whisper.cpp client of the voice game (Unit 02's local
    chain), or None if it cannot be imported."""
    try:
        from mac import stt
    except ImportError:
        return None
    return stt


def default_state() -> dict[str, Any]:
    return {
        "board": [""] * 9,
        "phase": "idle",
        "turn": None,
        "emotion": "idle",
        "dialogue": [],
        "staging_ready": False,  # Square 1 has a black cube (older runners send only this)
        "staging": [],  # one bool per configured staging square: a black cube seen
        "next_square": None,  # the 1-based square the next pick comes from, None: no cube
        "winner": None,
        "winning_line": None,
        "arm": "no-arm",
        "message": "",
        "score": {"human": 0, "robot": 0, "draw": 0},
        "player_name": None,  # the remembered player (runner personalization)
        "difficulty": None,  # "easy" | "normal" | "hard"
        "hint_cell": None,  # the cell a hint suggests, highlighted until the person moves
        "board_moved": False,  # the board camera sees the board off its start-up place
        "tts": "browser",  # who speaks Roberto's lines: "browser", "mac" (say) or "kokoro" (--tts)
        "tts_voice": None,  # the macOS or Kokoro voice
        "speaking": False,  # say or Kokoro: the Mac is speaking now (mic mute, mouth)
        "speech_level": 0.0,  # Kokoro: his loudness now, 0..1 (publish_level, ~20 Hz)
        "camera": False,  # the board camera has published a frame in the last CAMERA_FRESH_S
        "person_debug": None,  # --person-debug: PersonReader.telemetry(), shown on /operator only
        "seq": 0,
    }


class _Waiters:
    """asyncio.Events, each owned by an event loop, woken from any thread."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._items: set[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = set()

    def add(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Event]:
        item = (asyncio.get_running_loop(), asyncio.Event())
        with self._lock:
            self._items.add(item)
        return item

    def remove(self, item: tuple[asyncio.AbstractEventLoop, asyncio.Event]) -> None:
        with self._lock:
            self._items.discard(item)

    def notify(self) -> None:
        with self._lock:
            items = list(self._items)
        for loop, event in items:
            with contextlib.suppress(RuntimeError):  # loop already closed
                loop.call_soon_threadsafe(event.set)


class Hub:
    """Thread-safe bridge between the game thread and the web server."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._state = default_state()
        self._commands: queue.Queue[dict[str, Any]] = queue.Queue(COMMANDS_MAX)
        self._urgent_slots: dict[str, tuple[int, dict[str, Any]]] = {}  # a full queue: one stop, one reset
        self._urgent_seq = 0
        self._dropped_at = float("-inf")
        self._frame: bytes | None = None
        self._frame_seq = 0
        self._frame_time = float("-inf")
        self._frame_cond = threading.Condition()
        self._state_waiters = _Waiters()
        self._frame_waiters = _Waiters()
        self._level_seq = 0

    # -- game thread side -------------------------------------------------

    def publish_state(self, **fields: Any) -> None:
        """Merge ``fields`` into the state, bump ``seq`` and wake the websockets."""
        fields.pop("seq", None)
        if "emotion" in fields and fields["emotion"] not in EMOTIONS:
            raise ValueError(f"unknown emotion {fields['emotion']!r}")
        with self._lock:
            self._state.update(copy.deepcopy(fields))
            self._state["seq"] += 1
        self._state_waiters.notify()

    def publish_level(self, level: float) -> None:
        """Set ``speech_level`` (clamped to 0..1, two decimals) without bumping
        ``seq``: the websockets get only ``{"speech_level": x}``, not the state."""
        with self._lock:
            self._state["speech_level"] = round(min(1.0, max(0.0, float(level))), 2)
            self._level_seq += 1
        self._state_waiters.notify()

    def level(self) -> tuple[int, float]:
        """(how many levels were published, the latest)."""
        with self._lock:
            return self._level_seq, float(self._state["speech_level"])

    def say(self, text: str, emotion: str | None = None, who: str = "roberto") -> None:
        """Append a line to the dialogue (last 50 kept), optionally set the emotion."""
        if emotion is not None and emotion not in EMOTIONS:
            raise ValueError(f"unknown emotion {emotion!r}")
        with self._lock:
            dialogue = self._state["dialogue"]
            dialogue.append({"who": who, "text": str(text), "t": time.time()})
            del dialogue[:-DIALOGUE_KEEP]
            if emotion is not None:
                self._state["emotion"] = emotion
            self._state["seq"] += 1
        self._state_waiters.notify()

    def publish_frame(self, jpeg: bytes) -> None:
        """Set the latest annotated JPEG served on /video_feed."""
        with self._frame_cond:
            self._frame = bytes(jpeg)
            self._frame_seq += 1
            self._frame_time = time.monotonic()
            self._frame_cond.notify_all()
        self._frame_waiters.notify()

    def state(self) -> dict[str, Any]:
        """A deep copy of the current state."""
        with self._lock:
            st = copy.deepcopy(self._state)
        st["camera"] = time.monotonic() - self._frame_time < CAMERA_FRESH_S
        return st

    def next_command(self, timeout: float = 0.0) -> dict[str, Any] | None:
        """The pending stop or reset held outside a full queue (oldest first), else
        the oldest queued command; None if none arrives in ``timeout`` s."""
        end = time.monotonic() + max(0.0, timeout or 0.0)
        while True:
            with self._lock:
                if self._urgent_slots:
                    kind = min(self._urgent_slots, key=lambda k: self._urgent_slots[k][0])
                    return self._urgent_slots.pop(kind)[1]
            try:
                return self._commands.get_nowait()
            except queue.Empty:
                pass
            if (left := end - time.monotonic()) <= 0:
                return None
            time.sleep(min(left, 0.01))

    # -- web server side --------------------------------------------------
    def put_command(self, cmd: dict[str, Any]) -> None:
        """Queue a UI command. A full queue drops the newest, except a stop or an
        arm reset: each has one slot outside the queue (a newer one replaces it)
        and next_command hands those out first."""
        try:
            self._commands.put_nowait(cmd)
            return
        except queue.Full:
            pass
        if (kind := _urgent(cmd)) is not None:
            with self._lock:
                self._urgent_seq += 1
                self._urgent_slots[kind] = (self._urgent_seq, cmd)
            return
        now = time.monotonic()
        if now - self._dropped_at >= 1.0:
            self._dropped_at = now
            print(f"web: command queue full, dropping {cmd.get('cmd')}", file=sys.stderr)
    def seq(self) -> int:
        with self._lock:
            return int(self._state["seq"])

    def frame(self) -> tuple[int, bytes | None]:
        with self._frame_cond:
            return self._frame_seq, self._frame

    def wait_frame(self, last_seq: int, timeout: float) -> tuple[int, bytes | None]:
        """Block (threads) until a frame newer than ``last_seq`` or ``timeout``."""
        with self._frame_cond:
            self._frame_cond.wait_for(lambda: self._frame_seq != last_seq, timeout)
            return self._frame_seq, self._frame


def _urgent(cmd: dict[str, Any]) -> str | None:
    """"reset" or "stop" for a command that must not be lost, else None."""
    if cmd.get("cmd") == "reset_arm":
        return "reset"
    if cmd.get("cmd") in ("voice", "say"):
        t = " ".join(str(cmd.get("text", "")).lower().split())
        if VOICE_STOP_ANYWHERE.search(t) or VOICE_STOP_COMMAND.search(t):
            return "stop"
        if VOICE_RESET.search(t):
            return "reset"
    return None


def validate_command(msg: Any) -> dict[str, Any]:
    """The command as a clean dict, or ValueError with a reason for the UI."""
    if not isinstance(msg, dict):
        raise ValueError("command must be a JSON object")
    cmd = msg.get("cmd", msg.get("type"))  # {"type": "voice"} as well
    if cmd in ("new_game", "confirm_move", "reset_arm", "new_player", "board_clear"):
        return {"cmd": cmd}
    if cmd == "set_cell":
        cell = msg.get("cell")
        if isinstance(cell, bool) or not isinstance(cell, int) or not 0 <= cell <= 8:
            raise ValueError("set_cell: cell must be an integer 0..8")
        mark = msg.get("mark")
        if mark not in MARKS:
            raise ValueError('set_cell: mark must be "", "X" or "O"')
        return {"cmd": "set_cell", "cell": cell, "mark": mark}
    if cmd == "say":
        text = msg.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("say: text must be a non-empty string")
        if len(text) > SAY_MAX:
            raise ValueError(f"say: text longer than {SAY_MAX} characters")
        return {"cmd": "say", "text": text.strip()}
    if cmd == "voice":
        # The browser's speech recognition: what the person said aloud.
        text = msg.get("text")
        if not isinstance(text, str) or not text.strip():
            raise ValueError("voice: text must be a non-empty string")
        return {"cmd": "voice", "text": text.strip()[:SAY_MAX]}
    if cmd == "social":
        event = msg.get("event")
        if event not in SOCIAL_EVENTS:
            raise ValueError(f"social: event must be one of {', '.join(SOCIAL_EVENTS)}")
        return {"cmd": "social", "event": event}
    raise ValueError(f"unknown command {cmd!r}")


_placeholder: bytes | None = None


def placeholder_jpeg() -> bytes:
    """A small dark 'no frame yet' JPEG, made once."""
    global _placeholder
    if _placeholder is None:
        import cv2
        import numpy as np

        img = np.full((360, 640, 3), (40, 28, 22), np.uint8)
        for x in range(0, 640, 32):
            cv2.line(img, (x, 0), (x, 359), (58, 42, 34), 1)
        for y in range(0, 360, 32):
            cv2.line(img, (0, y), (639, y), (58, 42, 34), 1)
        font = cv2.FONT_HERSHEY_SIMPLEX
        cv2.putText(
            img,
            "NO CAMERA FRAME YET",
            (140, 175),
            font,
            0.95,
            (90, 200, 240),
            2,
            cv2.LINE_AA,
        )
        cv2.putText(
            img,
            "Roberto is waiting for his eyes",
            (170, 215),
            font,
            0.6,
            (170, 170, 170),
            1,
            cv2.LINE_AA,
        )
        ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            raise RuntimeError("cv2.imencode failed for the placeholder")
        _placeholder = buf.tobytes()
    return _placeholder


def _mjpeg_part(jpeg: bytes) -> bytes:
    return (
        b"--frame\r\nContent-Type: image/jpeg\r\nContent-Length: "
        + str(len(jpeg)).encode()
        + b"\r\n\r\n"
        + jpeg
        + b"\r\n"
    )


LOCAL_NAMES = frozenset({"localhost", "127.0.0.1", "::1"})
WILDCARDS = ("0.0.0.0", "::", "")


def _origin_key(url: str) -> tuple[str, str, int | None] | None:
    """(scheme, lowercase host, port) of an Origin or URL; None when malformed."""
    try:
        u = urlparse(url)
        name, port = u.hostname, u.port
    except ValueError:
        return None
    if not name or u.scheme not in ("http", "https"):
        return None
    return u.scheme, name.lower(), port if port is not None else (443 if u.scheme == "https" else 80)


def own_hosts() -> frozenset[str]:
    """This machine's hostname, its .local name and interface addresses. Computed once
    at start for a wildcard bind; never from request data."""
    names = set(LOCAL_NAMES)
    try:
        hn = socket.gethostname().lower()
        names |= {hn, f"{hn.split('.')[0]}.local"}
        names |= {str(a[4][0]).lower() for a in socket.getaddrinfo(hn, None)}
    except OSError:
        pass
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as sk:  # routes only, sends nothing
            sk.connect(("192.0.2.1", 9))
            names.add(sk.getsockname()[0])
    except OSError:
        pass
    return frozenset(names)


def origin_ok(
    origin: str | None,
    host: str,
    port: int | None = None,
    extra: Collection[str] = (),
    own: Collection[str] = (),
) -> bool:
    """A browser's Origin may drive the game: none (not a browser); localhost,
    127.0.0.1 or ::1, the ``--host`` value and, for a wildcard bind, this machine's
    own names (``own``), each only on the server's ``port``; or one of the
    ``--allow-origin`` URLs. The request's Host header is never trusted."""
    if origin is None:
        return True
    key = _origin_key(origin)
    if key is None:
        return False
    _, name, oport = key
    if any(key == k for e in extra if (k := _origin_key(e)) is not None):
        return True
    allowed = LOCAL_NAMES | {host.lower()}
    if host in WILDCARDS:
        allowed |= {n.lower() for n in own}
    return name in allowed and (port is None or oport == port)


def create_app(
    hub: Hub,
    max_frames: int | None = None,
    host: str = "127.0.0.1",
    port: int | None = None,
    allow_origins: Collection[str] = (),
    stopping: threading.Event | None = None,
) -> FastAPI:
    """The FastAPI app. ``max_frames`` (or ``?frames=N``) ends each MJPEG stream;
    ``host`` and ``port`` are the bind, ``allow_origins`` more Origins the pages may come from."""
    own = own_hosts() if host in WILDCARDS else frozenset()
    app = FastAPI(title="Roberto's Tic-Tac-Toe Arena", docs_url=None, redoc_url=None)

    @app.get("/", include_in_schema=False)
    async def voice_box() -> FileResponse:
        return FileResponse(STATIC / "voicebox.html", media_type="text/html")

    @app.get("/operator", include_in_schema=False)
    async def operator() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/static/voice.js", include_in_schema=False)
    async def voice_js() -> FileResponse:
        return FileResponse(STATIC / "voice.js", media_type="text/javascript")

    @app.get("/play", include_in_schema=False)
    async def play() -> FileResponse:
        return FileResponse(STATIC / "index.html", media_type="text/html")

    @app.get("/state")
    async def get_state() -> JSONResponse:
        return JSONResponse(hub.state())

    async def frame_stream(limit: int | None) -> AsyncIterator[bytes]:
        period = 1.0 / FPS_CAP
        item = hub._frame_waiters.add()
        _, event = item
        sent = 0
        last_seq = -1
        last_sent = 0.0
        try:
            while limit is None or sent < limit:
                if stopping is not None and stopping.is_set():
                    break
                event.clear()
                seq, jpeg = hub.frame()
                now = time.monotonic()
                if seq == last_seq and now - last_sent < KEEPALIVE_S:
                    # Nothing new: sleep until a frame arrives or keepalive time.
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(
                            event.wait(), KEEPALIVE_S - (now - last_sent)
                        )
                    continue
                wait = period - (now - last_sent)
                if wait > 0:
                    await asyncio.sleep(wait)
                    seq, jpeg = hub.frame()
                yield _mjpeg_part(jpeg if jpeg is not None else placeholder_jpeg())
                sent += 1
                last_seq = seq
                last_sent = time.monotonic()
        finally:
            hub._frame_waiters.remove(item)

    # Local speech: the page records an utterance as 16 kHz WAV and posts it;
    # whisper.cpp on this Mac transcribes it (mac/stt.py), else mlx-whisper or
    # faster-whisper in process, with the voice game's prompt, confidence gate
    # and junk list. Nothing leaves the Mac. The browser's Web Speech API
    # stays the fallback when this says no (engine None).
    @app.get("/voice")
    def voice_status() -> JSONResponse:
        stt = local_stt()
        engine = stt.engine() if stt else None
        return JSONResponse({"local": engine is not None, "engine": engine})

    @app.post("/voice")
    async def voice(request: Request) -> JSONResponse:
        if not origin_ok(request.headers.get("origin"), host, port, allow_origins, own):
            return JSONResponse({"error": "origin not allowed"}, status_code=403)
        stt = local_stt()
        body = await request.body()
        arrived = _now()
        if len(body) > VOICE_MAX_BYTES:
            return JSONResponse({"error": "audio too long"}, status_code=413)
        if not body.startswith(b"RIFF") or body[8:12] != b"WAVE":
            return JSONResponse({"error": "send a WAV file"}, status_code=415)
        if stt is None:
            return JSONResponse({"error": "local speech not available"}, status_code=503)
        try:
            wav = stt.as_16k(body)  # 16 kHz mono 16-bit, as whisper-server takes it
        except ValueError as e:  # stt.UnreadableWavError 400, stt.UnsupportedWavError 415
            from mac.stt import UnreadableWavError

            code = 400 if isinstance(e, UnreadableWavError) else 415
            return JSONResponse({"error": str(e)}, status_code=code)
        try:
            text, lp, engine = await asyncio.to_thread(stt.transcribe_any, wav)
        except OSError as e:
            return JSONResponse(
                {"error": f"local speech not available: {e}"}, status_code=503
            )
        late = _now() - arrived
        if late > VOICE_STALE_S:  # the person has moved on: the page ignores it
            return JSONResponse({"text": "", "stale": True, "accepted": False,
                                 "why": f"stale ({late:.1f} s)", "engine": engine})  # fmt: skip
        why = stt.judge(text, lp)
        # Not queued here: the page drops Roberto's own voice (isEcho) and then
        # sends {"cmd": "voice"} over /ws, the same path as the Web Speech API.
        return JSONResponse(
            {"text": text, "logprob": round(lp, 3), "accepted": not why, "why": why, "engine": engine,
             "stt_ms": round(late * 1000)}  # the runner's [turn timing]
        )

    @app.get("/video_feed")
    async def video_feed(frames: int | None = None) -> StreamingResponse:
        limit = frames if frames is not None else max_frames
        if limit is not None and limit < 1:
            limit = 1
        return StreamingResponse(
            frame_stream(limit),
            media_type="multipart/x-mixed-replace; boundary=frame",
            headers={"Cache-Control": "no-cache, no-store", "Pragma": "no-cache"},
        )

    @app.websocket("/ws")
    async def ws_endpoint(ws: WebSocket) -> None:
        if not origin_ok(ws.headers.get("origin"), host, port, allow_origins, own):
            await ws.close(code=1008)
            return
        await ws.accept()
        send_lock = asyncio.Lock()

        async def send(obj: dict[str, Any]) -> None:
            async with send_lock:
                await ws.send_text(json.dumps(obj))

        async def pusher() -> None:
            item = hub._state_waiters.add()
            _, event = item
            last = last_level = -1
            try:
                while True:
                    event.clear()
                    if hub.seq() != last:
                        last_level = hub.level()[0]  # the state carries the level too
                        state = hub.state()
                        last = state["seq"]
                        await send(state)
                    elif (lv := hub.level())[0] != last_level:
                        last_level = lv[0]
                        await send({"speech_level": lv[1]})
                    with contextlib.suppress(TimeoutError):
                        await asyncio.wait_for(event.wait(), 1.0)
            finally:
                hub._state_waiters.remove(item)

        push = asyncio.create_task(pusher())
        try:
            while True:
                raw = await ws.receive_text()
                try:
                    cmd = validate_command(json.loads(raw))
                except json.JSONDecodeError:
                    await send({"error": "not valid JSON"})
                    continue
                except ValueError as exc:
                    await send({"error": str(exc)})
                    continue
                hub.put_command(cmd)
                await send({"ok": cmd["cmd"]})
        except WebSocketDisconnect:
            pass
        finally:
            push.cancel()
            with contextlib.suppress(asyncio.CancelledError, Exception):
                await push

    return app


@contextlib.contextmanager
def serve(
    hub: Hub, host: str = "127.0.0.1", port: int = 8000, allow_origins: Collection[str] = ()
) -> Iterator[None]:
    """Close browser connections before Python tears down the event loop."""
    import uvicorn

    stopping = threading.Event()
    app = create_app(hub, host=host, port=port, allow_origins=allow_origins, stopping=stopping)
    config = uvicorn.Config(app, host=host, port=port, log_level="warning", timeout_graceful_shutdown=3)
    server = uvicorn.Server(config)
    thread = threading.Thread(target=server.run, name="roberto-web", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopping.set()
        server.should_exit = True
        thread.join(timeout=5)


# -- demo mode -------------------------------------------------------------

_LINES = [
    (
        "idle",
        "Hello human. I am Roberto. I have trained for this moment for 0.4 seconds.",
    ),
    ("waiting", "Your move. Put an X on the board. I will be very patient. Mostly."),
    ("thinking", "Hmm. Calculating. Recalculating. Pretending to calculate."),
    ("laughing", "Ha ha! You did not see that coming, did you?"),
    ("caught_cheating", "Wait. That square had MY cube a second ago!"),
    ("happy", "This is going well. For me."),
    ("sad", "Oh. A draw. I will now stare at the wall for a bit."),
    ("celebrate", "Three in a row! Roberto wins! Beep boop!"),
]

_LINES_WIN = [
    (0, 4, 8),
    (2, 4, 6),
    (0, 1, 2),
    (3, 4, 5),
    (6, 7, 8),
    (0, 3, 6),
    (1, 4, 7),
    (2, 5, 8),
]


def _demo_frame(board: list[str], tick: int, staging_ready: bool) -> bytes:
    import cv2
    import numpy as np

    base = np.full((360, 640, 3), (52, 60, 66), np.uint8)
    noise = np.random.default_rng(tick).integers(0, 10, base.shape, dtype=np.uint8)
    img = cv2.add(base, noise)
    ox, oy, s = 200, 50, 86
    cv2.rectangle(
        img, (ox - 10, oy - 10), (ox + 3 * s + 10, oy + 3 * s + 10), (225, 225, 225), -1
    )
    for i in range(1, 3):
        cv2.line(img, (ox + i * s, oy), (ox + i * s, oy + 3 * s), (30, 30, 30), 3)
        cv2.line(img, (ox, oy + i * s), (ox + 3 * s, oy + i * s), (30, 30, 30), 3)
    for i, mark in enumerate(board):
        cx, cy = ox + (i % 3) * s + s // 2, oy + (i // 3) * s + s // 2
        if mark == "X":
            cv2.line(img, (cx - 24, cy - 24), (cx + 24, cy + 24), (60, 60, 220), 7)
            cv2.line(img, (cx + 24, cy - 24), (cx - 24, cy + 24), (60, 60, 220), 7)
        elif mark == "O":
            cv2.rectangle(
                img, (cx - 22, cy - 22), (cx + 22, cy + 22), (200, 160, 40), -1
            )
        cv2.rectangle(
            img,
            (ox + (i % 3) * s + 4, oy + (i // 3) * s + 4),
            (ox + (i % 3) * s + s - 4, oy + (i // 3) * s + s - 4),
            (80, 220, 80),
            1,
        )
    colour = (80, 220, 80) if staging_ready else (60, 60, 230)
    cv2.rectangle(img, (40, 140), (130, 230), colour, 2)
    if staging_ready:
        cv2.rectangle(img, (65, 165), (105, 205), (200, 160, 40), -1)
    cv2.putText(
        img, "SQ1", (62, 132), cv2.FONT_HERSHEY_SIMPLEX, 0.5, colour, 1, cv2.LINE_AA
    )
    cv2.putText(
        img,
        f"DEMO  t={tick:05d}",
        (10, 350),
        cv2.FONT_HERSHEY_SIMPLEX,
        0.45,
        (200, 200, 200),
        1,
        cv2.LINE_AA,
    )
    _, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 75])
    return buf.tobytes()


def run_demo(hub: Hub, stop: threading.Event) -> None:
    """A fake game that cycles boards, emotions and lines, and obeys commands."""
    import random

    rng = random.Random(7)
    board = [""] * 9
    score = {"human": 0, "robot": 0, "draw": 0}
    step = 0
    tick = 0
    hub.publish_state(
        arm="sim", phase="idle", message="Demo mode: no robot, no camera."
    )
    next_step = time.monotonic()
    while not stop.is_set():
        cmd = hub.next_command(timeout=0.1)
        if cmd is not None:
            name = cmd["cmd"]
            if name == "new_game":
                board = [""] * 9
                step = 0
                hub.publish_state(
                    board=board,
                    winner=None,
                    winning_line=None,
                    phase="human",
                    turn="human",
                    message="New game.",
                )
                hub.say("Fresh board. I like my chances.", "happy")
            elif name == "set_cell":
                board[cmd["cell"]] = cmd["mark"]
                hub.publish_state(
                    board=board, message=f"Cell {cmd['cell']} overridden."
                )
                hub.say("Oh. I misread that. My lenses are smudged.", "sad")
            elif name == "say":
                hub.say(cmd["text"], who="human")
                hub.say(f"You said: {cmd['text']}. Fascinating.", "thinking")
            elif name == "voice":
                hub.say(cmd["text"], who="human")
                hub.say("I heard you! (demo mode)", "happy")
            elif name == "social":
                hub.say("Hey there!", "happy")
            elif name == "confirm_move":
                hub.publish_state(phase="verify", message="Move confirmed.")
            elif name == "reset_arm":
                hub.publish_state(arm="sim", message="Arm reset.")
            elif name == "new_player":
                hub.publish_state(player_name=None, message="New player.")
                hub.say("New player! What's your name?", "happy")
            elif name == "board_clear":
                board = [""] * 9
                hub.publish_state(board=board, message="Board is clear.")
        tick += 1
        if tick % 3 == 0:
            hub.publish_frame(_demo_frame(board, tick, step % 3 != 0))
        if time.monotonic() < next_step:
            continue
        next_step = time.monotonic() + 3.5
        emotion, line = _LINES[step % len(_LINES)]
        empties = [i for i, m in enumerate(board) if not m]
        winner = None
        line_cells = None
        if empties:
            board[rng.choice(empties)] = "X" if step % 2 == 0 else "O"
        else:
            board = [""] * 9
        if emotion == "celebrate":
            line_cells = list(rng.choice(_LINES_WIN))
            for c in line_cells:
                board[c] = "O"
            winner = "O"
            score["robot"] += 1
        elif emotion == "sad":
            winner = "draw"
            score["draw"] += 1
        phase = {
            "waiting": "waiting_cube",
            "thinking": "robot",
            "celebrate": "over",
            "sad": "over",
        }.get(emotion, "human")
        hub.publish_state(
            board=board,
            phase=phase,
            turn="robot"
            if phase == "robot"
            else ("human" if phase == "human" else None),
            winner=winner,
            winning_line=line_cells,
            staging_ready=step % 3 != 0,
            staging=[step % 3 != 0, step % 2 == 0, False],
            next_square=1 if step % 3 != 0 else (2 if step % 2 == 0 else None),
            arm="moving" if phase == "robot" else "sim",
            score=score,
        )
        hub.say(line, emotion)
        if winner is not None:
            board = [""] * 9
        step += 1


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--host", default="127.0.0.1", help="bind address (default 127.0.0.1)"
    )
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--allow-origin",
        action="append",
        default=[],
        metavar="URL",
        help="also accept this browser Origin, e.g. http://tablet.lan:8000 (repeatable); "
        "default: localhost, --host and, for a wildcard bind, this machine's own names, on --port",
    )
    parser.add_argument(
        "--demo", action="store_true", help="run a fake game, no robot or camera"
    )
    args = parser.parse_args(argv)

    import uvicorn

    hub = Hub()
    stop = threading.Event()
    if args.demo:
        threading.Thread(
            target=run_demo, args=(hub, stop), name="demo-game", daemon=True
        ).start()
    print(f"Roberto's voice box on http://{args.host}:{args.port}/ , the game page on /operator")
    try:
        uvicorn.run(
            create_app(hub, host=args.host, port=args.port, allow_origins=args.allow_origin),
            host=args.host, port=args.port, log_level="warning",
        )
    finally:
        stop.set()


if __name__ == "__main__":
    main()
