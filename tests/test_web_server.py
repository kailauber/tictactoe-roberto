"""infra/web/server.py: the Hub, the HTTP routes, the websocket and the MJPEG feed."""

from __future__ import annotations

import re
import sys
import threading
from pathlib import Path
from typing import Any

import pytest
from fastapi.testclient import TestClient
from web.server import EMOTIONS, Hub, create_app, placeholder_jpeg

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def hub() -> Hub:
    return Hub()


@pytest.fixture
def client(hub: Hub) -> TestClient:
    return TestClient(create_app(hub))


# -- Hub ---------------------------------------------------------------------


def test_play_page_is_the_same_page(client: TestClient) -> None:
    r = client.get("/play")
    assert r.status_code == 200 and r.text == client.get("/operator").text
    assert 'id="guide"' in r.text and 'id="help"' in r.text


def test_camera_flag_follows_frames(hub: Hub) -> None:
    assert hub.state()["camera"] is False
    hub.publish_frame(b"\xff\xd8x")
    assert hub.state()["camera"] is True


def test_default_state(hub: Hub) -> None:
    s = hub.state()
    assert s["board"] == [""] * 9
    assert s["emotion"] == "idle" and s["emotion"] in EMOTIONS
    assert s["score"] == {"human": 0, "robot": 0, "draw": 0}
    assert s["winner"] is None and s["winning_line"] is None
    assert s["seq"] == 0
    for key in ("phase", "turn", "dialogue", "staging_ready", "arm", "message"):
        assert key in s
    assert s["player_name"] is None and s["difficulty"] is None
    assert s["board_moved"] is False
    assert s["staging"] == [] and s["next_square"] is None
    assert s["person_debug"] is None


def test_page_shows_a_moved_board() -> None:
    html = (Path(__file__).resolve().parents[1] / "infra/web/static/index.html").read_text()
    assert "s.board_moved ?" in html


def test_publish_merges_and_bumps_seq(hub: Hub) -> None:
    hub.publish_state(phase="human", turn="human")
    hub.publish_state(board=["X"] + [""] * 8)
    s = hub.state()
    assert s["phase"] == "human" and s["turn"] == "human"
    assert s["board"][0] == "X"
    assert s["seq"] == 2


def test_state_is_a_deep_copy(hub: Hub) -> None:
    board = [""] * 9
    hub.publish_state(board=board)
    board[0] = "X"  # caller's list must not leak in
    s = hub.state()
    s["board"][1] = "O"
    s["score"]["human"] = 99
    assert hub.state()["board"] == [""] * 9
    assert hub.state()["score"]["human"] == 0


def test_say_appends_sets_emotion_and_caps(hub: Hub) -> None:
    hub.say("hello", emotion="happy")
    s = hub.state()
    assert s["emotion"] == "happy"
    assert s["dialogue"][-1]["who"] == "roberto"
    assert s["dialogue"][-1]["text"] == "hello"
    assert isinstance(s["dialogue"][-1]["t"], float)
    for i in range(60):
        hub.say(f"line {i}", who="human")
    s = hub.state()
    assert len(s["dialogue"]) == 50
    assert s["dialogue"][-1]["text"] == "line 59"
    assert s["emotion"] == "happy"  # unchanged without an emotion


def test_unknown_emotion_rejected(hub: Hub) -> None:
    with pytest.raises(ValueError):
        hub.publish_state(emotion="angry")
    with pytest.raises(ValueError):
        hub.say("x", emotion="angry")


def test_concurrent_publishers(hub: Hub) -> None:
    def work() -> None:
        for _ in range(200):
            hub.publish_state(message="m")
            hub.say("s")

    threads = [threading.Thread(target=work) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    s = hub.state()
    assert s["seq"] == 4 * 200 * 2
    assert len(s["dialogue"]) == 50


def test_next_command_fifo(hub: Hub) -> None:
    assert hub.next_command() is None
    assert hub.next_command(timeout=0.01) is None
    hub.put_command({"cmd": "new_game"})
    hub.put_command({"cmd": "reset_arm"})
    assert hub.next_command() == {"cmd": "new_game"}
    assert hub.next_command(timeout=0.1) == {"cmd": "reset_arm"}


# -- HTTP --------------------------------------------------------------------


def test_index_html(client: TestClient) -> None:
    r = client.get("/operator")
    assert r.status_code == 200
    assert "text/html" in r.headers["content-type"]
    assert "Roberto" in r.text
    assert "/video_feed" in r.text and "/ws" in r.text
    assert "http://" not in r.text and "https://" not in r.text  # no CDNs


def test_get_state(client: TestClient, hub: Hub) -> None:
    hub.publish_state(phase="robot", winner="O", winning_line=[0, 4, 8])
    r = client.get("/state")
    assert r.status_code == 200
    body = r.json()
    assert body["phase"] == "robot"
    assert body["winning_line"] == [0, 4, 8]
    assert body["seq"] == 1


def _read_feed(client: TestClient, frames: int) -> tuple[str, bytes]:
    with client.stream("GET", f"/video_feed?frames={frames}") as r:
        assert r.status_code == 200
        return r.headers["content-type"], r.read()


def _jpegs(body: bytes) -> list[bytes]:
    parts = []
    for chunk in body.split(b"--frame\r\n")[1:]:
        _head, _, rest = chunk.partition(b"\r\n\r\n")
        parts.append(rest.removesuffix(b"\r\n"))
    return parts


def test_video_feed_placeholder(client: TestClient) -> None:
    ctype, body = _read_feed(client, 1)
    assert ctype.startswith("multipart/x-mixed-replace")
    assert "boundary=frame" in ctype
    jpegs = _jpegs(body)
    assert len(jpegs) == 1
    assert jpegs[0][:2] == b"\xff\xd8"
    assert jpegs[0] == placeholder_jpeg()


def test_video_stream_ends_on_shutdown(hub: Hub, monkeypatch) -> None:
    stopping = threading.Event()
    frame = hub.frame

    def last_frame():
        stopping.set()
        return frame()

    monkeypatch.setattr(hub, "frame", last_frame)
    with TestClient(create_app(hub, stopping=stopping)) as client:
        _, body = _read_feed(client, 2)
    assert len(_jpegs(body)) == 1


def test_video_feed_published_frame(client: TestClient, hub: Hub) -> None:
    import cv2
    import numpy as np

    ok, buf = cv2.imencode(".jpg", np.zeros((8, 8, 3), np.uint8))
    assert ok
    jpeg = buf.tobytes()
    hub.publish_frame(jpeg)
    _, body = _read_feed(client, 1)
    jpegs = _jpegs(body)
    assert jpegs == [jpeg]
    assert b"Content-Type: image/jpeg" in body


def test_video_feed_streams_new_frames(hub: Hub) -> None:
    client = TestClient(create_app(hub, max_frames=2))
    hub.publish_frame(b"\xff\xd8first\xff\xd9")

    def later() -> None:
        hub.publish_frame(b"\xff\xd8second\xff\xd9")

    timer = threading.Timer(0.1, later)
    timer.start()
    with client.stream("GET", "/video_feed") as r:
        body = r.read()
    timer.join()
    jpegs = _jpegs(body)
    assert jpegs[0] == b"\xff\xd8first\xff\xd9"
    assert jpegs[1] == b"\xff\xd8second\xff\xd9"


# -- WebSocket ---------------------------------------------------------------


def test_ws_initial_state_and_update(client: TestClient, hub: Hub) -> None:
    hub.publish_state(phase="human")
    with client.websocket_connect("/ws") as ws:
        first = ws.receive_json()
        assert first["phase"] == "human"
        assert first["seq"] == 1
        hub.publish_state(board=["X"] + [""] * 8, emotion="thinking")
        update = ws.receive_json()
        assert update["seq"] == 2
        assert update["board"][0] == "X"
        assert update["emotion"] == "thinking"
        hub.say("my move", emotion="happy")
        said = ws.receive_json()
        assert said["dialogue"][-1]["text"] == "my move"


def test_speech_level_is_published_without_a_state_bump(hub: Hub) -> None:
    assert hub.state()["speech_level"] == 0.0
    hub.publish_level(0.4567)
    assert hub.state()["speech_level"] == 0.46 and hub.seq() == 0  # no full-state push
    hub.publish_level(3.0)
    assert hub.state()["speech_level"] == 1.0
    hub.publish_level(-1.0)
    assert hub.state()["speech_level"] == 0.0


def test_ws_sends_the_speech_level_as_a_small_message(client: TestClient, hub: Hub) -> None:
    """~20 a second while Kokoro plays: never the whole state (dialogue and all)."""
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        hub.publish_level(0.42)
        assert ws.receive_json() == {"speech_level": 0.42}
        hub.publish_level(0.42)  # the same value again is sent again: the page sees it is fresh
        assert ws.receive_json() == {"speech_level": 0.42}
        hub.publish_state(speaking=False)
        full = ws.receive_json()
        assert full["speaking"] is False and full["speech_level"] == 0.42


VALID: list[dict[str, Any]] = [
    {"cmd": "new_game"},
    {"cmd": "confirm_move"},
    {"cmd": "reset_arm"},
    {"cmd": "new_player"},
    {"cmd": "board_clear"},
    {"cmd": "set_cell", "cell": 0, "mark": "X"},
    {"cmd": "set_cell", "cell": 8, "mark": ""},
    {"cmd": "set_cell", "cell": 4, "mark": "O"},
    {"cmd": "say", "text": "hello Roberto"},
]


def test_ws_valid_commands_queued(client: TestClient, hub: Hub) -> None:
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()  # initial state
        for cmd in VALID:
            ws.send_json(cmd)
            assert ws.receive_json() == {"ok": cmd["cmd"]}
    got = []
    while (c := hub.next_command(timeout=0.5)) is not None:
        got.append(c)
    assert got == VALID


INVALID = [
    {"cmd": "set_cell", "cell": 9, "mark": "X"},
    {"cmd": "set_cell", "cell": -1, "mark": "X"},
    {"cmd": "set_cell", "cell": "3", "mark": "X"},
    {"cmd": "set_cell", "cell": True, "mark": "X"},
    {"cmd": "set_cell", "cell": 3, "mark": "x"},
    {"cmd": "set_cell", "cell": 3, "mark": "Z"},
    {"cmd": "set_cell", "cell": 3},
    {"cmd": "launch_missiles"},
    {"nope": 1},
    {"cmd": "say", "text": "a" * 201},
    {"cmd": "say", "text": "   "},
    {"cmd": "say", "text": 42},
    [1, 2, 3],
]


def test_ws_invalid_commands_rejected(client: TestClient, hub: Hub) -> None:
    with client.websocket_connect("/ws") as ws:
        ws.receive_json()
        for cmd in INVALID:
            ws.send_json(cmd)
            reply = ws.receive_json()
            assert "error" in reply, cmd
        ws.send_text("{not json")
        assert "error" in ws.receive_json()
        ws.send_json({"cmd": "say", "text": "a" * 200})  # the limit itself is fine
        assert ws.receive_json() == {"ok": "say"}
    assert hub.next_command() == {"cmd": "say", "text": "a" * 200}
    assert hub.next_command() is None


def test_board_clear_needs_no_other_field() -> None:
    from web.server import validate_command

    assert validate_command({"cmd": "board_clear"}) == {"cmd": "board_clear"}
    assert validate_command({"cmd": "board_clear", "cell": 3}) == {"cmd": "board_clear"}


# -- the person confirms the board is empty (W2) ------------------------------


def test_operator_board_clear_button_sends_board_clear(tmp_path: Path) -> None:
    html = (ROOT / "infra/web/static/index.html").read_text()
    assert re.search(r'<button[^>]*id="b-clear"[^>]*>Board is clear', html)
    got = _smoke("index.html", "/operator", tmp_path, watch=["b-clear"], clicks=["b-clear"])
    assert got["sent"] == [{"cmd": "board_clear"}]


def test_play_has_board_clear_in_the_help_drawer(tmp_path: Path) -> None:
    html = (ROOT / "infra/web/static/index.html").read_text()
    moved = re.search(r'for \(const id of \[([^\]]*)\]\) \{ const b = \$\(id\); b\.classList\.add\("small"\)', html)
    assert moved is not None and '"b-clear"' in moved.group(1)  # into #help-tools
    got = _smoke("index.html", "/play", tmp_path, watch=["b-clear"], clicks=["b-clear"])
    assert got["sent"] == [{"cmd": "board_clear"}]


# -- person reader debug readout (W3) -----------------------------------------

# mac.person.PersonReader.telemetry() as the audit proposes it (C, proposal 0).
PERSON_DEBUG = {
    "frame": [640, 480],
    "face": {"px": 46, "score": 0.91},
    "hands": [
        {"name": "Thumb_Up", "score": 0.43, "second": ["None", 0.38], "wrist_y": 0.52,
         "raised_line": 0.60, "widths": 3.4, "why": "low score"},
        {"name": "Open_Palm", "score": 0.8, "second": None, "wrist_y": 0.71,
         "raised_line": 0.60, "widths": 1.2, "why": "not raised"},
    ],
    "fer_top3": [["happy", 0.62], ["neutral", 0.30], ["sad", 0.05]],
    "mood_avg": 0.55,
    "mood": "happy",
    "held": "none",
    "candidate": ["thumbs_up", 0.2],
}  # fmt: skip


def test_operator_shows_the_person_debug_readout(tmp_path: Path) -> None:
    got = _smoke("index.html", "/operator", tmp_path, state={"person_debug": PERSON_DEBUG},
                 watch=["person-debug"])  # fmt: skip
    panel = got["els"]["person-debug"]
    assert panel["hidden"] is False and panel["html"] == ""  # text only, never markup
    text = panel["text"]
    assert "mood happy" in text
    assert "happy .62" in text and "neutral .30" in text and "sad .05" in text
    assert "face 46 px" in text
    lines = text.splitlines()
    one = next(ln for ln in lines if "Thumb_Up" in ln)
    two = next(ln for ln in lines if "Open_Palm" in ln)
    assert "Thumb_Up .43" in one and " raised" in one and "not raised" not in one
    assert "3.4 face widths" in one
    assert "Open_Palm .80" in two and "not raised" in two and "1.2 face widths" in two


def test_the_debug_panel_reads_the_person_readers_own_telemetry(tmp_path: Path) -> None:
    from mac import person as PR  # noqa: N812

    st = PR.PersonState(debug=True)
    for i in range(PR.MOOD_MIN_READINGS):
        st.update(PR.Reading((100, 80, 120, 120), {"happiness": 0.9, "neutral": 0.1}, "none", None, i * 0.1))
    got = _smoke("index.html", "/operator", tmp_path, state={"person_debug": st.snapshot}, watch=["person-debug"])
    text = got["els"]["person-debug"]["text"]
    assert "mood happiness" in text and "object" not in text  # the reader sends mood as {"now", "said", "avg"}
    assert "face 120 px" in text


def test_person_debug_takes_plain_fields_and_no_hand_or_face(tmp_path: Path) -> None:
    d = {"mood": "neutral", "fer": {"neutral": 0.7, "happy": 0.2, "sad": 0.04, "anger": 0.01},
         "face": None, "hands": [{"sign": "<b>Thumb_Down</b>", "score": 0.66, "raised": True,
                                  "face_widths": None}]}  # fmt: skip
    got = _smoke("index.html", "/operator", tmp_path, state={"person_debug": d}, watch=["person-debug"])
    text = got["els"]["person-debug"]["text"]
    assert "mood neutral" in text and "neutral .70" in text and "anger" not in text  # top 3
    assert "no face" in text and "<b>Thumb_Down</b> .66" in text and " raised" in text
    got = _smoke("index.html", "/operator", tmp_path, state={"person_debug": {"mood": "sad"}},
                 watch=["person-debug"])  # fmt: skip
    assert "no hand" in got["els"]["person-debug"]["text"]


def test_person_debug_is_hidden_when_none(tmp_path: Path) -> None:
    got = _smoke("index.html", "/operator", tmp_path, before={"person_debug": PERSON_DEBUG},
                 state={"person_debug": None}, watch=["person-debug"])  # fmt: skip
    assert got["els"]["person-debug"]["hidden"] is True
    got = _smoke("index.html", "/operator", tmp_path, watch=["person-debug"])
    assert got["els"]["person-debug"]["hidden"] is True


def test_person_debug_never_reaches_the_players_screens(tmp_path: Path) -> None:
    # /play is the player's view of the same page; / is the voice box.
    got = _smoke("index.html", "/play", tmp_path, state={"person_debug": PERSON_DEBUG},
                 watch=["person-debug"])  # fmt: skip
    assert got["els"]["person-debug"]["hidden"] is True
    assert "body.show #person-debug" in (ROOT / "infra/web/static/index.html").read_text()
    box = (ROOT / "infra/web/static/voicebox.html").read_text()
    assert "person_debug" not in box and "person-debug" not in box
    got = _smoke("voicebox.html", "/", tmp_path, state={"person_debug": PERSON_DEBUG})
    assert got["sockets"] == ["ws://127.0.0.1:8000/ws"]


# local speech


class FakeStt:
    """mac/stt.py with whisper.cpp answering `text` at `logprob`."""

    def __init__(self, text: str = "new game", logprob: float = -0.1, up: bool = True) -> None:
        self.text, self.logprob, self.up = text, logprob, up
        self.got: list[bytes] = []

    def available(self) -> bool:
        return self.up

    def engine(self) -> str | None:
        return "whisper-server" if self.up else None

    def transcribe_any(self, wav: bytes) -> tuple[str, float, str]:
        if not self.up:
            raise OSError("connection refused")
        self.got.append(wav)
        return self.text, self.logprob, "whisper-server"

    def judge(self, text: str, lp: float) -> str:
        from mac import stt

        return stt.judge(text, lp)

    def as_16k(self, wav: bytes) -> bytes:
        from mac import stt

        return stt.as_16k(wav)


def _wav() -> bytes:
    from mac import stt

    return stt.wav_from_pcm(b"\x00\x00" * 1600)


def test_voice_transcribes_locally_and_does_not_queue(
    client: TestClient, hub: Hub, monkeypatch: pytest.MonkeyPatch
) -> None:
    import web.server as S  # noqa: N812

    fake = FakeStt()
    monkeypatch.setattr(S, "local_stt", lambda: fake)
    assert client.get("/voice").json() == {"local": True, "engine": "whisper-server"}
    r = client.post("/voice", content=_wav(), headers={"Content-Type": "audio/wav"})
    assert r.status_code == 200 and r.json()["accepted"] and r.json()["text"] == "new game"
    assert r.json()["engine"] == "whisper-server"
    assert fake.got and hub.next_command() is None  # the page sends it over /ws


def test_voice_rejects_unsure_or_junk_and_bad_bodies(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import web.server as S  # noqa: N812

    monkeypatch.setattr(S, "local_stt", lambda: FakeStt("top left", -1.2))
    d = client.post("/voice", content=_wav()).json()
    assert not d["accepted"] and d["why"].startswith("unsure")
    monkeypatch.setattr(S, "local_stt", lambda: FakeStt("thank you.", -0.1))
    assert client.post("/voice", content=_wav()).json()["why"] == "filtered"
    assert client.post("/voice", content=b"not a wav").status_code == 415
    big = b"RIFF\x00\x00\x00\x00WAVE" + b"\x00" * S.VOICE_MAX_BYTES
    assert client.post("/voice", content=big).status_code == 413


def test_voice_says_no_when_whisper_is_down(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import web.server as S  # noqa: N812

    monkeypatch.setattr(S, "local_stt", lambda: FakeStt(up=False))
    assert client.get("/voice").json() == {"local": False, "engine": None}
    assert client.post("/voice", content=_wav()).status_code == 503
    monkeypatch.setattr(S, "local_stt", lambda: None)
    assert client.get("/voice").json() == {"local": False, "engine": None}


def test_voice_falls_back_to_mlx_whisper_in_process_with_the_gate(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    """whisper-server down: the real mac/stt.py with a fake mlx_whisper."""
    import types

    import web.server as S  # noqa: N812

    from mac import stt

    def refused(*_a: Any, **_k: Any) -> tuple[str, float]:
        raise OSError("connection refused")

    said = {"text": " Top left.", "lp": -0.2}
    fake = types.ModuleType("mlx_whisper")
    fake.transcribe = lambda audio, **kw: {  # type: ignore[attr-defined]
        "text": said["text"], "segments": [{"text": said["text"], "avg_logprob": said["lp"], "no_speech_prob": 0.1}]}
    monkeypatch.setattr(S, "local_stt", lambda: stt)
    monkeypatch.setattr(stt, "available", lambda *_a, **_k: False)
    monkeypatch.setattr(stt, "transcribe", refused)
    monkeypatch.setitem(sys.modules, "mlx_whisper", fake)
    assert client.get("/voice").json() == {"local": True, "engine": "mlx-whisper"}
    d = client.post("/voice", content=_wav()).json()
    assert d.pop("stt_ms") >= 0  # [turn timing]
    assert d == {"text": "Top left.", "logprob": -0.2, "accepted": True, "why": "", "engine": "mlx-whisper"}
    said.update(text=" Thank you.")
    assert client.post("/voice", content=_wav()).json()["why"] == "filtered"
    said.update(text=" top right", lp=-1.4)
    assert client.post("/voice", content=_wav()).json()["why"].startswith("unsure")
    monkeypatch.setitem(sys.modules, "mlx_whisper", None)
    monkeypatch.setitem(sys.modules, "faster_whisper", None)
    assert client.get("/voice").json() == {"local": False, "engine": None}  # the page: Web Speech
    assert client.post("/voice", content=_wav()).status_code == 503


def test_stt_judge_and_wav() -> None:
    from mac import stt

    assert stt.judge("top left", -0.2) == ""
    assert stt.judge("top left", -1.5).startswith("unsure")
    w = stt.wav_from_pcm(b"\x01\x00" * 10)
    assert w[:4] == b"RIFF" and w[8:12] == b"WAVE"


def test_player_badge_and_new_player_button(client: TestClient, hub: Hub) -> None:
    html = client.get("/operator").text
    assert 'id="player-badge"' in html and 'id="b-player"' in html
    assert 'cmd: "new_player"' in html
    hub.publish_state(player_name="Anna", difficulty="easy")
    s = client.get("/state").json()
    assert s["player_name"] == "Anna" and s["difficulty"] == "easy"


VOICE_JS = ROOT / "infra/web/static/voice.js"


def _node(js: str, tmp_path: Path) -> Any:
    """Run `js` in Node with `V` = static/voice.js; its last line prints JSON."""
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    f = tmp_path / "run.js"
    f.write_text(f"const V = require({json.dumps(str(VOICE_JS))});\n{js}")
    out = subprocess.run([node, str(f)], capture_output=True, text=True, timeout=20, check=True)
    return json.loads(out.stdout)


def test_mic_ignores_roberto_while_he_talks_and_just_after() -> None:
    html = VOICE_JS.read_text()
    assert "MUTE_AFTER_MS = 600" in html  # re-armed 0.6 s after his line ends (0.5 to 0.8 s wanted)
    assert "ECHO_JACCARD = 0.65, ECHO_CONTAIN = 0.70, ECHO_MIN_HITS = 4" in html
    assert "ttsEnded(); h.onTalking(talking());" in html
    # both mic paths drop audio while muted
    assert "if (micMuted()) {" in html and "micMuted(began[i])" in html


O_LINE = ("Hey there! I'm Roberto. What's your name, and are you experienced at "
          "Tic-Tac-Toe?")
NEW_GAME = "New game, Anna! You're X, you go first. Difficulty: easy."
ECHO_CASES = [
    # (heard, Roberto's last line, an echo?)
    ("hey there I'm roberto what's your name and are you experienced", O_LINE, True),
    ("three in a row i win anna good game", "Three in a row! I win, Anna! Good game.", True),
    ("new game anna you're x you go first difficulty easy", NEW_GAME, True),
    # real replies are never dropped
    ("Hey Roberto my name is Kai and I'm an expert", O_LINE, False),
    ("I'm Anna and I'm a beginner", O_LINE, False),
    ("I'm Kai and I'm pretty experienced", O_LINE, False),
    ("call me Sam", O_LINE, False),
    ("new game", NEW_GAME, False),
    ("play very hard", "Okay, easy mode. I'll go easy on you.", False),
    ("yes", "Your turn!", False),
    # short sound-alikes now pass the filter: the mute window is the guard
    ("your ex you go thirst", NEW_GAME, False),
]  # fmt: skip


def test_echo_filter_catches_sound_alikes_but_not_replies(tmp_path: Path) -> None:
    import json

    js = (f"const cases = {json.dumps(ECHO_CASES)};\n"
          "console.log(JSON.stringify(cases.map(([h, l]) => V.isEchoOf(h, [l]))));\n")  # fmt: skip
    assert _node(js, tmp_path) == [want for _, _, want in ECHO_CASES]


def test_emotions_match_the_page_and_hint_cell_is_published(client: TestClient, hub: Hub) -> None:
    html = client.get("/operator").text
    js = re.search(r"const EMOTIONS = \[(.*?)\];", html)
    assert js is not None
    assert [e.strip().strip('"') for e in js.group(1).split(",")] == list(EMOTIONS)
    for mood in ("mad", "confused", "surprised"):
        assert f'[data-emotion="{mood}"]' in html
    assert 'classList.toggle("hint", s.hint_cell === i' in html
    assert hub.state()["hint_cell"] is None
    hub.publish_state(hint_cell=4, emotion="mad")
    s = client.get("/state").json()
    assert s["hint_cell"] == 4 and s["emotion"] == "mad"


VOICES = [
    {"name": "Zarvox", "lang": "en-US", "localService": True},
    {"name": "Fred", "lang": "en-US", "localService": True},
    {"name": "Google US English", "lang": "en-US", "localService": False},
    {"name": "Samantha", "lang": "en-US", "localService": True},
    {"name": "Daniel", "lang": "en-GB", "localService": True},
    {"name": "Anna", "lang": "de-DE", "localService": True},
]


def _pick(voices: list[dict], tmp_path: Path) -> str | None:
    import json

    js = f"const v = V.pickVoice({json.dumps(voices)});\nconsole.log(JSON.stringify(v && v.name));\n"
    return _node(js, tmp_path)


def test_the_smoothest_local_english_voice_is_picked(tmp_path: Path) -> None:
    assert _pick(VOICES, tmp_path) == "Daniel"
    enhanced = [*VOICES, {"name": "Samantha (Enhanced)", "lang": "en-US", "localService": True}]
    assert _pick(enhanced, tmp_path) == "Samantha (Enhanced)"
    remote_only = [{"name": "Google UK English Male", "lang": "en-GB", "localService": False},
                   {"name": "Anna", "lang": "de-DE", "localService": True}]  # fmt: skip
    assert _pick(remote_only, tmp_path) == "Google UK English Male"
    assert _pick([{"name": "Anna", "lang": "de-DE", "localService": True}], tmp_path) is None
    nathan = [*enhanced, {"name": "Nathan", "lang": "en-US", "localService": True},
              {"name": "Nathan (Enhanced)", "lang": "en-US", "localService": True}]  # fmt: skip
    assert _pick(nathan, tmp_path) == "Nathan (Enhanced)"  # Kai's pick beats Samantha (Enhanced)
    assert _pick(nathan[:-1], tmp_path) == "Nathan"  # the plain one if Enhanced is missing


def test_prosody_breath_and_talking_mouth_are_in_the_page() -> None:
    js = VOICE_JS.read_text()
    # macOS Enhanced voices: any rate or pitch other than 1.0 runs them through a robotic DSP
    assert "u.rate" not in js and "u.pitch" not in js and "u.voice = ttsVoice" in js
    html = (ROOT / "infra/web/static/index.html").read_text()
    assert "@keyframes breathe" in html and "#stage.talking .mouth" in html
    assert "onTalking: (on) => stage.classList.toggle(\"talking\", on)" in html


def test_mac_say_state_drives_the_page(hub: Hub) -> None:
    s = hub.state()
    assert s["tts"] == "browser" and s["speaking"] is False and s["tts_voice"] is None


def test_the_browser_speaks_only_when_the_runner_does_not(tmp_path: Path) -> None:
    """No browser voice on top of the Mac's say or Kokoro (state.tts)."""
    js = (
        "const said = [];\n"
        "globalThis.speechSynthesis = { speaking: false, pending: false, getVoices: () => [],"
        " cancel() {}, speak(u) { said.push(u.text); } };\n"
        "globalThis.SpeechSynthesisUtterance = class { constructor(t) { this.text = t; } };\n"
        "const out = [];\n"
        "for (const tts of ['browser', undefined, 'mac', 'kokoro']) {\n"
        "  said.length = 0;\n"
        "  const v = V.createVoice({ later: () => 0 });\n"
        "  v.speakFresh({ dialogue: [] }, true);\n"
        "  v.speakFresh({ tts, dialogue: [{ who: 'roberto', text: 'Your turn!', t: 1 }] }, true);\n"
        "  out.push(said.length);\n"
        "}\n"
        "console.log(JSON.stringify(out));\n"
    )
    assert _node(js, tmp_path) == [1, 1, 0, 0]


def test_the_mic_follows_the_macs_say(tmp_path: Path) -> None:
    got = _turns("mac", tmp_path)  # --mac-say: state.speaking drives the mute window
    assert got["talking"] == "speaking" and got["recognizerDuringLine"] is False
    assert got["at300"] == "muted" and got["at700"] == "listening"


def _opens_a_camera(src: str) -> bool:
    calls = re.findall(r"getUserMedia\(([^;]*)", src)
    return any("video" in c for c in calls) or "enumerateDevices" in src


def test_the_page_never_opens_a_camera() -> None:
    # 2026-11-27: the laptop camera is the runner's (mac/person.py). A browser
    # camera on macOS can switch a shared camera to its own size and stall it.
    for name in ("index.html", "voicebox.html", "voice.js"):
        assert not _opens_a_camera((ROOT / "infra/web/static" / name).read_text()), name


def test_root_is_the_voice_box(client: TestClient) -> None:
    r = client.get("/")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"]
    html = r.text
    assert 'id="wave"' in html and "/ws" in html and '<script src="/static/voice.js"></script>' in html
    assert "video_feed" not in html and "getUserMedia({ video" not in html
    assert 'cmd: "new_game"' in html and 'cmd: "reset_arm"' in html  # keys N and R
    assert "http://" not in html and "https://" not in html  # no CDNs


def test_operator_is_the_game_page(client: TestClient) -> None:
    html = client.get("/operator").text
    assert "/video_feed" in html and 'id="board"' in html
    assert '<script src="/static/voice.js"></script>' in html
    # speech and mic start off: the voice box is the one that talks and listens
    assert re.search(r'id="(tts|mic)"[^>]*checked', html) is None


def test_voice_js_is_served(client: TestClient) -> None:
    r = client.get("/static/voice.js")
    assert r.status_code == 200 and "javascript" in r.headers["content-type"]
    assert "createVoice" in r.text and "http://" not in r.text and "https://" not in r.text


# Both pages' real scripts in Node with a stub DOM: load, a first state, the N
# key, a new Roberto line, one interval tick and one animation frame. Catches
# a name lost in the move to voice.js (a ReferenceError the moment it runs).
SMOKE_JS = r"""
const vm = require("vm"), fs = require("fs");
const [page, voiceJs, path, first, later, keys, watch, clicks, extra] = process.argv.slice(2);
const any = new Proxy(function () {}, {
  get: (t, k) => (k === Symbol.toPrimitive ? () => "" : k === "then" ? undefined : any),
  set: () => true, apply: () => any, construct: () => any,
});
const listeners = [], sockets = [], sent = [], spoken = [], frames = [], ticks = [];
class FakeWS {
  constructor(url) { this.url = url; this.readyState = 1; sockets.push(this); }
  send(m) { sent.push(JSON.parse(m)); }
  close() {}
}
FakeWS.OPEN = 1;
// The ids a test watches are records it reads back (text, html, hidden, class)
// and can click; every other element is the stub.
const watched = new Set(JSON.parse(watch || "[]")), els = {};
function element(id) {
  if (!els[id]) {
    const rec = { textContent: "", innerHTML: "", hidden: false, className: "", title: "", disabled: false };
    const on = [];
    const extra = {
      addEventListener: (type, fn) => on.push([type, fn]),
      click: () => { if (!rec.disabled) on.filter(([t]) => t === "click").forEach(([, fn]) => fn({ preventDefault() {}, target: any })); },
    };
    els[id] = { rec, el: new Proxy(rec, {
      get: (t, k) => (k in extra ? extra[k] : k in t ? t[k] : any),
      set: (t, k, v) => { t[k] = v; return true; },
    }) };
  }
  return els[id].el;
}
const classes = new Set();
const body = new Proxy({ classList: {
  add: (c) => classes.add(c), remove: (c) => classes.delete(c), contains: (c) => classes.has(c),
  toggle: (c, on = !classes.has(c)) => (on ? classes.add(c) : classes.delete(c), on),
} }, { get: (t, k) => (k in t ? t[k] : any) });
const doc = new Proxy({  // what a test reads back; everything else is the stub
  querySelectorAll: () => [], addEventListener: (type, fn) => listeners.push([type, fn]),
  fullscreenElement: null, title: "", body,
  getElementById: (id) => (watched.has(id) ? element(id) : any),
}, { get: (t, k) => (k in t ? t[k] : any) });
const ctx = {
  document: doc, console, URLSearchParams, performance, devicePixelRatio: 2,
  setTimeout: () => 0, clearTimeout: () => {}, clearInterval: () => {},
  setInterval: (fn) => { ticks.push(fn); return 0; },
  requestAnimationFrame: (fn) => { frames.push(fn); return 0; },
  matchMedia: () => ({ matches: false }), addEventListener: () => {},
  location: { pathname: path, search: "", protocol: "http:", host: "127.0.0.1:8000" },
  fetch: () => new Promise(() => {}), WebSocket: FakeWS, navigator: {},
  Event: class { constructor(t) { this.type = t; } }, Blob: class {},
  speechSynthesis: { speaking: false, getVoices: () => [], cancel() {},
    speak(u) { spoken.push(u.text); if (u.onstart) u.onstart(); if (u.onend) u.onend(); } },
  SpeechSynthesisUtterance: class { constructor(text) { this.text = text; } },
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(voiceJs, "utf8"), ctx, { filename: "voice.js" });
const html = fs.readFileSync(page, "utf8");
[...html.matchAll(/<script>([\s\S]*?)<\/script>/g)].forEach((m, i) =>
  vm.runInContext(m[1], ctx, { filename: "inline-" + i + ".js" }));
const msg = (s) => sockets.forEach((w) => w.onmessage && w.onmessage({ data: s }));
sockets.forEach((w) => w.onopen && w.onopen());
msg(first);
for (const k of JSON.parse(keys))
  listeners.filter(([t]) => t === "keydown").forEach(([, fn]) => fn({ shiftKey: false, ...k, preventDefault() {}, target: any }));
msg(later);
for (const m of JSON.parse(extra || "[]")) msg(JSON.stringify(m));
ticks.forEach((fn) => fn());
frames.splice(0).forEach((fn) => fn(1000));
for (const id of JSON.parse(clicks || "[]")) element(id).click();
const box = ctx.__voicebox;
const wave = box ? ["off", "speaking", "muted", "listening", "hearing", "thinking"].map((p) => box.personWave(p, 0, 0)) : null;
const target = box && box.voiceTarget ? [box.voiceTarget(true, 0, performance.now()), box.voiceTarget(false, 0, performance.now()),
  box.voiceTarget(true, 0, performance.now() + 1000)] : null;
const seen = Object.fromEntries(Object.entries(els).map(([id, { rec }]) => [id,
  { text: String(rec.textContent), html: String(rec.innerHTML), hidden: rec.hidden, cls: String(rec.className), title: String(rec.title),
    disabled: rec.disabled === true }]));
console.log(JSON.stringify({ sent, spoken, sockets: sockets.map((w) => w.url), wave, target, els: seen,
  show: classes.has("show") }));
"""


def _smoke(
    page: str,
    path: str,
    tmp_path: Path,
    keys: list[dict] | None = None,
    state: dict | None = None,
    watch: list[str] | None = None,
    clicks: list[str] | None = None,
    drop: tuple[str, ...] = (),
    before: dict | None = None,
    extra: list[dict] | None = None,
) -> dict:
    """Run the page; `before` is merged into the first state and `state` into the
    second, `drop` keys removed from both (an older runner), `watch` ids read
    back, `clicks` ids clicked."""
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    first = {k: v for k, v in {**Hub().state(), **(before or {})}.items() if k not in drop}
    later = {**first, "seq": first["seq"] + 1, **(state or {}),
             "dialogue": [*first["dialogue"], {"who": "roberto", "text": "Your turn!", "t": 4e9}]}  # fmt: skip
    f = tmp_path / "smoke.js"
    f.write_text(SMOKE_JS)
    args = [node, str(f), str(ROOT / "infra/web/static" / page), str(VOICE_JS), path,
            json.dumps(first), json.dumps(later), json.dumps(keys or []),
            json.dumps(watch or []), json.dumps(clicks or []), json.dumps(extra or [])]  # fmt: skip
    out = subprocess.run(args, capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout)


def test_the_voice_box_runs_speaks_and_takes_keys(tmp_path: Path) -> None:
    keys = [{"key": "n"}, {"key": "r"}, {"key": "N", "shiftKey": True}]
    got = _smoke("voicebox.html", "/", tmp_path, keys)
    assert got["sockets"] == ["ws://127.0.0.1:8000/ws"]
    # A plain key only wakes the voice (the laptop faces the player: a stray R
    # must not send Reset Arm, a motion); Shift+N and Shift+R are the operator's.
    assert got["sent"] == [{"cmd": "new_game"}]
    assert got["spoken"] == ["Your turn!"]  # only the line newer than the first state
    off, speaking, muted, listening, hearing, thinking = got["wave"]
    # The pale wave is the person's turn: there the moment the mic listens,
    # bigger while they speak, gone while Roberto talks or his voice dies away.
    assert off == speaking == muted == 0
    assert 0 < listening < hearing and thinking > 0


def test_the_voice_box_wave_follows_kokoros_speech_level(tmp_path: Path) -> None:
    kokoro = {"tts": "kokoro", "tts_voice": "am_michael", "speaking": True}
    full = {**Hub().state(), **kokoro, "seq": 99, "speech_level": 0.1}  # a state push: its level is old
    got = _smoke("voicebox.html", "/", tmp_path, state=kokoro, extra=[{"speech_level": 0.8}, full])
    talking, quiet, stale = got["target"]
    assert talking == pytest.approx(0.12 + 0.88 * 0.8) and quiet == 0  # only the level messages count
    assert stale == 0  # no level for 0.3 s while Kokoro speaks: eased to calm, not the syllables
    got = _smoke("voicebox.html", "/", tmp_path, state={"tts": "mac", "speaking": True},
                 extra=[{"speech_level": 0.8}])  # fmt: skip
    assert got["target"][0] == pytest.approx(0.3)  # say and the browser: the syllables (t = 0)
    html = (ROOT / "infra/web/static/voicebox.html").read_text()
    assert "voiceTarget(talking, t, now)" in html  # the frame loop eases towards it


def test_the_operator_page_runs_its_scripts(tmp_path: Path) -> None:
    got = _smoke("index.html", "/operator", tmp_path)
    assert got["sockets"] and all(u.endswith("/ws") for u in got["sockets"])
    assert got["show"] is False


def test_the_play_page_runs_its_scripts(tmp_path: Path) -> None:
    got = _smoke("index.html", "/play", tmp_path, state={"camera": True}, watch=["guide-title"])
    assert got["show"] is True and len(got["sockets"]) == 2  # the game's and the guide's
    assert got["els"]["guide-title"]["text"] == "Ready when you are"


# -- staging squares (W1) -----------------------------------------------------


def _marks(html: str) -> list[tuple[str, str]]:
    """(square number, "on"|"off") from the staging badge's square marks."""
    return re.findall(r'class="sq (on|off)"[^>]*>(\d)<', html)


def test_operator_shows_every_staging_square_and_the_next(tmp_path: Path) -> None:
    state = {"staging": [False, True, True, False, False], "next_square": 2}
    got = _smoke("index.html", "/operator", tmp_path, state=state, watch=["staging", "sq1-text"])
    badge = got["els"]["staging"]
    assert _marks(badge["html"]) == [("off", "1"), ("on", "2"), ("on", "3"), ("off", "4"), ("off", "5")]
    assert "Squares" in badge["html"] and "next: Square 2" in badge["html"]
    assert "ready" in badge["cls"].split()
    assert "Square 2 loaded" in badge["title"] and "Square 1 empty" in badge["title"]
    assert got["els"]["sq1-text"]["text"] == "Square 2"  # Roberto points at the next pick


def test_operator_staging_with_no_cube_anywhere(tmp_path: Path) -> None:
    state = {"staging": [False, False, False], "next_square": None}
    got = _smoke("index.html", "/operator", tmp_path, state=state, watch=["staging", "sq1-text"])
    badge = got["els"]["staging"]
    assert _marks(badge["html"]) == [("off", "1"), ("off", "2"), ("off", "3")]
    assert "empty" in badge["cls"].split() and "next:" not in badge["html"]
    assert got["els"]["sq1-text"]["text"] == "Squares 1 to 3"


@pytest.mark.parametrize("ready", [True, False])
def test_operator_staging_falls_back_to_staging_ready(tmp_path: Path, ready: bool) -> None:
    # An older runner publishes only staging_ready (Square 1); the Hub's [] is "not published".
    for drop in (("staging", "next_square"), ()):
        got = _smoke("index.html", "/operator", tmp_path, state={"staging_ready": ready},
                     watch=["staging"], drop=drop)  # fmt: skip
        badge = got["els"]["staging"]
        assert _marks(badge["html"]) == [("on" if ready else "off", "1")], drop
        assert ("next: Square 1" in badge["html"]) is ready
        assert ("ready" if ready else "empty") in badge["cls"].split()


def test_no_square_1_is_hard_coded_on_the_page() -> None:
    html = (ROOT / "infra/web/static/index.html").read_text()
    assert "STAGING SQ 1" not in html
    assert "on Square 1" not in html and "Square 1 loaded" not in html


def test_play_asks_for_a_cube_on_any_configured_square(tmp_path: Path) -> None:
    state = {"phase": "waiting_cube", "camera": True, "staging": [False] * 4, "next_square": None}
    got = _smoke("index.html", "/play", tmp_path, state=state, watch=["guide-sub"])
    assert got["els"]["guide-sub"]["text"] == "Put one of his black cubes on Squares 1 to 4."
    got = _smoke("index.html", "/play", tmp_path, state={"phase": "waiting_cube", "camera": True},
                 watch=["guide-sub"])  # fmt: skip
    assert got["els"]["guide-sub"]["text"] == "Put one of his black cubes on Square 1."


# voice.js's turn-taking in Node: a fake clock, speech engine, recognizer and
# mic. Roberto says a line; when may the person speak again?
TURNS_JS = r"""
const vm = require("vm"), fs = require("fs");
const [voiceJs, mode] = process.argv.slice(2);
let T = 0; const timers = [];
const later = (fn, ms) => { timers.push([T + ms, fn]); };
function advance(ms) {
  const end = T + ms;
  for (;;) {
    timers.sort((a, b) => a[0] - b[0]);
    if (!timers.length || timers[0][0] > end) break;
    const [t, fn] = timers.shift(); T = t; fn();
  }
  T = end;
}
const spoken = [];
const synth = { speaking: false, pending: false, getVoices: () => [], cancel() {},
  speak(u) { spoken.push(u); this.speaking = true; if (u.onstart) u.onstart(); } };
const rec = { starts: 0, aborts: 0, inst: null };
class FakeSR {
  constructor() { rec.inst = this; }
  start() { rec.starts++; this.running = true; if (this.onaudiostart) this.onaudiostart(); }
  abort() { rec.aborts++; this.running = false; if (this.onend) this.onend(); }
  stop() { this.abort(); }
}
let constraints = null; const proc = {};
const ctx = {
  console, Blob: class {}, setTimeout: () => 0,
  speechSynthesis: synth, SpeechSynthesisUtterance: class { constructor(t) { this.text = t; } },
  SpeechRecognition: FakeSR,
  fetch: async () => ({ ok: true, json: async () => ({ local: mode === "local" }) }),
  navigator: { mediaDevices: { getUserMedia: async (c) => { constraints = c; return { getTracks: () => [] }; } } },
  AudioContext: class {
    constructor() { this.sampleRate = 48000; }
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createScriptProcessor() { return Object.assign(proc, { connect() {}, disconnect() {} }); }
    close() {}
  },
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(voiceJs, "utf8"), ctx, { filename: "voice.js" });
const v = ctx.RobertoVoice.createVoice({ now: () => T, later });
const phase = () => (v.phase ? v.phase() : "no phase()");
const run = (ms) => { for (let i = 0; i < ms / 100; i++) { advance(100); phase(); } };
const block = (amp) => proc.onaudioprocess({ inputBuffer: { getChannelData: () => new Float32Array(4096).fill(amp) } });
const say = (lines) => v.speakFresh({ dialogue: lines.map((text, i) => ({ who: "roberto", text, t: i + 1 })) }, true);
(async () => {
  const out = {};
  await v.startMic();
  out.start = phase();
  v.speakFresh({ dialogue: [] }, true);  // the first state only sets the mark
  if (mode === "mac") {
    v.macSpeech({ speaking: true, dialogue: [{ who: "roberto", text: "Your turn!", t: 1 }] });
    out.talking = phase(); out.recognizerDuringLine = !!rec.inst.running;
    run(2500);
    v.macSpeech({ speaking: false, dialogue: [] });
    run(300); out.at300 = phase();
    run(400); out.at700 = phase();
    console.log(JSON.stringify(out));
    return;
  }
  if (mode === "local") {
    out.audio = constraints && constraints.audio;
    block(0.05); out.loud = phase();
    say(["Your turn!"]);
    block(0.05); out.talking = phase();
  } else {
    say(["Your turn!"]);
    out.talking = phase();
    out.recognizerDuringLine = !!rec.inst.running;
  }
  run(2500); out.still = phase();
  synth.speaking = false; spoken[0].onend();  // the line ends at T = 2500
  run(300); out.at300 = phase();
  run(400); out.at700 = phase();
  // A lost end event: the engine went quiet but the line never "ended".
  say(["Your turn!", "Hello again!"]); synth.speaking = false;
  run(500); out.staleAt500 = phase();
  run(700); out.staleAt1200 = phase();
  run(700); out.staleAt1900 = phase();
  out.starts = rec.starts; out.aborts = rec.aborts;
  console.log(JSON.stringify(out));
})().catch((e) => console.log(JSON.stringify({ error: String(e && e.stack || e) })));
"""


def _turns(mode: str, tmp_path: Path, voice_js: Path = VOICE_JS) -> dict:
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    f = tmp_path / "turns.js"
    f.write_text(TURNS_JS)
    out = subprocess.run([node, str(f), str(voice_js), mode], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr[-2000:]
    return json.loads(out.stdout)


def test_the_mic_listens_again_soon_after_roberto_speaks_web_speech(tmp_path: Path) -> None:
    got = _turns("web", tmp_path)
    assert got["start"] == "listening" and got["talking"] == "speaking" and got["still"] == "speaking"
    assert got["recognizerDuringLine"] is False  # paused: no result can swallow the first words
    assert got["at300"] == "muted" and got["at700"] == "listening"  # 0.6 s after the line
    assert got["staleAt500"] == "speaking" and got["staleAt1200"] != "speaking"  # a lost end event
    assert got["staleAt1900"] == "listening"
    assert got["aborts"] == 2 and got["starts"] == 3


def test_the_local_mic_listens_again_soon_after_roberto_speaks(tmp_path: Path) -> None:
    got = _turns("local", tmp_path)
    assert got["audio"]["autoGainControl"] is False  # no gain dip after his loud voice
    assert got["start"] == "listening" and got["loud"] == "hearing" and got["talking"] == "speaking"
    assert got["at300"] == "muted" and got["at700"] == "listening"
    assert got["staleAt1200"] != "speaking" and got["staleAt1900"] == "listening"


def test_the_browser_voice_never_reads_laughter_aloud(tmp_path: Path) -> None:
    import json

    from runner_fakes import LAUGH_CASES

    js = (
        f"const cases = {json.dumps(LAUGH_CASES)};\n"
        "const said = [];\n"
        "globalThis.speechSynthesis = { speaking: false, pending: false, getVoices: () => [],"
        " cancel() {}, speak(u) { said.push(u.text); } };\n"
        "globalThis.SpeechSynthesisUtterance = class { constructor(t) { this.text = t; } };\n"
        "const v = V.createVoice({ later: () => 0 });\n"
        "v.speakFresh({ dialogue: [] }, true);\n"
        "v.speakFresh({ dialogue: [{ who: 'roberto', text: 'Hehe, your turn!', t: 1 },"
        " { who: 'roberto', text: 'Haha', t: 2 }] }, true);\n"
        "console.log(JSON.stringify([cases.map(([s]) => V.speakable(s)), said]));\n"
    )
    cleaned, said = _node(js, tmp_path)
    assert cleaned == [want for _, want in LAUGH_CASES]
    assert said == ["Your turn!"]  # nothing spoken for a line that was only laughter


def test_the_mic_names_the_local_engine(tmp_path: Path) -> None:
    js = (
        "const toasts = [];\n"
        "Object.defineProperty(globalThis, 'navigator', { value: { mediaDevices:"  # Node's own is read-only
        " { getUserMedia: async () => ({ getTracks: () => [] }) } } });\n"
        "globalThis.AudioContext = class { constructor() { this.sampleRate = 48000; }\n"
        "  createMediaStreamSource() { return { connect() {} }; } createScriptProcessor() { return { connect() {} }; } };\n"
        "(async () => {\n"
        "  for (const engine of ['whisper-server', 'mlx-whisper', 'faster-whisper', undefined]) {\n"
        "    globalThis.fetch = async () => ({ ok: true, json: async () => ({ local: true, engine }) });\n"
        "    await V.createVoice({ toast: (t) => toasts.push(t), later: () => 0 }).startMic();\n"
        "  }\n"
        "  console.log(JSON.stringify(toasts));\n"
        "})();\n"
    )
    assert _node(js, tmp_path) == [
        "Mic: local speech (whisper.cpp on this Mac)",
        "Mic: local speech (mlx-whisper on this Mac)",
        "Mic: local speech (faster-whisper on this Mac)",
        "Mic: local speech (whisper.cpp on this Mac)",  # an older server: no engine
    ]


def test_a_transcription_that_comes_too_late_is_dropped(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import web.server as S  # noqa: N812

    now = [100.0]
    took = [9.0]
    fake = FakeStt()
    real = fake.transcribe_any

    def slow(wav: bytes) -> tuple[str, float, str]:
        now[0] += took[0]
        return real(wav)

    fake.transcribe_any = slow  # type: ignore[method-assign]
    monkeypatch.setattr(S, "_now", lambda: now[0])
    monkeypatch.setattr(S, "local_stt", lambda: fake)
    d = client.post("/voice", content=_wav()).json()
    assert d["text"] == "" and d["stale"] is True and d["accepted"] is False  # over 8 s after the upload
    took[0] = 7.0
    d = client.post("/voice", content=_wav()).json()
    assert d["accepted"] and d["text"] == "new game" and "stale" not in d


# voice.js's local mic against /voice in Node: an utterance is 4 loud blocks
# and 8 quiet ones; each POST gets the next canned reply.
LOCAL_JS = r"""
const vm = require("vm"), fs = require("fs");
const [voiceJs, replies] = process.argv.slice(2);
const plan = JSON.parse(replies);
const out = { toasts: [], sent: [], heard: [], timers: [], signals: 0, srStarts: 0, posts: 0 };
const timers = [];
class FakeSR { start() { out.srStarts++; } abort() {} stop() {} }
const proc = {};
const ctx = {
  console, Blob, setTimeout, clearTimeout, AbortController, SpeechRecognition: FakeSR,
  speechSynthesis: { speaking: false, pending: false, getVoices: () => [], cancel() {}, speak() {} },
  SpeechSynthesisUtterance: class {},
  navigator: { mediaDevices: { getUserMedia: async () => ({ getTracks: () => [{ stop() {} }] }) } },
  AudioContext: class {
    constructor() { this.sampleRate = 48000; }
    createMediaStreamSource() { return { connect() {}, disconnect() {} }; }
    createScriptProcessor() { return Object.assign(proc, { connect() {}, disconnect() {} }); }
    close() {}
  },
  fetch: (url, opts) => {
    if (!opts || !opts.method) return Promise.resolve({ ok: true, json: async () => ({ local: true, engine: "mlx-whisper" }) });
    out.posts++;
    if (opts.signal) out.signals++;
    const r = plan.shift();
    if (r === "hang") return new Promise((_, no) => opts.signal.addEventListener("abort", () => no(new Error("aborted"))));
    if (typeof r === "number") return Promise.resolve({ ok: false, status: r, json: async () => ({ error: "local speech not available" }) });
    return Promise.resolve({ ok: true, status: 200, json: async () => r });
  },
};
ctx.window = ctx;
vm.createContext(ctx);
vm.runInContext(fs.readFileSync(voiceJs, "utf8"), ctx, { filename: "voice.js" });
const v = ctx.RobertoVoice.createVoice({
  toast: (t) => out.toasts.push(t), send: (c) => { out.sent.push(c); return true; },
  heard: (label) => out.heard.push(label),
  later: (fn, ms) => { timers.push(fn); out.timers.push(ms); return timers.length; }, cancel: () => {},
});
const block = (amp) => proc.onaudioprocess({ inputBuffer: { getChannelData: () => new Float32Array(4096).fill(amp) } });
const settle = async () => { for (let i = 0; i < 10; i++) await new Promise((r) => setImmediate(r)); };
(async () => {
  await v.startMic();
  out.toasts.length = 0;
  while (plan.length) {
    const hang = plan[0] === "hang";
    for (let i = 0; i < 4; i++) block(0.05);
    for (let i = 0; i < 8; i++) block(0.0);
    await settle();
    if (hang) { timers[timers.length - 1](); await settle(); }  // the 20 s abort fires
  }
  console.log(JSON.stringify(out));
})().catch((e) => console.log(JSON.stringify({ error: String(e && e.stack || e) })));
"""


def _local_mic(replies: list, tmp_path: Path) -> dict:
    import json
    import shutil
    import subprocess

    node = shutil.which("node")
    if node is None:
        pytest.skip("node not installed")
    f = tmp_path / "local.js"
    f.write_text(LOCAL_JS)
    out = subprocess.run([node, str(f), str(VOICE_JS), json.dumps(replies)], capture_output=True, text=True, timeout=20)
    assert out.returncode == 0, out.stderr[-2000:]
    got = json.loads(out.stdout)
    assert "error" not in got, got
    return got


SWITCH = "Local speech failed 3 times: using the browser's speech recognition"


def test_three_local_failures_in_a_row_switch_the_page_to_web_speech(tmp_path: Path) -> None:
    got = _local_mic([503, "hang", 503], tmp_path)
    assert got["posts"] == 3 and got["signals"] == 3 and 20000 in got["timers"]  # a 20 s abort on each
    assert got["toasts"][-1] == SWITCH and got["toasts"].count(SWITCH) == 1
    assert got["srStarts"] == 1  # the browser's recognizer took over


def test_a_success_resets_the_local_failure_count(tmp_path: Path) -> None:
    ok = {"text": "new game", "logprob": -0.1, "accepted": True, "why": "", "engine": "mlx-whisper"}
    got = _local_mic([503, 503, ok, 503, 503], tmp_path)
    assert SWITCH not in got["toasts"] and got["srStarts"] == 0
    assert got["sent"] == [{"cmd": "voice", "text": "new game"}]


def test_the_page_ignores_a_stale_transcription(tmp_path: Path) -> None:
    got = _local_mic([{"text": "", "stale": True, "accepted": False, "why": "stale (9.0 s)"}], tmp_path)
    assert got["sent"] == [] and "(too late, ignored)" in got["heard"]


def test_voice_refuses_wavs_it_cannot_read_with_4xx_not_503(
    client: TestClient, monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import wave

    import web.server as S  # noqa: N812

    fake = FakeStt()
    monkeypatch.setattr(S, "local_stt", lambda: fake)

    def wav(rate: int, width: int = 2, nbytes: int = 4800) -> bytes:
        b = io.BytesIO()
        with wave.open(b, "wb") as f:
            f.setnchannels(1)
            f.setsampwidth(width)
            f.setframerate(rate)
            f.writeframes(b"\x01" * nbytes)
        return b.getvalue()

    r = client.post("/voice", content=wav(16000, width=1))
    assert r.status_code == 415 and "16-bit" in r.json()["error"]
    assert client.post("/voice", content=wav(1)).status_code == 415
    assert client.post("/voice", content=b"RIFF\x00\x00\x00\x00WAVEjunk").status_code == 400
    assert fake.got == []
    assert client.post("/voice", content=wav(24000)).status_code == 200  # 24 kHz (Kokoro's): converted
    with wave.open(io.BytesIO(fake.got[0])) as f:
        assert f.getframerate() == 16000  # whisper-server takes 16 kHz only


ON_THE_MAC = "Roberto speaks on the Mac (--tts browser for the page voice)"


@pytest.mark.parametrize(("tts", "off"), [("kokoro", True), ("mac", True), ("browser", False)])
def test_the_operators_voice_switch_is_off_while_the_mac_speaks(tmp_path: Path, tts: str, off: bool) -> None:
    got = _smoke("index.html", "/operator", tmp_path, state={"tts": tts, "tts_voice": "am_michael"}, watch=["tts"])
    box = got["els"]["tts"]
    assert box["disabled"] is off
    assert (box["title"] == ON_THE_MAC) is off


def _drain(h: Hub) -> list[dict]:
    got = []
    while (c := h.next_command()) is not None:
        got.append(c)
    return got


def test_a_hub_queue_is_bounded_and_keeps_a_stop() -> None:
    from web.server import COMMANDS_MAX
    h = Hub()
    for _ in range(COMMANDS_MAX + 50):
        h.put_command({"cmd": "say", "text": "x"})
    h.put_command({"cmd": "reset_arm"})
    got = _drain(h)
    assert len(got) == COMMANDS_MAX + 1 and got[0] == {"cmd": "reset_arm"}


@pytest.mark.parametrize("filler", ["voice", "say"])
@pytest.mark.parametrize("text", ["don't reset", "should I reset the arm", "I reset it", "hello there", "undo that move"])
def test_a_stop_and_a_reset_arrive_first_through_256_non_urgent_items(filler: str, text: str) -> None:
    from web.server import COMMANDS_MAX
    h = Hub()
    for _ in range(COMMANDS_MAX):
        h.put_command({"cmd": filler, "text": text})
    h.put_command({"cmd": "voice", "text": "stop"})
    h.put_command({"cmd": "reset_arm"})
    h.put_command({"cmd": "say", "text": "stop"})  # a second stop coalesces
    got = _drain(h)
    assert got[:2] == [{"cmd": "reset_arm"}, {"cmd": "say", "text": "stop"}]  # the newer stop replaced the older
    assert len(got) == COMMANDS_MAX + 2


def test_a_typed_reset_and_a_stop_are_held_like_spoken_ones() -> None:
    from web.server import COMMANDS_MAX
    h = Hub()
    for _ in range(COMMANDS_MAX):
        h.put_command({"cmd": "voice", "text": "reset"})  # urgent but queued in order
    h.put_command({"cmd": "say", "text": "please reset the arm"})
    h.put_command({"cmd": "voice", "text": "freeze"})
    got = _drain(h)
    assert got[0]["text"] == "please reset the arm" and got[1]["text"] == "freeze" and len(got) == COMMANDS_MAX + 2


def test_a_full_queue_still_drops_a_plain_command() -> None:
    from web.server import COMMANDS_MAX
    h = Hub()
    for _ in range(COMMANDS_MAX):
        h.put_command({"cmd": "new_game"})
    h.put_command({"cmd": "voice", "text": "nice weather"})
    assert len(_drain(h)) == COMMANDS_MAX


@pytest.mark.parametrize(("expected", "texts"), [
    ("reset", ["reset", "reset the arm", "please reset", "can you reset the arm", "ok continue", "undo"]),
    ("stop", ["stop", "wait", "ok stop please", "hold on", "Roberto, STOP now", "please freeze the game"]),
    (None, ["I reset it", "undo that move", "don't reset", "I can't wait to win", "wait?"]),
])
def test_only_urgent_voice_commands_get_queue_priority(expected, texts) -> None:
    from web.server import _urgent

    for text in texts:
        assert _urgent({"cmd": "voice", "text": text}) == expected, text


@pytest.mark.parametrize("origin", [None, "http://localhost:8000", "http://127.0.0.1:8000"])
def test_ws_accepts_local_and_headerless_clients(client: TestClient, origin: str | None) -> None:
    headers = {"origin": origin} if origin else {}
    with client.websocket_connect("/ws", headers=headers) as ws:
        ws.send_json({"cmd": "reset_arm"})
        assert ws.receive_json()


@pytest.mark.parametrize("origin", ["http://evil.example", "null", "http://localhost.evil.example"])
def test_ws_refuses_a_foreign_origin(hub: Hub, client: TestClient, origin: str) -> None:
    from starlette.websockets import WebSocketDisconnect

    with pytest.raises(WebSocketDisconnect) as e, client.websocket_connect("/ws", headers={"origin": origin}):
        pass
    assert e.value.code == 1008 and hub.next_command() is None


def test_the_configured_host_may_open_the_ws(hub: Hub) -> None:
    c = TestClient(create_app(hub, host="192.168.1.5"))
    with c.websocket_connect("/ws", headers={"origin": "http://192.168.1.5:8000"}):
        pass
    with pytest.raises(Exception), c.websocket_connect("/ws", headers={"origin": "http://192.168.1.6:8000"}):  # noqa: B017
        pass


def test_post_voice_refuses_a_foreign_origin(client: TestClient) -> None:
    r = client.post("/voice", content=b"x", headers={"origin": "http://evil.example"})
    assert r.status_code == 403


def test_a_wildcard_bind_never_trusts_the_host_header() -> None:
    from web.server import origin_ok
    own = {"kai-mac.local", "192.168.1.5"}
    assert not origin_ok("http://attacker.example:8000", "0.0.0.0", 8000, (), own)
    assert origin_ok("http://192.168.1.5:8000", "0.0.0.0", 8000, (), own)
    assert origin_ok("http://KAI-MAC.local:8000", "0.0.0.0", 8000, (), own)
    assert not origin_ok("http://192.168.1.5:8000", "127.0.0.1", 8000, (), own)  # not a wildcard bind


@pytest.mark.parametrize("origin, ok", [
    (None, True),
    ("http://localhost:8000", True),
    ("http://LocalHost:8000", True),
    ("http://127.0.0.1:8000", True),
    ("http://[::1]:8000", True),
    ("http://localhost:9999", False),
    ("http://127.0.0.1", False),
    ("http://10.0.0.7:8000", True),
    ("http://10.0.0.7:81", False),
    ("http://[bad", False),
    ("null", False),
    ("http://evil.example:8000", False),
])
def test_origin_ok_cases(origin: str | None, ok: bool) -> None:
    from web.server import origin_ok
    assert origin_ok(origin, "10.0.0.7", 8000) is ok


def test_an_allow_origin_url_is_accepted_exactly() -> None:
    from web.server import origin_ok
    extra = ["http://tablet.lan:8000"]
    assert origin_ok("http://Tablet.lan:8000", "127.0.0.1", 8000, extra)
    assert not origin_ok("http://tablet.lan:8001", "127.0.0.1", 8000, extra)
    assert not origin_ok("https://tablet.lan:8000", "127.0.0.1", 8000, extra)
    assert not origin_ok("http://other.lan:8000", "127.0.0.1", 8000, extra)


def test_the_help_names_allow_origin(capsys: pytest.CaptureFixture[str]) -> None:
    from web.server import main
    with pytest.raises(SystemExit):
        main(["--help"])
    assert "--allow-origin" in capsys.readouterr().out
