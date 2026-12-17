"""mac/person.py: the person reader's decisions, without a camera or a model."""

from __future__ import annotations

import importlib.util
import json
import re
import subprocess
import sys
import time
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from mac import person as PR  # noqa: N812

HAPPY = {"happiness": 0.9, "neutral": 0.1}
FACE = (100, 80, 120, 120)
ROOT = Path(__file__).resolve().parents[1]


def hand(wrist_x: float = 0.5, wrist_y: float = 0.4) -> list[tuple[float, float, float]]:
    """21 MediaPipe landmarks, all at the wrist: only the wrist matters here."""
    return [(wrist_x, wrist_y, 0.0)] * 21


def reading(t: float, face=FACE, scores=None, gesture="none", hnd=None) -> PR.Reading:
    return PR.Reading(face=face, scores=scores or {}, gesture=gesture, hand=hnd, t=t)


def run(state: PR.PersonState, readings: list[PR.Reading]) -> list[PR.PersonEvent]:
    out: list[PR.PersonEvent] = []
    for r in readings:
        out += state.update(r)
    return out


def kinds(events: list[PR.PersonEvent], kind: str) -> list[str]:
    return [e.value for e in events if e.kind == kind]


def test_largest_face_wins() -> None:
    assert PR.largest_face([(0, 0, 40, 40), (100, 50, 90, 90)]) == (100, 50, 90, 90)
    assert PR.largest_face([]) is None


def test_mood_needs_sustained_readings() -> None:
    st = PR.PersonState()
    n = PR.MOOD_MIN_READINGS
    ev = run(st, [reading(i * 0.1, scores=HAPPY) for i in range(n - 1)])
    assert kinds(ev, "mood") == []
    ev = st.update(reading(n * 0.1, scores=HAPPY))
    assert kinds(ev, "mood") == ["happiness"]
    assert kinds(st.update(reading(n * 0.1 + 0.1, scores=HAPPY)), "mood") == []  # said once


def test_gesture_needs_hold_and_raised_hand() -> None:
    st = PR.PersonState()
    held = [reading(i * 0.1, gesture="thumbs_up", hnd=hand(wrist_y=0.4)) for i in range(8)]
    ev = run(st, held)
    assert kinds(ev, "gesture") == ["thumbs_up"]
    ev = run(st, [reading(0.8 + i * 0.1, gesture="none") for i in range(8)])
    assert kinds(ev, "gesture") == ["none"]  # the held gesture ended


def test_a_flick_shorter_than_the_hold_is_nothing() -> None:
    st = PR.PersonState()
    ev = run(st, [reading(i * 0.1, gesture="thumbs_down", hnd=hand()) for i in range(4)])
    ev += run(st, [reading(0.4 + i * 0.1, gesture="none") for i in range(8)])
    assert kinds(ev, "gesture") == []


def test_open_palm_low_is_placing_not_a_gesture() -> None:
    st = PR.PersonState()
    low = [reading(i * 0.1, gesture="open_palm", hnd=hand(wrist_y=0.8)) for i in range(20)]
    assert kinds(run(st, low), "gesture") == []


def test_wave_needs_three_swings() -> None:
    st = PR.PersonState()
    xs = [0.45, 0.55, 0.45, 0.55, 0.45, 0.55, 0.45]
    ev = run(st, [reading(i * 0.2, hnd=hand(wrist_x=x)) for i, x in enumerate(xs)])
    assert kinds(ev, "gesture") == ["wave"]
    st2 = PR.PersonState()
    jitter = [0.50, 0.51, 0.50, 0.51, 0.50, 0.51, 0.50]
    assert kinds(run(st2, [reading(i * 0.2, hnd=hand(wrist_x=x)) for i, x in enumerate(jitter)]), "gesture") == []


def test_arrived_and_left() -> None:
    st = PR.PersonState()
    assert kinds(st.update(reading(0.0)), "arrived") == [""] and st.present
    ev = run(st, [reading(0.1 + i * 0.3, face=None) for i in range(8)])  # 2.2 s without a face
    assert [e.kind for e in ev] == ["left"] and not st.present


def test_missing_models_give_no_events(tmp_path: Path) -> None:
    class Cap:
        def set(self, *a: object) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            time.sleep(0.02)
            return True, np.full((480, 640, 3), 120, np.uint8)

        def release(self) -> None:
            pass

    reader = PR.PersonReader(0, models=tmp_path, log=lambda s: None, cap=Cap())
    try:
        time.sleep(0.3)
        assert reader.poll() == [] and reader.present is False
    finally:
        reader.stop()


def test_person_camera_index_by_name() -> None:
    cams = [("MacBook Air Camera", "6C707041-05AC"), ("Intel(R) RealSense(TM) Depth Camera 435 with RGB Module RGB", "0x1100")]
    assert PR.person_camera_index(cams) == 1  # OpenCV numbers cameras by unique ID
    assert PR.person_camera_index([("Intel RealSense RGB", "0x11")]) is None
    assert PR.person_camera_index(None) is None


# final review fixes (2026-11-27)


def test_a_waving_open_hand_is_a_wave_not_a_palm() -> None:
    st = PR.PersonState()
    xs = [0.45, 0.55, 0.45, 0.55, 0.45, 0.55, 0.45, 0.55]
    ev = run(st, [reading(i * 0.2, gesture="open_palm", hnd=hand(wrist_x=x)) for i, x in enumerate(xs)])
    assert kinds(ev, "gesture") == ["wave"]  # MediaPipe calls a waving hand Open_Palm


def test_a_quiet_camera_ends_a_held_gesture() -> None:
    st = PR.PersonState()
    ev = run(st, [reading(i * 0.1, gesture="open_palm", hnd=hand()) for i in range(10)])
    assert kinds(ev, "gesture") == ["open_palm"]
    # no frames: PersonReader feeds a reading without face or hand
    ev = run(st, [PR.Reading(None, {}, "none", None, 1.0 + i * 0.1) for i in range(8)])
    assert kinds(ev, "gesture") == ["none"]


def test_the_players_hand_counts_not_a_bystanders() -> None:
    size = (640, 480)
    face = (280, 100, 80, 80)  # the player, centre (320, 140)
    near = ("thumbs_up", hand(wrist_x=0.62, wrist_y=0.40))  # (397, 192): beside the face
    far = ("open_palm", hand(wrist_x=0.05, wrist_y=0.30))  # (32, 144): someone at the edge
    assert PR.pick_hand([far, near], face, size) == near
    assert PR.pick_hand([far], face, size) == ("none", None)  # only a bystander's hand
    assert PR.pick_hand([far, near], None, size) == far  # no face known: the first hand
    assert PR.pick_hand([], face, size) == ("none", None)


def test_the_reader_keeps_the_hand_by_the_last_face(tmp_path: Path) -> None:
    class Cap:
        def set(self, *a: object) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            time.sleep(0.02)
            return False, None

        def release(self) -> None:
            pass

    reader = PR.PersonReader(0, models=tmp_path, log=lambda s: None, cap=Cap())
    reader.stop()
    faces = [[(280, 100, 80, 80)], []]  # a face, then the raised palm hides it
    reader.faces = lambda frame: faces.pop(0)
    far = ("open_palm", hand(wrist_x=0.05, wrist_y=0.30))
    near = ("open_palm", hand(wrist_x=0.55, wrist_y=0.35))
    reader.hands = lambda rgb, t: [far, near]
    frame = np.full((480, 640, 3), 120, np.uint8)
    assert reader.reading(frame, 0.0).hand == near[1]
    assert reader.reading(frame, 0.5).hand == near[1]  # still the player's hand


def test_a_reader_error_counts_as_nobody(tmp_path: Path) -> None:
    class Cap:
        def set(self, *a: object) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            time.sleep(0.02)
            return True, np.full((480, 640, 3), 120, np.uint8)

        def release(self) -> None:
            pass

    def boom(frame: np.ndarray) -> list:
        raise RuntimeError("model failed")

    reader = PR.PersonReader(0, models=tmp_path, log=lambda s: None, cap=Cap())
    try:
        reader.faces = boom
        reader.state.present, reader.state._last_face = True, time.monotonic() - 5.0
        time.sleep(0.4)
        assert [e.kind for e in reader.poll()] == ["left"]  # not stuck as before the error
    finally:
        reader.stop()


# more gestures and moods (2026-11-28)

CANNED = {"Thumb_Up": "thumbs_up", "Thumb_Down": "thumbs_down", "Open_Palm": "open_palm",
          "Victory": "victory", "Pointing_Up": "pointing_up", "Closed_Fist": "closed_fist",
          "ILoveYou": "i_love_you"}  # fmt: skip


def test_every_built_in_mediapipe_gesture_is_read() -> None:
    assert PR._CANNED == CANNED and set(PR.GESTURES) == set(CANNED.values())
    for g in PR.GESTURES:
        st = PR.PersonState()
        ev = run(st, [reading(i * 0.1, gesture=g, hnd=hand()) for i in range(8)])
        assert kinds(ev, "gesture") == [g], g


def test_a_quick_gesture_is_caught() -> None:
    st = PR.PersonState()
    ev = run(st, [reading(i * 0.1, gesture="victory", hnd=hand()) for i in range(5)])  # 0.4 s
    assert kinds(ev, "gesture") == ["victory"]


def test_a_subtle_smile_and_anger_are_moods() -> None:
    n = PR.MOOD_MIN_READINGS
    subtle = {"neutral": 0.6, "happiness": 0.35}  # neutral is stronger, the smile still counts
    assert kinds(run(PR.PersonState(), [reading(i * 0.1, scores=subtle) for i in range(n)]), "mood") == ["happiness"]
    cross = {"neutral": 0.5, "anger": 0.4}
    assert kinds(run(PR.PersonState(), [reading(i * 0.1, scores=cross) for i in range(n)]), "mood") == ["anger"]
    calm = {"neutral": 0.8, "sadness": 0.15}
    assert kinds(run(PR.PersonState(), [reading(i * 0.1, scores=calm) for i in range(3 * n)]), "mood") == []


def test_the_mood_starts_again_when_someone_comes_back() -> None:
    st = PR.PersonState()
    n = PR.MOOD_MIN_READINGS
    assert kinds(run(st, [reading(i * 0.1, scores=HAPPY) for i in range(n)]), "mood") == ["happiness"]
    run(st, [reading(1.0 + i * 0.3, face=None) for i in range(8)])  # gone
    back = run(st, [reading(5.0 + i * 0.1, scores=HAPPY) for i in range(n)])
    assert kinds(back, "mood") == ["happiness"]  # a new person, or the same one again: said again


# a quiet MediaPipe start (2026-11-28)

QUIET = r"""
import os, sys
from mac import person as PR
fds = len(os.listdir("/dev/fd"))
sys.stderr.write("before ")
try:
    with PR.quiet_stderr():
        sys.stderr.write("python noise\n")
        os.write(2, b"I0000 hand_gesture_recognizer_graph.cc:259] native noise\n")
        sys.stderr.write("partial")
        raise RuntimeError("model failed")
except RuntimeError as e:
    print(f"{e}, after", file=sys.stderr)
os.write(2, b"fd 2 after\n")
print(len(os.listdir("/dev/fd")) - fds, "fds left open")
"""

HANDS = r"""
import os, sys
from pathlib import Path
from mac import person as PR
hands = PR.load_hands(Path(sys.argv[1]))
assert hands is not None, "mediapipe did not load"
hands.close()
print("python after", file=sys.stderr)
os.write(2, b"fd 2 after\n")
"""

BROKEN = r"""
import os, sys
from pathlib import Path
from mac import person as PR
try:
    PR.load_hands(Path(sys.argv[1]))
except Exception as e:  # lab_start.py reports a broken model with this
    print(f"raised {type(e).__name__}: {e}", file=sys.stderr)
os.write(2, b"fd 2 after\n")
"""
NATIVE_LOG = re.compile(r"^(INFO: |[IWEF]\d{4} )|DestroyAccelerator", re.M)


def test_quiet_stderr_drops_fd_2_and_puts_it_back_after_an_error() -> None:
    r = subprocess.run([sys.executable, "-c", QUIET], cwd=ROOT, capture_output=True, text=True, timeout=30)
    # flushed first; on an error what was written inside comes back (the reason a model
    # failed), then the error goes on and stderr works again
    assert r.stderr == (
        "before python noise\nI0000 hand_gesture_recognizer_graph.cc:259] native noise\npartial\n"
        "model failed, after\nfd 2 after\n"
    )
    assert r.stdout == "0 fds left open\n"


def test_mediapipe_starts_and_closes_without_native_log_lines() -> None:
    task = PR.MODELS / "gesture_recognizer.task"
    if not task.exists() or importlib.util.find_spec("mediapipe") is None:
        pytest.skip("needs mediapipe and ~/hri_models/gesture_recognizer.task")
    r = subprocess.run([sys.executable, "-c", HANDS, str(task)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    assert r.returncode == 0, r.stderr
    assert NATIVE_LOG.search(r.stderr) is None, r.stderr
    assert r.stderr.endswith("python after\nfd 2 after\n")


def test_a_broken_model_still_raises_and_stderr_comes_back(tmp_path: Path) -> None:
    if importlib.util.find_spec("mediapipe") is None:
        pytest.skip("needs mediapipe")
    task = tmp_path / "gesture_recognizer.task"
    task.write_bytes(b"not a model")
    r = subprocess.run([sys.executable, "-c", BROKEN, str(task)], cwd=ROOT, capture_output=True, text=True, timeout=60)
    # create_from_options' own error, raised; quiet_stderr replays the native logs on failure; fd 2 works afterwards
    assert re.search(r"^raised (RuntimeError|ValueError): ", r.stderr, re.M) and r.stderr.endswith("fd 2 after\n"), r.stderr


# telemetry (audit C9, 2026-11-30)

FRAME = np.full((480, 640, 3), 120, np.uint8)


def cat(name: str, score: float) -> SimpleNamespace:
    return SimpleNamespace(category_name=name, score=score)


class FakeRecognizer:
    """MediaPipe's GestureRecognizer as _Hands sees it: hand_landmarks and gestures per hand."""

    def __init__(self, hands: list[tuple[tuple[float, float], list[SimpleNamespace]]]) -> None:
        self.hands = hands

    def recognize_for_video(self, image: object, ms: int) -> SimpleNamespace:
        marks = [[SimpleNamespace(x=x, y=y, z=0.0)] * 21 for (x, y), _ in self.hands]
        return SimpleNamespace(hand_landmarks=marks, gestures=[cats for _, cats in self.hands])


class DeadCap:
    def set(self, *a: object) -> bool:
        return True

    def read(self) -> tuple[bool, None]:
        time.sleep(0.02)
        return False, None

    def release(self) -> None:
        pass


def still_reader(tmp_path: Path, debug: bool = False, log=None) -> PR.PersonReader:
    """A PersonReader whose thread is stopped: the test feeds frames by hand."""
    reader = PR.PersonReader(0, models=tmp_path, log=log or (lambda s: None), cap=DeadCap(), debug=debug)
    reader.stop()
    return reader


def test_the_hands_keep_every_categorys_score() -> None:
    rec = FakeRecognizer([((0.5, 0.4), [cat("None", 0.5), cat("Thumb_Up", 0.45), cat("Thumb_Down", 0.02)])])
    hands = PR._Hands(rec, lambda rgb: rgb)(FRAME, 0.0)
    assert len(hands) == 1
    h = hands[0]
    assert h.gesture == "thumbs_up" and h.landmarks[0] == (0.5, 0.4, 0.0)  # C4: a thumb under "None"
    assert h.scores == {"None": 0.5, "Thumb_Up": 0.45, "Thumb_Down": 0.02}


def test_load_hands_asks_mediapipe_for_every_category(monkeypatch: pytest.MonkeyPatch) -> None:
    task = PR.MODELS / "gesture_recognizer.task"
    if not task.exists() or importlib.util.find_spec("mediapipe") is None:
        pytest.skip("needs mediapipe and ~/hri_models/gesture_recognizer.task")
    from mediapipe.tasks.python import vision as mpv

    seen: list = []

    def create(opts: object) -> object:
        seen.append(opts)
        return SimpleNamespace(close=lambda: None)

    monkeypatch.setattr(mpv.GestureRecognizer, "create_from_options", create)
    assert PR.load_hands(task) is not None
    o = seen[0]
    canned = o.canned_gesture_classifier_options or o.canned_gestures_classifier_options
    assert canned.max_results == -1 and canned.score_threshold == 0.0


def test_telemetry_is_none_without_debug(tmp_path: Path) -> None:
    reader = still_reader(tmp_path)
    reader.faces = lambda frame: [(280, 100, 80, 80, 0.9)]
    for i in range(5):
        reader.read_frame(FRAME, i * 0.1)
    assert reader.telemetry() is None and reader.state.snapshot is None


def test_telemetry_says_what_the_reader_saw(tmp_path: Path) -> None:
    reader = still_reader(tmp_path, debug=True)
    reader.faces = lambda frame: [(280, 100, 80, 80, 0.91)]  # YuNet's box and score
    reader.emotion = lambda grey: {"neutral": 0.3, "happiness": 0.62, "sadness": 0.05, "anger": 0.03}
    thumb = PR.Hand("none", hand(wrist_x=0.55, wrist_y=0.35), {"None": 0.5, "Thumb_Up": 0.3, "Thumb_Down": 0.02})
    far = PR.Hand("open_palm", hand(wrist_x=0.0, wrist_y=0.1), {"Open_Palm": 0.9})
    reader.hands = lambda rgb, t: [far, thumb]
    for i in range(10):
        reader.read_frame(FRAME, i * 0.1)
    tel = reader.telemetry()
    assert tel is not None
    json.dumps(tel)  # JSON-able, for the hub
    assert tel["frame"] == [640, 480]
    assert tel["face"] == {"px": 80, "score": 0.91}
    near, by = sorted(tel["hands"], key=lambda h: h["face_widths"])
    assert near["gesture"] == "None" and near["score"] == 0.5
    assert near["thumb_up"] == 0.3 and near["thumb_down"] == 0.02  # not the top, still shown
    assert near["wrist"] == [0.55, 0.35] and near["raised"] is True
    assert 0.0 < near["face_widths"] < 2.0
    assert near["why"] == "low score" and near["counted"] is False
    assert by["why"] == "too far from the face" and by["face_widths"] > PR.HAND_FACE_MAX
    assert tel["fer"] == [["happiness", 0.62], ["neutral", 0.3], ["sadness", 0.05]]
    assert tel["mood"]["now"] == "happiness" and tel["mood"]["avg"]["happiness"] == 0.62
    assert tel["event"]["kind"] == "mood" and tel["event"]["value"] == "happiness"
    line = PR.format_telemetry(tel)
    assert "\n" not in line
    for part in ("640x480", "face 80px .91", "None .50", "up .30", "low score", "too far", "happiness .62"):
        assert part in line, part


def test_why_a_hand_sign_does_not_count() -> None:
    def why(readings: list[PR.Reading]) -> list[str]:
        st = PR.PersonState(debug=True)
        for r in readings:
            st.update(r)
        assert st.snapshot is not None
        return [h["why"] for h in st.snapshot["hands"]]

    def thumb(t: float, y: float = 0.4, gesture: str = "thumbs_up") -> PR.Reading:
        h = PR.Hand(gesture, hand(wrist_y=y), {"Thumb_Up": 0.9})
        return PR.Reading(FACE, {}, gesture, h.landmarks, t, hands=(h,))

    assert why([thumb(0.0)]) == ["flicker"]  # not held long enough yet
    assert why([thumb(i * 0.1) for i in range(6)]) == [""]  # counted
    assert why([thumb(0.0, y=0.95)]) == ["not raised"]  # low over the board
    assert why([thumb(0.0, gesture="none")]) == ["low score"]
    far = PR.Hand("thumbs_up", hand(wrist_x=0.95, wrist_y=0.95), {"Thumb_Up": 0.9})
    assert why([PR.Reading(FACE, {}, "none", None, 0.0, hands=(far,))]) == ["too far from the face"]


def test_the_debug_line_is_logged_once_a_second(tmp_path: Path) -> None:
    said: list[str] = []
    reader = still_reader(tmp_path, debug=True, log=said.append)
    said.clear()  # what the thread saw before it stopped (no frame)
    t0 = time.monotonic() + 10.0
    for i in range(20):  # 2 s at READ_HZ
        reader.read_frame(FRAME, t0 + i * 0.1)
    debug = [s for s in said if s.startswith(PR.DEBUG_PREFIX)]
    assert len(debug) == 2 and "640x480" in debug[0]
    quiet: list[str] = []
    reader = still_reader(tmp_path, log=quiet.append)
    for i in range(20):
        reader.read_frame(FRAME, t0 + i * 0.1)
    assert not [s for s in quiet if s.startswith(PR.DEBUG_PREFIX)]


def _person_check():
    spec = importlib.util.spec_from_file_location("person_check", ROOT / "scripts" / "person_check.py")
    assert spec is not None and spec.loader is not None
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_person_check_debug_prints_the_telemetry_twice_a_second(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    made: list[dict] = []
    tel = {"t": 0.0, "frame": [640, 480], "face": None, "hands": [], "fer": [],
           "mood": {"now": "", "avg": {}}, "held": "none", "event": None}  # fmt: skip

    class Fake:
        def __init__(self, index: int, debug: bool = False, log=print, **kw: object) -> None:
            made.append({"index": index, "debug": debug})
            self.debug = debug
            log(PR.DEBUG_PREFIX + "the reader's own throttled line")  # person_check drops it
            log("person reader: no faces")  # anything else is printed

        def telemetry(self) -> dict | None:
            return tel if self.debug else None

        def poll(self) -> list:
            return []

        def stop(self) -> None:
            pass

    monkeypatch.setattr(PR, "PersonReader", Fake)
    pc = _person_check()
    assert pc.main(["--index", "0", "--seconds", "1.05", "--debug"]) == 0
    out = capsys.readouterr().out
    assert made == [{"index": 0, "debug": True}]
    assert PR.DEBUG_PREFIX not in out and "person reader: no faces" in out
    assert 2 <= out.count("640x480") <= 3
    assert pc.main(["--index", "0", "--seconds", "0.3"]) == 0
    assert made[-1]["debug"] is False and "640x480" not in capsys.readouterr().out


# detector fixes (audit C3-C6, 2026-11-30)


def signs(st: PR.PersonState, frames: list[tuple[float, str]], y: float = 0.4) -> list[str]:
    """Gesture events for (t, sign) frames; "low" is the hand dropped below the face."""
    out: list[PR.PersonEvent] = []
    for t, g in frames:
        if g == "low":
            out += st.update(reading(t, gesture="thumbs_up", hnd=hand(wrist_y=0.95)))
        else:
            out += st.update(reading(t, gesture=g, hnd=hand(wrist_y=y)))
    return kinds(out, "gesture")


def test_one_missed_frame_does_not_restart_a_thumb() -> None:  # C3
    frames = [(0.0, "thumbs_up"), (0.1, "thumbs_up"), (0.2, "none"), (0.3, "thumbs_up"), (0.4, "thumbs_up")]
    assert signs(PR.PersonState(), frames) == ["thumbs_up"]  # held from 0.0, as if unbroken
    dipped = [(0.0, "thumbs_down"), (0.1, "low"), (0.2, "thumbs_down"), (0.3, "thumbs_down"), (0.4, "thumbs_down")]
    assert signs(PR.PersonState(), dipped) == ["thumbs_down"]  # the wrist dipped for one frame
    fist = [(0.0, "thumbs_up"), (0.1, "closed_fist"), (0.2, "thumbs_up"), (0.3, "thumbs_up"), (0.4, "thumbs_up")]
    assert signs(PR.PersonState(), fist) == ["thumbs_up"]  # MediaPipe's fist for one frame


def test_the_missed_frame_itself_never_completes_a_hold() -> None:  # C3
    st = PR.PersonState()
    assert signs(st, [(i * 0.1, "thumbs_up") for i in range(4)] + [(0.4, "none")]) == []
    assert signs(st, [(0.5, "thumbs_up")]) == ["thumbs_up"]  # the newest frame must show it


def test_two_missed_frames_restart_the_hold() -> None:  # C3
    frames = [(0.0, "thumbs_up"), (0.1, "thumbs_up"), (0.2, "none"), (0.3, "none")]
    frames += [(0.4, "thumbs_up"), (0.5, "thumbs_up"), (0.6, "thumbs_up"), (0.7, "thumbs_up")]
    st = PR.PersonState()
    assert signs(st, frames) == []
    assert signs(st, [(0.8, "thumbs_up")]) == ["thumbs_up"]  # 0.4 s from 0.4


def test_the_open_palm_survives_a_one_frame_flicker() -> None:
    """Lab 2026-12-09: a held palm restarted on one MediaPipe frame of "None";
    like the thumbs it now tolerates one missed frame, two in a row restart."""
    frames = [(0.0, "open_palm"), (0.1, "open_palm"), (0.2, "none"), (0.3, "open_palm"), (0.4, "open_palm")]
    assert signs(PR.PersonState(), frames) == ["open_palm"]
    broken = [(0.0, "open_palm"), (0.1, "none"), (0.2, "none"), (0.3, "open_palm"), (0.4, "open_palm")]
    assert signs(PR.PersonState(), broken) == []  # two missed frames: restarted at 0.3


def test_a_held_sign_ends_after_the_hold_as_before() -> None:
    st = PR.PersonState()
    assert signs(st, [(i * 0.1, "thumbs_up") for i in range(5)]) == ["thumbs_up"]
    ending = [(0.5 + i * 0.1, "none") for i in range(4)]  # 0.5 .. 0.8
    assert signs(st, ending) == []
    assert signs(st, [(0.9, "none")]) == ["none"]  # 0.4 s after the first frame without it


def test_a_thumb_counts_even_when_none_is_on_top() -> None:  # C4
    assert PR.THUMB_SCORE == 0.35
    choose = PR.choose_gesture
    assert choose({"None": 0.5, "Thumb_Up": 0.45, "Thumb_Down": 0.02}) == "thumbs_up"
    assert choose({"None": 0.6, "Thumb_Down": 0.35}) == "thumbs_down"  # at THUMB_SCORE counts
    assert choose({"None": 0.6, "Thumb_Up": 0.34}) == "none"  # under it does not
    assert choose({"Thumb_Up": 0.45, "None": 0.3}) == "thumbs_up"  # on top, under GESTURE_SCORE
    assert choose({"None": 0.4, "Thumb_Up": 0.36, "Thumb_Down": 0.38}) == "thumbs_down"  # the stronger thumb
    assert choose({"Closed_Fist": 0.6, "Thumb_Up": 0.38}) == "closed_fist"  # a sure other sign wins
    assert choose({"None": 0.5, "Victory": 0.45}) == "none"  # only the thumbs get the lower bar
    assert choose({"None": 0.9}) == "none" and choose({}) == "none"


def test_the_hands_read_a_thumb_under_none() -> None:  # C4, through _Hands
    rec = FakeRecognizer([((0.5, 0.4), [cat("None", 0.55), cat("Thumb_Down", 0.4), cat("Closed_Fist", 0.05)])])
    assert [h.gesture for h in PR._Hands(rec, lambda rgb: rgb)(FRAME, 0.0)] == ["thumbs_down"]
    rec = FakeRecognizer([((0.5, 0.4), [cat("None", 0.7), cat("Thumb_Up", 0.2)])])
    assert [h.gesture for h in PR._Hands(rec, lambda rgb: rgb)(FRAME, 0.0)] == ["none"]


SMALL_FACE = (300, 100, 60, 60)  # centre (330, 130), 60 px wide


def beside(widths: float) -> list[tuple[float, float, float]]:
    """A wrist `widths` face widths to the right of SMALL_FACE, at its height."""
    return hand(wrist_x=(330 + widths * 60) / 640, wrist_y=130 / 480)


def test_a_thumb_held_out_toward_the_robot_counts() -> None:  # C5
    assert PR.HAND_FACE_MAX == 4.0 and PR.PALM_FACE_MAX == 3.0
    size = (640, 480)
    thumb = ("thumbs_up", beside(3.8))
    assert PR.pick_hand([thumb], SMALL_FACE, size) == thumb
    assert PR.pick_hand([("thumbs_up", beside(4.5))], SMALL_FACE, size) == ("none", None)  # a bystander


def test_the_open_palm_keeps_three_face_widths() -> None:  # it holds the arm
    size = (640, 480)
    assert PR.pick_hand([("open_palm", beside(3.5))], SMALL_FACE, size) == ("none", None)
    assert PR.pick_hand([("open_palm", beside(2.5))], SMALL_FACE, size)[0] == "open_palm"


def test_the_reader_reports_a_thumb_four_face_widths_out(tmp_path: Path) -> None:  # C5, end to end
    reader = still_reader(tmp_path, debug=True)
    reader.poll()
    reader.faces = lambda frame: [SMALL_FACE]
    thumb = PR.Hand("thumbs_up", beside(3.8), {"Thumb_Up": 0.8})
    reader.hands = lambda rgb, t: [thumb]
    t0 = time.monotonic() + 10.0
    for i in range(6):
        reader.read_frame(FRAME, t0 + i * 0.1)
    assert [e.value for e in reader.poll() if e.kind == "gesture"] == ["thumbs_up"]
    tel = reader.telemetry()
    assert tel is not None and tel["hands"][0]["why"] == "" and tel["hands"][0]["face_widths"] == 3.8
    reader.hands = lambda rgb, t: [PR.Hand("open_palm", beside(3.5), {"Open_Palm": 0.9})]
    reader.read_frame(FRAME, t0 + 1.0)
    tel = reader.telemetry()
    assert tel is not None and tel["hands"][0]["why"] == "too far from the face"


LOW_FACE = (300, 250, 60, 60)  # low in the frame: bottom edge 310 px, plus one face height 370 px (0.77)


def held(gesture: str, y: float, face=LOW_FACE, player=None) -> list[str]:
    st = PR.PersonState()
    ev = run(st, [PR.Reading(face, {}, gesture, hand(wrist_y=y), i * 0.1, player=player) for i in range(6)])
    return kinds(ev, "gesture")


def test_a_thumb_is_raised_relative_to_the_face() -> None:  # C6
    assert PR.hand_raised(hand(wrist_y=0.72), "thumbs_up", LOW_FACE, (640, 480))  # 346 px < 370
    assert not PR.hand_raised(hand(wrist_y=0.72))  # below RAISED_Y: the old rule alone says no
    assert held("thumbs_up", 0.72) == ["thumbs_up"]
    assert held("thumbs_down", 0.72) == ["thumbs_down"]
    assert held("thumbs_up", 0.72, face=None, player=LOW_FACE) == ["thumbs_up"]  # the last face seen
    assert held("thumbs_up", 0.4, face=SMALL_FACE) == ["thumbs_up"]  # above RAISED_Y still counts


def test_a_thumb_low_over_the_board_still_never_counts() -> None:  # C6
    assert held("thumbs_up", 0.9) == []  # 432 px: below the face line and RAISED_Y
    assert held("thumbs_down", 0.95, face=SMALL_FACE) == []
    assert held("thumbs_up", 0.75, face=None) == []  # no face known: RAISED_Y


def test_the_open_palm_keeps_raised_y() -> None:  # it holds the arm
    assert not PR.hand_raised(hand(wrist_y=0.72), "open_palm", LOW_FACE, (640, 480))
    assert held("open_palm", 0.72) == []
    assert held("victory", 0.72) == []  # only the thumbs are measured against the face


# natural smiles (lab polish, 2026-11-30)

SMILE = (0.40, 0.35, 0.45, 0.38, 0.42)  # FER+ happiness on the frames that see the smile


def natural_smile(i: int) -> dict[str, float]:
    """A natural smile: FER+ drops back to neutral every third frame."""
    if i % 3 == 0:
        return {"neutral": 0.9, "happiness": 0.05}
    h = SMILE[i % len(SMILE)]
    return {"neutral": 0.95 - h, "happiness": h}


def moods(scores: list[dict[str, float]]) -> list[str]:
    return kinds(run(PR.PersonState(), [reading(i * 0.1, scores=s) for i, s in enumerate(scores)]), "mood")


def test_a_natural_smile_is_happy() -> None:
    st = PR.PersonState()
    ev: list[PR.PersonEvent] = []
    peak = 0.0
    for i in range(3 * PR.MOOD_WINDOW):
        ev += st.update(reading(i * 0.1, scores=natural_smile(i)))
        peak = max(peak, st.mood_average()["happiness"])
    assert peak < PR.MOOD_MIN  # the average never reaches the other moods' bar
    assert kinds(ev, "mood") == ["happiness"]


def test_a_neutral_face_with_a_smile_spike_is_not_happy() -> None:
    calm = {"neutral": 0.85, "happiness": 0.10}
    spike = {"neutral": 0.45, "happiness": 0.50}
    one = [spike if i == 9 else calm for i in range(3 * PR.MOOD_WINDOW)]
    two = [spike if i in (9, 20) else calm for i in range(3 * PR.MOOD_WINDOW)]
    pair = [spike if i in (9, 10) else calm for i in range(3 * PR.MOOD_WINDOW)]
    assert moods(one) == [] and moods(two) == [] and moods(pair) == []


def test_a_steady_faint_happiness_is_not_a_smile() -> None:
    # FER+ never sees a smile, only a resting face it scores a bit happy: neutral
    assert moods([{"neutral": 0.7, "happiness": 0.26} for _ in range(3 * PR.MOOD_WINDOW)]) == []


def test_the_other_moods_keep_mood_min() -> None:
    for m in ("sadness", "surprise", "anger"):
        mixed = [{"neutral": 0.9, m: 0.05} if i % 3 == 0 else {"neutral": 0.55, m: 0.40} for i in range(45)]
        assert moods(mixed) == [], m  # the same mix as a natural smile: under MOOD_MIN
        assert moods([{"neutral": 0.6, m: 0.35} for _ in range(20)]) == [m]


def test_a_faint_smile_does_not_hide_a_stronger_mood() -> None:
    both = {"neutral": 0.3, "happiness": 0.25, "anger": 0.40}
    assert moods([both for _ in range(20)]) == ["anger"]


# a thumb at the frame's bottom edge (review, 2026-11-30)

CLOSE_FACE = (250, 140, 170, 170)  # close to the camera: bottom 310 px, plus one face height 480 px


def test_a_thumb_at_the_bottom_edge_never_counts() -> None:
    size = (640, 480)
    assert PR.SIGN_FLOOR_Y == 0.78 and "thumbs_down" not in PR.SIGNS_WITHOUT_FACE  # down: stricter
    # the reviewer's case: a hand putting a cube down, wrist at the bottom, reads thumbs down
    assert not PR.hand_raised(hand(wrist_y=0.97), "thumbs_down", CLOSE_FACE, size)
    assert held("thumbs_down", 0.97, face=CLOSE_FACE) == []
    assert held("thumbs_down", 0.97, face=None, player=CLOSE_FACE) == []  # the last face seen
    assert held("thumbs_up", 0.95, face=CLOSE_FACE) == []
    assert held("thumbs_down", 0.87, face=CLOSE_FACE) == []
    assert held("thumbs_up", 0.87, face=CLOSE_FACE) == []  # under SIGN_FLOOR_Y: a hand at the table
    assert held("thumbs_up", 0.77, face=CLOSE_FACE) == ["thumbs_up"]


def test_a_thumbs_down_at_chest_height_still_counts_with_a_close_face() -> None:
    assert PR.hand_raised(hand(wrist_y=0.78), "thumbs_down", CLOSE_FACE, (640, 480))  # 374 px
    assert held("thumbs_down", 0.78, face=CLOSE_FACE) == ["thumbs_down"]
    assert held("thumbs_down", 0.5, face=CLOSE_FACE) == ["thumbs_down"]  # at the face


def test_a_thumb_up_with_a_far_face_counts_above_sign_y_only() -> None:
    assert held("thumbs_up", 0.4, face=SMALL_FACE) == ["thumbs_up"]
    assert held("thumbs_up", 0.7, face=SMALL_FACE) == ["thumbs_up"]  # above SIGN_Y, the face aside (lab 2026-12-09)
    assert held("thumbs_up", 0.75, face=SMALL_FACE) == []  # below SIGN_Y and the face line
    assert held("thumbs_up", 0.72) == ["thumbs_up"]  # LOW_FACE, as in C6


def test_why_a_thumb_at_the_bottom_edge_does_not_count() -> None:
    st = PR.PersonState(debug=True)
    for i in range(6):
        h = PR.Hand("thumbs_down", hand(wrist_y=0.97), {"Thumb_Down": 0.7})
        st.update(PR.Reading(CLOSE_FACE, {}, "thumbs_down", h.landmarks, i * 0.1, hands=(h,)))
    snap = st.snapshot
    assert snap is not None
    assert snap["held"] == "none" and snap["candidate"][0] == "none"  # the hold never starts
    hd = snap["hands"][0]
    assert hd["raised"] is False and hd["counted"] is False and hd["why"] == "low (bottom edge)"
    assert "at 0.50,0.97 low 1.4w: low (bottom edge)" in PR.format_telemetry(snap)
    # a hand low under a far face keeps the old reason
    h = PR.Hand("thumbs_up", hand(wrist_y=0.95), {"Thumb_Up": 0.9})
    st.update(PR.Reading(FACE, {}, "thumbs_up", h.landmarks, 1.0, hands=(h,)))
    assert st.snapshot is not None and st.snapshot["hands"][0]["why"] == "not raised"


# coarse age bucket (2026-12-05)

YOUNG, ADULT, SENIOR = (0.8, 0.15, 0.05), (0.1, 0.8, 0.1), (0.05, 0.15, 0.8)


def aged(t: float, age: tuple[float, float, float] | None, face=FACE) -> PR.Reading:
    return PR.Reading(face=face, scores={}, gesture="none", hand=None, t=t, age=age)


def test_the_age_bucket_is_the_median_of_confident_readings_once_per_arrival() -> None:
    st = PR.PersonState()
    seq = [SENIOR, YOUNG, SENIOR, (0.4, 0.35, 0.25), SENIOR, ADULT, SENIOR, SENIOR, SENIOR]
    ev = run(st, [aged(i * 0.1, a) for i, a in enumerate(seq)])
    assert kinds(ev, "age") == ["senior"]  # one young frame never flips it; the unsure one is skipped
    assert st.age_done and kinds(run(st, [aged(1.0 + i * 0.1, YOUNG) for i in range(10)]), "age") == []


def test_a_new_arrival_is_read_afresh_and_an_unsure_face_gives_no_bucket() -> None:
    st = PR.PersonState()
    run(st, [aged(i * 0.1, YOUNG) for i in range(PR.AGE_READINGS)])
    run(st, [aged(1.0 + i * 0.5, None, face=None) for i in range(6)])  # gone past LEFT_AFTER_S
    assert not st.present and not st.age_done
    ev = run(st, [aged(5.0 + i * 0.1, ADULT) for i in range(PR.AGE_READINGS)])
    assert kinds(ev, "age") == ["adult"]
    st2 = PR.PersonState()
    unsure = (0.4, 0.35, 0.25)
    ev = run(st2, [aged(i * 0.1, unsure) for i in range(PR.AGE_MAX_TRIES)])
    assert kinds(ev, "age") == [] and st2.age_done  # given up: the style stays


def test_age_folds_eight_ranges_into_three_and_needs_its_file(tmp_path: Path) -> None:
    p = PR.fold_age([0.1, 0.0, 0.0, 0.1, 0.3, 0.2, 0.1, 0.2])
    assert p == pytest.approx((0.5, 0.3, 0.2))
    assert PR.load_age(tmp_path / PR.AGE_MODEL) is None  # no weights: a clean no-op
    assert PR.age_crop(np.zeros((480, 640, 3), np.uint8), (600, 10, 60, 100)).shape[:2] == (100, 60)
    st = PR.PersonState(debug=True)
    st.update(aged(0.0, YOUNG))
    assert st.snapshot is not None and "age" not in st.snapshot  # never in the telemetry


def test_the_reader_skips_the_age_net_when_switched_off(tmp_path: Path) -> None:
    (tmp_path / PR.AGE_MODEL).write_bytes(b"not a model")

    class Cap:
        def set(self, *a: object) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            time.sleep(0.02)
            return False, np.zeros((1, 1, 3), np.uint8)

        def release(self) -> None:
            pass

    reader = PR.PersonReader(0, models=tmp_path, log=lambda s: None, cap=Cap(), age=False, age_models=tmp_path)
    try:
        assert reader.age is None  # --no-age-style: the file is never even opened
    finally:
        reader.stop()


def test_a_corrupt_age_model_never_ends_the_reader(tmp_path: Path) -> None:
    bad = tmp_path / PR.AGE_MODEL
    bad.write_bytes(b"not an onnx file")
    said: list[str] = []
    assert PR.load_age(bad, said.append) is None and len(said) == 1 and "did not load" in said[0]


def test_an_age_model_failing_on_a_frame_switches_itself_off(tmp_path: Path) -> None:
    class Cap:
        def set(self, *a: object) -> bool:
            return True

        def read(self) -> tuple[bool, np.ndarray]:
            time.sleep(0.02)
            return False, np.zeros((1, 1, 3), np.uint8)

        def release(self) -> None:
            pass

    said: list[str] = []
    reader = PR.PersonReader(0, models=tmp_path, log=said.append, cap=Cap(), age_models=tmp_path)
    try:
        calls: list[int] = []

        def boom(crop: np.ndarray) -> tuple[float, float, float]:
            calls.append(1)
            raise ValueError("bad input shape")

        reader.faces = lambda frame: [(200, 100, 120, 140, 0.95)]
        reader.age = boom
        frame = np.zeros((480, 640, 3), np.uint8)
        r1 = reader.reading(frame, 0.0)
        r2 = reader.reading(frame, 0.1)
        assert r1.face is not None and r2.face is not None  # the face still counts
        assert reader.age is None and calls == [1]
        assert len([s for s in said if "age model failed" in s]) == 1
    finally:
        reader.stop()


# signs with the face clipped or hidden (lab 2026-12-09)


def test_a_thumbs_down_without_a_face_still_needs_raised_y() -> None:
    """A hand reaching down to put a cube looks like a thumbs down."""
    assert held("thumbs_down", 0.7, face=None) == []
    assert held("thumbs_down", 0.55, face=None) == ["thumbs_down"]


@pytest.mark.parametrize("gesture", ["open_palm", "thumbs_up"])
def test_a_sign_counts_without_a_face_above_sign_y(gesture: str) -> None:
    """A standing player's face clips the top of the laptop picture, or the
    raised hand hides it: the sign still counts above SIGN_Y."""
    assert held(gesture, 0.7, face=None) == [gesture]
    assert held(gesture, 0.5, face=None) == [gesture]


@pytest.mark.parametrize("gesture", ["open_palm", "thumbs_up", "thumbs_down"])
def test_a_hand_at_the_table_never_counts(gesture: str) -> None:
    assert held(gesture, 0.8, face=None) == []
    assert held(gesture, 0.8, face=CLOSE_FACE) == []  # under SIGN_FLOOR_Y, whatever the face


def test_the_last_face_stands_in_while_the_hand_hides_it() -> None:
    """A thumbs down at chest height counts by the face (0.72-0.78); with the
    face hidden by the hand the last box seen within FACE_RECENT_S is used."""
    st = PR.PersonState()
    run(st, [PR.Reading(CLOSE_FACE, {}, "none", None, 0.0)])
    ev = run(st, [PR.Reading(None, {}, "thumbs_down", hand(wrist_y=0.76), 0.1 + i * 0.1) for i in range(6)])
    assert kinds(ev, "gesture") == ["thumbs_down"]
    st2 = PR.PersonState()
    run(st2, [PR.Reading(CLOSE_FACE, {}, "none", None, 0.0)])
    late = run(st2, [PR.Reading(None, {}, "thumbs_down", hand(wrist_y=0.76), 5.0 + i * 0.1) for i in range(6)])
    assert kinds(late, "gesture") == []  # too long ago: no face to measure against


def test_a_held_palm_that_settles_a_little_is_not_a_wave() -> None:
    st = PR.PersonState()
    xs = [0.50, 0.52, 0.49, 0.53, 0.51, 0.50]  # 4 % of the width: a hand settling
    ev = run(st, [PR.Reading(None, {}, "open_palm", hand(wrist_x=x, wrist_y=0.5), i * 0.1) for i, x in enumerate(xs)])
    assert kinds(ev, "gesture") == ["open_palm"]
    st2 = PR.PersonState()
    xs2 = [0.40, 0.55, 0.40, 0.55, 0.40, 0.55]  # 15 %: a wave, not a hold
    ev2 = run(st2, [PR.Reading(None, {}, "open_palm", hand(wrist_x=x, wrist_y=0.5), i * 0.1) for i, x in enumerate(xs2)])
    assert "open_palm" not in kinds(ev2, "gesture")
