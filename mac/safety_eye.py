"""Camera capture and face presence.

CameraThread holds the latest frame of a camera; the runner uses it for the
board camera, whose frames feed the guard (core/safety.py). The face helpers
serve the laptop camera, which sees only the player and guards nothing.
"""
from __future__ import annotations

import contextlib
import json
import re
import subprocess
import threading
import time
from collections.abc import Callable, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import cv2
import numpy as np

FACE_WIDTH_M = 0.15
CONFIG = Path.home() / ".hri" / "macro.json"
YUNET = Path.home() / "hri_models" / "yunet.onnx"

Faces = Callable[[np.ndarray], Sequence[float]]  # frame -> face widths in px


def distance_from_width(width_px: float, fx: float) -> float:
    return fx * FACE_WIDTH_M / max(width_px, 1.0)


def yunet_faces(model: Path = YUNET, score: float = 0.8) -> Faces | None:
    """Face widths from YuNet, or None when the model is not installed."""
    if not model.exists():
        return None
    det = cv2.FaceDetectorYN.create(str(model), "", (320, 320), score, 0.3, 5000)

    def faces(frame: np.ndarray) -> list[float]:
        det.setInputSize((frame.shape[1], frame.shape[0]))
        _, found = det.detect(frame)
        return [] if found is None else [float(f[2]) for f in found]

    return faces


@dataclass(frozen=True)
class Sighting:
    t: float  # s, monotonic
    ok: bool = True  # a frame arrived and was processed
    face: bool = False  # at least one face in view


@dataclass
class SocialEye:
    """Turns frames of the social camera into Sightings."""

    faces: Faces

    def observe(self, frame: np.ndarray | None, t: float) -> Sighting:
        if frame is None:
            return Sighting(t, ok=False)
        return Sighting(t, face=bool(self.faces(frame)))


@dataclass
class Presence:
    """Whether someone is there: seen at once, gone only after `lost_frames`
    frames without a face in a row (a turned head is not a departure)."""

    lost_frames: int = 10
    present: bool = False
    _lost: int = 0

    def observe(self, s: Sighting) -> None:
        if not s.ok:
            return
        if s.face:
            self.present, self._lost = True, 0
        else:
            self._lost += 1
            if self._lost >= self.lost_frames:
                self.present = False


def load_config(path: Path = CONFIG) -> dict:
    """{"index": social camera index, "fx": px (camcheck only)}; {} if missing."""
    return json.loads(path.read_text()) if path.exists() else {}


class CameraThread:
    """Keeps the latest frame of a camera; `latest()` never blocks, and a
    camera that fails or is unplugged only makes it return None."""

    def __init__(
        self,
        index: int,
        size: tuple[int, int] = (1280, 720),
        cap: Any = None,
        strict_size: bool = False,
        log: Callable[[str], None] = print,
    ) -> None:
        """`strict_size` (the board camera): frames of another size are dropped
        and the size is requested again, because another app (the browser's
        Social mirror) opening the D435 can switch its format under OpenCV."""
        self.cap = cap if cap is not None else cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)
        self.size, self.strict_size, self.log = tuple(size), strict_size, log
        self._request_size()
        self._wrong: tuple[int, int] | None = None  # the wrong size last logged
        self._cur: tuple[np.ndarray, float, int] | None = None  # frame, capture time, sequence
        self.stamp: tuple[int, float] | None = None  # (seq, capture time) of what latest() last returned
        self._stop = threading.Event()
        self._thread = threading.Thread(target=self._run, daemon=True)
        self._thread.start()

    def _request_size(self) -> None:
        self.cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.size[0])
        self.cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.size[1])

    def _size_ok(self, f: np.ndarray) -> bool:
        got = (int(f.shape[1]), int(f.shape[0]))
        if not self.strict_size or got == self.size:
            if self._wrong is not None:
                self.log(f"board camera back at {got[0]}x{got[1]}")
                self._wrong = None
            return True
        if self._wrong != got:
            self._wrong = got
            self.log(f"board camera switched to {got[0]}x{got[1]}: another app opened the D435")
        with contextlib.suppress(Exception):
            self._request_size()
        return False

    def _run(self) -> None:
        try:
            while not self._stop.is_set():
                try:
                    ok, f = self.cap.read()
                except Exception:
                    ok, f = False, None
                if ok and f is not None and self._size_ok(f):
                    self._cur = (f, time.monotonic(), (self._cur[2] + 1) if self._cur else 1)
                else:
                    time.sleep(0.05)
        finally:
            # Released here, by the reader itself, never under a read() in
            # progress (AVFoundation segfaults then; lab 2026-12-09).
            with contextlib.suppress(Exception):
                self.cap.release()

    def latest(self, max_age: float = 0.5) -> np.ndarray | None:
        cur = self._cur
        if cur is None or time.monotonic() - cur[1] > max_age:
            self.stamp = None
            return None
        self.stamp = (cur[2], cur[1])
        return cur[0]

    def stop(self, timeout: float = 2.0) -> bool:
        """Stop the reader and wait for it; it releases the camera as it ends
        (_run says why). False: still in read(), the camera still held."""
        self._stop.set()
        if self._thread is threading.current_thread():
            return False
        self._thread.join(timeout)
        if self._thread.is_alive():
            self.log("camera reader still in read(): it releases the camera when that returns")
            return False
        return True


# which camera is which
#
# OpenCV's AVFoundation backend numbers the video devices in the order of
# their uniqueID (cap_avfoundation_mac.mm sorts by it). `system_profiler
# SPCameraDataType` lists the devices with name and unique ID, so sorted by
# that ID the names should line up with the indices; attach_names checks that
# against the frames before trusting it. The D435's infrared stream is grey
# (all three channels equal); no webcam delivers that.

REALSENSE = re.compile(r"realsense|\bd4[0-9]{2}\b|depth camera 4[0-9]{2}", re.IGNORECASE)
NO_SOCIAL = "no social camera: no greeting, wave or presence"


def is_realsense(name: str | None) -> bool:
    return bool(name) and REALSENSE.search(name or "") is not None


def is_grey(frame: np.ndarray, tol: int = 8, share: float = 0.01) -> bool:
    """True for an infrared-like frame: under `share` of the pixels have
    channels that differ by more than `tol`."""
    if frame.ndim == 2 or frame.shape[2] == 1:
        return True
    f = frame[::4, ::4].astype(np.int16)
    spread = f.max(axis=2) - f.min(axis=2)
    return float((spread > tol).mean()) < share


@dataclass(frozen=True)
class Probe:
    """What one camera index gave when opened for a moment."""

    index: int
    opened: bool
    frame: bool = False  # a frame arrived
    grey: bool = False
    name: str | None = None  # from system_profiler, only once attach_names agrees


@dataclass(frozen=True)
class CameraChoice:
    board: int | None  # None: do not start
    social: int | None  # None: play without the social camera
    notes: tuple[str, ...] = ()


def attach_names(
    probes: Sequence[Probe], cameras: Sequence[tuple[str, str]] | None
) -> tuple[list[Probe], str | None]:
    """Probes named from `cameras` ((name, unique ID), system_profiler) when
    they line up with the indices; else unchanged, and why."""
    out = list(probes)
    if cameras is None:
        return out, "camera names unknown (system_profiler failed)"
    opened = [p for p in out if p.opened]
    if [p.index for p in opened] != list(range(len(cameras))):
        return out, "camera names do not line up with the indices"
    names = [n for n, _ in sorted(cameras, key=lambda c: c[1])]
    for p, n in zip(opened, names, strict=True):
        if p.frame and p.grey and not is_realsense(n):
            return out, f"camera {p.index} is grey but listed as {n!r}"
    by = {p.index: n for p, n in zip(opened, names, strict=True)}
    return [replace(p, name=by.get(p.index)) for p in out], None


def choose_cameras(
    probes: Sequence[Probe],
    board_index: int = 0,
    social_index: int | None = None,
    listed: Sequence[str] | None = None,
) -> CameraChoice:
    """Which index reads the board and which watches the person.

    The board camera must give colour (not the D435's grey infrared) and, when
    names are known, be the D435. The social camera is never the board index,
    never grey and never a RealSense device. `listed` is every camera name the
    system reports, in any order: without per-index names it still says how
    many webcams there are.
    """
    notes: list[str] = []
    by = {p.index: p for p in probes}
    named = any(p.name for p in probes)
    board: int | None = board_index
    p = by.get(board_index)
    if p is None or not p.frame:
        board = None
        notes.append(f"board camera {board_index}: no frames (is the D435 plugged in?)")
    elif p.grey:
        board = None
        notes.append(
            f"board camera {board_index} gives the grey infrared image of the D435, "
            "not colour: set HRI_CAMERA_INDEX to its colour stream"
        )
    elif p.name and not is_realsense(p.name):
        board = None
        notes.append(f"board camera {board_index} is {p.name!r}, not the D435")
    elif listed is not None and not any(is_realsense(n) for n in listed):
        board = None
        notes.append(f"no RealSense camera listed: board camera {board_index} is a webcam")

    def usable(q: Probe) -> bool:
        return (
            q.frame
            and not q.grey
            and q.index != board_index
            and not is_realsense(q.name)
            and (q.name is not None or not named)
        )

    cand = [q.index for q in probes if usable(q)]
    if social_index in cand:
        cand.remove(social_index)
        cand.insert(0, social_index)
    social: int | None = None
    if not cand:
        pass
    elif named:
        social = cand[0]
    elif listed is not None:
        webcams = sum(1 for n in listed if not is_realsense(n))
        if len(cand) <= webcams:
            social = cand[0]
        else:
            notes.append(
                f"{len(cand)} colour camera(s) besides the board but {webcams} "
                "webcam(s) listed: one may be the D435, so no social camera"
            )
    elif social_index in cand or len(cand) == 1:
        social = cand[0]
        notes.append(f"social camera {social}: chosen without camera names, unverified")
    else:
        notes.append("several cameras and no names: set the social index in macro.json")
    if social is not None and social_index is not None and social != social_index:
        notes.append(f"social camera {social_index} unusable; using camera {social}")
    if social is None:
        notes.append(NO_SOCIAL)
    return CameraChoice(board, social, tuple(notes))


Capture = Any  # cv2.VideoCapture, or a fake with isOpened, read and release


def _open_avf(index: int) -> Capture:
    return cv2.VideoCapture(index, cv2.CAP_AVFOUNDATION)


def _probe_one(i: int, cap: Capture, tries: int) -> Probe | None:
    if not cap.isOpened():
        return None
    for _ in range(tries):
        ok, f = cap.read()
        if ok and f is not None:
            return Probe(i, True, True, is_grey(f))
    return Probe(i, True)


def probe_cameras(
    max_index: int = 4, open_fn: Callable[[int], Capture] = _open_avf, tries: int = 10
) -> list[Probe]:
    """Open indices 0, 1, ... one at a time, read a frame, close. Stops at the
    first index that does not open (AVFoundation numbers densely). Run it once,
    before the game opens its cameras."""
    out = []
    for i in range(max_index):
        cap = None
        try:
            cap = open_fn(i)
            p = _probe_one(i, cap, tries)
        except Exception:
            p = Probe(i, True) if cap is not None else None
        finally:
            if cap is not None:
                with contextlib.suppress(Exception):
                    cap.release()
        if p is None:
            break
        out.append(p)
    return out


def parse_cameras(profiler_json: str) -> list[tuple[str, str]]:
    """(name, unique ID) per camera from `system_profiler -json SPCameraDataType`."""
    data = json.loads(profiler_json).get("SPCameraDataType", [])
    return [(c.get("_name", ""), c.get("spcamera_unique-id", "")) for c in data]


def system_cameras(timeout: float = 10.0) -> list[tuple[str, str]] | None:
    try:
        r = subprocess.run(
            ["system_profiler", "-json", "SPCameraDataType"],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=True,
        )
        return parse_cameras(r.stdout)
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def select_cameras(
    board_index: int,
    social_index: int | None,
    probe: Callable[[], list[Probe]] = probe_cameras,
    cameras: Callable[[], list[tuple[str, str]] | None] = system_cameras,
) -> CameraChoice:
    """Probe, name and choose: what play.py should call once at start."""
    listed = cameras()
    probes, why = attach_names(probe(), listed)
    names = [n for n, _ in listed] if listed is not None else None
    choice = choose_cameras(probes, board_index, social_index, names)
    if why and choice.social is not None:
        return replace(choice, notes=(*choice.notes, why))
    return choice


class SocialFeed:
    """The social camera as the game loop sees it: `observe` never raises, and
    a camera gone quiet is said once (`note`), not thrown."""

    def __init__(
        self,
        cam: CameraThread,
        eye: SocialEye,
        lost_after: float = 2.0,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.cam, self.eye, self.lost_after, self.clock = cam, eye, lost_after, clock
        self._last = clock()
        self._told = False

    def observe(self) -> Sighting:
        t = self.clock()
        try:
            o = self.eye.observe(self.cam.latest(), t)
        except Exception:
            o = Sighting(t, ok=False)
        if o.ok:
            self._last, self._told = t, False
        return o

    @property
    def lost(self) -> bool:
        return self.clock() - self._last > self.lost_after

    def note(self) -> str | None:
        """The message for a lost camera, once per loss."""
        if self.lost and not self._told:
            self._told = True
            return "the social camera stopped: presence off until it is back"
        return None
