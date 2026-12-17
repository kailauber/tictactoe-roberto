"""Camera placement checks (mac/camcheck.py, infra/tools/camcheck.py) on
rendered board views and synthetic social frames."""

from __future__ import annotations

import math
import threading
import time
from pathlib import Path

import camcheck as tool
import cv2
import numpy as np
import pytest
from hri_tictactoe import cell_read
from hri_tictactoe.board_find import find_board
from sim import scene

from mac import camcheck as C  # noqa: N812
from mac import safety_eye as SE  # noqa: N812

BOARD = scene.board_pose(0.0, 0.32, 0.0)
TEX = scene._texture()


def cam_at(dy: float, z: float, dx: float = 0.0) -> np.ndarray:
    """Camera `dy` m beyond the board centre (player side) and `z` m up."""
    return scene.look_at(
        np.array([dx, 0.32 + dy, z]), np.array([0.0, 0.32, scene.TABLE])
    )


GOOD = cam_at(0.25, 0.75)


def render(cam: np.ndarray) -> np.ndarray:
    """The board plane through `cam`, exposed so white paper is not saturated."""
    hx, hy = scene.TEX_HALF
    corners = [(-hx, hy), (hx, hy), (hx, -hy), (-hx, -hy)]
    pts = np.array([(BOARD @ np.array([x, y, 0, 1.0]))[:3] for x, y in corners])
    dst = scene.project(pts, cam)[:, :2].astype(np.float32)
    w, h = TEX.shape[1] - 1, TEX.shape[0] - 1
    src = np.array([[0, 0], [w, 0], [w, h], [0, h]], np.float32)
    img = cv2.warpPerspective(
        TEX, cv2.getPerspectiveTransform(src, dst), scene.SIZE, borderValue=(75, 75, 75)
    )
    return (img.astype(np.float32) * 0.85).astype(np.uint8)


def t_cam_board(cam: np.ndarray) -> np.ndarray:
    return np.linalg.inv(cam) @ BOARD


def by_name(verdicts: list[C.Verdict]) -> dict[str, C.Verdict]:
    return {v.check: v for v in verdicts}


def check(cam: np.ndarray, frame: np.ndarray | None = None) -> dict[str, C.Verdict]:
    img = render(cam) if frame is None else frame
    v, _ = C.board_checks(img, scene.K, scene.DIST, t_cam_board(cam), cards=tool.cards())
    return by_name(v)


def test_good_placement_passes_from_the_found_pose() -> None:
    img = render(GOOD)
    fix = find_board(img, scene.K, scene.DIST)
    assert fix is not None and fix.markers == (0, 1, 2, 3)
    v, _ = C.board_checks(img, scene.K, scene.DIST, fix.t_cam_board, cards=tool.cards())
    assert all(x.status == C.PASS for x in v), [x.line() for x in v]
    e = C.elevation_deg(fix.t_cam_board)
    assert 60 < e < 80


def test_oblique_camera_fails_angle_and_parallax() -> None:
    v = check(cam_at(0.9, 0.45))
    assert v["view angle"].status == C.FAIL
    assert v["parallax"].status == C.FAIL
    assert v["view angle"].detail.startswith("27 deg down")
    assert v["view angle"].hint == "raise the camera or move it over the board"


def test_low_camera_cuts_off_staging_and_margin() -> None:
    v = check(cam_at(0.08, 0.32))
    assert v["staging"].status == C.FAIL
    assert v["slide margin"].status == C.WARN
    assert v["view angle"].status == C.PASS
    assert v["staging"].detail == "spot 1, 4, 5, 6 out of view"
    assert v["staging"].hint.startswith("staging spot 1, 4, 5, 6 off the left edge")


@pytest.mark.parametrize(
    "cam", [GOOD, cam_at(0.9, 0.45), cam_at(0.08, 0.32), cam_at(0.6, 2.2, 0.3)]
)
def test_parallax_is_cell_reads(cam: np.ndarray) -> None:
    assert C.MAX_PARALLAX == cell_read.MAX_PARALLAX
    t = t_cam_board(cam)
    assert C.parallax(t) == pytest.approx(cell_read.parallax(t))


def test_camera_aimed_aside_names_the_missing_spots_and_edge() -> None:
    cam = scene.look_at(
        np.array([-0.35, 0.57, 0.75]), np.array([-0.35, 0.32, scene.TABLE])
    )
    v = check(cam)
    assert v["board"].status == C.PASS
    assert v["staging"].status == C.FAIL
    assert v["staging"].detail == "spot 1, 2, 3, 4, 5, 6 out of view"
    assert "off the left edge" in v["staging"].hint


def test_far_camera_fails_marker_and_cell_size() -> None:
    v = check(cam_at(0.6, 2.2))
    assert v["marker size"].status == C.FAIL
    assert v["cell size"].status == C.FAIL
    assert v["view angle"].status == C.PASS


def test_hot_spot_on_a_card_warns_glare() -> None:
    img = render(GOOD)
    t = t_cam_board(GOOD)
    px, _ = C.project(C.card_quads(tool.cards())[1], scene.K, scene.DIST, t)
    u, w = px.mean(axis=0).astype(int)
    cv2.circle(img, (int(u), int(w)), 18, (255, 255, 255), -1)
    v = check(GOOD, img)
    assert v["glare"].status == C.WARN
    assert "card 1 " in v["glare"].hint and "tilt" in v["glare"].hint
    assert check(GOOD)["glare"].status == C.PASS


def test_cli_on_a_saved_frame(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "frame.png"
    cv2.imwrite(str(f), render(GOOD))
    out = tmp_path / "board.png"
    rc = tool.main(
        ["board", "--frame", str(f), "--out", str(out), "--margin-mm", "100"]
    )
    text = capsys.readouterr().out
    assert rc == 0, text
    assert "PASS  markers" in text and "px/mm" in text
    assert out.exists()

    cv2.imwrite(str(f), render(cam_at(0.08, 0.32)))
    assert tool.main(["board", "--frame", str(f), "--out", str(out)]) == 1
    assert "FAIL" in capsys.readouterr().out


# social


def white_boxes(frame: np.ndarray) -> list[C.Box]:
    """Stand-in for YuNet on scene.Social frames: the white face blobs."""
    g = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
    n, _, st, _ = cv2.connectedComponentsWithStats((g > 245).astype(np.uint8))
    return [
        (float(st[i, 0]), float(st[i, 1]), float(st[i, 2]), float(st[i, 3]))
        for i in range(1, n)
        if st[i, cv2.CC_STAT_AREA] > 50
    ]


def test_social_static_field_of_view() -> None:
    ok = by_name(C.social_static(scene.MACRO_FX, scene.MACRO_SIZE[0]))
    assert ok["field of view"].status == C.PASS and ok["far face"].status == C.PASS
    narrow = by_name(C.social_static(1200.0, 640))
    assert narrow["field of view"].status == C.FAIL


def test_guided_session_reports_distance() -> None:
    where = iter([1.0] * 3 + [0.6] * 3)
    asked: list[str] = []

    def grab() -> np.ndarray:
        return scene.Social(person_m=next(where)).frame()

    stations = C.social_session(
        grab,
        asked.append,
        white_boxes,
        scene.MACRO_FX,
        torso=lambda _f: (True, True, True, True),
        frames_per_station=3,
    )
    assert len(asked) == 2 and "1 m" in asked[0]
    v = by_name([x for s in stations for x in s.verdicts])
    assert all(x.ok for x in v.values()), [x.line() for x in v.values()]
    for target in C.STATIONS:
        est = float(v[f"face @{target:g} m"].detail.split("about ")[1].split(" m")[0])
        assert est == pytest.approx(target, rel=0.1)
    boxes = [white_boxes(s.frame) if s.frame is not None else [] for s in stations]
    assert C.annotate_social(stations, boxes).shape[1] == 2 * 640


def test_station_failures() -> None:
    size = (640, 360)
    assert by_name(C.station_checks(1.0, [], size, 500))["face @1 m"].status == C.FAIL
    cut = by_name(C.station_checks(0.6, [(500, 100, 167, 200)], size, 500))
    assert cut["in frame @0.6 m"].status == C.FAIL
    assert "right" in cut["in frame @0.6 m"].detail
    low = by_name(C.station_checks(1.0, [(310, 0, 50, 60)], size, 400))
    assert low["eye level @1 m"].status == C.WARN
    wrong = by_name(C.station_checks(1.0, [(300, 100, 31, 37)], size, 500))
    assert wrong["face @1 m"].status == C.WARN and "fx" in wrong["face @1 m"].hint
    hidden = by_name(
        C.station_checks(
            1.0, [(290, 100, 62, 75)], size, 500, (True, True, False, False)
        )
    )
    assert hidden["torso @1 m"].status == C.WARN
    assert (
        by_name(C.station_checks(1.0, [(290, 100, 62, 75)], size, 500))[
            "torso @1 m"
        ].status
        == C.SKIP
    )


def test_camera_without_frames_fails_its_station() -> None:
    frames = iter([None, None] + [scene.Social(person_m=1.0).frame()] * 2)
    stations = C.social_session(
        lambda: next(frames),
        lambda _t: None,
        white_boxes,
        scene.MACRO_FX,
        stations=(1.0, 0.6),
        frames_per_station=2,
    )
    assert stations[0].frame is None
    assert [v.line() for v in stations[0].verdicts] == [
        "FAIL  frames @1 m    no frames from the camera"
    ]
    assert stations[1].frame is not None
    boxes = [white_boxes(s.frame) if s.frame is not None else [] for s in stations]
    img = C.annotate_social(stations, boxes)
    assert img.shape == (360, 2 * 640, 3)
    assert not img[:, :640].any()  # black tile for the silent station


def test_social_frames_are_used_as_the_game_uses_them() -> None:
    """play.py and lab_smoke.py ask for 640x360 but use what the camera
    delivers, and lab_smoke writes fx = 0.8 * that width. camcheck does the
    same: no rescaling, so a 1280x720 camera with fx 1024 reads right."""
    assert tool.SOCIAL_SIZE == (640, 360)
    small = scene.Social(person_m=1.0).frame()
    assert tool.social_setup(small, {}) == (640, 0.8 * 640, None)

    # The same scene seen by a camera twice as wide: face 2x wider, fx 2x.
    big = cv2.resize(small, (1280, 720), interpolation=cv2.INTER_NEAREST)
    assert tool.social_setup(big, {})[:2] == (1280, 0.8 * 1280)  # lab_smoke's 1024
    w, fx, warn = tool.social_setup(big, {"fx": 2 * scene.MACRO_FX})
    assert (w, fx) == (1280, 2 * scene.MACRO_FX)
    assert warn is not None and warn.status == C.WARN
    assert "1280x720" in warn.detail
    v = by_name(C.station_checks(1.0, white_boxes(big), (1280, 720), fx))
    est = float(v["face @1 m"].detail.split("about ")[1].split(" m")[0])
    assert est == pytest.approx(1.0, rel=0.05)
    assert v["face @1 m"].status == C.PASS
    fov = by_name(C.social_static(fx, w))["field of view"]
    assert fov.detail.startswith("65 deg")

    w, fx, warn = tool.social_setup(np.zeros((480, 640, 3), np.uint8), {})
    assert (w, fx) == (640, 0.8 * 640) and warn is not None
    assert tool.social_setup(small, {}, 700.0)[1] == 700.0


def test_cli_board_not_found(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    f = tmp_path / "grey.png"
    cv2.imwrite(str(f), np.full((720, 1280, 3), 120, np.uint8))
    rc = tool.main(["board", "--frame", str(f), "--out", str(tmp_path / "o.png")])
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL  board" in out and "not found" in out


def _station(target: float, boxes: list[C.Box]) -> C.Station:
    return C.Station(target, np.zeros((360, 640, 3), np.uint8), [], boxes)


def _walk(true_fx: float) -> list[C.Station]:
    """Two stations; each face as wide as a camera with `true_fx` sees it,
    plus a small face further back."""
    out = []
    for t in C.STATIONS:
        w = true_fx * C.FACE_WIDTH_M / t
        out.append(_station(t, [(320 - w / 2, 100, w, w * 1.2), (10, 10, 5, 6)]))
    return out


def test_social_results_record_each_station() -> None:
    r = C.social_results(_walk(600.0), 512.0, 640)
    assert (r["fx"], r["width"]) == (512.0, 640)
    far = r["stations"][0]
    assert far["target_m"] == 1.0 and far["face_px"] == pytest.approx(90.0)
    assert far["distance_m"] == pytest.approx(1.0 * 512 / 600, abs=1e-3)
    assert far["fx_est"] == pytest.approx(600.0) and far["cut"] is False
    gone = C.social_results([C.Station(0.6, None, [])], 512.0, 640)["stations"][0]
    assert gone == {"target_m": 0.6, "face_px": None}


def test_fx_median_leaves_out_cut_faces_and_outliers() -> None:
    st = _walk(600.0)
    st[1] = _station(0.6, [(500, 100, 200, 240)])  # cut at the right edge
    r = C.social_results(st, 512.0, 640)
    assert r["stations"][1]["cut"] is True
    assert C.fx_from_results(r)[0] == pytest.approx(600.0)
    r["stations"].append({"target_m": 1.0, "fx_est": 900.0})  # not where asked
    r["stations"].append({"target_m": 1.0, "fx_est": 610.0})
    fx, used = C.fx_from_results(r)
    assert 900.0 not in used and fx == pytest.approx(600.0, rel=0.02)
    with pytest.raises(SystemExit, match="no station"):
        C.fx_from_results({"stations": [{"target_m": 1.0, "face_px": None}]})


def test_apply_fx_writes_macro_json_after_a_backup(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import json

    cfg = tmp_path / "macro.json"
    cfg.write_text(json.dumps({"index": 1, "fx": 512.0, "polygon": [[0, 0]]}))
    res = tmp_path / "social.json"
    res.write_text(json.dumps(C.social_results(_walk(580.0), 512.0, 640)))
    argv = ["social", "--apply-fx", "--results", str(res), "--config", str(cfg)]
    assert tool.main(argv) == 0
    new = json.loads(cfg.read_text())
    assert new["fx"] == pytest.approx(580.0) and new["fx_width"] == 640
    assert new["polygon"] == [[0, 0]] and new["index"] == 1
    assert json.loads((tmp_path / "macro.json.bak").read_text())["fx"] == 512.0
    assert "512.0 -> 580.0" in capsys.readouterr().out
    # With the new fx, every station reads at its own distance.
    for s in json.loads(res.read_text())["stations"]:
        est = C.distance_from_width(s["face_px"], new["fx"])
        assert est == pytest.approx(s["target_m"], rel=0.01)
    with pytest.raises(SystemExit, match="missing"):
        tool.main(
            [
                "social",
                "--apply-fx",
                "--results",
                str(tmp_path / "x.json"),
                "--config",
                str(cfg),
            ]
        )


# social and board camera choice

D435_RGB = "Intel(R) RealSense(TM) Depth Camera 435 with RGB Module RGB"
D435_DEPTH = "Intel(R) RealSense(TM) Depth Camera 435 with RGB Module Depth"
WEBCAM = "MacBook Air Camera"


def colour(i: int, name: str | None = None) -> SE.Probe:
    return SE.Probe(i, True, True, False, name)


def grey(i: int, name: str | None = None) -> SE.Probe:
    return SE.Probe(i, True, True, True, name)


def test_grey_detection_tells_infrared_from_colour() -> None:
    rng = np.random.default_rng(0)
    g = rng.integers(0, 255, (72, 128), np.uint8)
    assert SE.is_grey(g)
    assert SE.is_grey(cv2.cvtColor(g, cv2.COLOR_GRAY2BGR))
    assert not SE.is_grey(rng.integers(0, 255, (72, 128, 3), np.uint8))


def test_realsense_names() -> None:
    assert SE.is_realsense(D435_RGB) and SE.is_realsense(D435_DEPTH)
    assert SE.is_realsense("Intel RealSense D435")
    assert not SE.is_realsense(WEBCAM)
    assert not SE.is_realsense("Logitech C920")
    assert not SE.is_realsense(None)


def test_with_names_the_social_camera_is_the_webcam_never_the_d435() -> None:
    probes = [colour(0, D435_RGB), grey(1, D435_DEPTH), colour(2, WEBCAM)]
    c = SE.choose_cameras(probes, 0, social_index=1)  # macro.json points at IR
    assert (c.board, c.social) == (0, 2)
    c = SE.choose_cameras(probes, 0, social_index=0)  # ... or at the board
    assert (c.board, c.social) == (0, 2)


def test_a_named_webcam_is_never_the_board() -> None:
    probes = [colour(0, WEBCAM), colour(1, D435_RGB)]
    c = SE.choose_cameras(probes, 0, social_index=1)
    assert c.board is None
    assert c.social is None  # the only other camera is the D435
    assert any("not the D435" in n for n in c.notes)


def test_the_board_index_on_the_infrared_stream_does_not_start() -> None:
    c = SE.choose_cameras([grey(0), colour(1)], 0, 1)
    assert c.board is None
    assert any("infrared" in n for n in c.notes)


def test_no_second_camera_plays_without_social_and_says_so_once() -> None:
    c = SE.choose_cameras([colour(0, D435_RGB)], 0, social_index=1)
    assert (c.board, c.social) == (0, None)
    assert c.notes.count(SE.NO_SOCIAL) == 1
    # The D435's own IR device is not a second camera.
    c = SE.choose_cameras([colour(0), grey(1)], 0, 1, listed=[D435_RGB, D435_DEPTH])
    assert (c.board, c.social) == (0, None)


def test_no_realsense_listed_means_the_board_index_is_a_webcam() -> None:
    c = SE.choose_cameras([colour(0)], 0, None, listed=[WEBCAM])
    assert c.board is None


def test_without_per_index_names_the_webcam_count_guards_the_d435() -> None:
    listed = [D435_RGB, WEBCAM]
    c = SE.choose_cameras([colour(0), colour(1)], 0, 1, listed)
    assert (c.board, c.social) == (0, 1)
    # Two colour cameras besides the board but one webcam: one is the D435.
    c = SE.choose_cameras([colour(0), colour(1), colour(2)], 0, 1, listed)
    assert c.social is None


def test_without_any_names_only_the_configured_or_single_camera() -> None:
    c = SE.choose_cameras([colour(0), colour(1)], 0, None)
    assert c.social == 1 and any("unverified" in n for n in c.notes)
    c = SE.choose_cameras([colour(0), colour(1), colour(2)], 0, None)
    assert c.social is None
    c = SE.choose_cameras([colour(0), colour(1), colour(2)], 0, 2)
    assert c.social == 2


def test_names_attach_in_unique_id_order_and_are_checked() -> None:
    cams = [(WEBCAM, "6C70"), (D435_DEPTH, "0x1420"), (D435_RGB, "0x1410")]
    probes, why = SE.attach_names([colour(0), grey(1), colour(2)], cams)
    assert why is None
    assert [p.name for p in probes] == [D435_RGB, D435_DEPTH, WEBCAM]
    # A grey frame where a webcam should be: the order is not trusted.
    probes, why = SE.attach_names([colour(0), colour(1), grey(2)], cams)
    assert why and all(p.name is None for p in probes)
    probes, why = SE.attach_names([colour(0), grey(1)], cams)
    assert why and all(p.name is None for p in probes)
    _, why = SE.attach_names([colour(0)], None)
    assert why


def test_parse_system_profiler() -> None:
    js = '{"SPCameraDataType": [{"_name": "MacBook Air Camera", "spcamera_unique-id": "6C"}]}'
    assert SE.parse_cameras(js) == [("MacBook Air Camera", "6C")]


class FakeCap:
    def __init__(self, frames: list, opened: bool = True, boom: bool = False) -> None:
        self.frames, self.opened, self.boom, self.released = frames, opened, boom, False

    def isOpened(self) -> bool:  # noqa: N802
        return self.opened

    def read(self) -> tuple[bool, np.ndarray | None]:
        if self.boom:
            raise cv2.error("unplugged")
        if not self.frames:
            return False, None
        return True, self.frames.pop(0)

    def set(self, *_: object) -> bool:
        return True

    def release(self) -> None:
        self.released = True


def test_probe_reads_one_frame_per_index_and_stops_at_the_first_gap() -> None:
    rng = np.random.default_rng(1)
    caps = {
        0: FakeCap([rng.integers(0, 255, (36, 64, 3), np.uint8)]),
        1: FakeCap([np.full((36, 64, 3), 90, np.uint8)]),
        2: FakeCap([], boom=True),
        3: FakeCap([], opened=False),
        4: FakeCap([rng.integers(0, 255, (36, 64, 3), np.uint8)]),
    }
    probes = SE.probe_cameras(6, caps.__getitem__, tries=2)
    assert probes == [
        SE.Probe(0, True, True, False),
        SE.Probe(1, True, True, True),
        SE.Probe(2, True),
    ]
    assert all(caps[i].released for i in range(4))


def test_select_cameras_end_to_end_with_fakes() -> None:
    probes = [colour(0), grey(1), colour(2)]
    cams = [(D435_RGB, "0x1410"), (D435_DEPTH, "0x1420"), (WEBCAM, "6C70")]
    c = SE.select_cameras(0, 1, lambda: probes, lambda: cams)
    assert (c.board, c.social) == (0, 2)
    c = SE.select_cameras(0, 1, lambda: probes[:1], lambda: cams[:1])
    assert (c.board, c.social) == (0, None)


def test_cameras_command_prints_the_choice(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    import argparse
    import json

    cfg = tmp_path / "macro.json"
    cfg.write_text(json.dumps({"index": 1}))
    seen = []

    def select(b: int, s: int | None) -> SE.CameraChoice:
        seen.append((b, s))
        return SE.CameraChoice(0, None, (SE.NO_SOCIAL,))

    a = argparse.Namespace(index=0, config=cfg)
    assert tool.cmd_cameras(a, select) == 0
    assert seen == [(0, 1)]
    out = capsys.readouterr().out
    assert "social -" in out and SE.NO_SOCIAL in out


def test_a_camera_that_raises_only_goes_quiet() -> None:
    cam = SE.CameraThread(0, (640, 360), cap=FakeCap([], boom=True))
    try:
        assert cam.latest() is None
    finally:
        cam.stop()


def test_a_dropped_social_camera_degrades_quietly() -> None:
    now = [0.0]
    frame = np.zeros((36, 64, 3), np.uint8)

    class Cam:
        live = True

        def latest(self) -> np.ndarray | None:
            return frame if self.live else None

    class Eye:
        def observe(self, f: np.ndarray | None, t: float) -> SE.Sighting:
            if f is None:
                raise RuntimeError("no frame")
            return SE.Sighting(t)

    cam = Cam()
    feed = SE.SocialFeed(cam, Eye(), lost_after=2.0, clock=lambda: now[0])  # type: ignore[arg-type]
    assert feed.observe().ok and feed.note() is None
    cam.live = False
    now[0] = 1.0
    assert not feed.observe().ok
    assert feed.note() is None  # not yet lost
    now[0] = 3.5
    assert not feed.observe().ok
    assert feed.note() and feed.note() is None  # said once
    cam.live, now[0] = True, 4.0
    assert feed.observe().ok and not feed.lost


class SizedCap(FakeCap):
    def __init__(self, frames: list) -> None:
        super().__init__(frames)
        self.sets: list[tuple[int, float]] = []

    def set(self, prop: int, value: float) -> bool:
        self.sets.append((prop, value))
        return True


def test_the_board_camera_drops_wrong_size_frames_and_asks_for_1280x720_again() -> None:
    import time

    small = np.full((480, 640, 3), 120, np.uint8)
    good = np.full((720, 1280, 3), 120, np.uint8)
    cap = SizedCap([small, small, small, good])
    logs: list[str] = []
    cam = SE.CameraThread(0, (1280, 720), cap=cap, strict_size=True, log=logs.append)
    try:
        end = time.monotonic() + 3
        while cam.latest() is None and time.monotonic() < end:
            time.sleep(0.01)
        assert cam.latest() is not None and cam.latest().shape == (720, 1280, 3)
        assert logs[0] == "board camera switched to 640x480: another app opened the D435"
        assert logs.count(logs[0]) == 1  # logged once, not per frame
        assert logs[-1] == "board camera back at 1280x720"
        w, h = cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT
        assert cap.sets.count((w, 1280)) >= 4 and cap.sets.count((h, 720)) >= 4  # start + 3 retries
    finally:
        cam.stop()


def test_a_social_camera_keeps_any_size() -> None:
    import time

    small = np.full((480, 640, 3), 120, np.uint8)
    cam = SE.CameraThread(0, (640, 360), cap=SizedCap([small]), log=lambda s: None)
    try:
        end = time.monotonic() + 3
        while cam.latest() is None and time.monotonic() < end:
            time.sleep(0.01)
        assert cam.latest() is not None  # not strict: the social camera is not resized
    finally:
        cam.stop()


# the cards of the sheet in use


def test_the_cards_come_from_the_board_profile(monkeypatch: pytest.MonkeyPatch) -> None:
    from hri_tictactoe import board_find as bf

    v2 = tool.cards()
    assert (v2.marker, v2.spacing, v2.min_px, v2.warn_px) == (0.06, 0.22, 30.0, 40.0)
    assert v2.spacing == bf.BoardConfig().spacing and v2.name == "v2"
    monkeypatch.setenv("HRI_BOARD", "casino")
    c = tool.cards()
    assert (c.marker, c.spacing, c.min_px, c.warn_px, c.name) == (0.027, 0.22, 16.0, 22.0, "casino")
    assert c.quiet == 0.008
    for old in ("MARKER", "CARD", "SPACING", "BOARD_HALF", "MIN_MARKER_PX"):
        assert not hasattr(C, old), old  # the v1 cards (80 mm, 200 mm) are gone


def _lab() -> np.ndarray:
    """The lab camera's pose of the board (test_casino_board: fitted on the
    real lab frame, 1.11 m, 46 degrees down)."""
    from test_casino_board import LAB

    return LAB


def test_casino_cards_at_the_lab_pose_warn_near_the_limit_not_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRI_BOARD", "casino")
    frame = np.full((720, 1280, 3), 200, np.uint8)
    v = by_name(C.board_checks(frame, scene.K, scene.DIST, _lab(), cards=tool.cards())[0])
    size = v["marker size"]
    assert size.status == C.WARN, size.line()
    assert size.detail.startswith("smallest marker edge 17 px (min 16, under 22 near the limit)")
    assert size.hint == (
        "the 27 mm cards are near the camera's limit at this distance: check `vision.py board` on a real frame"
    )
    # Closer, every card over 22 px: a pass.
    near = scene_pose(0.0, -0.45, 0.55)
    assert by_name(C.board_checks(frame, scene.K, scene.DIST, near, cards=tool.cards())[0])["marker size"].status == C.PASS


def test_v2_cards_at_the_lab_pose_warn_not_fail(monkeypatch: pytest.MonkeyPatch) -> None:
    """60 mm cards at 1.1 m are ~37 px: the lab played whole games there
    (2026-11-25, 2026-11-30), so that is a warning, not a failure."""
    frame = np.full((720, 1280, 3), 200, np.uint8)
    size = by_name(C.board_checks(frame, scene.K, scene.DIST, _lab(), cards=tool.cards())[0])["marker size"]
    assert size.status == C.WARN and "(min 30" in size.detail  # 60 mm at 1.1 m: ~37 px


def scene_pose(x: float, y: float, z: float) -> np.ndarray:
    """t_cam_board for a camera at (x, y, z) in the board frame looking at its centre."""
    from test_casino_board import look_at

    return look_at(np.array([x, y, z]), np.array([0.0, 0.0, 0.0]))


def test_the_casino_sheet_checks_its_five_staging_spots(monkeypatch: pytest.MonkeyPatch) -> None:
    assert check(GOOD)["staging"].detail == "all 6 spots in view"
    monkeypatch.setenv("HRI_BOARD", "casino")
    assert tool.cards().spots == 5
    assert check(GOOD)["staging"].detail == "all 5 spots in view"


# following


def test_the_follow_constants_mirror_vision_state() -> None:
    from game import phrases
    from game import vision_state as VS  # noqa: N812

    assert (C.FOLLOW_MAX_M, C.FOLLOW_FAR_M) == (VS.FOLLOW_MAX_M, VS.FOLLOW_FAR_M)
    assert C.FOLLOW_TURN_DEG == phrases.BOARD_FOLLOW_MAX_YAW_DEG


def test_the_sweep_adds_the_turn_at_the_card_radius() -> None:
    cards = tool.cards()
    flat = np.abs(C.card_sweep(cards, 0.0, turn_deg=0.0)[:, :2]).max()
    turned = C.card_sweep(cards, 0.0)
    assert flat == pytest.approx(cards.board_half)
    # A card corner at the board's corner swings out ~r * 3 deg (r = half * sqrt 2).
    reach = np.linalg.norm(turned[:, :2], axis=1).max()
    assert reach == pytest.approx(cards.board_half * math.sqrt(2), abs=1e-9)
    assert 0.005 < np.abs(turned[:, :2]).max() - cards.board_half < 0.008
    slid = np.abs(C.card_sweep(cards, 0.1)[:, :2]).max()
    assert slid == pytest.approx(np.abs(turned[:, :2]).max() + 0.1, abs=1e-3)


def test_follow_verdict_says_plainly_whether_100_mm_keeps_the_cards() -> None:
    v = check(GOOD)
    assert v["follow"].status == C.PASS
    assert "a 100 mm follow (--follow-board-far) keeps them in view" in v["follow"].detail
    assert "3 deg turn" in v["slide margin"].detail


def test_follow_verdict_at_the_lab_pose_names_the_slide_it_keeps(monkeypatch: pytest.MonkeyPatch) -> None:
    """The casino lab pose cuts the margin off at the image bottom:
    the verdict says which follow still keeps the four cards, never FAIL."""
    monkeypatch.setenv("HRI_BOARD", "casino")
    frame = np.full((720, 1280, 3), 200, np.uint8)
    cards = tool.cards()
    v = by_name(C.board_checks(frame, scene.K, scene.DIST, _lab(), cards=cards)[0])
    f = v["follow"]
    d = C.slide_in_view(cards, scene.K, scene.DIST, _lab(), (1280, 720))
    assert f.status == (C.PASS if d >= C.FOLLOW_FAR_M else C.WARN), f.line()
    assert f"{d * 1000:.0f} mm with a 3 deg turn" in f.detail
    if C.FOLLOW_MAX_M <= d < C.FOLLOW_FAR_M:
        assert "the default 60 mm follow keeps them, a 100 mm follow (--follow-board-far) would not" in f.detail
    assert v["slide margin"].status == (C.PASS if d >= 0.1 else C.WARN)


def test_a_low_camera_loses_a_card_even_at_60_mm() -> None:
    v = check(cam_at(0.08, 0.32))
    assert v["follow"].status == C.WARN
    assert "even the default 60 mm follow can lose a card" in v["follow"].detail
    assert v["follow"].detail.startswith("a card ")
    assert "the 60 mm slide" in v["follow"].hint


def test_a_board_cut_off_at_rest_is_not_blamed_on_the_turn(monkeypatch: pytest.MonkeyPatch) -> None:
    """with a card out of view at rest the verdict says so."""
    cards = tool.cards()
    monkeypatch.setattr(C, "slide_in_view", lambda *a: 0.0)
    clipped = C.follow_verdict(cards, scene.K, scene.DIST, t_cam_board(cam_at(0.9, 0.45)), (200, 120))
    assert clipped.detail.startswith("a card is out of view already: ")
    whole = C.follow_verdict(cards, scene.K, scene.DIST, t_cam_board(GOOD), scene.SIZE)
    assert whole.detail.startswith("a card leaves the view with a 3 deg turn alone: ")
def test_main_exits_2_on_an_invalid_board_sheet(monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture) -> None:
    monkeypatch.setenv("HRI_BOARD", "felt")
    with pytest.raises(SystemExit) as e:
        tool.main(["board", "--frame", "x.png"])
    assert e.value.code == 2 and "not a board sheet" in capsys.readouterr().err


def test_stop_joins_the_reader_before_it_releases_the_camera() -> None:
    """Lab 2026-12-09: release() while the reader sat in read() segfaulted
    AVFoundation. The release comes only after the thread has ended."""
    events: list[str] = []
    inside = threading.Event()

    class SlowCap:
        def set(self, *a):
            return True

        def read(self):
            inside.set()
            time.sleep(0.2)
            events.append("read done")
            return False, None

        def release(self) -> None:
            events.append("release")

    cam = SE.CameraThread(0, (640, 480), cap=SlowCap(), log=lambda s: None)
    assert inside.wait(2.0)
    cam.stop()
    assert events[-1] == "release" and "read done" in events
    assert not cam._thread.is_alive()


def test_a_hung_camera_is_released_by_the_reader_once_its_read_returns() -> None:
    released = []
    block, entered = threading.Event(), threading.Event()

    class HungCap:
        def set(self, *a):
            return True

        def read(self):
            entered.set()
            block.wait(5.0)
            return False, None

        def release(self) -> None:
            released.append(True)

    logs: list[str] = []
    cam = SE.CameraThread(0, (640, 480), cap=HungCap(), log=logs.append)
    assert entered.wait(2.0)
    cam.stop(timeout=0.1)
    assert released == [] and any("still in read()" in m for m in logs)  # never under a read
    block.set()
    cam._thread.join(2.0)
    assert released == [True]  # the reader released it on its way out
