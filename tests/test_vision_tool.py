"""infra/tools/vision.py and handeye.py's Mac camera mode, on rendered frames."""

from __future__ import annotations

import argparse
import ast
import contextlib
import io
import json
import sys
from pathlib import Path

import cv2
import handeye
import numpy as np
import pytest
import vision
import yaml
from test_board_find import CAM, TABLE, board_pose, render, truth_cells

from core.frames import base_link_to_pendant

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture
def setup(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    he = tmp_path / "handeye.yaml"
    he.write_text(yaml.safe_dump({"matrix": CAM.tolist()}))
    monkeypatch.setattr(vision, "HANDEYE", he)
    monkeypatch.setattr(vision, "REFERENCE", tmp_path / "ref.png")
    monkeypatch.setattr(vision, "SNAP", tmp_path / "snap.png")
    monkeypatch.setattr(vision.P, "STATE", tmp_path / "lab.json")
    return tmp_path


def use_image(monkeypatch: pytest.MonkeyPatch, path: Path, img: np.ndarray) -> None:
    cv2.imwrite(str(path), img)
    monkeypatch.setattr(vision, "IMAGE", path)


def test_board_cells_are_stored_in_the_pendant_frame(
    setup: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pose = board_pose(0.02, 0.32, 15.0)
    use_image(monkeypatch, setup / "frame.png", render(pose))
    assert vision.cmd_board(argparse.Namespace()) == 0
    stored = json.loads((setup / "lab.json").read_text())["camera_cells"]
    for got, true in zip(stored, truth_cells(pose), strict=True):
        px, py = base_link_to_pendant(float(true[0]), float(true[1]))
        assert got[0] == pytest.approx(px, abs=0.003)
        assert got[1] == pytest.approx(py, abs=0.003)
    # base_link +Y is the mat side; in the pendant frame that is -Y, away from the wall
    assert all(c[1] < -0.2 for c in stored)


def test_frame_saves_the_raw_picture(setup: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    use_image(monkeypatch, setup / "in.png", render(board_pose(0.0, 0.32, 0.0)))
    monkeypatch.setattr(vision, "FRAMES", setup / "frames")
    assert vision.cmd_frame(argparse.Namespace()) == 0
    (saved,) = (setup / "frames").glob("*.png")  # for tuning the cube colours: nothing drawn
    assert np.array_equal(cv2.imread(str(saved)), cv2.imread(str(setup / "in.png")))


def draw_cube(img: np.ndarray, x: float, y: float) -> np.ndarray:
    out = img.copy()
    pts = np.array(
        [
            (x + sx * 0.02, y + sy * 0.02, TABLE + z)
            for sx in (-1, 1)
            for sy in (-1, 1)
            for z in (0.0, 0.04)
        ]
    )
    hull = cv2.convexHull(
        vision.project(pts, vision.K, vision.DIST, CAM).astype(np.float32)
    )
    cv2.fillConvexPoly(out, hull.astype(np.int32), (90, 90, 90))
    return out


def test_cube_is_stored_in_the_pendant_frame(
    setup: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    pose = board_pose(0.0, 0.32, 0.0)
    empty = render(pose)
    cv2.imwrite(str(setup / "ref.png"), empty)
    use_image(monkeypatch, setup / "frame.png", empty)
    assert vision.cmd_board(argparse.Namespace()) == 0
    use_image(monkeypatch, setup / "frame.png", draw_cube(empty, 0.17, 0.28))
    assert vision.cmd_cube(argparse.Namespace()) == 0
    cube = json.loads((setup / "lab.json").read_text())["camera_cube"]
    px, py = base_link_to_pendant(0.17, 0.28)
    assert cube[0] == pytest.approx(px, abs=0.006)
    assert cube[1] == pytest.approx(py, abs=0.006)


def test_snap_says_found_with_and_without_hand_eye(
    setup: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    use_image(monkeypatch, setup / "frame.png", render(board_pose(0.0, 0.32, 0.0)))
    for present in (True, False):
        if not present:
            (setup / "handeye.yaml").unlink()
        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            vision.cmd_snap(argparse.Namespace())
        assert "board: found, markers [0, 1, 2, 3]" in out.getvalue()


def test_mac_probe_script_has_no_ros_and_parses() -> None:
    script = handeye.mac_probe_script()
    ast.parse(script)
    assert "CvBridge" not in script and "rclpy" not in script
    assert "CAP_AVFOUNDATION" in script and "1280" in script


class FakeCapture:
    """Frames of the gripper marker seen face-on, 0.5 m away."""

    def __init__(self, *_a: object) -> None:
        self.frame = np.full((720, 1280, 3), 255, np.uint8)
        tag = cv2.aruco.generateImageMarker(
            cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50),
            handeye.MARKER_ID,
            147,
        )
        self.frame[290:437, 566:713] = cv2.cvtColor(tag, cv2.COLOR_GRAY2BGR)

    def set(self, *_a: object) -> bool:
        return True

    def read(self) -> tuple[bool, np.ndarray]:
        return True, self.frame.copy()

    def release(self) -> None:
        pass


def test_mac_probe_script_finds_the_gripper_marker(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(cv2, "VideoCapture", FakeCapture)
    out = io.StringIO()
    with contextlib.redirect_stdout(out):
        with contextlib.suppress(SystemExit):
            exec(handeye.mac_probe_script(), {"__name__": "__main__"})
        print()
    res = json.loads(
        [ln for ln in out.getvalue().splitlines() if ln.startswith("{")][-1]
    )
    assert res["ok"] is True
    # 147 px at fx 918 is an 80 mm marker about 0.5 m away
    assert np.linalg.norm(np.array(res["T"])[:3, 3]) == pytest.approx(0.5, abs=0.02)


def test_board_reference_crops_and_training(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    from sim import scene

    monkeypatch.setattr(vision, "BOARD_REF", tmp_path / "board_ref.png")
    monkeypatch.setattr(vision, "TOKENS", tmp_path / "tokens")
    monkeypatch.setattr(vision, "TOKEN_MODEL", tmp_path / "tokens.npz")
    use_image(monkeypatch, tmp_path / "f.png", scene.World().micro())
    assert vision.cmd_board_ref(argparse.Namespace()) == 0
    for k in range(3):
        for mark in "XO":
            w = scene.World(seed=10 * k + ord(mark))
            w.shift_board(0.01 * k, -0.005 * k, 3.0 * k)
            # At most one corner each: corner tokens hide the 200 mm cards.
            for c in (0, 4, 5, 7) if mark == "X" else (1, 3, 4, 8):
                w.put(c, mark)
            use_image(monkeypatch, tmp_path / "f.png", w.micro())
            assert vision.cmd_tokens(argparse.Namespace(mark=mark)) == 0
    assert len(list((tmp_path / "tokens" / "X").glob("*.png"))) == 12
    assert vision.cmd_train(argparse.Namespace()) == 0
    assert (tmp_path / "tokens.npz").exists()


BAD_SHEET = "HRI_BOARD='felt' is not a board sheet: use one of v2, casino (default v2)\n"


@pytest.mark.parametrize("tool", ["vision", "place", "play"])
def test_a_bad_hri_board_stops_the_tools_with_one_line(
    tool: str, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    import importlib

    mod = importlib.import_module(tool)
    monkeypatch.setenv("HRI_BOARD", "felt")
    monkeypatch.setattr(sys, "argv", [f"{tool}.py", "--help"])
    with pytest.raises(SystemExit) as e:
        mod.main()
    assert e.value.code == 2
    out = capsys.readouterr()
    assert out.err == BAD_SHEET and out.out == ""


def test_play_imports_with_a_bad_hri_board() -> None:
    """The board config is made when play needs it, not at import."""
    import os
    import subprocess

    env = {**os.environ, "HRI_BOARD": "felt"}
    r = subprocess.run(
        [sys.executable, "-c", "import play; print(play.play_board)"],
        cwd=ROOT / "infra" / "tools", env=env, capture_output=True, text=True, timeout=60, check=False,
    )  # fmt: skip
    assert r.returncode == 0, r.stderr
