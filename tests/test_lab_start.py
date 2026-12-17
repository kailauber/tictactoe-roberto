"""scripts/lab_start.py: the lab.json part (the rest needs the lab)."""

from pathlib import Path
from types import SimpleNamespace

import lab_start as LS  # noqa: N812
from runner_fakes import LAB_1125

ROOT = Path(__file__).resolve().parents[1]

READY = {
    "table": [0, -0.34, -0.015], "cell0": [-0.12, -0.27, -0.015],
    "cell2": [0.0, -0.27, -0.015], "cell6": [-0.12, -0.39, -0.015],
    "cell_z": [-0.017] * 9, "staging_z": [-0.017] * 6,
}  # fmt: skip


def test_a_complete_lab_json_has_no_problems() -> None:
    assert LS.lab_problems(READY) == []


def test_missing_heights_and_touch_offs_are_named() -> None:
    lab = {**READY, "staging_z": [-0.017, -0.017, None], "cell_z": [-0.017] * 8}
    del lab["cell6"]
    probs = LS.lab_problems(lab)
    assert "cell6 not touched off" in probs
    assert any("cell_z" in p for p in probs)
    assert any("Square 3, 4, 5 not probed" in p for p in probs)  # five squares in use


def test_the_launch_line_uses_five_squares_for_kais_five_cubes() -> None:
    assert LS.SQUARES == 5
    assert "--staging-squares 5" in LS.LAUNCH and "--execute --estop-confirmed" in LS.LAUNCH
    assert LS.RUNNER[-2:] == ["--staging-squares", "5"]
    text = (ROOT / "scripts" / "lab_start.py").read_text()
    assert "six" not in text.lower() and "5 black cubes" in LS.__doc__
    assert "--no-macro" not in LS.LAUNCH and "--no-macro" not in LS.RUNNER  # no effect since 2026-11-27


D435 = ("Intel(R) RealSense(TM) Depth Camera 435 with RGB Module RGB", "0x1100")
MACBOOK = ("MacBook Air Camera", "6C707041-05AC")


def test_person_problems_names_what_is_missing(tmp_path: Path) -> None:
    probs = LS.person_problems(tmp_path, [D435])
    assert sum("missing" in p for p in probs) == 3  # the three model files
    assert any("MacBook camera" in p for p in probs)
    for name in ("yunet.onnx", "emotion.onnx", "gesture_recognizer.task"):
        (tmp_path / name).write_bytes(b"x")
    assert LS.person_problems(tmp_path, [MACBOOK, D435]) == []
    assert any("cameras" in p for p in LS.person_problems(tmp_path, None))  # no camera list


def test_the_d435_colour_device_is_recognised_by_name() -> None:
    assert LS.d435_colour_listed(["MacBook Air Camera",
        "Intel(R) RealSense(TM) Depth Camera 435 with RGB Module RGB"]) is True  # fmt: skip
    assert LS.d435_colour_listed(["MacBook Air Camera",
        "Intel(R) RealSense(TM) Depth Camera 435 with RGB Module Depth"]) is False  # fmt: skip
    assert LS.d435_colour_listed(["MacBook Air Camera"]) is False  # not in the lab
    assert LS.d435_colour_listed(None) is None


def test_usb_speed_from_system_profiler() -> None:
    text = """      Intel(R) RealSense(TM) Depth Camera 435:
          Manufacturer: Intel(R) RealSense(TM) Depth Camera 435
          Link Speed: 480 Mb/s
"""
    assert LS.usb_speed(text) == "480 Mb/s"
    assert LS.usb_speed("Keyboard\n  Link Speed: 12 Mb/s") is None


def test_a_bad_hri_board_stops_lab_start_with_one_line(monkeypatch, capsys) -> None:
    import pytest

    monkeypatch.setenv("HRI_BOARD", "felt")
    with pytest.raises(SystemExit) as e:
        LS.main(["--check"])
    assert e.value.code == 2
    assert capsys.readouterr().err == "HRI_BOARD='felt' is not a board sheet: use one of v2, casino (default v2)\n"


def test_a_fit_failure_with_all_four_cards_asks_about_the_sheet() -> None:
    four = LS.board_not_found([3, 1, 0, 2, 17])
    assert four == (
        "board not found: all four cards seen but no fit: is HRI_BOARD right for the printed "
        "sheet (v2 60 mm, casino 27 mm)?"
    )
    some = LS.board_not_found([0, 2])
    assert some == "board not found: all four corner markers in view, no stray marker sheets"
    assert LS.board_not_found([]) == some


# speech in: whisper-server (2026-12-01)


class FakeServer:
    pid = 4242

    def __init__(self) -> None:
        self.terminated = False

    def terminate(self) -> None:
        self.terminated = True

    def wait(self, timeout: float | None = None) -> int:
        return 0


def _whisper(tmp_path: Path, *, binary: bool = True, model: bool = True, up: bool = False,
             running: list[str] | None = None) -> tuple:  # fmt: skip
    from mac import stt

    exe, ggml = tmp_path / "whisper-server", tmp_path / "ggml-small.en.bin"
    if binary:
        exe.write_text("")
    if model:
        ggml.write_bytes(b"x")
    calls: dict = {"popen": [], "stopped": 0}

    def popen(cmd: list[str], **kw: object) -> FakeServer:
        calls["popen"].append(cmd)
        return FakeServer()

    def stop_others() -> None:
        calls["stopped"] += 1

    proc, line = LS.start_whisper(
        popen=popen, ps=lambda: running or [], up=lambda: up, stop_others=stop_others,
        bin_path=exe, model=ggml, log_path=tmp_path / "whisper.log", sleep=lambda s: None,
    )  # fmt: skip
    return proc, line, calls, exe, ggml, stt


NOT_LOCAL = "the page uses Web Speech or the in-process engine"


def test_lab_start_starts_whisper_server(tmp_path: Path) -> None:
    proc, line, calls, exe, ggml, stt = _whisper(tmp_path)
    assert isinstance(proc, FakeServer)
    assert calls["popen"] == [[str(exe), "-m", str(ggml), "--host", "127.0.0.1", "--port", "8178",
                               "-nt", "-sns", "-nth", "0.7"]]  # fmt: skip
    assert line == f"speech in: whisper-server started (ggml-small.en.bin, 127.0.0.1:8178, log {tmp_path / 'whisper.log'})"
    assert stt.STT_URL.startswith("http://127.0.0.1:8178/")


def test_lab_start_leaves_a_running_whisper_server_alone(tmp_path: Path) -> None:
    ggml = tmp_path / "ggml-small.en.bin"
    proc, line, calls, *_ = _whisper(tmp_path, up=True, running=[f"whisper-server -m {ggml} --port 8178"])
    assert proc is None and calls["popen"] == [] and calls["stopped"] == 0
    assert line == "speech in: whisper-server already running (127.0.0.1:8178)"


def test_lab_start_restarts_a_whisper_server_with_another_model(tmp_path: Path) -> None:
    proc, line, calls, *_ = _whisper(tmp_path, up=True, running=["whisper-server -m /x/ggml-base.en.bin"])
    assert calls["stopped"] == 1 and len(calls["popen"]) == 1 and proc is not None
    assert line.startswith("speech in: whisper-server restarted (ggml-small.en.bin, 127.0.0.1:8178")
    assert line.endswith("(it ran another model)")


def test_lab_start_without_whisper_server_or_its_model_says_so(tmp_path: Path) -> None:
    proc, line, calls, *_ = _whisper(tmp_path, binary=False)
    assert proc is None and calls["popen"] == []
    assert line == f"speech in: whisper-server not installed: {NOT_LOCAL}"
    (tmp_path / "b").mkdir()
    proc, line, calls, _, ggml, _ = _whisper(tmp_path / "b", model=False)
    assert proc is None and line == f"speech in: no whisper model at {ggml}: {NOT_LOCAL}"


def test_lab_start_stops_only_the_whisper_server_it_started(monkeypatch, capsys) -> None:
    server = FakeServer()
    seen: list = []
    monkeypatch.setattr(LS, "start_whisper", lambda: (server, "speech in: whisper-server started (...)"))
    monkeypatch.setattr(LS, "guided", lambda whisper_pid=None: seen.append(whisper_pid) or 1)
    assert LS.main([]) == 1
    assert seen == [4242] and server.terminated  # handed to guided (the runner's env), stopped here at exit
    assert "speech in: whisper-server started (...)" in capsys.readouterr().out
    monkeypatch.setattr(LS, "start_whisper", lambda: (None, "speech in: whisper-server already running (127.0.0.1:8178)"))
    seen.clear()
    assert LS.main([]) == 1 and seen == [None]
    LS.stop_whisper(None)  # nothing started: nothing stopped


# board slack (simulation only)
LAB5 = {**LAB_1125, "cell_z": [-0.0149] * 9}


def _follow(dx: float, dy: float = 0.0) -> dict:
    lab = [[1.0, 0, 0, 0], [0, 1.0, 0, 0], [0, 0, 1.0, 1.0], [0, 0, 0, 1.0]]
    last = [row[:] for row in lab]
    last[0][3], last[1][3] = dx, dy
    return {"lab_pose": lab, "last_pose": last, "board": "casino"}


def test_slack_names_the_offset_the_cap_and_reach_per_direction() -> None:
    lines, fault = LS.slack_lines(LAB5, None, squares=5)
    assert fault == ""
    assert lines[0].startswith("board offset: none saved")
    assert lines[1].startswith("follow cap: 60 mm by the camera (100 mm with --follow-board-far), 100 mm for the arm")
    rows = [ln for ln in lines if ln.startswith("  ") and " deg (" in ln]
    assert [int(r.split(" deg")[0]) for r in rows] == list(range(0, 360, 45))
    assert any(">= 100 mm" in r for r in rows)
    # Toward -X (180 deg here) a cell leaves the arm's reach before 100 mm.
    r180 = next(r for r in rows if r.lstrip().startswith("180 deg"))
    assert ">=" not in r180 and r180.endswith("out of reach") and ", then cell " in r180


def test_slack_with_a_saved_offset_past_60_mm_gives_the_far_cap() -> None:
    lines, fault = LS.slack_lines(LAB5, _follow(0.08), squares=1, step_deg=180)
    assert lines[0].startswith("board offset: 80.0 mm, +0.00 deg from the lab.json place (casino sheet")
    assert lines[1].startswith("follow cap: 100 mm by the camera (the saved offset is past 60 mm)")
    assert fault == ""


def test_slack_says_when_the_saved_offset_would_be_refused_at_start() -> None:
    _, fault = LS.slack_lines(LAB5, _follow(-0.1), squares=1, step_deg=180)
    assert "the saved board offset would be refused at start" in fault and "out of the arm's reach" in fault
    assert "--board-at-lab" in fault


def test_reach_margins_match_reach_why_at_the_edge() -> None:
    import math

    from game import arm as arm_bridge
    from game import board_start

    from core import board_frame

    arm = arm_bridge.UrArm(LAB5, log=lambda _m: None, staging_squares=1)
    for m in board_start.reach_margins(arm, step_deg=90):
        c, s = math.cos(math.radians(m.deg)), math.sin(math.radians(m.deg))
        assert arm.board_at(board_frame.Shift(m.metres * c, m.metres * s, 0, 0)).why == ""
        if m.why:
            d = m.metres + 0.0011
            assert arm.board_at(board_frame.Shift(d * c, d * s, 0, 0)).why
            assert m.target and m.why.startswith(m.target)
    assert arm.board_offset() == (0.0, 0.0, 0.0)  # nothing taken


def test_seen_lines_preview_the_runners_start_decision() -> None:
    from runner_fakes import _pose

    saved = {"lab_pose": _pose(), "last_pose": _pose(0.03)}
    assert LS.seen_lines(None, _pose())[0].startswith("board place: no board_follow.json")
    home = LS.seen_lines(saved, _pose())
    assert home[0].startswith("board seen 0.0 mm, ") and "deg from the lab.json place; tilt 0.0 deg, height +0.0 mm" in home[0]
    assert home[1] == "runner at start: board: back on its lab.json place, no offset"
    assert LS.seen_lines(saved, _pose(0.03))[1].startswith("runner at start: board offset restored: 30.0 mm")
    moved = LS.seen_lines(saved, _pose(0.05))
    assert moved[0].startswith("board seen 50.0 mm")
    assert moved[1].startswith("runner at start: refuses: the board is 50 mm") and "--board-where-seen" in moved[1]
    other = LS.seen_lines({**saved, "board": "casino"}, _pose())  # board_start's own sheet check
    assert other[1].startswith("runner at start: refuses: the board sheet changed (casino -> v2)")


def test_seen_lines_agree_with_the_runner_on_the_touch_fingerprint() -> None:
    from runner_fakes import _pose
    t1, t2 = [[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]], [[0.0, 0.1], [1.0, 0.0], [0.0, 1.0]]
    saved = {"lab_pose": _pose(), "last_pose": _pose(0.03), "touch": t1}
    assert LS.seen_lines(saved, _pose(0.03), t1)[1].startswith("runner at start: board offset restored")
    assert "refuses" in LS.seen_lines(saved, _pose(0.03), t2)[1]
    del saved["touch"]
    assert "refuses" in LS.seen_lines(saved, _pose(0.03), t1)[1]
def test_seen_lines_never_write_the_real_board_follow_file(tmp_path, monkeypatch) -> None:
    from runner_fakes import _pose

    real = tmp_path / "board_follow.json"
    monkeypatch.setenv("HRI_BOARD_FOLLOW", str(real))
    LS.seen_lines({"lab_pose": _pose(), "last_pose": _pose(0.03)}, _pose())
    assert not real.exists()


def test_a_refusal_that_is_not_reach_is_not_called_a_reach_limit(monkeypatch) -> None:
    """a board-shape refusal printed ", then ... out of reach"."""
    from game import board_start

    shape = board_start.ReachMargin(90, 0.05, "the board shape is off: cells 0, 2, 6", "", (0.0, 1.0), 0.0)
    reach = board_start.ReachMargin(270, 0.04, "cell 6 would be out of the arm's reach there (...)", "cell 6", (0.0, -1.0), 1.0)
    monkeypatch.setattr(board_start, "reach_margins", lambda arm, step=45: [shape, reach])
    lines, _ = LS.slack_lines(LAB5, None, squares=1)
    assert lines[-2].endswith("50 mm, then refused: the board shape is off: cells 0, 2, 6")
    assert "out of reach" not in lines[-2]
    assert lines[-1].endswith("40 mm, then cell 6 out of reach")


def test_check_slack_turns_any_failure_into_one_fix_line(monkeypatch) -> None:
    """a SystemExit (or anything else) from the slack
    computation is a FIX line, never the end of the checklist."""
    from game import board_start

    monkeypatch.setattr(board_start, "load_board_follow", lambda path: None)
    cases = {
        "board slack not computed: lab.json: cell_z has 8 values": SystemExit("lab.json: cell_z has 8 values"),
        "board slack not computed: the runner exited (code 1)": SystemExit(1),
        "board slack not computed (KeyError: 'cell0')": KeyError("cell0"),
    }
    for line, err in cases.items():

        def boom(*a, err=err, **k):
            raise err

        monkeypatch.setattr(LS, "slack_lines", boom)
        rep = LS.Report()
        LS.check_slack(rep, LAB5)
        assert rep.bad == [line]


def test_a_broken_board_follow_file_is_one_fix_line(monkeypatch) -> None:
    """check_slack's own handler round load_board_follow (before the slack try)."""
    from game import board_start

    def broken(path):
        raise SystemExit("board_follow.json is broken: lab_pose is not 4x4")

    monkeypatch.setattr(board_start, "load_board_follow", broken)
    rep = LS.Report()
    LS.check_slack(rep, LAB5)
    assert rep.bad == ["board_follow.json is broken: lab_pose is not 4x4"]


def test_the_view_needs_a_valid_stable_reading_before_it_calls_the_board_empty(capsys) -> None:
    bv = SimpleNamespace(has_staged_cube=lambda i: False)
    for vf in (None, SimpleNamespace(valid=False, stable=False, board=[""] * 9), SimpleNamespace(valid=True, stable=False, board=[""] * 9)):
        rep = LS.Report()
        LS.report_view(rep, bv, vf, loaded=False)
        assert rep.bad and "board_ref.png" in rep.bad[0] and "empty" not in capsys.readouterr().out
    rep = LS.Report()
    LS.report_view(rep, bv, SimpleNamespace(valid=True, stable=True, board=[""] * 9), loaded=False)
    assert not rep.bad and not rep.board
    assert "all nine cells empty" in capsys.readouterr().out


def test_board_ref_why_turns_the_runners_refusal_into_a_fix_line(monkeypatch) -> None:
    from game import board_start

    def refuse(*a, **k):
        raise SystemExit("board_ref.png was taken 61.0 mm, +0.10 deg from the board's place now (limit 50 mm): retake it")

    monkeypatch.setattr(board_start, "staging_reference", refuse)
    assert LS.board_ref_why("img", None)[1].startswith("board_ref.png: the runner would refuse it: board_ref.png was taken 61.0 mm")
    monkeypatch.setattr(board_start, "staging_reference", lambda *a, **k: ("carried", "ok"))
    assert LS.board_ref_why("img", None) == ("carried", "")  # the runner's own (carried) reference
    monkeypatch.setattr(board_start, "staging_reference", lambda *a, **k: 1 / 0)
    assert LS.board_ref_why("img", None)[1].startswith("board_ref.png not checked (ZeroDivisionError")
