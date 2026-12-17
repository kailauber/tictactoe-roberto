"""Halt flag lock, gripper halt re-checks, a lost feedback stream, the gesture's
held-cube read and the camera stamp the guard goes by. Fakes only."""

from __future__ import annotations

import contextlib
import fcntl
import json
import math
import socket
import struct
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import gesture
import place as tool
import pytest
from conftest import TABLE, FakeController
from game import actions, phrases
from game import arm as arm_bridge
from runner_fakes import _guarded, _tick
from sim.fake_ur import local_runner

from core import place, safety
from mac import safety_eye as SE  # noqa: N812


def test_clear_halt_cannot_erase_a_halt_added_meanwhile(fake: FakeController) -> None:
    flag = Path(tool.HALT_FLAG)
    flag.write_text("roberto\n")
    out: list[bool] = []
    with Path(f"{flag}.lock").open("w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)  # the operator's halt is mid-append
        t = threading.Thread(target=lambda: out.append(tool.clear_halt("roberto")))
        t.start()
        t.join(1.5)
        assert t.is_alive()  # the clear waits instead of reading "roberto" alone
        with flag.open("a") as fh:
            fh.write("operator\n")
    t.join(10)
    assert out == [False]
    assert flag.read_text().split() == ["operator"]


def test_a_halt_waits_for_a_clear_in_progress(fake: FakeController) -> None:
    flag = Path(tool.HALT_FLAG)
    with Path(f"{flag}.lock").open("w") as lk:
        fcntl.flock(lk, fcntl.LOCK_EX)
        t = threading.Thread(target=lambda: tool.halt("operator"))
        t.start()
        t.join(1.5)
        assert t.is_alive() and not flag.exists()
    t.join(10)
    assert flag.read_text().split() == ["operator"]


def grip_server(on_set) -> tuple[SimpleNamespace, list[str]]:
    """A Robotiq URCap socket: GET STA reports `sta`, every SET goes to on_set."""
    srv = socket.create_server(("127.0.0.1", 0))
    log: list[str] = []
    state = {"STA": 3, "OBJ": 3}
    ctl = SimpleNamespace(ports={63352: srv.getsockname()[1]}, state=state)

    def serve() -> None:
        while True:
            conn, _ = srv.accept()
            with conn:
                while d := conn.recv(1024):
                    for line in d.decode().strip().split("\n"):
                        p = line.split()
                        log.append(line)
                        if p[0] == "GET":
                            conn.sendall(f"{p[1]} {state.get(p[1], 0)}".encode())
                        else:
                            on_set(p)
                            conn.sendall(b"ack")

    threading.Thread(target=serve, daemon=True).start()
    return ctl, log


@pytest.mark.parametrize(("sta", "var"), [(1, "ACT"), (3, "SPE")])
def test_a_halt_during_activation_or_setup_stops_the_gripper_move(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sta: int, var: str
) -> None:
    flag = tmp_path / "kai_halt"
    monkeypatch.setattr(tool, "HALT_FLAG", str(flag))

    def on_set(p: list[str]) -> None:
        if p[1] == var:
            flag.write_text("operator\n")

    ctl, log = grip_server(on_set)
    ctl.state["STA"] = sta
    monkeypatch.setattr(tool, "_ssh", local_runner(ctl, tool.ROBOT))
    assert tool.gripper("close") == {"halted": True}
    assert not any(x.startswith("SET POS") for x in log)


class DropsFeed(FakeController):
    """Accepts programs on 30002 but closes 30003 after a few packets."""

    def handle(self, real: int, conn: socket.socket) -> None:
        if real != 30003:
            return super().handle(real, conn)
        with conn:
            for _ in range(3):
                body = bytearray(1100)
                body[248:296] = struct.pack(">6d", *self.q)
                with contextlib.suppress(OSError):
                    conn.sendall(struct.pack(">i", len(body) + 4) + bytes(body))
                time.sleep(0.01)
        return None


def test_a_lost_feedback_stream_sends_stopj_and_latches_a_halt(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctl = DropsFeed()
    monkeypatch.setattr(tool, "_ssh", local_runner(ctl, tool.ROBOT))
    monkeypatch.setattr(tool, "HALT_FLAG", str(tmp_path / "kai_halt"))
    env = place.Envelope(floor_z=TABLE)
    q = place.solve((0.0, -0.32, 0.12), place.SEED, env)
    ctl.q = [math.radians(v) for v in q]
    ctl.dwell = 0.3
    down = place.Move("down", place.line((0.0, -0.32, 0.12), (0.0, -0.32, 0.04), q, env))
    with pytest.raises(tool.Halted, match="stop sent") as e:
        tool.run_move(down, env)
    assert "movej" in ctl.programs[0] and "stopj(" in ctl.programs[-1]
    assert Path(tool.HALT_FLAG).read_text().split() == ["feedback"]
    assert e.value.q is None


def test_an_unwritable_halt_flag_is_reported_not_latched(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctl = DropsFeed()
    monkeypatch.setattr(tool, "_ssh", local_runner(ctl, tool.ROBOT))
    monkeypatch.setattr(tool, "HALT_FLAG", str(tmp_path / "no_dir" / "kai_halt"))
    env = place.Envelope(floor_z=TABLE)
    q = place.solve((0.0, -0.32, 0.12), place.SEED, env)
    ctl.q = [math.radians(v) for v in q]
    ctl.dwell = 0.3
    down = place.Move("down", place.line((0.0, -0.32, 0.12), (0.0, -0.32, 0.04), q, env))
    with pytest.raises(tool.Halted, match="NOT latched: USE THE E-STOP") as e:
        tool.run_move(down, env)
    assert "stopj(" in ctl.programs[-1] and e.value.unconfirmed


def test_a_lost_stream_during_a_probe_stops_and_latches(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctl = DropsFeed()
    monkeypatch.setattr(tool, "HALT_FLAG", str(tmp_path / "kai_halt"))
    text = (
        tool.PROBE.replace("__ROBOT__", tool.ROBOT)
        .replace("__HALT__", tool.HALT_FLAG)
        .replace("__PROG__", repr("def kai_probe():\nend\n"))
        .replace("__LIMIT__", "20")
    )
    d = json.loads(local_runner(ctl, tool.ROBOT)(text).strip().splitlines()[-1])
    assert d["halted"] and d["stop"] == "sent" and d["latched"]
    assert "stopj(" in ctl.programs[-1]
    assert Path(tool.HALT_FLAG).read_text().split() == ["feedback"]


def test_an_unconfirmed_stop_says_to_use_the_estop() -> None:
    e = tool.halted("down", {"halted": True, "stop": "unconfirmed", "why": "feedback lost"})
    assert "stop unconfirmed" in str(e) and "E-STOP" in str(e)


def gesture_out(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sta: int, obj: int) -> tuple[dict, list[str]]:
    ctl = FakeController()
    grip, log = grip_server(lambda p: None)
    grip.state.update(STA=sta, OBJ=obj)
    ctl.ports[63352] = grip.ports[63352]
    monkeypatch.setattr(tool, "HALT_FLAG", str(tmp_path / "kai_halt"))
    text, _ = gesture.script("nod", 1.0, guard=True)
    return json.loads(local_runner(ctl, tool.ROBOT)(text).strip().splitlines()[-1]), log


@pytest.mark.parametrize(
    ("sta", "obj", "why"),
    [(3, 2, "OBJ 2"), (3, 1, "OBJ 1"), (3, 0, "OBJ 0"), (3, 9, "OBJ 9"), (0, 3, "not active")],
)
def test_a_gesture_is_refused_with_a_cube_held_or_the_state_unknown(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path, sta: int, obj: int, why: str
) -> None:
    d, log = gesture_out(monkeypatch, tmp_path, sta, obj)
    assert why in d["refused"]
    assert log and all(x.startswith("GET") for x in log)


def test_a_gesture_is_refused_when_the_gripper_cannot_be_read(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    ctl = FakeController()
    s = socket.socket()
    s.bind(("127.0.0.1", 0))
    ctl.ports[63352] = s.getsockname()[1]
    s.close()
    monkeypatch.setattr(tool, "HALT_FLAG", str(tmp_path / "kai_halt"))
    text, _ = gesture.script("nod", 1.0, guard=True)
    d = json.loads(local_runner(ctl, tool.ROBOT)(text).strip().splitlines()[-1])
    assert "gripper state unknown" in d["refused"]


def test_a_gesture_runs_with_an_open_active_gripper(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    d, _ = gesture_out(monkeypatch, tmp_path, 3, 3)
    assert "refused" not in d  # it went on to run


class Cap:
    """A camera that delivers frames until `stalled`."""

    def __init__(self) -> None:
        self.stalled = False

    def set(self, *a: object) -> None: ...

    def release(self) -> None: ...

    def read(self) -> tuple[bool, object]:
        time.sleep(0.01)
        if self.stalled:
            return False, None
        return True, SimpleNamespace(shape=(720, 1280, 3))


def test_camera_thread_stamps_each_captured_frame_once() -> None:
    cap = Cap()
    cam = SE.CameraThread(0, (1280, 720), cap=cap, log=lambda s: None)
    end = time.monotonic() + 2
    while cam.latest() is None and time.monotonic() < end:
        time.sleep(0.01)
    time.sleep(0.05)
    cap.stalled = True
    time.sleep(0.1)
    assert cam.latest() is not None
    seq, t = cam.stamp
    time.sleep(0.15)
    assert cam.latest() is not None and cam.stamp == (seq, t)  # cached: same frame
    time.sleep(0.5)
    assert cam.latest() is None and cam.stamp is None
    cam.stop()


def test_the_guard_counts_a_captured_frame_once_and_goes_by_its_capture_time(
    no_hardware: None,
) -> None:
    run, _, _, _, t = _guarded()
    cap = t[0]
    run.grab_stamp = lambda: (1, cap)  # the camera stalls after this one frame
    _tick(run, t, 1)
    clear = run.monitor._state["micro"].clear
    _tick(run, t, 4)
    assert run.monitor._state["micro"].clear == clear
    assert run.monitor.level(cap + 0.51)[0] is safety.Level.HALT


class HaltedArm(arm_bridge.SimArm):
    """A place that came back halted with the stop unconfirmed."""

    def place(self, cell: int, square: int | None = 0) -> actions.ArmResult:
        return actions.ArmResult("place", False, "halted", cell=cell, holding=True, unconfirmed=True)


def test_an_unconfirmed_stop_speaks_the_halt_failed_line_and_blocks_reset(no_hardware: None) -> None:
    from runner_fakes import CubeEye, _gated, _roberto_said

    arm = HaltedArm(0.0, log=lambda s: None)
    run, hub, _ = _gated(arm, CubeEye(2))
    run.game.holding = True
    run.run_actions(run.game._gate(50.0))
    run.worker.join(2.0)
    run.step()
    g = run.game
    said = _roberto_said(hub)
    assert phrases.HALT_FAILED_LINE in said and phrases.HALTED_LINE not in said
    assert g.phase == "fault" and g.arm == "halted" and "E-stop" in g.message
    assert g.on_command({"cmd": "reset_arm"}, 60.0) == [actions.Log("reset arm refused: the stop is not confirmed")]
    assert not g.busy


def test_ur_arm_gesture_and_retreat_carry_the_unconfirmed_stop(monkeypatch: pytest.MonkeyPatch) -> None:
    h = tool.halted("nod", {"halted": True, "stop": "unconfirmed", "why": "x"})

    def boom(*a: object, **k: object) -> None:
        raise h

    monkeypatch.setattr(gesture, "play", boom)
    arm = arm_bridge.UrArm.__new__(arm_bridge.UrArm)
    arm.log, arm.scale, arm.clock, arm.holding = lambda s: None, 1.0, time.monotonic, False
    arm._log_timing = lambda *a, **k: None
    r = arm.gesture("nod")
    assert r.why == "halted" and r.unconfirmed
