"""infra/tools/place.py against a fake controller speaking the UR ports it uses.

The scripts the tool would run on the NUC run here instead, against local
fakes of the realtime (30003), secondary (30002), dashboard (29999) and
gripper (63352) interfaces, so the wait loop and the URScript are exercised.
"""

from __future__ import annotations

import argparse
import ast
import json
import math
import re
import sys
from pathlib import Path

import place as tool
import pytest
from conftest import TABLE, FakeController

from core import place, ur3e
from core import urscript as us


def args(**kw: object) -> argparse.Namespace:
    base: dict[str, object] = {"execute": True, "estop_confirmed": True, "step": False}
    base.update(kw)
    return argparse.Namespace(**base)


def test_every_nuc_script_is_valid_python() -> None:
    src = tool.GRIPPER_PY.read_text().split("\ndef main()")[0]
    for script in (
        tool.READ,
        tool.RUN.replace("__PROG__", "''")
        .replace("__CHECKPOINTS__", "[[0]*6]")
        .replace("__LIMIT__", "1"),
        tool.STATUS,
        tool.GRIPPER.replace("__GRIPPER__", src)
        .replace("__OPEN__", "90")
        .replace("__SPEED__", "80")
        .replace("__FORCE__", "60"),
    ):
        ast.parse(script)


def test_urscript_blends_all_but_the_last_waypoint() -> None:
    env = place.Envelope(floor_z=TABLE)
    a = place.solve((0.0, -0.32, 0.10), place.SEED, env)
    wps = place.line((0.0, -0.32, 0.10), (0.0, -0.32, 0.07), a, env)
    prog = tool.urscript(place.Move("x", wps, slow=True), a, env)
    assert prog.startswith("def kai_place():\n") and prog.endswith("end\n")
    assert "set_target_payload(1.000, " in prog.splitlines()[1]
    blends = re.findall(r"r=([0-9.]+)\)", prog)
    assert [float(b) for b in blends] == [tool.BLEND, tool.BLEND, 0.0]
    assert all(f"v={tool.SPEED[True][1]:.4f}" in ln for ln in prog.splitlines()[2:-1])


def test_urscript_creeps_on_the_last_waypoints() -> None:
    env = place.Envelope(floor_z=TABLE)
    a = place.solve((0.0, -0.32, 0.10), place.SEED, env)
    wps = place.line((0.0, -0.32, 0.10), (0.0, -0.32, 0.06), a, env)
    prog = tool.urscript(place.Move("x", wps, slow=True, creep=2), a, env)
    lines = [ln for ln in prog.splitlines() if "movej(" in ln]
    fast, creep = tool.SPEED[True], tool.CREEP
    assert all(f"v={fast[1]:.4f}" in ln for ln in lines[:-2])
    assert all(f"a={creep[0]:.4f}, v={creep[1]:.4f}" in ln for ln in lines[-2:])


def test_urscript_refuses_a_program_that_leaves_the_envelope() -> None:
    env = place.Envelope(floor_z=TABLE)
    a = place.solve((0.0, -0.32, 0.10), place.SEED, env)
    wall = place._tip_ik((0.30, -0.02, 0.10), a, env.tool_length, 0.0)
    assert wall is not None
    with pytest.raises(SystemExit, match="refusing x: move 1"):
        tool.urscript(place.Move("x", (wall,)), a, env)


def test_urscript_refuses_a_speed_above_the_cap() -> None:
    env = place.Envelope(floor_z=TABLE)
    a = place.solve((0.0, -0.32, 0.10), place.SEED, env)
    b = place.solve((0.0, -0.32, 0.12), a, env)
    with pytest.raises(ValueError, match="speed scale"):
        tool.urscript(place.Move("x", (b,)), a, env, scale=1.5)


def test_place_runs_the_plan_against_the_fake_controller(fake: FakeController) -> None:
    assert tool.cmd_place(args(cell=4)) == 0
    assert len(fake.programs) == 3  # one blended program per leg between grips
    assert (
        max(
            abs(math.degrees(a) - b) for a, b in zip(fake.q, ur3e.HOME_DEG, strict=True)
        )
        < 0.01
    )
    assert json.loads(tool.STATE.read_text())["next_supply"] == 1


def test_nothing_moves_without_both_flags(fake: FakeController) -> None:
    with pytest.raises(SystemExit, match="refusing"):
        tool.cmd_place(args(cell=4, estop_confirmed=False))
    with pytest.raises(SystemExit, match="refusing"):
        tool.cmd_place(args(cell=4, execute=False))
    assert fake.programs == []


def test_local_mode_is_refused(fake: FakeController) -> None:
    fake.remote = False
    with pytest.raises(SystemExit, match="Remote"):
        tool.cmd_place(args(cell=4))
    assert fake.programs == []


def test_place_refuses_when_not_at_home(fake: FakeController) -> None:
    fake.q[0] += math.radians(10)
    with pytest.raises(SystemExit, match="not at home"):
        tool.cmd_place(args(cell=4))
    assert fake.programs == []


def test_teach_refuses_a_tilted_tool(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    assert tool.cmd_teach(argparse.Namespace(name="cell0")) == 2
    assert "not vertical" in capsys.readouterr().out


def test_teach_stores_the_tip_of_a_vertical_tool(fake: FakeController) -> None:
    q = place.solve(
        (0.05, -0.30, TABLE + 0.004), place.SEED, place.Envelope(floor_z=TABLE)
    )
    fake.q = [math.radians(v) for v in q]
    assert tool.cmd_teach(argparse.Namespace(name="supply")) == 0
    stored = json.loads(tool.STATE.read_text())["supply"][-1]
    assert stored == pytest.approx([0.05, -0.30, TABLE + 0.004], abs=0.001)


def test_reteaching_the_board_warns_about_old_per_target_heights(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    q = place.solve(
        (0.05, -0.30, TABLE + 0.004), place.SEED, place.Envelope(floor_z=TABLE)
    )
    fake.q = [math.radians(v) for v in q]
    s = tool.load()
    s["staging_z"] = [TABLE]
    tool.save(s)
    assert tool.cmd_teach(argparse.Namespace(name="cell0")) == 0
    assert "staging_z were probed on the old touch-offs" in capsys.readouterr().out
    assert tool.cmd_teach(argparse.Namespace(name="supply")) == 0
    assert "old touch-offs" not in capsys.readouterr().out


def test_a_bad_board_touch_off_stops_planning(fake: FakeController) -> None:
    s = tool.load()
    s["cell2"] = [0.10, -0.26, TABLE + 0.003]
    tool.save(s)
    with pytest.raises(SystemExit, match="do not form the board"):
        tool.cmd_plan(argparse.Namespace(cell=4))


def test_a_protective_stop_is_refused(fake: FakeController) -> None:
    fake.safety = b"PROTECTIVE_STOP"
    with pytest.raises(SystemExit, match="not NORMAL"):
        tool.cmd_place(args(cell=4))
    assert fake.programs == []


def test_a_move_that_does_not_arrive_is_halted(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.frozen = True
    monkeypatch.setattr(tool, "MOVE_SLACK_S", 1.0)
    monkeypatch.setattr(tool, "MOVE_TIME_FACTOR", 0.0)
    monkeypatch.setattr(tool, "MOVE_MIN_LIMIT_S", 0.0)
    with pytest.raises(SystemExit, match="Sent stopj"):
        tool.cmd_place(args(cell=4))
    assert len(fake.programs) == 2
    assert "stopj(" in fake.programs[-1] and "movej" not in fake.programs[-1]


def test_show_and_teach_label_both_frames(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    tool.cmd_show(argparse.Namespace())
    out = capsys.readouterr().out
    for line in out.splitlines():
        if line.startswith(("table", "cell0", "cell2", "cell6", "supply", "  cell")):
            assert "pendant" in line and "base_link" in line, line
    # supply0 is at pendant (0.20, -0.25): base_link negates X and Y.
    supply = next(ln for ln in out.splitlines() if ln.startswith("supply0"))
    assert "base_link  -200.0  +250.0" in supply
    q = place.solve(
        (0.05, -0.30, TABLE + 0.004), place.SEED, place.Envelope(floor_z=TABLE)
    )
    fake.q = [math.radians(v) for v in q]
    tool.cmd_teach(argparse.Namespace(name="supply"))
    taught = capsys.readouterr().out
    assert "pendant" in taught and "base_link" in taught


def test_ursim_mode_skips_only_the_remote_check(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(tool, "SIM", True)
    fake.remote = False
    assert tool.robot_ok() == (True, "")
    fake.safety = b"PROTECTIVE_STOP"
    assert tool.robot_ok()[0] is False


def test_ursim_mode_refuses_a_robot_that_is_not_on_this_mac(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(tool, "SIM", True)
    monkeypatch.setattr(tool, "ROBOT", "192.168.2.100")
    ran: list[str] = []
    monkeypatch.setattr(tool.subprocess, "run", lambda *a, **k: ran.append("x"))
    with pytest.raises(SystemExit, match="refusing"):
        tool.robot_ok()
    assert ran == []


def test_ursim_mode_defaults_to_this_mac(monkeypatch: pytest.MonkeyPatch) -> None:
    import importlib

    monkeypatch.setenv("HRI_URSIM", "1")
    monkeypatch.delenv("HRI_ROBOT_IP", raising=False)
    sim = importlib.reload(tool)
    try:
        assert sim.SIM is True and sim.ROBOT == "127.0.0.1"
        monkeypatch.setenv("HRI_URSIM", "0")
        real = importlib.reload(tool)
        assert real.SIM is False and real.ROBOT == "192.168.2.100"
    finally:
        monkeypatch.delenv("HRI_URSIM", raising=False)
        importlib.reload(tool)


def test_blends_never_overlap_the_next_segment() -> None:
    env = place.Envelope(floor_z=TABLE)
    here = place.solve((0.0, -0.32, 0.078), place.SEED, env)
    up = place.line((0.0, -0.32, 0.078), (0.0, -0.32, 0.100), here, env)
    nearly_same = place.solve((0.0001, -0.32, 0.100), up[-1], env)
    wps = tool.dedupe((*up, nearly_same))
    radii = tool.blends(wps, tool.BLEND)
    flanges = [ur3e.flange(q) for q in wps]
    for i, r in enumerate(radii[:-1]):
        assert r <= 0.4 * math.dist(flanges[i], flanges[i + 1]) + 1e-9
        if i:
            assert r <= 0.4 * math.dist(flanges[i - 1], flanges[i]) + 1e-9
    assert radii[-1] == 0.0
    assert wps[-1] == nearly_same and len(wps) == len(up)


def test_dedupe_keeps_distinct_points_and_the_last() -> None:
    a, b = (0.0,) * 6, (1.0,) * 6
    assert tool.dedupe((a, b, (1.01,) * 6)) == [a, (1.01,) * 6]
    assert tool.dedupe((a, b)) == [a, b]


def camera_state() -> dict:
    s = tool.load()
    for k in ("cell0", "cell2", "cell6", "supply"):
        s.pop(k, None)
    s["camera_cells"] = [
        list(c)
        for c in place.board_cells(
            (-0.06, -0.26, 0.0), (0.06, -0.26, 0.0), (-0.06, -0.38, 0.0)
        )
    ]
    s["camera_cube"] = [0.20, -0.25, 0.004]
    return s


def test_camera_cells_need_a_probed_board_height(fake: FakeController) -> None:
    tool.save(camera_state())
    with pytest.raises(SystemExit, match="probe the board"):
        tool.cmd_plan(argparse.Namespace(cell=1))


def test_camera_cells_take_xy_from_the_camera_and_z_from_the_probe(
    fake: FakeController,
) -> None:
    s = camera_state()
    s["board"] = [0.0, -0.32, TABLE + 0.002]
    tool.save(s)
    c = tool.cells(tool.load())[1]
    assert c == pytest.approx((0.0, -0.26, TABLE + 0.002))
    assert tool.supply_spot(tool.load()) == pytest.approx((0.20, -0.25, TABLE))


def test_placing_from_the_camera_cube_uses_it_up(fake: FakeController) -> None:
    s = camera_state()
    s["board"] = [0.0, -0.32, TABLE + 0.002]
    tool.save(s)
    assert tool.cmd_place(args(cell=1)) == 0
    assert "camera_cube" not in tool.load()
    with pytest.raises(SystemExit, match="vision.py cube"):
        tool.supply_spot(tool.load())


def test_probe_script_creeps_down_and_stops_on_a_force_change() -> None:
    prog = tool.probe_script(0.1)
    assert "f0 = get_tcp_force()" in prog
    assert f"speedl([0, 0, -{tool.PROBE_SPEED}" in prog
    assert f"> {tool.PROBE_FORCE}" in prog and "> 0.1000" in prog
    assert "get_actual_tcp_pose()[" not in prog


def test_over_mat_goes_beside_the_board_at_hover_height(fake: FakeController) -> None:
    s = camera_state()
    tool.save(s)
    start = place.solve((0.0, -0.32, 0.10), place.SEED, place.Envelope(floor_z=TABLE))
    fake.q = [math.radians(v) for v in start]
    ns = argparse.Namespace(target="mat", execute=True, estop_confirmed=True)
    assert tool.cmd_over(ns) == 0
    last = re.findall(r"movej\(\[([^\]]+)\]", fake.programs[-1])[-1]
    q = tuple(math.degrees(float(v)) for v in last.split(","))
    assert place.tip(q, ur3e.GRIPPER_LENGTH) == pytest.approx(
        (0.15, -0.32, TABLE + 0.09), abs=0.002
    )


def test_status_reports_remote_and_safety(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    fake.remote = False
    tool.cmd_status(argparse.Namespace())
    out = capsys.readouterr().out
    assert "pendant in Local" in out and "NORMAL" in out


def test_short_segments_get_smaller_blends() -> None:
    # 3 mm up then 3 mm across: a 2 mm blend at both ends of the 3 mm segment
    # would overlap, which is what stopped the lifts short on 2026-11-12.
    env = place.Envelope(floor_z=TABLE)
    a = place.solve((0.0, -0.32, 0.080), place.SEED, env)
    b = place.solve((0.0, -0.32, 0.083), a, env)
    c = place.solve((0.003, -0.32, 0.083), b, env)
    d = place.solve((0.006, -0.32, 0.083), c, env)
    wps = tool.dedupe((a, b, c, d))
    radii = tool.blends(wps, tool.BLEND)
    assert len(wps) == 4
    assert 0 < radii[1] < tool.BLEND and 0 < radii[2] < tool.BLEND
    flanges = [ur3e.flange(q) for q in wps]
    assert radii[1] + radii[2] < math.dist(flanges[1], flanges[2])


def test_probe_stops_on_a_change_from_its_starting_force() -> None:
    lines = [ln.strip() for ln in tool.probe_script(0.1).splitlines()]
    assert "f0 = get_tcp_force()" in lines
    assert lines.index("f0 = get_tcp_force()") < lines.index("while True:")
    for axis, i in (("dx", 0), ("dy", 1), ("dz", 2)):
        assert f"{axis} = f[{i}] - f0[{i}]" in lines
    assert f"if sqrt(dx * dx + dy * dy + dz * dz) > {tool.PROBE_FORCE}:" in lines
    assert not any("norm(" in ln for ln in lines)


def vertical_at(x: float, y: float, z: float) -> list[float]:
    q = place.solve((x, y, z), place.SEED, place.Envelope(floor_z=-0.1))
    return [math.radians(v) for v in q]


def test_probe_reports_contact_when_the_arm_stops(fake: FakeController) -> None:
    fake.q = vertical_at(0.0, -0.32, 0.05)
    ns = argparse.Namespace(
        name="board", lowest=-0.03, retreat=0.03, execute=True, estop_confirmed=True
    )
    assert tool.cmd_probe(ns) == 0
    assert "speedl(" in fake.programs[0]
    stored = tool.load()["board"]
    assert stored[2] > -0.03 + 0.002


def test_probe_that_never_moves_is_halted(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake.q = vertical_at(0.0, -0.32, 0.05)
    fake.probe_steps = 0
    monkeypatch.setattr(tool, "PROBE_SLACK_S", 0.5)
    ns = argparse.Namespace(
        name="board", lowest=0.049, retreat=0.03, execute=True, estop_confirmed=True
    )
    with pytest.raises(SystemExit, match="Sent stopj"):
        tool.cmd_probe(ns)
    assert "stopj(" in fake.programs[-1]
    assert "board" not in tool.load()


def test_probe_refuses_a_tilted_tool(fake: FakeController) -> None:
    ns = argparse.Namespace(
        name="", lowest=-0.03, retreat=0.03, execute=True, estop_confirmed=True
    )
    with pytest.raises(SystemExit, match="not vertical"):
        tool.cmd_probe(ns)  # at home the tool points sideways
    assert fake.programs == []


def test_probe_refuses_the_wall_side(fake: FakeController) -> None:
    q = place._tip_ik((0.30, -0.02, 0.10), place.SEED, 0.20, 0.0)
    assert q is not None
    fake.q = [math.radians(v) for v in q]
    ns = argparse.Namespace(
        name="", lowest=-0.03, retreat=0.03, execute=True, estop_confirmed=True
    )
    with pytest.raises(SystemExit, match="wall side"):
        tool.cmd_probe(ns)
    assert fake.programs == []


def test_probe_script_is_valid_python() -> None:
    ast.parse(tool.PROBE.replace("__PROG__", "''").replace("__LIMIT__", "1"))


def test_every_program_sets_the_payload_first(fake: FakeController) -> None:
    assert tool.probe_script(0.1).splitlines()[1].startswith("  set_target_payload(1.000")
    assert tool.cmd_place(args(cell=4)) == 0
    for prog in fake.programs:
        if "movej" in prog:
            assert prog.splitlines()[1].startswith("  set_target_payload(1.000")


def test_a_measured_payload_is_used(fake: FakeController) -> None:
    tool.cmd_payload(argparse.Namespace(kg=1.12, cog=[0.0, 0.002, 0.064]))
    assert "set_target_payload(1.120, [0.0000, 0.0020, 0.0640])" in tool.probe_script(0.1)
    with pytest.raises(SystemExit, match="implausible"):
        tool.cmd_payload(argparse.Namespace(kg=0.19, cog=[0.0, 0.0, 0.0]))


def test_a_halt_stops_a_move_and_blocks_the_next(fake: FakeController) -> None:
    import threading
    import time

    env = place.Envelope(floor_z=TABLE)
    q = place.solve((0.0, -0.32, 0.12), place.SEED, env)
    fake.q = [math.radians(v) for v in q]
    down = place.Move("down", place.line((0.0, -0.32, 0.12), (0.0, -0.32, 0.04), q, env))
    fake.dwell = 0.3  # 8 waypoints: 2.4 s
    threading.Timer(0.8, tool.halt).start()
    t0 = time.monotonic()
    with pytest.raises(tool.Halted) as e:
        tool.run_move(down, env)
    assert time.monotonic() - t0 < 2.0
    assert fake.visited < len(down.waypoints)
    assert e.value.q is not None and place.tip(e.value.q, env.tool_length)[2] > 0.05
    assert "stopj(" in fake.programs[-1]
    with pytest.raises(tool.Halted):
        tool.run_move(down, env)  # refused before sending: the flag is still there
    tool.clear_halt()
    tool.run_move(place.remaining(down, e.value.q), env)
    assert place.tip(tool.read_q(), env.tool_length)[2] == pytest.approx(0.04, abs=0.002)


def test_a_flag_alone_stops_the_move_the_script_sends_stopj(
    fake: FakeController,
) -> None:
    """halt()'s own stopj can go out before a program starts and be replaced by
    it; the flag must still stop that program."""
    import threading
    import time
    from pathlib import Path

    env = place.Envelope(floor_z=TABLE)
    q = place.solve((0.0, -0.32, 0.12), place.SEED, env)
    fake.q = [math.radians(v) for v in q]
    down = place.Move("down", place.line((0.0, -0.32, 0.12), (0.0, -0.32, 0.04), q, env))
    fake.dwell = 0.3
    threading.Timer(0.8, Path(tool.HALT_FLAG).touch).start()
    t0 = time.monotonic()
    with pytest.raises(tool.Halted):
        tool.run_move(down, env)
    assert time.monotonic() - t0 < 2.0
    assert "stopj(" in fake.programs[-1]
    assert fake.visited < len(down.waypoints)
    tool.clear_halt()


def test_an_unconfirmed_halt_is_an_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(tool, "_ssh", lambda script, timeout=60: "ssh: connect timed out")
    with pytest.raises(tool.HaltFailedError, match="not confirmed"):
        tool.halt()


def test_a_probe_refuses_while_halted(fake: FakeController) -> None:
    fake.q = vertical_at(0.0, -0.32, 0.05)
    tool.halt()
    ns = argparse.Namespace(
        name="board", lowest=-0.03, retreat=0.03, execute=True, estop_confirmed=True
    )
    with pytest.raises(SystemExit, match="probe halted"):
        tool.cmd_probe(ns)
    assert not any("speedl(" in p for p in fake.programs)
    assert "board" not in tool.load()
    tool.clear_halt()


def test_play_lifts_only_its_own_halt(fake: FakeController) -> None:
    from pathlib import Path

    tool.halt()  # the operator's, from a terminal
    assert tool.clear_halt(owner="play") is False
    assert Path(tool.HALT_FLAG).exists()
    tool.halt(owner="play")  # on top: the operator's stays
    assert tool.clear_halt(owner="play") is False
    assert Path(tool.HALT_FLAG).read_text().split() == ["operator"]
    assert tool.clear_halt() is True  # place.py clear-halt lifts every halt
    assert not Path(tool.HALT_FLAG).exists()
    tool.halt(owner="play")
    assert tool.clear_halt(owner="play") is True


def test_the_speed_scale_slows_every_move(monkeypatch: pytest.MonkeyPatch) -> None:
    env = place.Envelope(floor_z=TABLE)
    a = place.solve((0.0, -0.32, 0.10), place.SEED, env)
    b = place.solve((0.0, -0.32, 0.12), a, env)
    full = tool.urscript(place.Move("x", (b,)), a, env, 1.0)
    quarter = tool.urscript(place.Move("x", (b,)), a, env, 0.25)
    v_full = float(re.findall(r"v=([0-9.]+)", full)[0])
    v_q = float(re.findall(r"v=([0-9.]+)", quarter)[0])
    assert v_q == pytest.approx(v_full * 0.25, abs=1e-4)
    monkeypatch.setenv("HRI_SPEED_SCALE", "0.25")
    assert tool.speed_scale() == 0.25
    monkeypatch.setenv("HRI_SPEED_SCALE", "1.5")
    with pytest.raises(SystemExit, match="outside"):
        tool.speed_scale()


# shift


def shift_args(
    dx: float, dy: float, dz: float = 0.0, write: bool = False
) -> argparse.Namespace:
    return argparse.Namespace(dx_mm=dx, dy_mm=dy, dz=dz, write=write)


def rotated_board(yaw_deg: float, flip_rows: bool = False) -> dict:
    """A board centred at (0, -0.32), columns turned by yaw, 120 mm across.
    Rows run away from the base unless flip_rows (cell 6 nearest the robot)."""
    a = math.radians(yaw_deg)
    u = (math.cos(a), math.sin(a))
    v = (-u[1], u[0])
    if v[1] > 0:  # away from the base is -y here
        v = (-v[0], -v[1])
    if flip_rows:
        v = (-v[0], -v[1])

    def at(col: int, row: int) -> list[float]:
        return [
            0.06 * ((col - 1) * u[0] + (row - 1) * v[0]),
            -0.32 + 0.06 * ((col - 1) * u[1] + (row - 1) * v[1]),
            TABLE + 0.003,
        ]

    return {"cell0": at(0, 0), "cell2": at(2, 0), "cell6": at(0, 2)}


@pytest.mark.parametrize("yaw", [0.0, 30.0, -20.0, 180.0])
@pytest.mark.parametrize("flip", [False, True])
def test_shift_follows_the_board_axes_whatever_its_yaw(yaw: float, flip: bool) -> None:
    s = {"table": [0.0, -0.32, TABLE], **rotated_board(yaw, flip)}
    old = tool.cells(s)
    new = tool.cells(tool.shifted(s, 10.0, 0.0))
    # +DX: toward the cell 2 column
    col = (old[2][0] - old[0][0], old[2][1] - old[0][1])
    d = (new[4][0] - old[4][0], new[4][1] - old[4][1])
    assert math.hypot(*d) == pytest.approx(0.010)
    assert (d[0] * col[0] + d[1] * col[1]) / math.hypot(*col) == pytest.approx(0.010)
    # +DY: along the rows, the way that leads away from the base origin
    row = (old[6][0] - old[0][0], old[6][1] - old[0][1])
    out = (old[4][0], old[4][1])
    for dy, sign in ((10.0, 1), (-10.0, -1)):
        n = tool.cells(tool.shifted(s, 0.0, dy))[4]
        d = (n[0] - old[4][0], n[1] - old[4][1])
        assert math.hypot(*d) == pytest.approx(0.010)
        assert abs(d[0] * row[1] - d[1] * row[0]) < 1e-9  # parallel to the rows
        assert sign * (d[0] * out[0] + d[1] * out[1]) > 0  # away / toward the base


def test_shift_moves_every_cell_and_dz_moves_the_height() -> None:
    s = {"table": [0.0, -0.32, TABLE], **rotated_board(0.0), "cells_from": "print"}
    new_s = tool.shifted(s, 3.0, -4.0, dz_mm=-1.5)
    old, new = tool.cells(s), tool.cells(new_s)
    for o, n in zip(old, new, strict=True):
        assert n[0] - o[0] == pytest.approx(0.003)
        assert n[1] - o[1] == pytest.approx(0.004)  # toward the robot is +y here
        assert n[2] - o[2] == pytest.approx(-0.0015)
    assert new_s["cells_from"].startswith("print; then +3.0 mm")
    assert s["cell0"] == rotated_board(0.0)["cell0"]  # the input is untouched


def test_shift_of_camera_cells_moves_xy_and_the_board_height() -> None:
    cam = [[0.06 * (i % 3 - 1), -0.32 - 0.06 * (i // 3 - 1), 0.0] for i in range(9)]
    s = {"camera_cells": cam, "board": [0.0, -0.32, TABLE]}
    new_s = tool.shifted(s, 5.0, 5.0, dz_mm=2.0)
    old, new = tool.cells(s), tool.cells(new_s)
    assert new[4][0] - old[4][0] == pytest.approx(0.005)
    assert new[4][1] - old[4][1] == pytest.approx(-0.005)
    assert new[4][2] - old[4][2] == pytest.approx(0.002)


def test_shift_refuses_large_or_sideways_offsets() -> None:
    s = {"table": [0.0, -0.32, TABLE], **rotated_board(0.0)}
    with pytest.raises(SystemExit, match="refusing"):
        tool.shifted(s, 150.0, 0.0)
    with pytest.raises(SystemExit, match="refusing"):
        tool.shifted(s, 0.0, 0.0, dz_mm=25.0)
    sideways = {"table": [0.0, -0.32, TABLE], **rotated_board(90.0)}
    with pytest.raises(SystemExit, match="ambiguous"):
        tool.shifted(sideways, 1.0, 0.0)


def test_shift_is_a_dry_run_without_write(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    before = tool.STATE.read_text()
    assert tool.cmd_shift(shift_args(5.0, 5.0)) == 0
    out = capsys.readouterr().out
    assert "cell 4 now" in out and "cell 4 new" in out and "dry run" in out
    assert tool.STATE.read_text() == before
    assert list(tool.STATE.parent.glob("lab.json.bak-*")) == []
    assert fake.programs == []


def test_shift_write_backs_up_then_saves(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    assert Path.home() / ".hri" / "lab.json" != tool.STATE
    before = tool.STATE.read_text()
    old4 = tool.cells(tool.load())[4]
    assert tool.cmd_shift(shift_args(0.0, 10.0, write=True)) == 0
    baks = list(tool.STATE.parent.glob("lab.json.bak-*"))
    assert len(baks) == 1 and baks[0].read_text() == before
    new4 = tool.cells(tool.load())[4]
    assert new4[1] - old4[1] == pytest.approx(-0.010)  # away from the robot: -y
    assert "backup" in capsys.readouterr().out
    assert fake.programs == []
    tool.cmd_shift(shift_args(0.0, -10.0, write=True))  # same second: no clobber
    assert len(list(tool.STATE.parent.glob("lab.json.bak-*"))) == 2


# check


def test_check_squares_the_fingers_to_the_board_like_place(
    fake: FakeController,
) -> None:
    s = tool.load()
    s.update(rotated_board(15.0))
    tool.save(s)
    steps = tool.check_steps(s, "4")
    near = steps[1].waypoints[-1]  # type: ignore[union-attr]
    assert place.is_vertical(near)
    yaw = tool.board_yaw(tool.cells(s))
    assert abs(place._wrap90(place.finger_yaw(near) - yaw)) < 1.0
    at_cell = next(
        m for m in tool.make_plan(s, 4) if getattr(m, "label", "") == "down to cell"
    )
    placed = at_cell.waypoints[-1]  # type: ignore[union-attr]
    assert abs(place._wrap90(place.finger_yaw(placed) - place.finger_yaw(near))) < 1.0
    tip = place.tip(near, s["tool_length"])
    c4 = tool.cells(s)[4]
    assert tip[2] - c4[2] == pytest.approx(0.03, abs=0.001)
    assert math.dist(tip[:2], c4[:2]) < 0.001


def _shifted_lab() -> dict:
    """A board whose lab.json supply list was not moved with the cells (the
    2026-11-18 state: supply 15 mm off square 1)."""
    s = {
        "table": [0.0, -0.32, TABLE],
        "cell0": [-0.06, -0.26, TABLE],
        "cell2": [0.06, -0.26, TABLE],
        "cell6": [-0.06, -0.38, TABLE],
        "tool_length": 0.25,
    }
    s["supply"] = [
        [p[0], p[1] - 0.015, TABLE - 0.0024]
        for p in (tool.staging_spot(s, 0), tool.staging_spot(s, 1))
    ]
    return s


def test_staging_squares_come_from_the_board_not_the_supply_list() -> None:
    from game import arm as arm_bridge

    s = _shifted_lab()
    runner = arm_bridge.UrArm(s, log=lambda _: None).staging_spot()
    for got in (tool.staging_spot(s, 0), tool.supply_spot(s), tool._pick_offset(s, None, 0)[0]):
        assert math.dist(got, runner) < 1e-4  # < 0.1 mm
    assert math.dist(tool.staging_spot(s, 0), tool.xyz(s["supply"][0])) > 0.014
    # self-test and plan start their pick there too.
    down = next(st for st in tool.make_plan(s, 4) if getattr(st, "label", "") == "down to cube")
    tip = place.tip(down.waypoints[-1], s["tool_length"])
    assert math.dist(tip[:2], runner[:2]) < 1e-3


def test_without_a_board_the_supply_list_is_the_fallback() -> None:
    s = {"supply": [[0.2, -0.25, TABLE], [0.2, -0.31, TABLE]]}
    assert tool.staging_spot(s, 1) == (0.2, -0.31, TABLE)
    with pytest.raises(SystemExit):
        tool.staging_spot({}, 0)


# the creep starts from rest


def _lab() -> dict:
    return {
        "tool_length": ur3e.GRIPPER_LENGTH,
        "table": [0.0, -0.32, TABLE],
        "cell0": [-0.06, -0.26, TABLE + 0.003],
        "cell2": [0.06, -0.26, TABLE + 0.003],
        "cell6": [-0.06, -0.38, TABLE + 0.003],
        "grasp_m": 0.008,
        "release_m": -0.003,
    }


def _bound_s(prog: str, start: place.Joints) -> float:
    """An upper bound on how long a program runs: every segment from rest to
    rest at its own a and v (leading joint), never shorter than the real one."""
    total, prev = 0.0, start
    for m in re.finditer(r"movej\(\[([^\]]+)\], a=([0-9.]+), v=([0-9.]+)", prog):
        q = [math.degrees(float(x)) for x in m.group(1).split(",")]
        d = math.radians(max(abs(a - b) for a, b in zip(q, prev, strict=True)))
        a, v = float(m.group(2)), float(m.group(3))
        total += d / v + v / a if d >= v * v / a else 2 * math.sqrt(d / a)
        prev = tuple(q)
    return total


@pytest.mark.parametrize("cell", range(9))
@pytest.mark.parametrize("carry", [False, True])
def test_the_creep_onto_every_cell_starts_from_an_exact_stop(cell: int, carry: bool) -> None:
    s = _lab()
    env = tool.envelope(s)
    c = tool.cells(s)
    if carry:
        steps = place.carry_to(
            ur3e.HOME_DEG, c[cell], env, tool.heights(s), square_to=tool.board_yaw(c)
        )
    else:
        steps = tool.make_plan(s, cell)
    start = ur3e.HOME_DEG
    for st in steps:
        if not isinstance(st, place.Move):
            continue
        prog = tool.urscript(st, start, env)
        if st.label == "down to cell":
            moves = us.parse(prog)[0].moves
            first = next(i for i, m in enumerate(moves) if m.v == pytest.approx(tool.CREEP[1]))
            assert first >= 1 and len(moves) - first == min(st.creep, len(moves))
            assert moves[first - 1].r == 0.0  # the creep begins at rest
            assert moves[-1].r == 0.0  # the release
            fast = [m.r for m in moves[: first - 1]]
            assert fast and all(r > 0 for r in fast[1:])  # the rest still blends
            for scale in (1.0, 0.5):  # 0.5: a slowed move
                prog_s = tool.urscript(st, start, env, scale)
                assert tool.move_limit(st, start, scale) >= _bound_s(prog_s, start)
        start = st.waypoints[-1]


def test_only_the_creep_start_loses_its_blend() -> None:
    env = place.Envelope(floor_z=TABLE)
    a = place.solve((0.0, -0.32, 0.10), place.SEED, env)
    wps = place.line((0.0, -0.32, 0.10), (0.0, -0.32, 0.06), a, env)
    n = len(wps)

    def radii(creep: int) -> list[float]:
        prog = tool.urscript(place.Move("x", wps, slow=True, creep=creep), a, env)
        return [float(r) for r in re.findall(r"r=([0-9.]+)\)", prog)]

    assert radii(0) == [tool.BLEND] * (n - 1) + [0.0]
    assert radii(2) == [tool.BLEND] * (n - 3) + [0.0, tool.BLEND, 0.0]
    assert radii(n) == radii(0)  # all creep: it starts at rest anyway


# per-target heights (cell_z etc.)


def test_without_cell_z_and_staging_z_the_targets_are_as_before() -> None:
    s = _lab()
    flat = place.board_cells(tool.xyz(s["cell0"]), tool.xyz(s["cell2"]), tool.xyz(s["cell6"]))
    assert tool.cells(s) == flat
    sq1 = tool.staging_spot(s, 0)
    assert sq1[2] == TABLE
    s2 = {**s, "cell_z": [None] * 9, "staging_z": [None]}
    assert tool.cells(s2) == flat and tool.staging_spot(s2, 0) == sq1
    assert tool.make_plan(s2, 4) == tool.make_plan(s, 4)


def test_cell_z_and_staging_z_change_only_their_own_target() -> None:
    s = _lab()
    old_cells, old_sq = tool.cells(s), [tool.staging_spot(s, i) for i in range(6)]
    zs: list[float | None] = [None] * 9
    zs[7] = TABLE + 0.004
    s.update(cell_z=zs, staging_z=[None, TABLE - 0.001])
    for i, (o, n) in enumerate(zip(old_cells, tool.cells(s), strict=True)):
        assert n[:2] == o[:2] and n[2] == (TABLE + 0.004 if i == 7 else o[2])
    for i, o in enumerate(old_sq):
        n = tool.staging_spot(s, i)
        assert n[:2] == o[:2] and n[2] == (TABLE - 0.001 if i == 1 else o[2])
    # The plan grasps on square 1 at the table and releases on cell 7 from its own z.
    h = tool.heights(s)
    by = {st.label: st for st in tool.make_plan(s, 7) if isinstance(st, place.Move)}
    grasp = place.tip(by["down to cube"].waypoints[-1], s["tool_length"])
    release = place.tip(by["down to cell"].waypoints[-1], s["tool_length"])
    assert grasp[2] == pytest.approx(TABLE + h.grasp, abs=0.0005)
    assert release[2] == pytest.approx(place.release_z(TABLE + 0.004, h), abs=0.0005)


def test_a_bad_per_target_height_refuses_to_plan() -> None:
    s = {**_lab(), "cell_z": [TABLE + 0.003] * 8}
    with pytest.raises(SystemExit, match="cell_z: needs 9 entries"):
        tool.make_plan(s, 4)
    s = {**_lab(), "staging_z": [TABLE + 0.0075]}
    with pytest.raises(SystemExit, match="staging_z"):
        tool.make_plan(s, 4)


def test_the_runner_takes_the_same_heights_as_place_py() -> None:
    from game import arm as arm_bridge

    from core import board_frame

    s = _lab()
    arm = arm_bridge.UrArm(s, log=lambda _: None)
    t = board_frame.from_touchoffs(s["cell0"], s["cell2"], s["cell6"])
    assert [arm.cell_xyz(i) for i in range(9)] == board_frame.cells(t)  # as before
    zs: list[float | None] = [None] * 9
    zs[2] = TABLE + 0.0045
    s.update(cell_z=zs, staging_z=[TABLE + 0.001])
    arm = arm_bridge.UrArm(s, log=lambda _: None)
    for i in range(9):
        assert arm.cell_xyz(i)[:2] == board_frame.cells(t)[i][:2]
        assert arm.cell_xyz(i)[2] == tool.cells(s)[i][2]
    assert arm.cell_xyz(2)[2] == TABLE + 0.0045
    assert arm.staging_spot() == tool.staging_spot(s, 0)
    assert arm.staging_spot()[2] == TABLE + 0.001
    with pytest.raises(SystemExit, match="cell_z"):
        arm_bridge.UrArm({**s, "cell_z": [TABLE] * 3}, log=lambda _: None)
    with pytest.raises(SystemExit, match="staging_z"):
        arm_bridge.UrArm({**s, "staging_z": [TABLE + 0.01]}, log=lambda _: None)


def test_probe_names_for_one_target_height() -> None:
    assert tool.surface_target("cell_z0") == ("cell_z", 0)
    assert tool.surface_target("cell_z8") == ("cell_z", 8)
    assert tool.surface_target("staging_z1") == ("staging_z", 0)
    assert tool.surface_target("staging_z6") == ("staging_z", 5)
    for name in ("cell0", "cell2", "cell6", "table", "board", "supply"):
        assert tool.surface_target(name) is None  # unchanged meaning
    for bad in ("cell_z9", "cell_z", "staging_z0", "staging_z7", "cell_zx"):
        with pytest.raises(SystemExit, match="probe name"):
            tool.surface_target(bad)


def test_with_surface_stores_the_right_index_and_checks_it() -> None:
    s = _lab()
    c3 = tool.cells(s)[3]
    new = tool.with_surface(s, "cell_z3", (c3[0] + 0.002, c3[1], TABLE + 0.004))
    assert new["cell_z"] == [None] * 3 + [TABLE + 0.004] + [None] * 5
    assert "cell_z" not in s  # the input is untouched
    new2 = tool.with_surface(new, "cell_z0", (*tool.cells(s)[0][:2], TABLE + 0.002))
    assert new2["cell_z"][0] == TABLE + 0.002 and new2["cell_z"][3] == TABLE + 0.004
    sq3 = tool.staging_spot(s, 2)
    st = tool.with_surface(s, "staging_z3", (*sq3[:2], TABLE + 0.001))
    assert st["staging_z"] == [None, None, TABLE + 0.001]
    st = tool.with_surface(st, "staging_z1", (*tool.staging_spot(s, 0)[:2], TABLE))
    assert st["staging_z"] == [TABLE, None, TABLE + 0.001]
    with pytest.raises(SystemExit, match="from cell 3"):
        tool.with_surface(s, "cell_z3", (*tool.cells(s)[4][:2], TABLE))
    with pytest.raises(SystemExit, match="limit 5 mm"):
        tool.with_surface(s, "cell_z3", (*c3[:2], TABLE + 0.010))
    with pytest.raises(SystemExit, match="needs the board"):
        tool.with_surface({"table": [0.0, -0.32, TABLE]}, "cell_z3", c3)


def _probe_ns(name: str) -> argparse.Namespace:
    return argparse.Namespace(
        name=name, lowest=-0.03, retreat=0.03, execute=True, estop_confirmed=True
    )


def test_probe_cell_z_stores_only_that_height_with_a_backup(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    before = tool.STATE.read_text()
    c5 = tool.cells(tool.load())[5]
    fake.q = vertical_at(c5[0], c5[1], c5[2] + 0.001)
    fake.probe_steps = 5
    assert tool.cmd_probe(_probe_ns("cell_z5")) == 0
    s = tool.load()
    assert [i for i, z in enumerate(s["cell_z"]) if z is not None] == [5]
    assert abs(s["cell_z"][5] - (c5[2] + 0.001)) < 0.002
    assert s["cell0"] == json.loads(before)["cell0"]  # the board fit is untouched
    baks = list(tool.STATE.parent.glob("lab.json.bak-*"))
    assert len(baks) == 1 and baks[0].read_text() == before
    out = capsys.readouterr().out
    assert "stored as cell_z[5]" in out and "backup" in out
    assert "movej" in fake.programs[-1]  # and it backed up 3 cm


def test_a_probe_far_from_the_mean_is_not_stored_but_still_retreats(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    before = tool.STATE.read_text()
    sq = tool.staging_spot(tool.load(), 0)
    fake.q = vertical_at(sq[0], sq[1], TABLE + 0.012)  # a cube under the tip
    fake.probe_steps = 5
    assert tool.cmd_probe(_probe_ns("staging_z1")) == 1
    assert tool.STATE.read_text() == before
    assert list(tool.STATE.parent.glob("lab.json.bak-*")) == []
    assert "NOT stored" in capsys.readouterr().out
    assert "movej" in fake.programs[-1]


def test_a_probe_away_from_its_target_does_not_move(fake: FakeController) -> None:
    c4 = tool.cells(tool.load())[4]
    fake.q = vertical_at(c4[0], c4[1], c4[2] + 0.01)
    with pytest.raises(SystemExit, match="from cell 0"):
        tool.cmd_probe(_probe_ns("cell_z0"))
    with pytest.raises(SystemExit, match="probe name"):
        tool.cmd_probe(_probe_ns("cell_z9"))
    assert fake.programs == []


def test_show_prints_each_cell_height_and_press_in(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    tool.cmd_show(argparse.Namespace())
    rows = [ln for ln in capsys.readouterr().out.splitlines() if ln.startswith("  on cell")]
    assert len(rows) == 9 and all("(mean)" in r and "press-in -1.0 mm" in r for r in rows)
    s = tool.load()
    zs: list[float | None] = [None] * 9
    zs[8] = s["cell0"][2] + 0.0015
    s.update(cell_z=zs, staging_z=[TABLE - 0.001])
    tool.save(s)
    sq, table, table_rows = tool.press_in_table(s)
    h = tool.heights(s)
    assert (sq, table) == (TABLE - 0.001, TABLE)
    # This plan: nominal everywhere. Ignoring the probes: cell 8 is 1.5 mm higher
    # and square 1 1 mm lower than planned, so 2.5 mm more than nominal.
    nominal = -(h.release + place.RELEASE_CLEAR)
    assert all(r[1] == pytest.approx(nominal) for r in table_rows)
    assert table_rows[8][2] == pytest.approx(nominal + 0.0025)
    assert table_rows[0][2] == pytest.approx(nominal + 0.001)
    tool.cmd_show(argparse.Namespace())
    out = capsys.readouterr().out
    assert "Square 1 at z -17.0 mm (staging_z)" in out
    row8 = next(ln for ln in out.splitlines() if ln.startswith("  on cell 8"))
    assert "(cell_z)" in row8 and "flat board and table: +1.5 mm" in row8  # nominal -1.0 + 2.5


def test_shift_moves_cell_z_with_the_cells_and_reset_clears_it(fake: FakeController) -> None:
    s = {**_lab(), "cell_z": [None] * 8 + [TABLE + 0.004], "staging_z": [TABLE]}
    new = tool.shifted(s, 0.0, 0.0, dz_mm=1.0)
    assert new["cell_z"] == [None] * 8 + [pytest.approx(TABLE + 0.005)]
    assert new["staging_z"] == [TABLE]
    tool.save(s)
    tool.cmd_reset_heights(argparse.Namespace())
    assert "cell_z" not in tool.load() and "staging_z" not in tool.load()


def test_place_from_a_staging_square_uses_the_narrow_opening(
    fake: FakeController, capsys: pytest.CaptureFixture[str]
) -> None:
    s = tool.load()
    assert tool.has_board(s)
    s["staging_z"] = [s["table"][2]] * 3
    tool.save(s)
    with pytest.raises(SystemExit, match="Square 4 has no probed height"):
        tool.make_plan(tool.load(), 4, 4)
    assert tool.square_spot(tool.load(), 3) == pytest.approx(tool.staging_spot(tool.load(), 2))
    assert tool.cmd_place(args(cell=4, square=3)) == 0
    out = capsys.readouterr().out
    assert "pick from Square 3, opening to POS 152" in out and "open: POS 152" in out
    assert len(tool.check_steps(tool.load(), "s3")) == 4  # check s3 plans too


# clear: Roberto's cube from a cell to a square


def _lab_squares() -> dict:
    """_lab() with every staging square probed (a clear refuses an unprobed one)."""
    return {**_lab(), "staging_z": [TABLE - 0.001] * 6}


# The lab board as measured on 2026-11-25 (lab.json, rounded): turned ~0.5 deg,
# cells 2 mm under the table touch-off, every cell and square probed.
LAB_1125 = {
    "tool_length": 0.25,
    "table": [-0.0115, -0.3394, -0.0149],
    "cell0": [-0.1242, -0.2717, -0.0149],
    "cell2": [-0.0043, -0.2706, -0.0149],
    "cell6": [-0.1231, -0.3917, -0.0149],
    "cell_z": [-0.0169, -0.0169, -0.0169, -0.0169, -0.0170, -0.0167, -0.0168, -0.0168, -0.0160],
    "staging_z": [-0.0172, -0.0173, -0.0172, -0.0173, -0.0169, -0.0168],
    "grasp_m": 0.008,
    "release_m": -0.003,
}


def _programs(steps: list[place.Step], env: place.Envelope) -> list[tuple[place.Move, str]]:
    """Each move of a plan with its checked program, from home on."""
    out, start = [], ur3e.HOME_DEG
    for st in steps:
        if isinstance(st, place.Move):
            out.append((st, tool.urscript(st, start, env)))
            start = st.waypoints[-1]
    return out


def test_clear_plans_every_cell_to_every_square_and_every_program_passes() -> None:
    """All 9 cells x Squares 1-5 (Roberto's five cubes) on the lab board; Square
    6 in the tests below. tool.urscript emits through core/urscript.emit, which
    checks the program text and raises on any fault."""
    s = LAB_1125
    env = tool.envelope(s)
    for cell in range(9):
        for square in range(1, 6):
            steps = tool.clear_plan(s, cell, square)
            kinds = [(type(st).__name__, getattr(st, "close", None)) for st in steps]
            assert kinds == [
                ("Grip", False), ("Move", None), ("Grip", True),
                ("Move", None), ("Grip", False), ("Move", None),
            ]  # fmt: skip
            progs = _programs(steps, env)
            assert [m.label for m, _ in progs] == ["down to cube", "down to square", "home"]
            assert all(m.creep >= 1 for m, _ in progs[:2]) and progs[2][0].creep == 0
            for m, prog in progs:
                assert _stops_ok(m, prog), (cell, square, m.label)
            assert progs[-1][0].waypoints[-1] == ur3e.HOME_DEG


def test_clear_opens_to_release_pos_on_the_board_never_full() -> None:
    steps = tool.clear_plan(_lab_squares(), 4, 1)
    opens = [st for st in steps if isinstance(st, place.Grip) and not st.close]
    assert [tool.open_pos(g.label) for g in opens] == [tool.RELEASE_POS, tool.RELEASE_POS]
    assert opens[0].label != "open"  # never the staging pick's full open (PICK_OPEN_POS)


def _creep_start(m: place.Move, prog: str) -> int:
    moves = us.parse(prog)[0].moves
    first = len(moves) - min(m.creep, len(moves))
    assert all(x.v == pytest.approx(tool.CREEP[1], abs=1e-4) for x in moves[first:])
    assert all(x.v == pytest.approx(tool.SPEED[True][1], abs=1e-4) for x in moves[:first])
    return first


@pytest.mark.parametrize(("cell", "square"), [(0, 1), (4, 3), (8, 6)])
def test_clear_creeps_from_rest_onto_the_cube_and_onto_the_square(
    cell: int, square: int
) -> None:
    s = _lab_squares()
    env = tool.envelope(s)
    progs = _programs(tool.clear_plan(s, cell, square), env)
    start = ur3e.HOME_DEG
    for m, prog in progs:  # core/urscript.py's own check, from each planned start
        assert us.check(prog, start, us.for_envelope(env)) == []
        assert _stops_ok(m, prog)
        start = m.waypoints[-1]
    by = {m.label: (m, prog) for m, prog in progs}
    assert set(by) == {"down to cube", "down to square", "home"}
    for label in ("down to cube", "down to square"):
        m, prog = by[label]
        assert m.creep >= 1
        moves = us.parse(prog)[0].moves
        first = _creep_start(m, prog)
        assert first >= 1 and moves[first - 1].r == 0.0  # the creep begins at rest
        # The creep covers at least the last CREEP_M down onto the cube / the square.
        z0 = place.tip(moves[first - 1].q, s["tool_length"])[2]
        z1 = place.tip(moves[-1].q, s["tool_length"])[2]
        assert z0 - z1 >= place.CREEP_M - 1e-6
    assert by["home"][0].creep == 0


def _stops_ok(m: place.Move, prog: str) -> bool:
    """Exact stops (r = 0) only at the move's end and where its creep begins."""
    moves = us.parse(prog)[0].moves
    want = {len(moves) - 1}
    if m.creep:
        want.add(len(moves) - min(m.creep, len(moves)) - 1)
    return {i for i, x in enumerate(moves) if x.r == 0.0} == want


@pytest.mark.parametrize("release_m", [-0.003, 0.0, 0.004])
def test_clear_release_on_the_square_is_never_pressed_in(release_m: float) -> None:
    s = {**LAB_1125, "release_m": release_m}
    h = tool.heights(s)
    for cell, square in ((4, 1), (8, 5)):
        by = {
            st.label: st for st in tool.clear_plan(s, cell, square) if isinstance(st, place.Move)
        }
        grasp = place.tip(by["down to cube"].waypoints[-1], s["tool_length"])
        release = place.tip(by["down to square"].waypoints[-1], s["tool_length"])
        cz, sz = tool.cells(s)[cell][2], s["staging_z"][square - 1]
        assert grasp[2] == pytest.approx(cz + h.grasp, abs=0.0005)
        want = sz + h.grasp + max(release_m, 0.0) + place.RELEASE_CLEAR
        assert release[2] == pytest.approx(want, abs=0.0005)
        # The cube's bottom (grasp height below the tip) stays above the square.
        assert release[2] - h.grasp >= sz + place.RELEASE_CLEAR - 0.0005
        assert math.dist(release[:2], tool.staging_spot(s, square - 1)[:2]) < 0.0005
        assert math.dist(grasp[:2], tool.cells(s)[cell][:2]) < 0.0005


def test_clear_is_the_pick_and_place_geometry_plus_the_pick_creep() -> None:
    from dataclasses import replace

    s = LAB_1125
    env, h, c = tool.envelope(s), tool.heights(s), tool.cells(s)
    for cell, square in ((0, 1), (4, 3), (8, 6)):
        ours = [st for st in tool.clear_plan(s, cell, square) if isinstance(st, place.Move)]
        core_plan = place.pick_and_place(
            ur3e.HOME_DEG, c[cell], tool.staging_spot(s, square - 1), env,
            replace(h, release=max(h.release, 0.0)), square_to=tool.board_yaw(c),
        )  # fmt: skip
        theirs = [st for st in core_plan if isinstance(st, place.Move)]
        assert [m.waypoints for m in ours] == [m.waypoints for m in theirs]
        assert ours[1].creep == theirs[1].creep and ours[2].creep == 0
        assert theirs[0].creep == 0 and ours[0].creep >= 1  # the new pick creep


def test_clear_refuses_a_bad_cell_or_square_or_an_unprobed_square() -> None:
    with pytest.raises(SystemExit, match="cell must be 0..8"):
        tool.clear_plan(_lab_squares(), 9, 1)
    with pytest.raises(SystemExit, match="1..6"):
        tool.clear_plan(_lab_squares(), 4, 7)
    with pytest.raises(SystemExit, match="1..6"):
        tool.clear_plan(_lab_squares(), 4, 0)
    s = {**_lab(), "staging_z": [TABLE, None, TABLE]}
    with pytest.raises(SystemExit, match="Square 2 has no probed height"):
        tool.clear_plan(s, 4, 2)
    with pytest.raises(SystemExit, match="Square 4 has no probed height"):
        tool.clear_plan(s, 4, 4)


def _grip_spy(monkeypatch: pytest.MonkeyPatch) -> list[tuple[str, int]]:
    calls: list[tuple[str, int]] = []
    real = tool.gripper

    def spy(action: str, open_pos: int = tool.OPEN_POS) -> dict:
        calls.append((action, open_pos))
        return real(action, open_pos)

    monkeypatch.setattr(tool, "gripper", spy)
    return calls


def _probe_squares() -> None:
    s = tool.load()
    s["staging_z"] = [TABLE] * 6
    tool.save(s)


def test_clear_cli_prints_the_plan_and_moves_nothing_without_both_flags(
    fake: FakeController,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _probe_squares()
    grips = _grip_spy(monkeypatch)
    assert tool.cmd_clear(args(cell=4, square=1, execute=False, estop_confirmed=False)) == 0
    out = capsys.readouterr().out
    assert "cell 4 -> Square 1" in out and "dry run" in out
    assert "open on board" in out and f"open to {tool.RELEASE_POS}" in out
    assert "down to cube" in out and "down to square" in out
    for flags in ({"execute": True, "estop_confirmed": False},
                  {"execute": False, "estop_confirmed": True}):  # fmt: skip
        with pytest.raises(SystemExit, match="refusing"):
            tool.cmd_clear(args(cell=4, square=1, **flags))
    assert fake.programs == [] and grips == []


def test_clear_cli_command_line_is_cell_then_square(
    fake: FakeController,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _probe_squares()
    monkeypatch.setattr(sys, "argv", ["place.py", "clear", "7", "2"])
    assert tool.main() == 0
    assert "cell 7 -> Square 2" in capsys.readouterr().out
    assert fake.programs == []


def test_clear_cli_runs_with_both_flags_opening_to_release_pos(
    fake: FakeController,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    _probe_squares()
    grips = _grip_spy(monkeypatch)
    assert tool.cmd_clear(args(cell=4, square=2)) == 0
    assert len(fake.programs) == 3  # three blended programs, like pick and place
    assert grips == [
        ("open", tool.RELEASE_POS), ("close", tool.OPEN_POS), ("open", tool.RELEASE_POS),
    ]  # fmt: skip
    home = max(abs(math.degrees(a) - b) for a, b in zip(fake.q, ur3e.HOME_DEG, strict=True))
    assert home < 0.01
    assert "cleared cell 4 to Square 2" in capsys.readouterr().out


def test_clear_stops_at_the_cube_when_the_grip_holds_nothing(fake: FakeController) -> None:
    _probe_squares()
    fake.on_grip = lambda close: False  # the fingers close on nothing
    with pytest.raises(SystemExit, match=f"closed on nothing.*MIN_HELD_POS {tool.MIN_HELD_POS}"):
        tool.cmd_clear(args(cell=4, square=1))
    assert len(fake.programs) == 1  # down to the cube only; nothing carried


# fewer ssh round trips per placement


def _kind(script: str) -> str:
    """Which NUC script an ssh call carries."""
    if "c.sendall(prog.encode())" in script:
        return "run"
    if "with Gripper" in script:
        return "gripper"
    if "pending" in script:
        return "halt_pending"
    if "safetystatus" in script:
        return "ready" if "packets()" in script else "status"
    return "read_q" if "packets()" in script else "other"


def _ssh_log(monkeypatch: pytest.MonkeyPatch) -> list[str]:
    """Every NUC script sent (through the fake controller), in order."""
    scripts: list[str] = []
    inner = tool._ssh

    def run(script: str, timeout: int = 60) -> str:
        scripts.append(script)
        return inner(script, timeout)

    monkeypatch.setattr(tool, "_ssh", run)
    return scripts


ONE_PLACEMENT = ["ready", "gripper", "run", "gripper", "run", "gripper", "run"]


def test_a_placement_and_a_clear_take_seven_ssh_round_trips(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Was 14 (status, read_q, then per move status, read_q and the run, and
    the three grips). Now: one readiness call, three grips, three moves."""
    sent = _ssh_log(monkeypatch)
    assert tool.cmd_place(args(cell=4)) == 0
    assert [_kind(x) for x in sent] == ONE_PLACEMENT
    _probe_squares()
    sent.clear()
    assert tool.cmd_clear(args(cell=4, square=1)) == 0
    assert [_kind(x) for x in sent] == ONE_PLACEMENT


def test_a_set_halt_flag_blocks_every_grip_on_the_nuc(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path

    sent = _ssh_log(monkeypatch)
    fake.gripper_pos = 77
    Path(tool.HALT_FLAG).write_text("operator\n")
    grips = [("open", tool.PICK_OPEN_POS), ("open", tool.RELEASE_POS),
             ("open", tool.OPEN_POS), ("close", tool.OPEN_POS), ("status", tool.OPEN_POS)]  # fmt: skip
    for action, pos in grips:
        assert tool.gripper(action, pos) == {"halted": True}
    assert [_kind(x) for x in sent] == ["gripper"] * len(grips)  # the check is in the call
    with pytest.raises(tool.Halted):
        tool.cmd_place(args(cell=4))
    _probe_squares()
    with pytest.raises(tool.Halted):
        tool.cmd_clear(args(cell=4, square=1))
    assert fake.gripper_pos == 77 and fake.programs == []  # nothing actuated, nothing moved
    assert tool.clear_halt()
    assert tool.gripper("open", tool.RELEASE_POS)["POS"] == tool.RELEASE_POS
    assert fake.gripper_pos == tool.RELEASE_POS


def test_the_ursim_gripper_also_refuses_while_halted(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    from pathlib import Path

    monkeypatch.setattr(tool, "SIM", True)
    Path(tool.HALT_FLAG).touch()
    assert tool.gripper("close") == {"halted": True}
    tool.clear_halt()
    assert tool.gripper("close")["POS"] == 255


def _run_parts(script: str) -> tuple[str, list[float] | None, float | None]:
    """The URScript a move script sends, and the start (deg) and tolerance
    (rad) it checks the arm against on the NUC before sending it."""
    prog, start, tol = "", None, None
    for node in ast.walk(ast.parse(script)):
        if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Tuple):
            name = getattr(node.targets[0].elts[0], "id", None)
            values = node.value.elts  # type: ignore[attr-defined]
            if name == "prog":
                prog = ast.literal_eval(values[0])
            elif name == "_start":
                start = [math.degrees(v) for v in ast.literal_eval(values[0])]
                tol = ast.literal_eval(values[1])
    return prog, start, tol


def test_every_move_program_starts_from_the_last_arrival_checked_on_the_nuc(
    fake: FakeController, monkeypatch: pytest.MonkeyPatch
) -> None:
    sent = _ssh_log(monkeypatch)
    _probe_squares()
    s = tool.load()
    env = tool.envelope(s)
    for go, steps in (
        (lambda: tool.cmd_place(args(cell=4)), tool.make_plan(s, 4)),
        (lambda: tool.cmd_clear(args(cell=4, square=1)), tool.clear_plan(s, 4, 1)),
    ):
        sent.clear()
        assert go() == 0
        runs = [x for x in sent if _kind(x) == "run"]
        moves = [st for st in steps if isinstance(st, place.Move)]
        assert len(runs) == len(moves) == 3
        prev = ur3e.HOME_DEG
        for script, m in zip(runs, moves, strict=True):
            prog, start, tol = _run_parts(script)
            assert start is not None and tol == pytest.approx(math.radians(0.5))
            # The planned start is the previous move's arrival (settled within 0.3 deg).
            assert max(abs(a - b) for a, b in zip(start, prev, strict=True)) < 0.3
            assert us.check(prog, tuple(start), us.for_envelope(env)) == []
            assert script.index("_start, _tol = ") < script.index("c.sendall(prog.encode())")
            prev = m.waypoints[-1]


def _down_from(env: place.Envelope) -> tuple[place.Joints, place.Move]:
    q = place.solve((0.0, -0.32, 0.12), place.SEED, env)
    return q, place.Move("down", place.line((0.0, -0.32, 0.12), (0.0, -0.32, 0.08), q, env))


@pytest.mark.parametrize(("joint", "off_deg"), [(2, 0.6), (0, -0.7), (5, 3.0)])
def test_a_move_refuses_when_the_arm_is_off_its_planned_start(
    fake: FakeController, joint: int, off_deg: float
) -> None:
    env = place.Envelope(floor_z=TABLE)
    q, down = _down_from(env)
    actual = list(q)
    actual[joint] += off_deg
    fake.q = [math.radians(v) for v in actual]
    with pytest.raises(SystemExit, match="not where the move starts"):
        tool.run_move(down, env, start=q)
    assert not any("movej(" in p for p in fake.programs)  # the program never went out
    assert any("stopj(" in p for p in fake.programs)
    assert fake.q == pytest.approx([math.radians(v) for v in actual], abs=1e-9)


def test_a_move_within_half_a_degree_of_its_start_runs(fake: FakeController) -> None:
    env = place.Envelope(floor_z=TABLE)
    q, down = _down_from(env)
    actual = list(q)
    actual[1] += 0.4
    fake.q = [math.radians(v) for v in actual]
    got = tool.run_move(down, env, start=q)
    assert max(abs(a - b) for a, b in zip(got, down.waypoints[-1], strict=True)) < 0.3
    assert sum("movej(" in p for p in fake.programs) == 1


def test_a_checked_start_move_still_needs_remote_normal_and_no_halt(
    fake: FakeController,
) -> None:
    env = place.Envelope(floor_z=TABLE)
    q, down = _down_from(env)
    fake.q = [math.radians(v) for v in q]
    fake.remote = False
    with pytest.raises(SystemExit, match="Remote"):
        tool.run_move(down, env, start=q)
    fake.remote, fake.safety = True, b"PROTECTIVE_STOP"
    with pytest.raises(SystemExit, match="NORMAL"):
        tool.run_move(down, env, start=q)
    fake.safety = b"NORMAL"
    tool.halt()
    with pytest.raises(tool.Halted):
        tool.run_move(down, env, start=q)
    assert not any("movej(" in p for p in fake.programs)
    tool.clear_halt()


def test_the_new_nuc_scripts_are_valid_python() -> None:
    ast.parse(tool.READY)
    ast.parse(tool.CHECKED_RUN)
    assert tool.CHECKED_RUN.startswith(tool.RT)
    assert tool.RUN.startswith(tool.RT)  # gesture.py's guarded shape is untouched
