"""infra/tools/place.py: the dashboard's two answers are read as soon as both
lines are in (no fixed 0.5 s per check, 2026-12-05), and a missing answer
still refuses."""

from __future__ import annotations

import socket
import threading
import time

import place as tool
from conftest import FakeController


def test_no_fixed_sleep_before_a_move_or_a_readiness_check() -> None:
    for script in (tool.STATUS, tool.READY, tool.START_GUARD, tool.CHECKED_RUN):
        assert "time.sleep(0.5)\nout" not in script and "_st = _d.recv" not in script
    assert "_dash_status()" in tool.CHECKED_RUN


def test_readiness_answers_at_once_and_still_refuses(fake: FakeController) -> None:
    t0 = time.monotonic()
    ok, why = tool.robot_ok()
    fast = time.monotonic() - t0
    assert ok and why == ""
    assert fast < 0.45 + 1.0  # was >= 0.5 s of sleep alone; the rest is starting python
    fake.remote = False
    ok, why = tool.robot_ok()
    assert not ok and "Remote" in why


def _dash(lines: bytes, wait: float):
    srv = socket.create_server(("127.0.0.1", 0))
    port = srv.getsockname()[1]

    def serve() -> None:
        c, _ = srv.accept()
        c.sendall(b"Connected: Universal Robots Dashboard Server\n")
        c.recv(200)
        c.sendall(lines)
        time.sleep(wait + 0.5)
        c.close()

    threading.Thread(target=serve, daemon=True).start()
    ns: dict = {}
    code = tool.DASH.replace('"__ROBOT__", 29999', f'"127.0.0.1", {port}').replace(repr(tool.DASH_WAIT_S), "0.3")
    exec("import socket, time\n" + code, ns)
    t0 = time.monotonic()
    out = ns["_dash_status"]()
    return out, time.monotonic() - t0


def test_both_answers_return_as_soon_as_they_are_in() -> None:
    out, took = _dash(b"Safetystatus: NORMAL\ntrue\n", 0.3)
    assert "NORMAL" in out and "true" in out and took < 0.25


def test_a_missing_remote_answer_reads_as_not_remote_after_the_wait() -> None:
    out, took = _dash(b"Safetystatus: NORMAL\n", 0.3)
    assert "NORMAL" in out and "true" not in out and 0.25 <= took < 1.0  # refused, never let through
