"""A fake UR controller on the ports the lab tools use.

The scripts the tools would run on the NUC run on this machine instead,
against local fakes of the realtime (30003), secondary (30002), dashboard
(29999) and gripper (63352) interfaces. `connect` points infra/tools/place.py
at it.

Like the real controller, a program arriving on 30002 replaces the one
running, so `stopj` stops a move part-way.
"""

from __future__ import annotations

import math
import random
import re
import socket
import struct
import subprocess
import sys
import threading
import time
from collections.abc import Callable

from core import ur3e


class FakeController:
    """Joints jump to the last movej target of each program, after a short delay.

    With `dwell` > 0 every movej target is visited, `substeps` interpolated
    positions each, `dwell` seconds per target.
    """

    def __init__(self, remote: bool = True) -> None:
        self.q = [math.radians(v) for v in ur3e.HOME_DEG]
        self.remote = remote
        self.safety = b"NORMAL"
        self.frozen = False  # True: programs are accepted but the arm never moves
        self.dwell = 0.0  # > 0: visit every movej target, this long each
        self.substeps = 1
        self.probe_steps = 60  # speedl programs creep this many 10 ms steps
        self.noise = 2e-5  # rad, like the real encoders at rest (std, 2026-11-12)
        self.visited = 0
        self.programs: list[str] = []
        self.ports: dict[int, int] = {}
        self.gripper_pos = 0
        self.holding = False
        self.on_grip: Callable[[bool], bool] | None = None  # close? -> holding
        self._gen = 0
        self._lock = threading.Lock()
        for real in (30002, 30003, 29999, 63352):
            srv = socket.create_server(("127.0.0.1", 0))
            self.ports[real] = srv.getsockname()[1]
            threading.Thread(target=self.serve, args=(real, srv), daemon=True).start()

    def serve(self, real: int, srv: socket.socket) -> None:
        while True:
            conn, _ = srv.accept()
            threading.Thread(target=self.handle, args=(real, conn), daemon=True).start()

    def _run_program(self, prog: str) -> None:
        with self._lock:
            self._gen += 1
            gen = self._gen
        targets = re.findall(r"movej\(\[([^\]]+)\]", prog)
        if "stopj(" in prog or self.frozen:
            return
        if "speedl(" in prog:
            # A probe: creep for a while (elbow opens), then stop on contact.
            for _ in range(self.probe_steps):
                if self._gen != gen:
                    return
                self.q = [*self.q[:2], self.q[2] + 2e-4, *self.q[3:]]
                time.sleep(0.01)
            return
        if not targets:
            return
        if not self.dwell:
            time.sleep(0.05)
            if self._gen == gen:
                self.q = [float(v) for v in targets[-1].split(",")]
            return
        for t in targets:
            goal = [float(v) for v in t.split(",")]
            start = list(self.q)
            for k in range(1, self.substeps + 1):
                if self._gen != gen:
                    return
                self.q = [
                    a + (b - a) * k / self.substeps
                    for a, b in zip(start, goal, strict=True)
                ]
                if k == self.substeps:
                    self.visited += 1
                time.sleep(self.dwell / self.substeps)

    def handle(self, real: int, conn: socket.socket) -> None:
        with conn:
            if real == 30003:
                while True:
                    body = bytearray(1100)
                    q = [v + random.gauss(0.0, self.noise) for v in self.q]
                    body[248:296] = struct.pack(">6d", *q)
                    try:
                        conn.sendall(struct.pack(">i", len(body) + 4) + bytes(body))
                    except OSError:
                        return
                    time.sleep(0.002)
            elif real == 30002:
                prog = conn.recv(1 << 20).decode()
                self.programs.append(prog)
                self._run_program(prog)
            elif real == 29999:
                conn.sendall(b"Connected: Universal Robots Dashboard Server\n")
                conn.recv(200)
                conn.sendall(
                    b"Safetystatus: "
                    + self.safety
                    + b"\n"
                    + (b"true\n" if self.remote else b"false\n")
                )
            else:
                self._gripper(conn)

    def _gripper(self, conn: socket.socket) -> None:
        buf = b""
        vars_ = {"STA": 3, "POS": self.gripper_pos, "PRE": self.gripper_pos, "OBJ": 3}
        while True:
            data = conn.recv(1024)
            if not data:
                return
            buf += data
            while b"\n" in buf:
                line, buf = buf.split(b"\n", 1)
                p = line.decode().split()
                if p[0] == "GET":
                    conn.sendall(f"{p[1]} {vars_.get(p[1], 0)}".encode())
                    continue
                vars_[p[1]] = int(p[2])
                if p[1] == "GTO":
                    close = vars_.get("POS", 0) > 200
                    if self.on_grip is not None:
                        self.holding = self.on_grip(close)
                        vars_["OBJ"] = 2 if close and self.holding else 3
                    else:
                        vars_["OBJ"] = 2 if close else 3
                    vars_["PRE"] = vars_.get("POS", 0)
                    self.gripper_pos = vars_["PRE"]
                conn.sendall(b"ack")


def local_runner(ctl: FakeController, robot: str) -> Callable[..., str]:
    """A stand-in for place._ssh: run the NUC script here, against `ctl`."""

    def run(script: str, timeout: int = 60) -> str:
        for real, port in ctl.ports.items():
            script = script.replace(f'"{robot}", {real}', f'"127.0.0.1", {port}')
            script = script.replace(f"('{robot}',{real})", f"('127.0.0.1',{port})")
        script = script.replace("PORT = 63352", f"PORT = {ctl.ports[63352]}").replace(
            f'Gripper("{robot}")', f'Gripper("127.0.0.1", {ctl.ports[63352]})'
        )
        r = subprocess.run(
            [sys.executable, "-c", script],
            capture_output=True,
            text=True,
            timeout=timeout,
            check=False,
        )
        return r.stdout + r.stderr

    return run
