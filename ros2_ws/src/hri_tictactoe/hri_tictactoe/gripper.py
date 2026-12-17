"""Robotiq 2F gripper over the UR controller's URCap socket (TCP 63352).

Plain text protocol, one command per line:
    SET <VAR> <value>     -> "ack"
    GET <VAR>             -> "<VAR> <value>"

Variables that matter:
    ACT  activate (1) / reset (0)      GTO  go-to requested position
    POS  requested position 0..255     PRE  echo of requested position
    SPE  speed 0..255                  FOR  force 0..255
    STA  status: 0 reset, 1 activating, 3 active
    OBJ  0 moving, 1 stopped-opening, 2 stopped-closing (OBJECT DETECTED), 3 at target

`OBJ == 1 or 2` means the fingers stopped early because something is between
them — that is how you tell "token grasped" from "closed on nothing".

No ROS dependency on purpose: this is testable from a plain shell and reusable.
Note the gripper sits on the ROBOT's IP, not the ROS host.
"""

from __future__ import annotations

import socket
import time
from collections.abc import Callable

PORT = 63352

# Status / object-detection codes
STA_RESET, STA_ACTIVATING, STA_ACTIVE = 0, 1, 3
OBJ_MOVING, OBJ_OPEN_STOPPED, OBJ_CLOSE_STOPPED, OBJ_AT_TARGET = 0, 1, 2, 3


class GripperError(RuntimeError):
    pass


class Gripper:
    def __init__(self, host: str, port: int = PORT, timeout: float = 3.0):
        self.host, self.port, self.timeout = host, port, timeout
        self.sock: socket.socket | None = None
        self.guard: Callable[[], None] | None = None  # raises to refuse a command

    # -- connection ------------------------------------------------------
    def connect(self) -> None:
        self.sock = socket.create_connection((self.host, self.port), self.timeout)
        self.sock.settimeout(self.timeout)

    def disconnect(self) -> None:
        if self.sock:
            try:
                self.sock.close()
            finally:
                self.sock = None

    def __enter__(self) -> Gripper:
        self.connect()
        return self

    def __exit__(self, *exc) -> None:
        self.disconnect()

    # -- raw protocol ----------------------------------------------------
    def _cmd(self, line: str) -> str:
        if self.sock is None:
            raise GripperError("not connected")
        self.sock.sendall((line + "\n").encode())
        return self.sock.recv(1024).decode().strip()

    def get(self, var: str) -> int:
        reply = self._cmd(f"GET {var}")
        parts = reply.split()
        if len(parts) != 2:
            raise GripperError(f"unexpected reply to GET {var}: {reply!r}")
        return int(parts[1])

    def set(self, var: str, value: int) -> None:
        if self.guard and var in ("ACT", "POS", "GTO"):
            self.guard()
        reply = self._cmd(f"SET {var} {int(value)}")
        if reply.lower() != "ack":
            raise GripperError(f"SET {var} {value} -> {reply!r}")

    # -- lifecycle -------------------------------------------------------
    def is_active(self) -> bool:
        return self.get("STA") == STA_ACTIVE

    def activate(self, timeout: float = 15.0) -> None:
        """Activate, if not already. The fingers perform a full open/close
        calibration stroke — keep hands and tokens clear."""
        if self.is_active():
            return
        self.set("ACT", 0)
        time.sleep(0.2)
        self.set("ACT", 1)
        self.set("GTO", 1)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if self.guard:
                self.guard()
            if self.get("STA") == STA_ACTIVE:
                return
            time.sleep(0.2)
        raise GripperError(f"gripper did not activate within {timeout}s")

    # -- motion ----------------------------------------------------------
    def move(self, position: int, speed: int = 120, force: int = 60,
             wait: bool = True, timeout: float = 5.0) -> int:
        """position 0 = fully open, 255 = fully closed. Returns final OBJ code."""
        position = max(0, min(255, int(position)))
        self.set("SPE", max(0, min(255, speed)))
        self.set("FOR", max(0, min(255, force)))
        self.set("POS", position)
        self.set("GTO", 1)
        if not wait:
            return OBJ_MOVING
        # OBJ still describes the previous motion until the gripper has taken
        # the new request; PRE echoes it once it has. Seen on the arm 2026-11-12:
        # without this, an open reported "at target" while still closed.
        deadline = time.time() + timeout
        while self.get("PRE") != position:
            if time.time() > deadline:
                raise GripperError(f"gripper did not take position {position}")
            time.sleep(0.02)
        return self.wait_until_stopped(timeout)

    def wait_until_stopped(self, timeout: float = 5.0) -> int:
        deadline = time.time() + timeout
        time.sleep(0.05)
        while time.time() < deadline:
            obj = self.get("OBJ")
            if obj != OBJ_MOVING:
                return obj
            time.sleep(0.05)
        raise GripperError(f"gripper still moving after {timeout}s")

    def open(self, speed: int = 120, force: int = 60, **kw) -> int:
        return self.move(0, speed, force, **kw)

    def close_fingers(self, speed: int = 120, force: int = 60, **kw) -> int:
        # Not close(): that name once shadowed the socket close, and leaving a
        # `with` block shut the fingers on whatever they had just released.
        return self.move(255, speed, force, **kw)

    # -- convenience -----------------------------------------------------
    def grasp(self, position: int = 255, speed: int = 120, force: int = 60,
              timeout: float = 5.0) -> bool:
        """Close and report whether something was actually caught.

        True  -> fingers stopped early on an object (token in hand)
        False -> fingers reached the target with nothing between them
        """
        return self.move(position, speed, force, wait=True,
                         timeout=timeout) in (OBJ_OPEN_STOPPED, OBJ_CLOSE_STOPPED)

    def holding(self) -> bool:
        return self.get("OBJ") in (OBJ_OPEN_STOPPED, OBJ_CLOSE_STOPPED)

    def status(self) -> dict:
        return {
            "STA": self.get("STA"),
            "POS": self.get("POS"),
            "PRE": self.get("PRE"),
            "OBJ": self.get("OBJ"),
            "active": self.is_active(),
            "holding": self.holding(),
        }


def main() -> None:
    """CLI probe:  python3 -m hri_tictactoe.gripper <robot_ip> [activate|open|close]"""
    import sys

    host = sys.argv[1] if len(sys.argv) > 1 else "192.168.2.100"
    action = sys.argv[2] if len(sys.argv) > 2 else "status"
    with Gripper(host) as g:
        if action == "activate":
            g.activate()
        elif action == "open":
            g.open()
        elif action == "close":
            print("grasped:", g.grasp())
        print(g.status())


if __name__ == "__main__":
    main()
