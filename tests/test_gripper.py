"""The Robotiq client against a fake URCap socket that speaks the same protocol."""

import socket
import threading

from hri_tictactoe.gripper import OBJ_AT_TARGET, OBJ_CLOSE_STOPPED, Gripper


class FakeUrcap:
    """One connection at a time. Fingers stop on an object below `object_at`."""

    def __init__(self, object_at: int | None = None) -> None:
        self.srv = socket.create_server(("127.0.0.1", 0))
        self.port = self.srv.getsockname()[1]
        self.vars = {
            "STA": 3,
            "POS": 0,
            "PRE": 0,
            "OBJ": 3,
            "ACT": 1,
            "GTO": 0,
            "SPE": 0,
            "FOR": 0,
        }
        self.object_at = object_at
        self.positions: list[int] = []
        threading.Thread(target=self.serve, daemon=True).start()

    def serve(self) -> None:
        while True:
            conn, _ = self.srv.accept()
            with conn:
                buf = b""
                while True:
                    data = conn.recv(1024)
                    if not data:
                        break
                    buf += data
                    while b"\n" in buf:
                        line, buf = buf.split(b"\n", 1)
                        conn.sendall(self.handle(line.decode().split()).encode())

    def handle(self, parts: list[str]) -> str:
        if parts[0] == "GET":
            return f"{parts[1]} {self.vars[parts[1]]}"
        self.vars[parts[1]] = int(parts[2])
        if parts[1] == "GTO":
            target = self.vars["POS"]
            self.positions.append(target)
            if self.object_at is not None and target > self.object_at:
                self.vars["PRE"], self.vars["OBJ"] = target, OBJ_CLOSE_STOPPED
            else:
                self.vars["PRE"], self.vars["OBJ"] = target, OBJ_AT_TARGET
        return "ack"


def test_leaving_the_with_block_does_not_move_the_fingers() -> None:
    fake = FakeUrcap()
    with Gripper("127.0.0.1", fake.port) as g:
        g.move(90)
    assert fake.positions == [90]


def test_disconnect_does_not_move_the_fingers() -> None:
    fake = FakeUrcap()
    g = Gripper("127.0.0.1", fake.port)
    g.connect()
    g.open()
    g.disconnect()
    assert fake.positions == [0]


def test_grasp_reports_an_object_only_when_the_fingers_stop_early() -> None:
    with Gripper("127.0.0.1", FakeUrcap(object_at=150).port) as g:
        assert g.grasp() is True
    with Gripper("127.0.0.1", FakeUrcap().port) as g:
        assert g.grasp() is False
        assert g.close_fingers() == OBJ_AT_TARGET


class LaggingUrcap(FakeUrcap):
    """Like the real one: PRE and OBJ change a few polls after GTO, not at once."""

    def __init__(self) -> None:
        super().__init__()
        self.lag = 0
        self.vars["OBJ"] = 3

    def handle(self, parts: list[str]) -> str:
        if parts[0] == "SET" and parts[1] == "GTO":
            self.positions.append(self.vars["POS"])
            self.lag = 5
            return "ack"
        if parts[0] == "SET":
            self.vars[parts[1]] = int(parts[2])
            return "ack"
        if self.lag:
            self.lag -= 1
            if self.lag == 0:
                self.vars["PRE"] = self.vars["POS"]
                self.vars["OBJ"] = 0
                self.moving = 3
            return f"{parts[1]} {self.vars[parts[1]]}"
        if getattr(self, "moving", 0):
            self.moving -= 1
            if self.moving == 0:
                self.vars["OBJ"] = OBJ_AT_TARGET
        return f"{parts[1]} {self.vars[parts[1]]}"


def test_a_move_waits_for_the_gripper_to_take_the_request() -> None:
    fake = LaggingUrcap()
    with Gripper("127.0.0.1", fake.port) as g:
        assert g.move(90) == OBJ_AT_TARGET
        assert g.get("PRE") == 90
