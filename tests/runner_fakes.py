"""Fakes and helpers shared by the roberto_runner test files (split by area, 2026-12-05)."""

from __future__ import annotations

import random
import sys
from pathlib import Path
from typing import Any

import pytest
from game import actions, phrases, roberto_game, voices
from game import arm as arm_bridge
from game import runner as web_runner

from core import game as G  # noqa: N812
from core import place as plan

TABLE = -0.016


class Drive:
    """Plays a RobertoGame like the Runner would, with every arm job
    succeeding at once and a perfect camera."""

    def __init__(self, game: roberto_game.RobertoGame, staged: bool = True) -> None:
        self.g = game
        self.world = G.empty_board()
        self.staged = staged
        self.now = 0.0
        self.said: list[str] = []
        self.gestures: list[str] = []
        self.places: list[int] = []
        self.arm_ok = True

    def handle(self, acts: list) -> None:
        todo = list(acts)
        while todo:
            a = todo.pop(0)
            if isinstance(a, actions.Say):
                self.said.append(a.text)
            elif isinstance(a, actions.Gesture):
                self.gestures.append(a.name)
                todo += self.g.on_arm_done(actions.ArmResult("gesture", True), self.now)
            elif isinstance(a, actions.Place):
                self.places.append(a.cell)
                if self.arm_ok:
                    self.world[a.cell] = "O"
                r = actions.ArmResult("place", self.arm_ok, "" if self.arm_ok else "halted", a.cell)
                todo += self.g.on_arm_done(r, self.now)
            elif isinstance(a, actions.Retreat):
                todo += self.g.on_arm_done(actions.ArmResult("retreat", True), self.now)
            elif isinstance(a, actions.Chat) and a.purpose == "react":
                # As the Runner: every reaction is answered (no model here: the
                # canned line), so a move quip never holds the placement.
                todo += self.g.on_react_reply("", a, self.now)

    def see(self, stable: bool = True, dt: float = 0.2) -> None:
        self.now += dt
        self.handle(self.g.on_vision(list(self.world), self.staged, stable, self.now))
        self.handle(self.g.tick(self.now))

    def cmd(self, **c) -> None:
        self.handle(self.g.on_command(c, self.now))

    def start(self) -> None:
        self.handle(self.g.new_game(self.now))
        self.see()
        self.see()

    def human(self, cell: int) -> None:
        self.world[cell] = "X"
        self.see()
        self.see()


def play_out(d: Drive, chooser) -> str | None:
    d.start()
    for _ in range(9):
        if d.g.phase == "over":
            break
        assert d.g.phase == "human", d.g.state()
        d.human(chooser(d.g.board))
    return d.g.winner


def first_legal(board: list[str]) -> int:
    return G.legal_moves(board)[0]


# cheating


def _after_one_round(**game) -> Drive:
    d = Drive(roberto_game.RobertoGame(rng=random.Random(0), **game))
    d.start()
    d.human(0)
    assert d.g.board.count("O") == 1
    return d


def _gone(d: Drive) -> None:
    """A missing piece must stay missing MISSING_HOLD_S before Roberto speaks."""
    d.see(dt=phrases.MISSING_HOLD_S)


# the runner


class FakeHub:
    def __init__(self, cmds: list[dict]) -> None:
        self.cmds = list(cmds)
        self.states: list[dict] = []
        self.lines: list[tuple] = []
        self.frames: list[bytes] = []

    def publish_state(self, **f) -> None:
        self.states.append(f)

    def say(self, text: str, emotion: str | None = None, who: str = "roberto") -> None:
        self.lines.append((who, text, emotion))

    def publish_frame(self, jpeg: bytes) -> None:
        self.frames.append(jpeg)

    def next_command(self, timeout: float = 0.0) -> dict | None:
        return self.cmds.pop(0) if self.cmds else None


def _runner(cmds: list[dict], **game) -> tuple[web_runner.Runner, FakeHub]:
    hub = FakeHub(cmds)
    t = [0.0]

    def clock() -> float:
        t[0] += 0.5
        return t[0]

    run = web_runner.Runner(
        roberto_game.RobertoGame(**game), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        world=web_runner.SimWorld(), clock=clock, log=lambda s: None,
    )  # fmt: skip
    return run, hub


def _steps(run: web_runner.Runner, n: int) -> None:
    for _ in range(n):
        if run.worker is not None:
            run.worker.join(2.0)
        run.step()


# the UR arm


def _lab() -> dict:
    return {
        "table": [0.0, -0.32, TABLE],
        "cell0": [-0.06, -0.26, TABLE],
        "cell2": [0.06, -0.26, TABLE],
        "cell6": [-0.06, -0.38, TABLE],
        "tool_length": phrases.ur3e.GRIPPER_LENGTH,
        "release_m": -0.003,
        "supply": [[0.3, -0.1, 0.5]],  # stale: never used
    }


def _one_call_nuc(monkeypatch: pytest.MonkeyPatch, q: tuple = phrases.HOME, grip=None) -> dict:
    """place.py as it is now: ready() is (ok, why, q) in one call; run_move(start=)
    returns where the arm arrived; the gripper answers {"halted": True} while
    halted. The older round trips (robot_ok, read_q, halt_pending) must not happen."""

    def boom(*a, **k):
        raise AssertionError("an extra round trip")

    for name in ("robot_ok", "read_q", "halt_pending"):
        monkeypatch.setattr(arm_bridge.P, name, boom)
    rec: dict = {"ready": 0, "starts": [], "grips": []}

    def ready() -> tuple:
        rec["ready"] += 1
        return (True, "", tuple(q))

    def run_move(m, env, scale=1.0, start=None, accel=None):
        rec["starts"].append((m.label, start))
        return tuple(m.waypoints[-1])

    def default_grip(a: str, p: int = 90) -> dict:
        return {"OBJ": 2, "POS": 170} if a == "close" else {"OBJ": 3, "POS": p}

    def gripper(a: str, p: int = 90) -> dict:
        rec["grips"].append((a, p))
        return (grip or default_grip)(a, p)

    monkeypatch.setattr(arm_bridge.P, "ready", ready)
    monkeypatch.setattr(arm_bridge.P, "run_move", run_move)
    monkeypatch.setattr(arm_bridge.P, "gripper", gripper)
    return rec


def arm_q_over_cell(arm: arm_bridge.UrArm, cell: int) -> tuple:
    """The joints of the grasp pose on `cell` (vertical tool, low): a retreat goes up first."""
    steps = arm.plan_place(cell, 0)
    down = [s for s in steps if isinstance(s, plan.Move)][-2]  # down onto the cell
    return tuple(down.waypoints[-1])


# New Game re-takes the reference


class RefVision:
    """Reads cell 7 occupied (stale light) until the reference is re-taken."""

    def __init__(self, allow: bool = True) -> None:
        self.allow = allow
        self.resets = 0
        self.reset_refused = "" if allow else "a cube on cell(s) [7]"
        self.board = [""] * 7 + ["X", ""]

    def observe(self, frame):
        from types import SimpleNamespace

        return SimpleNamespace(board=list(self.board), staged=[True], stable=True, t=0.0)

    def has_staged_cube(self, square: int = 0) -> bool:
        return True

    def set_expected(self, known, mover) -> None:
        pass

    def reset_reference(self, frame) -> bool:
        self.resets += 1
        if self.allow:
            self.board = [""] * 9
        return self.allow


def _ref_runner(v: RefVision, cmds: list[dict]) -> tuple[web_runner.Runner, FakeHub]:
    hub = FakeHub(cmds)
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        vision=v, grab=lambda: "frame", log=lambda s: None,
    )  # fmt: skip
    return run, hub


# spatial guard


class BoardEye:
    """A fake board camera: the board it reads, a hand over it (occluded), a
    frame it cannot use (valid False) and whether the cells have settled."""

    def __init__(self) -> None:
        self.board, self.occluded, self.valid, self.stable = [""] * 9, False, True, True

    def observe(self, frame):
        from types import SimpleNamespace

        return SimpleNamespace(
            board=list(self.board), staged=[True], t=0.0, occluded=self.occluded,
            valid=self.valid, stable=self.stable and not self.occluded and self.valid,
        )  # fmt: skip

    def has_staged_cube(self, square: int = 0) -> bool:
        return True


class SlowArm(arm_bridge.SimArm):
    """A sim arm whose place runs until it is halted (or released)."""

    def __init__(self) -> None:
        super().__init__(0.0, log=lambda s: None)
        self.halted = False
        self.scales: list[float] = []

    def place(self, cell: int, square: int = 0) -> actions.ArmResult:
        self.scales.append(self.scale)
        if self.stop.wait(2.0):
            return actions.ArmResult("place", False, "halted", cell)
        return actions.ArmResult("place", True, cell=cell)

    def halt(self) -> None:
        self.halted = True
        super().halt()


def _guarded(cmds: list[dict] | None = None) -> tuple[web_runner.Runner, FakeHub, BoardEye, SlowArm, list]:
    """The runner with the board camera as its only guard (since 2026-11-26)."""
    from core import safety

    t = [100.0]
    hub = FakeHub(cmds or [])
    eye, arm = BoardEye(), SlowArm()
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm,
        vision=eye, grab=lambda: "frame", clock=lambda: t[0], log=lambda s: None,
        monitor=safety.Monitor(("micro",)),
    )  # fmt: skip
    return run, hub, eye, arm, t


def _tick(run: web_runner.Runner, t: list, n: int = 1) -> None:
    for _ in range(n):
        t[0] += 0.2
        run.step()


def _moving(run: web_runner.Runner, eye: BoardEye, t: list) -> None:
    """A new game, the human's X on cell 0, Roberto's placement running."""
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 6)  # the guard sees clear frames
    eye.board[0] = "X"
    _tick(run, t, 3)
    assert run.moving()


def _held_place(run: web_runner.Runner, eye: BoardEye, t: list) -> int:
    """The guard latched (a hand over the board as the last move ended; an
    idle hand no longer latches it since the lab of 2026-12-11) while the
    human's X lands: the placement is held until clear_frames clear frames."""
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 3)
    for st in run.monitor._state.values():
        st.latched, st.clear = True, 0
    eye.board[4] = "X"
    _tick(run, t, 2)
    assert isinstance(run.deferred, actions.Place) and not run.moving()
    return run.deferred.cell


class MovableEye:
    """The board camera with BoardWatch's debounced verdict on cue."""

    def __init__(self) -> None:
        self.board, self.board_moved, self.occluded = [""] * 9, False, False

    def observe(self, frame):
        from types import SimpleNamespace

        return SimpleNamespace(
            board=list(self.board), staged=[True], stable=not self.occluded, t=0.0,
            occluded=self.occluded, valid=True, board_moved=self.board_moved,
        )  # fmt: skip

    def has_staged_cube(self, square: int = 0) -> bool:
        return True


def _eye_runner() -> tuple[web_runner.Runner, FakeHub, MovableEye, SlowArm, list]:
    from core import safety

    t = [100.0]
    hub, eye, arm = FakeHub([]), MovableEye(), SlowArm()
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm,
        vision=eye, grab=lambda: "frame", clock=lambda: t[0], log=lambda s: None,
        monitor=safety.Monitor(("micro",)),
    )  # fmt: skip
    return run, hub, eye, arm, t


def _said(hub: FakeHub, line: str) -> int:
    return sum(text == line for _, text, _ in hub.lines)


# open chat


def _chat_runner(chat) -> tuple[web_runner.Runner, FakeHub, list]:
    t = [100.0]
    hub = FakeHub([])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        world=web_runner.SimWorld(), clock=lambda: t[0], log=lambda s: None, chat=chat,
    )  # fmt: skip
    run.run_actions(run.game.new_game(t[0]))
    return run, hub, t


def _roberto_said(hub: FakeHub) -> list[str]:
    return [text for who, text, _ in hub.lines if who == "roberto"]


def _step_until(run: web_runner.Runner, t: list, done, limit: float = 2.0) -> None:
    import time

    end = time.monotonic() + limit
    while not done() and time.monotonic() < end:
        run.step()
        time.sleep(0.01)


# player personalization


def _p(**game) -> Drive:
    d = Drive(roberto_game.RobertoGame(personalize=True, quiet=True, **game))
    d.start()
    return d


def _remembered(acts: list) -> list:
    return [a.profile for a in acts if isinstance(a, actions.Remember)]


# board art and move claims from the model

GRID_REPLY = (
    "Let's get started! Here's the board:\n 1 | 2 | 3\n---------\n 4 | 5 | 6\n"
    "---------\n 7 | 8 | 9\nI'll start... I've placed my first"
)


# show emotions, teach, hints, react, nudge


def _said_with(acts: list) -> list[tuple[str, str | None]]:
    return [(a.text, a.emotion) for a in acts if isinstance(a, actions.Say) and a.who == "roberto"]


def _is_nudge(t: str) -> bool:
    return any(t == line.format(n="") for line in phrases.NUDGE_LINES)


# presence only with a camera, "you start"

PROF = {"name": "Anna", "difficulty": "easy", "games_played": 3,
        "human_wins": 1, "robot_wins": 1, "draws": 1}  # fmt: skip


# --mac-say

SAY_LISTING = """Daniel              en_GB    # Hello! My name is Daniel.
Nathan              en_US    # Hello! My name is Nathan.
Nathan (Enhanced)   en_US    # Hello! My name is Nathan.
Samantha            en_US    # Hello! My name is Samantha.
"""


# --tts (Kokoro)


class _Proc:
    """afplay as the KokoroVoice sees it: still playing for `polls` polls."""

    def __init__(self, polls: int = 2, code: int = 0, on_done: Any = None) -> None:
        self.polls, self.code, self.on_done = polls, code, on_done
        self.terminated = False

    def poll(self) -> int | None:
        if self.polls > 0:
            self.polls -= 1
            return None
        if self.on_done:
            self.on_done()
            self.on_done = None
        return self.code

    def wait(self) -> int:
        return self.code

    def terminate(self) -> None:
        self.terminated = True


class _Log:
    """A Hub that records what the voice does, in order, with the plays."""

    def __init__(self) -> None:
        import threading

        from web.server import Hub

        self.hub = Hub()
        self.events: list[tuple] = []
        self.lock = threading.Lock()
        publish_state, publish_level = self.hub.publish_state, self.hub.publish_level

        def state(**f: Any) -> None:
            if "speaking" in f:
                self.add("speaking", f["speaking"])
            publish_state(**f)

        def level(x: float) -> None:
            self.add("level", x)
            publish_level(x)

        self.hub.publish_state, self.hub.publish_level = state, level  # type: ignore[method-assign]

    def add(self, *e: Any) -> None:
        with self.lock:
            self.events.append(e)


def _wav_frames(path: Any) -> int:
    import wave

    with wave.open(str(path)) as f:
        assert (f.getnchannels(), f.getsampwidth(), f.getframerate()) == (1, 2, 24000)
        return f.getnframes()


def _kokoro(log: _Log, synth: Any = None, polls: int = 2, fallback: Any = None, **kw: Any) -> Any:
    """A KokoroVoice whose synth returns n * 1200 samples for its n-th text
    and whose afplay is recorded (start and end) in the log. `fallback(text)`
    hears what the say fallback would say (its process is a fake)."""
    import numpy as np

    texts: list[str] = []

    def default_synth(text: str) -> tuple[Any, int]:
        texts.append(text)
        log.add("synth", text)
        return 0.4 * np.ones(1200 * len(texts), np.float32), 24000

    hold = kw.pop("hold", None)

    def play(path: Any) -> _Proc:
        text = texts[_wav_frames(path) // 1200 - 1]
        if hold is not None:
            assert hold.wait(2.0)
        log.add("play", text)
        return _Proc(polls, on_done=lambda: log.add("played", text))

    clock = [0.0]

    def sleep(s: float) -> None:
        clock[0] += 0.05

    def spawn(cmd: list[str]) -> _Proc:
        assert cmd[:2] == [voices.SAY, "--"]
        fallback(cmd[-1])
        return _Proc(0)

    return voices.KokoroVoice(log.hub, synth or default_synth, "am_michael", play=kw.pop("play", play),
                          fallback=(lambda t: [voices.SAY, "--", t]) if fallback else None, spawn=spawn,
                          log=kw.pop("voice_log", lambda s: None),
                          clock=kw.pop("clock", lambda: clock[0]), sleep=kw.pop("sleep", sleep), **kw)  # fmt: skip


def _choose(monkeypatch: pytest.MonkeyPatch, tmp_path: Path, mode: str = "auto", say: bool = True,
            files: bool = True, module: bool = True, fail: Exception | None = None) -> tuple[Any, str, Any]:  # fmt: skip
    import types

    import numpy as np
    from web.server import Hub

    tmp_path.mkdir(parents=True, exist_ok=True)
    d = tmp_path / "kokoro"
    if files:
        d.mkdir(exist_ok=True)
        (d / "kokoro-v1.0.onnx").write_bytes(b"x")
        (d / "voices-v1.0.bin").write_bytes(b"x")
    if module:
        m = types.ModuleType("kokoro_onnx")

        class Kokoro:
            def __init__(self, *_a: Any) -> None: ...

            def get_voices(self) -> list[str]:
                return ["am_michael"]

            def create(self, text: str, **_k: Any) -> tuple[Any, int]:
                if fail is not None:
                    raise fail
                return np.zeros(240, np.float32), 24000

        m.Kokoro = Kokoro  # type: ignore[attr-defined]
        monkeypatch.setitem(sys.modules, "kokoro_onnx", m)
    else:
        monkeypatch.setitem(sys.modules, "kokoro_onnx", None)
    say_path = tmp_path / "say"
    if say:
        say_path.write_text("")
    hub = Hub()
    voice, line = voices.speech_out(hub, mode, "am_michael", say=str(say_path), kokoro_dir=d,
                               listing=lambda: SAY_LISTING)  # fmt: skip
    return voice, line, hub

# a placed cube the camera never sees (lab 2026-11-24)


class BlindCell(Drive):
    """A perfect camera, except that it never sees anything on `blind`."""

    def __init__(self, game: roberto_game.RobertoGame, blind: int) -> None:
        super().__init__(game)
        self.blind = blind

    def see(self, stable: bool = True, dt: float = 0.2) -> None:
        self.now += dt
        view = list(self.world)
        view[self.blind] = ""
        self.handle(self.g.on_vision(view, self.staged, stable, self.now))
        self.handle(self.g.tick(self.now))


# six staging squares (2026-11-25)

# The lab's touch-offs of 2026-11-25 (pendant frame, m), with all six squares probed.
LAB_1125 = {
    "table": [-0.0115, -0.3394, -0.0149],
    "cell0": [-0.1242, -0.2717, -0.0149],
    "cell2": [-0.0043, -0.2706, -0.0149],
    "cell6": [-0.1231, -0.3917, -0.0149],
    "tool_length": 0.25,
    "grasp_m": 0.008,
    "release_m": -0.003,
    "staging_z": [-0.0172] * 6,
}


class SquaresEye:
    """A camera that sees cubes on the given staging squares, the board empty."""

    def __init__(self, n: int, staged: set[int]) -> None:
        self.staging_squares, self.staged = n, set(staged)

    def observe(self, frame):
        from types import SimpleNamespace

        return SimpleNamespace(board=[""] * 9, staged=[i in self.staged for i in range(6)],
                               stable=True, t=0.0, occluded=False, valid=True)  # fmt: skip

    def has_staged_cube(self, square: int = 0) -> bool:
        return square in self.staged


class SquareArm(arm_bridge.SimArm):
    def __init__(self) -> None:
        super().__init__(0.0, log=lambda s: None)
        self.picked: list[int] = []

    def place(self, cell: int, square: int = 0) -> actions.ArmResult:
        self.picked.append(square)
        return actions.ArmResult("place", True, cell=cell)


# Roberto reads people (2026-11-27)


def ev(kind: str, value: str = "", t: float = 0.0):
    from mac.person import PersonEvent

    return PersonEvent(kind, value, t)


def _human_turn(**game) -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(**game)
    g.phase = "human"
    return g


def _says(acts: list) -> list[str]:
    return [a.text for a in acts if isinstance(a, actions.Say) and a.who == "roberto"]


def _moves(acts: list) -> list[str]:
    return [a.name for a in acts if isinstance(a, actions.Gesture)]


# Written laughter read aloud: macOS says "Hehe" as "hee-hee" (2026-11-28).
LAUGH_CASES = [
    ("Hehe, nice try!", "Nice try!"),
    ("Haha! You got me.", "You got me."),
    ("hahaha... okay, your move", "Okay, your move"),
    ("LOL, that was close", "That was close"),
    ("Ha-ha, sure.", "Sure."),
    ("Heh. Fine, the centre it is.", "Fine, the centre it is."),
    ("Haha, hehe, teehee! Got it.", "Got it."),
    ("Hehe", ""),
    # real words stay
    ("Hello there!", "Hello there!"),
    ("He heard you.", "He heard you."),
    ("Hi Kai!", "Hi Kai!"),
    ("Ha! Gotcha.", "Ha! Gotcha."),
    ("Lollipops are sweet.", "Lollipops are sweet."),
]  # fmt: skip


# reactions from the model (2026-11-28)


def _react_chat(acts: list) -> actions.Chat:
    chats = [a for a in acts if isinstance(a, actions.Chat) and a.purpose == "react"]
    assert len(chats) == 1, acts
    return chats[0]


def _reader(*events):
    class Reader:
        present = True

        def __init__(self) -> None:
            self.events = list(events)

        def poll(self) -> list:
            out, self.events = self.events, []
            return out

    return Reader()


# the model's gesture words and tags (audit 2026-11-28)

# What the model may write for a gesture -> the arm gesture (the task's list).
SYNONYMS = {
    "nod": "smile grin happy yes agree approve ok okay thumbs_up",
    "celebrate": "laugh cheer dance joy yay victory excited party clap",
    "shrug": "confused unsure puzzled dunno",
    "wave": "greet hello hi bye goodbye",
    "bow": "thanks thank_you love heart respect",
    "think": "hmm ponder idea wonder",
    "sad": "cry sigh frown sorry disappointed",
    "mad": "angry annoyed",
    "no": "no disagree",
    "taunt": "smirk tease",
}


# a new player or name never hears the last one's (audit 2026-11-28)

KUMI = {"name": "Kumi", "difficulty": "normal", "games_played": 0,
        "human_wins": 0, "robot_wins": 0, "draws": 0}  # fmt: skip


def _person_runner(model, player: dict | None = None, reader=None, memory: Path | None = None):
    """A quiet, personalized sim runner on a test clock, a fake model and reader."""
    t = [100.0]
    hub = FakeHub([])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, personalize=True, player=dict(player) if player else None), hub,
        arm_bridge.SimArm(0.0, log=lambda s: None), world=web_runner.SimWorld(), clock=lambda: t[0],
        log=lambda s: None, chat=model, person=reader, memory_path=memory,
    )  # fmt: skip
    run.run_actions(run.game.new_game(t[0]))
    return run, hub, t


def _voice(run: web_runner.Runner, hub: FakeHub, t: list, text: str, dt: float = 5.0) -> None:
    """The person says `text` dt seconds on; steps until the model has answered."""
    t[0] += dt
    hub.cmds.append({"cmd": "voice", "text": text})
    run.step()
    _step_until(run, t, lambda: run._chat_pending is None)


def _settle(run: web_runner.Runner, n: int = 5) -> None:
    """Steps while a released fake model's late answers come in."""
    import time

    for _ in range(n):
        time.sleep(0.02)
        run.step()


def _nudged(said: list[str]) -> bool:
    return any(s.startswith(line.split("{n}")[0]) for s in said for line in phrases.NUDGE_LINES)


# one chat slot, shared fairly (audit 2026-11-28)


def _gated_model(gate, asked: list[str], answers: dict[str, str], wait_for: str = "") -> object:
    """A fake model: the answer for the first key in `text`; a question with
    `wait_for` in it waits for `gate` first."""

    def model(text: str, system: str) -> str:
        asked.append(text)
        if wait_for and wait_for in text:
            gate.wait(3.0)
        return next((a for k, a in answers.items() if k in text), "NONE")

    return model


def _until_free(run: web_runner.Runner, t: list) -> None:
    _step_until(run, t, lambda: run._chat_pending is None and not run.game.chat_busy)


# names, the palm, the mood of whoever comes next (audit 2026-11-28)

DAN = {"name": "Dan", "difficulty": "hard", "games_played": 5,
       "human_wins": 1, "robot_wins": 3, "draws": 1}  # fmt: skip


# audit fixes (2026-11-30)


class CubeEye:
    """A fake board camera with N staging squares: `cubes` says which hold one."""

    def __init__(self, n: int = 2, cubes: list[bool] | None = None) -> None:
        self.staging_squares = n
        self.cubes = list(cubes) if cubes is not None else [False] * n
        self.board = [""] * 9
        self.resets: list[bool] = []
        self.allow = True
        self.force_ok = True  # a forced re-take: False refuses it (a sure cube on reset_occupied)
        self.reset_refused = ""
        self.reset_occupied: list[int] = []

    def observe(self, frame):
        from types import SimpleNamespace

        return SimpleNamespace(board=list(self.board), staged=list(self.cubes), stable=True, t=0.0)

    def has_staged_cube(self, square: int = 0) -> bool:
        return self.cubes[square]

    def set_expected(self, known, mover) -> None:
        pass

    def reset_reference(self, frame, force: bool = False) -> bool:
        self.resets.append(force)
        if self.allow or (force and self.force_ok):
            self.board = [""] * 9
            return True
        return False


class RecArm(arm_bridge.SimArm):
    """A sim arm that records its place calls and maybe holds a cube."""

    def __init__(self, holding: bool = False) -> None:
        super().__init__(0.0, log=lambda s: None)
        self.holding = holding
        self.calls: list[tuple] = []

    def place(self, cell: int, square: int | None = 0) -> actions.ArmResult:
        self.calls.append((cell, square))
        return actions.ArmResult("place", True, cell=cell)


def _gated(arm: arm_bridge.SimArm, eye: CubeEye) -> tuple[web_runner.Runner, FakeHub, list]:
    """A runner whose game has just chosen cell 0 and is about to place it."""
    hub, logs = FakeHub([]), []
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm, vision=eye,
        grab=lambda: "frame", clock=lambda: 50.0, log=logs.append,
    )  # fmt: skip
    g = run.game
    g.phase, g.board[4], g.pending, g.staged, g._step = "robot", "X", 0, True, "gate"
    return run, hub, logs


ANNA = {"name": "Anna", "difficulty": "hard", "games_played": 8,
        "human_wins": 2, "robot_wins": 5, "draws": 1}  # fmt: skip


def _live_game(**game) -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player=dict(ANNA), **game)
    g.new_game(0.0)
    g.board = ["X", "", "", "", "O", "", "", "", ""]
    g._accept_human(8, 1.0)
    return g


CUT_REPLY = "I've played this game a few times, but I always enjoy it. Just place your red cu"


def _stock_ticks(g: roberto_game.RobertoGame, t0: float, t1: float) -> list[str]:
    said: list[str] = []
    t = t0
    while t < t1:
        t += 0.2
        said += _says(g.tick(t))
    return said


def _ghost_runner() -> tuple[web_runner.Runner, FakeHub, CubeEye, list, list]:
    """A New Game held up by a ghost cube on cell 7 the reference keeps refusing."""
    eye, logs, t = CubeEye(2, [True, True]), [], [0.0]
    eye.board[7], eye.allow = "X", False
    hub = FakeHub([])
    run = web_runner.Runner(
        roberto_game.RobertoGame(quiet=True, arm_idle="no-arm"), hub, arm_bridge.SimArm(0.0, log=lambda s: None),
        vision=eye, grab=lambda: "frame", clock=lambda: t[0], log=logs.append,
    )  # fmt: skip
    _tick(run, t)
    hub.cmds.append({"cmd": "new_game"})
    _tick(run, t, 3)
    assert run.game.phase == "idle" and run.game._wait_clear
    assert True not in eye.resets
    return run, hub, eye, logs, t


# New Game: Roberto tidies his cubes

FINISHED = ["O", "X", "X", "", "O", "", "", "", "O"]  # Roberto won on the diagonal


def _finished(**game) -> roberto_game.RobertoGame:
    """A game Roberto won, the camera seeing the same board; Square 1 holds his
    last cube, squares 2-5 are free."""
    g = roberto_game.RobertoGame(quiet=True, **game)
    g.board, g.observed = list(FINISHED), list(FINISHED)
    g.phase, g.winner = "over", "O"
    g.staged_squares = [True, False, False, False, False]
    g.free_squares = [1, 2, 3, 4]
    return g


def _clears(acts: list) -> list[tuple[int, int]]:
    return [(a.cell, a.square) for a in acts if isinstance(a, actions.ClearCube)]


def _frame(g: roberto_game.RobertoGame, now: float) -> list:
    """One fresh board frame with the arm idle, then the tick (as the Runner
    does once the arm has settled): the next clear is issued only here."""
    return g.on_vision(list(g.observed or G.empty_board()), True, False, now) + g.tick(now)


def _arm_back(g: roberto_game.RobertoGame, r: actions.ArmResult, now: float) -> list:
    return g.on_arm_done(r, now) + _frame(g, now + 0.4)


def _cleared(g: roberto_game.RobertoGame, cell: int, square: int, now: float) -> list:
    return _arm_back(g, actions.ArmResult("clear", True, cell=cell, square=square), now)


def _plan_refused(g: roberto_game.RobertoGame, first: list, ok_cells: tuple = ()) -> list[str]:
    """Answer every ClearCube: ok for `ok_cells`, else the plan refusal (skip)."""
    said, todo, now = _says(first), _clears(first), 11.0
    why = "no plan: Square 1 has no probed height: place.py probe staging_z1"
    while todo:
        cell, sq = todo.pop(0)
        r = (actions.ArmResult("clear", True, cell=cell, square=sq) if cell in ok_cells
             else actions.ArmResult("clear", False, why, cell=cell, square=sq, skip=True))  # fmt: skip
        out = _arm_back(g, r, now)
        said += _says(out)
        todo += _clears(out)
        now += 1.0
    return said


class TidyEye:
    """A board camera with five staging squares: the cells, the free squares,
    what the runner tells it (set_expected) and the reference re-takes."""

    staging_squares = 5

    def __init__(self) -> None:
        self.board, self.occluded = list(FINISHED), False
        self.free = [1, 2, 3, 4]
        self.expected: list = []
        self.resets: list[bool] = []
        self.reset_refused = ""

    def observe(self, frame):
        from types import SimpleNamespace

        return SimpleNamespace(board=list(self.board), staged=[True] * 5, t=0.0, occluded=self.occluded,
                               valid=True, stable=not self.occluded)  # fmt: skip

    def has_staged_cube(self, square: int = 0) -> bool:
        return True

    def free_squares(self) -> list[int]:
        return list(self.free)

    def set_expected(self, known, mover) -> None:
        self.expected.append(list(known))

    def reset_reference(self, frame, force: bool = False) -> bool:
        self.resets.append(force)
        return not any(self.board)


class ClearArm(arm_bridge.SimArm):
    """Each clear runs until `go` is set (or 2 s pass)."""

    def __init__(self) -> None:
        super().__init__(0.0, log=lambda s: None)
        self.clears: list[tuple[int, int]] = []
        self.parks: list[bool] = []  # park asked, per clear
        self.homes = 0  # retreats (Reset arm, or home from above a square)
        self.go = __import__("threading").Event()
        self.go.set()

    def retreat(self) -> actions.ArmResult:
        self.homes += 1
        return actions.ArmResult("retreat", True)

    def clear(self, cell: int, square: int, park: bool = False) -> actions.ArmResult:
        self.clears.append((cell, square))
        self.parks.append(park)
        self.go.wait(2.0)
        return actions.ArmResult("clear", True, cell=cell, square=square, parked=park)


def _tidy_runner() -> tuple[web_runner.Runner, FakeHub, TidyEye, ClearArm, list]:
    from core import safety

    t = [100.0]
    hub, eye, arm = FakeHub([]), TidyEye(), ClearArm()
    g = roberto_game.RobertoGame(quiet=True, arm_idle="no-arm")
    g.board, g.phase, g.winner = list(FINISHED), "over", "O"
    run = web_runner.Runner(g, hub, arm, vision=eye, grab=lambda: "frame", clock=lambda: t[0],
                   log=lambda s: None, monitor=safety.Monitor(("micro",)))  # fmt: skip
    _tick(run, t, 6)  # the camera sees the finished board, the guard clear frames
    return run, hub, eye, arm, t


class HandRefVision(RefVision):
    """RefVision with a hand over the board when `occluded`."""

    occluded = False

    def observe(self, frame):
        from types import SimpleNamespace

        return SimpleNamespace(board=list(self.board), staged=[True], t=0.0, valid=True,
                               occluded=self.occluded, stable=not self.occluded)  # fmt: skip


# gestures on the lifecycle and on move quality


def _idle_seen(**game) -> roberto_game.RobertoGame:
    """No game running, a person reader on, the person in view since 0 s."""
    g = roberto_game.RobertoGame(**game)
    g.presence_live = True
    g.on_presence(True, 0.0)
    if g.busy == "gesture":
        g.on_arm_done(actions.ArmResult("gesture", True), 0.0)
    return g


def _speed_runner(monkeypatch: pytest.MonkeyPatch, base: str) -> tuple[web_runner.Runner, list, list]:
    """A Runner on a UrArm whose run_move and gesture.play record the scale handed to them."""
    import gesture

    monkeypatch.setenv("HRI_SPEED_SCALE", base)
    moves: list[float] = []
    played: list[float] = []
    monkeypatch.setattr(arm_bridge.P, "ready", lambda: (True, "", phrases.HOME))
    monkeypatch.setattr(arm_bridge.P, "run_move", lambda m, env, scale=1.0, start=None, accel=None: moves.append(scale) or m.waypoints[-1])
    monkeypatch.setattr(arm_bridge.P, "gripper", lambda a, p=90: {"OBJ": 2, "POS": 170} if a == "close" else {"OBJ": 3, "POS": p})
    monkeypatch.setattr(gesture, "play", lambda name, scale, guard=True: played.append(scale))
    arm = arm_bridge.UrArm(LAB_1125, log=lambda s: None, staging_squares=5)
    run = web_runner.Runner(roberto_game.RobertoGame(quiet=True), FakeHub([]), arm, clock=lambda: 50.0, log=lambda s: None)
    return run, moves, played


def _job(run: web_runner.Runner, a: actions.Action) -> None:
    run.execute(a)
    run.worker.join(2.0)
    run.results.get()


# following a nudged board


def _turn_about(centre: tuple, yaw_deg: float, dx: float, dy: float):
    """A flat robot-frame motion: turned by yaw about `centre`, then shifted."""
    import math

    import numpy as np

    a = math.radians(yaw_deg)
    d = np.eye(4)
    d[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    c = np.array(centre[:2], float)
    d[:2, 3] = c - d[:2, :2] @ c + (dx, dy)
    return d


def _nudge_shift(lab: dict, d, hand_eye):
    """The camera's board shift (board_frame.shift of two camera poses) for
    the robot-frame board motion `d`, seen from a camera at `hand_eye`
    (t_cam_pendant)."""
    import numpy as np

    from core import board_frame

    t_pb = np.array(board_frame.from_touchoffs(lab["cell0"], lab["cell2"], lab["cell6"]))
    before, after = hand_eye @ t_pb, hand_eye @ d @ t_pb
    return board_frame.shift(before.tolist(), after.tolist())


def _camera(x: float, y: float, z: float, yaw: float, pitch: float):
    """Some t_cam_pendant: where the camera is does not matter for a delta."""
    import math

    import numpy as np

    cy, sy, cp, sp = math.cos(yaw), math.sin(yaw), math.cos(pitch), math.sin(pitch)
    r = np.array([[cy, -sy, 0], [sy, cy, 0], [0, 0, 1]]) @ np.array([[1, 0, 0], [0, cp, -sp], [0, sp, cp]])
    t = np.eye(4)
    t[:3, :3], t[:3, 3] = r, (x, y, z)
    return np.linalg.inv(t)


class FollowEye(MovableEye):
    """MovableEye that follows a nudge (`nudge`: the total shift) as
    BoardVision does: only with set_follow_ok True, and only once the
    runner's follow_check moved the arm."""

    def __init__(self) -> None:
        super().__init__()
        self.ok: list[bool] = []
        self.follow_check = None
        self.follow_why = ""
        self.nudge = None
        self.total = None
        self.shifting = False
        self.poses = None  # (lab pose, current pose), as BoardVision.board_poses

    def set_follow_ok(self, ok: bool) -> None:
        self.ok.append(ok)

    def board_shift(self):
        from core import board_frame

        return self.total or board_frame.Shift(0.0, 0.0, 0.0, 0.0)

    def board_poses(self):
        return self.poses

    def observe(self, frame):
        from types import SimpleNamespace

        vf = super().observe(frame)
        vf.board_shifting, vf.reanchored = self.shifting, None
        if self.nudge is not None and self.ok and self.ok[-1]:
            why = self.follow_check(self.nudge) if self.follow_check is not None else ""
            if why:
                self.follow_why = why
            else:
                vf.reanchored = SimpleNamespace(step=self.nudge, total=self.nudge)
                self.total, self.nudge = self.nudge, None
        return vf


# review fixes: a cube held, voice words, speed floor


def _stow_of(acts: list) -> actions.ClearCube:
    stows = [a for a in acts if isinstance(a, actions.ClearCube) and a.cell == actions.STOW_CELL]
    assert len(stows) == 1, acts
    return stows[0]


def _own_threat_on_persons_turn() -> tuple[roberto_game.RobertoGame, actions.Chat]:
    g = roberto_game.RobertoGame()
    g.phase, g.board = "robot", ["O", "", "", "", "X", "", "", "", "X"]
    g.pending, g.busy = 1, "place"
    ask = _react_chat(g.on_arm_done(actions.ArmResult("place", True, cell=1), 20.0))
    g.on_vision(list(g.board), True, True, 20.5)
    assert g.phase == "human"
    return g, ask


# the followed board survives a restart (C1, 2026-11-30)


def _pose(dx: float = 0.0, dy: float = 0.0, yaw_deg: float = 0.0) -> list:
    """A camera pose of the board (t_cam_board) slid by (dx, dy) m in its own
    plane and turned by yaw, from a fixed camera."""
    import math

    import numpy as np

    cam = _camera(0.2, -0.5, 0.5, 0.3, 2.3)  # some t_cam_pendant
    lab = np.array(web_runner.board_frame.from_touchoffs(LAB_1125["cell0"], LAB_1125["cell2"], LAB_1125["cell6"]))
    a = math.radians(yaw_deg)
    m = np.eye(4)
    m[:2, :2] = [[math.cos(a), -math.sin(a)], [math.sin(a), math.cos(a)]]
    m[:2, 3] = (dx, dy)
    return (cam @ lab @ m).tolist()


BAD_SHEET = "HRI_BOARD='felt' is not a board sheet: use one of v2, casino (default v2)\n"
