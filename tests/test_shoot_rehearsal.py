"""Desk rehearsal of the demo (shot list, phrases, recovery lines) against the sim arm, as the runner is started for the
shoot: --no-absent-halt, HRI_SPEED_SCALE=0.5, five staging squares. No
model (the canned lines), no camera: the board is the sim world."""

from __future__ import annotations

from pathlib import Path

import pytest
from game import arm as arm_bridge
from game import phrases, roberto_game
from game import runner as web_runner
from runner_fakes import FakeHub, ev


class Reader:
    """The laptop camera: events pushed by the test."""

    present = True

    def __init__(self) -> None:
        self.events: list = []

    def poll(self) -> list:
        out, self.events = self.events, []
        return out


class Show:
    """The runner as started for the shoot, on a test clock."""

    def __init__(self, tmp: Path, arm: arm_bridge.SimArm | None = None) -> None:
        self.t = [100.0]
        self.hub = FakeHub([])
        self.logs: list[str] = []
        self.arm = arm or arm_bridge.SimArm(0.0, log=self.logs.append)
        self.reader = Reader()
        game = roberto_game.RobertoGame(personalize=True, absent_halt=False, level="normal")
        game.staged_squares = [True] * 5  # the shoot's five black cubes, all loaded
        self.run = web_runner.Runner(
            game, self.hub, self.arm, world=web_runner.SimWorld(), clock=lambda: self.t[0],
            log=self.logs.append, person=self.reader, memory_path=tmp / "memory.json",
        )  # fmt: skip
        self.run.run_actions(self.run.game.new_game(self.t[0]))
        self.settle()

    def settle(self, seconds: float = 6.0) -> None:
        for _ in range(int(seconds / 0.25)):
            self.t[0] += 0.25
            self.run.step()  # first: a command lands while the arm still moves
            if self.run.worker is not None:
                self.run.worker.join(2.0)

    def said(self) -> list[str]:
        return [text for who, text, _ in self.hub.lines if who == "roberto"]

    def new(self, fn, seconds: float = 6.0) -> tuple[list[str], list[str]]:
        """Roberto's new lines and the new log lines after `fn()` and a settle."""
        n, k = len(self.said()), len(self.logs)
        fn()
        self.settle(seconds)
        return self.said()[n:], self.logs[k:]

    def voice(self, text: str, seconds: float = 6.0) -> tuple[list[str], list[str]]:
        return self.new(lambda: self.hub.cmds.append({"cmd": "voice", "text": text}), seconds)

    def cmd(self, name: str, seconds: float = 6.0) -> tuple[list[str], list[str]]:
        return self.new(lambda: self.hub.cmds.append({"cmd": name}), seconds)

    def cell(self, i: int, mark: str = "X", seconds: float = 6.0) -> tuple[list[str], list[str]]:
        return self.new(lambda: self.hub.cmds.append({"cmd": "set_cell", "cell": i, "mark": mark}), seconds)

    def gestures(self, logs: list[str]) -> list[str]:
        return [ln.split(": ", 1)[1] for ln in logs if ln.startswith("gesture: ")]


@pytest.fixture(autouse=True)
def _shoot_env(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("HRI_SPEED_SCALE", "0.5")


def test_the_showcase_phrases_each_get_their_answer(tmp_path: Path) -> None:
    s = Show(tmp_path)
    said, logs = s.voice("Hi Roberto")
    assert said and "wave" in s.gestures(logs)
    said, logs = s.voice("I'm Lena, I'm a beginner")
    assert any("Lena" in x for x in said) and "bow" in s.gestures(logs)
    assert s.run.game.state()["difficulty"] == "easy"
    for phrase, level in (("Hard mode", "hard"), ("Normal mode", "normal"), ("Easy mode", "easy")):
        said, _ = s.voice(phrase)
        assert said and s.run.game.state()["difficulty"] == level, phrase
    said, _ = s.voice("What's the score?")
    assert said and said[0].startswith("Today")
    said, _ = s.voice("Do you have enough cubes?")
    assert said == ["Yes, I see 5 black cubes on my staging squares, and I need 4."]
    said, _ = s.voice("Give me a hint")
    assert said and "centre" in said[0]
    said, _ = s.voice("How do I play?")
    assert said == [phrases.TEACH_LINE_SQUARES]
    for phrase, gesture in (("Show me happy", "celebrate"), ("Look angry", "mad"),
                            ("Take a bow", "bow"), ("Shake your head", "no")):  # fmt: skip
        said, logs = s.voice(phrase)
        assert said and gesture in s.gestures(logs), (phrase, logs)


def test_a_game_with_wait_stop_resign_tidy_up_and_goodbye(tmp_path: Path) -> None:
    s = Show(tmp_path)
    s.voice("I'm Lena, I'm a beginner")
    said, logs = s.cell(4)  # shot 3: a normal turn
    assert any("place on cell" in ln for ln in logs) and said[-1] == "Your turn!"
    # B2 "Wait" with the arm still, then "Go on".
    said, _ = s.voice("wait")
    assert said and s.run.game.voice_hold
    s.cell(s.run.game.board.index(""))
    assert s.run.game.turn() == "robot" and "asked to wait" in s.run.game.message
    said, logs = s.voice("go on")
    assert any("place on cell" in ln for ln in logs) and not s.run.game.voice_hold
    # Shot 12: resign mid-game.
    said, logs = s.voice("I give up!")
    assert any("Victory by forfeit" in x for x in said) and "celebrate" in s.gestures(logs)  # his win: happy
    # Shot 9/10: the self-clearing New Game, then "the board is clear".
    said, logs = s.voice("new game", seconds=12)
    assert phrases.CLEAR_MINE_LINE in said
    assert any(ln.startswith("clear: cell") for ln in logs)
    said, _ = s.voice("the board is clear")
    assert s.run.game.phase == "human" and said
    # Shot 15: goodbye between games, the wave even right after a reaction.
    s.voice("I give up!")
    said, logs = s.voice("Bye Roberto")
    assert said and "wave" in s.gestures(logs), logs


def test_a_spoken_stop_mid_motion_and_the_recovery(tmp_path: Path) -> None:
    s = Show(tmp_path, arm_bridge.SimArm(1.0, log=lambda m: None))
    s.voice("I'm Lena, I'm a beginner")
    s.hub.cmds.append({"cmd": "set_cell", "cell": 4, "mark": "X"})
    for _ in range(40):  # until his motion runs
        s.t[0] += 0.25
        s.run.step()
        if s.run.moving():
            break
    assert s.run.moving()
    said, _ = s.new(lambda: s.hub.cmds.append({"cmd": "voice", "text": "stop"}), 3)
    assert said[0] == phrases.STOP_HALT_LINE and s.run.game.phase == "fault"
    assert not [x for x in said[1:] if x not in phrases.VOICE_HOLD_LINES]  # no game quip after the stop
    said, _ = s.cmd("reset_arm", 8)
    assert said[0] in (phrases.RESUME_RETRY_LINE, phrases.RESUME_TURN_LINE)


@pytest.mark.parametrize(
    ("fault", "line"), [("protective", phrases.PROTECTIVE_LINE), ("failed", phrases.FAILED_LINE)]
)
def test_sim_fault_reaches_the_cue_cards_recovery_lines(tmp_path: Path, fault: str, line: str) -> None:
    """B3 rows 1 and 3 in sim (--sim-fault): the line, the fault, then Reset
    arm brings him home and the game goes on."""
    s = Show(tmp_path, arm_bridge.SimArm(0.0, log=lambda m: None, fail_place=arm_bridge.SIM_FAULTS[fault]))
    s.voice("I'm Lena, I'm a beginner")
    said, _ = s.cell(4)
    assert line in said and s.run.game.phase == "fault"
    said, logs = s.cmd("reset_arm", 8)
    assert said[0] in (phrases.RESUME_RETRY_LINE, phrases.RESUME_TURN_LINE)
    assert s.run.game.phase in ("human", "robot")
    assert s.run.game.board.count("O") == 1  # the held cube was placed after the reset


def test_an_estop_style_halt_says_the_halted_line(tmp_path: Path) -> None:
    """B3 row 2: a halt the game did not ask for (the E-stop's stopj)."""
    s = Show(tmp_path, arm_bridge.SimArm(1.0, log=lambda m: None))
    s.voice("I'm Lena, I'm a beginner")
    s.hub.cmds.append({"cmd": "set_cell", "cell": 4, "mark": "X"})
    for _ in range(40):
        s.t[0] += 0.25
        s.run.step()
        if s.run.moving():
            break
    said, _ = s.new(s.arm.halt, 3)
    assert phrases.HALTED_LINE in said and s.run.game.phase == "fault"


def test_an_open_palm_holds_his_turn_and_never_halts_for_absence(tmp_path: Path) -> None:
    """Shot 14 and B3's away row with --no-absent-halt."""
    s = Show(tmp_path)
    s.voice("I'm Lena, I'm a beginner")
    s.reader.events.append(ev("gesture", "open_palm"))
    said, _ = s.cell(4, seconds=4)
    assert phrases.PALM_LINE in said and s.run.game.palm_hold
    assert s.run.game.board.count("O") == 0
    s.reader.events.append(ev("presence", "absent"))
    said, _ = s.new(lambda: None, 30)
    assert phrases.AWAY_HALT_LINE not in said
