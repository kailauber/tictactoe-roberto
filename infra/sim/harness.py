"""A whole game against the fake arm and the rendered cameras.

Everything above the hardware is the real code: infra/tools/play.py (eyes,
arm, runner), place.py and gesture.py with their NUC scripts, core/loop.py,
core/safety.py, board_find, cell_read and the token classifier. Below it, the
fake controller (fake_ur.py) and the rendered table (scene.py).

A scripted person plays against it and makes trouble on cue: a hand over the
board, two tokens at once, a token named aloud on the wrong square, a hand in
the board area while the arm moves, the social camera going quiet and the
person leaning in while the arm carries (it must go on), "stop" and
"continue". The board is taped down: targets are locked to lab.json and a
slide is not played (only the web runner follows a nudge).
"""

from __future__ import annotations

import math
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
for p in (
    ROOT,
    ROOT / "infra",
    ROOT / "infra/tools",
    ROOT / "ros2_ws/src/hri_tictactoe",
):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

import place as P  # noqa: E402, N812
import play  # noqa: E402
from hri_tictactoe import cell_read, token_shape  # noqa: E402
from hri_tictactoe.board_find import find_board  # noqa: E402

from core import board_frame, loop, place, safety, ur3e, urscript  # noqa: E402
from core.frames import pendant_xyz as pendant  # noqa: E402
from mac import safety_eye  # noqa: E402
from sim import scene  # noqa: E402
from sim.fake_ur import FakeController, local_runner  # noqa: E402

# The scripted faults include intrusion halts: the workspace guard is on here.
play.HRI_GUARD = True
# The scripted game stages cubes on all six squares.
play.STAGING_SQUARES = 6

# The person's preference, first free one: edges before corners. With the
# 200 mm cards, three corner tokens leave too few cards to find a slid board,
# and four hide every card. Against the robot's play this game ends
# with two corners taken; `audit` checks the limit.
HUMAN_CELLS = (4, 7, 1, 5, 3, 8, 6, 2, 0)
CORNERS = (0, 2, 6, 8)
HAND_CELL = 8  # where the hand reaches in while the arm carries
# The person's distance from the social camera (m): far, then leaning in. The
# social camera never guards, so neither may change what the arm does.
CLEAR_M = 1.5
LEAN_M = 0.42


def q_deg(ctl: FakeController) -> tuple[float, ...]:
    return tuple(math.degrees(v) for v in ctl.q)


def train_tokens(seed: int = 3, n: int = 80) -> token_shape.TokenModel:
    """The shape classifier, trained on crops of rendered cubes, as
    infra/tools/vision.py tokens trains it on crops of real ones."""
    rng = np.random.default_rng(seed)
    x, y = [], []
    for i in range(n):
        w = scene.World(seed=int(rng.integers(1 << 30)))
        w.shift_board(
            float(rng.uniform(-0.02, 0.02)),
            float(rng.uniform(-0.02, 0.02)),
            float(rng.uniform(-8, 8)),
        )
        mark = "XO"[i % 2]
        cell = int(rng.integers(9))
        w.put(cell, mark)
        frame = w.micro()
        fix = find_board(frame, scene.K, scene.DIST)
        if fix is None:
            continue
        h = cell_read.homography(scene.K, scene.DIST, fix.t_cam_board, board_frame.CUBE)
        top = cell_read.warp(frame, h)
        x.append(token_shape.features(cell_read.crop(top, cell)))
        y.append(1.0 if mark == "O" else 0.0)
    return token_shape.fit(np.array(x), np.array(y))


@dataclass
class Sim:
    tmp: Path
    seed: int = 0
    dwell: float = 0.01  # s per movej target on the fake arm
    model: bool = True  # use the shape classifier, else marks by turn
    blunder_rate: float = 0.0
    log: Callable[[str], None] = lambda _: None
    transcript: list[str] = field(default_factory=list)
    requests_answered: int = 0
    reach_in_on_grasp: bool = False  # a hand enters the board area at the next grasp
    social_trouble_on_grasp: bool = False  # social camera silent, person close
    _heard: int = 0
    trace: list[tuple[float, ...]] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.fake = FakeController()
        self.fake.dwell = self.dwell
        self.fake.substeps = 3
        self.world = scene.World(seed=self.seed)
        empty = self.world.micro()
        self.world.stage(5)
        self.fake.on_grip = self._grip
        self._saved = (P._ssh, P.STATE, P.HALT_FLAG)
        P._ssh = local_runner(self.fake, P.ROBOT)
        P.STATE = self.tmp / "lab.json"
        P.HALT_FLAG = str(self.tmp / "kai_halt")
        b = self.world.board
        cells = [
            pendant(self.world.on_board(*board_frame.cell_in_board(i)[:2]))
            for i in (0, 2, 6)
        ]
        P.save(
            {
                "tool_length": ur3e.GRIPPER_LENGTH,
                "table": [0.0, -0.32, float(b[2, 3])],
                "cell0": cells[0],
                "cell2": cells[1],
                "cell6": cells[2],
                "supply": [],
                "next_supply": 0,
            }
        )
        s = P.load()
        fix = find_board(empty, scene.K, scene.DIST)
        assert fix is not None, "the rendered board must be found"
        model = train_tokens(self.seed + 1) if self.model else None
        reader = cell_read.CellReader.from_frame(
            empty, scene.K, scene.DIST, fix.t_cam_board, model
        )
        self.social = scene.Social(person_m=CLEAR_M, seed=self.seed)
        eye, presence = safety_eye.SocialEye(scene.bright_faces), safety_eye.Presence()

        def social() -> bool:
            presence.observe(eye.observe(self.social.frame(), time.monotonic()))
            return presence.present

        self.eye = play.MicroEye(
            self.world.micro,
            scene.K,
            scene.DIST,
            reader,
            play.anchor_from_lab(s, fix.t_cam_board),
            s["tool_length"],
            s["table"][2],
        )
        self.arm = play.Arm(P.envelope(s), self.eye, log=self._log)
        self.runner = play.Runner(
            loop.GameLoop(seed=self.seed, blunder_rate=self.blunder_rate),
            self.eye,
            self.arm,
            safety.Monitor(),
            say=self.transcript.append,
            social=social,
            live_q=lambda: self.world.q,  # the pose the camera saw
            log=self._log,
        )

    def close(self) -> None:
        P._ssh, P.STATE, P.HALT_FLAG = self._saved

    def _log(self, s: str) -> None:
        self.log(s)

    def _grip(self, close: bool) -> bool:
        self.world.follow(q_deg(self.fake))
        held = self.world.grip(close)
        if close and held and self.reach_in_on_grasp:
            # On the event itself, not by polling: under load the polled
            # "holding" window can pass between two ticks.
            self.reach_in_on_grasp = False
            self.world.hand = board_frame.cell_in_board(HAND_CELL)[:2]
        if close and held and self.social_trouble_on_grasp:
            self.social_trouble_on_grasp = False
            self.social.silent, self.social.person_m = True, LEAN_M
        return held

    @property
    def game(self) -> loop.GameLoop:
        return self.runner.game

    def say(self, text: str) -> None:
        self._log(f"person: {text}")
        self.runner.events.put(loop.Heard(text))

    def step(self) -> None:
        q = q_deg(self.fake)
        self.trace.append(q)
        self.world.follow(q)
        self.runner.tick()
        self._answer_requests()
        time.sleep(0.005)

    def _answer_requests(self) -> None:
        """The person does what the robot asks when its own token is not where
        it should be (the loop's fallback): only that, nothing else."""
        new, self._heard = self.transcript[self._heard :], len(self.transcript)
        for line in new:
            m = re.search(r"(?:put it there|move it to) .*", line)
            if not m or self.game.target is None:
                continue
            cell = self.game.target
            self.world.fix_robot_token(cell, self.game.robot)
            self.requests_answered += 1
            self._log(f"person: puts the robot's token on cell {cell}, as asked")

    def run_until(self, done: Callable[[], bool], timeout: float = 60.0) -> None:
        t0 = time.monotonic()
        while not done():
            if time.monotonic() - t0 > timeout:
                raise TimeoutError(f"stuck: {self.game.status()}")
            self.step()

    def wait(self, ticks: int) -> None:
        for _ in range(ticks):
            self.step()

    # ---------------------------------------------------- the person's acts

    def free_cell(self) -> int:
        board = self.game.session.board
        return next(c for c in HUMAN_CELLS if board[c] == "")

    def reach_and_place(self, cell: int, hover: int = 3) -> None:
        cx, cy, _ = board_frame.cell_in_board(cell)
        self.world.hand = (cx, cy)
        self.wait(hover)
        self.world.put(cell, self.game.human)
        self.world.hand = None


def physical_board(world: scene.World) -> list[str]:
    """What is really on the table, cell by cell."""
    out = [""] * 9
    inv = np.linalg.inv(world.board)
    for k in world.cubes:
        if k.held:
            continue
        x, y, _ = (inv @ np.append(k.pos, 1.0))[:3]
        for i in range(9):
            cx, cy, _ = board_frame.cell_in_board(i)
            if abs(x - cx) < 0.015 and abs(y - cy) < 0.015:
                out[i] = k.mark
    return out


def full_game(sim: Sim) -> None:
    """The scripted game: every fault on cue, then play to the end."""
    g = sim.game
    sim.wait(12)  # cameras warm up, the social camera learns its reference
    sim.say("new game")
    sim.run_until(lambda: g.phase is loop.Phase.HUMAN)

    # Turn 1: a hand hovers over the board first (occlusion), and the person
    # names a different square than the one they use.
    cx, cy, _ = board_frame.cell_in_board(2)
    sim.world.hand = (cx, cy)
    sim.wait(8)
    sim.say("top left")
    sim.reach_and_place(4)
    # While the robot carries its cube, a hand enters the board area: armed
    # here, fired by the fake gripper the moment the cube is grasped.
    sim.reach_in_on_grasp = True
    sim.run_until(lambda: sim.world.hand is not None and g.halted, timeout=90)
    sim.wait(6)
    sim.world.hand = None
    sim.run_until(lambda: g.phase is loop.Phase.HUMAN, timeout=90)

    # Turn 2: two tokens at once, then one taken back.
    a = sim.free_cell()
    sim.world.put(a, g.human)
    b = next(c for c in range(9) if g.session.board[c] == "" and c != a)
    sim.world.put(b, g.human)
    sim.run_until(lambda: any("more than one new token" in t for t in sim.transcript))
    sim.world.take(b)
    sim.social_trouble_on_grasp = True
    sim.run_until(lambda: sim.social.silent, timeout=90)
    sim.run_until(lambda: g.phase is loop.Phase.HUMAN, timeout=120)

    # Turn 3: "stop" mid-move.
    sim.reach_and_place(sim.free_cell())
    sim.run_until(lambda: isinstance(g.moving, loop.Place), timeout=60)
    sim.wait(3)
    sim.say("stop")
    sim.run_until(lambda: g.hold)
    if g.moving is not None or g.halted:  # under load the move may be over already
        sim.run_until(lambda: g.halted)
        moved = sim.fake.visited
        sim.wait(8)
        assert sim.fake.visited <= moved + 1, "the arm went on after stop"
    sim.say("continue")

    # Then play on to the end.
    while g.phase is not loop.Phase.OVER:
        sim.run_until(
            lambda: g.phase in (loop.Phase.HUMAN, loop.Phase.OVER), timeout=120
        )
        if g.phase is loop.Phase.HUMAN:
            sim.reach_and_place(sim.free_cell())
            sim.run_until(lambda: g.phase is not loop.Phase.HUMAN, timeout=60)
    sim.run_until(lambda: g.moving is None and not g.queue, timeout=120)


def audit(sim: Sim, full: bool = True) -> list[str]:
    """Everything the simulated game must have shown. Empty means it passed."""
    bad = []
    g = sim.game
    if full and g.phase.value != "over":
        bad.append(f"game not over: {g.phase}")
    table = physical_board(sim.world)
    if table != g.session.board:
        bad.append(f"table {table} differs from the board of record {g.session.board}")
    said = " | ".join(sim.transcript)
    for need in (
        ()
        if not full
        else (
            "more than one new token",
            "You said top left",
            "Stopping:",
            "Carrying on",
        )
    ):
        if need not in said:
            bad.append(f"never said {need!r}")
    # Cubes still waiting sit on their printed squares, on the sheet.
    inv = np.linalg.inv(sim.world.board)
    for k in sim.world.cubes:
        x, y, _ = (inv @ np.append(k.pos, 1.0))[:3]
        on_cell = any(
            abs(x - c[0]) < 0.015 and abs(y - c[1]) < 0.015
            for c in map(board_frame.cell_in_board, range(9))
        )
        if (
            not k.held
            and not on_cell
            and not any(
                np.hypot(x - sx, y - sy) < 0.01 for sx, sy in board_frame.STAGING
            )
        ):
            bad.append(f"a cube at board ({x:+.3f}, {y:+.3f}) left its square")
    corners = sum(g.session.board[c] != "" for c in CORNERS)
    if corners > 3:
        bad.append(f"{corners} corners taken: beyond the 200 mm cards' limit")
    if full and sim.runner.halts < 3:
        bad.append(
            f"only {sim.runner.halts} halts "
            "(expected hand over the board, stop)"
        )
    env = sim.arm.env
    for text in sim.fake.programs:
        if "movej" not in text:
            continue
        parsed, problems = urscript.parse(text)
        if problems:
            bad.append(f"program not understood: {problems[0]}")
        lim = (
            urscript.for_gestures()
            if "kai_gesture" in text
            else urscript.for_envelope(env)
        )
        # Gestures start at home; a placement program's start is not recorded,
        # so its first move is checked as standing still.
        prev = ur3e.HOME_DEG if "kai_gesture" in text else parsed.moves[0].q
        for m in parsed.moves:
            v = lim.pose(m.q) or lim.path(prev, m.q)
            if v or (v := urscript.speed_problem(prev, m, lim)):
                bad.append(f"sent a program outside the limits: {v}")
                break
            prev = m.q
    floor = env.floor_z - 1e-3
    for q in sim.trace:
        if place.tip(q, env.tool_length)[2] < floor or (
            place.violations(q, env) and ur3e.violations(q)
        ):
            bad.append(f"the arm left the envelope at {[round(v, 1) for v in q]}")
            break
    return bad
