"""Game session: whose turn it is, what is legal, and what to say about it.

This is the referee. Every rejection a player can hit — occupied square, out of
turn, game already finished, nonsense input — is handled here and comes back
with a sentence explaining it, so the spoken layer never has to reason about
rules and the rules never depend on the spoken layer.

Pure and deterministic: no ROS, no audio, no clock. Inject an RNG to make the
blunder behaviour reproducible in tests.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field
from enum import StrEnum

from . import game
from .moves import cell_name


class State(StrEnum):
    IDLE = "idle"
    HUMAN_TURN = "human_turn"
    ROBOT_TURN = "robot_turn"
    OVER = "over"


class Reject(StrEnum):
    OUT_OF_RANGE = "out_of_range"
    OCCUPIED = "occupied"
    NOT_YOUR_TURN = "not_your_turn"
    GAME_OVER = "game_over"
    NOT_STARTED = "not_started"


@dataclass(frozen=True)
class Outcome:
    """Result of one interaction. `speech` is always safe to say aloud."""

    ok: bool
    event: str
    speech: str
    board: list[str]
    state: State
    cell: int | None = None
    reject: Reject | None = None
    winner: str | None = None
    line: tuple[int, int, int] | None = None
    blunder: bool = False

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "event": self.event,
            "speech": self.speech,
            "board": list(self.board),
            "state": self.state.value,
            "cell": self.cell,
            "reject": self.reject.value if self.reject else None,
            "winner": self.winner,
            "line": list(self.line) if self.line else None,
            "blunder": self.blunder,
        }


@dataclass
class Session:
    human: str = "X"
    robot: str = "O"
    blunder_rate: float = 0.0
    rng: random.Random = field(default_factory=random.Random)

    board: list[str] = field(default_factory=game.empty_board)
    state: State = State.IDLE
    history: list[tuple[str, int]] = field(default_factory=list)
    last_reason: str = ""

    def __post_init__(self) -> None:
        if self.human == self.robot:
            raise ValueError("human and robot cannot share a mark")

    # ---------------------------------------------------------------- queries

    @property
    def turn(self) -> str | None:
        if self.state is State.HUMAN_TURN:
            return self.human
        if self.state is State.ROBOT_TURN:
            return self.robot
        return None

    def status(self) -> dict:
        w = game.winner(self.board)
        return {
            "board": list(self.board),
            "state": self.state.value,
            "turn": {State.HUMAN_TURN: "human",
                     State.ROBOT_TURN: "robot"}.get(self.state),
            "human": self.human,
            "robot": self.robot,
            "winner": w,
            "line": list(game.winning_line(self.board) or ()) or None,
            "moves": len(self.history),
            "legal": game.legal_moves(self.board),
            "reason": self.last_reason,
        }

    def describe_board(self) -> str:
        """Spoken description. Only mentions occupied squares; listing nine
        empty cells aloud is unbearable."""
        if not any(self.board):
            return "The board is empty."
        mine = [cell_name(i) for i, v in enumerate(self.board) if v == self.robot]
        yours = [cell_name(i) for i, v in enumerate(self.board) if v == self.human]
        parts = []
        if yours:
            parts.append(f"you are on {_join(yours)}")
        if mine:
            parts.append(f"I am on {_join(mine)}")
        return "So far " + ", and ".join(parts) + "."

    def explain(self) -> str:
        return self.last_reason or "I have not moved yet."

    # ---------------------------------------------------------------- actions

    def set_difficulty(self, blunder_rate: float) -> str:
        """Change how well the robot plays, and say so honestly.

        The rate applies from the next move, so a game in progress is not
        silently rewritten underneath the person.
        """
        self.blunder_rate = max(0.0, min(0.9, blunder_rate))
        if self.blunder_rate >= 0.5:
            return "I will go easy on you. Tell me to play properly when you want a real game."
        if self.blunder_rate >= 0.25:
            return "I will take it a bit easier."
        if self.blunder_rate <= 0.01:
            return "Playing my best now. I will not make mistakes on purpose."
        return "Back to my normal game."

    def start(self, human_first: bool = True) -> Outcome:
        self.board = game.empty_board()
        self.history.clear()
        self.last_reason = ""
        self.state = State.HUMAN_TURN if human_first else State.ROBOT_TURN
        who = "You go first" if human_first else "I will go first"
        return self._out(
            True, "game_started",
            f"New game. You are {self.human}, I am {self.robot}. {who}.")

    def human_move(self, cell: int | None) -> Outcome:
        """Apply the human's move, or explain precisely why it was refused."""
        if self.state is State.IDLE:
            return self._reject(Reject.NOT_STARTED,
                                "We have not started yet. Say new game "
                                "whenever you are ready.", cell)
        if self.state is State.OVER:
            return self._reject(Reject.GAME_OVER,
                                f"{self._result_phrase()} Say new game to play "
                                "again.", cell)
        if self.state is State.ROBOT_TURN:
            return self._reject(Reject.NOT_YOUR_TURN,
                                "Hold on, it is my turn.", cell)
        if cell is None or not 0 <= cell < 9:
            return self._reject(Reject.OUT_OF_RANGE,
                                "That is not a square I know. Try something "
                                "like top left, or centre.", cell)
        if self.board[cell] != game.EMPTY:
            who = "you" if self.board[cell] == self.human else "I"
            return self._reject(
                Reject.OCCUPIED,
                f"{cell_name(cell).capitalize()} is taken, {who} played there "
                f"already. Pick another one.", cell)

        self.board = game.apply_move(self.board, cell, self.human)
        self.history.append((self.human, cell))
        return self._advance_after_move(
            f"{cell_name(cell).capitalize()}, got it.", cell)

    def robot_move(self) -> Outcome:
        if self.state is not State.ROBOT_TURN:
            return self._reject(Reject.NOT_YOUR_TURN,
                                "It is not my turn.", None)

        cell, blunder = game.choose_move(
            self.board, self.robot, self.blunder_rate, self.rng)
        if cell is None:
            self.state = State.OVER
            return self._out(True, "game_over", self._result_phrase())

        self.last_reason = self._reason_for(cell, blunder)
        self.board = game.apply_move(self.board, cell, self.robot)
        self.history.append((self.robot, cell))
        return self._advance_after_move(
            f"I will take {cell_name(cell)}.", cell, blunder=blunder)

    # ---------------------------------------------------------------- helpers

    def _advance_after_move(self, speech: str, cell: int,
                            blunder: bool = False) -> Outcome:
        w = game.winner(self.board)
        if w or game.is_draw(self.board):
            self.state = State.OVER
            return self._out(True, "game_over",
                             f"{speech} {self._result_phrase()}", cell=cell,
                             blunder=blunder)
        self.state = (State.ROBOT_TURN if self.state is State.HUMAN_TURN
                      else State.HUMAN_TURN)
        tail = "Your turn." if self.state is State.HUMAN_TURN else ""
        return self._out(True, "move", f"{speech} {tail}".strip(), cell=cell,
                         blunder=blunder)

    def _result_phrase(self) -> str:
        w = game.winner(self.board)
        if w == self.robot:
            return "That is three in a row for me. Good game."
        if w == self.human:
            return "You win, well played."
        return "That is a draw."

    def _reason_for(self, cell: int, blunder: bool) -> str:
        """Why that square — answers "why did you play there?" truthfully."""
        if blunder:
            return (f"I took {cell_name(cell)}, which was not my best option. "
                    "I do not play perfectly on purpose.")
        board_if = game.apply_move(self.board, cell, self.robot)
        if game.winner(board_if) == self.robot:
            return f"I played {cell_name(cell)} because it completed my line."
        threat = game.apply_move(self.board, cell, self.human)
        if game.winner(threat) == self.human:
            return (f"I played {cell_name(cell)} because you would have won "
                    "there on your next turn.")
        if cell == 4:
            return "I took the centre because it sits on four winning lines."
        if cell in (0, 2, 6, 8):
            return f"I took {cell_name(cell)} because corners open two lines."
        return f"I played {cell_name(cell)} as the strongest square left."

    def _reject(self, why: Reject, speech: str,
                cell: int | None) -> Outcome:
        return self._out(False, "rejected", speech, cell=cell, reject=why)

    def _out(self, ok: bool, event: str, speech: str,
             cell: int | None = None, reject: Reject | None = None,
             blunder: bool = False) -> Outcome:
        return Outcome(
            ok=ok, event=event, speech=speech, board=list(self.board),
            state=self.state, cell=cell, reject=reject,
            winner=game.winner(self.board),
            line=game.winning_line(self.board), blunder=blunder)


def _join(items: list[str]) -> str:
    if len(items) == 1:
        return items[0]
    return ", ".join(items[:-1]) + " and " + items[-1]
