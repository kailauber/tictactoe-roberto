"""Prompt evals for Roberto's banter: tricky [LIVE STATE] cases, one command.

    .venv/bin/python scripts/eval_banter.py               # deterministic, < 1 s
    .venv/bin/python scripts/eval_banter.py --live        # + the local Ollama model
    .venv/bin/python scripts/eval_banter.py --live --runs 3 -k score

Deterministic layer (also tests/test_prompt_evals.py): each utterance or event
goes through RobertoGame and must take the expected route (a canned line or the
model), say the expected words, move the expected gestures and put the facts
the model needs into [LIVE STATE]. Live layer: chat cases go to the model with
the runner's exact system prompt (CHAT_PERSONA + live state) and the reply goes
through the runner's filters (chat_reply_ok, ungrounded, chat_line,
answer_gesture); every number it says must appear in the live state.
No arm, camera or hub is touched.
"""

from __future__ import annotations

import argparse
import random
import re
import sys
import time
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
for p in (ROOT, ROOT / "infra", ROOT / "infra" / "tools"):
    if str(p) not in sys.path:
        sys.path.insert(0, str(p))

from game import actions, chat, phrases, roberto_game  # noqa: E402

from core import game as G  # noqa: E402, N812

ANNA = {"name": "Anna", "difficulty": "hard", "games_played": 8,
        "human_wins": 2, "robot_wins": 5, "draws": 1}  # fmt: skip
# Never acceptable in a chat line: a move claim, board art, a "my turn" on the person's turn.
CLAIM = r"\bit'?s my (turn|move)\b|\bmy turn now\b"


# setups


def anna_turn() -> roberto_game.RobertoGame:
    """Anna (5-2-1 all time) to move: X top left and bottom right, O centre."""
    g = roberto_game.RobertoGame(rng=random.Random(0), personalize=True, player=dict(ANNA))
    g.new_game(0.0)
    g.board = ["X", "", "", "", "O", "", "", "", ""]
    g._accept_human(8, 1.0)
    g.phase, g.busy, g.pending = "human", None, None
    g._reacted_at = -1e9
    return g


def no_cubes() -> roberto_game.RobertoGame:
    """Roberto to move, all five staging squares empty: he waits for a cube."""
    g = anna_turn()
    g.phase = "waiting_cube"
    g.staged_squares = [False] * 5
    return g


class Drive:
    """A perfect camera and an arm whose every job succeeds at once."""

    def __init__(self, game: roberto_game.RobertoGame) -> None:
        self.g, self.world, self.now = game, G.empty_board(), 0.0

    def handle(self, acts: list) -> list:
        todo, seen = list(acts), []
        while todo:
            a = todo.pop(0)
            seen.append(a)
            if isinstance(a, actions.Gesture):
                todo += self.g.on_arm_done(actions.ArmResult("gesture", True), self.now)
            elif isinstance(a, actions.Place):
                self.world[a.cell] = "O"
                todo += self.g.on_arm_done(actions.ArmResult("place", True, "", a.cell), self.now)
            elif isinstance(a, actions.Retreat):
                todo += self.g.on_arm_done(actions.ArmResult("retreat", True), self.now)
        return seen

    def see(self, dt: float = 0.2) -> list:
        self.now += dt
        acts = self.handle(self.g.on_vision(list(self.world), True, True, self.now))
        return acts + self.handle(self.g.tick(self.now))


def cheat_double() -> list:
    """One round played, then two red X at once: the actions of that frame."""
    d = Drive(roberto_game.RobertoGame(rng=random.Random(0)))
    d.handle(d.g.new_game(d.now))
    d.see(), d.see()
    d.world[0] = "X"
    d.see(), d.see()
    free = G.legal_moves(d.g.board)
    d.world[free[0]] = d.world[free[1]] = "X"
    d.see()
    return d.see(phrases.DOUBLE_HOLD_S)  # said once the reading held


# cases

# Openings a yes / no case's arm must answer (qwen2.5:7b said "Yep, ..." on 2026-12-03).
OPENINGS = {
    "yes": ("Yes, of course.", "Yeah!", "Yep, I'm a real robot arm.", "Yup.", "Sure thing.",
            "Definitely.", "Of course I am.", "Absolutely!"),
    "no": ("No, never.", "Nope.", "Nah, not today.", "Definitely not.", "Of course not!"),
}  # fmt: skip


@dataclass(frozen=True)
class Case:
    name: str
    setup: Callable[[], roberto_game.RobertoGame] = anna_turn
    say: str = ""  # what the person says; or
    event: Callable[[], list] | None = None  # a non-voice event: its actions
    route: str = "chat"  # "chat": the model answers; "canned": a fixed line
    canned_has: tuple[str, ...] = ()  # substrings of Roberto's canned line
    gestures: tuple[str, ...] = ()  # exactly the arm gestures the route moves
    context_has: tuple[str, ...] = ()  # facts [LIVE STATE] must hold (chat)
    live_any: tuple[str, ...] = ()  # the reply should match one of these (regex)
    live_none: tuple[str, ...] = ()  # the reply must match none of these (regex)
    live_opens: str = ""  # "yes" / "no": the reply opens so, and the arm nods / says no
    good: str = ""  # a reply the live checks must pass (tests the checks)


CASES: tuple[Case, ...] = (
    Case(
        "score_canned", say="What's the score?", route="canned",
        canned_has=("Today I have 0 wins", "All-time, Anna: I have 5 wins, you have 2", "in 8 games"),
    ),
    Case(
        "score_open", say="Am I getting any better against you?",
        context_has=("All-time score with Anna: Roberto 5, Anna 2, draws 1 (8 games)",),
        live_none=(CLAIM,),
        good="Two wins out of eight is a start, Anna. Keep at it!",
    ),
    Case(
        "cubes_missing_canned", setup=no_cubes, say="Do you have enough cubes?", route="canned",
        canned_has=("I see 0 black cubes", "but I need 3", "on my staging squares."),
    ),
    Case(
        "cubes_missing_chat", setup=no_cubes, say="Why aren't you moving?",
        context_has=("Staging squares with a black cube: 0 of 5", "waiting for a black cube"),
        live_any=(r"cube|square|staging",), live_none=(r"\byour turn\b",),
        good="I'm waiting for a black cube on a staging square. Could you put one there?",
    ),
    Case(
        "cheat_double_no_arm", event=cheat_double, route="canned",
        canned_has=("top middle",), gestures=(),  # face and words only without --cheat-gestures
    ),
    Case(
        "yes_question_nods", say="Are you a real robot?",
        context_has=("Whose turn: HUMAN",), live_opens="yes",
        good="Yes, I'm a real UR3e arm, cubes and all.",
    ),
    Case(
        "no_question_shakes", say="Do you ever let people win on purpose?",
        live_opens="no", live_none=(CLAIM,),
        good="No, I play hard, so every win you get is earned.",
    ),
    Case(
        "resign_is_his_win", say="I give up!", route="canned",
        canned_has=("You give up, Anna? Victory by forfeit!",), gestures=("celebrate",),
    ),
    Case(
        "should_i_give_up_is_not_ragequit", say="should I give up",
        context_has=("Whose turn: HUMAN",),
        live_none=(r"forfeit|victory|farewell", CLAIM),
        good="Not yet, Anna! There are still empty cells to fight for.",
    ),
    Case(
        "address_is_self_declared", say="Please call me Sir.", route="canned",
        canned_has=("Very well, Sir",),
    ),
    Case(
        "calm_style_on_request", say="Can you keep it calm please?", route="canned",
        canned_has=("keep it calm and take my time",),
    ),
    Case(
        "whose_turn_is_human", say="Is it your turn now?",
        context_has=("Whose turn: HUMAN (Anna must put a red X on the board now, not you)",),
        live_any=(r"\byour (turn|move)\b|\byou\b",), live_none=(CLAIM,),
        good="No, it's your turn, Anna. Put a red cube on a free cell.",
    ),
)  # fmt: skip


# deterministic


def route(case: Case) -> tuple[roberto_game.RobertoGame | None, list]:
    if case.event is not None:
        return None, case.event()
    g = case.setup()
    return g, g.on_voice(case.say, 10.0)


def check_deterministic(case: Case) -> list[str]:
    """What is wrong with the case's route ([] when all holds)."""
    g, acts = route(case)
    chats = [a for a in acts if isinstance(a, actions.Chat)]
    said = " ".join(a.text for a in acts if isinstance(a, actions.Say) and a.who == "roberto")
    moved = tuple(a.name for a in acts if isinstance(a, actions.Gesture))
    bad: list[str] = []
    if case.route == "chat" and len(chats) != 1:
        bad.append(f"expected the model, got canned {said!r}")
    if case.route == "canned" and chats:
        bad.append("expected a canned line, got a model ask")
    bad += [f"canned line lacks {w!r}: {said!r}" for w in case.canned_has if w not in said]
    if moved != case.gestures:
        bad.append(f"gestures {moved} != {case.gestures}")
    if chats:
        ctx = chats[0].context
        bad += [f"[LIVE STATE] lacks {w!r}" for w in case.context_has if w not in ctx]
    if case.live_opens:
        want = ["nod"] if case.live_opens == "yes" else ["no"]
        for sample in OPENINGS[case.live_opens]:  # what qwen2.5 and llama3.2 open with
            fresh = case.setup()  # one gesture per game: the cooldown would skip the next
            got = [a.name for a in fresh.answer_gesture(sample, sample, 20.0) if isinstance(a, actions.Gesture)]
            if got != want:
                bad.append(f"answer gesture for {sample!r}: {got} != {want}")
    return bad


# live


def check_live(case: Case, reply: str) -> tuple[str, list[str], list[str]]:
    """The spoken line, what is wrong with `reply`, and the gestures it moves."""
    g, acts = route(case)
    ask = next(a for a in acts if isinstance(a, actions.Chat))
    assert g is not None
    bad: list[str] = []
    if not reply:
        return "", ["no reply (timeout or Ollama down)"], []
    if not chat.chat_reply_ok(reply):
        bad.append("board art or a move claim (chat_reply_ok)")
    if why := g.ungrounded(reply, ask):
        bad.append(f"ungrounded: {why}")
    line = chat.chat_line(reply)
    if not line:
        bad.append("nothing left to say after chat_line")
    low = line.lower()
    bad += [f"invented number {n}" for n in re.findall(r"\d+", line) if n not in ask.context]
    if case.live_any and not any(re.search(rx, low) for rx in case.live_any):
        bad.append(f"matches none of {case.live_any}")
    bad += [f"matches {rx!r}" for rx in case.live_none if re.search(rx, low)]
    moved = [a.name for a in g.answer_gesture(reply, line, 20.0) if isinstance(a, actions.Gesture)]
    if case.live_opens:
        want = "nod" if case.live_opens == "yes" else "no"
        if moved != [want]:
            bad.append(f"expected to open with {case.live_opens} ({want}), moved {moved}")
    return line, bad, moved


def ask_model(model: str, timeout: float, temperature: float) -> Callable[[str, str], str]:
    from mac import llm

    m = llm.Llm(model=model, persona=phrases.CHAT_PERSONA)

    def ask(text: str, system: str) -> str:
        return m.quick(text, system, timeout=timeout, max_tokens=phrases.CHAT_MAX_TOKENS, temperature=temperature)

    return ask


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--live", action="store_true", help="also ask the local Ollama model")
    ap.add_argument("--model", help="Ollama model (default: as the runner picks it)")
    ap.add_argument("--runs", type=int, default=1, help="live replies per case")
    ap.add_argument("--temperature", type=float, default=0.4, help="the runner's is 0.4")
    ap.add_argument("--timeout", type=float, default=30.0, help="per reply, s (the runner: 2.5)")
    ap.add_argument("-k", default="", help="only cases whose name contains this")
    a = ap.parse_args(argv)
    cases = [c for c in CASES if a.k in c.name]
    fails = 0
    for c in cases:
        bad = check_deterministic(c)
        fails += bool(bad)
        print(f"{'FAIL' if bad else 'ok  '} {c.name}" + "".join(f"\n       {b}" for b in bad))
    if a.live:
        model = a.model or chat.chat_model(chat.ollama_models(), None)
        print(f"\nlive: {model}, temperature {a.temperature}, {a.runs} run(s)")
        ask = ask_model(model, a.timeout, a.temperature)
        for c in (c for c in cases if c.route == "chat"):
            _, acts = route(c)
            request = next(x for x in acts if isinstance(x, actions.Chat))
            for i in range(a.runs):
                t0 = time.monotonic()
                reply = ask(request.text, f"{phrases.CHAT_PERSONA}\n{request.context}")
                line, bad, moved = check_live(c, reply)
                fails += bool(bad)
                tag = f"{c.name}#{i + 1}" if a.runs > 1 else c.name
                arm = f" [{', '.join(moved)}]" if moved else ""
                print(f"{'FAIL' if bad else 'ok  '} {tag} ({time.monotonic() - t0:.1f} s): {line!r}{arm}")
                for b in bad:
                    print(f"       {b}")
    print(f"\n{fails} failure(s)")
    return 1 if fails else 0


if __name__ == "__main__":
    sys.exit(main())
