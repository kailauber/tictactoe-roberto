#!/usr/bin/env python3
"""Play one whole game against the fake arm and the rendered cameras.

    scripts/sim_game.py [--quiet] [--seed N]

No hardware, nothing leaves this machine. The person is scripted and makes
trouble on cue (infra/sim/harness.py): a hand over the board, two tokens at
once, a square named aloud that is not the one used, a hand over the board
while the arm moves, the social camera going quiet and the person leaning in
while the arm carries (it must go on), "stop" and "continue". The board is
taped down: a slide is not played (play.py keeps lab.json's targets).
Exits non-zero if the game does not end with the table matching the board of
record and every check below holding.
"""

from __future__ import annotations

import argparse
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "infra"), str(ROOT / "infra/tools")]

from sim import harness  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--quiet", action="store_true")
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    t0 = time.monotonic()
    log: list[str] = []

    def note(line: str) -> None:
        log.append(line)
        if not a.quiet:
            print(line)

    with tempfile.TemporaryDirectory() as tmp:
        sim = harness.Sim(Path(tmp), seed=a.seed, log=note)
        try:
            harness.full_game(sim)
        except TimeoutError as e:
            # Quiet or not, a stuck game shows what led up to it.
            print("\n".join(log[-40:]))
            print(f"game {sim.game.status()}")
            print(
                f"eye: fix {sim.eye.last_fix is not None}, shift {sim.eye._last_kind}"
            )
            print(f"table {harness.physical_board(sim.world)}")
            raise SystemExit(f"FAIL stuck: {e}") from e
        finally:
            sim.close()
        bad = harness.audit(sim)
    if not a.quiet:
        print("\n".join(f"  {t}" for t in sim.transcript))
    moves = len(sim.game.session.history)
    print(
        f"sim game: {moves} moves, {sim.runner.halts} halts, "
        f"{len(sim.fake.programs)} programs, {time.monotonic() - t0:.0f} s"
    )
    for b in bad:
        print(f"FAIL {b}")
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
