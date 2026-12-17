"""One turn through the real lab code against the fake arm and rendered cameras.

The whole scripted game, with every fault, runs in scripts/check.sh as its own
step (scripts/sim_game.py).
"""

from __future__ import annotations

from pathlib import Path

from sim import harness

from core import loop


def test_one_turn_lands_the_robots_cube_where_the_rules_put_it(tmp_path: Path) -> None:
    sim = harness.Sim(tmp_path, seed=4)
    try:
        g = sim.game
        sim.wait(12)
        sim.say("new game")
        sim.run_until(lambda: g.phase is loop.Phase.HUMAN)
        sim.reach_and_place(4)
        sim.run_until(
            lambda: len(g.session.history) == 2 and g.phase is loop.Phase.HUMAN, 90
        )
    finally:
        sim.close()
    assert harness.physical_board(sim.world) == g.session.board
    assert harness.audit(sim, full=False) == []
    assert "Your turn." in sim.transcript
    assert any("set_target_payload(1.000" in p for p in sim.fake.programs)


def test_marks_by_turn_when_no_classifier_is_trained(tmp_path: Path) -> None:
    sim = harness.Sim(tmp_path, seed=5, model=False)
    try:
        g = sim.game
        sim.wait(12)
        sim.say("new game")
        sim.run_until(lambda: g.phase is loop.Phase.HUMAN)
        sim.reach_and_place(0)
        sim.run_until(
            lambda: len(g.session.history) == 2 and g.phase is loop.Phase.HUMAN, 90
        )
    finally:
        sim.close()
    assert harness.physical_board(sim.world) == g.session.board


def test_the_sim_board_draws_the_cards_of_the_sheet_in_use(monkeypatch) -> None:
    """The rendered board carries the HRI_BOARD sheet's cards (v2 60 mm,
    casino 27 mm), so --sim reads either sheet at the true pose."""
    import numpy as np
    from hri_tictactoe.board_find import find_board
    from sim import scene

    for sheet in ("v2", "casino"):
        monkeypatch.setenv("HRI_BOARD", sheet)
        world = scene.World()
        fix = find_board(world.micro(), scene.K, scene.DIST)
        assert fix is not None and fix.markers == (0, 1, 2, 3), sheet
        truth = np.linalg.inv(scene.CAM) @ world.board
        assert np.allclose(fix.t_cam_board[:3, 3], truth[:3, 3], atol=0.003), sheet
