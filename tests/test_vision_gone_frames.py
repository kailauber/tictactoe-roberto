"""infra/game/vision_state.py: a piece on record must read empty GONE_FRAMES
in a row before its cell flips (casino felt, 2026-12-05); new pieces keep the
short debounce. Pure: no frames."""

from __future__ import annotations

from game import vision_state as VS  # noqa: N812


def _flip_after(d: VS._Debounce, raws: list[str], known: str) -> int | None:
    for i, r in enumerate(raws, 1):
        d.step(r, VS.debounce_need(r, d.mark, known, d.debounce))
        if d.mark == r and r != VS.OCCUPIED:
            return i
    return None


def test_a_cube_on_record_survives_short_empty_flicker() -> None:
    d = VS._Debounce(VS.OCCUPIED, 3)
    flicker = [VS.EMPTY] * 5 + [VS.OCCUPIED] + [VS.EMPTY] * 4 + [VS.OCCUPIED]
    assert _flip_after(d, flicker, known="O") is None and d.mark == VS.OCCUPIED


def test_a_cube_really_taken_away_still_flips_after_gone_frames() -> None:
    d = VS._Debounce(VS.OCCUPIED, 3)
    assert _flip_after(d, [VS.EMPTY] * 20, known="O") == VS.GONE_FRAMES


def test_new_pieces_and_cells_without_a_record_keep_the_short_debounce() -> None:
    assert VS.debounce_need(VS.OCCUPIED, VS.EMPTY, "", 3) == 3  # a cube put down
    assert VS.debounce_need(VS.EMPTY, VS.OCCUPIED, "", 3) == 3  # nothing on record: a ghost goes fast
    assert VS.debounce_need(VS.EMPTY, VS.OCCUPIED, "X", 3) == VS.GONE_FRAMES


def test_a_cell_roberto_cleared_himself_has_no_piece_on_record() -> None:
    from game import actions, roberto_game

    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.busy = "clearing", "clear"
    g._clear_cells, g._clear_marks = [4, 0], ["O", "", "", "", "O", "", "", "", "X"]
    g.on_arm_done(actions.ArmResult("clear", True, cell=4, square=1), 0.0)
    assert g.expected_board()[4] == VS.EMPTY and g.expected_board()[0] == "O"  # the camera flips 4 at once
