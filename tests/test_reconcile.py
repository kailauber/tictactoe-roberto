"""Reconciling camera readings with the believed board.

The robot must never place a token because of one bad frame, and must never
silently accept a board that cannot have arisen from legal play.
"""

from __future__ import annotations

from core.reconcile import BoardTracker, Reading, Verdict, compare

E = ""


def b(*cells: str) -> list[str]:
    out = list(cells) + [E] * (9 - len(cells))
    return out[:9]


# --- compare ------------------------------------------------------------


def test_identical_boards_are_unchanged() -> None:
    assert compare(b(), b(), "X", "O").verdict is Verdict.UNCHANGED


def test_one_new_human_token_is_a_move() -> None:
    r = compare(b(), b(E, E, E, E, "X"), "X", "O")
    assert r.verdict is Verdict.HUMAN_MOVED
    assert r.cell == 4
    assert r.actionable


def test_our_own_token_is_recognised_not_treated_as_a_move() -> None:
    r = compare(b(), b("O"), "X", "O")
    assert r.verdict is Verdict.ROBOT_MOVED
    assert not r.actionable


def test_two_new_tokens_are_refused() -> None:
    r = compare(b(), b("X", "X"), "X", "O")
    assert r.verdict is Verdict.TOO_MANY
    assert "just one" in r.speech
    assert not r.actionable


def test_a_removed_token_is_reported() -> None:
    r = compare(b("X"), b(), "X", "O")
    assert r.verdict is Verdict.REMOVED
    assert "missing" in r.speech


def test_a_changed_token_is_reported() -> None:
    r = compare(b("X"), b("O"), "X", "O")
    assert r.verdict is Verdict.CHANGED
    assert "changed colour" in r.speech


def test_unreadable_board_is_confused() -> None:
    assert compare(b(), ["?"] * 9, "X", "O").verdict is Verdict.CONFUSED
    assert compare(b(), ["X"] * 8, "X", "O").verdict is Verdict.CONFUSED


def test_nothing_is_actionable_except_a_human_move() -> None:
    """The one gate that protects the arm: only a clean human move acts."""
    cases = [
        compare(b("X"), b(), "X", "O"),
        compare(b("X"), b("O"), "X", "O"),
        compare(b(), b("X", "X"), "X", "O"),
        compare(b(), ["?"] * 9, "X", "O"),
        compare(b(), b(), "X", "O"),
    ]
    assert not any(c.actionable for c in cases)


# --- tracker ------------------------------------------------------------


def test_a_single_frame_never_acts() -> None:
    t = BoardTracker(agree=3)
    assert t.update(Reading(b(E, E, E, E, "X"))) is None


def test_agreement_across_frames_accepts_the_move() -> None:
    t = BoardTracker(agree=3)
    seen = b(E, E, E, E, "X")
    assert t.update(Reading(seen)) is None
    assert t.update(Reading(seen)) is None
    r = t.update(Reading(seen))
    assert r is not None
    assert r.verdict is Verdict.HUMAN_MOVED
    assert r.cell == 4
    assert t.accepted == seen


def test_a_flickering_reading_never_accumulates() -> None:
    """A hand moving over the board produces different frames each time."""
    t = BoardTracker(agree=3)
    for seen in (b(E, E, E, E, "X"), b("X"), b(E, E, "X"), b(E, E, E, E, "X"), b("X")):
        assert t.update(Reading(seen)) is None


def test_occluded_frames_are_ignored_and_reset() -> None:
    t = BoardTracker(agree=2)
    seen = b(E, E, E, E, "X")
    t.update(Reading(seen))
    assert t.update(Reading(seen, occluded=True)) is None
    assert t.update(Reading(seen)) is None, "count restarted"
    assert t.update(Reading(seen)) is not None


def test_low_confidence_frames_are_ignored() -> None:
    t = BoardTracker(agree=2, min_confidence=0.6)
    seen = b(E, E, E, E, "X")
    assert t.update(Reading(seen, confidence=0.2)) is None
    assert t.update(Reading(seen, confidence=0.2)) is None


def test_an_accepted_move_is_not_reported_twice() -> None:
    t = BoardTracker(agree=2)
    seen = b(E, E, E, E, "X")
    t.update(Reading(seen))
    assert t.update(Reading(seen)) is not None
    assert t.update(Reading(seen)) is None
    assert t.update(Reading(seen)) is None


def test_sync_adopts_the_robots_own_move() -> None:
    t = BoardTracker(agree=2)
    after = b(E, E, E, E, "X", E, "O")
    t.sync(after)
    assert t.update(Reading(after)) is None, "already known"


def test_reset_clears_everything() -> None:
    t = BoardTracker(agree=2)
    t.sync(b("X", "O"))
    t.reset()
    assert t.accepted == [E] * 9


def test_tampering_is_surfaced_not_silently_accepted() -> None:
    t = BoardTracker(agree=2)
    t.sync(b("X"))
    removed = b()
    t.update(Reading(removed))
    r = t.update(Reading(removed))
    assert r is not None
    assert r.verdict is Verdict.REMOVED
    assert t.accepted == b("X"), "board of record must not follow tampering"


def test_full_physical_game_sequence() -> None:
    """Human and robot alternate; the tracker follows without false moves."""
    t = BoardTracker(agree=2)
    board = [E] * 9
    for human_cell, robot_cell in ((4, 0), (2, 6), (5, 3)):
        board = list(board)
        board[human_cell] = "X"
        assert t.update(Reading(board)) is None
        r = t.update(Reading(board))
        assert r is not None and r.verdict is Verdict.HUMAN_MOVED
        assert r.cell == human_cell

        board = list(board)
        board[robot_cell] = "O"
        t.sync(board)
        assert t.update(Reading(board)) is None
