"""Fixes from the 2026-12-09 lab: the board moved under a running motion,
a placement that failed after its release, start-up with cubes on the cells,
a tidy-up cube already taken off by hand, and a chat line naming cells where
the person has no piece."""

from __future__ import annotations

from types import SimpleNamespace

from game import actions, phrases, roberto_game
from runner_fakes import Drive, _eye_runner, _tick


class _Watch:
    def __init__(self, last: tuple[int, int]) -> None:
        self.last = last


def _moving_runner(last: tuple[int, int]):
    run, hub, eye, arm, t = _eye_runner()
    eye.watch = _Watch(last)
    run.run_actions(run.game.new_game(t[0]))
    _tick(run, t, 6)
    eye.board[4] = "X"
    _tick(run, t, 1)
    assert run.moving() and run.game.busy == "place"
    return run, hub, eye, arm, t


def test_the_board_moved_under_a_placement_halts_it() -> None:
    run, hub, eye, arm, t = _moving_runner((0, 3))  # three cards off pose, none in place
    eye.board_moved = True
    _tick(run, t, 1)
    run.worker.join(3.0)
    _tick(run, t, 1)
    assert arm.stop.is_set() and run.game.phase == "fault"
    assert phrases.BOARD_MOVED_HALT_LINE in [text for _, text, _ in hub.lines]


def test_cards_hidden_by_the_arm_never_halt_it() -> None:
    """Moved with cards still in place in this frame (the arm over two of
    them, or a bad corner fit): no halt; the placement runs to its end."""
    run, hub, eye, arm, t = _moving_runner((2, 2))
    eye.board_moved = True
    _tick(run, t, 2)
    assert not arm.stop.is_set() and run.moving()
    arm.stop.set()
    run.worker.join(3.0)


def test_a_place_that_failed_after_the_release_records_the_cube() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    g = d.g
    g.board = ["X", "", "", "", "", "", "", "", ""]
    g.phase, g.busy, g.pending = "robot", "place", 4
    why = f"{phrases.PROTECTIVE_WHY}: unlock it on the pendant, then Reset arm (home: refused)"
    acts = g.on_arm_done(actions.ArmResult("place", False, why, cell=4, holding=False, released=True), 10.0)
    assert g.board[4] == roberto_game.ROBOT and g.pending is None and g.phase == "fault"
    assert phrases.PROTECTIVE_LINE in [a.text for a in acts if isinstance(a, actions.Say)]
    g.on_arm_done(actions.ArmResult("retreat", True), 20.0)  # Reset arm
    assert g.phase == "human"  # his move is done: the person's turn, no second placement


def test_a_place_that_failed_before_the_release_is_tried_again() -> None:
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    g = d.g
    g.board = ["X", "", "", "", "", "", "", "", ""]
    g.phase, g.busy, g.pending = "robot", "place", 4
    g.on_arm_done(actions.ArmResult("place", False, "did not arrive", cell=4, holding=True, released=False), 10.0)
    assert g.board[4] == "" and g.pending == 4


def test_cubes_on_the_cells_at_start_up_wait_for_a_clear_board() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares = [True] * 5
    acts = g.wait_for_clear_board([8, 7], 1.0)
    assert not [a for a in acts if isinstance(a, actions.Say)]  # the first stable frame decides
    assert g.phase == "idle" and g._wait_clear
    out = g.on_vision(["", "", "", "", "", "", "", "X", "X"], True, True, 2.0)  # red only: no game over them
    assert [a.text for a in out if isinstance(a, actions.Say)] == [
        phrases.START_CLEAR_LINE.format(cells="bottom middle and bottom right")
    ]
    assert g.on_vision([""] * 9, True, True, 4.0) == [] and g.phase == "idle"  # not against the stale reference
    g.wait_ref = False  # the Runner took a fresh, still reference
    out = g.on_vision([""] * 9, True, True, 5.0)
    assert g.phase == "human" and any(isinstance(a, actions.Say) for a in out)


def test_tidy_up_skips_a_cube_already_taken_off_by_hand() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares, g.free_squares = [False, False, True, True, True], [0, 1]
    g.board = ["O", "", "", "", "O", "", "", "X", "X"]
    g.phase, g.winner = "over", roberto_game.HUMAN
    g.observed = g.seen = ["O", "", "", "", "O", "", "", "X", "X"]
    acts = g.new_game(1.0)
    assert [a.cell for a in acts if isinstance(a, actions.ClearCube)] == [0]
    g.on_arm_done(actions.ArmResult("clear", True, cell=0, square=0), 30.0)
    g.observed = g.seen = ["", "", "", "", "", "", "", "X", "X"]  # the person took cell 4's cube
    g._clear_wait = False
    acts = g.tick(31.0)
    assert not [a for a in acts if isinstance(a, actions.ClearCube)]
    assert any(isinstance(a, actions.Log) and "already off the board" in a.text for a in acts)


def test_a_chat_line_naming_cells_without_the_persons_pieces_is_not_said() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "human", ["", "", "", "", "O", "", "", "X", "X"]
    ask = actions.Chat("x", "c")
    assert "top middle" in g.ungrounded("Sir, you have two in a row, top middle and bottom middle.", ask)
    assert g.ungrounded("Sir, you have two in a row, bottom middle and bottom right.", ask) == ""
    assert "where Roberto has no piece" in g.ungrounded("My cube on the top left is safe.", ask)
    assert g.ungrounded("My cube on the centre is safe.", ask) == ""


def test_startup_wait_needs_no_camera_attribute() -> None:
    """main(): reset_occupied read with getattr (a fake camera has none)."""
    assert list(getattr(SimpleNamespace(), "reset_occupied", []) or []) == []


def test_a_failure_after_the_winning_release_ends_the_game_at_reset() -> None:
    """the recorded cube wins: after Reset arm the game is over, no stall."""
    d = Drive(roberto_game.RobertoGame(quiet=True))
    d.start()
    g = d.g
    g.board = ["O", "O", "", "X", "X", "", "", "", "X"]
    g.phase, g.busy, g.pending = "robot", "place", 2
    why = f"{phrases.PROTECTIVE_WHY}: unlock it on the pendant, then Reset arm (home: refused)"
    g.on_arm_done(actions.ArmResult("place", False, why, cell=2, holding=False, released=True), 10.0)
    g.on_arm_done(actions.ArmResult("retreat", True), 20.0)
    assert g.phase == "over" and g.winner == roberto_game.ROBOT


def test_claims_about_both_sides_or_a_tip_are_not_checked_as_pieces() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "human", ["X", "", "", "", "O", "", "", "", ""]
    ask = actions.Chat("x", "c")
    assert g.ungrounded("You have the top left and I have the centre.", ask) == ""
    assert g.ungrounded("You have to block the top right.", ask) == ""


def test_a_startup_refusal_without_named_cells_still_waits() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    assert not [a for a in g.wait_for_clear_board([-1], 1.0) if isinstance(a, actions.Say)]
    acts = g.tick(1.0 + phrases.STARTUP_LOOK_S)  # no stable frame came: asked anyway
    assert [a.text for a in acts if isinstance(a, actions.Say)] == [phrases.START_CLEAR_ANY_LINE]
    assert g._wait_clear


def test_his_black_cubes_at_start_up_are_tidied_by_the_arm() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares, g.free_squares = [False] * 5, [0, 1, 2, 3, 4]
    g.wait_for_clear_board([4, 7, 8], 1.0)
    board = ["", "", "", "", "O", "", "", "O", "X"]
    assert g.on_vision(board, True, True, 1.6) == [] and g.phase == "idle"  # one frame is not enough
    out = g.on_vision(board, True, True, 2.0)
    assert [a.text for a in out if isinstance(a, actions.Say)] == [phrases.CLEAR_MINE_LINE]
    assert g.phase == "clearing" and not [a for a in out if isinstance(a, actions.ClearCube)]  # a fresh frame first
    out = g.on_vision(board, True, False, 2.4) + g.tick(2.4)
    assert [(a.cell, a.square) for a in out if isinstance(a, actions.ClearCube)] == [(4, 0)]
    g.on_arm_done(actions.ArmResult("clear", True, cell=4, square=0, parked=True), 5.0)
    out = g.on_vision(["", "", "", "", "", "", "", "O", "X"], True, False, 5.4) + g.tick(5.4)
    assert [(a.cell, a.square) for a in out if isinstance(a, actions.ClearCube)] == [(7, 1)]
    g.on_arm_done(actions.ArmResult("clear", True, cell=7, square=1), 8.0)
    out = g.on_vision(["", "", "", "", "", "", "", "", "X"], True, True, 8.4) + g.tick(8.4)
    assert g.phase == "idle" and g.wait_ref  # the red one off by hand, then a fresh reference
    assert [a for a in out if isinstance(a, actions.Say)]  # and the person is asked for it
    assert g.on_vision([""] * 9, True, True, 9.0) == [] and g.phase == "idle"  # no stale start-up look


def test_a_start_up_cell_that_turns_red_is_left_to_the_person() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares, g.free_squares = [False] * 5, [0, 1, 2, 3, 4]
    g.wait_for_clear_board([4, 7], 1.0)
    board = ["", "", "", "", "O", "", "", "O", ""]
    g.on_vision(board, True, True, 1.6)
    g.on_vision(board, True, True, 2.0)
    assert g.phase == "clearing"
    out = g.on_vision(["", "", "", "", "X", "", "", "O", ""], True, True, 2.4) + g.tick(2.4)
    assert [(a.cell, a.square) for a in out if isinstance(a, actions.ClearCube)] == [(7, 0)]
    assert any(isinstance(a, actions.Log) and "cell 4: reads X now" in a.text for a in out)
    c, _ = g.recheck_clear(actions.ClearCube(7, 0), 2.6)
    assert c is not None
    g.observed[7] = "X"  # swapped for a red one just before the clear starts
    c, acts = g.recheck_clear(actions.ClearCube(7, 0), 2.8)
    assert c is None and any(isinstance(a, actions.Log) and "cell 7: reads X now" in a.text for a in acts)


def test_no_arm_start_up_still_asks_at_once() -> None:
    g = roberto_game.RobertoGame(quiet=True, hand_placed=True)
    acts = g.wait_for_clear_board([4], 1.0)
    assert [a.text for a in acts if isinstance(a, actions.Say)] == [phrases.START_CLEAR_LINE.format(cells="centre")]


def test_the_board_moved_under_a_clear_halts_it() -> None:
    run, hub, eye, arm, t = _eye_runner()
    eye.watch = _Watch((0, 2))
    run.game.busy = "clear"
    run.worker = __import__("threading").Thread(target=lambda: arm.stop.wait(3.0))
    run.worker.start()
    run._board_moved_halt(True)
    run.worker.join(3.0)
    assert arm.stop.is_set()


def test_a_cube_the_camera_never_saw_is_still_cleared() -> None:
    """Lab 2026-12-11: cell 2 trusted ("camera does not see my cube"), then
    skipped as "already off the board" while tidying; the cube stayed."""
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares, g.free_squares = [False] * 5, [0, 1, 2, 3, 4]
    g.board = ["X", "", "O", "", "O", "", "O", "X", "X"]
    g.phase, g.winner = "over", roberto_game.ROBOT
    g._unseen = 2
    cam = ["X", "", "", "", "O", "", "O", "X", "X"]  # cell 2's cube not seen
    g.observed = g._view(cam)
    g.seen = list(g.observed)
    acts = g.new_game(1.0)
    assert [a.cell for a in acts if isinstance(a, actions.ClearCube)] == [2]  # not skipped
    c, _ = g.recheck_clear(actions.ClearCube(2, 0), 1.5)
    assert c is not None and c.cell == 2  # not dropped for the empty reading either
    g.on_arm_done(actions.ArmResult("clear", True, cell=2, square=0), 20.0)
    g.observed = g.seen = list(cam)
    g._clear_wait = False
    assert [a.cell for a in g.tick(21.0) if isinstance(a, actions.ClearCube)] == [4]


def test_a_cell_seen_empty_is_still_skipped_when_it_was_seen_before() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.staged_squares, g.free_squares = [False] * 5, [0, 1, 2, 3, 4]
    g.board = ["X", "", "O", "", "O", "", "O", "X", "X"]
    g.phase, g.winner = "over", roberto_game.ROBOT
    g.observed = g.seen = list(g.board)
    g.new_game(1.0)
    g.on_arm_done(actions.ArmResult("clear", True, cell=2, square=0), 20.0)
    g.observed = g.seen = ["X", "", "", "", "", "", "O", "X", "X"]  # cell 4 taken off by hand
    g._clear_wait = False
    acts = g.tick(21.0)
    assert any(isinstance(a, actions.Log) and "cell 4: already off the board" in a.text for a in acts)

def _halted_by_board(resume: bool):
    run, hub, eye, arm, t = _moving_runner((0, 3))
    run.board_resume = resume
    seq = [0]

    def stamp() -> tuple[int, float]:
        seq[0] += 1
        return seq[0], t[0]

    run.grab_stamp = stamp
    eye.board_moved = True
    _tick(run, t, 1)
    run.worker.join(3.0)
    _tick(run, t, 1)
    assert run.game.arm == "halted"
    return run, hub, eye, arm, t


def _back(eye) -> None:
    eye.board_moved = False
    eye.watch.last = (4, 0)


def _said_resume(hub) -> bool:
    return phrases.BOARD_RESUME_LINE in [text for _, text, _ in hub.lines]


def test_board_moved_resume_resets_the_arm_once_the_board_is_back() -> None:
    run, hub, eye, arm, t = _halted_by_board(True)
    assert phrases.BOARD_MOVED_RESUME_HALT_LINE in [text for _, text, _ in hub.lines]
    _tick(run, t, 10)
    assert run.game.arm == "halted" and not _said_resume(hub)  # still moved: he waits
    _back(eye)
    _tick(run, t, 13)
    assert _said_resume(hub)
    assert run.game.busy == "retreat" or run.game.arm != "halted"


def test_board_moved_resume_waits_for_an_open_palm() -> None:
    run, hub, eye, arm, t = _halted_by_board(True)
    _back(eye)
    run.game.palm_hold = True
    _tick(run, t, 20)
    assert run.game.arm == "halted" and not _said_resume(hub)


def test_board_moved_resume_needs_the_cards_seen_in_place() -> None:
    run, hub, eye, arm, t = _halted_by_board(True)
    eye.board_moved = False
    eye.watch.last = (1, 0)  # cards hidden: no verdict, moved keeps its old value
    _tick(run, t, 20)
    assert not _said_resume(hub)


def test_board_moved_resume_restarts_after_a_camera_gap() -> None:
    run, hub, eye, arm, t = _halted_by_board(True)
    _back(eye)
    _tick(run, t, 2)
    t[0] += 3.0  # no frames for 3 s
    _tick(run, t, 1)
    assert not _said_resume(hub)


def test_board_moved_resume_is_dropped_by_another_halt_request() -> None:
    run, hub, eye, arm, t = _halted_by_board(True)
    run._halt_for(actions.Halt("open palm", "Okay, stopping."))
    _back(eye)
    _tick(run, t, 20)
    assert not _said_resume(hub)


def test_board_moved_resume_is_dropped_by_a_manual_reset() -> None:
    run, hub, eye, arm, t = _halted_by_board(True)
    run.run_actions(run.game.on_command({"cmd": "reset_arm"}, t[0]))
    _tick(run, t, 1)
    assert not run._resume_pending
    run.worker.join(3.0)


def test_without_board_moved_resume_reset_arm_stays_manual() -> None:
    run, hub, eye, arm, t = _halted_by_board(False)
    assert phrases.BOARD_MOVED_HALT_LINE in [text for _, text, _ in hub.lines]
    _back(eye)
    _tick(run, t, 20)
    assert run.game.arm == "halted"


def test_board_moved_resume_needs_a_capture_stamp() -> None:
    run, hub, eye, arm, t = _halted_by_board(True)
    run.grab_stamp = lambda: None
    _back(eye)
    _tick(run, t, 20)
    assert not _said_resume(hub)


def test_board_moved_resume_ignores_cached_frames() -> None:
    run, hub, eye, arm, t = _halted_by_board(True)
    run.grab_stamp = lambda: (999, 1.0)
    _back(eye)
    _tick(run, t, 20)
    assert not _said_resume(hub)


def test_board_moved_resume_measures_gaps_in_capture_time() -> None:
    run, hub, eye, arm, t = _halted_by_board(True)
    seq, cap = [1000], [t[0]]

    def stamp() -> tuple[int, float]:
        seq[0] += 1
        cap[0] += 0.65  # captures 0.65 s apart, processed every 0.2 s
        return seq[0], cap[0]

    run.grab_stamp = stamp
    _back(eye)
    _tick(run, t, 20)
    assert not _said_resume(hub)
