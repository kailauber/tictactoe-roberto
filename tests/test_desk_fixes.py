"""Desk fixes after the 2026-12-09 lab: --board-at-lab on a slid sheet, the
staging squares' start-up reference carried to the board's place, and
claims in chat lines grounded per sentence."""

from __future__ import annotations

from pathlib import Path

import pytest
from game import actions, board_start, cli, roberto_game
from runner_fakes import _pose
from test_runner_motion_style import _lifted

# --board-at-lab on a slid sheet


def test_board_at_lab_refuses_a_sheet_that_only_slid(tmp_path: Path) -> None:
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose())
    with pytest.raises(SystemExit) as e:
        board_start.board_start(_pose(0.057), path, follow=True, at_lab=True)
    assert "the sheet slid" in str(e.value) and "--board-checked" in str(e.value)
    assert board_start.load_board_follow(path)["lab_pose"] == _pose()  # untouched
    bs = board_start.board_start(_pose(0.057), path, follow=True, at_lab=True, checked=True)
    assert bs.t_lab == _pose(0.057)


@pytest.mark.parametrize(("dz", "tilt"), [(0.099, 10.5), (0.0, 3.0), (0.006, 0.0)])
def test_board_at_lab_after_a_moved_camera_needs_the_arm_check(tmp_path: Path, dz: float, tilt: float) -> None:
    """A re-mounted or bumped camera (lab 2026-12-09 morning: 10.5 deg, +99
    mm; and every session after packing up) is no proof the sheet is under
    the arm: --board-at-lab refuses until --board-checked (place.py check)."""
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose())
    with pytest.raises(SystemExit, match="the camera was moved or re-mounted.*--board-checked"):
        board_start.board_start(_lifted(0.02, dz, tilt), path, follow=True, at_lab=True)
    bs = board_start.board_start(_lifted(0.02, dz, tilt), path, follow=True, at_lab=True, checked=True)
    assert "--board-at-lab" in bs.note


def test_board_at_lab_on_its_place_or_with_no_file_is_taken(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    path = tmp_path / "board_follow.json"
    assert "--board-at-lab" in board_start.board_start(_pose(0.03), path, follow=True, at_lab=True).note  # no file
    assert "--board-at-lab" in board_start.board_start(_pose(0.0305), path, follow=True, at_lab=True).note  # within 2 mm
    monkeypatch.setenv("HRI_BOARD", "casino")  # a new sheet: under the arm only after place.py check
    with pytest.raises(SystemExit, match="a new sheet"):
        board_start.board_start(_pose(0.06), path, follow=True, at_lab=True)
    assert "--board-at-lab" in board_start.board_start(_pose(0.06), path, follow=True, at_lab=True, checked=True).note


def test_board_checked_needs_board_at_lab() -> None:
    with pytest.raises(SystemExit, match="goes with --board-at-lab"):
        cli.main(["--no-arm", "--board-checked"])


# the staging squares' start-up reference


def _carry(img, k, dist, a, b):
    return ("carried", img, a, b)


def test_a_reference_taken_elsewhere_is_carried_to_the_board_now() -> None:
    img = object()
    out, note = board_start.staging_reference(img, None, None, _pose(0.03), lambda *_: _pose(), _carry)
    assert out == ("carried", img, _pose(), _pose(0.03)) and "carried to it" in note
    assert "retake" not in note
    with pytest.raises(SystemExit, match="limit 50 mm"):
        board_start.staging_reference(img, None, None, _pose(0.06), lambda *_: _pose(), _carry)


def test_a_reference_taken_here_is_used_as_it_is_one_without_cards_refuses() -> None:
    img = object()
    out, note = board_start.staging_reference(img, None, None, _pose(0.001), lambda *_: _pose(), _carry)
    assert out is img and "taken at the board's place now" in note
    with pytest.raises(SystemExit, match="retake it"):
        board_start.staging_reference(img, None, None, _pose(), lambda *_: None, _carry)


# claims, sentence by sentence


def test_a_claim_with_a_tip_is_still_checked() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "human", ["", "", "", "", "O", "", "", "X", "X"]
    ask = actions.Chat("x", "c")
    line = "You have the top middle and bottom middle, so I should block the top left."
    assert "top middle" in g.ungrounded(line, ask)
    ok = "You have the bottom middle and bottom right, so maybe take the bottom left next?"
    assert g.ungrounded(ok, ask) == ""  # the claim's own cells are no taken-cell suggestion
    assert "bottom right, which is taken" in g.ungrounded("Maybe try the bottom right?", ask)


def test_cells_called_a_row_must_share_a_line() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "human", ["X", "", "", "", "O", "", "", "X", ""]
    ask = actions.Chat("x", "c")
    assert "a row" in g.ungrounded("You have two in a row, top left and bottom middle.", ask)
    g.board = ["X", "", "", "X", "O", "", "", "", ""]
    assert g.ungrounded("You have two in a row, top left and middle left.", ask) == ""


def test_a_row_claim_with_one_more_cell_is_grounded() -> None:
    """two of the named cells share a line: a true claim."""
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "human", ["X", "", "", "X", "O", "", "", "", "X"]
    line = "You have two in a row, top left and middle left, and the bottom right."
    assert g.ungrounded(line, actions.Chat("x", "c")) == ""


def test_a_sentence_claiming_both_sides_is_no_taken_cell_suggestion() -> None:
    """the claimed cells of a mixed claim are not suggestions."""
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "human", ["X", "", "", "", "O", "", "", "", ""]
    line = "You have the top left and I have the centre, so try the bottom right."
    assert g.ungrounded(line, actions.Chat("x", "c")) == ""
    assert "which is taken" in g.ungrounded("You have the top left and I have the centre, so try the top left.", actions.Chat("x", "c"))


def test_a_tip_between_two_claims_is_still_a_suggestion() -> None:
    """each claim ends at the next suggestion word or claim."""
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.board = "human", ["X", "", "", "", "O", "", "", "", ""]
    line = "You have the top left, so take the top left, and I have the centre."
    assert "which is taken" in g.ungrounded(line, actions.Chat("x", "c"))


def test_a_plain_start_after_a_re_mounted_camera_names_the_re_mount_routine(tmp_path: Path) -> None:
    """Packed up and set up again: the camera's view changed, so a plain start
    says that and what to do, not "put the board back on the tape"."""
    path = tmp_path / "board_follow.json"
    board_start.save_board_follow(path, _pose(), _pose())
    with pytest.raises(SystemExit) as e:
        board_start.board_start(_lifted(0.04, 0.03, 4.0), path, follow=True, at_lab=False)
    msg = str(e.value)
    assert msg.startswith("the camera was moved or re-mounted since the last run")
    assert "check 0, check s1 and check s5" in msg and "--board-at-lab --board-checked" in msg
    assert "README.md#lab-setup" in msg
    with pytest.raises(SystemExit, match="put the board back on the tape"):  # a slid sheet, camera unmoved
        board_start.board_start(_pose(0.04), path, follow=True, at_lab=False)


def test_camera_moved_tells_a_lift_or_tilt_from_a_slide() -> None:
    dz, tilt = board_start.BOARD_SAME_DZ_M, board_start.BOARD_SAME_TILT_DEG
    assert board_start.camera_moved(_pose(), _lifted(0.0, dz + 0.001, 0.0))
    assert board_start.camera_moved(_pose(), _lifted(0.0, 0.0, tilt + 0.5))
    assert not board_start.camera_moved(_pose(), _lifted(0.0, dz - 0.001, tilt - 0.5))
    assert not board_start.camera_moved(_pose(), _pose(0.05))


def test_remount_why_comes_before_the_board_ref_check(tmp_path: Path) -> None:
    """main() asks remount_why before staging_reference: after packing up the
    first refusal is the re-mount routine, not 'retake board_ref.png'."""
    path = tmp_path / "board_follow.json"
    assert board_start.remount_why(_pose(), path, at_lab=False, checked=False) == ""  # no file yet
    board_start.save_board_follow(path, _pose(), _pose())
    moved = _lifted(0.04, 0.03, 4.0)
    assert board_start.remount_why(moved, path, at_lab=False, checked=False).startswith("the camera was moved or re-mounted")
    assert "--board-checked" in board_start.remount_why(moved, path, at_lab=True, checked=False)
    assert board_start.remount_why(moved, path, at_lab=True, checked=True) == ""
    assert board_start.remount_why(_pose(0.04), path, at_lab=False, checked=False) == ""  # a slid sheet: board_start says it
    assert board_start.remount_why(_pose(), path, at_lab=False, checked=False) == ""  # on its place
