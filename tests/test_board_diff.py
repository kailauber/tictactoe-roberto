from core.board_diff import Anomaly, diff_board


def test_relocation_reports_the_destination_only_with_camera_evidence() -> None:
    before, after = ["O", ""] + [""] * 7, ["", "O"] + [""] * 7
    assert diff_board(before, after).cells == (0, 1)
    assert diff_board(before, after, simulation_fallback=True).cells == (0,)


def test_simultaneous_removal_and_addition_keep_their_original_priority() -> None:
    before, after = ["X", ""] + [""] * 7, ["", "O"] + [""] * 7
    assert diff_board(before, after).kind == Anomaly.REMOVED_OWN_PIECE
    assert diff_board(before, after, simulation_fallback=True).kind == Anomaly.ROBOT_PIECE_ADDED
