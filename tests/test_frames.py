from core import frames as f


def test_round_trip():
    for xy in [(0.3, -0.22), (-0.1, 0.4), (0.0, 0.0)]:
        assert f.base_link_to_pendant(*f.pendant_to_base_link(*xy)) == xy


def test_negates_x_and_y_but_not_z():
    assert f.pendant_to_base_link(0.25, -0.20) == (-0.25, 0.20)
    assert f.pose_pendant_to_base_link(0.25, -0.20, 0.35) == (-0.25, 0.20, 0.35)


def test_matches_measured_home_pose():
    """Home on URSim: pendant (0.000, -0.223), base_link (0.000, +0.223)."""
    x, y = f.pendant_to_base_link(0.000, -0.2232)
    assert abs(x - 0.0) < 1e-9
    assert abs(y - 0.2232) < 1e-9


def test_wall_direction_is_recorded_in_both_frames():
    # The wall probe was done in the pendant frame; base_link is the opposite.
    assert f.WALL_DIRECTION_PENDANT == "+Y"
    assert f.WALL_DIRECTION_BASE_LINK == "-Y"
    assert f.MAT_DIRECTION_BASE_LINK == "+Y"
