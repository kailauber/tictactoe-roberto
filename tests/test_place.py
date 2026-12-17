"""Pick-and-place plans. These command the real arm near the table, so they are strict."""

import math

import pytest

from core import place, ur3e

TABLE = -0.016
SUPPLY = (0.20, -0.25, TABLE)
C0, C2, C6 = (
    (-0.06, -0.26, TABLE + 0.003),
    (0.06, -0.26, TABLE + 0.003),
    (-0.06, -0.38, TABLE + 0.003),
)
ENV = place.Envelope(floor_z=TABLE + 0.003)


def moves(steps: list[place.Step]) -> list[place.Move]:
    return [s for s in steps if isinstance(s, place.Move)]


def all_waypoints(steps: list[place.Step]) -> list[tuple[float, ...]]:
    return [q for m in moves(steps) for q in m.waypoints]


@pytest.mark.parametrize("cell", range(9))
def test_every_cell_plans_inside_the_envelope(cell: int) -> None:
    steps = place.pick_and_place(
        ur3e.HOME_DEG, SUPPLY, place.board_cells(C0, C2, C6)[cell], ENV
    )
    prev = ur3e.HOME_DEG
    for q in all_waypoints(steps):
        assert not place.violations(q, ENV)
        assert not place.path_violations(prev, q, ENV)
        prev = q
    assert max(abs(a - b) for a, b in zip(prev, ur3e.HOME_DEG, strict=True)) < 1e-9


def test_tool_stays_vertical_and_steps_are_small_near_the_table() -> None:
    steps = place.pick_and_place(
        ur3e.HOME_DEG, SUPPLY, place.board_cells(C0, C2, C6)[4], ENV
    )
    for m in moves(steps):
        # The joint-space travel ends each leg from or to home: from home it is
        # the first waypoint, to home the last.
        wps = m.waypoints[1:] if m.label == "down to cube" else m.waypoints
        wps = wps[:-1] if m.label == "home" else wps
        for q in wps:
            assert place.is_vertical(q), m.label
        for a, b in zip(wps, wps[1:], strict=False):
            assert (
                max(abs(x - y) for x, y in zip(a, b, strict=True)) <= place.MAX_STEP_DEG
            )


def test_grasp_and_release_heights() -> None:
    cell = place.board_cells(C0, C2, C6)[4]
    steps = place.pick_and_place(ur3e.HOME_DEG, SUPPLY, cell, ENV)
    by = {m.label: m for m in moves(steps)}
    h = place.Heights()
    grasp = place.tip(by["down to cube"].waypoints[-1], ENV.tool_length)
    release = place.tip(by["down to cell"].waypoints[-1], ENV.tool_length)
    assert math.dist(grasp, (SUPPLY[0], SUPPLY[1], TABLE + h.grasp)) < 0.001
    assert math.dist(release, (cell[0], cell[1], place.release_z(cell[2], h))) < 0.001


def test_vertical_moves_are_slow_and_grips_come_in_order() -> None:
    steps = place.pick_and_place(
        ur3e.HOME_DEG, SUPPLY, place.board_cells(C0, C2, C6)[0], ENV
    )
    order = [(s.label, s.close if isinstance(s, place.Grip) else s.slow) for s in steps]
    # Three blended programs between the grips; the fingers open at home.
    assert order == [
        ("open", False),
        ("down to cube", True),
        ("grasp", True),
        ("down to cell", True),
        ("release", False),
        ("home", True),
    ]


def test_a_wrong_tool_length_cancels_when_heights_are_touched_off() -> None:
    # The real tool is 3 cm longer than the plan assumes. The table is touched
    # off with the assumed length, so it reads 3 cm high; the release must
    # still land the true tip at the intended height above the true table.
    true_len, assumed = 0.23, 0.20
    touch = ur3e.ik((0.0, -0.32, TABLE + true_len), place.DOWN, place.SEED)
    assert touch is not None
    table_read = place.tip(touch, assumed)[2]
    assert abs(table_read - (TABLE + 0.03)) < 0.001
    env = place.Envelope(floor_z=table_read + 0.003, tool_length=assumed)
    cell = (0.0, -0.32, table_read)
    steps = place.pick_and_place(ur3e.HOME_DEG, (0.20, -0.25, table_read), cell, env)
    release = [m for m in moves(steps) if m.label == "down to cell"][0].waypoints[-1]
    true_tip_z = place.tip(release, true_len)[2]
    h = place.Heights()
    assert abs(true_tip_z - place.release_z(TABLE, h)) < 0.001


def test_targets_toward_the_wall_are_refused() -> None:
    # Inside the reach annulus (radius 0.30), so only the wall checks stop it.
    with pytest.raises(place.PlanError):
        place.pick_and_place(ur3e.HOME_DEG, SUPPLY, (0.30, 0.0, TABLE), ENV)


def test_violations_name_the_wall_for_a_pose_on_the_wall_side() -> None:
    q = place._tip_ik((0.30, 0.0, TABLE + 0.05), place.SEED, ENV.tool_length, 0.0)
    assert q is not None
    v = place.violations(q, ENV)
    assert any("flange y" in m and "toward the wall" in m for m in v)
    assert any("tip y" in m and "toward the wall" in m for m in v)
    assert not any("radius" in m for m in v)


def test_the_tip_alone_toward_the_wall_is_refused() -> None:
    q = place._tip_ik((0.30, -0.12, TABLE + 0.05), place.SEED, ENV.tool_length, 0.0)
    assert q is not None
    assert place.violations(q, ENV) == []
    tight = place.Envelope(floor_z=ENV.floor_z, max_y_tip=-0.15)
    assert place.violations(q, tight) == ["tip y -0.120 toward the wall"]


def test_targets_out_of_reach_are_refused() -> None:
    with pytest.raises(place.PlanError):
        place.pick_and_place(ur3e.HOME_DEG, SUPPLY, (0.0, -0.60, TABLE), ENV)
    with pytest.raises(place.PlanError):
        place.pick_and_place(ur3e.HOME_DEG, (0.05, -0.08, TABLE), C0, ENV)


def test_a_target_below_the_floor_is_refused() -> None:
    env = place.Envelope(floor_z=TABLE + 0.05)
    with pytest.raises(place.PlanError, match="below the floor"):
        place.pick_and_place(ur3e.HOME_DEG, SUPPLY, C0, env)


def test_violations_name_the_wall_and_the_floor() -> None:
    q = ur3e.ik((0.0, -0.30, TABLE + 0.20), place.DOWN, place.SEED)
    assert q is not None
    assert place.violations(q, ENV) == [] or "floor" in place.violations(q, ENV)[0]
    low = place.Envelope(floor_z=0.10)
    assert any("floor" in v for v in place.violations(q, low))


def test_board_cells_follow_the_three_touch_offs() -> None:
    cells = place.board_cells(C0, C2, C6)
    assert cells[0] == pytest.approx(C0)
    assert cells[2] == pytest.approx(C2)
    assert cells[6] == pytest.approx(C6)
    assert cells[8] == pytest.approx((0.06, -0.38, TABLE + 0.003))
    assert cells[4] == pytest.approx((0.0, -0.32, TABLE + 0.003))


def test_board_cells_follow_a_rotated_board() -> None:
    a = math.radians(30)

    def at(dx: float, dy: float) -> tuple[float, float, float]:
        return (
            dx * math.cos(a) - dy * math.sin(a),
            -0.32 + dx * math.sin(a) + dy * math.cos(a),
            TABLE,
        )

    cells = place.board_cells(at(-0.06, 0.06), at(0.06, 0.06), at(-0.06, -0.06))
    assert cells[8] == pytest.approx(at(0.06, -0.06))
    assert (
        place.board_shape_errors(
            at(-0.06, 0.06), at(0.06, 0.06), at(-0.06, -0.06), 0.06
        )
        == []
    )


def test_board_shape_errors_catch_a_bad_touch() -> None:
    assert place.board_shape_errors(C0, C2, C6, 0.06) == []
    wrong_pitch = (0.09, -0.26, TABLE + 0.003)
    assert any(
        "cell 0 to 2" in e for e in place.board_shape_errors(C0, wrong_pitch, C6, 0.06)
    )
    skewed = (-0.01, -0.38, TABLE + 0.003)
    errs = place.board_shape_errors(C0, C2, skewed, 0.06)
    assert any("deg" in e for e in errs)
    lifted = (C6[0], C6[1], C6[2] + 0.01)
    assert any("not flat" in e for e in place.board_shape_errors(C0, C2, lifted, 0.06))
