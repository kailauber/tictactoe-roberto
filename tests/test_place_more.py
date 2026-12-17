"""core/place.py: carrying a held cube, retreating, resuming a stopped move."""

from __future__ import annotations

import pytest

from core import place, ur3e

TABLE = -0.016
ENV = place.Envelope(floor_z=TABLE + 0.003)
CELL = (0.0, -0.32, TABLE)


def test_carry_to_starts_at_the_cell_and_releases_there() -> None:
    steps = place.carry_to(ur3e.HOME_DEG, CELL, ENV)
    assert [s.label for s in steps] == [
        "across to cell",
        "down to cell",
        "release",
        "up from cell",
        "home",
    ]
    down = steps[1]
    assert isinstance(down, place.Move)
    tip = place.tip(down.waypoints[-1], ENV.tool_length)
    assert tip == pytest.approx((0.0, -0.32, TABLE + 0.025 + place.RELEASE_CLEAR), abs=0.001)


def test_retreat_goes_straight_up_first_when_low() -> None:
    q = place.solve((0.05, -0.30, TABLE + 0.03), place.SEED, ENV)
    moves = place.retreat(q, ur3e.HOME_DEG, ENV, clear_z=TABLE + 0.09)
    assert [m.label for m in moves] == ["up", "home"]
    top = place.tip(moves[0].waypoints[-1], ENV.tool_length)
    assert top[2] == pytest.approx(TABLE + 0.09, abs=0.001)
    assert top[:2] == pytest.approx((0.05, -0.30), abs=0.001)


def test_retreat_from_high_goes_home_directly() -> None:
    q = place.solve((0.05, -0.30, 0.15), place.SEED, ENV)
    assert [m.label for m in place.retreat(q, ur3e.HOME_DEG, ENV, 0.07)] == ["home"]


def test_remaining_continues_after_the_last_waypoint_passed() -> None:
    a = place.solve((0, -0.32, 0.10), place.SEED, ENV)
    m = place.Move("down", place.line((0, -0.32, 0.10), (0, -0.32, 0.03), a, ENV))
    wps = m.waypoints
    between = tuple(a + (b - a) * 0.6 for a, b in zip(wps[2], wps[3], strict=True))
    rest = place.remaining(m, between)
    assert rest.waypoints[0] == wps[3] and rest.waypoints[-1] == wps[-1]
    assert place.remaining(m, wps[-1]).waypoints == (wps[-1],)
    assert place.remaining(m, ur3e.HOME_DEG).waypoints[-1] == wps[-1]


@pytest.mark.parametrize("yaw", [0.0, 12.0, -30.0])
def test_fingers_are_square_to_the_board_at_grasp_and_release(yaw: float) -> None:
    supply = (0.19, -0.28, TABLE)  # a staging spot, base joint far from the cell's
    steps = place.pick_and_place(ur3e.HOME_DEG, supply, CELL, ENV, square_to=yaw)
    by = {s.label: s for s in steps if isinstance(s, place.Move)}
    hover = TABLE + place.Heights().hover - 0.001
    for label in ("down to cube", "down to cell", "home"):
        # The legs near the table (down, lift, down, up), not the transits.
        low = [
            q for q in by[label].waypoints if place.tip(q, ENV.tool_length)[2] < hover
        ]
        assert low, label
        for q in low:
            off = (place.finger_yaw(q) - yaw + 45.0) % 90.0 - 45.0
            assert abs(off) < 0.5, (label, off)
    for q in (by["down to cube"].waypoints[-1], by["down to cell"].waypoints[-1]):
        assert abs(q[5]) <= 45.0 + 1e-6  # the smallest turn


def test_without_squaring_the_cube_turns_with_the_base_joint() -> None:
    supply = (0.19, -0.28, TABLE)
    steps = place.pick_and_place(ur3e.HOME_DEG, supply, CELL, ENV)
    by = {s.label: s for s in steps if isinstance(s, place.Move)}
    turn = place.finger_yaw(by["down to cell"].waypoints[-1]) - place.finger_yaw(
        by["down to cube"].waypoints[-1]
    )
    assert abs(turn) > 20  # what put the cube 22.5 deg off on 2026-11-17


def test_retreat_keeps_a_turned_wrist() -> None:
    w = place.square_wrist3((0.19, -0.28, TABLE + 0.09), ENV, 0.0)
    q = place.solve((0.19, -0.28, TABLE + 0.03), place.SEED, ENV, w)
    assert abs(q[5]) > 10
    moves = place.retreat(q, ur3e.HOME_DEG, ENV, clear_z=TABLE + 0.09)
    assert [m.label for m in moves] == ["up", "home"]
    assert all(abs(p[5] - q[5]) < 0.5 for p in moves[0].waypoints)


def test_release_sits_4_mm_higher_than_release_m() -> None:
    h = place.Heights(grasp=0.008, release=-0.003)  # lab.json, 2026-11-18
    assert place.release_z(TABLE, h) == pytest.approx(TABLE + 0.008 + 0.001)


@pytest.mark.parametrize("carry", [False, True])
def test_the_last_15_mm_down_onto_the_cell_creep(carry: bool) -> None:
    if carry:
        down = place.carry_to(ur3e.HOME_DEG, CELL, ENV)[1]
    else:
        steps = place.pick_and_place(ur3e.HOME_DEG, (0.20, -0.25, TABLE), CELL, ENV)
        down = next(s for s in steps if getattr(s, "label", "") == "down to cell")
    assert isinstance(down, place.Move) and down.creep >= 2
    # The first creeping waypoint ends a segment that starts at most 15 mm +
    # one step above the release: no creep high up, and all of the last 15 mm.
    wps = down.waypoints
    z_end = place.tip(wps[-1], ENV.tool_length)[2]
    z_start = place.tip(wps[-down.creep - 1], ENV.tool_length)[2]
    assert place.CREEP_M <= z_start - z_end <= place.CREEP_M + place.LINE_STEP + 0.001
    # A resumed move keeps its creep.
    assert place.remaining(down, wps[-1]).creep == 1


def test_creep_count() -> None:
    assert place.creep_count(9, 0.087) == 2
    assert place.creep_count(1, 0.005) == 1
    assert place.creep_count(0, 0.0) == 0


# ------------------------------------------- per-target heights (cell_z etc.)

C0, C2, C6 = (-0.06, -0.26, TABLE), (0.06, -0.26, TABLE + 0.0006), (-0.06, -0.38, TABLE)


def test_without_cell_z_every_cell_keeps_the_mean_height_bit_for_bit() -> None:
    old = place.board_cells(C0, C2, C6)
    assert place.board_cells(C0, C2, C6, {}) == old
    assert place.board_cells(C0, C2, C6, {"grasp_m": 0.008}) == old
    assert place.board_cells(C0, C2, C6, {"cell_z": [None] * 9}) == old
    assert all(c[2] == (C0[2] + C2[2] + C6[2]) / 3 for c in old)


def test_cell_z_changes_only_the_height_of_its_own_cell() -> None:
    old = place.board_cells(C0, C2, C6)
    zs: list[float | None] = [None] * 9
    zs[3] = TABLE - 0.0012
    new = place.board_cells(C0, C2, C6, {"cell_z": zs})
    for i, (o, n) in enumerate(zip(old, new, strict=True)):
        assert n[:2] == o[:2]
        assert n[2] == (TABLE - 0.0012 if i == 3 else o[2])


@pytest.mark.parametrize(
    ("key", "value", "problem"),
    [
        ("cell_z", [TABLE] * 8, "needs 9 entries, has 8"),
        ("cell_z", [TABLE] * 10, "needs 9 entries"),
        ("cell_z", TABLE, "needs 9 entries, has float"),
        ("cell_z", [TABLE] * 8 + ["x"], r"cell_z\[8\] is 'x'"),
        ("cell_z", [TABLE] * 8 + [True], r"cell_z\[8\] is True"),
        ("cell_z", [None] * 4 + [TABLE + 0.0051] + [None] * 4, r"cell_z\[4\].*5.1 mm"),
        ("staging_z", [], "needs 1 to 6 entries, has 0"),
        ("staging_z", [TABLE] * 7, "needs 1 to 6 entries, has 7"),
        ("staging_z", [TABLE - 0.006], r"staging_z\[0\].*6.0 mm"),
    ],
)
def test_a_bad_per_target_height_is_refused(key: str, value: object, problem: str) -> None:
    with pytest.raises(place.PlanError, match=problem):
        place.lab_surface_z({key: value}, key, TABLE)


def test_staging_z_may_name_square_1_only_and_the_rest_keep_the_table() -> None:
    zs = place.lab_surface_z({"staging_z": [TABLE + 0.001]}, "staging_z", TABLE)
    assert zs == [TABLE + 0.001] + [TABLE] * 5
    assert place.lab_surface_z({}, "staging_z", TABLE) == [TABLE] * 6
    assert place.lab_surface_z({"staging_z": [TABLE + 0.005]}, "staging_z", TABLE)[0] == (
        TABLE + 0.005
    )  # 5 mm is still allowed


def test_press_in_is_the_depth_below_the_cell_for_a_cube_gripped_on_a_square() -> None:
    h = place.Heights(grasp=0.008, release=-0.003)  # lab.json, 2026-11-18
    # Everything at its planned height: let go 1 mm above the paper (RELEASE_CLEAR).
    assert place.press_in(TABLE, TABLE, TABLE, TABLE, h) == pytest.approx(-0.001)
    # A cell 1 mm higher than planned presses 1 mm more; a square 1 mm higher
    # than planned grips the cube 1 mm lower on its sides: 1 mm less.
    assert place.press_in(TABLE + 0.001, TABLE, TABLE, TABLE, h) == pytest.approx(0.0)
    assert place.press_in(TABLE, TABLE, TABLE + 0.001, TABLE, h) == pytest.approx(-0.002)
    # Planned at their own heights, the nominal -1 mm comes back.
    assert place.press_in(
        TABLE + 0.001, TABLE + 0.001, TABLE - 0.002, TABLE - 0.002, h
    ) == pytest.approx(-0.001)


def test_a_cell_with_its_own_height_is_released_from_it() -> None:
    zs: list[float | None] = [None] * 9
    zs[4] = TABLE + 0.002
    cell = place.board_cells(C0, C2, C6, {"cell_z": zs})[4]
    h = place.Heights(grasp=0.008, release=-0.003)
    steps = place.pick_and_place(ur3e.HOME_DEG, (0.20, -0.25, TABLE), cell, ENV, h)
    down = next(s for s in steps if getattr(s, "label", "") == "down to cell")
    tip = place.tip(down.waypoints[-1], ENV.tool_length)  # type: ignore[union-attr]
    assert tip[2] == pytest.approx(place.release_z(TABLE + 0.002, h), abs=0.0005)
