"""core/urscript.py: programs are checked from their own text before sending."""

from __future__ import annotations

import pytest

from core import board_frame, emote, place, trajectory, ur3e
from core import urscript as us

TABLE = -0.016
ENV = place.Envelope(floor_z=TABLE + 0.003)
LIMITS = us.for_envelope(ENV)


def program(moves: list[us.MoveJ], start: tuple[float, ...] | None = None) -> str:
    return us.emit("t", moves, start or moves[0].q, LIMITS)


def above(x: float = 0.0, y: float = -0.32, z: float = 0.10) -> tuple[float, ...]:
    return place.solve((x, y, z), place.SEED, ENV)


def test_a_safe_program_round_trips() -> None:
    a, b = above(), above(z=0.12)
    text = program([us.MoveJ(a, 0.3, 0.08, 0.002), us.MoveJ(b, 0.3, 0.08, 0.0)], a)
    parsed, bad = us.parse(text)
    assert not bad and parsed.payload_kg == ur3e.PAYLOAD_KG
    assert parsed.moves[1].q == pytest.approx(b, abs=1e-4)


@pytest.mark.parametrize(
    ("change", "problem"),
    [
        ({"v": trajectory.cap() * 1.1}, "speed"),
        ({"v": 0.0}, "speed"),
        ({"a": 5.0}, "acceleration"),
        ({"r": 0.05}, "blend"),
    ],
)
def test_limits_are_enforced(change: dict, problem: str) -> None:
    a, b = above(), above(z=0.12)
    m = {"q": b, "a": 0.3, "v": 0.08, "r": 0.0} | change
    with pytest.raises(us.UnsafeProgramError, match=problem):
        program([us.MoveJ(a, 0.3, 0.08, 0.0), us.MoveJ(**m)], a)


def test_a_pose_on_the_wall_side_is_refused() -> None:
    a = above()
    wall = place._tip_ik((0.30, -0.02, 0.10), a, ENV.tool_length, 0.0)
    assert wall is not None
    with pytest.raises(us.UnsafeProgramError, match="toward the wall"):
        program([us.MoveJ(wall, 0.3, 0.08)], a)


def test_a_path_the_long_way_round_through_the_wall_is_refused() -> None:
    a = above()
    b = (a[0] + 360.0, *a[1:])  # the same pose, reached by a full turn of the base
    assert not LIMITS.pose(b)
    with pytest.raises(us.UnsafeProgramError, match="path"):
        program([us.MoveJ(b, 0.3, 0.08)], a)


@pytest.mark.parametrize(
    ("edit", "problem"),
    [
        (
            lambda t: t.replace("  set_target_payload", "  # set_target_payload"),
            "unexpected",
        ),
        (
            lambda t: t.replace("set_target_payload(1.000", "set_target_payload(0.190"),
            "payload",
        ),
        (
            lambda t: t.replace("end\n", "  set_digital_out(0, True)\nend\n"),
            "unexpected",
        ),
        (lambda t: "def kai_t():\n  movej([0,0,0,0,0,0])\nend\n", "unexpected"),
    ],
)
def test_text_that_was_not_written_here_is_refused(edit, problem: str) -> None:
    a = above()
    text = edit(program([us.MoveJ(a, 0.3, 0.08)], a))
    assert any(problem in p for p in us.check(text, a, LIMITS))


@pytest.mark.parametrize("cell", range(9))
def test_every_placement_on_the_lab_board_passes(cell: int) -> None:
    t = board_frame.from_touchoffs(
        (-0.06, -0.26, TABLE), (0.06, -0.26, TABLE), (-0.06, -0.38, TABLE)
    )
    supply = board_frame.staging(t, TABLE)[0]
    steps = place.pick_and_place(ur3e.HOME_DEG, supply, board_frame.cells(t)[cell], ENV)
    start = ur3e.HOME_DEG
    for st in steps:
        if isinstance(st, place.Move):
            wps = st.waypoints
            r = us.blends(wps, 0.002)
            moves = [us.MoveJ(q, 0.3, 0.08, rr) for q, rr in zip(wps, r, strict=True)]
            us.emit("place", moves, start, LIMITS)
            start = wps[-1]


@pytest.mark.parametrize("name", sorted(emote.GESTURES))
def test_every_gesture_passes_at_its_speed(name: str) -> None:
    v = trajectory.cap(emote.GESTURES[name].fraction)
    wps = emote.waypoints(name)
    moves = [
        us.MoveJ(q, 1.0, v, r) for q, r in zip(wps, us.blends(wps, 0.002), strict=True)
    ]
    us.emit("gesture", moves, ur3e.HOME_DEG, us.for_gestures())


def test_a_speed_written_as_the_cap_is_accepted_and_one_above_is_not() -> None:
    a, b = above(), above(z=0.12)
    program(
        [us.MoveJ(a, 0.3, LIMITS.speed, 0.0), us.MoveJ(b, 0.3, LIMITS.speed, 0.0)], a
    )
    with pytest.raises(us.UnsafeProgramError, match="speed"):
        program([us.MoveJ(a, 0.3, 0.08), us.MoveJ(b, 0.3, LIMITS.speed + 2e-4, 0.0)], a)


def test_a_wrist_led_gesture_move_may_use_the_wrist_speed_but_no_big_joint_more() -> (
    None
):
    home = ur3e.HOME_DEG
    spin = (*home[:5], home[5] + 90)
    us.emit(
        "gesture", [us.MoveJ(spin, 1.0, us.WRIST_SPEED, 0.0)], home, us.for_gestures()
    )
    # The same speed with the elbow moving almost as far as the wrist: refused.
    both = (home[0], home[1], home[2] + 80, home[3], home[4], home[5] + 90)
    with pytest.raises(us.UnsafeProgramError, match="base/shoulder/elbow"):
        us.emit(
            "gesture",
            [us.MoveJ(both, 1.0, us.WRIST_SPEED, 0.0)],
            home,
            us.for_gestures(),
        )
    # Placements keep the single cap even when a wrist leads.
    with pytest.raises(us.UnsafeProgramError, match="speed"):
        a, b = above(), above()
        program(
            [
                us.MoveJ(a, 0.3, 0.08),
                us.MoveJ((*b[:5], b[5] + 30), 0.3, us.WRIST_SPEED),
            ],
            a,
        )


def test_a_placement_may_not_blend_into_a_slower_move() -> None:
    a, b, c = above(z=0.12), above(z=0.11), above()
    fast_blend = [
        us.MoveJ(a, 0.3, 0.08),
        us.MoveJ(b, 0.3, 0.08, 0.002),
        us.MoveJ(c, 0.3, 0.02),
    ]
    with pytest.raises(us.UnsafeProgramError, match="into a slower move"):
        program(fast_blend, a)
    stop = [*fast_blend[:1], us.MoveJ(b, 0.3, 0.08, 0.0), fast_blend[2]]
    program(stop, a)
    # Blending into a faster or equally fast move stays allowed.
    program([*fast_blend[:2], us.MoveJ(c, 0.3, 0.08)], a)
    assert not us.for_gestures().stop_before_slower
