"""core/safety.py: when the board camera lets the arm move."""

from __future__ import annotations

import numpy as np
import pytest

from core.safety import (
    Level,
    Monitor,
    Observation,
    arm_shadow,
    job_path,
    reaching_cells,
)
from mac.safety_eye import Presence, Sighting, SocialEye


def test_path_covers_both_ends_and_samples_between_them() -> None:
    assert job_path((0.02, 0), (0, 0)) == [(0, 0), (0.01, 0), (0.02, 0)]
    assert job_path((0.02, 0), None) == [(0.02, 0)]


def test_shadow_is_strict_laterally_and_inclusive_in_depth() -> None:
    cells = [(0.25, 0), (0.30 + 0.03, 0), (0.331, 0), (0.30, 0.045), (0.30, -0.045)]
    assert arm_shadow(cells, [(0.30, 0)]) == {0, 1}


def test_removals_alone_do_not_count_as_a_reach() -> None:
    from types import SimpleNamespace

    removed = SimpleNamespace(raw="", mark="X")
    added = SimpleNamespace(raw="O", mark="")
    assert reaching_cells([removed]) == []
    assert reaching_cells([removed, added]) == [0, 1]


def clear(m: Monitor, t: float) -> None:
    m.observe(Observation(t, "micro"))


def test_nothing_moves_before_the_camera_reports() -> None:
    m = Monitor()
    lvl, why = m.level(0.0)
    assert lvl is Level.HALT and "micro" in why
    clear(m, 0.0)
    assert m.level(0.0)[0] is Level.CLEAR


def test_a_camera_that_goes_quiet_halts() -> None:
    m = Monitor(max_age=0.5)
    clear(m, 0.0)
    assert m.level(0.4)[0] is Level.CLEAR
    assert m.level(0.7) == (Level.HALT, "the micro camera has gone quiet")


def test_a_failed_frame_does_not_count_as_a_frame() -> None:
    m = Monitor(max_age=0.5)
    clear(m, 0.0)
    m.observe(Observation(0.6, "micro", ok=False))
    assert m.level(0.6)[0] is Level.HALT


def test_one_intruding_frame_halts_and_several_clear_ones_release() -> None:
    m = Monitor(clear_frames=5)
    clear(m, 0.0)
    m.observe(Observation(0.1, "micro", intrusion=True))
    assert m.level(0.1) == (Level.HALT, "something is in the board area")
    t = 0.1
    for _ in range(4):
        t += 0.05
        clear(m, t)
        assert m.level(t)[0] is Level.HALT
    clear(m, t + 0.05)
    assert m.level(t + 0.05)[0] is Level.CLEAR


def test_an_intrusion_in_between_restarts_the_count() -> None:
    m = Monitor(clear_frames=3)
    clear(m, 0.0)
    m.observe(Observation(0.0, "micro", intrusion=True))
    clear(m, 0.1)
    clear(m, 0.2)
    m.observe(Observation(0.3, "micro", intrusion=True))
    clear(m, 0.4)
    clear(m, 0.5)
    assert m.level(0.5)[0] is Level.HALT
    clear(m, 0.6)
    assert m.level(0.6)[0] is Level.CLEAR


def test_speed_is_full_or_zero() -> None:
    m = Monitor()
    clear(m, 0.0)
    assert m.speed(0.0) == 1.0
    m.observe(Observation(0.1, "micro", intrusion=True))
    assert m.speed(0.1) == 0.0


@pytest.mark.parametrize("source", ["macro", "wrist"])
def test_an_unknown_camera_is_an_error(source: str) -> None:
    with pytest.raises(ValueError, match="unknown camera"):
        Monitor().observe(Observation(0.0, source))


def test_the_social_camera_only_reports_whether_a_face_is_there() -> None:
    blank = np.zeros((36, 64, 3), np.uint8)
    eye = SocialEye(lambda _f: [20.0, 120.0])
    assert eye.observe(blank, 0.0) == Sighting(0.0, face=True)
    assert SocialEye(lambda _f: []).observe(blank, 0.0) == Sighting(0.0)
    assert not eye.observe(None, 1.0).ok


def test_presence_is_seen_at_once_and_lost_after_several_empty_frames() -> None:
    p = Presence(lost_frames=3)
    p.observe(Sighting(0.0, face=True))
    assert p.present
    p.observe(Sighting(0.1))
    p.observe(Sighting(0.2, ok=False))  # a failed frame is not "no face"
    p.observe(Sighting(0.3))
    assert p.present
    p.observe(Sighting(0.4))
    assert not p.present
    p.observe(Sighting(0.5, face=True))
    assert p.present
