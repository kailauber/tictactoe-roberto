"""Hard mode's ramp (lab 2026-12-11): placements and clears at 6 rad/s^2
instead of 4; the creep onto a cell, the speed cap and the checks unchanged."""

from __future__ import annotations

import place as tool
import pytest
from conftest import TABLE
from game import actions, phrases, roberto_game
from game import arm as arm_bridge
from game import runner as web_runner

from core import place
from core import urscript as us


def _creep_move():
    env = place.Envelope(floor_z=TABLE)
    a = place.solve((0.0, -0.32, 0.10), place.SEED, env)
    wps = place.line((0.0, -0.32, 0.10), (0.0, -0.32, 0.06), a, env)
    return env, a, place.Move("x", wps, slow=True, creep=2)


def _movej(prog: str) -> list[tuple[float, float]]:
    import re

    return [(float(a), float(v)) for a, v in re.findall(r"a=([\d.]+), v=([\d.]+)", prog)]


def test_hard_ramps_the_fast_moves_only() -> None:
    env, a, m = _creep_move()
    normal, hard = _movej(tool.urscript(m, a, env)), _movej(tool.urscript(m, a, env, accel=6.0))
    assert [x for x, _ in normal[:-2]] == [tool.SPEED[True][0]] * (len(normal) - 2)
    assert [x for x, _ in hard[:-2]] == [6.0] * (len(hard) - 2)
    assert hard[-2:] == normal[-2:] == [tool.CREEP] * 2  # the creep onto the cell unchanged
    assert [v for _, v in hard] == [v for _, v in normal]  # the speed (180 deg/s cap) unchanged


def test_the_ramp_scales_with_hri_speed_scale_and_is_capped() -> None:
    env, a, m = _creep_move()
    assert _movej(tool.urscript(m, a, env, scale=0.5, accel=6.0))[0][0] == pytest.approx(3.0)
    with pytest.raises(ValueError, match="ramp"):
        tool.urscript(m, a, env, accel=us.HARD_MAX_ACCEL + 0.5)
    with pytest.raises(ValueError, match="ramp"):
        tool.urscript(m, a, env, accel=2.0)  # never softer than SPEED by this path


def test_the_checker_refuses_a_hard_ramp_without_the_hard_ceiling() -> None:
    env, a, _ = _creep_move()
    b = place.solve((0.0, -0.32, 0.12), a, env)
    moves = [us.MoveJ(b, 6.0, 1.0)]
    with pytest.raises(us.UnsafeProgramError, match="acceleration"):
        us.emit("place", moves, a, us.for_envelope(env), tool.payload())
    assert us.emit("place", moves, a, us.for_envelope(env, 6.0), tool.payload())
    with pytest.raises(ValueError):
        us.for_envelope(env, 7.0)


def test_only_hard_and_never_calm_gets_the_ramp() -> None:
    assert arm_bridge.arm_accel("hard") == arm_bridge.HARD_ACCEL == us.HARD_MAX_ACCEL
    assert arm_bridge.arm_accel("hard", "fun") == arm_bridge.HARD_ACCEL
    assert arm_bridge.arm_accel("hard", "calm") is None
    assert arm_bridge.arm_accel("normal") is None and arm_bridge.arm_accel("easy") is None


def test_a_spoken_continue_is_the_runners_reset_arm() -> None:
    """The Runner drops a held motion for a spoken reset as for the button."""
    from runner_fakes import _eye_runner

    def after(cmd: dict) -> tuple:
        run, hub, eye, arm, t = _eye_runner()
        run.game.phase, run.game._fault_from, run.game.arm = "fault", "robot", "halted"
        run.deferred = actions.Place(4)
        run._command(cmd, t[0])
        out = (type(run.deferred).__name__, run.game.busy, run.refresh_why)
        if run.worker is not None:
            arm.stop.set()
            run.worker.join(3.0)
        return out

    spoken, button = after({"cmd": "voice", "text": "continue"}), after({"cmd": "reset_arm"})
    assert spoken == button and spoken[0] != "Place" and spoken[1] == "retreat"


def test_the_job_speed_sets_the_ramp_for_hard() -> None:
    from runner_fakes import _eye_runner

    run, hub, eye, arm, t = _eye_runner()
    run.game.level = "hard"
    run._job_speed()
    assert arm.accel == arm_bridge.HARD_ACCEL
    run.game.level = "easy"
    run._job_speed()
    assert arm.accel is None


def test_his_own_line_heard_back_or_a_passing_phrase_never_resets() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g._fault_from, g.arm = "fault", "robot", "halted"
    for line in (phrases.VOICE_RESET_LINE, phrases.VOICE_RESET_BUSY_LINE, phrases.VOICE_RESET_UNCONFIRMED_LINE, phrases.VOICE_RESET_PALM_LINE):
        assert not phrases.VOICE_RESET_ORDER.search(line.format(n=", Sir").lower())
    g.dialogue = "Okay, let's continue the game."
    assert not g.voice_reset_wanted("continue the game")  # a run of his last line
    for text in ("move on", "keep going", "carry on", "bye roberto, go on"):
        assert not g.voice_reset_wanted(text), text
    assert g.voice_reset_wanted("go on")
    g.dialogue = "Shall we continue?"
    assert g.voice_reset_wanted("continue")  # a one-word answer is the person
    assert not g.voice_reset_wanted("stop, continue")  # a stop word wins


def test_a_voice_never_lifts_a_palm_still_up() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g._fault_from, g.arm, g.palm_hold = "fault", "robot", "halted", True
    acts = g.on_voice("continue", 1.0)
    assert not any(isinstance(a, actions.Retreat) for a in acts) and g.palm_hold
    assert phrases.VOICE_RESET_PALM_LINE.format(n="") in [a.text for a in acts if isinstance(a, actions.Say)]
    assert any(isinstance(a, actions.Retreat) for a in g.on_command({"cmd": "reset_arm"}, 2.0))  # the button may


def test_a_refused_voice_reset_leaves_no_reference_retake_pending() -> None:
    from runner_fakes import _eye_runner

    run, hub, eye, arm, t = _eye_runner()
    run.game.phase, run.game._fault_from, run.game.arm, run.game.palm_hold = "fault", "robot", "halted", True
    run.game.board = web_runner.G.empty_board()
    run._command({"cmd": "voice", "text": "continue"}, t[0])
    assert not run.refresh_ref and run.game.busy is None


def test_a_voice_never_moves_the_arm_with_the_player_out_of_view() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g._fault_from, g.arm, g.away_hold = "fault", "robot", "halted", True
    acts = g.on_voice("continue", 1.0)
    assert not any(isinstance(a, actions.Retreat) for a in acts)
    assert phrases.VOICE_RESET_AWAY_LINE.format(n="") in [a.text for a in acts if isinstance(a, actions.Say)]
