"""Speech in sync with the arm: banter waiting behind a line is dropped for the announce; a
spoken continue says one line, not two."""

from __future__ import annotations

import threading
from typing import Any

import pytest
from game import actions, phrases, roberto_game
from runner_fakes import _kokoro, _Log

PLAYING = "All good. Your turn!"
BANTER = "Great to see you smiling!"
ANNOUNCE = "Watch this!"


def _voice() -> tuple[_Log, Any, list[str], list[str], threading.Event]:
    """A Kokoro voice whose first play waits for `hold`: later lines queue."""
    log, hold, shown, said = _Log(), threading.Event(), [], []
    voice = _kokoro(log, hold=hold, voice_log=said.append)
    return log, voice, shown, said, hold


def _plays(log: _Log) -> list[str]:
    return [e[1] for e in log.events if e[0] == "play"]


def test_banter_waiting_behind_a_line_is_dropped_for_the_announce() -> None:
    log, voice, shown, said, hold = _voice()
    voice.speak(PLAYING, on_start=lambda: shown.append(PLAYING))
    voice.tag(BANTER, "react")
    voice.speak(BANTER, on_start=lambda: shown.append(BANTER))
    voice.tag(ANNOUNCE, "announce")
    voice.speak(ANNOUNCE, on_start=lambda: shown.append(ANNOUNCE))
    hold.set()
    assert voice.wait_idle()
    assert _plays(log) == [PLAYING, ANNOUNCE]  # the line playing finished, the banter never played
    assert set(shown) == {PLAYING, BANTER, ANNOUNCE}  # the dropped line still shows
    assert said == [f'speech: dropped "{BANTER}" for the announce']
    speaking = [e[1] for e in log.events if e[0] == "speaking"]
    assert speaking == [False, True, False]
    voice.close()


def test_an_untagged_line_is_never_dropped() -> None:
    log, voice, _, said, hold = _voice()
    voice.speak(PLAYING)
    voice.speak(phrases.HALTED_LINE)  # halt, safety, answers: no tag
    voice.tag(ANNOUNCE, "announce")
    voice.speak(ANNOUNCE)
    hold.set()
    assert voice.wait_idle()
    assert _plays(log) == [PLAYING, phrases.HALTED_LINE, ANNOUNCE] and said == []
    voice.close()


def test_banter_already_playing_is_not_cut() -> None:
    log, voice, _, _, hold = _voice()
    voice.tag(BANTER, "react")
    voice.speak(BANTER)
    hold.set()
    for _ in range(200):  # until its audio started
        if _plays(log):
            break
        threading.Event().wait(0.01)
    voice.tag(ANNOUNCE, "announce")
    voice.speak(ANNOUNCE)
    assert voice.wait_idle()
    assert _plays(log) == [BANTER, ANNOUNCE]
    voice.close()


def test_without_an_announce_the_order_is_unchanged() -> None:
    log, voice, _, _, hold = _voice()
    voice.speak(PLAYING)
    voice.tag(BANTER, "react")
    voice.speak(BANTER)
    hold.set()
    assert voice.wait_idle()
    assert _plays(log) == [PLAYING, BANTER]
    voice.close()


def test_a_tag_for_another_text_tags_nothing() -> None:
    log, voice, _, _, hold = _voice()
    voice.speak(PLAYING)
    voice.tag("something else", "react")
    voice.speak(BANTER)
    voice.tag(ANNOUNCE, "announce")
    voice.speak(ANNOUNCE)
    hold.set()
    assert voice.wait_idle()
    assert _plays(log) == [PLAYING, BANTER, ANNOUNCE]
    voice.close()


def test_the_game_tags_the_announce_and_its_banter_but_not_a_move_quip() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    assert [a.kind for a in g.announce(4, 1.0) if isinstance(a, actions.Say)] == ["announce"]
    sign = actions.Chat("(sign)", "", purpose="react", fallback=BANTER)
    quip = actions.Chat("(move)", "", purpose="react", fallback="Nice block!", epoch=0)
    g.phase = "human"
    kinds = [a.kind for a in g.on_react_reply("", sign, 2.0) if isinstance(a, actions.Say)]
    assert kinds == ["react"]
    g = roberto_game.RobertoGame(quiet=True)  # a fresh turn: his arm has not started on it
    g.phase = "human"
    kinds = [a.kind for a in g.on_react_reply("", quip, 10.0) if isinstance(a, actions.Say)]
    assert kinds == [""]  # the placement waited for it: said before the arm starts


def _fault_game(phase_from: str) -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g._fault_from, g.arm = "fault", phase_from, "halted"
    return g


def _said(acts: list) -> list[str]:
    return [a.text for a in acts if isinstance(a, actions.Say) and a.who == "roberto"]


@pytest.mark.parametrize("phase_from", ["human", "clearing"])
def test_a_spoken_continue_says_one_line_not_two(phase_from: str) -> None:
    """Lab 2026-12-11: "Okay, Kai, let's carry on." then "Okay, let me try that again."."""
    g = _fault_game(phase_from)
    assert _said(g.on_voice("continue", 1.0)) == [phrases.VOICE_RESET_LINE.format(n="")]
    assert _said(g.on_arm_done(actions.ArmResult("retreat", True), 5.0)) == []
    assert g.phase != "fault"


def test_reset_arm_by_button_still_says_the_recovery_line() -> None:
    g = _fault_game("human")
    g.reset_arm(1.0)
    assert _said(g.on_arm_done(actions.ArmResult("retreat", True), 5.0)) == [phrases.RESUME_TURN_LINE]


def test_dropped_lines_are_forgotten_once_skipped() -> None:
    log, voice, _, _, hold = _voice()
    voice.speak(PLAYING)
    long = "Hmm, you blocked my line on the left, and that was a properly clever move. Let me think about this one for a moment, because I really did not see it coming at all."
    voice.tag(long, "react")
    voice.speak(long)  # two chunks, both dropped
    voice.tag(ANNOUNCE, "announce")
    voice.speak(ANNOUNCE)
    hold.set()
    assert voice.wait_idle()
    assert _plays(log) == [PLAYING, ANNOUNCE]
    assert voice._dropped == {} and voice._droppable == {}
    voice.close()


def test_a_spoken_reset_outside_a_fault_leaves_the_next_recovery_its_line() -> None:
    """a halted arm outside a fault must not silence a later recovery."""
    g = roberto_game.RobertoGame(quiet=True)
    g.phase, g.arm = "human", "halted"
    g.on_voice("continue", 1.0)
    g.on_arm_done(actions.ArmResult("retreat", True), 5.0)
    g.phase, g._fault_from, g.arm = "fault", "human", "halted"
    g.reset_arm(10.0)
    assert _said(g.on_arm_done(actions.ArmResult("retreat", True), 15.0)) == [phrases.RESUME_TURN_LINE]
