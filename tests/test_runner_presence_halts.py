"""The player vs spectators (mac/person.py PlayerTrack), the away hold and
halt, spoken and palm stops during a motion, the board hand guard, spectator
moments, speech while the arm moves (2026-12-05). Fakes only."""

from __future__ import annotations

import time
from types import SimpleNamespace

import pytest
from game import actions, cli, phrases, roberto_game
from game import arm as arm_bridge
from game import runner as web_runner
from runner_fakes import FakeHub, _human_turn, _moves, _says

from core.speech_filter import VOICE_STOP_COMMAND
from mac import person as PR  # noqa: N812
from mac.person import PersonEvent

PLAYER = (280, 150, 120, 120)  # centre (340, 210)
FRIEND = (60, 120, 70, 70)  # off to the side, farther back: smaller


def ev(kind: str, value: str = "") -> PersonEvent:
    return PersonEvent(kind, value, 0.0)


# the player's face


def test_the_player_is_followed_and_a_friend_leaning_in_never_takes_over() -> None:
    tr = PR.PlayerTrack()
    assert tr.pick([FRIEND, PLAYER], 640, 0.0) == (PLAYER, [FRIEND])
    big_friend = (420, 100, 170, 170)  # leans in, bigger than the player, beside them
    assert tr.pick([big_friend, (285, 152, 118, 118)], 640, 0.1)[0] == (285, 152, 118, 118)
    assert tr.pick([big_friend], 640, 0.2)[0] is None  # the player hidden: not the friend


def test_a_spectator_left_behind_is_never_the_player_but_someone_in_the_seat_is() -> None:
    tr = PR.PlayerTrack()
    tr.pick([PLAYER, FRIEND], 640, 0.0)
    for i in range(1, 40):  # the player gone 4 s, the friend stays at the side
        assert tr.pick([FRIEND], 640, i * 0.1) == (None, [])  # nobody's audience either
    sitter = (290, 160, 110, 110)  # someone sits down where the player sat
    assert tr.pick([FRIEND, sitter], 640, 4.1)[0] == sitter
    empty = PR.PlayerTrack()
    empty.pick([PLAYER], 640, 0.0)
    for i in range(1, 30):
        empty.pick([], 640, i * 0.1)  # nobody at all for 2.9 s: the seat is forgotten
    assert empty.pick([FRIEND], 640, 3.0)[0] == FRIEND


def test_the_lone_player_back_off_the_seat_is_the_player_but_never_a_small_or_known_face() -> None:
    tr = PR.PlayerTrack()  # lab 2026-12-11: Kai alone, back from the E-stop off his seat
    tr.pick([PLAYER], 640, 0.0)
    moved = (40, 60, 150, 150)  # far from the seat, bigger
    for i in range(1, 20):  # under LEFT_AFTER_S: not yet
        assert tr.pick([moved], 640, i * 0.1)[0] is None
    assert tr.pick([moved], 640, PR.LEFT_AFTER_S)[0] == moved
    small = PR.PlayerTrack()
    small.pick([PLAYER], 640, 0.0)
    for i in range(1, 40):  # a small face in the background, alone: never the player
        assert small.pick([(500, 40, 40, 40)], 640, i * 0.1)[0] is None
    big = PR.PlayerTrack()
    big.pick([PLAYER], 640, 0.0)
    for i in range(1, 40):  # someone alone at the lens, off the seat (over twice the area): never
        assert big.pick([(0, 0, 300, 300)], 640, i * 0.1)[0] is None
    drift = PR.PlayerTrack()
    friend = (480, 150, 110, 110)  # their size, seen beside the player
    drift.pick([PLAYER, friend], 640, 0.0)
    for i in range(1, 100):  # left alone 10 s, drifting 4 px a frame (360 px): never the player
        assert drift.pick([(480 - 4 * i, 150, 110, 110)], 640, i * 0.1)[0] is None
    missed = PR.PlayerTrack()
    missed.pick([PLAYER, friend], 640, 0.0)
    missed.pick([PLAYER], 640, 0.1)  # the friend missed in the last frame with the player
    for i in range(2, 50):
        assert missed.pick([friend], 640, i * 0.1)[0] is None


def test_a_spectator_gone_from_view_is_forgotten_and_never_claims_the_returning_player() -> None:
    tr = PR.PlayerTrack()
    friend = (400, 150, 110, 110)  # beside the player, close to the seat
    tr.pick([PLAYER, friend], 640, 0.0)
    for i in range(1, 30):  # the friend leaves; the player stays 3 s
        tr.pick([PLAYER], 640, i * 0.1)
    passer = (40, 40, 60, 60)  # the player leaves; someone else stays in view, far off
    for i in range(30, 95):
        assert tr.pick([passer], 640, i * 0.1)[0] is None  # small: never the player
    back = (395, 150, 115, 115)  # the player back, on the friend's old spot near the seat
    assert tr.pick([passer, back], 640, 9.5)[0] == back


def test_the_player_back_on_the_seat_beats_a_friend_who_just_left_and_a_far_stranger_never_sits() -> None:
    tr = PR.PlayerTrack()
    friend = (400, 150, 110, 110)  # one face width from the seat
    tr.pick([PLAYER, friend], 640, 0.0)
    for i in range(1, 6):  # the friend leaves, the player is missed 0.6 s
        assert tr.pick([], 640, i * 0.1) == (None, [])
    assert tr.pick([PLAYER], 640, 0.7)[0] == PLAYER  # the friend out of view past SPECTATOR_RECENT_S: still the player
    far = PR.PlayerTrack()
    far.pick([PLAYER], 640, 0.0)
    stranger = (0, 395, 85, 85)  # alone, 375 px (> LONE_RADIUS seat widths) off the seat
    for i in range(1, 40):
        assert far.pick([stranger], 640, i * 0.1)[0] is None


def test_a_friend_out_of_view_never_claims_the_player_back_near_the_seat() -> None:
    friend = (400, 150, 110, 110)  # beside the player, one face width from the seat
    leaned = (330, 150, 118, 118)  # the player back, shifted toward the friend's old spot
    tr = PR.PlayerTrack()
    tr.pick([PLAYER, friend], 640, 0.0)
    tr.pick([PLAYER], 640, 0.1)  # the friend leaves
    for i in range(2, 6):
        tr.pick([], 640, i * 0.1)  # the player missed 0.4 s
    assert tr.pick([leaned], 640, 0.6)[0] == leaned
    both = PR.PlayerTrack()
    both.pick([PLAYER, friend], 640, 0.0)
    passer = (40, 40, 60, 60)  # someone far off stays, so the frame is never empty
    for i in range(1, 30):  # the player and the friend leave together
        assert both.pick([passer], 640, i * 0.1)[0] is None
    on_friend = (395, 150, 115, 115)  # the player back where the friend sat, 3 s later
    assert both.pick([passer, on_friend], 640, 3.0)[0] == on_friend
    for i in range(31, 40):  # and stays the player
        assert both.pick([passer, on_friend], 640, i * 0.1)[0] == on_friend


def test_the_player_leaning_toward_a_friend_stays_the_player_and_a_friend_back_alone_never_sits() -> None:
    tr = PR.PlayerTrack()
    friend = (400, 150, 110, 110)  # one face width beside the player
    tr.pick([PLAYER, friend], 640, 0.0)
    lean = (350, 150, 120, 120)  # the player leans toward the friend, nearer the friend's box
    assert tr.pick([lean, friend], 640, 0.1)[0] == lean
    for i in range(2, 6):
        tr.pick([friend], 640, i * 0.1)  # the player missed 0.4 s
    assert tr.pick([lean, friend], 640, 0.6)[0] == lean  # back leaning: still the player
    back = PR.PlayerTrack()
    side = (520, 150, 110, 110)
    back.pick([PLAYER, side], 640, 0.0)
    for i in range(1, 20):  # the player leaves; the friend too, but someone far off stays
        back.pick([(0, 0, 40, 40)], 640, i * 0.1)
    for i in range(20, 120):  # the friend back alone where they were, 10 s later: never the player
        assert back.pick([side], 640, i * 0.1)[0] is None


def test_spectator_tracks_are_capped() -> None:
    tr = PR.PlayerTrack()
    spots = [(x, y, 40, 40) for y in (0, 420) for x in range(0, 600, 80)]  # 16, apart more than a gate
    for i, f in enumerate(spots):  # a new face beside the player every frame (false detections)
        tr.pick([PLAYER, f], 640, i * 0.1)
    assert len(tr._beside) == PR.SPECTATORS_KEPT


def _r(t: float, face, others=()) -> PR.Reading:
    return PR.Reading(face=face, scores={}, gesture="none", hand=None, t=t, others=tuple(others))


def test_spectators_and_their_smile_are_events_and_the_gone_time_is_measured() -> None:
    st = PR.PersonState()
    assert st.player_gone_s() is None
    happy = {"happiness": 0.6, "sadness": 0.9}  # sad is never counted
    ev_ = []
    for i in range(15):
        ev_ += st.update(_r(i * 0.1, PLAYER, [(FRIEND, happy)]))
    assert [e.value for e in ev_ if e.kind == "spectators"] == ["1"]
    assert [e.value for e in ev_ if e.kind == "spectator_mood"] == ["happy"]
    assert st.player_gone_s() == 0.0
    st.update(_r(1.6, None))
    assert abs((st.player_gone_s() or 0) - 0.2) < 1e-9
    assert abs((st.player_gone_s(now=5.0) or 0) - 3.6) < 1e-9  # a stalled reader: still counting


# away hold and halt


def test_the_player_away_holds_the_next_move_says_so_once_and_welcomes_them_back() -> None:
    g = _human_turn(quiet=True)
    assert g.on_player_gone(phrases.AWAY_HOLD_S - 0.5, 0.0, moving=False) == [] and not g.away_hold
    assert _says(g.on_player_gone(phrases.AWAY_HOLD_S + 0.1, 1.0, moving=False)) == [] and g.away_hold  # held, quiet (AWAY_SAY_S)
    said = _says(g.on_player_gone(phrases.AWAY_SAY_S + 0.1, 3.0, moving=False))
    assert said == [phrases.AWAY_LINE] and g.hold_why()
    assert _says(g.on_player_gone(9.0, 7.0, moving=False)) == []  # once
    g.pending, g.staged = 4, True
    g.phase = "robot"
    assert not [a for a in g._gate(7.5) if isinstance(a, actions.Place)]
    assert _says(g.on_player_gone(0.0, 9.0, moving=False)) == [phrases.WELCOME_BACK_LINE] and not g.away_hold


def test_leaning_to_the_board_or_for_a_drink_never_chatters() -> None:
    g = _human_turn(quiet=True)
    for k in range(5):  # out of view 4 s at a time, five times: held, never a line
        t = k * 10.0
        assert _says(g.on_player_gone(4.0, t, moving=False)) == []
        assert _says(g.on_player_gone(0.0, t + 1, moving=False)) == []
    assert _says(g.on_player_gone(phrases.AWAY_SAY_S + 1, 60.0, moving=False)) == [phrases.AWAY_LINE]
    assert _says(g.on_player_gone(0.0, 61.0, moving=False)) == [phrases.WELCOME_BACK_LINE]
    assert _says(g.on_player_gone(phrases.AWAY_SAY_S + 1, 70.0, moving=False)) == []  # cooldown
    assert _says(g.on_player_gone(0.0, 71.0, moving=False)) == []  # no back line without the away one
    assert _says(g.on_player_gone(phrases.AWAY_SAY_S + 1, 60.0 + phrases.AWAY_COOLDOWN_S + 1, moving=False)) == [phrases.AWAY_LINE]


def test_no_absent_halt_holds_until_the_timeout_then_goes_on_with_a_line_and_never_halts() -> None:
    g = _human_turn(quiet=True, absent_halt=False)
    g.away_go_on = True  # --away-go-on
    wait = phrases.AWAY_GO_S - phrases.AWAY_HOLD_S  # how long the hold stands before it lets go

    def gone(s_: float, now: float, moving: bool = False) -> list[str]:
        return _says(g.on_player_gone(s_, now, moving=moving))

    assert gone(phrases.AWAY_HOLD_S, 0.0) == [] and g.away_hold  # held, silent
    assert gone(phrases.AWAY_GO_S - 0.1, wait - 0.1) == [] and g.away_hold
    said = gone(phrases.AWAY_GO_S, wait)
    assert len(said) == 1 and said[0] in phrases.AWAY_GO_LINES["other"] and not g.away_hold and not g.hold_why()
    assert "wait" not in said[0]
    assert g.on_player_gone(60.0, 9.0, moving=False) == [] and not g.away_hold  # still gone: no new hold
    assert gone(0.0, 10.0) == [] and not g.away_hold  # back: no welcome line
    gone(phrases.AWAY_HOLD_S, 11.0)
    assert gone(phrases.AWAY_GO_S, 11.0 + wait) == [] and not g.away_hold  # the nudge keeps its cooldown
    gone(0.0, 20.0)
    # The robot's turn, inside the cooldown: a motion about to start is always announced.
    g.phase = "robot"
    gone(phrases.AWAY_HOLD_S, 21.0)
    assert gone(phrases.AWAY_GO_S + 3, 21.5) == [] and g.away_hold  # held only 0.5 s: still held
    said = gone(phrases.AWAY_GO_S + 5, 21.0 + wait)
    assert len(said) == 1 and said[0] in phrases.AWAY_GO_LINES["robot"] and not g.away_hold
    # Clearing: one let-go for the whole tidy-up, not one per cube.
    g.phase = "clearing"
    gone(phrases.AWAY_HOLD_S + 9, 25.0)
    said = gone(phrases.AWAY_GO_S + 9, 25.0 + wait)
    assert len(said) == 1 and not g.away_hold
    g.board[0] = phrases.EMPTY if g.board[0] != phrases.EMPTY else roberto_game.ROBOT  # a cube cleared
    assert not g.hold_why() and gone(phrases.AWAY_GO_S + 10, 26.0 + wait) == []
    gone(0.0, 28.0)
    g.phase = "robot"
    # A new phase while still away: held again for the full wait, then let go with a line.
    g.phase = "clearing"
    assert gone(30.0, 30.0) == [] and g.away_hold
    assert gone(31.0, 30.0 + wait - 0.1) == [] and g.away_hold
    said = gone(31.0, 30.0 + wait)
    assert len(said) == 1 and said[0] in phrases.AWAY_GO_LINES["clearing"] and not g.away_hold
    # Moving at the timeout: never let go (nor halt) mid-motion; it lets go, with its line, once still.
    gone(0.0, 40.0)
    g.busy = "place"
    gone(phrases.AWAY_HOLD_S, 41.0, moving=True)
    acts = g.on_player_gone(60.0, 41.0 + wait + 1, moving=True)
    assert not [a for a in acts if isinstance(a, actions.Halt)] and _says(acts) == [] and g.away_hold
    g.busy = ""
    assert len(gone(61.0, 41.0 + wait + 2)) == 1 and not g.away_hold
    assert cli.build_parser().parse_args(["--sim", "--no-absent-halt"]).no_absent_halt
    assert cli.build_parser().parse_args(["--sim", "--no-absent-halt", "--away-go-on"]).away_go_on
    with pytest.raises(SystemExit, match="--away-go-on goes with --no-absent-halt"):
        cli.main(["--sim", "--away-go-on"])
    # A phase change after a let-go holds at once, before the next camera reading.
    g.on_player_gone(phrases.AWAY_HOLD_S, 100.0, moving=False)
    g.on_player_gone(phrases.AWAY_GO_S, 100.0 + wait, moving=False)
    assert not g.hold_why()
    g.phase = "robot" if g.phase != "robot" else "clearing"
    assert g.hold_why() == "the player is away"


def test_without_away_go_on_the_no_absent_halt_hold_stays_and_is_silent() -> None:
    g = _human_turn(quiet=True, absent_halt=False)
    for t in (0.0, 60.0, 200.0):
        assert _says(g.on_player_gone(60.0, t, moving=False)) == [] and g.away_hold  # held, never said
        assert _says(g.on_player_gone(60.0, t + 30, moving=False)) == [] and g.away_hold
        assert _says(g.on_player_gone(0.0, t + 31, moving=False)) == [] and not g.away_hold


def test_the_player_away_during_a_motion_halts_it_after_two_seconds() -> None:
    g = _human_turn(quiet=True)
    g.busy = "place"
    assert not [a for a in g.on_player_gone(phrases.AWAY_HALT_S - 0.3, 0.0, moving=True) if isinstance(a, actions.Halt)]
    halt = [a for a in g.on_player_gone(phrases.AWAY_HALT_S + 0.1, 0.4, moving=True) if isinstance(a, actions.Halt)]
    assert halt and halt[0].line == phrases.AWAY_HALT_LINE
    assert not [a for a in g.on_player_gone(phrases.AWAY_HALT_S + 1, 1.0, moving=True) if isinstance(a, actions.Halt)]  # once
    idle = roberto_game.RobertoGame(quiet=True)  # no game: nothing held
    assert idle.on_player_gone(9.0, 0.0, moving=False) == [] and not idle.away_hold


def _slow_runner(game: roberto_game.RobertoGame, **kw: object) -> tuple[web_runner.Runner, FakeHub, list, list[str]]:
    t = [100.0]
    hub, logs = FakeHub([]), []
    run = web_runner.Runner(game, hub, arm_bridge.SimArm(5.0, log=lambda s: None), world=web_runner.SimWorld(), clock=lambda: t[0],
                   log=logs.append, **kw)  # fmt: skip
    return run, hub, t, logs


def test_a_halt_stops_the_running_motion_and_the_fault_line_says_why() -> None:
    g = _human_turn(quiet=True)
    run, hub, t, logs = _slow_runner(g)
    g.busy, g.arm = "gesture", "moving"
    run.execute(actions.Gesture("nod"))
    assert run.moving()
    run.execute(actions.Halt("the player stepped away", phrases.AWAY_HALT_LINE))
    end = time.monotonic() + 2.0
    while run.moving() and time.monotonic() < end:
        time.sleep(0.01)
    run.step()
    said = [text for who, text, _ in hub.lines if who == "roberto"]
    assert g.phase == "fault" and said[-1] == phrases.AWAY_HALT_LINE and "halting: the player stepped away" in logs
    run.execute(actions.Halt("again"))  # the arm is still: nothing
    assert "halt not needed (again): the arm is still" in logs


# spoken stop


def test_a_spoken_stop_halts_a_motion_and_holds_the_next() -> None:
    g = _human_turn(quiet=True)
    g.busy = "place"
    acts = g.on_voice("wait wait wait", 0.0)
    assert [a for a in acts if isinstance(a, actions.Halt)][0].line == phrases.STOP_HALT_LINE and g.voice_hold
    g2 = _human_turn(quiet=True)
    assert _says(g2.on_voice("hold on a second", 0.0))[0] in phrases.VOICE_HOLD_LINES and g2.voice_hold
    assert g2.hold_why() == "asked to wait"
    assert _says(g2.on_voice("okay, go on", 1.0))[0] in phrases.VOICE_RESUME_LINES and not g2.voice_hold


def test_wait_in_a_question_with_the_arm_still_is_no_hold() -> None:
    g = _human_turn(quiet=True)
    acts = g.on_voice("wait, what's the score?", 0.0)
    assert not g.voice_hold and not [a for a in acts if isinstance(a, actions.Halt)]
    assert not VOICE_STOP_COMMAND.search("wait for me to put my cube down please")
    assert VOICE_STOP_COMMAND.search("stop!") and VOICE_STOP_COMMAND.search("roberto, freeze")


# board hand guard


def _cell(mark: str, raw: str) -> SimpleNamespace:
    return SimpleNamespace(mark=mark, raw=raw)


def test_a_reach_over_two_cells_counts_a_new_cube_or_a_cleared_board_does_not() -> None:
    cells = [_cell("", "")] * 9
    one = list(cells)
    one[4] = _cell("", "X")
    assert web_runner.reaching_cells(one) == [4]  # one cube put down: below REACH_CELLS
    arm = list(cells)
    arm[3], arm[4] = _cell("", "O"), _cell("X", "X")
    arm[5] = _cell("", "O")
    assert web_runner.reaching_cells(arm) == [3, 5]
    cleared = [_cell("X", "")] * 3 + [_cell("", "")] * 6
    assert web_runner.reaching_cells(cleared) == []


def test_an_idle_reach_holds_nothing_and_mid_move_only_with_the_flag() -> None:
    g = _human_turn(quiet=True)
    run, _hub, _t, logs = _slow_runner(g)
    reach = [_cell("", "")] * 9
    reach[0], reach[1] = _cell("", "O"), _cell("", "O")
    vf = SimpleNamespace(cells=reach, occluded=False)
    assert not run._intrusion(vf, busy=False) and not logs
    assert g.hand_seen_at > -1e9  # still noted for the double-move hold
    assert not run._intrusion(vf, busy=True)


# The lab's layout (lab.json 2026-12-11): the base at the origin, the board
# along -y, the staging squares beside it at +x.
LAB_CELLS = [(-0.124 + 0.06 * (j % 3), -0.272 - 0.06 * (j // 3)) for j in range(9)]
LAB_SQUARES = [(0.11, -0.235), (0.111, -0.3), (0.112, -0.365), (0.175, -0.234), (0.176, -0.299)]


def _watched(cell: int, square: int | None) -> list[int]:
    path = web_runner.job_path(LAB_CELLS[cell], None if square is None else LAB_SQUARES[square])
    return sorted(set(range(9)) - web_runner.arm_shadow(LAB_CELLS, path))


def test_the_arms_shadow_leaves_the_far_cells_watched() -> None:
    assert _watched(0, 0) == [3, 4, 5, 6, 7, 8]  # row 0 crossed from Square 1: the rest watched
    assert _watched(7, 0) == [0, 3, 6]  # the far middle: the column away from the squares
    assert _watched(1, None) == [0, 2, 3, 4, 5, 6, 7, 8]  # a held cube: only its column hidden
    for cell in range(9):  # never the target itself
        assert cell not in _watched(cell, 0)


def test_mid_move_with_the_flag_halts_on_a_hand_off_the_arms_path() -> None:
    g = _human_turn(quiet=True)
    run, _hub, _t, _logs = _slow_runner(g)
    run.midmove_xy = (LAB_CELLS, LAB_SQUARES)
    g.busy, g.arm = "gesture", "moving"
    run.execute(actions.Gesture("nod"))
    run._target_cell, run._target_square = 7, 0
    path = [_cell("", "")] * 9
    path[7], path[4] = _cell("", "O"), _cell("", "O")  # the arm itself over 4 and 7
    assert not run._intrusion(SimpleNamespace(cells=path, occluded=True), busy=True)
    hand = [_cell("", "")] * 9
    hand[3], hand[6] = _cell("", "O"), _cell("", "O")  # a real hand on the far left
    assert run._intrusion(SimpleNamespace(cells=hand, occluded=False), busy=True)
    run._target_cell, run._target_square = 0, 0
    centre = [_cell("", "")] * 9
    centre[4], centre[5] = _cell("", "O"), _cell("", "O")
    assert run._intrusion(SimpleNamespace(cells=centre, occluded=False), busy=True)
    run.arm.halt()


# spectators


def test_an_audience_gets_one_line_a_visit_and_a_smile_after_a_block_one_a_game() -> None:
    g = _human_turn(quiet=True)
    assert _says(g.on_person(ev("spectators", "1"), 10.0))[0] in phrases.AUDIENCE_LINES
    g.on_person(ev("spectators", "0"), 20.0)
    assert _says(g.on_person(ev("spectators", "2"), 40.0)) == []  # once a visit
    assert _says(g.on_person(ev("spectator_mood", "happy"), 50.0)) == []  # no moment
    g._moment_at = 60.0
    assert _says(g.on_person(ev("spectator_mood", "happy"), 62.0))[0] in phrases.SPECTATOR_SMILE_LINES
    g._moment_at = 70.0
    assert _says(g.on_person(ev("spectator_mood", "happy"), 71.0)) == []  # once a game
    g.presence_live = True
    assert "2 spectators watching (smiling)" in g.live_state()
    faulted = _human_turn(quiet=True)
    faulted.phase = "fault"
    assert _says(faulted.on_person(ev("spectators", "1"), 0.0)) == []  # never over a fault


# talking while moving


def test_a_question_during_a_placement_is_answered_without_a_gesture() -> None:
    g = _human_turn(quiet=True, social_motion=True)
    g.quiet = False
    g.busy, g.phase = "place", "robot"
    acts = g.on_voice("do you like this game?", 0.0)
    assert [a for a in acts if isinstance(a, actions.Chat)] and _moves(acts) == []
    assert not [a for a in acts if isinstance(a, actions.Halt)]
    assert not _moves(g.answer_gesture("Yes, I love it!", "Yes, I love it!", 1.0))  # the arm is busy: no nod
    assert "busy" in g._arm_still()


def test_a_stop_word_in_banter_never_halts_and_a_negated_go_on_never_releases() -> None:
    g = _human_turn(quiet=True)
    g.busy = "place"
    assert not [a for a in g.on_voice("I can't wait to beat you", 0.0) if isinstance(a, actions.Halt)]
    assert [a for a in g.on_voice("please stop", 1.0) if isinstance(a, actions.Halt)]  # stop anywhere
    h = _human_turn(quiet=True)
    h.on_voice("wait", 0.0)
    for line in ("I'm not ready yet", "don't continue", "wait, not yet"):
        h.on_voice(line, 1.0)
        assert h.voice_hold, line
    h.on_voice("ready", 2.0)
    assert not h.voice_hold


def test_a_halt_that_comes_after_the_motion_ended_still_says_why_it_waits() -> None:
    g = _human_turn(quiet=True)
    run, hub, _t, _logs = _slow_runner(g)
    run.execute(actions.Halt("asked to stop", phrases.STOP_HALT_LINE, "Okay, I'll wait."))
    assert [text for who, text, _ in hub.lines if who == "roberto"] == ["Okay, I'll wait."]


def test_a_palm_during_onboarding_still_waits_its_grace() -> None:
    g = _human_turn(quiet=True, personalize=True)
    g._onboarding, g.busy = True, "gesture"
    g.on_person(ev("gesture", "open_palm"), 10.0)
    assert not [a for a in g.tick(10.05) if isinstance(a, actions.Halt)]
    assert [a for a in g.tick(10.0 + phrases.PALM_HALT_EXTRA_S + 0.01) if isinstance(a, actions.Halt)]


def test_a_player_who_shifts_gradually_is_followed_and_a_friend_left_alone_never_takes_over() -> None:
    tr = PR.PlayerTrack()
    tr.pick([PLAYER], 640, 0.0)
    x = PLAYER[0]
    for i in range(1, 8):  # leans right, a bit each frame
        x += 40
        assert tr.pick([(x, 150, 120, 120)], 640, i * 0.1)[0] == (x, 150, 120, 120)
    tr2 = PR.PlayerTrack()
    tr2.pick([PLAYER, (480, 150, 110, 110)], 640, 0.0)  # a friend of their size beside them
    for i in range(1, 50):  # the player walks to the arm; the friend stays 5 s
        assert tr2.pick([(480, 150, 110, 110)], 640, i * 0.1)[0] is None


def test_the_reset_retreat_is_never_halted_for_an_absent_player() -> None:
    g = _human_turn(quiet=True)
    g.busy = "retreat"
    assert not [a for a in g.on_player_gone(phrases.AWAY_HALT_S + 5, 0.0, moving=True) if isinstance(a, actions.Halt)]


def test_a_palm_raised_at_the_end_of_a_motion_is_still_acknowledged() -> None:
    g = _human_turn(quiet=True)
    g.busy = "place"
    g.on_person(ev("gesture", "open_palm"), 0.0)
    g.busy = None  # the placement ended before the halt
    assert _says(g.tick(0.05)) == [phrases.PALM_LINE] and g.palm_hold
    assert _says(g.tick(0.5)) == []


def test_a_held_gesture_is_not_started_under_a_hold_when_the_guard_clears() -> None:
    from core import safety

    g = _human_turn(quiet=True)
    run, _hub, t, _logs = _slow_runner(g, monitor=safety.Monitor(("micro",)))
    run.deferred = actions.Gesture("nod")
    g.voice_hold = True
    for _ in range(6):  # clear frames: the guard releases
        run.monitor.observe(safety.Observation(t[0], "micro"))
    run._guard(t[0])
    assert run.deferred is not None and not run.moving()
    g.voice_hold = False
    run._guard(t[0])
    assert run.deferred is None and run.moving()
    run.arm.halt()


def test_an_unconfirmed_halt_is_asked_again() -> None:
    g = _human_turn(quiet=True)
    g.busy = "place"
    g.on_person(ev("gesture", "open_palm"), 0.0)
    assert [a for a in g.tick(0.3) if isinstance(a, actions.Halt)]
    g.halt_not_confirmed()
    assert [a for a in g.tick(0.4) if isinstance(a, actions.Halt)]


def test_a_palm_raised_before_a_motion_holds_but_never_halts_it() -> None:
    g = _human_turn(quiet=True)
    g.on_person(ev("gesture", "open_palm"), 0.0)  # the arm still: a hold
    g.busy = "retreat"  # a motion that starts anyway (Reset arm clears the hold too)
    assert not [a for a in g.tick(5.0) if isinstance(a, actions.Halt)]


def test_a_hold_from_a_halt_is_not_released_while_the_player_is_still_away() -> None:
    g = _human_turn(quiet=True)
    g.busy = "place"
    assert [a for a in g.on_player_gone(phrases.AWAY_HALT_S + 0.1, 0.0, moving=True) if isinstance(a, actions.Halt)]
    g.busy = None  # halted: the arm still
    g.on_player_gone(phrases.AWAY_HALT_S + 0.3, 0.3, moving=False)
    assert g.away_hold  # 2.3 s gone is still gone, under AWAY_HOLD_S or not
    assert phrases.AWAY_HALT_S == 2.0  # the halt time stays; only the hold and the line got longer


def test_a_board_too_far_to_follow_is_said_hands_on_the_cards_are_not() -> None:
    assert phrases.board_refused_line("moved 74 mm from the last place (limit 60 mm)") == phrases.BOARD_TOO_FAR_LINE
    assert phrases.board_refused_line("turned 4.0 deg from the start-up place (limit 3.0)") == phrases.BOARD_TOO_FAR_LINE
    assert phrases.board_refused_line("tilted 3.0 deg from the last place (limit 2.0): not flat on the table") == phrases.BOARD_NOT_FLAT_LINE
    assert phrases.board_refused_line("not all four board cards in view") == ""
    assert phrases.board_refused_line("the arm is not idle at home, or the guard holds") == ""


def test_too_far_is_said_only_once_the_board_stays_out_not_mid_push() -> None:
    """Desk 2026-12-17: a 27 mm push read 66 mm for a frame mid-push, so he
    said "moved too far" and then followed it ("Got it, all set")."""
    far = "moved 66 mm from the last place (limit 60 mm)"
    line, since = phrases.board_refusal_due(far, 10.0, None)
    assert line == "" and since == 10.0
    line, since = phrases.board_refusal_due("the board is still settling (40.7 mm, 0.22 deg in one frame)", 10.3, since)
    assert line == "" and since is None  # back under the limit: the push went on
    line, since = phrases.board_refusal_due(far, 11.0, since)
    line, since = phrases.board_refusal_due("moved 71 mm from the last place (limit 60 mm)", 11.0 + phrases.BOARD_REFUSED_HOLD_S - 0.1, since)
    assert line == ""  # still too far, but not long enough
    line, _ = phrases.board_refusal_due(far, 11.0 + phrases.BOARD_REFUSED_HOLD_S, since)
    assert line == phrases.BOARD_TOO_FAR_LINE


def test_two_cubes_at_once_is_said_only_once_held_with_no_hand_over_the_board() -> None:
    g = _human_turn(quiet=True)
    ev2 = SimpleNamespace(kind="DOUBLE_MOVE", cell=7, cells=(7, 8))
    g.hand_seen_at = 0.0  # the guard saw a hand over 7 and 8
    assert _says(g._anomaly(ev2, 0.5)) == []
    assert _says(g._anomaly(ev2, 1.2)) == []
    assert _says(g._anomaly(ev2, 2.1))


def test_mid_move_one_cell_held_two_frames_halts_and_every_change_is_logged() -> None:
    g = _human_turn(quiet=True)
    run, _hub, _t, logs = _slow_runner(g)
    run.midmove_xy = (LAB_CELLS, LAB_SQUARES)
    g.busy, g.arm = "gesture", "moving"
    run.execute(actions.Gesture("nod"))
    run._target_cell, run._target_square = 0, 0
    one = [_cell("", "")] * 9
    one[7] = _cell("", "X")  # one cell on the player's side
    vf = SimpleNamespace(cells=one, occluded=False)
    for _ in range(web_runner.MIDMOVE_HOLD_FRAMES - 1):
        assert not run._intrusion(vf, busy=True)
    assert run._intrusion(vf, busy=True)
    assert any(x.startswith("mid-move guard: cells changed [7]") for x in logs)
    run.arm.halt()


def test_a_place_from_the_gripper_watches_its_way_down_from_home() -> None:
    """Lab 2026-12-12: the retried placement on cell 3 (cube in the gripper, no
    square) had only cells 0 and 3 in its shadow; cells 1 and 2 changed under
    the arm coming down from home."""
    cells = [(-0.124 + 0.06 * (j % 3), -0.272 - 0.06 * (j // 3)) for j in range(9)]
    shadow = web_runner.arm_shadow(cells, web_runner.job_path(cells[3], phrases.HOME_XY))
    assert {1, 2, 3} <= shadow
