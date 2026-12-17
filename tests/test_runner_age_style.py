"""infra/game/roberto_runner.py: the camera's coarse age bucket seeds the style
of a player who has not chosen one; a spoken style always wins; nothing about
the bucket is said; --no-age-style switches it off; tone-aware line pools."""

from __future__ import annotations

from game import actions, cli, phrases, roberto_game, voices
from game import arm as arm_bridge

from mac.person import PersonEvent

ANNA = {"name": "Anna", "difficulty": "normal", "games_played": 0, "human_wins": 0, "robot_wins": 0, "draws": 0}
AGE_WORDS = ("age", "old", "young", "senior", "adult", "elderly", "year")


def ev(kind: str, value: str = "") -> PersonEvent:
    return PersonEvent(kind, value, 0.0)


def _says(acts: list) -> list[str]:
    return [a.text for a in acts if isinstance(a, actions.Say)]


def _game(**kw: object) -> roberto_game.RobertoGame:
    g = roberto_game.RobertoGame(quiet=True, personalize=True, **kw)
    g.presence_live = g.age_live = True
    return g


def test_each_bucket_seeds_its_style_and_its_pace() -> None:
    for bucket, style in (("young", "fun"), ("adult", "normal"), ("senior", "calm")):
        g = _game()
        acts = g.on_person(ev("age", bucket), 0.0)
        assert g.style == style and not g.style_chosen
        assert acts == []  # nothing said or logged: the seeded style would name the bucket
    assert arm_bridge.arm_speed("normal", 1.0, "fun") == 1.0  # fun never faster than normal
    assert arm_bridge.arm_speed("normal", 1.0, "calm") == 0.8 and arm_bridge.STYLE_SPEECH["calm"] == 0.95
    assert arm_bridge.STYLE_SPEECH["fun"] == 1.04 and arm_bridge.STYLE_SPEECH["normal"] == 1.0


def test_a_spoken_style_beats_the_seed_and_is_remembered() -> None:
    g = _game()
    g.on_person(ev("age", "young"), 0.0)
    g.on_voice("keep it calm", 1.0)
    assert g.style == "calm" and g.style_chosen
    g.player = dict(ANNA)
    prof = g.profile()
    assert prof is not None and prof["style"] == "calm" and prof["style_chosen"] is True
    h = _game()
    h.on_person(ev("age", "young"), 0.0)
    h.use_player(prof)
    assert h.style == "calm"  # the remembered choice, not the camera


def test_a_seeded_style_is_not_remembered_and_goes_with_the_player() -> None:
    g = _game(player=dict(ANNA))
    g.on_person(ev("age", "senior"), 0.0)
    prof = g.profile()
    assert g.style == "calm" and prof is not None and prof["style"] == "normal" and not prof["style_chosen"]
    g.on_person(ev("age", "young"), 1.0)  # once per arrival: the same face read again changes nothing
    assert g.style == "calm"


def test_the_kill_switch_keeps_everyone_normal() -> None:
    g = _game(age_style=False)
    g.on_person(ev("age", "senior"), 0.0)
    assert g.style == "normal"
    assert cli.build_parser().parse_args(["--sim", "--no-age-style"]).no_age_style


def test_a_new_face_is_greeted_in_its_seeded_style() -> None:
    g = _game()
    assert g.on_presence(True, 0.0) == []  # waits for the bucket
    g.on_person(ev("age", "young"), 0.6)
    said = _says(g.on_presence(True, 0.7))
    assert said and said[0] in phrases.ONBOARD_POOL["fun"] and said[0].startswith("Hey")
    s = _game()
    s.on_presence(True, 0.0)
    s.on_person(ev("age", "senior"), 0.5)
    assert _says(s.on_presence(True, 0.6))[0].startswith(("Hello, welcome", "Welcome"))


def test_no_bucket_greets_normally_after_the_wait() -> None:
    g = _game()
    assert g.on_presence(True, 0.0) == []
    said = _says(g.on_presence(True, phrases.AGE_WAIT_S + 0.1))
    assert said and said[0] in phrases.ONBOARD_POOL["normal"]
    g2 = roberto_game.RobertoGame(quiet=True, personalize=True)
    g2.presence_live = True  # no age model: greeted at once
    assert _says(g2.on_presence(True, 0.0))


def test_the_next_player_gets_their_own_seed_after_a_departure() -> None:
    g = _game(player=dict(ANNA))
    g.on_voice("make it fun", 0.0)  # Anna chose fun
    g.on_presence(True, 1.0)
    g.on_presence(False, 2.0)
    g.on_presence(False, 2.0 + phrases.ABSENT_NEW_PLAYER_S + 1)  # Anna left
    g.on_presence(True, 30.0)
    g.on_person(ev("age", "senior"), 30.5)
    acts = g.on_presence(True, 30.6)  # the greeting forgets Anna
    assert g.player is None and g.style == "calm" and not g.style_chosen
    assert _says(acts)[0] in phrases.ONBOARD_POOL["calm"]


def test_no_line_ever_mentions_age() -> None:
    pools = [v for module in (phrases, voices) for k, v in vars(module).items() if k.isupper() and k.endswith(("POOL", "LINES", "LINE"))]
    text = " ".join(str(v) for v in pools).lower()
    for w in AGE_WORDS:
        assert f" {w} " not in text.replace("!", " ").replace(".", " ").replace(",", " "), w


def test_pools_never_repeat_and_follow_the_style() -> None:
    g = roberto_game.RobertoGame(quiet=True)
    for style in phrases.STYLES:
        g.style = style
        lines = [g._styled(phrases.NUDGE_POOL) for _ in range(12)]
        assert all(a != b for a, b in zip(lines, lines[1:], strict=False))
        assert set(lines) <= set(phrases.NUDGE_POOL[style])
    for pool in (phrases.HELLO_POOL, phrases.BYE_POOL, phrases.ONBOARD_POOL, phrases.START_POOL, phrases.CLEAR_RED_POOL, phrases.CLEAR_HAND_POOL,
                 phrases.NUDGE_POOL, phrases.HELLO_BACK_POOL, phrases.ROBOT_START_POOL):  # fmt: skip
        assert set(pool) == set(phrases.STYLES) and all(len(v) >= 2 for v in pool.values())
    assert set(phrases.CHEAT_CALM_LINES) == set(phrases.CHEAT_LINES)


def test_every_board_clear_request_invites_a_phrase_that_works() -> None:
    for line in [*phrases.CLEAR_RED_POOL.values(), *phrases.CLEAR_HAND_POOL.values()]:
        for s in line:
            tail = s.lower().rsplit("tell me", 1)[-1].rsplit("know", 1)[-1]
            asked = tail.replace("once", "").replace("when", "").strip(" .!")
            assert phrases.board_clear_said(asked), s


def test_a_new_game_weaves_the_difficulty_into_a_sentence() -> None:
    g = roberto_game.RobertoGame(quiet=True, personalize=True, player=dict(ANNA, difficulty="hard"))
    seen = set()
    for i in range(6):
        g.phase = "over"
        said = _says(g._start(float(i * 100)))
        assert said and "Difficulty" not in said[0] and "Anna" in said[0]
        seen.add(said[0])
        assert any(m in said[0] for m in phrases.MODE_LINES["hard"])
    assert len(seen) > 1
    g.style = "calm"
    g.phase = "over"
    assert any(s in _says(g._start(900.0))[0] for s in ("A new game", "fresh board", "Let's begin"))
