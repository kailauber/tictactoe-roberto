"""Open palm: a raised palm often failed to register. MediaPipe
put "None" on top; the hand's own shape (palm_shape) now lets Open_Palm count
from PALM_SHAPE_SCORE, as the thumbs do. Every other gate is unchanged."""

from __future__ import annotations

from mac import person as PR  # noqa: N812


def _hand(fingers: str = "up", wrist: tuple[float, float] = (0.5, 0.5)) -> list[tuple[float, float, float]]:
    """21 landmarks in frame shares: "up" an upright open palm, "curled" a fist,
    "flat" fingers straight out sideways (a hand reaching over the board),
    "two" a victory sign (index and middle out)."""
    wx, wy = wrist
    s = 0.1  # hand size (wrist to middle knuckle) in frame shares
    pts = [(wx, wy, 0.0)] * 21
    pts[1], pts[2], pts[3], pts[4] = ((wx - 0.04, wy - 0.02, 0.0), (wx - 0.06, wy - 0.04, 0.0),
                                      (wx - 0.08, wy - 0.06, 0.0), (wx - 0.10, wy - 0.07, 0.0))  # fmt: skip
    for k, (mcp, pip, dip, tip) in enumerate(((5, 6, 7, 8), (9, 10, 11, 12), (13, 14, 15, 16), (17, 18, 19, 20))):
        x = wx - 0.03 + 0.02 * k
        out = fingers == "up" or (fingers == "two" and k < 2)
        if fingers == "flat":
            pts[mcp], pts[pip], pts[dip], pts[tip] = ((wx + s, wy - 0.01 * k, 0.0), (wx + 1.4 * s, wy, 0.0),
                                                      (wx + 1.7 * s, wy, 0.0), (wx + 2.0 * s, wy, 0.0))  # fmt: skip
        elif out:
            pts[mcp], pts[pip], pts[dip], pts[tip] = ((x, wy - s, 0.0), (x, wy - 1.4 * s, 0.0),
                                                      (x, wy - 1.7 * s, 0.0), (x, wy - 2.0 * s, 0.0))  # fmt: skip
        else:  # curled back toward the palm
            pts[mcp], pts[pip], pts[dip], pts[tip] = ((x, wy - s, 0.0), (x, wy - 1.3 * s, 0.0),
                                                      (x, wy - 1.0 * s, 0.0), (x, wy - 0.8 * s, 0.0))  # fmt: skip
    return pts


def test_the_shape_of_an_upright_open_palm() -> None:
    assert PR.palm_shape(_hand("up"))
    assert not PR.palm_shape(_hand("curled"))
    assert not PR.palm_shape(_hand("two"))  # two fingers curled
    assert not PR.palm_shape(_hand("flat"))  # straight but not upright: reaching over the board
    assert not PR.palm_shape(None) and not PR.palm_shape([(0.5, 0.5, 0.0)] * 5)


def test_an_open_palm_under_none_counts_only_with_its_shape() -> None:
    choose = PR.choose_gesture
    weak = {"None": 0.6, "Open_Palm": 0.3}
    assert choose(weak, _hand("up")) == "open_palm"
    assert choose(weak, _hand("curled")) == "none"
    assert choose(weak, _hand("flat")) == "none"
    assert choose(weak) == "none"  # no landmarks: as before
    assert choose({"None": 0.6, "Open_Palm": 0.2}, _hand("up")) == "none"  # under PALM_SHAPE_SCORE
    assert choose({"Victory": 0.6, "Open_Palm": 0.3}, _hand("up")) == "victory"  # a sure other sign on top
    assert choose({"Open_Palm": 0.7}, _hand("curled")) == "open_palm"  # a sure palm needs no shape (as before)


def test_a_weak_palm_still_needs_to_be_raised() -> None:
    low = _hand("up", wrist=(0.5, 0.9))  # at the table: below SIGN_FLOOR_Y
    assert PR.choose_gesture({"None": 0.6, "Open_Palm": 0.3}, low) == "open_palm"
    assert not PR.hand_raised(low, "open_palm")  # the reader drops it there (_gesture_events)


def test_a_weak_palm_that_moves_is_a_wave_not_a_hold() -> None:
    from types import SimpleNamespace

    st = PR.PersonState()
    events = []
    for i in range(8):  # 0.7 s, the wrist swinging 0.12 of the frame width
        x = 0.5 + (0.06 if i % 2 else -0.06)
        r = SimpleNamespace(t=i * 0.1, hand=_hand("up", wrist=(x, 0.4)), gesture="open_palm",
                            player=None, face=None, size=(640, 480))  # fmt: skip
        events += [e.value for e in st._gesture_events(r)]
    assert "open_palm" not in events
    still = PR.PersonState()
    held = []
    for i in range(8):
        r = SimpleNamespace(t=i * 0.1, hand=_hand("up", wrist=(0.5, 0.4)), gesture="open_palm",
                            player=None, face=None, size=(640, 480))  # fmt: skip
        held += [e.value for e in still._gesture_events(r)]
    assert "open_palm" in held
