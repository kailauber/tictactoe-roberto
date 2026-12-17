"""Characterisation: what these types look like once serialised.

Written before migrating `str, Enum` to `enum.StrEnum` (T-008). The two differ
in `str()` and f-strings but not in `json.dumps`, and these types cross the
websocket and ROS as JSON. This pins the shapes that actually travel, so the
migration is verifiable rather than hopeful.
"""

from __future__ import annotations

import json
import random

from core.perception import Gesture
from core.reconcile import Verdict
from core.session import Reject, Session, State


def test_outcome_serialises_to_plain_strings() -> None:
    s = Session(rng=random.Random(0))
    out = s.start()
    d = out.as_dict()
    assert d["state"] == "human_turn"
    assert json.loads(json.dumps(d))["state"] == "human_turn"


def test_a_rejection_serialises_its_reason() -> None:
    s = Session(rng=random.Random(0))
    s.start()
    s.human_move(4)
    s.robot_move()
    out = s.human_move(4)
    d = out.as_dict()
    assert d["reject"] == "occupied"
    assert json.dumps(d)


def test_status_serialises_the_state() -> None:
    s = Session(rng=random.Random(0))
    s.start()
    assert json.loads(json.dumps(s.status()))["state"] == "human_turn"


def test_enum_members_json_encode_as_their_values() -> None:
    """The property the websocket layer rely on."""
    cases = {
        "state": State.HUMAN_TURN,
        "reject": Reject.OCCUPIED,
        "verdict": Verdict.HUMAN_MOVED,
        "gesture": Gesture.THUMBS_UP,
    }
    encoded = json.loads(json.dumps(cases))
    assert encoded == {
        "state": "human_turn",
        "reject": "occupied",
        "verdict": "human_moved",
        "gesture": "thumbs_up",
    }


def test_members_compare_equal_to_their_strings() -> None:
    assert State.OVER == "over"
    assert Gesture.NONE == "none"


def test_value_access_is_the_plain_string() -> None:
    assert Verdict.TOO_MANY.value == "too_many"
