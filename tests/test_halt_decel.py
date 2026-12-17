"""A halt must brake harder than any move accelerates."""

import re
from pathlib import Path

from core import urscript as us

PLACE = Path(__file__).resolve().parents[1] / "infra" / "tools" / "place.py"


def test_every_stopj_brakes_harder_than_the_fastest_ramp() -> None:
    decels = [float(x) for x in re.findall(r"stopj\(([\d.]+)\)", PLACE.read_text())]
    assert decels, "no stopj found in place.py"
    fastest = max(us.MAX_ACCEL, us.GESTURE_MAX_ACCEL)
    assert all(d >= 2 * fastest for d in decels), decels
