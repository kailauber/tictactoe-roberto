"""Process defaults and import paths; every game module imports this first."""
import os
import sys
from pathlib import Path

os.environ.setdefault("HRI_SPEED_SCALE", "1.0")
os.environ.setdefault("HRI_GUARD", "0")

ROOT = Path(__file__).resolve().parents[2]
for _p in (
    ROOT / "ros2_ws/src/hri_tictactoe",
    ROOT / "infra/tools",
    ROOT / "infra",
    ROOT,
):
    if str(_p) not in sys.path:
        sys.path.insert(0, str(_p))
