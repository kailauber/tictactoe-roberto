#!/usr/bin/env python3
"""Start the web game from a source checkout."""
import sys
from pathlib import Path

_infra = str(Path(__file__).resolve().parents[1])
if _infra not in sys.path:
    sys.path.insert(0, _infra)

from game.cli import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main())
