#!/usr/bin/env python3
"""Try the person reader at the desk: the laptop camera, events printed live.

    .venv/bin/python scripts/person_check.py              the MacBook camera, found by name
    .venv/bin/python scripts/person_check.py --index 1    another camera
    .venv/bin/python scripts/person_check.py --seconds 30
    .venv/bin/python scripts/person_check.py --debug      what it sees, twice a second

Expected: "arrived" when you sit in front of it; a raised thumbs up, thumbs
down, open palm and a wave each print once; a held smile prints "mood
happiness"; leaving the picture prints "left". Nothing moves.

--debug adds one line twice a second: the frame size, the face (px, score),
each hand (MediaPipe's top category and score, the thumb up and down scores,
the wrist, raised or low, its distance from the face in face widths, and why
its sign does not count), FER+'s top three, the smoothed mood, the last event.
"""

from __future__ import annotations

import argparse
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from mac import person as PR  # noqa: E402, N812
from mac import safety_eye as SE  # noqa: E402, N812

DEBUG_EVERY_S = 0.5


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--index", type=int, default=None, help="camera index (default: the MacBook camera)")
    ap.add_argument("--seconds", type=float, default=60.0)
    ap.add_argument("--debug", action="store_true", help="print what the reader sees twice a second")
    a = ap.parse_args(argv)
    index = a.index if a.index is not None else PR.person_camera_index(SE.system_cameras())
    if index is None:
        print("no MacBook camera found: pass --index")
        return 1

    def log(line: str) -> None:
        if not line.startswith(PR.DEBUG_PREFIX):  # the reader's own once-a-second line: printed below
            print(line)

    reader = PR.PersonReader(index, log=log, debug=a.debug)
    print(f"camera {index}: watching for {a.seconds:.0f} s (Ctrl-C ends)")
    t0 = time.monotonic()
    shown = -1e9
    try:
        while (now := time.monotonic()) - t0 < a.seconds:
            for e in reader.poll():
                print(f"{e.t - t0:6.1f} s  {e.kind:8s} {e.value}")
            tel = reader.telemetry() if a.debug else None
            if tel is not None and now - shown >= DEBUG_EVERY_S:
                shown = now
                print(f"{now - t0:6.1f} s  {PR.format_telemetry(tel)}")
            time.sleep(0.1)
    except KeyboardInterrupt:
        pass
    finally:
        reader.stop()
    return 0


if __name__ == "__main__":
    sys.exit(main())
