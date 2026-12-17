"""Pure domain logic for the tic-tac-toe robot.

No ROS, no audio, no camera, no network. Everything here is deterministic and
unit-testable, which is what lets the game be trusted while the I/O layers
around it are still being debugged.
"""

from . import dialogue, frames, game, moves, perception, session

__all__ = ["dialogue", "frames", "game", "moves", "perception", "session"]
