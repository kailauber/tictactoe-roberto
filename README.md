# TicTac-RoberToe

HSLU · Human-Robot Interaction · Gruppe 5 · Kai Lauber, Fabian Josef Arnold

A person plays red cubes on a printed board. Roberto, a UR3e arm, plays black.
The board camera reads each move. A second camera and microphone let Roberto
respond to smiles, gestures and speech. The game rules decide where to play.

[Project report (PDF, German)](docs/REPORT.pdf) · [Printable board (A3)](docs/markers/board_a3_clean.pdf)

## Play without hardware

From the extracted folder on macOS or Linux:

```sh
python3.12 -m venv .venv
.venv/bin/python -m pip install -e '.[dev]'
.venv/bin/python infra/game/roberto_runner.py --sim --no-person --no-llm --no-personalize --tts browser
```

Open [the operator page](http://127.0.0.1:8000/operator), select **New Game**,
click an empty cell and choose **X**. Roberto replies with **O**. Stop with Ctrl-C.
Run `scripts/check.sh --full` for the tests and simulated game.

## Lab setup

Live operation requires a trained person at the E-stop and the calibrated lab setup.
The software is not safety-rated. Never move toward pendant +Y (the wall).
After remounting the camera, verify the sheet against the taught positions at
cell 0 and staging squares 1 and 5. Retake the empty-board reference before
starting. Never override a position mismatch to bypass calibration.

We used Claude Code and OpenCode to write and review code under our direction and against tests we specified.
