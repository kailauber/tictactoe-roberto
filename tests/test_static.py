"""Shell, submission, architecture and browser contracts."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
SHELL = sorted(p for folder in ("mac", "infra/tools", "scripts") for p in (ROOT / folder).glob("*.sh"))


@pytest.mark.parametrize("script", SHELL, ids=lambda p: p.name)
def test_shell_script_parses(script: Path) -> None:
    r = subprocess.run(["bash", "-n", str(script)], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr


@pytest.mark.parametrize("script", SHELL, ids=lambda p: p.name)
def test_shell_script_is_executable(script: Path) -> None:
    assert script.stat().st_mode & 0o111, f"{script.name} is not executable"


def test_shell_expansions_before_ellipses_are_braced() -> None:
    """ "$LLM…" makes bash look up a variable named LLM…, which under set -u
    aborts the script."""
    for script in SHELL:
        bad = re.findall(r"\$[A-Za-z_][A-Za-z_0-9]*\u2026", script.read_text())
        assert not bad, f"{script.name}: unbraced {bad}"


def test_submission_excludes_private_files() -> None:
    if (ROOT / ".git").exists():
        files = subprocess.check_output(["git", "ls-files"], cwd=ROOT, text=True).splitlines()
    else:
        files = [str(p.relative_to(ROOT)) for p in ROOT.rglob("*")
                 if p.is_file() and ".venv" not in p.parts]
    assert files
    for name in files:
        path = Path(name)
        assert ".credentials" not in path.parts, name
        assert path.suffix not in {".key", ".pem"}, name
        assert path.name != ".env" and not path.name.startswith(".env."), name


def test_no_hardcoded_credentials_in_source() -> None:
    assignment = re.compile(r"""(?i)\b(password|passwd|api_key|access_token)\s*=\s*["'][^"']+["']""")
    for folder in ("core", "mac", "infra", "ros2_ws", "scripts", "tests"):
        for path in (ROOT / folder).rglob("*.py"):
            assert not assignment.search(path.read_text()), path.name


def test_core_imports_only_the_stdlib() -> None:
    """I-17. This is what keeps the rules verifiable while the I/O around them
    is being debugged."""
    import ast
    import sys

    std = set(sys.stdlib_module_names)
    violations: list[str] = []
    for f in sorted((ROOT / "core").glob("*.py")):
        for node in ast.walk(ast.parse(f.read_text())):
            names: list[str] = []
            if isinstance(node, ast.Import):
                names = [a.name.split(".")[0] for a in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                names = [node.module.split(".")[0]]
            violations += [
                f"{f.name}: {n}" for n in names if n not in std and n != "core"
            ]
    assert not violations, f"core/ must stay pure: {violations}"


def test_core_does_not_import_the_adapters() -> None:
    """I-18. Dependencies point inward: core knows nothing of mac or ros2_ws."""
    for f in sorted((ROOT / "core").glob("*.py")):
        body = f.read_text()
        assert "import mac" not in body and "from mac" not in body, f.name
        assert "rclpy" not in body, f.name


def test_only_the_session_mutates_the_board() -> None:
    """I-5. Two writers is how a square gets two tokens.

    `apply_move` returns a new board and is the only way a mark is placed;
    outside core/game.py and core/session.py nothing may assign into a board.
    """

    offenders: list[str] = []
    for f in list((ROOT / "mac").glob("*.py")) + list(
        (ROOT / "ros2_ws/src/hri_tictactoe/hri_tictactoe").glob("*.py")
    ):
        for line in f.read_text().splitlines():
            if re.search(r"\bboard\[[^\]]+\]\s*=", line) and "==" not in line:
                offenders.append(f"{f.name}: {line.strip()[:60]}")
    assert not offenders, f"only core may write to a board: {offenders}"


def test_credentials_directory_is_ignored() -> None:
    assert ".credentials/" in (ROOT / ".gitignore").read_text()


def test_mic_and_voice_start_without_a_click() -> None:
    """The voice box starts its mic and voice on load (no click overlay), the
    game page turns its Mic on only on /play (never on /operator, which may
    run on a second device) and yields to a voice box on the shared channel,
    and voice.js wakes an AudioContext Chrome holds."""
    web = ROOT / "infra" / "web" / "static"
    box = (web / "voicebox.html").read_text()
    assert re.search(r'<div id="start"[^>]*\bhidden\b', box)
    assert "  start();\n" in box and 'postMessage("voicebox")' in box
    page = (web / "index.html").read_text()
    assert 'postMessage("who")' in page and '$("mic").checked = true' in page
    assert 'e.data === "voicebox"' in page
    assert "micOnLoad && !boxOpen" in page and "const micOnLoad = /^\\/play" in page
    assert "wakeOnGesture(ctx)" in (web / "voice.js").read_text()
