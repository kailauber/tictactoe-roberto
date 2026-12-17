#!/usr/bin/env bash
# Usage: scripts/check.sh [--fast|--full] [--fix]
set -euo pipefail
cd "$(dirname "$0")/.."

mode=fast
fix=false
for arg in "$@"; do
  case "$arg" in
    --fast|--full) mode=${arg#--} ;;
    --fix) fix=true ;;
    *) echo "Unknown option: $arg" >&2; exit 2 ;;
  esac
done

py=${HRI_PYTHON:-.venv/bin/python}
if ! command -v "$py" >/dev/null; then
  echo 'Set HRI_PYTHON or install .[dev] in .venv (see README.md).' >&2
  exit 1
fi

if $fix; then
  "$py" -m ruff check . --fix
  "$py" -m ruff format core mac tests
else
  "$py" -m ruff check .
fi
"$py" -m mypy core mac infra/game/actions.py
if [[ $mode == full ]]; then
  "$py" -m pytest tests -q --cov=core --cov-report=term
  "$py" scripts/sim_game.py --quiet
  "$py" scripts/lab_smoke.py --sim --yes
else
  "$py" -m pytest tests -q
fi
