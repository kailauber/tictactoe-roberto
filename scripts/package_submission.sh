#!/usr/bin/env bash
# Archive committed files only. Local models, credentials and caches stay out.
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"

case "${1:-}" in
  '')
    if [[ -n $(git status --porcelain) ]]; then
      echo 'Uncommitted files. Commit first or use --allow-dirty to package HEAD only.' >&2
      exit 1
    fi ;;
  --allow-dirty) echo 'Packaging HEAD only, excluding uncommitted changes.' >&2 ;;
  *) echo 'Usage: scripts/package_submission.sh [--allow-dirty]' >&2; exit 2 ;;
esac

report=$(git log -1 --format=%H -- docs/REPORT.pdf)
if [[ -z $report ]] || ! git diff --quiet "$report" HEAD -- docs/report.typ; then
  echo 'Rebuild and commit docs/REPORT.pdf before packaging.' >&2
  exit 1
fi

mkdir -p dist
out="dist/tictactoe-$(date +%F)-$(git rev-parse --short HEAD).zip"
git archive --format=zip --prefix=tictactoe/ -o "$out" HEAD
unzip -tq "$out"
echo "$out"
