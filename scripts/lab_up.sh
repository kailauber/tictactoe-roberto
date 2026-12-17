#!/usr/bin/env bash
# Lab bring-up ("im in lab"): starts what must be warm on the Mac and runs the
# read-only checks. Moves nothing and never starts the runner: Kai starts it,
# a person at the E-stop.
#
#   scripts/lab_up.sh            casino sheet (primary)
#   scripts/lab_up.sh v2         the v2 sheet
#   scripts/lab_up.sh --loaded   checks with the five black cubes on Squares 1-5
#
# Leaves running: caffeinate (Mac awake), ollama with the chat model loaded,
# whisper-server for local speech. Log: /tmp/hri/lab_up.log.
set -uo pipefail
ROOT="$(cd "$(dirname "$0")/.." && pwd)"
cd "$ROOT"
BOARD=casino LOADED=""
for a in "$@"; do
  case "$a" in
    v2) BOARD=v2 ;;
    casino) BOARD=casino ;;
    --loaded) LOADED=--loaded ;;
    *) echo "usage: scripts/lab_up.sh [casino|v2] [--loaded]"; exit 2 ;;
  esac
done
PY="$ROOT/.venv/bin/python"
LOGS=/tmp/hri; mkdir -p "$LOGS"
MODELS="${HRI_MODELS:-$HOME/Documents/HSLU/HRI/local/models}"
[ -d "$MODELS" ] || MODELS="$HOME/Development/hslu/hri/local/models"
WHISPER_MODEL="${HRI_WHISPER:-$MODELS/ggml-small.en.bin}"
LLM="${HRI_LLM_MODEL:-qwen2.5:7b}"
FIX=0
ok(){ printf '  ok    %s\n' "$*"; }
fix(){ printf '  FIX   %s\n' "$*"; FIX=$((FIX + 1)); }
up(){ curl -s -m 2 "$1" >/dev/null 2>&1; }

echo "1. code"
sha="$(git rev-parse --short HEAD)"
git fetch -q origin 2>/dev/null || true
behind="$(git rev-list --count HEAD..origin/main 2>/dev/null || echo '?')"
dirty="$(git status --porcelain --untracked-files=no | wc -l | tr -d ' ')"
[ "$behind" = 0 ] && ok "main at $sha, up to date with origin" || fix "main at $sha is $behind behind origin/main: git pull --rebase"
[ "$dirty" = 0 ] || echo "        note: $dirty uncommitted file(s) (git status)"
echo "        shoot log: code $sha"

echo "2. Mac"
if pgrep -x caffeinate >/dev/null; then ok "caffeinate already running"; else
  nohup caffeinate -dimsu >/dev/null 2>&1 & disown; ok "caffeinate started (display and Mac stay awake)"; fi
if pgrep -f "roberto_runner.py" >/dev/null; then fix "roberto_runner.py is running: Ctrl-C it before the checks (it holds the cameras)"; fi

echo "3. language model (ollama, $LLM)"
if ! up http://127.0.0.1:11434/api/version; then
  nohup ollama serve > "$LOGS/ollama.log" 2>&1 & disown
  for _ in $(seq 1 30); do up http://127.0.0.1:11434/api/version && break; sleep 1; done
fi
if ! up http://127.0.0.1:11434/api/version; then fix "ollama does not answer (log $LOGS/ollama.log)"
elif ! curl -s -m 5 http://127.0.0.1:11434/api/tags | grep -qF "\"name\":\"$LLM\""; then fix "model $LLM not pulled: ollama pull $LLM (on a fast network)"
else
  t0=$(date +%s)
  curl -s -m 120 http://127.0.0.1:11434/api/generate \
    -d "{\"model\":\"$LLM\",\"prompt\":\"hi\",\"stream\":false,\"keep_alive\":\"4h\",\"options\":{\"num_predict\":1}}" >/dev/null \
    && ok "$LLM loaded and kept warm 4 h ($(( $(date +%s) - t0 )) s)" || fix "$LLM did not answer the warm-up"
fi

echo "4. local speech in (whisper-server)"
if [ ! -x /opt/homebrew/bin/whisper-server ]; then fix "whisper-server not installed: the page uses Web Speech"
elif [ ! -f "$WHISPER_MODEL" ]; then fix "no whisper model at $WHISPER_MODEL: the page uses Web Speech"
else
  running="$(ps -eo args= | grep "[w]hisper-server" || true)"
  if [ -n "$running" ] && ! printf '%s' "$running" | grep -qF "$WHISPER_MODEL"; then pkill -f "[w]hisper-server"; sleep 1; fi
  if ! up http://127.0.0.1:8178; then
    nohup /opt/homebrew/bin/whisper-server -m "$WHISPER_MODEL" --host 127.0.0.1 --port 8178 -nt -sns -nth 0.7 \
      > "$LOGS/whisper.log" 2>&1 & disown
  fi
  ready=""
  for _ in $(seq 1 90); do
    if curl -s -m 3 -F file=@"$ROOT/tests/data/ready.wav" -F response_format=text \
         http://127.0.0.1:8178/inference 2>/dev/null | grep -qi '[a-z]'; then ready=1; break; fi
    sleep 1
  done
  [ -n "$ready" ] && ok "whisper-server ready ($(basename "$WHISPER_MODEL"), 127.0.0.1:8178)" \
    || fix "whisper-server not transcribing yet (log $LOGS/whisper.log)"
fi

echo "5. speech out (Kokoro)"
if [ -f "$HOME/.hri/kokoro/kokoro-v1.0.int8.onnx" ] && [ -f "$HOME/.hri/kokoro/voices-v1.0.bin" ]; then
  ok "Kokoro model and voices in ~/.hri/kokoro"
else fix "Kokoro files missing in ~/.hri/kokoro: the runner falls back to say or the browser"; fi

echo
echo "== lab_start.py --check $LOADED (HRI_BOARD=$BOARD): NUC, robot, lab.json and slack, person reader, D435, board"
HRI_BOARD="$BOARD" "$PY" scripts/lab_start.py --check $LOADED
rc=$?
echo
if [ "$FIX" = 0 ] && [ "$rc" = 0 ]; then echo "lab_up: everything above is ok."
else echo "lab_up: $FIX bring-up FIX line(s), lab_start exit $rc: fix those first."; fi
echo "Camera and sheet set up again since the last session? Follow README.md#lab-setup (sheet under the arm,"
echo "board_ref.png, then one start with --board-at-lab --board-checked); else the plain start."
exit $(( FIX > 0 || rc != 0 ))
