#!/usr/bin/env bash
# One command for the lab: Roberto with the lab defaults, the
# log in ~/.hri/runner-<date>.log. Extra arguments go to the runner (debugging:
# --person-debug, --level hard, --no-small-talk, ...). When the runner
# refuses to start for a usual reason this script does the fix with you and
# starts again (at most 8 starts):
#   - his own stale halt: lifted (one set with place.py halt: named, it stops)
#   - arm not at home: home at half speed (after a stop: unlock on the pendant first)
#   - protective stop, E-stop, pendant not in Remote: asked to fix, checked again
#   - camera bumped, sheet changed, touch-offs re-taught, offset out of reach,
#     or an unfinished re-mount: the re-mount (cell 0, the empty-board picture)
#   - sheet slid: keep it (--board-where-seen) or re-mount
#   - board_ref.png stale or missing: retaken; sheet too far: put it back
#   - cards out of view, a jittery picture: fix it, Enter
#   - D435 or NUC missing: named, it stops
# Once he runs, cubes left on the cells, a nudged or moved board and a hand
# over the board are the runner's. Moves the arm: a person at the E-stop, every run.
set -u
cd "$(dirname "$0")/.." || exit 1
mkdir -p ~/.hri
log=~/.hri/runner-$(date +%F).log
# Shoot defaults: full scale, normal level (difficulty by voice
# per shot); both overridable: HRI_SPEED_SCALE=0.5 scripts/roberto.sh --level easy
export HRI_SPEED_SCALE=${HRI_SPEED_SCALE:-1.0}
PY=.venv/bin/python
defaults=(--execute --estop-confirmed --staging-squares 5 --level normal
          --no-absent-halt --away-go-on --midmove-board-halt --knock-off --cheat-gestures --addressed-only --follow-board-far)
extra=()
out=$(mktemp)
trap 'rm -f "$out"' EXIT

ask() { read -r -p ">> $1 " REPLY; }
has() { local p; for p in "$@"; do grep -qF -- "$p" "$out" && return 0; done; return 1; }  # any of the texts

board_ref() {
  ask "Board and squares empty, hands out of the camera's view? Enter takes the empty-board picture."
  $PY infra/tools/vision.py board-ref
}

# Not at home at start-up: he goes home himself (half speed; place.py plans the
# path inside the table envelope and refuses one it can't: then the pendant).
# Roberto's own halt (a guard, palm or spoken stop before a Ctrl-C) blocks
# every move ("travel: halted"); only his is lifted, never one set with place.py halt.
lift_own_halt() {
  $PY - <<'EOF' 2>/dev/null
import sys
sys.path.insert(0, "infra/tools")
import place as P
try:
    left = P.clear_halt(owner="roberto")
except BaseException:  # no answer from the NUC (place.py raises SystemExit with the reason)
    sys.exit(2)
sys.exit(0 if left else 1)
EOF
  case $? in
    0) return 0 ;;
    1) echo ">> Another halt is set (place.py halt): lift it on purpose (place.py clear-halt), then run this again."; return 1 ;;
    *) echo ">> The robot's NUC is not reachable: the Mac on the airobotics WiFi (scripts/find_nuc.sh), then run this again."; return 1 ;;
  esac
}

robot_ok_or_ask() {  # a protective stop, the E-stop or Local mode: asked to fix on the pendant
  local why
  why=$($PY -c 'import sys; sys.path.insert(0, "infra/tools"); import place as P; ok, why = P.robot_ok(); print(why)' 2>&1 | tail -1)
  [[ -z $why ]] && return 0
  echo ">> The robot is not ready: $why"
  ask "On the pendant: read the Log line (note a protective stop's cause), release the E-stop, unlock, set Remote. Enter to check again (Ctrl-C quits)."
  return 1
}

go_home() {
  echo ">> The arm is not at home: it goes home now (half speed)."
  lift_own_halt || return 1
  for _ in 1 2 3; do
    robot_ok_or_ask || continue
    HRI_SPEED_SCALE=0.5 $PY infra/tools/place.py home --execute --estop-confirmed && return 0
    ask "Going home failed (output above). Clear the cause (pendant, hands, cubes in the way), Enter to try again (Ctrl-C quits)."
  done
  return 1
}

remount() {
  echo ">> The camera was bumped (or the sheet is off its place): the sheet goes back under the arm."
  echo ">> The arm (half speed) stops over cell 0. Slide the SHEET (never the arm) until its printed"
  echo ">> mark is right under the fingertips, keeping the sheet square to the table, then Enter."
  ask "Person at the E-stop, board and squares empty? Enter to start (Ctrl-C quits)."
  touch "$pending"  # until it is done: a later start must not retake the picture over a moved camera
  go_home || return 1
  $PY infra/tools/place.py grip close || return 1
  while true; do
    # Cell 0 only: the sheet's turn is not checked, so keep it square.
    HRI_SPEED_SCALE=0.5 $PY infra/tools/place.py check 0 --execute --estop-confirmed || return 1
    ask "Was cell 0 right under the fingertips? [Y/n] n: again"
    [[ $REPLY == [nN]* ]] || break
  done
  board_ref || return 1
  ask "Put the five black cubes on Squares 1-5, then Enter to start the game."
  rm -f "$pending"
  drop_where_seen
  extra+=(--board-at-lab --board-checked)
}

# --board-where-seen and --board-at-lab exclude each other (lab 2026-12-12: argparse refused).
drop_where_seen() {
  local keep=() f
  for f in ${extra[@]+"${extra[@]}"}; do [[ $f == --board-where-seen ]] || keep+=("$f"); done
  extra=(${keep[@]+"${keep[@]}"})
}

# The board camera first, before any motion or picture (lab 2026-12-12: the
# D435 came up as its infrared stream only, and the re-mount took the
# empty-board picture from it).
cam_ok() {
  local c
  c=$($PY infra/tools/camcheck.py cameras 2>/dev/null)
  if grep -q "grey infrared" <<<"$c" || ! grep -q "^board  [^-]" <<<"$c"; then
    echo ">> The D435's colour picture is not on this Mac (only its infrared one, or no board camera)."
    echo ">> Unplug the D435, wait 5 s, plug it straight into a USB-C port of the Mac (no hub, the USB 3"
    echo ">> cable), close any other app or browser tab using a camera, then press Enter."
    return 1
  fi
}
until cam_ok; do ask "Enter to check the camera again (Ctrl-C quits)."; done

# A re-mount that did not finish (lab 2026-12-11: going home failed, the next
# start retook board_ref.png over the bumped camera and missed the cube) runs first.
pending=~/.hri/remount_pending
# `scripts/roberto.sh --remount`: reset the board's place on purpose (a new or
# re-taped sheet): the re-mount runs first, then the game.
if [[ ${1-} == --remount ]]; then shift; touch "$pending"; fi
if [[ -f $pending ]]; then
  echo ">> The last re-mount did not finish: it runs again first."
  remount || exit 1
fi

# A stale halt of his own from the last run (Ctrl-C after a stop) is lifted
# before the first move; one set with place.py halt stays (the start refuses).
lift_own_halt || exit 1

# Every usual start-up refusal is fixed here, then he starts again. Cubes left
# on the cells, a board nudged or moved during play, a hand over the board:
# the runner handles those itself once it runs. At most `tries` starts.
# The voice box (/) and the operator page (/operator) in one Chrome window of
# its own profile, once Roberto's server answers: one browser,
# so the operator page leaves the mic and voice to the voice box (BroadcastChannel);
# the mic allowed and audio started without a click. Roberto's voice plays on the
# Mac (Kokoro). HRI_NO_BROWSER=1: open nothing.
open_pages() {
  [[ -n ${HRI_NO_BROWSER-} ]] && return 0
  local chrome="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
  [[ -x $chrome ]] || { echo ">> Chrome not found: open http://127.0.0.1:8000/ and /operator by hand."; return 0; }
  (
    for _ in $(seq 1 120); do  # up to 2 min for the start-up
      curl -fs -o /dev/null http://127.0.0.1:8000/state && break
      sleep 1
    done
    pgrep -f "user-data-dir=$HOME/.hri/chrome-roberto" >/dev/null && exit 0  # already open from the last start
    "$chrome" --user-data-dir="$HOME/.hri/chrome-roberto" --no-first-run --no-default-browser-check \
      --autoplay-policy=no-user-gesture-required --use-fake-ui-for-media-stream \
      --new-window http://127.0.0.1:8000/ http://127.0.0.1:8000/operator >/dev/null 2>&1 &
  ) &
}
open_pages

tries=8
for ((n = 1; n <= tries; n++)); do
  : >"$out"
  $PY -u infra/game/roberto_runner.py "${defaults[@]}" ${extra[@]+"${extra[@]}"} "$@" 2>&1 \
    | tee -a "$log" | tee "$out"
  has "Roberto is at" && exit 0  # it ran: a quit or a crash after start-up is not a start-up refusal
  if has "the arm is not at home"; then
    if [[ ${homed-} ]]; then echo ">> Still not at home after going home: bring it home on the pendant."; exit 1; fi
    go_home || { echo ">> It could not go home by itself: bring it home on the pendant, then run this again."; exit 1; }
    homed=1; continue
  fi
  homed=
  if has "pendant is not in Remote" "safety status is not NORMAL" "PROTECTIVE_STOP"; then
    until robot_ok_or_ask; do :; done
  elif has "board not found in the settled frames"; then
    ask "The camera can't see 3 of the 4 corner cards (a hand, a cube or glare on them?). Fix it, Enter to try again."
  elif has "board pose is too noisy"; then
    ask "The board picture is jittery: no sun or flicker on the board, all four cards in view, nothing moving. Enter to try again."
  elif has "the sheet slid" && [[ " ${extra[*]-} " != *" --board-where-seen "* ]]; then
    ask "The sheet slid a little from its place. Keep it where it is? [Y/n] n: put it back under the arm"
    if [[ $REPLY == [nN]* ]]; then remount || exit 1; else extra+=(--board-where-seen); fi
  elif has "out of the arm's reach there"; then
    # A kept board (--board-where-seen) too far from the arm (lab 2026-12-12: cell 6 out of
    # reach at 62 mm): slide it back and ask again, no re-mount.
    drop_where_seen
    ask "The board is too far from the arm (a cell is out of reach): slide it about 3 cm toward the arm, keep it square, then Enter."
  elif has "camera was moved or re-mounted" "board sheet changed" "made for other touch-offs" \
      "offset could not be restored" "README.md#lab-setup"; then
    remount || exit 1
  elif has "retake it (vision.py board-ref" "board_ref.png missing" "board-ref with an empty board" "unreadable; take it again" \
      "board_ref.png: the board camera gives the D435's grey infrared"; then
    # an empty-board picture taken from the infrared stream (lab 2026-12-12): the camera is fine now, the picture is not
    board_ref || exit 1
  elif has "put it back on the tape" "put it closer to the tape"; then
    ask "The sheet is too far from its place: slide it back onto its tape marks, then Enter."
  elif has "D435" "infrared" "USB 2" "RealSense"; then
    echo ">> Board camera problem: plug the D435 straight into the Mac with the USB 3 cable, then run this again."; exit 1
  elif has "not reachable" "NUC" "Connection refused" "timed out"; then
    echo ">> The robot's NUC is not reachable: the Mac on the airobotics WiFi (scripts/find_nuc.sh), then run this again."; exit 1
  else
    echo ">> Start refused for a reason this script does not know (last lines above). Fix it, then run this again."; exit 1
  fi
done
echo ">> $tries starts refused in a row: stopping. Read the last refusal above."
exit 1
