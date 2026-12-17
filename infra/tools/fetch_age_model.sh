#!/usr/bin/env bash
# Optional: the coarse age net (onnx/models age_googlenet, Adience, ONNX, 23 MB,
# Apache-2.0) that seeds a new player's style (mac/person.py AGE_*,
# roberto_runner AGE_STYLE). Not committed; fetch once per machine. Without it
# the runner starts everyone in the normal style. Delete the file (or run with
# --no-age-style) to switch it off. No gender model is fetched.
set -euo pipefail
DIR="${1:-$HOME/.hri/age}"
mkdir -p "$DIR"

echo "-> age_googlenet.onnx (~23 MB)"
curl -4 -fL -o "$DIR/age_googlenet.onnx" \
  "https://github.com/onnx/models/raw/main/validated/vision/body_analysis/age_gender/models/age_googlenet.onnx"

# Pinned 2026-12-05: a changed upstream file stops here, not in the reader.
( cd "$DIR" && shasum -a 256 -c - ) <<'SUMS'
fa2a3228e425056aa2b080b3afd3cf607327c86616e952602ed67b5fc16ab356  age_googlenet.onnx
SUMS
ls -lh "$DIR"
echo "done. The person reader loads it from $DIR at start."
