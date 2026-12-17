#!/usr/bin/env bash
# Render the German report and enforce the module's page limit.
set -euo pipefail
cd "$(dirname "$0")/.."
typst compile docs/report.typ docs/REPORT.pdf
python3 - <<'PY'
import re
n = max(int(c) for c in re.findall(rb"/Type\s*/Pages\s*/Count\s*(\d+)", open("docs/REPORT.pdf", "rb").read()))
print(f"docs/REPORT.pdf: {n} pages (limit 5)")
if n > 5:
    raise SystemExit("Report exceeds the five-page limit")
PY
