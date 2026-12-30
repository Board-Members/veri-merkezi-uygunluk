#!/usr/bin/env bash
# Rebuilds every number, table and figure of the report into out/.
# Needs Python 3.12 with the packages in requirements.txt:  pip install -r requirements.txt
set -euo pipefail
cd "$(dirname "$0")"
PY="${PY:-python3}"
"$PY" scripts/report.py
"$PY" scripts/figures.py
