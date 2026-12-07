#!/usr/bin/env bash
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
source .venv/bin/activate
REC=$(osascript -e 'POSIX path of (choose folder with prompt "Choose a processed participant folder in data/ (e.g. data/P01):" default location POSIX file "'"$ROOT"'/data")') || exit 0
REC="${REC%/}"
NAME="$(basename "$REC")"
if [[ ! -f "results/$NAME/summary.json" ]]; then
  osascript -e 'display alert "Not processed yet" message "Run Process participant.command on this folder first."'
  exit 1
fi
python tools/pipeline_demo.py --rec "$REC" --results "results/$NAME"
