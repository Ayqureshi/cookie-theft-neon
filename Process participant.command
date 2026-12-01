#!/usr/bin/env bash
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
source .venv/bin/activate
REC=$(osascript -e 'POSIX path of (choose folder with prompt "Choose the participant folder (Neon export + presenter log):" default location POSIX file "'"$ROOT"'/data")') || exit 0
REC="${REC%/}"
NAME="$(basename "$REC")"
LOG=$(ls "$REC"/cookie_theft_log*.csv "$REC"/presenter_log*.csv 2>/dev/null | head -1 || true)
if [[ -z "$LOG" ]]; then
  osascript -e 'display alert "No presenter log found" message "The border width will be measured from the scene video instead. If you have the cookie_theft_log_….csv, cancel this run, copy it into the folder and start again." buttons {"Cancel", "Continue"} default button "Continue" cancel button "Cancel"' >/dev/null || exit 0
  LOGARG=()
else
  LOGARG=(--log "$LOG")
fi
python tools/neon_pipeline.py --rec "$REC" "${LOGARG[@]}" --template aoi_template \
       --masks23 ciu23_masks --out "results/$NAME" --qa-video
if python -c "import mlx_whisper" 2>/dev/null || python -c "import whisper" 2>/dev/null; then
  python tools/align_speech.py --rec "$REC" --results "results/$NAME"
else
  echo "(Speech step skipped: Whisper not installed - run 'bash setup.sh --extras' to enable it.)"
fi
python tools/features.py --results "results/$NAME"
open "results/$NAME"
echo; read -n 1 -s -r -p "Done. Press any key to close."
