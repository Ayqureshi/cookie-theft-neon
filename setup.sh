#!/usr/bin/env bash
# Set up the Cookie Theft / Neon project on this Mac: Python environment, packages,
# launchers, and a self-test on a synthetic recording.  Safe to run more than once.
#
#   bash setup.sh            # core install + self-test
#   bash setup.sh --extras   # also YOLO (ultralytics) and speech transcription (whisper)
set -euo pipefail
cd "$(dirname "$0")"
ROOT="$(pwd)"
EXTRAS=0; [[ "${1:-}" == "--extras" ]] && EXTRAS=1

say() { printf "\n\033[1m==> %s\033[0m\n" "$*"; }

# ---------------------------------------------------------------- 1. Python
say "Finding Python (3.10-3.12 preferred)"
PY=""
for c in python3.12 python3.11 python3.10 \
         /Library/Frameworks/Python.framework/Versions/3.12/bin/python3 \
         /Library/Frameworks/Python.framework/Versions/3.11/bin/python3 python3; do
  if command -v "$c" >/dev/null 2>&1; then
    v=$("$c" -c 'import sys; print("%d.%d" % sys.version_info[:2])')
    case "$v" in 3.10|3.11|3.12|3.13) PY="$c"; break;; esac
  fi
done
if [[ -z "$PY" ]]; then
  echo "No suitable Python found. Install Python 3.12 from https://www.python.org/downloads/macos/ and run this again."
  exit 1
fi
echo "Using $PY ($("$PY" --version))"

if ! "$PY" -c "import tkinter" 2>/dev/null; then
  echo "WARNING: this Python has no Tkinter, so the validation window won't open."
  echo "         Fix: install Python from python.org (includes Tk), or 'brew install python-tk@$("$PY" -c 'import sys;print("%d.%d"%sys.version_info[:2])')'."
fi

# ---------------------------------------------------------------- 2. venv + packages
say "Creating virtual environment in .venv"
[[ -d .venv ]] || "$PY" -m venv .venv
# shellcheck disable=SC1091
source .venv/bin/activate
python -m pip install --upgrade pip -q
say "Installing packages"
pip install -q pupil-labs-realtime-api opencv-python numpy pandas pillow
if [[ $EXTRAS == 1 ]]; then
  say "Installing extras (YOLO + Whisper)"
  pip install -q ultralytics
  if [[ "$(uname -m)" == "arm64" ]]; then pip install -q mlx-whisper; else pip install -q openai-whisper; fi
  command -v ffmpeg >/dev/null 2>&1 || echo "NOTE: Whisper needs ffmpeg -> 'brew install ffmpeg'"
fi

# ---------------------------------------------------------------- 3. launchers
say "Creating double-click launchers"
cat > "Start validation.command" <<EOF
#!/usr/bin/env bash
cd "$ROOT"
source .venv/bin/activate
python tools/neon_validation_gui.py
EOF

cat > "Process participant.command" <<'EOF'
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
EOF
cat > "Demo pipeline.command" <<'EOF'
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
EOF
cat > "Compare groups.command" <<'EOF'
#!/usr/bin/env bash
ROOT="$(cd "$(dirname "$0")" && pwd)"
cd "$ROOT"
source .venv/bin/activate
python tools/group_compare.py
EOF
chmod +x "Start validation.command" "Process participant.command" "Demo pipeline.command" "Compare groups.command" setup.sh
# downloaded files are quarantined by macOS; clear it so the launchers open
command -v xattr >/dev/null 2>&1 && xattr -dr com.apple.quarantine "$ROOT" 2>/dev/null || true

# ---------------------------------------------------------------- 4. self-test
say "Self-test 1/2: validation code (imports + demo data, no window)"
python - <<'EOF'
import sys; sys.path.insert(0, "tools")
import live_accuracy_check as L
src = L.DemoSource(end_after=None); tr = L.DotTracker()
import time
t_end = time.time() + 12.5
while time.time() < t_end:
    t, f, g, w = src.read()
    d = L.find_red_dot(f)
    e = src.angle.angle_deg(g, d) if d else None
    o = src.angle.offset_deg(g, d) if d else None
    tr.update(t, d, e, o)
    if tr.finished: break
rows = tr.summary()
assert len(rows) == 5, rows
print("   OK - 5 targets measured:", ", ".join(f"{r['dot']} {r['median_deg']:.1f}°" for r in rows))
EOF

if [[ ! -f aoi_template/cookie_theft.png ]]; then
  say "Cookie Theft picture missing"
  cat <<MSG
  The picture is not included in this repository (it is copyrighted as part of the Boston
  Diagnostic Aphasia Examination). Put your own licensed copy, resized to 850 x 612 px, at
      aoi_template/cookie_theft.png   and   stimulus/cookie_theft.png
  then run setup.sh again. Installation itself is complete; only the self-test was skipped.
MSG
  exit 0
fi
say "Self-test 2/2: processing pipeline on a synthetic recording (~1 min)"
python tools/make_synthetic_recording.py data/_SELFTEST aoi_template
python tools/neon_pipeline.py --rec data/_SELFTEST --log data/_SELFTEST/presenter_log.csv \
       --template aoi_template --masks23 ciu23_masks --out results/_SELFTEST > results_selftest.log 2>&1
python - <<'EOF'
import json
s = json.load(open("results/_SELFTEST/summary.json"))
assert s["detected_pct"] > 95, s
assert 0.4 < s["accuracy_median_deg"] < 0.9, s       # synthetic data: 0.6° offset + 0.8° vertical gradient
assert s["gaze_correction"] == "affine" and s["accuracy_source"] == "validation_corrected", s
assert s["accuracy_deg"] < 0.45, s                    # correction fitted on C dots, checked on V dots
assert abs(s["drift_deg"]) < 0.2, s                   # no slippage built in
assert s["fixations_by_phase"].get("picture") == 15, s
print(f"   OK - border found in {s['detected_pct']}% of frames, raw error {s['accuracy_median_deg']}°, "
      f"after correction {s['accuracy_deg']}° on the validation dots, "
      f"{s['picture_fixations']} picture fixations assigned to AOIs")
EOF
rm -f results_selftest.log

say "All set"
cat <<EOF
  Live validation:     double-click "Start validation.command"   (click Demo to try it)
  After a session:     put the Neon export + presenter log in data/P01/,
                       then double-click "Process participant.command"
  Self-test output:    results/_SELFTEST/fixations_on_template.png
  First connection to Neon: allow Local Network access for Terminal when macOS asks
  (System Settings > Privacy & Security > Local Network), and use the phone's hotspot.
EOF
