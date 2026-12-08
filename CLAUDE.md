# Cookie Theft mobile eye-tracking (Pupil Labs Neon)

Pilot study extending Ng et al. (2025) spatio-semantic graphs with mobile eye tracking.
Participants describe the Cookie Theft picture while wearing Neon; gaze is mapped onto the
picture and assigned to content-information-unit (CIU) areas of interest.

## Roles of the computers
- **Stimulus computer**: shows `stimulus/cookie_theft_presenter.html` full-screen with
  `stimulus/cookie_theft.png` (thick black border, white margin, 5-dot calibration with key C,
  picture with S, log with L). Not this Mac.
- **This Mac**: live validation during sessions + all processing afterwards.
- **Neon phone**: records gaze, scene video, audio.

## Layout
- `tools/neon_validation_gui.py` – EyeLink-style live validation (real-time API). Demo button works without hardware.
- `tools/live_accuracy_check.py` – core of the live check (also a CLI); imported by the GUI.
- `tools/neon_pipeline.py` – offline processing of an exported recording:
  1 border corners per frame → 2 undistort → 3 per-frame homography, gaze/fixations to picture px →
  4 raw error at the calibration (C) and validation (V) dots → 4b affine gaze correction fitted on C,
  scored on V (applied only if it helps) → 5 AOI assignment (smallest AOI wins; padding = accuracy of
  the gaze as used; 23-CIU labels also include every CIU containing the assigned object).
- `tools/align_speech.py` – after the pipeline: Whisper word timestamps on Neon's clock → per word, AOIs fixated
  at onset and in a lead window (default 1 s); `mentions.csv` = words naming an object + eye-voice span.
  Transcript cached in `results/<PID>/words.csv` (hand-correct it, then re-run).
- `tools/features.py` – last step: Ng et al. (2021) spatio-semantic graph features from the gaze order AND
  the speech order (15 object AOIs at template centroids), Barral et al. (2020)-style AOI features,
  transition matrix, duration-weighted heatmap (1° sigma). One row per participant in `features.csv`;
  figures `graphs.png`, `heatmap.png`.
- `tools/pipeline_demo.py` – builds `results/<PID>/demo.html`, a self-contained walkthrough (overview + 7 chapters, 17 steps;
  each step = views switched above the image, frame strip, How it works / Code, chapter questions, Explore) of the pipeline on a processed participant (`Demo pipeline.command`). Contains participant data + the picture:
  never publish it. Uses PyAV for exact frame access: OpenCV's seek lands up to ±8 frames off on Neon videos.
- `tools/group_compare.py` – local web app on 127.0.0.1 (`Compare groups.command`): lists Pupil Cloud recordings
  (token stays server-side), downloads + processes them as data/<PID> (cloud_id.txt links folder ↔ recording), groups in
  `groups.csv` (git-ignored), compares heatmaps (per-person density normalised to sum 1, 1° smoothing; one colour
  scale for maps shown together; A−B difference map), looking-time share per object, key features per group.
  Deep links: `#cmp/all`, `#cmp/one/<PID>`, `#cmp/grp/<A>/<B>`.
- `tools/make_synthetic_recording.py` – synthetic Neon export with ground truth (for testing).
- `tools/make_aoi_masks.py` – turns per-CIU layer PNGs into masks/polygons/centroids.
- `aoi_template/` – FROZEN AOI template: `cookie_theft.png` (850×612), `masks/` (15 object CIUs),
  `aois.json`, `centroids.csv`, `cookie_theft.json` (LabelMe). Do not modify once data collection starts.
- `ciu23_masks/` – masks for all 23 CIUs; the 8 non-object ones are unions of object masks
  (see `composite_definitions.json`).
- `data/<PID>/` – Neon export (gaze.csv, fixations.csv, world_timestamps.csv, scene_camera.json, *.mp4)
  + presenter log `cookie_theft_log_<PID>_*.csv`.
- `results/<PID>/` – pipeline output (`fixations_aoi.csv` is the main result).

## Commands
```bash
bash setup.sh                      # install + self-test (add --extras for YOLO + Whisper)
source .venv/bin/activate
python tools/neon_validation_gui.py
python tools/neon_pipeline.py --rec data/P01 --log data/P01/cookie_theft_log_P01_*.csv \
       --template aoi_template --masks23 ciu23_masks --out results/P01 --qa-video
python tools/align_speech.py --rec data/P01 --results results/P01   # needs setup.sh --extras
python tools/features.py --results results/P01
```

## Session protocol (stimulus computer keys)
Start recording in the Companion app → **C** (5 calibration dots) → **V** (5 validation dots) →
**S** (picture, description) → **V** again (slippage check) → stop recording → **L** (save log).
Live GUI: Calibrate, then Validate; the rating is the validation error after correction.
Dot positions (normalised on the picture) must match in the presenter, `live_accuracy_check.py`
(CAL_POS / VAL_POS) and `neon_pipeline.py` (CAL_TARGETS / VAL_TARGETS).

## Notes
- Validation = measuring accuracy; Neon has no calibration routine (only offset correction in the Companion app).
- Neon must be on the same network as this Mac (phone hotspot recommended); macOS needs Local Network permission for Terminal.
- First real export (`data/PILOT`, Pupil Cloud 2026-11-25_13:47:19) ran fine: column names match.
  The Neon scene camera is wide-angle, so the border is searched for in undistorted frames on an
  enlarged canvas (raw frames: 8% detected; undistorted: 98.6%). Remaining misses are camera start-up
  and motion blur (no candidate quad at all), so YOLO (`--detector cascade/pooled`) can't help there.
- Point undistortion uses 100 iterations (`UNDIST_CRIT`); OpenCV's default 5 is off by up to ~1–2 px towards the
  image edges. On P01 that mattered for the picture's corners (≤1.6 px), not the gaze (≤0.001 px, gaze stays central).
- Red-dot detection accepts hue 0–10 and 150–180 (on the lab screen the dot is crimson, hue ~160) and requires a
  light ring around the blob; offline, the candidate must also map onto a dot position on the picture. The
  red mouse logo and the phone's record button otherwise won (PILOT3, recording 2026-12-07 16:56: 0 → 25 dots found).
- No presenter log → border ratio is measured from the video (`estimate_border_ratio`, ~3% low on synthetic data).
- Pupil Cloud API: header `api-key`, token in `~/.pupil_cloud_token`; recordings at
  `/v2/workspaces/<ws>/recordings/`, CSV+video export at `/v2/workspaces/<ws>/recordings:raw-data-export?ids=<id>`.
