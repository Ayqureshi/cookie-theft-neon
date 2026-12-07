# Cookie Theft mobile eye tracking (Pupil Labs Neon)

Pilot study tools for combining **mobile eye tracking** with the **Cookie Theft picture description task**.
Participants describe the picture while wearing Pupil Labs Neon glasses; their gaze is mapped onto the
picture, assigned to areas of interest (AOIs) and content information units (CIUs), aligned with what they
said, and summarised as **spatio-semantic graphs** (Ng et al., 2021) built both from the order in which
things were *looked at* and the order in which they were *named*.

**New here? Start with the simple step-by-step [GUIDE.md](GUIDE.md).**

> **The Cookie Theft picture is not included.** It is part of the Boston Diagnostic Aphasia Examination and
> is copyrighted. Place your own licensed copy, resized to **850 × 612 px**, at
> `aoi_template/cookie_theft.png` and `stimulus/cookie_theft.png`. The AOI outlines in `aoi_template/masks/`
> and `ciu23_masks/` are defined on that 850 × 612 version.

## What it does

| Step | Tool | Output |
|---|---|---|
| Show the stimulus | `stimulus/cookie_theft_presenter.html` (full-screen, on a separate computer) | picture in a thick black frame; calibration dots (key **C**), validation dots (**V**), picture (**S**), event log (**L**) |
| Check accuracy live | `tools/neon_validation_gui.py` (Neon real-time API) | EyeLink-style calibrate → validate screen with per-target error and a GOOD / FAIR / POOR rating |
| Map gaze onto the picture | `tools/neon_pipeline.py` | per-fixation picture coordinates, AOI and CIU labels, accuracy, QA video |
| Align speech | `tools/align_speech.py` (Whisper) | word timestamps, gaze at each word, object mentions, eye-voice span |
| Features and figures | `tools/features.py` | graph features (gaze and speech), per-AOI features, transition matrix, graphs and heatmap |

### Processing pipeline (`neon_pipeline.py`)
1. **Find the picture in every scene frame.** The black border is detected in undistorted frames (the Neon
   scene camera is wide-angle) on an enlarged canvas so frames near the edge of view are not cropped.
   Optional YOLO11n screen evidence (`--detector cascade|pooled`).
2. **Undistort** gaze with the scene camera intrinsics.
3. **Per-frame homography** from the border to the template: gaze and fixations in picture pixels.
4. **Accuracy** at every calibration (C) and validation (V) dot, in degrees. The two sets are told apart by
   position.
5. **Gaze correction:** an affine correction is fitted on the calibration dots and scored on the
   validation dots (start and end of the session, which also shows slippage). It is applied only if it
   lowers the validation error; raw coordinates are kept.
6. **AOI assignment:** 15 object AOIs (smallest wins on overlap), padding = accuracy of the gaze as used;
   each fixation also gets every one of the 23 CIUs it falls in or whose object it was assigned to.

The border width is read from the presenter log, or measured from the video if the log is missing.
Every `summary.json` records the git commit of the code that produced it.

## Session protocol
1. Start recording in the Neon Companion app.
2. **C**: 5 calibration dots (in the GUI: *Calibrate*).
3. **V**: 5 validation dots (GUI: *Validate*; the rating is the error after correction).
4. **S**: show the picture; the participant describes it.
5. **V** again: slippage check.
6. Stop the recording, then **L** to save the presenter log.

## Install and run (macOS)
```bash
bash setup.sh            # installs into .venv and runs two self-tests (add --extras for YOLO + Whisper)
source .venv/bin/activate

python tools/neon_validation_gui.py          # live check (Demo button works without glasses)

# after a session: Neon export (Pupil Cloud "Timeseries Data + Scene Video") + presenter log in data/P01/
python tools/neon_pipeline.py --rec data/P01 --log data/P01/cookie_theft_log_P01_*.csv \
       --template aoi_template --masks23 ciu23_masks --out results/P01 --qa-video
python tools/align_speech.py --rec data/P01 --results results/P01
python tools/features.py --results results/P01
```
Or double-click `Start validation.command` and `Process participant.command`.
`Demo pipeline.command` (`tools/pipeline_demo.py`) builds a self-contained click-through presentation
(`results/<PID>/demo.html`) of every stage on a processed participant.
`Compare groups.command` (`tools/group_compare.py`) opens a local app: pick recordings from Pupil Cloud,
download and process them, assign groups, and compare heatmaps of one person, the whole sample, or group vs
group (with a difference map), plus looking time per object and key numbers per group.

The self-test builds a synthetic Neon recording with known ground truth (`tools/make_synthetic_recording.py`):
a moving wide-angle camera, calibration and validation dots, and a gaze error that grows towards the bottom
of the picture. After correction, fixations land within about 2 px of their true position.

## Outputs per participant (`results/<PID>/`)
| File | Contents |
|---|---|
| `fixations_aoi.csv` | **main result**: fixations in order, picture coordinates (corrected and raw), object AOI, CIUs |
| `summary.json` | detection rate, accuracy and how it was measured, validation start / end, drift, AOI counts, code version |
| `mentions.csv` | every word naming an object: looked at in the second before? eye-voice span |
| `speech_gaze.csv`, `words.csv` | every word with timing and gaze; editable transcript |
| `features.csv` | one row: spatio-semantic graph features from gaze and from speech, accuracy, eye-voice span |
| `aoi_features.csv`, `transitions.csv` | per-AOI fixations, dwell, visits, time to first fixation; AOI → AOI transitions |
| `graphs.png`, `heatmap.png`, `fixations_on_template.png`, `qa_border_gaze.mp4` | figures and visual checks |

Recordings and results are not part of this repository.

## References
- Ng et al. (2021). Spatio-semantic graphs from picture description: applications to detection of
  cognitive impairment. *Frontiers in Neurology*, 12, 795374.
- Ng et al. (2025). Automated extraction of spatio-semantic graphs for identifying cognitive impairment.
  arXiv:2502.01685.
- Barral et al. (2020). Non-invasive classification of Alzheimer's disease using eye tracking and
  language. *Proceedings of Machine Learning Research*, 126, 813–841.
- Goodglass, H., Kaplan, E., & Barresi, B. (2001). *Boston Diagnostic Aphasia Examination* (3rd ed.).
