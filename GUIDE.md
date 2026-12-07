# Step-by-step guide

A plain walkthrough: what to do before, during and after a session, and what every file is for.
For the technical summary, see [README.md](README.md).

---

## Part 1 – The procedure

### A. One-time setup (on this Mac)
1. Put your licensed copy of the Cookie Theft picture (850 × 612 px) in two places:
   `aoi_template/cookie_theft.png` and `stimulus/cookie_theft.png`.
2. Open a terminal in this folder and run `bash setup.sh --extras`.
   It installs everything (including Whisper for speech) and runs two self-tests.
   It should end with **"All set"**.
3. Copy `stimulus/cookie_theft_presenter.html` and `stimulus/cookie_theft.png` to the
   **stimulus computer** (the one the participant looks at).

### B. Before each session
1. **Charge the Neon phone.**
2. Plug the glasses into the phone and open the **Neon Companion app**.
3. Put the phone and this Mac on the **same network**.
4. In the app, tap the **streaming icon** (top right) and note the phone's **IP address**.
5. On the stimulus computer, open `cookie_theft_presenter.html` in a browser, drop in the picture,
   type the **participant ID** (e.g. `P02`) and click **Go full-screen and start**.
6. On this Mac, double-click **`Start validation.command`**. In the window, enter the participant ID and
   the phone's IP, then click **Connect**. You should see the live scene camera.

### C. During the session
Seat the participant, put the glasses on, then:

| Step | Where | What you do |
|---|---|---|
| 1 | Neon app | Press **record** |
| 2 | This Mac | Click **Calibrate (C)** |
| 3 | Stimulus computer | Press **C**: 5 red dots. The participant looks at each one |
| 4 | This Mac | Click **Validate (V)** |
| 5 | Stimulus computer | Press **V**: 5 more dots in other places |
| 6 | This Mac | Read the rating. **GOOD/FAIR** → click **Accept & save**. **POOR** → adjust the glasses, then repeat steps 2–5 |
| 7 | Stimulus computer | Press **S**: the picture appears. The participant describes it |
| 8 | Stimulus computer | When they're done, press **V** again (checks the glasses didn't slip) |
| 9 | Neon app | **Stop** the recording |
| 10 | Stimulus computer | Press **L**: saves the log file. **Don't forget this.** |

### D. After the session
1. Wait until the recording has uploaded and processed in **Pupil Cloud**.
2. Download it: in Pupil Cloud, right-click the recording → **Download → Timeseries Data + Scene Video**.
3. Unzip it into a new folder `data/P02/` (use the participant ID).
4. Copy the log file from the stimulus computer (`cookie_theft_log_P02_….csv`) into the same folder.
5. Double-click **`Process participant.command`** and choose the folder `data/P02`.
   It runs everything (takes a few minutes) and opens `results/P02/` when done.

### E. Check the results
1. Open **`summary.json`**:
   - `detected_pct` should be above ~95% (the picture was found in the video)
   - `accuracy_deg` should be below ~1.5°
   - `drift_deg` should be below ~0.5° (otherwise the glasses slipped)
2. Look at **`heatmap.png`** and **`graphs.png`**: do the hot spots make sense?
3. Open **`words.csv`**, fix any transcription mistakes and delete your own speech, then run
   `Process participant.command` again (it reuses your corrected transcript).

---

## Part 2 – Every file, explained

### Things you double-click
| File | What it does |
|---|---|
| `Start validation.command` | Opens the live validation window (step B6) |
| `Process participant.command` | Processes one participant folder from start to finish (step D5) |
| `setup.sh` | Installs everything and tests it (step A2). Run again if something breaks |
| `Demo pipeline.command` | Builds and opens the click-through presentation of a processed participant (Part 5) |

### The stimulus
| File | What it does |
|---|---|
| `stimulus/cookie_theft_presenter.html` | The full-screen presenter for the stimulus computer. Keys: **C** calibration dots, **V** validation dots, **S** picture, **B** blank, **L** save log, **Esc** back to menu |
| `stimulus/cookie_theft.png` | The picture (your own copy; not in the GitHub repo) |

### The areas of interest (don't change these once data collection starts)
| File | What it does |
|---|---|
| `aoi_template/cookie_theft.png` | The picture all coordinates refer to (850 × 612 px) |
| `aoi_template/masks/*.png` | 15 black-and-white outlines, one per object (Boy, Girl, Woman, Jar, Cookie, …) |
| `aoi_template/centroids.csv` | The centre point of each object (used as graph nodes) |
| `aoi_template/aois.json`, `cookie_theft.json` | The same outlines as polygons (for other software, e.g. LabelMe) |
| `ciu23_masks/*.png` | Outlines for all 23 content units: the 15 objects plus 8 actions |
| `ciu23_masks/composite_definitions.json` | Which objects make up each action (e.g. "Boy taking-stealing" = Boy + Jar + Cookie) |

### The programs (in `tools/`)
They run in this order. `Process participant.command` runs 3, 4 and 5 for you.

| # | File | What it does, simply |
|---|---|---|
| 1 | `neon_validation_gui.py` | The live window: shows what the glasses see, measures how accurate they are at the dots, gives a GOOD/FAIR/POOR rating |
| 2 | `live_accuracy_check.py` | The engine behind that window (finds the red dot, measures the error) |
| 3 | `neon_pipeline.py` | **The main one.** Finds the picture in every video frame, works out where on the picture the person was looking, corrects the glasses' error using the dots, and labels every fixation with the object it landed on |
| 4 | `align_speech.py` | Transcribes what the person said (Whisper) and links each word to where they were looking at that moment |
| 5 | `features.py` | Makes the graphs, the heatmap and the summary numbers for the analysis |
| – | `pipeline_demo.py` | Builds the click-through presentation (Part 5) |
| – | `make_synthetic_recording.py` | Makes a fake recording with known answers, used by the self-test |
| – | `make_aoi_masks.py` | Turns drawn outlines into the mask files (only needed to redraw the areas of interest) |

### Documentation
| File | What it is |
|---|---|
| `README.md` | Technical overview (the GitHub front page) |
| `GUIDE.md` | This guide |
| `CLAUDE.md` | Detailed notes on how everything works and why |
| `.gitignore` | Tells git what never to upload: recordings, results, the picture |

### Folders that only exist on your Mac (never uploaded)
| Folder / file | What's in it |
|---|---|
| `data/<PID>/` | One participant's recording + log |
| `results/<PID>/` | Everything the programs produce for that participant (below) |
| `validations.csv` | Every accepted calibration/validation from the live window |
| `.venv/` | The installed Python software |

---

## Part 3 – What's in `results/<PID>/`

**The most important files**
| File | What it tells you |
|---|---|
| `fixations_aoi.csv` | **Main result.** Every fixation in order: where on the picture, how long, which object |
| `summary.json` | Quality check: was the picture found, how accurate was the gaze, did the glasses slip |
| `features.csv` | One row of numbers per participant for the statistics (graph features from gaze and speech) |
| `mentions.csv` | Every time the person named an object: had they just looked at it? How long before? |
| `graphs.png` | The gaze graph next to the speech graph |
| `heatmap.png` | Where they looked most |

**Supporting files**
| File | What it tells you |
|---|---|
| `aoi_features.csv` | Per object: number of fixations, total time, when first looked at |
| `transitions.csv` | How often the gaze jumped from one object to another |
| `words.csv` | The transcript (**edit this** to fix mistakes) |
| `speech_gaze.csv` | Every word with where they were looking |
| `accuracy.csv`, `gaze_correction.json` | The error at each dot, before and after correction |
| `fixations_on_template.png` | Every fixation drawn on the picture |
| `qa_border_gaze.mp4` | The scene video with the detected picture outline and gaze: watch it if something looks off |
| `corners.csv`, `gaze_mapped.csv`, `fixations_mapped.csv` | In-between steps (rarely needed) |

---

## Part 4 – If something goes wrong

| Problem | What to do |
|---|---|
| The live window can't connect | Check phone and Mac are on the same network; type the phone's IP; keep the Companion app open |
| "Glasses not worn" | Plug the glasses in firmly; wait for the app to show the live view |
| Rating stays POOR | Re-seat the glasses; use **Offset Correction** in the Companion app; redo C and V |
| Forgot to press L (no log) | Still works: the program measures the border from the video instead |
| `detected_pct` is low | Watch `qa_border_gaze.mp4` to see where the picture was lost |
| `drift_deg` above 0.5° | The glasses slipped: treat that participant's data with caution |
| Strange repeated sentences in `words.csv` | Whisper made them up during silence: delete them and re-run |

---

## Part 5 – Demo the pipeline (step-by-step walkthrough)

Double-click **`Demo pipeline.command`** and choose a processed participant (e.g. `data/P01`).
A walkthrough opens in your browser, built from that person's real data.

**How it's organised:** tabs at the top for the stages (Overview, 1 Find the picture … 9 Graphs, Explore,
Result). Each stage is split into the small steps the code really does, listed on the right; the current
one is expanded with its explanation, this recording's numbers and a **Show the code** link.

| Stage | Sub-steps you can step through |
|---|---|
| 1 Find the picture | raw frame → straightened → dark pixels → four-cornered shapes → right shape? → contrast score and winner → whole recording |
| 2 Undistort | how the lens bends a straight grid → raw vs straightened → why exact point undistortion matters (error map) |
| 3 Video → picture | corners in the video → where they belong on the picture → the homography (matrix shown) |
| 4 Accuracy | finding the red dot (pick a dot) → error at every dot → why degrees, and the systematic pattern |
| 5 Correction | the fitted shift/scale/rotation → leave-one-out test (pick the dot to hold out) → keep only if it helps → which fixations changed object |
| 6 Phases | picture detection from the drawing → every fixation labelled |
| 7 Objects | overlapping outlines → smallest wins → padding zone → the CIUs (pick one) → result |
| 8 Speech | transcript on the gaze clock (click a word) → eye-voice span |
| 9 Graphs | the two sequences → the graphs → the numbers → heatmap |
| Explore | replay the viewing; click dots or any spot on the picture |

**Three levels of explanation**, so it works for any audience: every step starts with one or two plain
sentences (underlined words explain themselves when you point at them). **How it works exactly** opens the
technical version (methods, thresholds), **Show the code** the actual lines. Each stage also has
**Common questions** with short answers (e.g. "Isn't fitting the correction on the dots cheating?"), and the
Overview has a glossary.

**Interactive parts:** pick one of 8 frames from the strip (stages 0, 1, 3: every sub-step updates for that
frame); pick a dot, a held-out dot or a CIU from the buttons; click words in the transcript; the Explore stage.

**Keys:** → / ← next / previous step (continues into the next stage) · ↓ / ↑ next / previous stage ·
`.` `,` next / previous frame.

The walkthrough is one file, `results/<PID>/demo.html`, that works offline on any computer. It contains
participant data and the copyrighted picture: **keep it private, don't upload it.**

---

## Part 6 – Compare people and groups

Double-click **`Compare groups.command`**. A page opens in your browser (it runs only on this Mac; keep the
small terminal window open while you use it, close it to stop).

**1 Recordings** – your Pupil Cloud recordings (choose the workspace at the top).
1. Tick the recordings to add.
2. Type a **participant ID** (e.g. `P02`) and a **group** (e.g. `control` or `patient`) for each.
3. Optional: tick **also transcribe speech** (needed for the speech numbers; ~2 min extra each).
4. Click **Download & process**. Each takes a few minutes; progress is shown below. Already processed
   recordings show "processed as P…".

If you also have the presenter log for a session, copy it into `data/<PID>/` before processing.

**2 Participants** – everyone processed so far, with quality checks (green = fine):
picture found ≥ 95%, accuracy ≤ 1.5°, slippage ≤ 0.5°. Set or change groups here, then **Save groups**.

**3 Compare** – choose a view and click **Show**:

| View | What you get |
|---|---|
| One person | that participant's heatmap |
| Whole sample | the average heatmap of everyone |
| Group vs group | group A and group B side by side (same colour scale) + a **difference map** (red = A looked more there, blue = B), share of looking time per object for both groups, key numbers (mean ± SD) |

Every person counts equally in an average, however long they looked. The comparison is descriptive: with
small groups, don't read the differences as statistically meaningful.

Groups are saved in `groups.csv` (this Mac only, never uploaded).
