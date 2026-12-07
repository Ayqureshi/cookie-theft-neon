"""
pipeline_demo.py - step through the whole processing pipeline on one participant, for demos.

    python tools/pipeline_demo.py --rec data/P01 --results results/P01

Shows the REAL intermediate results of a processed recording, one step at a time (Back / Next,
or click a step on the left). Steps 1-3 re-run the frame-level code live on the frame you pick
with the slider, so you can scrub through the recording and watch the picture being found.
Run neon_pipeline.py (and align_speech.py, features.py) on the recording first.

    0 Inputs           raw scene frame + Neon gaze
    1 Find picture     border candidates in the undistorted frame, the one chosen
    2 Undistort        why: straight edges are curved in the raw wide-angle image
    3 Homography       frame -> picture coordinates; the frame warped flat onto the picture
    4 Accuracy         gaze around each calibration / validation dot, error in degrees
    5 Correction       raw vs corrected gaze at the dots
    6 Phases           timeline: calibration / validation / picture / blank
    7 AOIs             each fixation, its object, padding and CIUs
    8 Speech           each object word, what was looked at in the second before
    9 Features         gaze vs speech graphs, heatmap, feature numbers
"""
import argparse, json, sys
from pathlib import Path
import tkinter as tk
from tkinter import ttk

import av
import cv2
import numpy as np
import pandas as pd
from PIL import Image, ImageTk

sys.path.insert(0, str(Path(__file__).resolve().parent))
import neon_pipeline as npl                                   # noqa: E402

AOI_COL = {}                                                  # stable colour per AOI


def colour(name):
    if name not in AOI_COL:
        rng = np.random.default_rng(abs(hash(name)) % (2 ** 32))
        AOI_COL[name] = tuple(int(v) for v in rng.integers(40, 220, 3))
    return AOI_COL[name]


# ============================================================================ exact frame access
class Frames:
    """Exact random access to video frames by index (OpenCV's seek can land several frames off on
    Neon videos; PyAV seeks by timestamp and decodes forward to the exact frame)."""

    def __init__(self, path):
        self.c = av.open(str(path))
        self.s = self.c.streams.video[0]
        self.pts = sorted(p.pts for p in self.c.demux(self.s) if p.pts is not None)
        self.c.seek(0)
        self.cache = {}

    def __len__(self):
        return len(self.pts)

    def get(self, i):
        i = int(np.clip(i, 0, len(self.pts) - 1))
        if i in self.cache:
            return self.cache[i]
        self.c.seek(self.pts[i], stream=self.s, backward=True, any_frame=False)
        img = None
        for fr in self.c.decode(self.s):
            if fr.pts >= self.pts[i]:
                img = fr.to_ndarray(format="bgr24")
                break
        if len(self.cache) > 20:
            self.cache.pop(next(iter(self.cache)))
        self.cache[i] = img
        return img


# ============================================================================ drawing helpers
def text(img, s, org, scale=0.8, col=(20, 20, 20), th=2):
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, (255, 255, 255), th + 4, cv2.LINE_AA)
    cv2.putText(img, s, org, cv2.FONT_HERSHEY_SIMPLEX, scale, col, th, cv2.LINE_AA)


def header(img, s, col=(20, 20, 20), line=0):
    """Heading in the top-left corner, sized to the image so it reads the same at any size."""
    k = max(img.shape[1] / 1700, 0.5)
    text(img, s, (int(24 * k), int((50 + 50 * line) * k)), 1.1 * k, col, max(2, int(2 * k)))


def side_by_side(a, b, la="", lb="", h=620, gap=20):
    """Two images at the same height, each with its heading drawn AFTER resizing (stays readable)."""
    def fit(x):
        return cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h), interpolation=cv2.INTER_AREA)
    a, b = fit(a), fit(b)
    for img, lab in ((a, la), (b, lb)):
        if lab:
            text(img, lab, (16, 40), 1.0, (20, 20, 20), 2)
    return np.hstack([a, np.full((h, gap, 3), 255, np.uint8), b])


def faded(img, keep=0.5):
    return cv2.addWeighted(img, keep, np.full_like(img, 255), 1 - keep, 0)


def mask_outline(img, m, col, th=2, scale=1.0):
    cnts, _ = cv2.findContours(m.astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    cnts = [(c * scale).astype(np.int32) for c in cnts]
    cv2.drawContours(img, cnts, -1, col, th, cv2.LINE_AA)


# ============================================================================ the data
class Data:
    def __init__(self, rec, res, template):
        self.rec_dir, self.res = Path(rec), Path(res)
        self.rec = npl.load_recording(rec)
        self.frames = Frames(self.rec["video"])
        self.summ = json.loads((self.res / "summary.json").read_text())
        rd = lambda n: pd.read_csv(self.res / n) if (self.res / n).exists() else None   # noqa: E731
        self.corners = rd("corners.csv")
        self.gm = rd("gaze_mapped.csv")
        self.fm = rd("fixations_mapped.csv")
        self.fa = rd("fixations_aoi.csv")
        self.acc = rd("accuracy.csv")
        self.words = rd("words.csv")
        self.mentions = rd("mentions.csv")
        self.feats = rd("features.csv")
        p = self.res / "gaze_correction.json"
        self.corr = json.loads(p.read_text()) if p.exists() else {}
        tpl = Path(template)
        self.tpl = cv2.imread(str(tpl / "cookie_theft.png"))
        self.H, self.W = self.tpl.shape[:2]
        self.masks = npl.load_masks(tpl / "masks")
        self.ratio = self.summ.get("border_ratio", 0.02)
        self.aspect = (self.W + 2 * self.ratio * self.W) / (self.H + 2 * self.ratio * self.W)
        self.outer, _, _ = npl.template_outer_corners(tpl / "cookie_theft.png", None, self.ratio)
        h, w = self.frames.get(0).shape[:2]
        self.und = npl.Undistorter(self.rec["K"], self.rec["D"], (w, h))
        self.ppd = self.summ.get("picture_px_per_degree") or 20.0
        self.pad_px = self.summ.get("aoi_padding_px") or 0
        cols = [f"{c}_{xy}" for c in ["tl", "tr", "br", "bl"] for xy in "xy"]
        self.C = self.corners[cols].to_numpy().reshape(-1, 4, 2) if self.corners is not None else None
        self.gt = self.gm.t_ns.to_numpy() if self.gm is not None else self.rec["gaze"].t_ns.to_numpy()

    def gaze_at_frame(self, i):
        """The gaze sample closest in time to frame i (row of gaze_mapped)."""
        t = self.rec["frame_ts"][min(i, len(self.rec["frame_ts"]) - 1)]
        k = int(np.clip(np.searchsorted(self.gt, t), 0, len(self.gt) - 1))
        return self.gm.iloc[k] if self.gm is not None else None

    def t_of(self, i):
        return (self.rec["frame_ts"][i] - self.rec["frame_ts"][0]) / 1e9


# ============================================================================ the steps
class Steps:
    """Each step: render(index) -> (BGR image, explanation text). 'slider' says what the slider moves."""

    def __init__(self, d):
        self.d = d

    # ---- 0 inputs
    def s0(self, i):
        d = self.d
        f = d.frames.get(i).copy()
        g = d.gaze_at_frame(i)
        if g is not None:
            cv2.circle(f, (int(g.x), int(g.y)), 28, (0, 0, 255), 5, cv2.LINE_AA)
        header(f, f"frame {i}  t = {d.t_of(i):.1f} s")
        r = d.rec
        return f, (
            "WHAT COMES IN\n\nThe Neon export from Pupil Cloud:\n"
            f"- scene video: {len(d.frames)} frames ({len(d.frames) / max(d.t_of(len(d.frames) - 1), 1):.0f} fps)\n"
            f"- gaze.csv: {len(r['gaze'])} gaze samples (~200 per second)\n"
            f"- fixations.csv: {len(r['fix'])} fixations\n"
            "- world_timestamps.csv: the time of every frame\n"
            "- scene_camera.json: the lens (camera matrix + distortion)\n\n"
            "The red circle is where Neon says the person is looking, as a point in the VIDEO. "
            "It knows nothing about the picture yet.\n\n"
            "Move the slider to scrub through the recording.\n\n"
            "Code: neon_pipeline.py  load_recording()")

    # ---- 1 find the picture
    def s1(self, i):
        d = self.d
        f = d.frames.get(i)
        img = d.und.frame(f)
        gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
        allc = npl.border_candidates(gray, None)
        cands = npl.border_candidates(gray, d.aspect)
        q, how = npl.choose_border(cands, None, None, "border")
        vis = img.copy()
        for c, _ in allc:
            cv2.polylines(vis, [c.astype(np.int32)], True, (160, 160, 160), 3, cv2.LINE_AA)
        for c, con in cands:
            cv2.polylines(vis, [c.astype(np.int32)], True, (0, 165, 255), 4, cv2.LINE_AA)
        if q is not None:
            cv2.polylines(vis, [q.astype(np.int32)], True, (0, 200, 0), 8, cv2.LINE_AA)
        header(vis, f"frame {i}: {len(allc)} dark 4-corner shapes, {len(cands)} with the right shape, "
                    f"{'FOUND' if q is not None else 'not found'}")
        st = d.corners.status.iloc[i] if d.corners is not None and i < len(d.corners) else "?"
        best = max((con for _, con in cands), default=float("nan"))
        return vis, (
            "STEP 1 - FIND THE PICTURE IN THIS FRAME\n\n"
            "The head moves, so the picture is somewhere different in every frame. The thick black "
            "frame around it is easy to find:\n\n"
            "1. Straighten the frame (lens distortion, see step 2) on an enlarged canvas.\n"
            "2. Find every dark shape with 4 corners  (grey).\n"
            "3. Keep those with the picture's proportions  (orange) - this throws out e.g. the "
            "monitor bezel.\n"
            "4. Score them: dark just inside the edge, white just outside (the white margin). "
            "The best one wins  (green), if its contrast is at least 40 grey levels.\n"
            "5. Corners are refined to sub-pixel precision.\n\n"
            f"This frame: best contrast {best:.0f}. In the full run this frame was: {st}.\n"
            f"Whole recording: {self.d.summ.get('detected_pct')}% found, "
            f"{self.d.summ.get('interpolated_pct')}% filled in from neighbours (gaps up to 6 frames).\n\n"
            "Code: neon_pipeline.py  Undistorter, border_candidates(), choose_border(), detect_corners()")

    # ---- 2 undistort
    def s2(self, i):
        d = self.d
        f = d.frames.get(i).copy()
        u = d.und.frame(f)
        if d.C is not None and not np.isnan(d.C[i, 0, 0]):
            q = d.C[i]
            qc = cv2.undistortPoints(q.reshape(-1, 1, 2).astype(np.float64), d.und.K, d.und.D, R=None,
                                     P=d.und.Knew, criteria=npl.UNDIST_CRIT).reshape(4, 2)
            cv2.polylines(u, [qc.astype(np.int32)], True, (0, 200, 0), 6, cv2.LINE_AA)
            # the same straight lines, mapped back into the raw image: they bend
            for a, b in zip(qc, np.roll(qc, -1, 0)):
                line = np.linspace(a, b, 60)
                pr = d.und.distort_points(line).astype(np.int32)
                cv2.polylines(f, [pr], False, (0, 200, 0), 6, cv2.LINE_AA)
                cv2.line(f, tuple(pr[0]), tuple(pr[-1]), (0, 0, 255), 2, cv2.LINE_AA)
        g = d.gaze_at_frame(i)
        if g is not None:
            cv2.circle(f, (int(g.x), int(g.y)), 26, (255, 0, 255), 5, cv2.LINE_AA)
            gu = cv2.undistortPoints(np.array([[[g.x, g.y]]], float), d.und.K, d.und.D, R=None, P=d.und.Knew,
                                     criteria=npl.UNDIST_CRIT).ravel()
            cv2.circle(u, (int(gu[0]), int(gu[1])), 26, (255, 0, 255), 5, cv2.LINE_AA)
        return side_by_side(f, u, "RAW (what the camera records)", "UNDISTORTED (straight edges)"), (
            "STEP 2 - REMOVE THE LENS DISTORTION\n\n"
            "The Neon scene camera is wide-angle (fish-eye like). Straight edges come out curved, "
            "more so towards the edges of the image.\n\n"
            "Left: the picture's frame (green) follows a curve. The red lines are straight lines "
            "between the corners - the real edge bows away from them.\n"
            "Right: after undistortion the same edges are straight, so 4 corners describe the "
            "picture exactly.\n\n"
            "The gaze point (magenta) is undistorted the same way.\n\n"
            "Why it matters: on the first real recording, searching the raw frames found the picture "
            "in 8% of frames; undistorted, 98.6%. Point undistortion runs 100 iterations "
            "(OpenCV's default 5 was off by up to 0.9 px).\n\n"
            "Code: neon_pipeline.py  Undistorter, undistort_points(), UNDIST_CRIT")

    # ---- 3 homography
    def s3(self, i):
        d = self.d
        f = d.frames.get(i).copy()
        if d.C is None or np.isnan(d.C[i, 0, 0]):
            header(f, "picture not found in this frame - move the slider", (0, 0, 220))
            return f, "STEP 3 - no picture in this frame."
        q = d.C[i]
        qc = cv2.undistortPoints(q.reshape(-1, 1, 2).astype(np.float64), d.und.K, d.und.D, R=None,
                                 P=d.und.Knew, criteria=npl.UNDIST_CRIT).reshape(4, 2).astype(np.float32)
        b = -d.outer[0, 0]
        dst = (d.outer + b).astype(np.float32)
        Hm = cv2.getPerspectiveTransform(qc, dst)
        size = (int(round(d.W + 2 * b)), int(round(d.H + 2 * b)))
        flat = cv2.warpPerspective(d.und.frame(d.frames.get(i)), Hm, size)
        cv2.polylines(f, [q.astype(np.int32)], True, (0, 200, 0), 5, cv2.LINE_AA)
        g = d.gaze_at_frame(i)
        msg = ""
        if g is not None:
            cv2.circle(f, (int(g.x), int(g.y)), 26, (0, 0, 255), 5, cv2.LINE_AA)
            if pd.notna(g.get("x_img_raw", np.nan)):
                p = (int(g.x_img_raw + b), int(g.y_img_raw + b))
                cv2.circle(flat, p, 16, (0, 0, 255), 4, cv2.LINE_AA)
                msg = f"Gaze now: ({g.x_img_raw:.0f}, {g.y_img_raw:.0f}) on the 850 x 612 picture."
        flat = cv2.resize(flat, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        return side_by_side(f, flat, "scene video", "the same frame, warped flat onto the picture"), (
            "STEP 3 - FROM VIDEO TO PICTURE COORDINATES\n\n"
            "From the 4 corners, a homography is computed for THIS frame: a conversion that maps any "
            "point in the (undistorted) video onto the picture, which is always 850 x 612 px.\n\n"
            "Right: the whole frame pushed through that conversion - the picture comes out flat and "
            "upright, whatever the head was doing.\n\n"
            "Every gaze sample and fixation is converted with the homography of its own frame "
            "(red circle, left -> right).\n\n"
            f"{msg}\n\n"
            "From here on, everything is in picture coordinates.\n\n"
            "Code: neon_pipeline.py  frame_homographies(), map_gaze()")

    # ---- 4 accuracy, 5 correction
    def _dots(self, corrected):
        d = self.d
        img = faded(d.tpl, 0.35)
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        lines = []
        if d.acc is None or not len(d.acc):
            return img, ["no dots found in this recording"]
        for r in d.acc.itertuples():
            m = (d.gm.t_ns >= r.t_start_ns + 0.3e9) & (d.gm.t_ns <= r.t_end_ns)
            tx, ty = npl.TARGETS[r.target]
            T = np.array([tx * d.W, ty * d.H]) * 2
            kind = getattr(r, "kind", "calibration")
            raw = d.gm.loc[m, ["x_img_raw", "y_img_raw"]].dropna().to_numpy() * 2
            cor = d.gm.loc[m, ["x_img", "y_img"]].dropna().to_numpy() * 2
            pts = cor if corrected else raw
            for p in raw[::4]:
                cv2.circle(img, (int(p[0]), int(p[1])), 3, (120, 120, 255) if corrected else (60, 60, 230), -1)
            if corrected:
                for p in cor[::4]:
                    cv2.circle(img, (int(p[0]), int(p[1])), 3, (200, 120, 30), -1)
                if len(raw) and len(cor):
                    a, b = np.median(raw, 0).astype(int), np.median(cor, 0).astype(int)
                    cv2.arrowedLine(img, tuple(a), tuple(b), (0, 0, 0), 3, cv2.LINE_AA, tipLength=0.25)
            col = (0, 150, 0) if kind == "calibration" else (180, 0, 180)
            cv2.drawMarker(img, tuple(T.astype(int)), col, cv2.MARKER_CROSS, 40, 5)
            if len(pts):
                e = np.median(np.hypot(*(pts - T).T)) / 2 / d.ppd
                text(img, f"{e:.2f} deg", (int(T[0]) + (-150 if tx > .5 else 26), int(T[1]) + (40 if ty < .5 else -26)),
                     0.9, col)
                lines.append(f"  {kind[:3]} {r.target:<15} {e:.2f} deg")
        return img, lines

    def s4(self, i):
        img, lines = self._dots(False)
        header(img, "raw gaze at each dot  (green + = calibration C, purple + = validation V)")
        return img, (
            "STEP 4 - HOW ACCURATE IS THE GAZE?\n\n"
            "During C and V, red dots appear at known places. The pipeline finds the dot in the video, "
            "works out where it is on the picture (step 3), and names it by its position - which also "
            "says whether it is a calibration (C) or validation (V) dot.\n\n"
            "Red dots here = the gaze samples while each target was shown (first 0.3 s skipped).\n"
            "The error is the angle between gaze and target, in degrees of visual angle.\n\n"
            + "\n".join(lines) +
            "\n\nTypical pattern on Neon: gaze reads too far left and too low, worse at the bottom.\n\n"
            "Code: neon_pipeline.py  measure_accuracy(), find_red_dot()")

    def s5(self, i):
        img, lines = self._dots(True)
        header(img, "light red = raw,  blue = corrected,  arrow = how the correction moved it")
        c = self.d.corr
        val = "\n".join(f"  validation {v['when']}: raw {v['raw_median_deg']} -> corrected "
                        f"{v['corrected_median_deg']} deg" for v in c.get("validation_runs", []))
        how = ("judged on the VALIDATION dots (never used for the fit)" if c.get("decided_on") == "validation"
               else "no validation dots in this recording -> judged by leave-one-out: fit on 4 calibration "
                    "dots, test on the 5th, for each dot")
        return img, (
            "STEP 5 - CORRECT THE GAZE\n\n"
            "1. Fit an affine correction (shift + scale + tilt) on the CALIBRATION dots that moves the "
            "gaze onto them.\n"
            f"2. Test it honestly: {how}.\n"
            "3. Apply it only if it lowers that error. Raw coordinates are kept (x_img_raw).\n"
            "4. Validation at the start vs the end shows whether the glasses slipped.\n\n"
            f"Applied: {c.get('applied')}   ({c.get('method')})\n"
            f"Calibration raw: {c.get('calibration_raw_median_deg')} deg   "
            f"leave-one-out after correction: {c.get('calibration_loo_median_deg')} deg\n"
            f"{val}\n"
            f"Accuracy used downstream: {c.get('accuracy_deg')} deg ({c.get('accuracy_source')})\n\n"
            + "\n".join(lines) +
            "\n\nCode: neon_pipeline.py  fit_gaze_correction(), apply_correction()")

    # ---- 6 phases
    def s6(self, i):
        d = self.d
        Wd, Hd = 1800, 520
        img = np.full((Hd, Wd, 3), 255, np.uint8)
        t0 = d.rec["frame_ts"][0]
        T = (d.rec["frame_ts"][-1] - t0) / 1e9
        X = lambda t: int(60 + (t - t0) / 1e9 / T * (Wd - 120))                 # noqa: E731
        pc = {"calibration": (0, 150, 0), "validation": (180, 0, 180), "picture": (200, 120, 30),
              "blank": (170, 170, 170)}
        for r in d.fm.itertuples():
            cv2.rectangle(img, (X(r.start_ns), 120), (max(X(r.end_ns), X(r.start_ns) + 1), 220),
                          pc.get(r.phase, (0, 0, 0)), -1)
        if d.corners is not None:
            ink = d.corners.picture_ink.ffill().bfill().to_numpy()
            ts = d.corners.timestamp_ns.to_numpy()
            pts = np.c_[[X(t) for t in ts], 460 - np.clip(ink / max(np.nanmax(ink), 1e-6), 0, 1) * 160]
            cv2.polylines(img, [pts.astype(np.int32)], False, (40, 40, 40), 2, cv2.LINE_AA)
            text(img, "ink inside the frame (high = picture on screen)", (60, 290), 0.7)
        for k, (n, c) in enumerate(pc.items()):
            cv2.rectangle(img, (60 + k * 300, 40), (90 + k * 300, 70), c, -1)
            text(img, n, (100 + k * 300, 65), 0.8)
        for s in range(0, int(T) + 1, 20):
            x = int(60 + s / T * (Wd - 120))
            cv2.line(img, (x, 225), (x, 240), (0, 0, 0), 2)
            text(img, f"{s}s", (x - 15, 265), 0.6)
        x = X(d.rec["frame_ts"][i])
        cv2.line(img, (x, 100), (x, 480), (0, 0, 255), 3)
        counts = d.fm.phase.value_counts().to_dict()
        return img, (
            "STEP 6 - WHAT WAS ON SCREEN WHEN?\n\n"
            "Each fixation is labelled by what the screen showed at that moment:\n"
            "- calibration / validation: during a C or V dot (from step 4)\n"
            "- picture: the picture is on screen - recognised by the drawn lines ('ink') inside the "
            "frame (curve at the bottom)\n"
            "- blank: frame shown but empty\n\n"
            f"This recording: {counts}\n\n"
            "Only PICTURE fixations go into the analysis.\n"
            f"Picture shown for {d.summ.get('picture_viewing_s')} s.\n\n"
            "The red line is the frame chosen with the slider.\n\n"
            "Code: neon_pipeline.py  label_phases(), picture_ink()")

    # ---- 7 AOIs
    def s7(self, i):
        d = self.d
        fa = d.fa
        if fa is None or not len(fa):
            return np.full((400, 800, 3), 255, np.uint8), "No fixations_aoi.csv."
        i = int(np.clip(i, 0, len(fa) - 1))
        r = fa.iloc[i]
        s = 2
        img = cv2.resize(faded(d.tpl, 0.4), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        for n, m in d.masks.items():
            mask_outline(img, m, colour(n), 2, s)
        if r.aoi in d.masks:
            ov = img.copy()
            big = cv2.resize(d.masks[r.aoi].astype(np.uint8), (img.shape[1], img.shape[0])) > 0
            ov[big] = colour(r.aoi)
            img = cv2.addWeighted(img, 0.6, ov, 0.4, 0)
        prev = fa.iloc[max(0, i - 8):i]
        for k, p in enumerate(prev.itertuples()):
            if pd.notna(p.x_img):
                cv2.circle(img, (int(p.x_img * s), int(p.y_img * s)), 6, (90, 90, 90), -1)
        if pd.notna(r.x_img):
            c = (int(r.x_img * s), int(r.y_img * s))
            cv2.circle(img, c, int(d.pad_px * s), (0, 0, 0), 2, cv2.LINE_AA)
            cv2.circle(img, c, 12, (0, 0, 255), -1, cv2.LINE_AA)
            if pd.notna(r.get("x_img_raw", np.nan)):
                cr = (int(r.x_img_raw * s), int(r.y_img_raw * s))
                cv2.circle(img, cr, 8, (150, 150, 255), 2, cv2.LINE_AA)
                cv2.line(img, cr, c, (150, 150, 255), 1, cv2.LINE_AA)
        header(img, f"fixation {i + 1} of {len(fa)}:  {r.aoi}")
        dist = r.dist_to_aoi_px
        why = ("inside the outline" if dist == 0 else
               f"{dist:.0f} px outside -> within the padding ({d.pad_px:.0f} px), so it counts" if pd.notna(dist) and dist <= d.pad_px
               else "not on or near any object")
        cius = str(r.get("ciu23", "") or "").replace(";", ", ")
        bypad = str(r.get("ciu23_by_padding", "") or "")
        return img, (
            "STEP 7 - WHICH OBJECT WAS LOOKED AT?\n\n"
            "Each picture fixation is assigned ONE of 15 object AOIs:\n"
            "- inside an outline -> that object (overlap: the SMALLEST wins, e.g. plate beats woman)\n"
            "- just outside, within the padding (= the gaze accuracy) -> nearest object\n"
            "- otherwise -> Kitchen_background\n"
            "It also gets every CIU (23 content units) it falls in, plus every CIU that contains its "
            "object (Boy -> 'Boy taking-stealing', ...).\n\n"
            f"Fixation {i + 1}: {r.duration_ms:.0f} ms\n"
            f"  object: {r.aoi}  ({why})\n"
            f"  CIUs: {cius}\n" + (f"  added by padding: {bypad.replace(';', ', ')}\n" if bypad and bypad != 'nan' else "") +
            "\nRed dot = corrected position, pale ring = raw position, black circle = padding, grey = "
            "previous fixations.\n\n"
            "Code: neon_pipeline.py  assign_aois(), ciu_membership()")

    # ---- 8 speech
    def s8(self, i):
        d = self.d
        mn = d.mentions
        if mn is None or not len(mn):
            return np.full((400, 800, 3), 255, np.uint8), "No mentions.csv (run align_speech.py)."
        i = int(np.clip(i, 0, len(mn) - 1))
        r = mn.iloc[i]
        s = 2
        img = cv2.resize(faded(d.tpl, 0.4), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        if r.named_aoi in d.masks:
            mask_outline(img, d.masks[r.named_aoi], (0, 150, 0), 4, s)
        fa = d.fa
        win = fa[(fa.end_ns > r.onset_ns - 1e9) & (fa.start_ns <= r.onset_ns)]
        for k, p in enumerate(win.itertuples()):
            if pd.notna(p.x_img):
                c = (int(p.x_img * s), int(p.y_img * s))
                hit = p.aoi == r.named_aoi
                cv2.circle(img, c, 14, (0, 160, 0) if hit else (0, 0, 220), -1, cv2.LINE_AA)
                text(img, str(k + 1), (c[0] + 16, c[1] + 8), 0.7)
        ctx = ""
        if d.words is not None:
            j = int(np.argmin(np.abs(d.words.start_s - r.start_s)))
            w = list(d.words.word.astype(str))
            ctx = " ".join(w[max(0, j - 8):j]) + "  [" + w[j] + "]  " + " ".join(w[j + 1:j + 8])
        header(img, f'"{r.word}"  ->  {r.named_aoi}')
        evs = f"{r.eye_voice_span_ms:.0f} ms" if pd.notna(r.eye_voice_span_ms) else "none within 5 s"
        return img, (
            "STEP 8 - WHAT WAS SAID, AND WHERE WERE THEY LOOKING?\n\n"
            "1. Whisper transcribes the audio with a time for every word.\n"
            "2. Words go onto the same clock as the gaze.\n"
            "3. Object words are picked out ('boy', 'jar', 'water', ...); in 'cookie jar' only 'jar' counts.\n"
            "4. For each, the fixations in the 1 s before the word are checked.\n\n"
            f"Mention {i + 1} of {len(mn)}  at {r.start_s:.1f} s:\n  ...{ctx}...\n\n"
            f"  named: {r.named_aoi}   (green outline)\n"
            f"  looked at it in the second before: {'YES' if r.looked_in_window else 'no'}\n"
            f"  eye-voice span: {evs}\n\n"
            "Dots = fixations in that second, numbered in order; green = on the named object.\n\n"
            "Code: align_speech.py  transcribe(), align()")

    # ---- 9 features
    def s9(self, i):
        d = self.d
        p = d.res / ("graphs.png" if i == 0 else "heatmap.png")
        img = cv2.imread(str(p)) if p.exists() else np.full((400, 800, 3), 255, np.uint8)
        f = d.feats.iloc[0] if d.feats is not None and len(d.feats) else {}
        def g(k, fmt="{:.0f}"):
            v = f.get(k, np.nan) if hasattr(f, "get") else np.nan
            return fmt.format(v) if pd.notna(v) else "-"
        return img, (
            "STEP 9 - GRAPHS, HEATMAP, NUMBERS\n\n"
            "Slider left = graphs, right = heatmap.\n\n"
            "Spatio-semantic graphs (Ng et al. 2021): the 15 objects are nodes at fixed places; edges "
            "follow the ORDER - left: order LOOKED AT, right: order NAMED.\n\n"
            "                 gaze     speech\n"
            f"nodes           {g('gaze_nodes'):>6}   {g('speech_nodes'):>6}\n"
            f"unique objects  {g('gaze_unique_nodes'):>6}   {g('speech_unique_nodes'):>6}\n"
            f"total path px   {g('gaze_total_path_px'):>6}   {g('speech_total_path_px'):>6}\n"
            f"cycles          {g('gaze_cycles'):>6}   {g('speech_cycles'):>6}\n"
            f"quadrant cross  {g('gaze_quadrant_cross_ratio', '{:.2f}'):>6}   "
            f"{g('speech_quadrant_cross_ratio', '{:.2f}'):>6}\n\n"
            f"Named things looked at just before: {g('speech_looked_before_pct')}%\n"
            f"Eye-voice span (median): {g('eye_voice_span_median_ms')} ms\n\n"
            "Heatmap: fixation time, smoothed by 1 degree.\n\n"
            "All in one row per participant: features.csv (+ aoi_features.csv, transitions.csv).\n\n"
            "Code: features.py  graph_features(), aoi_features(), draw_graph(), heatmap()")


STEP_DEFS = [  # (title, method, slider: 'frame' | 'fixation' | 'mention' | 'toggle' | None)
    ("0  Inputs", "s0", "frame"),
    ("1  Find the picture", "s1", "frame"),
    ("2  Undistort", "s2", "frame"),
    ("3  Video -> picture", "s3", "frame"),
    ("4  Accuracy at the dots", "s4", None),
    ("5  Gaze correction", "s5", None),
    ("6  Phases", "s6", "frame"),
    ("7  AOIs", "s7", "fixation"),
    ("8  Speech", "s8", "mention"),
    ("9  Graphs & heatmap", "s9", "toggle"),
]


# ============================================================================ GUI
class App:
    def __init__(self, root, data):
        self.root, self.d, self.steps = root, data, Steps(data)
        root.title(f"Pipeline demo - {data.res.name}")
        root.geometry("1500x900")
        self.step = 0
        self.pos = {"frame": self._start_frame(), "fixation": 0, "mention": 0, "toggle": 0}
        self.playing = False
        self._build()
        self.show()

    def _start_frame(self):
        """A frame with the picture on screen, for a good first impression."""
        on = self.d.summ.get("picture_on_ns")
        if on:
            return int(np.searchsorted(self.d.rec["frame_ts"], on)) + 150
        return 0

    def _build(self):
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        left = ttk.Frame(self.root, padding=8)
        left.pack(side="left", fill="y")
        ttk.Label(left, text="Steps", font=("Helvetica", 14, "bold")).pack(anchor="w")
        self.lst = tk.Listbox(left, width=24, height=len(STEP_DEFS), font=("Helvetica", 13),
                              activestyle="none", exportselection=False)
        for t, _, _ in STEP_DEFS:
            self.lst.insert("end", t)
        self.lst.pack(fill="y", pady=6)
        self.lst.bind("<<ListboxSelect>>", lambda e: self.go(self.lst.curselection()[0]))
        nav = ttk.Frame(left)
        nav.pack(fill="x", pady=6)
        ttk.Button(nav, text="◀ Back", command=lambda: self.go(self.step - 1)).pack(side="left", expand=True)
        ttk.Button(nav, text="Next ▶", command=lambda: self.go(self.step + 1)).pack(side="left", expand=True)
        ttk.Label(left, text="Keys: ← → step\n, . frame   [ ] ±30 frames\nspace play",
                  foreground="#666").pack(anchor="w", pady=10)

        mid = ttk.Frame(self.root, padding=(4, 8))
        mid.pack(side="left", fill="both", expand=True)
        self.title = ttk.Label(mid, text="", font=("Helvetica", 16, "bold"))
        self.title.pack(anchor="w")
        self.box = tk.Frame(mid, bg="#f4f4f4")
        self.box.pack(fill="both", expand=True, pady=6)
        self.box.pack_propagate(False)
        self.view = tk.Label(self.box, bg="#f4f4f4")
        self.view.pack(fill="both", expand=True)
        sb = ttk.Frame(mid)
        sb.pack(fill="x")
        self.play_btn = ttk.Button(sb, text="▶ Play", width=8, command=self.toggle_play)
        self.play_btn.pack(side="left")
        self.slider = ttk.Scale(sb, from_=0, to=1, orient="horizontal", command=self._slid)
        self.slider.pack(side="left", fill="x", expand=True, padx=8)
        self.slabel = ttk.Label(sb, text="", width=22)
        self.slabel.pack(side="left")

        right = ttk.Frame(self.root, padding=8, width=430)
        right.pack(side="right", fill="y")
        right.pack_propagate(False)
        self.txt = tk.Text(right, wrap="word", font=("Menlo", 12), relief="flat", bg="#fafafa",
                           padx=10, pady=10)
        self.txt.pack(fill="both", expand=True)

        r = self.root
        r.bind("<Right>", lambda e: self.go(self.step + 1))
        r.bind("<Left>", lambda e: self.go(self.step - 1))
        r.bind("<period>", lambda e: self.nudge(1))
        r.bind("<comma>", lambda e: self.nudge(-1))
        r.bind("<bracketright>", lambda e: self.nudge(30))
        r.bind("<bracketleft>", lambda e: self.nudge(-30))
        r.bind("<space>", lambda e: self.toggle_play())
        self.box.bind("<Configure>", lambda e: self._paint())

    # ---- navigation
    def kind(self):
        return STEP_DEFS[self.step][2]

    def maxpos(self, k):
        return {"frame": len(self.d.frames) - 1,
                "fixation": (len(self.d.fa) - 1) if self.d.fa is not None else 0,
                "mention": (len(self.d.mentions) - 1) if self.d.mentions is not None else 0,
                "toggle": 1}.get(k, 0)

    def go(self, k):
        self.step = int(np.clip(k, 0, len(STEP_DEFS) - 1))
        self.lst.selection_clear(0, "end")
        self.lst.selection_set(self.step)
        self.show()

    def nudge(self, n):
        k = self.kind()
        if k:
            self.pos[k] = int(np.clip(self.pos[k] + n, 0, self.maxpos(k)))
            self.show()

    def _slid(self, v):
        k = self.kind()
        if k and not self._setting:
            p = int(round(float(v)))
            if p != self.pos[k]:
                self.pos[k] = p
                self.show(update_slider=False)

    def toggle_play(self):
        self.playing = not self.playing and self.kind() in ("frame", "fixation", "mention")
        self.play_btn.config(text="❚❚ Pause" if self.playing else "▶ Play")
        if self.playing:
            self._tick()

    def _tick(self):
        if not self.playing:
            return
        k = self.kind()
        if k not in ("frame", "fixation", "mention") or self.pos[k] >= self.maxpos(k):
            self.toggle_play()
            return
        self.nudge(3 if k == "frame" else 1)
        self.root.after(60 if k == "frame" else 700, self._tick)

    # ---- render
    _setting = False

    def show(self, update_slider=True):
        title, meth, k = STEP_DEFS[self.step]
        self.title.config(text=title)
        self.lst.selection_clear(0, "end")
        self.lst.selection_set(self.step)
        if k:
            self._setting = True
            self.slider.state(["!disabled"])
            self.slider.config(to=max(self.maxpos(k), 1))
            if update_slider:
                self.slider.set(self.pos[k])
            self._setting = False
            label = {"frame": f"frame {self.pos[k]}  ({self.d.t_of(min(self.pos[k], len(self.d.rec['frame_ts']) - 1)):.1f} s)",
                     "fixation": f"fixation {self.pos[k] + 1} / {self.maxpos(k) + 1}",
                     "mention": f"mention {self.pos[k] + 1} / {self.maxpos(k) + 1}",
                     "toggle": "graphs" if self.pos[k] == 0 else "heatmap"}[k]
            self.slabel.config(text=label)
        else:
            self.slider.state(["disabled"])
            self.slabel.config(text="")
        try:
            img, expl = getattr(self.steps, meth)(self.pos.get(k, 0) if k else 0)
        except Exception as e:                                   # keep the demo alive
            img, expl = np.full((300, 900, 3), 255, np.uint8), f"Could not draw this step:\n{type(e).__name__}: {e}"
        self.img = img
        self.txt.config(state="normal")
        self.txt.delete("1.0", "end")
        self.txt.insert("1.0", expl)
        self.txt.config(state="disabled")
        self._paint()

    def _paint(self):
        if getattr(self, "img", None) is None:
            return
        bw, bh = max(self.box.winfo_width(), 200), max(self.box.winfo_height(), 200)
        h, w = self.img.shape[:2]
        s = min(bw / w, bh / h)
        im = cv2.resize(self.img, (max(1, int(w * s)), max(1, int(h * s))), interpolation=cv2.INTER_AREA)
        self.photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(im, cv2.COLOR_BGR2RGB)))
        self.view.config(image=self.photo)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", required=True, help="Neon export folder (data/<PID>)")
    ap.add_argument("--results", required=True, help="processed results folder (results/<PID>)")
    ap.add_argument("--template", default="aoi_template")
    a = ap.parse_args()
    for f in ("summary.json", "corners.csv", "gaze_mapped.csv", "fixations_aoi.csv"):
        if not (Path(a.results) / f).exists():
            sys.exit(f"{a.results}/{f} missing - run neon_pipeline.py on this recording first.")
    print("Loading ...")
    data = Data(a.rec, a.results, a.template)
    root = tk.Tk()
    App(root, data)
    root.mainloop()


if __name__ == "__main__":
    main()
