"""
pipeline_demo.py - a click-through presentation of the whole pipeline on one participant.

    python tools/pipeline_demo.py --rec data/P01 --results results/P01

Builds ONE self-contained page, results/<PID>/demo.html (all images inside it, works offline on
any computer), and opens it in the browser. Next / Back or the arrow keys walk through:

    overview -> inputs -> find the picture -> undistort -> video to picture -> accuracy and
    correction -> phases -> objects (AOIs) -> speech -> graphs and heatmap -> outputs

Everything shown is the participant's REAL intermediate data. Run neon_pipeline.py (and
align_speech.py, features.py) on the recording first. The page contains participant data and the
Cookie Theft picture: keep it local, don't upload it.
"""
import argparse, base64, html, json, sys, webbrowser
from pathlib import Path

import av
import cv2
import numpy as np
import pandas as pd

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
        self.tpl_dir = tpl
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
        if i >= 0:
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


# ============================================================================ the presentation
def jpg(img, max_w=1400, q=80):
    """BGR image -> data URI (JPEG), scaled down to max_w."""
    h, w = img.shape[:2]
    if w > max_w:
        img = cv2.resize(img, (max_w, int(h * max_w / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, q])
    return "data:image/jpeg;base64," + base64.b64encode(buf.tobytes()).decode()


def esc(x):
    return html.escape(str(x))


def fmt(v, f="{:.2f}", none="–"):
    try:
        return none if v is None or (isinstance(v, float) and np.isnan(v)) else f.format(v)
    except (TypeError, ValueError):
        return esc(v)


class Deck:
    """Collects slides and writes one HTML page."""

    def __init__(self):
        self.slides = []

    def add(self, kicker, title, lead, visual, points=(), stats=(), code=""):
        self.slides.append(dict(kicker=kicker, title=title, lead=lead, visual=visual,
                                points=list(points), stats=list(stats), code=code))

    # ---- visual blocks
    @staticmethod
    def image(img, alt=""):
        return f'<img class="shot" src="{jpg(img)}" alt="{esc(alt)}">'

    @staticmethod
    def clip(frames, labels):
        """Auto-playing flipbook with play/pause and a scrubber."""
        imgs = "".join(f'<img src="{jpg(f, 1300, 72)}" data-label="{esc(l)}"{" hidden" if k else ""}>'
                       for k, (f, l) in enumerate(zip(frames, labels)))
        return (f'<div class="clip"><div class="frames">{imgs}</div>'
                f'<div class="clipbar"><button class="pp" aria-label="Play or pause">❚❚</button>'
                f'<input type="range" min="0" max="{len(frames) - 1}" value="0" aria-label="Frame">'
                f'<span class="cl">{esc(labels[0])}</span></div></div>')

    @staticmethod
    def toggle(options):
        """[(label, html)] with a segmented switch."""
        btns = "".join(f'<button class="seg{" on" if k == 0 else ""}" data-k="{k}">{esc(l)}</button>'
                       for k, (l, _) in enumerate(options))
        panes = "".join(f'<div class="pane"{" hidden" if k else ""}>{h}</div>' for k, (_, h) in enumerate(options))
        return f'<div class="toggle"><div class="segs">{btns}</div>{panes}</div>'

    # ---- page
    def write(self, path, title):
        n = len(self.slides)
        out = []
        for k, s in enumerate(self.slides):
            stats = "".join(f'<div class="stat"><b>{v}</b><span>{esc(l)}</span></div>' for l, v in s["stats"])
            pts = "".join(f"<li>{p}</li>" for p in s["points"])
            out.append(f'''
<section class="slide" data-i="{k}"{" hidden" if k else ""}>
  <div class="visual">{s["visual"]}</div>
  <aside class="notes">
    <div class="kicker">{esc(s["kicker"])}</div>
    <h2>{esc(s["title"])}</h2>
    <p class="lead">{s["lead"]}</p>
    {f'<div class="stats">{stats}</div>' if stats else ""}
    {f"<ul>{pts}</ul>" if pts else ""}
    {f'<div class="code">{esc(s["code"])}</div>' if s["code"] else ""}
  </aside>
</section>''')
        dots = "".join(f'<button class="dot" data-i="{k}" aria-label="Slide {k + 1}: {esc(s["title"])}"></button>'
                       for k, s in enumerate(self.slides))
        Path(path).write_text(PAGE.replace("%%TITLE%%", esc(title)).replace("%%SLIDES%%", "".join(out))
                              .replace("%%DOTS%%", dots).replace("%%N%%", str(n)), encoding="utf-8")


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pipeline demo</title>
<style>
:root{--bg:#f6f5f2;--card:#fff;--ink:#1d1d1f;--muted:#6e6e73;--line:#e4e2dd;--accent:#2f6fde;--accent-ink:#fff;
--good:#1f8a4c;--bad:#c2412d;--shadow:0 1px 2px rgba(0,0,0,.04),0 8px 30px rgba(0,0,0,.06)}
@media (prefers-color-scheme:dark){:root{--bg:#151516;--card:#1f1f21;--ink:#f2f2f2;--muted:#a1a1a6;--line:#333336;
--accent:#5b93f0;--shadow:none}}
*{box-sizing:border-box}[hidden]{display:none!important}html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--ink);font:16px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;
display:flex;flex-direction:column;overflow:hidden}
header{display:flex;align-items:center;gap:16px;padding:14px 24px}
header h1{font-size:15px;font-weight:600;margin:0;letter-spacing:.01em}
header .count{margin-left:auto;color:var(--muted);font-variant-numeric:tabular-nums;font-size:14px}
.progress{height:3px;background:var(--line)}.progress i{display:block;height:100%;background:var(--accent);transition:width .3s}
main{flex:1;min-height:0;padding:20px 24px 8px}
.slide{height:100%;display:grid;grid-template-columns:minmax(0,1fr) 380px;gap:24px}
.slide[hidden]{display:none}
.visual{min-height:0;background:var(--card);border-radius:16px;box-shadow:var(--shadow);border:1px solid var(--line);
display:flex;align-items:center;justify-content:center;padding:14px;overflow:hidden}
.visual>*{max-width:100%;max-height:100%}
.shot,.pane img{display:block;max-width:100%;max-height:calc(100vh - 230px);object-fit:contain;border-radius:8px;margin:auto}
.frames img,.toggle .pane img,.mimg img{display:block;max-width:100%;max-height:calc(100vh - 300px);object-fit:contain;border-radius:8px;margin:auto}
.notes{overflow:auto;padding:6px 4px}
.kicker{color:var(--accent);font-weight:600;font-size:13px;text-transform:uppercase;letter-spacing:.08em}
h2{font-size:28px;line-height:1.2;margin:6px 0 10px}
.lead{font-size:17px;color:var(--ink);margin:0 0 16px}
ul{padding-left:20px;margin:12px 0;color:var(--ink)}li{margin:6px 0}li::marker{color:var(--muted)}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:10px;margin:14px 0}
.stat{background:var(--card);border:1px solid var(--line);border-radius:12px;padding:10px 12px}
.stat b{display:block;font-size:22px;font-variant-numeric:tabular-nums}.stat span{color:var(--muted);font-size:13px}
.code{margin-top:16px;font:12px/1.4 ui-monospace,Menlo,monospace;color:var(--muted);border-top:1px solid var(--line);padding-top:10px}
footer{display:flex;align-items:center;gap:14px;padding:12px 24px 18px}
.nav{border:0;border-radius:999px;padding:12px 22px;font:600 15px/1 inherit;cursor:pointer;background:var(--card);
color:var(--ink);border:1px solid var(--line)}
.nav.primary{background:var(--accent);color:var(--accent-ink);border-color:var(--accent)}
.nav:disabled{opacity:.35;cursor:default}
.dots{display:flex;gap:8px;flex:1;justify-content:center;flex-wrap:wrap}
.dot{width:10px;height:10px;border-radius:50%;border:0;padding:0;background:var(--line);cursor:pointer}
.dot.on{background:var(--accent);transform:scale(1.25)}
button:focus-visible,input:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
.clip,.toggle{width:100%;display:flex;flex-direction:column;align-items:center;gap:10px}
.clipbar{display:flex;align-items:center;gap:12px;width:min(100%,760px)}
.clipbar input{flex:1;accent-color:var(--accent)}.cl{color:var(--muted);font-size:13px;min-width:150px;text-align:right;font-variant-numeric:tabular-nums}
.pp{width:38px;height:38px;border-radius:50%;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.segs{display:inline-flex;background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:3px}
.seg{border:0;background:transparent;color:var(--muted);padding:7px 16px;border-radius:999px;font:600 14px/1 inherit;cursor:pointer}
.seg.on{background:var(--card);color:var(--ink);box-shadow:var(--shadow)}
.pane{width:100%}.pane[hidden]{display:none}
.bars{width:100%;max-width:760px;display:grid;grid-template-columns:110px 1fr 44px;gap:6px 12px;align-items:center;font-size:14px}
.bars i{display:block;height:14px;border-radius:7px;background:var(--accent)}.bars em{font-style:normal;color:var(--muted);text-align:right;font-variant-numeric:tabular-nums}
.flow{display:grid;grid-template-columns:repeat(auto-fill,minmax(150px,1fr));gap:10px;width:100%;max-width:900px;counter-reset:s}
.flow div{background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:12px;font-size:14px}
.flow div b{display:block;font-size:15px;margin-bottom:2px}
.transcript{max-width:820px;max-height:calc(100vh - 260px);overflow:auto;font-size:17px;line-height:1.9;padding:4px 10px}
.transcript mark{border-radius:6px;padding:2px 6px;cursor:pointer;color:inherit}
.transcript mark.y{background:color-mix(in srgb,var(--good) 22%,transparent)}
.transcript mark.n{background:color-mix(in srgb,var(--bad) 20%,transparent)}
.transcript mark.sel{outline:2px solid var(--accent)}
.speech{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.1fr);gap:16px;width:100%;align-items:center}
.legend{display:flex;gap:16px;font-size:13px;color:var(--muted);margin:4px 10px}
.legend span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.legend .y::before{background:var(--good)}.legend .n::before{background:var(--bad)}
.files{width:100%;max-width:820px;border-collapse:collapse;font-size:15px}
.files td{padding:9px 10px;border-bottom:1px solid var(--line);vertical-align:top}.files td:first-child{font:13px ui-monospace,Menlo,monospace;white-space:nowrap}
.codewrap{width:100%;max-width:980px;display:flex;flex-direction:column;gap:10px}
.codecap{display:flex;flex-direction:column;gap:2px}.codecap b{font-size:16px}.codecap span{color:var(--muted);font:12px ui-monospace,Menlo,monospace}
.codeblock{margin:0;background:#101217;color:#e8e6e3;border-radius:12px;padding:16px 18px;overflow:auto;
font:14px/1.6 ui-monospace,SFMono-Regular,Menlo,monospace;max-height:calc(100vh - 330px);white-space:pre}
.tk{color:#ff7ab2}.ts{color:#ffa657}.tc{color:#7f8c98;font-style:italic}.tn{color:#d2a8ff}.tf{color:#79c0ff}
.explore{display:grid;grid-template-columns:minmax(0,1fr) 290px;gap:16px;width:100%;align-items:start}
.xmain{display:flex;flex-direction:column;gap:8px;min-width:0}
#xsvg{width:100%;height:auto;max-height:calc(100vh - 330px);border-radius:8px;cursor:crosshair;background:#fff}
.xbar{display:flex;align-items:center;gap:12px}.xbar input{flex:1;accent-color:var(--accent)}
.xsub{min-height:26px;font-size:15px;color:var(--muted);text-align:center}.xsub b{color:var(--ink)}
.xinfo{background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:12px 14px;font-size:14px;max-height:calc(100vh - 300px);overflow:auto}
.xinfo h3{margin:0 0 6px;font-size:17px}.xinfo .muted{color:var(--muted)}.xinfo dl{display:grid;grid-template-columns:auto 1fr;gap:4px 10px;margin:8px 0}
.xinfo dt{color:var(--muted)}.xinfo dd{margin:0}.chip{display:inline-block;border-radius:999px;padding:2px 9px;margin:2px 3px 2px 0;font-size:12px;background:var(--card);border:1px solid var(--line)}
@media (max-width:900px){.explore{grid-template-columns:1fr}body{overflow:auto}.slide{grid-template-columns:1fr;height:auto}.speech{grid-template-columns:1fr}
.shot,.frames img,.pane img{max-height:60vh}main{padding:12px 16px}header,footer{padding-left:16px;padding-right:16px}}
</style></head><body>
<header><h1>%%TITLE%%</h1><span class="count" id="count"></span></header>
<div class="progress"><i id="bar"></i></div>
<main>%%SLIDES%%</main>
<footer><button class="nav" id="back">← Back</button><div class="dots">%%DOTS%%</div>
<button class="nav primary" id="next">Next →</button></footer>
<script>
(()=>{const S=[...document.querySelectorAll('.slide')],D=[...document.querySelectorAll('.dot')],N=%%N%%;let cur=0,timers=[];
function stopClips(){timers.forEach(clearInterval);timers=[]}
function startClips(s){s.querySelectorAll('.clip').forEach(c=>{const im=[...c.querySelectorAll('.frames img')],r=c.querySelector('input'),
 lab=c.querySelector('.cl'),pp=c.querySelector('.pp');let k=+r.value,play=true;
 const show=j=>{k=(j+im.length)%im.length;im.forEach((x,q)=>x.hidden=q!==k);r.value=k;lab.textContent=im[k].dataset.label};
 const t=setInterval(()=>{if(play)show(k+1)},650);timers.push(t);
 r.oninput=()=>{play=false;pp.textContent='▶';show(+r.value)};pp.onclick=()=>{play=!play;pp.textContent=play?'❚❚':'▶'}})}
function go(i){i=Math.max(0,Math.min(N-1,i));stopClips();S[cur].hidden=true;cur=i;S[cur].hidden=false;
 D.forEach((d,k)=>d.classList.toggle('on',k===cur));document.getElementById('count').textContent=(cur+1)+' / '+N;
 document.getElementById('bar').style.width=((cur+1)/N*100)+'%';
 document.getElementById('back').disabled=cur===0;const nx=document.getElementById('next');nx.disabled=cur===N-1;
 startClips(S[cur]);try{history.replaceState(null,'','#'+(cur+1))}catch(e){}}
document.getElementById('back').onclick=()=>go(cur-1);document.getElementById('next').onclick=()=>go(cur+1);
D.forEach(d=>d.onclick=()=>go(+d.dataset.i));
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;
 if(e.key==='ArrowRight'||e.key===' '||e.key==='PageDown'){e.preventDefault();go(cur+1)}
 if(e.key==='ArrowLeft'||e.key==='PageUp'){e.preventDefault();go(cur-1)}
 if(e.key==='Home')go(0);if(e.key==='End')go(N-1)});
document.querySelectorAll('.toggle').forEach(t=>{const b=[...t.querySelectorAll('.seg')],p=[...t.querySelectorAll('.pane')];
 b.forEach((x,k)=>x.onclick=()=>{b.forEach((y,q)=>y.classList.toggle('on',q===k));p.forEach((y,q)=>y.hidden=q!==k)})});
document.querySelectorAll('.speech').forEach(sp=>{const m=[...sp.querySelectorAll('mark')],im=[...sp.querySelectorAll('.mimg img')];
 m.forEach(x=>x.onclick=()=>{m.forEach(y=>y.classList.remove('sel'));x.classList.add('sel');im.forEach((y,q)=>y.hidden=q!==+x.dataset.k)})});
const X=document.getElementById('xdata');if(X)explore(JSON.parse(X.textContent));
const h=parseInt(location.hash.slice(1));go(isNaN(h)?0:h-1)})();
function explore(D){const NS='http://www.w3.org/2000/svg',svg=document.getElementById('xsvg'),info=document.getElementById('xinfo'),
 rng=document.getElementById('xt'),tl=document.getElementById('xtime'),sub=document.getElementById('xsub'),pb=document.getElementById('xplay');
 const el=(n,a)=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);return e};
 svg.appendChild(el('image',{href:D.pic,x:0,y:0,width:D.W,height:D.H,opacity:.55}));
 const path=el('polyline',{fill:'none',stroke:'#444','stroke-width':1.2,'stroke-opacity':.55});svg.appendChild(path);
 const ring=el('circle',{r:0,fill:'none',stroke:'#111','stroke-width':2.5,'stroke-dasharray':'5 4'});
 const probe=el('circle',{r:0,fill:'none',stroke:'#2f6fde','stroke-width':2.5});
 const raw=el('line',{stroke:'#c2412d','stroke-width':2,'stroke-dasharray':'3 3'});
 const dots=D.fix.map((f,i)=>{const c=el('circle',{cx:f.x,cy:f.y,r:Math.max(3,Math.sqrt(f.d)/2.2),fill:D.cols[f.a]||'#999',
  stroke:'#fff','stroke-width':1.2,'fill-opacity':.9});c.style.cursor='pointer';
  c.addEventListener('click',ev=>{ev.stopPropagation();pick(i)});svg.appendChild(c);return c});
 [raw,ring,probe].forEach(e=>svg.appendChild(e));
 const end=D.end;let T=end,play=false,timer=null;
 const maps={};const load=(k,src)=>new Promise(r=>{const im=new Image();im.onload=()=>{const cv=document.createElement('canvas');
  cv.width=D.W;cv.height=D.H;const cx=cv.getContext('2d',{willReadFrequently:true});cx.drawImage(im,0,0);maps[k]=cx;r()};im.src=src});
 load('o',D.objmap);load('c',D.ciumap);
 const esc=s=>String(s).replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
 const chips=s=>s?s.split(';').filter(Boolean).map(x=>'<span class="chip">'+esc(x)+'</span>').join(''):'<span class="muted">none</span>';
 function setT(t){T=Math.max(0,Math.min(end,t));rng.value=Math.round(T/end*1000);tl.textContent=T.toFixed(1)+' s';
  const pts=[];D.fix.forEach((f,i)=>{const on=f.t<=T;dots[i].style.display=on?'':'none';if(on)pts.push(f.x+','+f.y)});
  path.setAttribute('points',pts.slice(-25).join(' '));
  const near=D.words.filter(w=>w.t>T-2.2&&w.t<=T+0.3);sub.innerHTML=near.map(w=>w.m?'<b>'+esc(w.w)+'</b>':esc(w.w)).join(' ')||'&nbsp;'}
 function pick(i){const f=D.fix[i];ring.setAttribute('cx',f.x);ring.setAttribute('cy',f.y);ring.setAttribute('r',D.pad);probe.setAttribute('r',0);
  if(f.rx!=null){raw.setAttribute('x1',f.rx);raw.setAttribute('y1',f.ry);raw.setAttribute('x2',f.x);raw.setAttribute('y2',f.y)}
  const moved=f.rx!=null?Math.hypot(f.x-f.rx,f.y-f.ry):null;
  const why=f.dist===0?'inside the outline':(f.dist!=null&&f.dist<=D.pad?f.dist.toFixed(0)+' px outside, within the padding':'not on any object');
  info.innerHTML='<h3>Fixation '+(i+1)+' of '+D.fix.length+'</h3><dl><dt>Time</dt><dd>'+f.t.toFixed(1)+' s</dd><dt>Duration</dt><dd>'+f.d+' ms</dd>'+
  '<dt>Object</dt><dd><b>'+esc(f.a)+'</b></dd><dt>Why</dt><dd>'+why+'</dd>'+(moved!=null?'<dt>Correction</dt><dd>moved '+moved.toFixed(0)+' px (red dashes = raw)</dd>':'')+
  '</dl><div class="muted">CIUs</div>'+chips(f.c)+'<p class="muted">Dashed circle = padding ('+D.pad.toFixed(0)+' px).</p>'}
 svg.addEventListener('click',ev=>{const p=svg.createSVGPoint();p.x=ev.clientX;p.y=ev.clientY;const q=p.matrixTransform(svg.getScreenCTM().inverse());
  const x=Math.round(q.x),y=Math.round(q.y);if(x<0||y<0||x>=D.W||y>=D.H||!maps.o)return;
  const o=maps.o.getImageData(x,y,1,1).data[0],cd=maps.c.getImageData(x,y,1,1).data,bits=cd[2]|(cd[1]<<8)|(cd[0]<<16);
  const cius=D.c23.filter((n,k)=>bits&(1<<k));probe.setAttribute('cx',x);probe.setAttribute('cy',y);probe.setAttribute('r',9);
  ring.setAttribute('r',0);raw.setAttribute('x1',0);raw.setAttribute('x2',0);raw.setAttribute('y1',0);raw.setAttribute('y2',0);
  const here=D.fix.filter(f=>Math.hypot(f.x-x,f.y-y)<=D.pad).length;
  info.innerHTML='<h3>This spot ('+x+', '+y+')</h3><dl><dt>Object</dt><dd><b>'+(o?esc(D.objs[o-1]):'none (background)')+'</b></dd>'+
  '<dt>Fixations</dt><dd>'+here+' within '+D.pad.toFixed(0)+' px</dd></dl><div class="muted">CIUs at this spot</div>'+chips(cius.join(';'))+
  '<p class="muted">Where outlines overlap, the smallest object wins, exactly as in the analysis.</p>'});
 rng.oninput=()=>{play=false;pb.textContent='▶';setT(rng.value/1000*end)};
 pb.onclick=()=>{play=!play;pb.textContent=play?'❚❚':'▶';if(play){if(T>=end)setT(0);clearInterval(timer);
  timer=setInterval(()=>{if(!play)return clearInterval(timer);setT(T+0.25);if(T>=end){play=false;pb.textContent='▶'}},50)}};
 setT(end)}
</script></body></html>"""


def picture_frames(d, n):
    """n frame indices spread over the picture phase where the picture was detected."""
    on, off = d.summ.get("picture_on_ns"), d.summ.get("picture_off_ns")
    ts = d.rec["frame_ts"]
    ok = (d.corners.status == "detected").to_numpy() if d.corners is not None else np.ones(len(ts), bool)
    idx = np.where(ok & (ts[:len(ok)] >= (on or ts[0])) & (ts[:len(ok)] <= (off or ts[-1])))[0]
    if not len(idx):
        idx = np.arange(len(ts))
    return [int(idx[k]) for k in np.linspace(0, len(idx) - 1, n).astype(int)]


def aoi_overview(d):
    s = 2
    img = cv2.resize(faded(d.tpl, 0.45), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for n, m in d.masks.items():
        mask_outline(img, m, colour(n), 2, s)
    for r in d.fa.itertuples():
        if pd.notna(r.x_img) and r.aoi in d.masks:
            cv2.circle(img, (int(r.x_img * s), int(r.y_img * s)), 7, colour(r.aoi), -1, cv2.LINE_AA)
            cv2.circle(img, (int(r.x_img * s), int(r.y_img * s)), 7, (255, 255, 255), 1, cv2.LINE_AA)
    return img


TOOLS = Path(__file__).resolve().parent
PY_KW = set("""def return if elif else for while in not and or is None True False import from as with
try except raise class lambda yield pass break continue""".split())


def highlight(code):
    """Tiny Python highlighter -> HTML (comments, strings, keywords, numbers, function names)."""
    import re
    tok = re.compile(r"(#[^\n]*)|(\"[^\"\n]*\"|'[^'\n]*')|\b(\d+\.?\d*(?:e-?\d+)?)\b|\b([A-Za-z_]\w*)\b(\s*\()?")
    out, pos = [], 0
    for m in tok.finditer(code):
        out.append(esc(code[pos:m.start()]))
        c, st, num, word, call = m.groups()
        if c:
            out.append(f'<span class="tc">{esc(c)}</span>')
        elif st:
            out.append(f'<span class="ts">{esc(st)}</span>')
        elif num:
            out.append(f'<span class="tn">{esc(num)}</span>')
        elif word in PY_KW:
            out.append(f'<span class="tk">{esc(word)}</span>' + esc(call or ""))
        elif call:
            out.append(f'<span class="tf">{esc(word)}</span>' + esc(call))
        else:
            out.append(esc(word))
        pos = m.end()
    out.append(esc(code[pos:]))
    return "".join(out)


def snip(file, start, end, max_lines=18):
    """Lines of tools/<file> from the first line containing `start` to the next containing `end`
    (inclusive), dedented. Read at build time, so the slides always show the current code."""
    import textwrap
    lines = (TOOLS / file).read_text().splitlines()
    i = next((k for k, l in enumerate(lines) if start in l), None)
    if i is None:
        return f"# ({start!r} not found in {file})"
    j = next((k for k in range(i, len(lines)) if end in lines[k]), i)
    part = lines[i:j + 1][:max_lines]
    return textwrap.dedent("\n".join(part))


def code_block(caption, where, *parts):
    """parts: (file, start, end). Joined with '...'."""
    body = "\n    ...\n".join(snip(*pt) for pt in parts)
    return (f'<div class="codewrap"><div class="codecap"><b>{esc(caption)}</b>'
            f'<span>{esc(where)}</span></div><pre class="codeblock">{highlight(body)}</pre></div>')


def label_maps(d, names23):
    """PNG lookup maps for the Explore slide: object index per pixel (smallest AOI wins, as in
    assign_aois) and a 24-bit CIU bitmask per pixel."""
    objs = sorted(d.masks, key=lambda n: d.masks[n].sum())
    obj = np.zeros((d.H, d.W), np.uint8)
    for k in range(len(objs) - 1, -1, -1):                  # paint largest first, smallest last
        obj[d.masks[objs[k]]] = k + 1
    m23 = npl.load_masks(Path(d.tpl_dir).parent / "ciu23_masks") if (Path(d.tpl_dir).parent / "ciu23_masks").exists() else {}
    bits = np.zeros((d.H, d.W), np.uint32)
    for k, n in enumerate(names23):
        if n in m23:
            bits[m23[n]] |= np.uint32(1 << k)
    ciu = np.dstack([bits & 255, (bits >> 8) & 255, (bits >> 16) & 255]).astype(np.uint8)   # B, G, R
    enc = lambda im: "data:image/png;base64," + base64.b64encode(cv2.imencode(".png", im)[1].tobytes()).decode()  # noqa: E731
    return objs, enc(np.dstack([obj] * 3)), enc(ciu)


def explore(d):
    """The interactive slide: replay the scanpath, click fixations or any spot on the picture."""
    names23 = sorted(p.stem for p in (Path(d.tpl_dir).parent / "ciu23_masks").glob("*.png")) \
        if (Path(d.tpl_dir).parent / "ciu23_masks").exists() else []
    objs, objmap, ciumap = label_maps(d, names23)
    t0 = d.summ.get("picture_on_ns") or int(d.fa.start_ns.min())
    fx = []
    for r in d.fa.itertuples():
        if pd.isna(r.x_img):
            continue
        fx.append({"t": round((r.start_ns - t0) / 1e9, 2), "d": round(r.duration_ms), "x": round(r.x_img, 1),
                   "y": round(r.y_img, 1), "rx": None if pd.isna(getattr(r, "x_img_raw", np.nan)) else round(r.x_img_raw, 1),
                   "ry": None if pd.isna(getattr(r, "y_img_raw", np.nan)) else round(r.y_img_raw, 1),
                   "a": r.aoi, "c": str(getattr(r, "ciu23", "") or "").replace("nan", ""),
                   "dist": None if pd.isna(r.dist_to_aoi_px) else round(r.dist_to_aoi_px, 1)})
    words = []
    if d.words is not None:
        audio0 = (d.rec["frame_ts"][0] - t0) / 1e9
        words = [{"t": round(audio0 + w.start_s, 2), "w": str(w.word)} for w in d.words.itertuples()]
    named = set(d.mentions.start_s.round(2)) if d.mentions is not None else set()
    if d.words is not None:
        for w, row in zip(words, d.words.itertuples()):
            if round(row.start_s, 2) in named:
                w["m"] = 1
    cols = {n: "#%02x%02x%02x" % colour(n)[::-1] for n in objs}
    data = {"W": d.W, "H": d.H, "fix": fx, "words": words, "objs": objs, "c23": names23, "cols": cols,
            "end": round(max((f["t"] + f["d"] / 1000 for f in fx), default=1), 1),
            "pad": d.pad_px, "objmap": objmap, "ciumap": ciumap,
            "pic": jpg(d.tpl, 1700, 85)}
    payload = json.dumps(data).replace("</", "<\\/")
    return (f'<div class="explore" id="explore"><div class="xmain">'
            f'<svg id="xsvg" viewBox="0 0 {d.W} {d.H}" role="img" aria-label="Fixations on the picture"></svg>'
            f'<div class="xbar"><button class="pp" id="xplay" aria-label="Play or pause">▶</button>'
            f'<input type="range" id="xt" min="0" max="1000" value="1000" aria-label="Time">'
            f'<span class="cl" id="xtime"></span></div><div class="xsub" id="xsub"></div></div>'
            f'<div class="xinfo" id="xinfo"><p class="muted">Click a dot, or any spot on the picture.</p></div>'
            f'<script type="application/json" id="xdata">{payload}</script></div>')


def build(d, out):
    st, sm, deck = Steps(d), d.summ, Deck()
    corr, fa, mn, f = d.corr, d.fa, d.mentions, (d.feats.iloc[0] if d.feats is not None and len(d.feats) else {})
    pid = d.res.name
    getf = lambda k: f.get(k, np.nan) if hasattr(f, "get") else np.nan          # noqa: E731
    frames = picture_frames(d, 12)
    mid = frames[len(frames) // 2]
    dur = d.t_of(len(d.rec["frame_ts"]) - 1)
    T = Deck.toggle
    print("  rendering slides ...")

    # overview
    flow = "".join(f"<div><b>{t}</b>{x}</div>" for t, x in [
        ("1 Find the picture", "in every video frame"), ("2 Undistort", "remove the lens curve"),
        ("3 Video → picture", "one conversion per frame"), ("4 Accuracy", "error at the dots"),
        ("5 Correction", "fit on C, test on V"), ("6 Phases", "what was on screen"),
        ("7 Objects", "fixation → AOI and CIUs"), ("8 Speech", "words ↔ gaze"),
        ("9 Graphs", "gaze vs speech")])
    deck.add("Overview", f"One recording, start to finish ({pid})",
             "Where on the Cookie Theft picture was this person looking, what did they say, and how do the "
             "two line up? Nine steps turn the raw glasses recording into those answers.",
             f'<div class="flow">{flow}</div>',
             ["Each step has a <b>Code</b> tab with the key lines", "The <b>Explore</b> slide near the end is interactive"],
             stats=[("Recording", f"{dur:.0f} s"), ("Picture found", f"{fmt(sm.get('detected_pct'), '{:.1f}')}%"),
                    ("Accuracy", f"{fmt(sm.get('accuracy_deg'))}°"), ("Picture fixations", f"{sm.get('picture_fixations', '–')}"),
                    ("Object words", f"{len(mn) if mn is not None else '–'}"),
                    ("Looked before naming", f"{fmt(getf('speech_looked_before_pct'), '{:.0f}')}%")])

    deck.add("Step 0", "What the glasses record",
             "The Neon glasses film what's in front of the person and say where they look <i>in that video</i>. "
             "At this point nothing is known about the picture.",
             Deck.image(st.s0(mid)[0], "scene frame with gaze"),
             ["<b>Scene video</b>: the front camera, ~30 frames/s", "<b>Gaze</b>: ~200 points/s (red circle)",
              "<b>Fixations</b>: Neon's grouping of gaze into steady looks", "<b>Audio</b>: what the person says"],
             [("Frames", f"{len(d.frames):,}"), ("Gaze samples", f"{len(d.rec['gaze']):,}")],
             "neon_pipeline.py · load_recording()")

    deck.add("Step 1", "Find the picture in every frame",
             "The head keeps moving, so the picture is somewhere else in each frame. Its thick black frame is "
             "easy to spot.",
             T([("Picture", Deck.clip([st.s1(i)[0] for i in frames], [f"{d.t_of(i):.0f} s" for i in frames])),
                ("Code", code_block("A candidate must have the picture's shape and a dark-inside / white-outside edge",
                                    "neon_pipeline.py · border_candidates()",
                                    ("neon_pipeline.py", "# outer-edge aspect", "out.append((q, float"),
                                    ("neon_pipeline.py", "def choose_border(", "boxes = boxes or []")))]),
             ["Look for dark four-cornered shapes (grey)", "Keep those shaped like the picture (orange)",
              "Pick the one that is dark inside and white outside (green)",
              "Short gaps (blur from quick head turns) are filled from neighbouring frames"],
             [("Frames found", f"{fmt(sm.get('detected_pct'), '{:.1f}')}%"),
              ("Filled in", f"{fmt(sm.get('interpolated_pct'), '{:.1f}')}%")],
             "neon_pipeline.py · border_candidates() · choose_border() · detect_corners()")

    deck.add("Step 2", "Straighten the wide-angle image",
             "The camera is wide-angle, so straight edges come out curved. Straightening first makes the "
             "picture's four corners describe it exactly.",
             T([("Picture", Deck.image(st.s2(mid)[0], "raw vs undistorted")),
                ("Code", code_block("New: an enlarged canvas so nothing at the edge is cut off, and exact point undistortion",
                                    "neon_pipeline.py · Undistorter · UNDIST_CRIT",
                                    ("neon_pipeline.py", "# Undistorting stretches", "self.size = "),
                                    ("neon_pipeline.py", "UNDIST_CRIT = ", "UNDIST_CRIT = ")))]),
             ["Left: the frame's edges bend (green) away from straight lines (red)",
              "Right: after undistortion they're straight", "The gaze point is straightened the same way"],
             [("Found in raw frames", "8%"), ("After straightening", f"{fmt(sm.get('detected_pct'), '{:.1f}')}%")],
             "neon_pipeline.py · Undistorter · undistort_points()")

    deck.add("Step 3", "From the video onto the picture",
             "From the four corners, each frame gets its own conversion onto the flat 850 × 612 picture, so "
             "head movement no longer matters.",
             T([("Picture", Deck.clip([st.s3(i)[0] for i in frames], [f"{d.t_of(i):.0f} s" for i in frames])),
                ("Code", code_block("One homography per video frame; every gaze sample uses the one of its own frame",
                                    "neon_pipeline.py · frame_homographies() · map_gaze()",
                                    ("neon_pipeline.py", "def frame_homographies(", "return Hs"),
                                    ("neon_pipeline.py", "for f in np.unique(fi):", "xy[m] = apply_h")))]),
             ["Right: the same frame, warped flat", "The gaze point (red) is carried across with it",
              "From here on, everything is in picture coordinates"],
             code="neon_pipeline.py · frame_homographies() · map_gaze()")

    rows = "".join(f"<li><b>{esc(k)}</b>: {v:.2f}° raw" + (f" → {corr.get('calibration_loo_deg', {}).get(k, np.nan):.2f}° corrected"
                   if corr.get("calibration_loo_deg") else "") + "</li>"
                   for k, v in (corr.get("calibration_raw_deg") or {}).items())
    val = [(f"Validation {v['when']}", f"{fmt(v['raw_median_deg'])}° → {fmt(v['corrected_median_deg'])}°")
           for v in corr.get("validation_runs", [])]
    honest = ("checked on the validation dots, which the correction never saw" if corr.get("decided_on") == "validation"
              else "checked by leaving each dot out in turn (no validation dots in this recording)")
    deck.add("Steps 4–5", "How accurate is the gaze, and fixing it",
             f"Red dots appear at known places. The gap between gaze and dot is the error. A correction "
             f"fitted on the calibration dots removes the systematic part, {honest}.",
             T([("Raw gaze", Deck.image(st.s4(0)[0], "raw gaze at dots")),
                ("Corrected", Deck.image(st.s5(0)[0], "corrected gaze at dots")),
                ("Code", code_block("New: the correction is only kept if it beats no correction on dots it never saw",
                                    "neon_pipeline.py · fit_gaze_correction()",
                                    ("neon_pipeline.py", "for i, (n, p, t) in enumerate(dots):", "M = _fit(kind, dots)"),
                                    ("neon_pipeline.py", "# apply?", 'rep["applied"] = True')))]),
             [f"Error per calibration dot:<ul>{rows}</ul>" if rows else "No dots found",
              "Applied only if it lowers the error; raw positions are kept"],
             [("Before", f"{fmt(corr.get('calibration_raw_median_deg'))}°"),
              ("After", f"{fmt(corr.get('accuracy_deg'))}°")] + val,
             "neon_pipeline.py · measure_accuracy() · fit_gaze_correction()")

    counts = d.fm.phase.value_counts().to_dict()
    deck.add("Step 6", "What was on screen, and when",
             "Every fixation is labelled by what the screen showed. Only fixations while the picture was up "
             "go into the analysis.",
             T([("Picture", Deck.image(st.s6(-1)[0], "timeline")),
                ("Code", code_block("The picture counts as 'on' when the frame contains drawn lines (smoothed over ~0.3 s)",
                                    "neon_pipeline.py · label_phases()",
                                    ("neon_pipeline.py", "sm = pd.Series(ink)", "pic_on = sm")))]),
             ["<b>Calibration / validation</b>: during the red dots",
              "<b>Picture</b>: recognised by the drawing inside the frame (curve below)",
              "<b>Blank</b>: frame shown, picture hidden"],
             [(k.capitalize(), f"{v}") for k, v in counts.items()] + [("Picture shown", f"{fmt(sm.get('picture_viewing_s'), '{:.0f}')} s")],
             "neon_pipeline.py · label_phases()")

    cnt = fa.aoi.value_counts()
    cnt = cnt[[c in d.masks for c in cnt.index]]
    bars = "".join(f"<span>{esc(n)}</span><i style='width:{100 * v / cnt.max():.0f}%;background:rgb{colour(n)[::-1]}'></i><em>{v}</em>"
                   for n, v in cnt.items())
    deck.add("Step 7", "Which object was looked at?",
             "Each fixation is matched to one of 15 objects. Where outlines overlap, the smaller object wins; "
             "a fixation just outside an outline still counts if it's within the gaze accuracy.",
             T([("On the picture", Deck.image(aoi_overview(d), "fixations by object")),
                ("Counts", f'<div class="bars">{bars}</div>'),
                ("Code", code_block("Smallest object wins; padding = accuracy; CIUs follow the object (also when padded)",
                                    "neon_pipeline.py · assign_aois()",
                                    ("neon_pipeline.py", "names = sorted(masks15", "names = sorted(masks15"),
                                    ("neon_pipeline.py", "hit = next(", "labels.append(near if d"),
                                    ("neon_pipeline.py", "got = {n for n", "got = {n for n")))]),
             [f"Padding = accuracy: {fmt(sm.get('aoi_padding_deg'))}° ({fmt(sm.get('aoi_padding_px'), '{:.0f}')} px)",
              "Each fixation also gets the 23 content units (CIUs) it belongs to, e.g. Boy → “Boy taking cookie”"],
             [("Most looked at", esc(cnt.index[0]) if len(cnt) else "–"), ("Objects seen", f"{len(cnt)} of 15")],
             "neon_pipeline.py · assign_aois()")

    if mn is not None and len(mn) and d.words is not None:
        by_t = {round(r.start_s, 2): (k, r) for k, r in enumerate(mn.itertuples())}
        words = []
        for w in d.words.itertuples():
            hit = by_t.get(round(w.start_s, 2))
            if hit:
                k, r = hit
                words.append(f'<mark class="{"y" if r.looked_in_window else "n"}" data-k="{k}" '
                             f'title="{esc(r.named_aoi)}">{esc(w.word)}</mark>')
            else:
                words.append(esc(w.word))
        imgs = "".join(f'<img src="{jpg(st.s8(k)[0], 1000, 75)}"{" hidden" if k else ""} alt="mention {k + 1}">'
                       for k in range(len(mn)))
        vis = (f'<div class="speech"><div><div class="legend"><span class="y">looked at it just before</span>'
               f'<span class="n">didn\'t</span></div><div class="transcript">{" ".join(words)}</div></div>'
               f'<div class="mimg">{imgs}</div></div>')
        deck.add("Step 8", "What was said, and where they were looking",
                 "Whisper writes down every word with its time. Click a highlighted word to see what the person "
                 "looked at in the second before saying it.",
                 T([("Transcript", vis),
                    ("Code", code_block("'cookie jar' names the jar; only words while the picture is up; span capped at 5 s",
                                        "align_speech.py · align()",
                                        ("align_speech.py", "nxt = toks", "named = \"\""),
                                        ("align_speech.py", "# instructions / chat", "named = \"\""),
                                        ("align_speech.py", "since = ", "since = "),
                                        ("align_speech.py", "\"eye_voice_span_ms\": round", "\"eye_voice_span_ms\": round")))]),
                 ["Object words are picked out (“boy”, “jar”, “water” …)",
                  "Green dots on the right: fixations on the named object",
                  "<b>Eye-voice span</b>: how long before the word they last looked at it"],
                 [("Object words", f"{len(mn)}"), ("Looked just before", f"{fmt(getf('speech_looked_before_pct'), '{:.0f}')}%"),
                  ("Eye-voice span", f"{fmt(getf('eye_voice_span_median_ms'), '{:.0f}')} ms")],
                 "align_speech.py · transcribe() · align()")

    opts = []
    for lab, fn in (("Gaze vs speech graph", "graphs.png"), ("Heatmap", "heatmap.png")):
        p = d.res / fn
        if p.exists():
            opts.append((lab, Deck.image(cv2.imread(str(p)), lab)))
    if opts:
        opts.append(("Code", code_block("The same graph measures for the looking order and the speaking order (Ng et al. 2021)",
                                        "features.py · graph_features()",
                                        ("features.py", "steps = np.hypot", 'out["quadrant_cross_ratio"]'))))
        deck.add("Step 9", "Looking order vs speaking order",
                 "The objects become points on the picture, linked in the order they were looked at (left) and "
                 "named (right), following Ng et al. (2021). The heatmap shows where the time went.",
                 T(opts),
                 ["Bigger circle = more often", "Thicker line = that pair followed each other more often",
                  "Green ring = first, red ring = last"],
                 [("Path (gaze)", f"{fmt(getf('gaze_total_path_px'), '{:,.0f}')} px"),
                  ("Path (speech)", f"{fmt(getf('speech_total_path_px'), '{:,.0f}')} px"),
                  ("Unique (gaze)", f"{fmt(getf('gaze_unique_nodes'), '{:.0f}')}"),
                  ("Unique (speech)", f"{fmt(getf('speech_unique_nodes'), '{:.0f}')}")],
                 "features.py · graph_features() · draw_graph() · heatmap()")

    deck.add("Explore", "Click around the data",
             "Replay the whole viewing, fixation by fixation, with what was being said at the time.",
             explore(d),
             ["<b>Play</b> or drag the slider to replay the scanpath",
              "<b>Click a dot</b>: time, duration, object, CIUs, and how far the correction moved it",
              "<b>Click anywhere</b> on the picture: which object and CIUs that spot belongs to",
              "Dot size = fixation duration, colour = object"])

    files = [("fixations_aoi.csv", "Every fixation: where on the picture, how long, which object and CIUs"),
             ("features.csv", "One row of numbers per participant for the statistics"),
             ("mentions.csv", "Every object word: looked at before? eye-voice span"),
             ("summary.json", "Quality: picture found, accuracy, slippage"),
             ("graphs.png · heatmap.png", "The figures"),
             ("words.csv", "The transcript (edit it to fix mistakes)")]
    tbl = "".join(f"<tr><td>{esc(a)}</td><td>{esc(b)}</td></tr>" for a, b in files)
    deck.add("Result", "What comes out",
             f"Everything lands in <code>results/{esc(pid)}/</code>. One double-click "
             f"(<code>Process participant.command</code>) produces all of it.",
             f'<table class="files">{tbl}</table>',
             ["Raw and corrected positions are both kept", "Each result records the code version that made it"])

    deck.write(out, f"Cookie Theft eye tracking · pipeline demo · {pid}")
    return out


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", required=True, help="Neon export folder (data/<PID>)")
    ap.add_argument("--results", required=True, help="processed results folder (results/<PID>)")
    ap.add_argument("--template", default="aoi_template")
    ap.add_argument("--out", help="output HTML (default results/<PID>/demo.html)")
    ap.add_argument("--no-open", action="store_true", help="don't open the browser")
    a = ap.parse_args()
    for f in ("summary.json", "corners.csv", "gaze_mapped.csv", "fixations_aoi.csv"):
        if not (Path(a.results) / f).exists():
            sys.exit(f"{a.results}/{f} missing - run neon_pipeline.py on this recording first.")
    print("Loading ...")
    data = Data(a.rec, a.results, a.template)
    out = Path(a.out or Path(a.results) / "demo.html")
    build(data, out)
    print(f"Done -> {out.resolve()}  ({out.stat().st_size / 1e6:.1f} MB)")
    if not a.no_open:
        webbrowser.open(out.resolve().as_uri())


if __name__ == "__main__":
    main()
