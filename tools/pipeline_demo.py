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


# ============================================================================ in-depth stage builder
class Book:
    """Stages -> sub-steps. Images are stored once and referenced by id."""

    def __init__(self):
        self.imgs, self.stages = {}, []

    def img(self, im, max_w=1250, q=74):
        k = f"i{len(self.imgs)}"
        self.imgs[k] = jpg(im, max_w, q)
        return k

    def stage(self, key, title, intro, frames=None, faq=None):
        st = {"key": key, "title": title, "intro": intro, "frames": frames, "subs": [], "faq": faq or []}
        self.stages.append(st)
        return st

    @staticmethod
    def sub(st, title, text, *, img=None, per_frame=None, variants=None, html_=None, stats=None,
            note_per_frame=None, code=None, tech=None):
        st["subs"].append({"title": title, "text": text, "img": img, "pf": per_frame, "var": variants,
                           "html": html_, "stats": stats or [], "npf": note_per_frame, "code": code, "tech": tech})

    TABS = {"start": "Overview", "find": "1 Find", "undistort": "2 Straighten", "map": "3 Map", "acc": "4 Accuracy",
            "corr": "5 Correct", "phases": "6 Timing", "aoi": "7 Objects", "speech": "8 Speech", "graphs": "9 Graphs",
            "explore": "Explore", "result": "Result"}

    def write(self, path, title):
        for st in self.stages:
            st["tab"] = self.TABS.get(st["key"], st["title"])
        data = json.dumps({"imgs": self.imgs, "stages": self.stages}).replace("</", "<\\/")
        Path(path).write_text(PAGE.replace("%%TITLE%%", esc(title)).replace("%%DATA%%", data), encoding="utf-8")


def code(caption, where, *parts):
    body = "\n    ...\n".join(snip(*pt) for pt in parts)
    return (f'<div class="codecap"><b>{esc(caption)}</b><span>{esc(where)}</span></div>'
            f'<pre class="codeblock">{highlight(body)}</pre>')


# ---------------------------------------------------------------- extra renderers
def quads_info(d, frame_idx):
    """Stage-1 internals for one frame: undistorted image, threshold, all quads with aspect and
    contrast, the chosen one."""
    img = d.und.frame(d.frames.get(frame_idx))
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    blk = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 51, 25)
    blk = cv2.morphologyEx(blk, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    allq = npl.border_candidates(gray, None)
    info = []
    for q, con in allq:
        wq = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        hq = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        a = wq / max(hq, 1)
        info.append({"q": q, "con": con, "asp": a, "shape_ok": 0.75 * d.aspect < a < 1.25 * d.aspect})
    cands = [(i["q"], i["con"]) for i in info if i["shape_ok"]]
    best, _ = npl.choose_border(cands, None, None, "border")
    return img, gray, blk, info, best


def label_quad(img, q, s, col):
    """Label above a quad, sized to the image so it stays readable after scaling down."""
    k = img.shape[1] / 1100
    x, y = q[:, 0].min(), q[:, 1].min()
    text(img, s, (int(x), int(max(40 * k, y - 16 * k))), 1.0 * k, col, max(3, int(2.5 * k)))


def stage1_images(book, d, fidx):
    per = {k: [] for k in "abcdef"}
    notes = {k: [] for k in "def"}
    for i in fidx:
        img, gray, blk, info, best = quads_info(d, i)
        raw = d.frames.get(i).copy()
        per["a"].append(book.img(raw))
        per["b"].append(book.img(img))
        th = cv2.cvtColor(blk, cv2.COLOR_GRAY2BGR)
        per["c"].append(book.img(th))
        v = img.copy()
        for k, it in enumerate(info):
            cv2.polylines(v, [it["q"].astype(np.int32)], True, (60, 60, 230), 6, cv2.LINE_AA)
            label_quad(v, it["q"], f"#{k + 1}", (60, 60, 230))
        per["d"].append(book.img(v))
        notes["d"].append(f"{len(info)} dark four-cornered shape(s) in this frame.")
        v = img.copy()
        lines = []
        for k, it in enumerate(info):
            col = (0, 165, 255) if it["shape_ok"] else (150, 150, 150)
            cv2.polylines(v, [it["q"].astype(np.int32)], True, col, 6, cv2.LINE_AA)
            label_quad(v, it["q"], f"#{k + 1}  {it['asp']:.2f} {'OK' if it['shape_ok'] else 'X'}", col)
            lines.append(f"#{k + 1}: width/height {it['asp']:.2f} → {'kept' if it['shape_ok'] else 'rejected'}")
        per["e"].append(book.img(v))
        notes["e"].append(f"Expected ≈ {d.aspect:.2f} (allowed {0.75 * d.aspect:.2f}–{1.25 * d.aspect:.2f}).<br>" + "<br>".join(lines))
        v = img.copy()
        lines = []
        for k, it in enumerate(info):
            if not it["shape_ok"]:
                continue
            q = it["q"]
            m = np.zeros(gray.shape, np.uint8)
            cv2.fillConvexPoly(m, q.astype(np.int32), 255)
            wq = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
            band = max(2, int(0.006 * wq))
            inner = cv2.subtract(m, cv2.erode(m, np.ones((2 * band + 1,) * 2, np.uint8))) > 0
            outer = cv2.subtract(cv2.dilate(m, np.ones((4 * band + 1,) * 2, np.uint8)), m) > 0
            v[inner] = (0.4 * v[inner] + 0.6 * np.array([40, 40, 220])).astype(np.uint8)
            v[outer] = (0.4 * v[outer] + 0.6 * np.array([230, 160, 40])).astype(np.uint8)
            ok = it["con"] >= npl.MIN_CONTRAST
            win = best is not None and np.allclose(q, best)
            if win:
                cv2.polylines(v, [q.astype(np.int32)], True, (0, 200, 0), 8, cv2.LINE_AA)
            label_quad(v, q, f"#{k + 1}  contrast {it['con']:.0f}{'  WINNER' if win else ''}", (0, 140, 0) if win else (40, 40, 40))
            lines.append(f"#{k + 1}: outside − inside = <b>{it['con']:.0f}</b> grey levels "
                         f"({'≥' if ok else '<'} {npl.MIN_CONTRAST}){' → <b>chosen</b>' if win else ''}")
        per["f"].append(book.img(v))
        notes["f"].append("<br>".join(lines) if lines else "No candidate with the right shape → frame marked missing.")
    return per, notes


def status_strip(d):
    st = d.corners.status.to_numpy()
    W, H = 1600, 170
    img = np.full((H, W, 3), 255, np.uint8)
    col = {"detected": (60, 160, 60), "interpolated": (0, 170, 240), "missing": (60, 60, 220)}
    n = len(st)
    for k, s in enumerate(st):
        x0, x1 = int(40 + k / n * (W - 80)), int(40 + (k + 1) / n * (W - 80)) + 1
        cv2.rectangle(img, (x0, 60), (x1, 120), col.get(s, (0, 0, 0)), -1)
    for k, (s, c) in enumerate(col.items()):
        cv2.rectangle(img, (40 + k * 300, 18), (64 + k * 300, 42), c, -1)
        text(img, f"{s} {np.mean(st == s) * 100:.1f}%", (72 + k * 300, 40), 0.7)
    text(img, "start", (40, 150), 0.6)
    text(img, "end of recording", (W - 230, 150), 0.6)
    return img


def distortion_grid(d, i):
    f = d.frames.get(i).copy()
    u = d.und
    W, H = u.size
    for x in np.linspace(0, W, 15):
        pts = u.distort_points(np.c_[np.full(80, x), np.linspace(0, H, 80)]).astype(np.int32)
        cv2.polylines(f, [pts], False, (0, 220, 255), 2, cv2.LINE_AA)
    for y in np.linspace(0, H, 11):
        pts = u.distort_points(np.c_[np.linspace(0, W, 80), np.full(80, y)]).astype(np.int32)
        cv2.polylines(f, [pts], False, (0, 220, 255), 2, cv2.LINE_AA)
    header(f, "a straight grid, as the wide-angle camera sees it")
    return f


def iteration_error_map(d, i):
    """Error of OpenCV's default point undistortion (5 iterations) vs 100 iterations, and the
    region where this recording's gaze actually landed."""
    K, D = d.rec["K"], d.rec["D"]
    h, w = d.frames.get(i).shape[:2]
    xs, ys = np.meshgrid(np.arange(0, w, 8), np.arange(0, h, 8))
    p = np.c_[xs.ravel(), ys.ravel()].astype(np.float64).reshape(-1, 1, 2)
    a = cv2.undistortPoints(p, K, D, P=K).reshape(-1, 2)
    b = cv2.undistortPoints(p, K, D, R=None, P=K, criteria=npl.UNDIST_CRIT).reshape(-1, 2)
    e = np.hypot(*(a - b).T).reshape(xs.shape)
    r = np.hypot(xs - K[0, 2], ys - K[1, 2])
    g = d.rec["gaze"]
    R = float(np.nanpercentile(np.hypot(g.x - K[0, 2], g.y - K[1, 2]), 99.5))
    c = d.C.reshape(-1, 2) if d.C is not None else np.zeros((0, 2))
    c = c[np.isfinite(c[:, 0])]
    Rc = float(np.percentile(np.hypot(c[:, 0] - K[0, 2], c[:, 1] - K[1, 2]), 99.5)) if len(c) else R
    inside = r <= R
    v = np.clip(e / 1.0, 0, 1)
    cm = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_INFERNO)
    cm = cv2.resize(cm, (w, h), interpolation=cv2.INTER_NEAREST)
    f = cv2.addWeighted(d.frames.get(i), 0.4, cm, 0.6, 0)
    cv2.circle(f, (int(K[0, 2]), int(K[1, 2])), int(R), (255, 255, 255), 4, cv2.LINE_AA)
    cv2.circle(f, (int(K[0, 2]), int(K[1, 2])), int(Rc), (0, 220, 0), 4, cv2.LINE_AA)
    header(f, "default (5 iterations) error: black 0 px -> yellow 1 px+")
    header(f, "white = where gaze landed,  green = where the picture's corners were", line=1)
    return f, float(e[inside].max()), float(e[r <= Rc].max()), R

def template_corners(d):
    b = -d.outer[0, 0]
    s = 1.6
    W, H = int((d.W + 2 * b) * s), int((d.H + 2 * b) * s)
    img = np.full((H + 120, W + 120, 3), 255, np.uint8)
    off = 60
    pic = cv2.resize(d.tpl, (int(d.W * s), int(d.H * s)))
    cv2.rectangle(img, (off, off), (off + W, off + H), (0, 0, 0), -1)
    img[off + int(b * s):off + int(b * s) + pic.shape[0], off + int(b * s):off + int(b * s) + pic.shape[1]] = pic
    for name, (x, y) in zip(["TL", "TR", "BR", "BL"], d.outer):
        p = (int(off + (x + b) * s), int(off + (y + b) * s))
        cv2.circle(img, p, 12, (0, 0, 220), -1, cv2.LINE_AA)
        text(img, f"{name} ({x:.0f}, {y:.0f})", (min(p[0] + 10, img.shape[1] - 230), max(30, min(p[1] - 14, img.shape[0] - 10))), 0.8, (0, 0, 200))
    return img


def corners_frame(d, i):
    f = d.frames.get(i).copy()
    if d.C is not None and not np.isnan(d.C[i, 0, 0]):
        for name, (x, y) in zip(["TL", "TR", "BR", "BL"], d.C[i]):
            cv2.circle(f, (int(x), int(y)), 14, (0, 0, 220), -1, cv2.LINE_AA)
            text(f, f"{name} ({x:.0f}, {y:.0f})", (int(x) + 16, int(y) - 14), 1.0, (0, 0, 200))
    return f


def homography_text(d, i):
    if d.C is None or np.isnan(d.C[i, 0, 0]):
        return "No picture in this frame."
    q = npl.undistort_points(d.C[i], d.rec["K"], d.rec["D"]).astype(np.float32)
    Hm = cv2.getPerspectiveTransform(q, d.outer)
    rows = "".join("<tr>" + "".join(f"<td>{v:+.4g}</td>" for v in r) + "</tr>" for r in Hm)
    g = d.gaze_at_frame(i)
    gp = (f"Gaze in this frame: video ({g.x:.0f}, {g.y:.0f}) → picture ({g.x_img_raw:.0f}, {g.y_img_raw:.0f})"
          if g is not None and pd.notna(g.get("x_img_raw", np.nan)) else "")
    return f'Homography for frame {i}:<table class="mat">{rows}</table>{gp}'


def dot_frames(d):
    """One video frame per calibration/validation dot, with the detected dot and gaze."""
    out = []
    if d.acc is None:
        return out
    for r in d.acc.itertuples():
        t = (r.t_start_ns + r.t_end_ns) // 2
        i = int(np.clip(np.searchsorted(d.rec["frame_ts"], t), 0, len(d.frames) - 1))
        f = d.frames.get(i).copy()
        dot = npl.find_red_dot(f)
        g = d.gaze_at_frame(i)
        if dot:
            cv2.drawMarker(f, (int(dot[0]), int(dot[1])), (255, 120, 0), cv2.MARKER_CROSS, 60, 5)
        if g is not None:
            cv2.circle(f, (int(g.x), int(g.y)), 26, (0, 200, 255), 5, cv2.LINE_AA)
            if dot:
                cv2.line(f, (int(dot[0]), int(dot[1])), (int(g.x), int(g.y)), (90, 90, 90), 2, cv2.LINE_AA)
        header(f, f"{r.target}: dot found (blue +), gaze (yellow), error {r.error_deg:.2f} deg")
        out.append((r.target, f))
    return out


def correction_arrows(d):
    s = 2
    img = cv2.resize(faded(d.tpl, 0.35), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    for r in d.acc[d.acc.kind == "calibration"].itertuples() if "kind" in d.acc else d.acc.itertuples():
        m = (d.gm.t_ns >= r.t_start_ns + 0.3e9) & (d.gm.t_ns <= r.t_end_ns)
        raw = d.gm.loc[m, ["x_img_raw", "y_img_raw"]].dropna().to_numpy()
        if not len(raw):
            continue
        tx, ty = npl.TARGETS[r.target]
        T = (int(tx * d.W * s), int(ty * d.H * s))
        md = np.median(raw, 0) * s
        cv2.drawMarker(img, T, (0, 150, 0), cv2.MARKER_CROSS, 44, 5)
        cv2.circle(img, (int(md[0]), int(md[1])), 10, (60, 60, 230), -1, cv2.LINE_AA)
        cv2.arrowedLine(img, (int(md[0]), int(md[1])), T, (20, 20, 20), 3, cv2.LINE_AA, tipLength=0.3)
    header(img, "where the gaze landed (red) vs where the dot was (green +)")
    return img


def loo_images(d):
    """Leave-one-out: for each calibration dot, the correction fitted on the OTHER dots."""
    cal = d.acc[d.acc.kind == "calibration"] if "kind" in d.acc else d.acc
    dots = npl._dot_samples(d.gm.assign(x_img=d.gm.x_img_raw, y_img=d.gm.y_img_raw), cal, (d.W, d.H))
    out = []
    if len(dots) < 4:
        return out
    s = 2
    for i, (name, p, t) in enumerate(dots):
        M = npl._fit("affine", dots[:i] + dots[i + 1:])
        img = cv2.resize(faded(d.tpl, 0.35), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
        for j, (_, pj, tj) in enumerate(dots):
            cv2.drawMarker(img, tuple((tj * s).astype(int)), (0, 150, 0) if j != i else (180, 0, 180),
                           cv2.MARKER_CROSS, 44 if j == i else 26, 5 if j == i else 3)
        c = npl.apply_correction(p, M)
        for q in p[::3]:
            cv2.circle(img, tuple((q * s).astype(int)), 3, (120, 120, 255), -1)
        for q in c[::3]:
            cv2.circle(img, tuple((q * s).astype(int)), 3, (200, 120, 30), -1)
        e0 = np.median(np.hypot(*(p - t).T)) / d.ppd
        e1 = np.median(np.hypot(*(c - t).T)) / d.ppd
        header(img, f"held out: {name}   raw {e0:.2f} deg  ->  corrected {e1:.2f} deg (fit on the other {len(dots) - 1})")
        out.append((name, img, e0, e1))
    return out


def affine_text(M, ppd):
    if M is None:
        return "No correction fitted."
    A = np.array(M)[:2].T                                  # 2x2 linear part
    tvec = np.array(M)[2]
    sx, sy = np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1])
    rot = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
    return (f"Shift: {tvec[0]:+.0f} px, {tvec[1]:+.0f} px (at the picture's top-left corner)<br>"
            f"Scale: horizontal ×{sx:.3f}, vertical ×{sy:.3f}<br>Rotation: {rot:+.2f}°<br>"
            "A vertical scale above 1 stretches the gaze apart vertically – that is what fixes an error "
            "that grows towards the bottom.")


def label_change_image(d):
    s = 2
    img = cv2.resize(faded(d.tpl, 0.4), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    fa = d.fa.dropna(subset=["x_img", "x_img_raw"])
    raw = npl.assign_aois(fa.assign(x_img=fa.x_img_raw, y_img=fa.y_img_raw), d.masks, d.pad_px)
    changed = raw.aoi.to_numpy() != fa.aoi.to_numpy()
    for (r, ch) in zip(fa.itertuples(), changed):
        a, b = (int(r.x_img_raw * s), int(r.y_img_raw * s)), (int(r.x_img * s), int(r.y_img * s))
        cv2.arrowedLine(img, a, b, (60, 60, 230) if ch else (170, 170, 170), 2 if ch else 1, cv2.LINE_AA, tipLength=0.3)
    header(img, f"raw -> corrected position of every picture fixation (red = object label changed: {changed.sum()})")
    pairs = pd.Series([f"{x} → {y}" for x, y, c in zip(raw.aoi, fa.aoi, changed) if c]).value_counts().head(6)
    return img, int(changed.sum()), len(fa), pairs


def ink_chart(d):
    Wd, Hd = 1700, 520
    img = np.full((Hd, Wd, 3), 255, np.uint8)
    ink = d.corners.picture_ink.to_numpy()
    sm = pd.Series(ink).ffill().bfill().rolling(9, center=True, min_periods=1).median().to_numpy()
    n = len(ink)
    top = max(np.nanmax(ink), 0.03)
    X = lambda k: int(60 + k / n * (Wd - 120))                                  # noqa: E731
    Y = lambda v: int(440 - min(v / top, 1) * 360)                              # noqa: E731
    pts = [(X(k), Y(v)) for k, v in enumerate(ink) if np.isfinite(v)]
    for p in pts[::2]:
        cv2.circle(img, p, 1, (170, 170, 170), -1)
    cv2.polylines(img, [np.array([(X(k), Y(v)) for k, v in enumerate(sm)], np.int32)], False, (200, 120, 30), 2, cv2.LINE_AA)
    cv2.line(img, (60, Y(0.02)), (Wd - 60, Y(0.02)), (60, 60, 230), 2)
    text(img, "threshold 0.02: above = picture on screen", (70, Y(0.02) - 10), 0.7, (60, 60, 230))
    text(img, "grey = dark-pixel fraction inside the frame, per video frame;  blue = smoothed (0.3 s)", (60, 40), 0.75)
    for sec in range(0, int(d.t_of(n - 1)) + 1, 20):
        x = X(np.searchsorted(d.rec["frame_ts"], d.rec["frame_ts"][0] + sec * 1e9))
        cv2.line(img, (x, 442), (x, 455), (0, 0, 0), 2)
        text(img, f"{sec}s", (x - 14, 480), 0.55)
    return img


def overlap_image(d):
    stack = np.zeros((d.H, d.W), np.int32)
    for m in d.masks.values():
        stack += m
    img = faded(d.tpl, 0.4)
    for n, m in d.masks.items():
        mask_outline(img, m, colour(n), 2)
    ov = stack > 1
    img[ov] = (0.4 * img[ov] + 0.6 * np.array([60, 60, 220])).astype(np.uint8)
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    header(img, f"red = where two or more objects overlap ({ov.mean() * 100:.1f}% of the picture)")
    return img


def winner_map(d):
    objs = sorted(d.masks, key=lambda n: d.masks[n].sum())
    img = faded(d.tpl, 0.5).astype(np.float32)
    for n in reversed(objs):                                  # smallest painted last = wins
        m = d.masks[n]
        img[m] = 0.45 * img[m] + 0.55 * np.array(colour(n), np.float32)
    img = cv2.resize(img.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    header(img, "each pixel coloured by the object a fixation there gets (smallest wins)")
    return img


def padding_map(d):
    anym = np.zeros((d.H, d.W), bool)
    for m in d.masks.values():
        anym |= m
    dist = cv2.distanceTransform((~anym).astype(np.uint8), cv2.DIST_L2, 5)
    zone = (~anym) & (dist <= d.pad_px)
    img = faded(d.tpl, 0.45)
    img[zone] = (0.35 * img[zone] + 0.65 * np.array([0, 190, 255])).astype(np.uint8)
    bg = (~anym) & ~zone
    img[bg] = (0.6 * img[bg] + 0.4 * np.array([150, 150, 150])).astype(np.uint8)
    img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
    header(img, f"orange = padding zone ({d.pad_px:.0f} px): counts for the nearest object;  grey = background")
    return img, float(zone.mean())


def ciu_variant_images(d):
    p = Path(d.tpl_dir).parent / "ciu23_masks"
    comp = json.loads((p / "composite_definitions.json").read_text()) if (p / "composite_definitions.json").exists() else {}
    m23 = npl.load_masks(p) if p.exists() else {}
    out = []
    for n, parts in comp.items():
        if n not in m23 or "+" not in parts:
            continue
        img = faded(d.tpl, 0.45)
        m = m23[n]
        img[m] = (0.45 * img[m] + 0.55 * np.array([200, 120, 30])).astype(np.uint8)
        mask_outline(img, m, (160, 80, 0), 3)
        img = cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)
        header(img, f"{n} = {parts.replace('+', ' + ')}")
        out.append((n, img))
    return out


def evs_hist(d):
    mn = d.mentions
    v = mn.eye_voice_span_ms.dropna().to_numpy() if mn is not None else np.array([])
    Wd, Hd = 1500, 560
    img = np.full((Hd, Wd, 3), 255, np.uint8)
    if not len(v):
        return img
    bins = np.arange(0, 5001, 250)
    h, _ = np.histogram(v, bins)
    for k, c in enumerate(h):
        x0 = 80 + k * (Wd - 160) // len(h)
        x1 = 80 + (k + 1) * (Wd - 160) // len(h) - 4
        cv2.rectangle(img, (x0, 460 - int(c / max(h.max(), 1) * 360)), (x1, 460), (200, 120, 30), -1)
        if c:
            text(img, str(c), (x0 + 8, 452 - int(c / max(h.max(), 1) * 360)), 0.6)
    for ms in range(0, 5001, 1000):
        x = 80 + int(ms / 5000 * (Wd - 160))
        text(img, f"{ms // 1000} s", (x - 12, 500), 0.7)
    med = np.median(v)
    x = 80 + int(med / 5000 * (Wd - 160))
    cv2.line(img, (x, 80), (x, 462), (60, 60, 230), 3)
    text(img, f"median {med:.0f} ms", (x + 8, 100), 0.8, (60, 60, 230))
    text(img, "eye-voice span: last look at the object -> naming it", (80, 50), 0.85)
    return img


def chips(seq, limit=60):
    out = "".join(f'<span class="chip" style="--c:rgb{colour(n)[::-1]}">{esc(n)}</span>' for n in seq[:limit])
    return out + (f'<span class="more">… +{len(seq) - limit}</span>' if len(seq) > limit else "")


def transcript_html(d, st):
    """Words coloured by role: mentions (clickable), compound modifiers, words outside the picture."""
    mn, w = d.mentions, d.words
    if mn is None or w is None:
        return "<p>No transcript.</p>", ""
    import align_speech as asp
    by_t = {round(r.start_s, 2): (k, r) for k, r in enumerate(mn.itertuples())}
    toks = [asp.norm(x) for x in w.word]
    lookup = {x: a for a, ws in asp.KEYWORDS.items() for x in ws}
    p_on, p_off = d.summ.get("picture_on_ns"), d.summ.get("picture_off_ns")
    t0 = d.rec["frame_ts"][0]
    parts = []
    for k, r in enumerate(w.itertuples()):
        hit = by_t.get(round(r.start_s, 2))
        on = t0 + r.start_s * 1e9
        if hit:
            j, m = hit
            parts.append(f'<mark class="{"y" if m.looked_in_window else "n"}" data-k="{j}" title="{esc(m.named_aoi)}">{esc(r.word)}</mark>')
        elif toks[k] in lookup and k + 1 < len(toks) and (toks[k], toks[k + 1]) in asp.COMPOUNDS:
            parts.append(f'<span class="cmp" title="modifier in a compound: not counted">{esc(r.word)}</span>')
        elif toks[k] in lookup and p_on and not (p_on <= on <= p_off):
            parts.append(f'<span class="out" title="outside the picture phase: not counted">{esc(r.word)}</span>')
        elif p_on and not (p_on <= on <= p_off):
            parts.append(f'<span class="dim">{esc(r.word)}</span>')
        else:
            parts.append(esc(r.word))
    imgs = "".join(f'<img src="{jpg(st.s8(j)[0], 900, 72)}"{" hidden" if j else ""} alt="mention {j + 1}">'
                   for j in range(len(mn)))
    return " ".join(parts), imgs


GLOSSARY = {
    "gaze": "Where the eyes point. Neon reports it as a point in the scene video, ~200 times a second.",
    "fixation": "A moment (typically 0.1–0.5 s) when the eyes rest on one spot. Most analyses count fixations.",
    "scene camera": "The small front camera on the glasses that films what the person sees.",
    "homography": "A 3×3 matrix that maps points from one flat view to another – here from the video onto the picture.",
    "degree of visual angle": "Size as seen by the eye. 1° is roughly a thumbnail at arm's length.",
    "AOI": "Area of interest: a hand-drawn outline of one object in the picture (15 of them).",
    "CIU": "Content information unit: a piece of picture content (23), e.g. 'Boy' or 'Boy taking the cookie'.",
    "calibration dots": "5 red dots shown with key C; used to fit the gaze correction.",
    "validation dots": "5 red dots at other places (key V); used only to measure accuracy after the correction.",
    "padding": "A margin around each outline the size of the tracking accuracy, so near-misses still count.",
    "eye-voice span": "How long before naming an object the person last started looking at it.",
}


def G(term, shown=None):
    """A glossary term: dotted underline with the definition on hover."""
    return f'<abbr title="{esc(GLOSSARY[term])}">{esc(shown or term)}</abbr>'


def build(d, out):
    st, sm, B = Steps(d), d.summ, Book()
    corr, fa, mn = d.corr, d.fa, d.mentions
    f = d.feats.iloc[0] if d.feats is not None and len(d.feats) else {}
    getf = lambda k: f.get(k, np.nan) if hasattr(f, "get") else np.nan          # noqa: E731
    pid = d.res.name
    fidx = picture_frames(d, 8)
    flabels = [f"{d.t_of(i):.0f} s" for i in fidx]
    thumbs = [B.img(cv2.resize(d.frames.get(i), (240, 180)), 240, 70) for i in fidx]
    mid = fidx[len(fidx) // 2]
    acc_deg = fmt(sm.get("accuracy_deg"))
    print("  stage 0-1 ...")

    # ================================================================ overview
    S = B.stage("start", "Overview", "What this pipeline does, in one sentence: it works out <b>what someone looked "
                f"at</b> on the Cookie Theft picture and <b>lines it up with what they said</b>. Recording: {pid}.",
                faq=[("Why mobile eye tracking instead of a screen-based tracker?",
                      "People can move their head and talk naturally, like in a clinic. The price is that the picture "
                      "has to be found in the head-mounted video first (stage 1)."),
                     ("How long does processing take?", "A few minutes per participant on a laptop, from one double-click."),
                     ("Is anything uploaded?", "No. Everything runs on this Mac. Recordings and results never go to GitHub.")])
    flow = "".join(f'<div class="fl"><b>{t}</b><span>{x}</span></div>' for t, x in [
        ("1 Find the picture", "in the glasses' video"), ("2 Straighten", "the wide-angle image"),
        ("3 Map onto the picture", "video point → picture point"), ("4 Measure accuracy", "with red dots"),
        ("5 Correct", "the tracker's systematic error"), ("6 When was it on screen", "keep only picture time"),
        ("7 Which object", "fixation → object"), ("8 Speech", "words lined up with gaze"),
        ("9 Graphs", "looking order vs talking order")])
    B.sub(S, "The nine stages", "Each stage is split into small steps. Press <b>Next</b> to walk through them. "
          "Every step has a plain explanation; open <b>How it works exactly</b> for the technical version.",
          html_=f'<div class="flow">{flow}</div>',
          stats=[("Recording", f"{d.t_of(len(d.rec['frame_ts']) - 1):.0f} s"),
                 ("Picture found", f"{fmt(sm.get('detected_pct'), '{:.1f}')}% of frames"),
                 ("Accuracy", f"{acc_deg}°"), ("Fixations on the picture", f"{sm.get('picture_fixations', '–')}"),
                 ("Objects named", f"{len(mn) if mn is not None else '–'}"),
                 ("…looked at just before", f"{fmt(getf('speech_looked_before_pct'), '{:.0f}')}%")])
    gl = "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td></tr>" for k, v in GLOSSARY.items())
    B.sub(S, "Words used here", "Underlined words in the explanations show their meaning when you point at them. "
          "Here they all are.", html_=f'<table class="files gloss">{gl}</table>')
    B.sub(S, "What the glasses record",
          f"The glasses' {G('scene camera')} films what the person sees, and the tracker says where they look "
          f"<i>in that video</i> (red circle). At this point nothing is known about the picture.",
          tech="Neon export: scene video (~30 fps, 1600 × 1200), gaze.csv (~200 Hz, scene-camera pixels), "
               "fixations.csv (Neon's own fixation detection), world_timestamps.csv (one timestamp per frame, ns), "
               "scene_camera.json (camera matrix + 8 distortion coefficients, factory calibration per device). "
               "Columns are matched by name, so slightly different export versions still load.",
          per_frame=[B.img(st.s0(i)[0]) for i in fidx],
          stats=[("Video frames", f"{len(d.frames):,}"), ("Gaze points", f"{len(d.rec['gaze']):,}"),
                 ("Fixations", f"{len(d.rec['fix']):,}")],
          code=code("Columns found by name", "neon_pipeline.py · load_recording()", ("neon_pipeline.py", "def _col(", "raise KeyError")))
    S["frames"] = {"labels": flabels, "thumbs": thumbs}

    # ================================================================ 1 find
    per, notes = stage1_images(B, d, fidx)
    S = B.stage("find", "1 Find the picture",
                "The person moves their head, so the picture appears somewhere different in every video frame. "
                "The thick black frame around it makes it easy to find. Pick a frame below and follow along.",
                {"labels": flabels, "thumbs": thumbs},
                faq=[("Why a black frame and not printed markers (QR-style codes)?",
                      "The frame is part of the stimulus, so nothing extra has to be stuck on the screen, and its four "
                      "corners are exactly what stage 3 needs."),
                     ("What if the picture isn't found in a frame?",
                      "Short gaps (up to 6 frames, ~0.2 s, usually blur from a quick head turn) are filled from the "
                      "frames around them. Longer gaps stay empty, and gaze from those moments is left out."),
                     ("Does it work when the head turns?",
                      "Yes – the frame is searched for in every frame. A sideways view of up to ~30° still passes the "
                      "shape check."),
                     ("Would AI object detection (YOLO) help?",
                      "It's built in as an option. On this recording it couldn't help: where detection failed, there was "
                      "no frame-shaped outline at all (blur, camera start-up).")])
    B.sub(S, "The raw video frame", "This is exactly what the camera recorded.",
          tech="Note the curved edges towards the sides: that's lens distortion (stage 2).", per_frame=per["a"])
    B.sub(S, "Straighten it", "First the image is straightened, so the frame's straight edges look straight.",
          tech="Undistorted with the scene camera's intrinsics onto an enlarged canvas (same focal length, so no "
               "resolution is lost in the centre; the periphery that undistortion pushes outwards isn't cropped).",
          per_frame=per["b"],
          code=code("Enlarged canvas", "neon_pipeline.py · Undistorter", ("neon_pipeline.py", "# Undistorting stretches", "self.size = ")))
    B.sub(S, "Mark the dark parts", "Everything clearly darker than its surroundings is marked white. The black "
          "frame becomes a clean white ring.",
          tech="Gaussian blur (5 px) → adaptive mean threshold (51 px block, offset 25) → morphological closing (3 px). "
               "Adaptive, so it copes with uneven lighting and screen glare.",
          per_frame=per["c"],
          code=code("Adaptive threshold", "neon_pipeline.py · border_candidates()",
                    ("neon_pipeline.py", "blk = cv2.adaptiveThreshold", "cnts, _ = cv2.findContours")))
    B.sub(S, "Find four-cornered shapes", "The outlines of the white areas are traced; the ones with four corners "
          "are candidates.",
          tech="Contours are simplified (Douglas–Peucker, 2% of perimeter); kept if exactly 4 vertices, convex, and "
               "0.5–70% of the image area. Corners are ordered top-left, top-right, bottom-right, bottom-left.",
          per_frame=per["d"], note_per_frame=notes["d"],
          code=code("Convex quadrilaterals", "neon_pipeline.py · border_candidates()",
                    ("neon_pipeline.py", "for c in cnts:", "q = order_corners(q)")))
    B.sub(S, "Is it the right shape?", "The picture is wider than tall in a known ratio. Shapes that are too wide or "
          "too narrow – like the monitor's edge – are thrown out.",
          tech="Width/height of the outer edge must be within ±25% of the expected ratio (picture + border). ±25% "
               "allows viewing the screen up to ~30° from the side. A 16:9 monitor bezel is ~30% off and fails.",
          per_frame=per["e"], note_per_frame=notes["e"],
          code=code("Aspect check", "neon_pipeline.py · border_candidates()", ("neon_pipeline.py", "# outer-edge aspect", "continue")))
    B.sub(S, "Dark inside, white outside?", "The real frame is black on the inside of its edge and white on the "
          "outside (the margin). The shape with the strongest difference wins.",
          tech=f"Score = mean grey level in a thin band just outside the edge (blue) minus just inside (red); band width "
               f"0.6% of the shape's width. Must be ≥ {npl.MIN_CONTRAST} grey levels. A small penalty for jumping far from the "
               "previous frame's corners keeps the choice stable. Corners are then refined to sub-pixel accuracy.",
          per_frame=per["f"], note_per_frame=notes["f"],
          code=code("Score and choose", "neon_pipeline.py",
                    ("neon_pipeline.py", "band = max(2, int(0.006 * wq))", "out.append((q, float"),
                    ("neon_pipeline.py", "if mode == \"border\":", "return (q, \"border\")")))
    B.sub(S, "The whole recording", "This is repeated for every frame of the recording.",
          tech="Gaps ≤ 6 frames are linearly interpolated between the corners on either side; longer gaps stay missing.",
          img=B.img(status_strip(d)),
          stats=[("Found", f"{fmt(sm.get('detected_pct'), '{:.1f}')}%"), ("Filled in", f"{fmt(sm.get('interpolated_pct'), '{:.1f}')}%"),
                 ("Missing", f"{fmt(sm.get('missing_pct'), '{:.1f}')}%")],
          code=code("Fill short gaps", "neon_pipeline.py · detect_corners()",
                    ("neon_pipeline.py", "# interpolate short gaps", "status[j] = \"interpolated\"")))

    print("  stage 2-3 ...")
    # ================================================================ 2 undistort
    errmap, emax, ecorn, Rg = iteration_error_map(d, mid)
    S = B.stage("undistort", "2 Straighten the image", "The camera has a wide-angle lens, which bends straight lines. "
                "Undoing that was the key to making real recordings work.",
                faq=[("Why not just use the raw image?",
                      "Then the picture's edges are curved, four corners don't describe it, and the search fails: on the "
                      "first real recording the picture was found in only 8% of raw frames."),
                     ("Does straightening change the gaze data?",
                      "It changes the coordinates, not the information: every gaze point is moved exactly as the image is, "
                      "so it still points at the same thing."),
                     ("Where does the lens information come from?",
                      "Each Neon is calibrated at the factory; the numbers come with every recording (scene_camera.json).")])
    B.sub(S, "The lens bends straight lines", "This straight grid, as the camera sees it: the further from the "
          "centre, the more the lines bow.",
          tech="Grid drawn in undistorted coordinates and mapped into the raw image with the camera model "
               "(cv2.projectPoints with the 8 radial/tangential coefficients).",
          img=B.img(distortion_grid(d, mid)))
    B.sub(S, "Before and after", "Left: the picture's edge curves away from a straight line. Right: straightened.",
          tech="Raw frame vs undistorted frame; the gaze point (magenta) is undistorted with the same model.",
          img=B.img(st.s2(mid)[0]),
          stats=[("Found, raw frames", "8%"), ("Found, straightened", f"{fmt(sm.get('detected_pct'), '{:.1f}')}%")])
    B.sub(S, "Getting the points exactly right", "Points are straightened by repeated small corrections. The "
          "standard setting stops too early near the edges, so the pipeline keeps going until it's exact.",
          tech=f"OpenCV's undistortPoints iterates 5 times by default. Map: its error vs. 100 iterations. In this "
               f"recording the gaze stayed central (white circle, ≤ {emax:.3f} px error), but the picture's corners lie "
               f"further out (green circle, up to {ecorn:.2f} px). Those corners define stage 3's mapping, so the fix matters there.",
          img=B.img(errmap),
          stats=[("Gaze region", f"≤ {emax:.3f} px"), ("Corner region", f"≤ {ecorn:.2f} px"), ("Pipeline", "< 0.001 px")],
          code=code("100 iterations", "neon_pipeline.py",
                    ("neon_pipeline.py", "UNDIST_CRIT = ", "UNDIST_CRIT = "),
                    ("neon_pipeline.py", "def undistort_points(", "return cv2.undistortPoints")))

    # ================================================================ 3 map
    S = B.stage("map", "3 Map onto the picture", "Once the picture's four corners are known in a frame, any point in "
                "that frame can be placed on the picture.", {"labels": flabels, "thumbs": thumbs},
                faq=[("Why are four corners enough?",
                      "A flat surface seen from any angle can be 'unwarped' from four known points. A monitor is flat, "
                      "so this is exact (apart from detection noise)."),
                     ("Why one mapping per frame?",
                      "The head moves all the time, so the picture's position changes from frame to frame. Each gaze "
                      "point uses the mapping of the video frame closest in time."),
                     ("What units are the results in?",
                      "Pixels of the 850 × 612 picture – the same for every participant, whatever screen or distance.")])
    B.sub(S, "Four corners in the video", "Where the frame's corners are in this video frame.",
          tech="From stage 1, converted back to raw (distorted) camera pixels for storage (corners.csv).",
          per_frame=[B.img(corners_frame(d, i)) for i in fidx])
    B.sub(S, "Where they belong on the picture", "The same four corners on the standard picture.",
          tech=f"The frame's outer edge lies {-d.outer[0, 0]:.0f} px outside the 850 × 612 picture. Its width relative to "
               f"the picture ({d.ratio:.4f}) comes from the presenter log, or – as here – is measured from the video.",
          img=B.img(template_corners(d)))
    B.sub(S, "Unwarp", f"From these four pairs, a {G('homography', 'mapping')} is calculated that lays the video "
          "frame flat onto the picture. The gaze point (red) moves with it.",
          tech="Perspective transform from the 4 undistorted corners to the 4 template corners (exact solution for 4 "
               "point pairs). Gaze samples are undistorted and mapped with the homography of their nearest frame.",
          per_frame=[B.img(st.s3(i)[0]) for i in fidx], note_per_frame=[homography_text(d, i) for i in fidx],
          code=code("A homography per frame", "neon_pipeline.py",
                    ("neon_pipeline.py", "def frame_homographies(", "return Hs"),
                    ("neon_pipeline.py", "for f in np.unique(fi):", "xy[m] = apply_h")))

    print("  stage 4-5 ...")
    # ================================================================ 4 accuracy
    S = B.stage("acc", "4 Measure accuracy", "Red dots at known places show how far off the tracker is.",
                faq=[("Why measure in degrees?",
                      f"Degrees describe what the eye sees, independent of screen size and distance, so studies can be "
                      f"compared. Here 1° = {d.ppd:.1f} picture pixels."),
                     ("Is this accuracy good?",
                      "Head-mounted trackers like Neon typically reach about 1.3–1.8°; desk-mounted ones about 0.5°. "
                      "A few objects in the Cookie Theft picture are smaller than 2°, so this matters (stage 7)."),
                     ("Doesn't Neon need calibration?",
                      "No – it works out of the box. The dots here don't calibrate the tracker; they measure it, and "
                      "let us correct what we measure (stage 5)."),
                     ("Calibration vs validation dots?",
                      f"{G('calibration dots', 'Calibration dots')} (key C) are used to fit the correction. "
                      f"{G('validation dots', 'Validation dots')} (key V) are at other places and only used to check it.")])
    dfr = dot_frames(d)
    if dfr:
        B.sub(S, "Find the red dot", "During the dots, the red dot is found in the video and compared with where the "
              "person was looking. Pick a dot.",
              tech="Red found by colour (HSV hue ≈ 0/180, saturation > 120) and roundness (area/circle > 0.4), mapped to "
                   "the picture (stage 3) and named by its position – so calibration and validation dots are told apart "
                   "without needing the log.",
              variants=[(n, B.img(f)) for n, f in dfr],
              code=code("Name the dot by position", "neon_pipeline.py · measure_accuracy()",
                        ("neon_pipeline.py", "d = find_red_dot(frame)", "dots.append((i, du[0], name))")))
    B.sub(S, "The error at each dot", "The red specks are where the person looked while each dot was shown; the "
          "number is how far off that was.",
          tech=f"First 0.3 s of each dot skipped (the eyes are still moving there). Error = median angle between the gaze "
               f"ray and the dot ray, from the camera model, in {G('degree of visual angle', 'degrees')}.",
          img=B.img(st.s4(0)[0]),
          stats=[(r.target.replace("_", " "), f"{r.error_deg:.2f}°") for r in d.acc.itertuples()][:6] if d.acc is not None else [])
    B.sub(S, "A pattern, not noise", "The tracker is consistently a little <b>left and low</b> – more so at the "
          "bottom. A consistent error can be corrected.",
          tech="Arrows: median raw gaze → target for each calibration dot. A systematic, position-dependent offset "
               "(here roughly a shift plus a vertical stretch) is what an affine correction can remove.",
          img=B.img(correction_arrows(d)))

    # ================================================================ 5 correction
    S = B.stage("corr", "5 Correct the error", "Remove the consistent part of the tracker's error – and check "
                "honestly that it really helps.",
                faq=[("Isn't fitting the correction on the dots cheating?",
                      "It would be if we judged it on the same dots. So it's judged on dots it never saw: the validation "
                      "dots, or (without them) by leaving each calibration dot out in turn."),
                     ("Why this kind of correction?",
                      "The error here is a shift plus a stretch that grows towards the bottom. A plain shift can't fix "
                      "that; an affine correction (shift, stretch, slight rotation) can, with only 6 numbers."),
                     ("Can it make things worse?",
                      "If it doesn't lower the error on unseen dots, it isn't applied, and the original positions are "
                      "always kept alongside."),
                     ("What if the glasses slip during the session?",
                      "Then the correction from the start no longer fits. Showing the validation dots again at the end "
                      "reveals that (reported as 'drift').")])
    Mfull = corr.get("matrix_3x2")
    B.sub(S, "Fit a correction", "A small adjustment is calculated that moves the gaze onto the calibration dots.",
          tech="Affine least-squares fit (6 parameters) from all gaze samples at the calibration dots to the dot "
               "positions, in picture pixels. Here:<br>" + affine_text(Mfull, d.ppd),
          img=B.img(st.s5(0)[0]),
          code=code("Least squares", "neon_pipeline.py · _fit()", ("neon_pipeline.py", "def _fit(", "return M")))
    loo = loo_images(d)
    if loo:
        B.sub(S, "Test it on a dot it hasn't seen", "Take one dot away, fit the correction on the rest, and see how "
              "well it does on the missing one. Pick which dot to leave out.",
              tech="Leave-one-out over the calibration dots: 5 fits on 4 dots each, each scored on the held-out dot. "
                   "Purple + = held out, red = raw gaze, blue = corrected.",
              variants=[(f"{n.replace('_', ' ')}: {e0:.2f}° → {e1:.2f}°", B.img(im)) for n, im, e0, e1 in loo],
              stats=[("Average before", f"{np.mean([x[2] for x in loo]):.2f}°"), ("Average after", f"{np.mean([x[3] for x in loo]):.2f}°")],
              code=code("Leave-one-out", "neon_pipeline.py · fit_gaze_correction()",
                        ("neon_pipeline.py", "for i, (n, p, t) in enumerate(dots):", "M = _fit(kind, dots)")))
    vr = corr.get("validation_runs", [])
    B.sub(S, "Use it only if it helps", f"The correction is applied only if it improved the unseen dots. Here it "
          f"{'did' if corr.get('applied') else 'did not'}, so it is {'used' if corr.get('applied') else 'not used'}.",
          tech=f"Decision basis: {str(corr.get('decided_on', '–')).replace('_', ' ')}. With validation dots (key V) the "
               "decision uses those; validation at the start vs. the end gives 'drift' (slippage). The accuracy that "
               f"sets the {G('padding')} in stage 7 is the error after correction on unseen dots.",
          html_="<div class='big'>" + f"{fmt(corr.get('calibration_raw_median_deg'))}° → {fmt(corr.get('accuracy_deg'))}°" + "</div>",
          stats=([(f"Validation {v['when']}", f"{fmt(v['raw_median_deg'])}° → {fmt(v['corrected_median_deg'])}°") for v in vr]
                 + [("Drift", f"{fmt(corr.get('drift_deg'))}°")]) if vr else
                [("Measured on", str(corr.get('accuracy_source', '–')).replace('_', ' '))],
          code=code("The decision", "neon_pipeline.py · fit_gaze_correction()", ("neon_pipeline.py", "# apply?", 'rep["applied"] = True')))
    lim, nch, ntot, pairs = label_change_image(d)
    B.sub(S, "What changed", f"Every fixation moved a little. {nch} of {ntot} now land on a different object "
          "(red arrows) – mostly moving up, e.g. from the dishcloth onto the plate just above it.",
          tech="Object labels recomputed with raw vs. corrected positions (same padding). Most frequent changes:",
          img=B.img(lim), stats=[(k, str(v)) for k, v in pairs.items()])

    print("  stage 6-7 ...")
    # ================================================================ 6 phases
    S = B.stage("phases", "6 When was the picture on screen?", "Only looking while the picture was shown counts.",
                faq=[("Why not use the presenter's log for timing?",
                      "The log is on another computer with its own clock. Reading it from the video needs no clock "
                      "syncing and still works if the log is lost."),
                     ("What about a fixation that spans a change?", "It's labelled by its middle moment.")])
    B.sub(S, "Detect the drawing", "When the picture is on, the frame is full of drawn lines; when it's off, the "
          "frame is empty. That's easy to measure.",
          tech="'Ink' = fraction of pixels inside the frame darker than 0.6 × the median brightness. Smoothed with a "
               "0.3 s rolling median; picture on where ink > 0.02.",
          img=B.img(ink_chart(d)),
          code=code("Ink → on/off", "neon_pipeline.py · label_phases()", ("neon_pipeline.py", "sm = pd.Series(ink)", "pic_on = sm")))
    B.sub(S, "Every fixation labelled", "Each fixation is marked as dots, picture, or blank. Only picture "
          "fixations go into the analysis.",
          tech="Fixation midpoint inside a dot presentation → calibration / validation; otherwise picture or blank "
               "from the ink signal.",
          img=B.img(st.s6(-1)[0]), stats=[(k.capitalize(), str(v)) for k, v in d.fm.phase.value_counts().items()])

    # ================================================================ 7 objects
    S = B.stage("aoi", "7 Which object was looked at?", f"Each {G('fixation')} is matched to an object in the "
                f"picture ({G('AOI', 'AOIs')}) and to the picture's content units ({G('CIU', 'CIUs')}).",
                faq=[("Why does the smallest object win?",
                      "Small things sit on top of big ones (a plate in someone's hands). Looking at the plate is a more "
                      "specific choice than looking at the person holding it."),
                     ("Why add a margin (padding)?",
                      f"The tracker is ~{acc_deg}° off on average. Without a margin, a look that just misses a small "
                      "object due to tracking error would be lost. 1–1.5° margins are common practice."),
                     ("What's the difference between objects and CIUs?",
                      "Objects are the 15 drawn outlines. CIUs are the 23 content units from language research: the 15 "
                      "objects plus 8 actions like 'Boy taking the cookie', each made of several objects."),
                     ("Why can one fixation count for several CIUs?",
                      "Looking at the boy is relevant to 'Boy', 'Boy taking the cookie', 'Boy falling' and more – gaze "
                      "alone can't say which one the person was thinking of. Speech (stage 8) helps decide.")])
    B.sub(S, "Objects overlap", "The 15 objects were outlined by hand. Many overlap – the plate lies on the woman, "
          "the jar inside the cupboard.",
          tech="Binary masks (850 × 612) per object; red marks pixels covered by two or more masks.",
          img=B.img(overlap_image(d)))
    B.sub(S, "The smaller object wins", "Where outlines overlap, a look counts for the smaller object.",
          tech="Masks are tested from smallest to largest area; the first hit wins.",
          img=B.img(winner_map(d)),
          code=code("Smallest first", "neon_pipeline.py · assign_aois()",
                    ("neon_pipeline.py", "names = sorted(masks15", "names = sorted(masks15"),
                    ("neon_pipeline.py", "hit = next(", "hit = next(")))
    pimg, pz = padding_map(d)
    B.sub(S, "Near-misses count", "A look just outside every outline still counts for the nearest object, if it's "
          "within the tracker's accuracy (orange). Further away it counts as background.",
          tech=f"{G('padding', 'Padding')} = accuracy after correction ({fmt(sm.get('aoi_padding_deg'))}° = {d.pad_px:.0f} px), "
               "capped at 2°. Distance from each pixel to each object via a distance transform.",
          img=B.img(pimg), stats=[("Padding zone", f"{pz * 100:.0f}% of the picture")],
          code=code("Nearest object within the padding", "neon_pipeline.py · assign_aois()",
                    ("neon_pipeline.py", "near = min(names", "labels.append(near if d")))
    civ = ciu_variant_images(d)
    if civ:
        B.sub(S, "Content units (CIUs)", "Besides objects, each look is linked to the picture's content units. Some "
              "are actions made of several objects. Pick one.",
              tech="23 CIUs = 15 objects + 8 composites (unions of object masks). A fixation gets every CIU it lies in, "
                   "plus every CIU containing its assigned object, so padded fixations get them too.",
              variants=[(n, B.img(im)) for n, im in civ],
              code=code("CIUs follow the object", "neon_pipeline.py · assign_aois()", ("neon_pipeline.py", "got = {n for n", "got = {n for n")))
    cnt = fa.aoi.value_counts()
    cnt = cnt[[c in d.masks for c in cnt.index]]
    bars = "".join(f"<span>{esc(n)}</span><i style='width:{100 * v / cnt.max():.0f}%;background:rgb{colour(n)[::-1]}'></i><em>{v}</em>"
                   for n, v in cnt.items())
    B.sub(S, "Result", f"Every look on the picture, coloured by object. Most looked at: <b>{esc(cnt.index[0]) if len(cnt) else '–'}</b>.",
          tech="One row per fixation in fixations_aoi.csv: corrected and raw position, duration, object, distance to "
               "it, all CIUs, and which CIUs came only through the padding.",
          variants=[("On the picture", B.img(aoi_overview(d))), ("Counts", None)], html_=f'<div class="bars">{bars}</div>')

    print("  stage 8-9 ...")
    # ================================================================ 8 speech
    S = B.stage("speech", "8 What was said", "Which objects were named, and had the person just looked at them?",
                faq=[("How accurate is the transcription?",
                      "Whisper's words are usually right, and its word timings are good to about 0.1–0.3 s. The "
                      "transcript is saved and can be corrected by hand before re-running."),
                     ("Why look at the second before a word?",
                      "People typically look at something about half a second to a second before naming it. The "
                      f"{G('eye-voice span')} measures this per word."),
                     ("What about the experimenter's voice?",
                      "Words before or after the picture (instructions, 'thank you') are ignored automatically. "
                      "Anything else said by the experimenter has to be removed by hand."),
                     ("Why isn't 'cookie' in 'cookie jar' counted?",
                      "It describes the jar, not a cookie. Such two-word names count only for the second word.")])
    if mn is not None and d.words is not None:
        tr, imgs = transcript_html(d, st)
        legend = ('<div class="legend"><span class="y">named, looked at just before</span><span class="n">named, not '
                  'looked at</span><span class="c">not counted (cookie <u>jar</u>)</span><span class="o">before / after the picture</span></div>')
        B.sub(S, "Words lined up with the looking", "The recording's audio is typed out word by word, with times. "
              "Object words are highlighted. <b>Click one</b> to see where the person looked in the second before.",
              tech="Whisper (large-v3-turbo) word timestamps; audio and video share the glasses' clock, so word time + "
                   "first-frame time = gaze time. Keywords per object (e.g. Boy: boy, son, brother…); compounds like "
                   "'cookie jar' count only the head noun; only words while the picture is on screen.",
              html_=f'<div class="speech"><div>{legend}<div class="transcript">{tr}</div></div><div class="mimg">{imgs}</div></div>',
              code=code("Which words count", "align_speech.py · align()",
                        ("align_speech.py", "nxt = toks", "named = \"\""),
                        ("align_speech.py", "# instructions / chat", "named = \"\"")))
        B.sub(S, "Looking before speaking", f"How long before naming an object the person last looked at it – the "
              f"{G('eye-voice span')}.",
              tech="From the start of the last fixation on the named object to the word's onset; only if within 5 s "
                   "(otherwise not a planning look). 'Looked just before' = any fixation on it in the 1 s before.",
              img=B.img(evs_hist(d)),
              stats=[("Typical (median)", f"{fmt(getf('eye_voice_span_median_ms'), '{:.0f}')} ms"),
                     ("Looked in the second before", f"{fmt(getf('speech_looked_before_pct'), '{:.0f}')}%")],
              code=code("Bounded span", "align_speech.py · align()",
                        ("align_speech.py", "since = ", "since = "),
                        ("align_speech.py", "\"eye_voice_span_ms\": round", "\"eye_voice_span_ms\": round")))

    # ================================================================ 9 graphs
    S = B.stage("graphs", "9 Looking order vs talking order", "The same objects, in the order they were looked at "
                "and the order they were named, drawn as paths on the picture.",
                faq=[("What is a spatio-semantic graph?",
                      "A method from Ng et al. (2021): picture contents become points on the picture, joined in the "
                      "order they were mentioned. The path's length and shape tell how organised the description was."),
                     ("Why compare gaze and speech?",
                      "That's what's new here: whether people describe the picture in the order they look at it, and "
                      "how far ahead the eyes are."),
                     ("Can the numbers be compared with Ng et al.?",
                      "Not directly yet: the object positions and the way words are matched differ from their study, "
                      "so absolute values differ. Comparisons within this study are fine.")])
    gseq = [a for a in fa.aoi if a in d.masks]
    vseq = [a for k, a in enumerate(gseq) if k == 0 or a != gseq[k - 1]]
    sseq = [a for a in (mn.sort_values("onset_ns").named_aoi if mn is not None else []) if a in d.masks]
    B.sub(S, "Two sequences", "Top: objects in the order they were looked at. Bottom: in the order they were named.",
          tech="Gaze: fixations on objects (background skipped); 'visits' merge consecutive fixations on the same object. "
               "Speech: object words in order.",
          html_=(f'<div class="seqs"><h4>Looked at – every fixation ({len(gseq)})</h4><div>{chips(gseq, 45)}</div>'
                 f'<h4>Looked at – visits ({len(vseq)})</h4><div>{chips(vseq, 45)}</div>'
                 f'<h4>Named ({len(sseq)})</h4><div>{chips(sseq, 60)}</div></div>'))
    gp = d.res / "graphs.png"
    if gp.exists():
        B.sub(S, "Drawn as paths", "Each object is a point; lines join what came next. Bigger dot = more often; "
              "thicker line = that pair followed each other more often. Green ring = first, red = last.",
              tech="Nodes at the centroid of each object mask; undirected edge weights = number of transitions.",
              img=B.img(cv2.imread(str(gp)), 1600, 78))
    rows = [("nodes", "how many items"), ("unique_nodes", "how many different objects"),
            ("total_path_px", "total distance travelled on the picture"), ("path_per_unique_node", "distance per object"),
            ("cycles", "returns to an object already seen"), ("self_cycles", "same object twice in a row"),
            ("quadrant_cross_ratio", "jumps between picture quarters vs. within")]
    tbl = "".join(f"<tr><td>{esc(k)}</td><td>{esc(v)}</td><td>{fmt(getf('gaze_' + k), '{:,.4g}')}</td>"
                  f"<td>{fmt(getf('speech_' + k), '{:,.4g}')}</td></tr>" for k, v in rows)
    B.sub(S, "The numbers", "Each path is summarised in a few numbers – one row per participant for the statistics.",
          tech="Ng et al. (2021) features, plus x/y mean and spread (in features.csv, also normalised by picture width).",
          html_=f'<table class="files feat"><tr><th>measure</th><th>meaning</th><th>looking</th><th>talking</th></tr>{tbl}</table>',
          code=code("Graph features", "features.py · graph_features()", ("features.py", "steps = np.hypot", 'out["quadrant_cross_ratio"]')))
    hp = d.res / "heatmap.png"
    if hp.exists():
        B.sub(S, "Where the time went", "Warmer colours = more time spent looking there.",
              tech="Fixation positions weighted by duration, Gaussian smoothing with σ = 1°.",
              img=B.img(cv2.imread(str(hp)), 1400, 78))

    # ================================================================ explore + result
    S = B.stage("explore", "Explore", "Try it yourself.")
    B.sub(S, "Replay and click", "<b>Play</b> replays the whole viewing with the words being said. <b>Click a dot</b> "
          "for what happened there; <b>click anywhere</b> to see which object that spot belongs to.",
          tech="Same rules as the analysis: smallest object wins; CIUs looked up per pixel.",
          html_=explore(d))
    S = B.stage("result", "Result", "What you get for each participant.",
                faq=[("Where are the files?", f"In results/{esc(pid)}/ on this Mac."),
                     ("Can I check how a result was made?", "Each summary records the exact code version (git commit).")])
    files = [("fixations_aoi.csv", "Every look: where, how long, which object and CIUs"),
             ("features.csv", "One row of numbers per participant for the statistics"),
             ("mentions.csv", "Every object named: looked at before? how long before?"),
             ("summary.json", "Quality: picture found, accuracy, slippage, code version"),
             ("graphs.png · heatmap.png", "The figures"), ("words.csv", "The transcript (can be corrected by hand)")]
    B.sub(S, "Files", "All produced by one double-click.",
          html_='<table class="files">' + "".join(f"<tr><td>{esc(a)}</td><td>{esc(b)}</td></tr>" for a, b in files) + "</table>")

    B.write(out, f"Cookie Theft eye tracking · how the pipeline works · {pid}")
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pipeline walkthrough</title>
<style>
:root{--bg:#f5f4f1;--card:#fff;--ink:#1c1c1e;--muted:#6b6b70;--line:#e2e0db;--accent:#2f6fde;--soft:#eaf1fd;
--good:#1f8a4c;--bad:#c2412d;--shadow:0 1px 2px rgba(0,0,0,.04),0 8px 28px rgba(0,0,0,.06)}
@media (prefers-color-scheme:dark){:root{--bg:#141415;--card:#1e1e20;--ink:#f1f1f1;--muted:#a0a0a6;--line:#323235;
--accent:#5b93f0;--soft:#1f2a3d;--shadow:none}}
*{box-sizing:border-box}[hidden]{display:none!important}html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif;
display:grid;grid-template-rows:auto auto 1fr auto;height:100vh;overflow:hidden}
header{display:flex;align-items:center;gap:14px;padding:12px 20px 6px}header h1{font-size:14px;margin:0;font-weight:600}
.tabs{display:flex;gap:6px;padding:6px 20px 10px;overflow-x:auto;scrollbar-width:none}
.tab{flex:none;border:1px solid var(--line);background:var(--card);color:var(--muted);border-radius:999px;padding:6px 13px;
font:600 13px/1 inherit;cursor:pointer}.tab.on{background:var(--accent);border-color:var(--accent);color:#fff}
.tab.done{color:var(--ink)}
main{min-height:0;display:grid;grid-template-columns:minmax(0,1fr) 400px;gap:18px;padding:0 20px}
.stage{min-height:0;display:flex;flex-direction:column;gap:10px}
.viz{flex:1;min-height:0;background:var(--card);border:1px solid var(--line);border-radius:16px;box-shadow:var(--shadow);
display:flex;align-items:center;justify-content:center;padding:12px;overflow:auto;position:relative}
.viz img.main{max-width:100%;max-height:100%;object-fit:contain;border-radius:8px;display:block}
.strip{display:flex;gap:8px;align-items:center;overflow-x:auto;padding:2px}
.strip span{color:var(--muted);font-size:12px;margin-right:4px;flex:none}
.th{flex:none;border:2px solid transparent;border-radius:8px;padding:0;background:none;cursor:pointer;position:relative}
.th img{display:block;width:92px;border-radius:6px}.th em{position:absolute;bottom:3px;right:5px;font:600 10px/1 inherit;
color:#fff;text-shadow:0 0 3px #000;font-style:normal}.th.on{border-color:var(--accent)}
.vars{display:flex;flex-wrap:wrap;gap:6px}.var{border:1px solid var(--line);background:var(--card);color:var(--ink);
border-radius:999px;padding:5px 12px;font:13px/1.2 inherit;cursor:pointer}.var.on{background:var(--soft);border-color:var(--accent);color:var(--accent);font-weight:600}
aside{min-height:0;overflow:auto;padding:2px 2px 10px}
.kicker{color:var(--accent);font:700 12px/1 inherit;letter-spacing:.08em;text-transform:uppercase}
aside h2{font-size:24px;line-height:1.2;margin:6px 0 4px}.intro{color:var(--muted);margin:0 0 12px}
.subs{list-style:none;margin:0;padding:0;display:flex;flex-direction:column;gap:4px}
.subs li{border-radius:10px;border:1px solid transparent}
.subs button{all:unset;display:flex;gap:10px;align-items:center;width:100%;padding:8px 10px;cursor:pointer;border-radius:10px}
.subs button:focus-visible{outline:2px solid var(--accent)}
.subs .n{flex:none;width:22px;height:22px;border-radius:50%;display:grid;place-items:center;font:700 12px/1 inherit;
background:var(--line);color:var(--muted)}.subs li.on{background:var(--card);border-color:var(--line);box-shadow:var(--shadow)}
.subs li.on .n{background:var(--accent);color:#fff}.subs li.seen .n{background:var(--soft);color:var(--accent)}
.subs .t{font-weight:600}.body{padding:0 12px 12px 42px}.body p{margin:4px 0 8px}
.note{background:var(--bg);border-radius:8px;padding:8px 10px;font-size:13px;margin:8px 0}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:10px 0}
.stat{background:var(--bg);border:1px solid var(--line);border-radius:10px;padding:8px 10px}
.stat b{display:block;font-size:18px;font-variant-numeric:tabular-nums}.stat span{color:var(--muted);font-size:12px}
details{margin-top:8px}summary{cursor:pointer;color:var(--accent);font-weight:600;font-size:13px}
.plain{font-size:15.5px}.techbody{font-size:13px;color:var(--muted);background:var(--bg);border-radius:8px;padding:8px 10px;margin-top:6px}
.techbody .note{background:transparent;padding:6px 0 0;margin:6px 0 0;border-top:1px solid var(--line);border-radius:0;color:var(--ink)}
.faq{margin:14px 2px 0;border-top:1px solid var(--line);padding-top:10px}.faq summary{font-size:14px}
.qa{margin:10px 0 0}.qa b{display:block;font-size:13.5px}.qa p{margin:3px 0 0;font-size:13px;color:var(--muted)}
abbr[title]{text-decoration:underline dotted;text-underline-offset:3px;cursor:help}
.gloss td:first-child{font:600 13px inherit;white-space:nowrap}
.codecap{margin:8px 0 6px}.codecap b{display:block;font-size:13px}.codecap span{color:var(--muted);font:11px ui-monospace,Menlo,monospace}
.codeblock{margin:0;background:#101217;color:#e8e6e3;border-radius:10px;padding:12px 14px;overflow:auto;
font:12.5px/1.55 ui-monospace,SFMono-Regular,Menlo,monospace;white-space:pre;max-height:340px}
.tk{color:#ff7ab2}.ts{color:#ffa657}.tc{color:#7f8c98;font-style:italic}.tn{color:#d2a8ff}.tf{color:#79c0ff}
footer{display:flex;align-items:center;gap:12px;padding:10px 20px 14px}
.nav{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:999px;padding:10px 20px;font:600 14px/1 inherit;cursor:pointer}
.nav.primary{background:var(--accent);border-color:var(--accent);color:#fff}.nav:disabled{opacity:.35;cursor:default}
.pos{flex:1;text-align:center;color:var(--muted);font-size:13px;font-variant-numeric:tabular-nums}
.pbar{height:3px;background:var(--line);border-radius:2px;margin-top:6px;overflow:hidden}.pbar i{display:block;height:100%;background:var(--accent)}
.flow{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:10px;width:100%;max-width:860px}
.fl{background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:12px}.fl b{display:block}.fl span{color:var(--muted);font-size:13px}
.big{font-size:56px;font-weight:700;font-variant-numeric:tabular-nums;color:var(--accent)}
.bars{width:100%;max-width:720px;display:grid;grid-template-columns:110px 1fr 40px;gap:6px 12px;align-items:center;font-size:14px}
.bars i{display:block;height:14px;border-radius:7px}.bars em{font-style:normal;color:var(--muted);text-align:right}
.files{width:100%;max-width:820px;border-collapse:collapse;font-size:14px}.files td,.files th{padding:8px 10px;border-bottom:1px solid var(--line);text-align:left;vertical-align:top}
.files td:first-child{font:12.5px ui-monospace,Menlo,monospace;white-space:nowrap}.feat td:nth-child(n+3){font-variant-numeric:tabular-nums;text-align:right}
table.mat{border-collapse:collapse;margin:6px 0;font:12px ui-monospace,Menlo,monospace}table.mat td{padding:2px 8px;border:1px solid var(--line);text-align:right}
.speech{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1.05fr);gap:14px;width:100%;height:100%;align-items:center}
.transcript{max-height:calc(100vh - 290px);overflow:auto;font-size:15.5px;line-height:1.9;padding:4px 6px}
.transcript mark{border-radius:5px;padding:1px 5px;cursor:pointer;color:inherit}
.transcript mark.y{background:color-mix(in srgb,var(--good) 24%,transparent)}.transcript mark.n{background:color-mix(in srgb,var(--bad) 22%,transparent)}
.transcript mark.sel{outline:2px solid var(--accent)}.transcript .cmp{text-decoration:line-through;color:var(--muted)}
.transcript .out{color:var(--muted);text-decoration:underline dotted}.transcript .dim{color:var(--muted)}
.mimg img{max-width:100%;max-height:calc(100vh - 290px);border-radius:8px;display:block;margin:auto}
.legend{display:flex;flex-wrap:wrap;gap:12px;font-size:12px;color:var(--muted);margin:2px 6px 6px}
.legend span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:5px;vertical-align:-1px}
.legend .y::before{background:var(--good)}.legend .n::before{background:var(--bad)}.legend .c::before{background:var(--line)}.legend .o::before{border:1px dotted var(--muted)}
.seqs{width:100%;max-width:900px}.seqs h4{margin:10px 0 6px;font-size:13px;color:var(--muted)}
.chip{display:inline-block;margin:2px 3px;padding:2px 8px;border-radius:999px;font-size:12px;background:color-mix(in srgb,var(--c) 22%,transparent);border:1px solid color-mix(in srgb,var(--c) 55%,transparent)}
.more{color:var(--muted);font-size:12px;margin-left:4px}
.explore{display:grid;grid-template-columns:minmax(0,1fr) 260px;gap:14px;width:100%;align-items:start}
.xmain{display:flex;flex-direction:column;gap:8px;min-width:0}#xsvg{width:100%;height:auto;max-height:calc(100vh - 330px);border-radius:8px;cursor:crosshair;background:#fff}
.xbar{display:flex;align-items:center;gap:12px}.xbar input{flex:1;accent-color:var(--accent)}.cl{color:var(--muted);font-size:12px;min-width:60px;text-align:right}
.pp{width:34px;height:34px;border-radius:50%;border:1px solid var(--line);background:var(--card);color:var(--ink);cursor:pointer}
.xsub{min-height:24px;font-size:14px;color:var(--muted);text-align:center}.xsub b{color:var(--ink)}
.xinfo{background:var(--bg);border:1px solid var(--line);border-radius:12px;padding:10px 12px;font-size:13px}
.xinfo h3{margin:0 0 6px;font-size:15px}.xinfo .muted{color:var(--muted)}.xinfo dl{display:grid;grid-template-columns:auto 1fr;gap:3px 10px;margin:6px 0}
.xinfo dt{color:var(--muted)}.xinfo dd{margin:0}.xinfo .chip{background:var(--card);border-color:var(--line)}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media (max-width:1000px){body{overflow:auto;height:auto;display:block}main{grid-template-columns:1fr}.viz{min-height:60vh}.speech,.explore{grid-template-columns:1fr}.flow{grid-template-columns:1fr 1fr}}
</style></head><body>
<header><h1>%%TITLE%%</h1></header>
<nav class="tabs" id="tabs" aria-label="Stages"></nav>
<main><section class="stage"><div class="viz" id="viz"></div><div id="ctrl"></div></section><aside id="side"></aside></main>
<footer><button class="nav" id="back">← Back</button><div class="pos"><span id="pos"></span><div class="pbar"><i id="pbar"></i></div></div>
<button class="nav primary" id="next">Next →</button></footer>
<script id="data" type="application/json">%%DATA%%</script>
<script>
window._open={};(()=>{const D=JSON.parse(document.getElementById('data').textContent),I=D.imgs,S=D.stages;
const flat=[];S.forEach((s,i)=>s.subs.forEach((_,j)=>flat.push([i,j])));
let si=0,sj=0,fr=Math.floor((S[1].frames?S[1].frames.labels.length:1)/2),vsel={},seen=new Set();
const $=id=>document.getElementById(id),tabs=$('tabs'),viz=$('viz'),ctrl=$('ctrl'),side=$('side');
S.forEach((s,i)=>{const b=document.createElement('button');b.className='tab';b.textContent=s.tab||s.title;b.title=s.title;b.onclick=()=>go(i,0);tabs.appendChild(b)});
function render(){const s=S[si],u=s.subs[sj];seen.add(si+'.'+sj);
 [...tabs.children].forEach((b,i)=>{b.classList.toggle('on',i===si);b.classList.toggle('done',S[i].subs.every((_,j)=>seen.has(i+'.'+j)))});
 tabs.children[si].scrollIntoView({block:'nearest',inline:'nearest'});
 // visual
 viz.innerHTML='';ctrl.innerHTML='';const key=si+'.'+sj;
 let img=null;
 if(u.var){const v=vsel[key]||0;const [lab,id]=u.var[v];
  const bar=document.createElement('div');bar.className='vars';
  u.var.forEach(([l],k)=>{const b=document.createElement('button');b.className='var'+(k===v?' on':'');b.textContent=l;
   b.onclick=()=>{vsel[key]=k;render()};bar.appendChild(b)});ctrl.appendChild(bar);
  if(id)img=I[id];else if(u.html)viz.innerHTML=u.html}
 else if(u.pf){img=I[u.pf[Math.min(fr,u.pf.length-1)]]}
 else if(u.img){img=I[u.img]}
 else if(u.html){viz.innerHTML=u.html}
 if(img){const im=document.createElement('img');im.className='main';im.src=img;im.alt=u.title;viz.appendChild(im)}
 if(u.pf&&s.frames){const st=document.createElement('div');st.className='strip';st.innerHTML='<span>Frame:</span>';
  s.frames.thumbs.forEach((t,k)=>{const b=document.createElement('button');b.className='th'+(k===fr?' on':'');
   b.innerHTML='<img src="'+I[t]+'" alt=""><em>'+s.frames.labels[k]+'</em>';b.title='Show frame at '+s.frames.labels[k];
   b.onclick=()=>{fr=k;render()};st.appendChild(b)});ctrl.appendChild(st)}
 wire();
 // side
 const stats=u.stats.length?'<div class="stats">'+u.stats.map(([l,v])=>'<div class="stat"><b>'+v+'</b><span>'+l+'</span></div>').join('')+'</div>':'';
 const note=u.npf?'<div class="note">'+u.npf[Math.min(fr,u.npf.length-1)]+'</div>':'';
 const tech=u.tech?'<details class="tech" data-k="tech"'+(window._open.tech?' open':'')+'><summary>How it works exactly</summary><div class="techbody">'+u.tech+(u.npf?note:'')+'</div></details>':'';
 const code=u.code?'<details data-k="code"'+(window._open.code?' open':'')+'><summary>Show the code</summary>'+u.code+'</details>':'';
 const faq=s.faq&&s.faq.length?'<details class="faq" data-k="faq"'+(window._open.faq?' open':'')+'><summary>Common questions ('+s.faq.length+')</summary>'+
  s.faq.map(([q,a])=>'<div class="qa"><b>'+q+'</b><p>'+a+'</p></div>').join('')+'</details>':'';
 side.innerHTML='<div class="kicker">Stage '+(si+1)+' of '+S.length+'</div><h2>'+s.title+'</h2><p class="intro">'+s.intro+'</p><ol class="subs">'+
  s.subs.map((x,j)=>'<li class="'+(j===sj?'on':'')+(seen.has(si+'.'+j)&&j!==sj?' seen':'')+'"><button data-j="'+j+'"><span class="n">'+(j+1)+'</span><span class="t">'+x.title+'</span></button>'+
  (j===sj?'<div class="body"><p class="plain">'+x.text+'</p>'+stats+tech+code+'</div>':'')+'</li>').join('')+'</ol>'+faq;
 side.querySelectorAll('.subs button').forEach(b=>b.onclick=()=>go(si,+b.dataset.j));
 side.querySelectorAll('details[data-k]').forEach(dt=>dt.ontoggle=()=>{window._open[dt.dataset.k]=dt.open});
 const k=flat.findIndex(([a,b])=>a===si&&b===sj);$('pos').textContent=s.title+' · step '+(sj+1)+' of '+s.subs.length;
 $('pbar').style.width=((k+1)/flat.length*100)+'%';$('back').disabled=k===0;$('next').disabled=k===flat.length-1;
 try{history.replaceState(null,'','#'+(si+1)+'.'+(sj+1))}catch(e){}}
function go(i,j){si=i;sj=j;render()}
function step(d){const k=flat.findIndex(([a,b])=>a===si&&b===sj)+d;if(k>=0&&k<flat.length){[si,sj]=flat[k];render()}}
$('back').onclick=()=>step(-1);$('next').onclick=()=>step(1);
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;
 if(e.key==='ArrowRight'){e.preventDefault();step(1)}if(e.key==='ArrowLeft'){e.preventDefault();step(-1)}
 if(e.key==='ArrowDown'&&si<S.length-1){e.preventDefault();go(si+1,0)}if(e.key==='ArrowUp'&&si>0){e.preventDefault();go(si-1,0)}
 const fs=S[si].frames;if(fs&&S[si].subs[sj].pf){if(e.key==='.'){fr=Math.min(fr+1,fs.labels.length-1);render()}if(e.key===','){fr=Math.max(fr-1,0);render()}}});
function wire(){viz.querySelectorAll('.speech').forEach(sp=>{const m=[...sp.querySelectorAll('mark')],im=[...sp.querySelectorAll('.mimg img')];
 m.forEach(x=>x.onclick=()=>{m.forEach(y=>y.classList.remove('sel'));x.classList.add('sel');im.forEach((y,q)=>y.hidden=q!==+x.dataset.k)})});
 const X=viz.querySelector('#xdata');if(X)explore(JSON.parse(X.textContent))}
const h=location.hash.slice(1).split('.').map(Number);if(h.length===2&&S[h[0]-1]&&S[h[0]-1].subs[h[1]-1]){si=h[0]-1;sj=h[1]-1}
render()})();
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
