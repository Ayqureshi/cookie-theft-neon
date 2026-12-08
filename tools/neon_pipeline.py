"""
neon_pipeline.py - map Neon gaze onto the Cookie Theft picture and assign AOIs.

Runs on an EXPORTED recording (Pupil Cloud "Timeseries Data + Scene Video", or Neon Player).
No real-time API involved.

    STEP 1  detect_corners()     find the picture's black border in every scene frame
    STEP 2  undistort_points()   remove the scene camera's lens distortion
    STEP 3  map_gaze()           per-frame homography -> gaze & fixations in cookie_theft.png pixels
    STEP 4  measure_accuracy()   raw error at every calibration (key C) and validation (key V) dot;
                                 the two sets are told apart by where the dot appears
    STEP 4b fit_gaze_correction() affine correction fitted on the calibration dots, scored on the
                                 validation dots (start and end of the session -> slippage); kept
                                 only if it lowers that error; raw coords kept as *_raw
    STEP 5  assign_aois()        which AOI each fixation falls in (+ padding from step 4)

Run everything:
    python neon_pipeline.py  --rec  P01_export/  --log cookie_theft_log_P01.csv \
                             --template aoi_template/  --out P01_results/

    --rec        folder with gaze.csv, fixations.csv, world_timestamps.csv,
                 scene_camera.json and the scene video (.mp4)
    --log        the presenter log (for the border size). Without --log or --border-ratio the
                 border size is measured from the scene video instead
    --template   unzipped aoi_template folder (cookie_theft.png + masks/)
    --masks23    optional: folder with the 23-CIU masks (ciu23_masks.zip -> masks/)
    --detector   border  (default) black-border search only
                 cascade pretrained YOLO11n 'tv'/'laptop' box first; border search inside it,
                         whole frame as fallback
                 pooled  border contrast + YOLO screen evidence combined into one score
                 (cascade/pooled need ultralytics; corners always come from the border itself)
    --yolo       old name for --detector cascade
    --qa-video   also write a video with the detected border and gaze drawn on it

Outputs in --out:
    corners.csv          per frame: 4 border corners (scene px), detected / interpolated / missing,
                         which rule decided it, best YOLO screen confidence
    gaze_mapped.csv      every gaze sample in picture pixels
    fixations_mapped.csv every fixation in picture pixels + on/off picture
    accuracy.csv         per dot: kind (calibration / validation), run, raw error in degrees
    gaze_correction.json correction matrix; calibration raw + leave-one-out errors; every validation
                         run raw + corrected; applied or not and why; accuracy used; drift
    fixations_aoi.csv    picture-viewing fixations in order -> AOI (one object label, plus all
                         23-CIU labels if given). Calibration/blank fixations are left out here
                         but kept, labelled by phase, in fixations_mapped.csv
    summary.json         detection rate, accuracy, padding used, counts
    fixations_on_template.png   fixations drawn over the AOI template (sanity check)

Needs: pip install opencv-python numpy pandas   (+ ultralytics for --detector cascade/pooled)
"""
import argparse, json, glob, sys
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

CAL_TARGETS = {"centre": (.5, .5), "top_left": (.05, .05), "top_right": (.95, .05),
               "bottom_right": (.95, .95), "bottom_left": (.05, .95)}          # presenter key C
VAL_TARGETS = {"v_top_left": (.25, .25), "v_top_right": (.75, .25), "v_bottom_right": (.75, .75),
               "v_bottom_left": (.25, .75), "v_bottom_centre": (.5, .9)}      # presenter key V
TARGETS = {**CAL_TARGETS, **VAL_TARGETS}         # a dot is named (and typed) by where it appears


# ============================================================================ loading
def _col(df, *keys):
    """Find a column whose name contains all keys (Neon exports vary slightly by version)."""
    for c in df.columns:
        lc = c.lower()
        if all(k in lc for k in keys):
            return c
    raise KeyError(f"no column with {keys} in {list(df.columns)}")


def load_recording(rec):
    rec = Path(rec)
    vids = sorted(glob.glob(str(rec / "*.mp4")))
    if not vids:
        sys.exit(f"No scene video (.mp4) found in {rec}")
    cam = json.loads((rec / "scene_camera.json").read_text())
    K = np.array(cam.get("camera_matrix") or cam["scene_camera_matrix"], float).reshape(3, 3)
    D = np.array(cam.get("distortion_coefficients") or cam["scene_distortion_coefficients"], float).reshape(-1)

    ts = pd.read_csv(rec / "world_timestamps.csv")
    frame_ts = ts[_col(ts, "timestamp")].to_numpy(np.int64)

    g = pd.read_csv(rec / "gaze.csv")
    gaze = pd.DataFrame({"t_ns": g[_col(g, "timestamp")].astype(np.int64),
                         "x": g[_col(g, "gaze x")], "y": g[_col(g, "gaze y")]})
    for key, name in (("fixation id", "fixation_id"), ("worn", "worn")):
        try:
            gaze[name] = g[_col(g, key)]
        except KeyError:
            pass

    f = pd.read_csv(rec / "fixations.csv")
    fix = pd.DataFrame({"fixation_id": f[_col(f, "fixation id")],
                        "start_ns": f[_col(f, "start timestamp")].astype(np.int64),
                        "end_ns": f[_col(f, "end timestamp")].astype(np.int64),
                        "x": f[_col(f, "fixation x")], "y": f[_col(f, "fixation y")]})
    fix["duration_ms"] = (fix.end_ns - fix.start_ns) / 1e6
    return dict(video=vids[0], K=K, D=D, frame_ts=frame_ts, gaze=gaze, fix=fix)


def template_outer_corners(template_png, log_csv=None, border_ratio=None):
    """Corners of the black border's OUTER edge, in picture pixels.

    The picture fills the inside of the border exactly, so the outer edge sits
    `border` picture-pixels outside the picture. border = border_px (screen) * picture_px / screen_px.
    """
    W, H = cv2.imread(str(template_png)).shape[1::-1]
    if border_ratio is None:
        if log_csv is None:
            sys.exit("Give --log (presenter log) or --border-ratio (border width / picture width on screen).")
        lg = pd.read_csv(log_csv)
        row = lg[lg.event.isin(["stimulus_on", "calibration_point", "blank_on"])].dropna(subset=["img_w"]).iloc[0]
        border_ratio = float(row.border_px) / float(row.img_w)
    b = border_ratio * W
    outer = np.array([[-b, -b], [W + b, -b], [W + b, H + b], [-b, H + b]], np.float32)
    return outer, (W, H), border_ratio


# ============================================================================ STEP 1: corners
def order_corners(pts):
    """Return corners as TL, TR, BR, BL."""
    pts = np.asarray(pts, np.float32).reshape(4, 2)
    s, d = pts.sum(1), np.diff(pts, axis=1).ravel()
    return np.array([pts[np.argmin(s)], pts[np.argmin(d)], pts[np.argmax(s)], pts[np.argmax(d)]], np.float32)


def _band_mean(gray, quad, inside_px, outside_px):
    """Mean brightness just inside and just outside a quad's edge."""
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(m, quad.astype(np.int32), 255)
    k_in = np.ones((2 * inside_px + 1,) * 2, np.uint8)
    k_out = np.ones((2 * outside_px + 1,) * 2, np.uint8)
    inner = cv2.subtract(m, cv2.erode(m, k_in))
    outer = cv2.subtract(cv2.dilate(m, k_out), m)
    if inner.sum() == 0 or outer.sum() == 0:
        return 255, 0
    return cv2.mean(gray, inner)[0], cv2.mean(gray, outer)[0]


MIN_CONTRAST = 40          # border evidence needed on its own (grey levels: white margin minus black border)
MIN_CONTRAST_ON_SCREEN = 25   # pooled mode: weaker border accepted when YOLO says it is on a screen
CONTINUITY_W = 0.05        # score penalty per scene px the corners jump from the previous frame
YOLO_W = 40.0              # pooled mode: score bonus for a candidate fully inside a confidence-1 screen box


class Undistorter:
    """The Neon scene camera is wide-angle: straight edges bow, so the border is searched for in an
    undistorted copy of each frame (same camera matrix) and its corners are mapped back."""

    def __init__(self, K, D, size_wh):
        self.K, self.D = np.asarray(K, float), np.asarray(D, float)
        # Undistorting stretches the periphery outwards (Neon: ~370 px past each side edge), so the
        # output canvas is enlarged to hold the frame's edges at the same focal length (no resolution
        # lost in the centre); only the extreme fisheye corners are still cut off.
        w, h = size_wh
        t = np.linspace(0.1, 0.9, 17)
        edge = np.r_[np.c_[t * w, np.zeros_like(t)], np.c_[t * w, np.full_like(t, h)],
                     np.c_[np.zeros_like(t), t * h], np.c_[np.full_like(t, w), t * h]]
        u = cv2.undistortPoints(edge.reshape(-1, 1, 2), self.K, self.D, R=None, P=self.K,
                                criteria=UNDIST_CRIT).reshape(-1, 2)
        x0, y0 = np.floor(np.minimum(u.min(0), 0)).astype(int)
        x1, y1 = np.ceil(np.maximum(u.max(0), [w, h])).astype(int)
        self.Knew = self.K.copy()
        self.Knew[0, 2] -= x0
        self.Knew[1, 2] -= y0
        self.size = (int(x1 - x0), int(y1 - y0))
        self.mx, self.my = cv2.initUndistortRectifyMap(self.K, self.D, None, self.Knew, self.size, cv2.CV_32FC1)

    def frame(self, bgr):
        return cv2.remap(bgr, self.mx, self.my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)

    def distort_points(self, pts):
        """undistorted (canvas) pixels -> original (distorted) scene pixels"""
        p = np.c_[np.asarray(pts, float).reshape(-1, 2), np.ones(len(np.asarray(pts).reshape(-1, 2)))]
        rays = p @ np.linalg.inv(self.Knew).T
        out, _ = cv2.projectPoints(rays.reshape(-1, 1, 3), np.zeros(3), np.zeros(3), self.K, self.D)
        return out.reshape(-1, 2).astype(np.float32)


def border_candidates(gray, aspect=None):
    """Every quad in the frame that could be the picture's black border (outer edge),
    with its contrast = mean brightness just outside the edge minus just inside it."""
    h, w = gray.shape
    blk = cv2.adaptiveThreshold(cv2.GaussianBlur(gray, (5, 5), 0), 255, cv2.ADAPTIVE_THRESH_MEAN_C,
                                cv2.THRESH_BINARY_INV, 51, 25)
    blk = cv2.morphologyEx(blk, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(blk, cv2.RETR_TREE, cv2.CHAIN_APPROX_SIMPLE)
    out = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < 0.005 * w * h or a > 0.7 * w * h:
            continue
        peri = cv2.arcLength(c, True)
        q = cv2.approxPolyDP(c, 0.02 * peri, True)
        if len(q) != 4 or not cv2.isContourConvex(q):
            continue
        q = order_corners(q)
        wq = (np.linalg.norm(q[1] - q[0]) + np.linalg.norm(q[2] - q[3])) / 2
        hq = (np.linalg.norm(q[3] - q[0]) + np.linalg.norm(q[2] - q[1])) / 2
        # outer-edge aspect must match the picture's (a 30 deg oblique view changes it ~13%);
        # this also rules out the monitor bezel (16:9 vs ~4:3)
        if aspect is not None and not (0.75 * aspect < wq / max(hq, 1) < 1.25 * aspect):
            continue
        band = max(2, int(0.006 * wq))
        inside, outside = _band_mean(gray, q, band, band * 2)
        out.append((q, float(outside - inside)))      # dark border inside the edge, white margin outside
    return out


def screen_support(q, boxes):
    """How strongly YOLO says quad q is on a screen: max over boxes of conf x (fraction of q's
    bounding box inside the box, padded 10%). 0 when there are no boxes."""
    if not boxes:
        return 0.0
    x0, y0 = q.min(0)
    x1, y1 = q.max(0)
    area = max((x1 - x0) * (y1 - y0), 1.0)
    best = 0.0
    for bx0, by0, bx1, by1, conf in boxes:
        pw, ph = (bx1 - bx0) * .1, (by1 - by0) * .1
        ix = max(0.0, min(x1, bx1 + pw) - max(x0, bx0 - pw))
        iy = max(0.0, min(y1, by1 + ph) - max(y0, by0 - ph))
        best = max(best, conf * ix * iy / area)
    return best


def choose_border(cands, prev=None, boxes=None, mode="border"):
    """Decide which candidate (if any) is the border. Returns (quad, how) or (None, reason).

    border   strongest contrast (minus a jump penalty); YOLO not used.
    cascade  YOLO first: best candidate on a detected screen; if none qualifies (or no screen
             was found) fall back to the whole frame, exactly as in 'border'.
    pooled   one combined score per candidate: contrast + YOLO_W x screen support - jump penalty;
             a candidate on a screen may pass with weaker contrast (MIN_CONTRAST_ON_SCREEN).
    In every mode the corners come from the border itself, never from the YOLO box."""
    boxes = boxes or []

    def jump(q):
        return CONTINUITY_W * float(np.abs(q - prev).mean()) if prev is not None else 0.0

    def best_of(cs, min_contrast):
        ok = [(q, c - jump(q)) for q, c in cs]
        ok = [(q, s) for q, s in ok if s >= min_contrast]
        return max(ok, key=lambda t: t[1])[0] if ok else None

    if mode == "border":
        q = best_of(cands, MIN_CONTRAST)
        return (q, "border") if q is not None else (None, "none")

    if mode == "cascade":
        if boxes:
            on = [(q, c) for q, c in cands if screen_support(q, boxes) >= 0.5]
            q = best_of(on, MIN_CONTRAST)
            if q is not None:
                return q, "yolo+border"
        q = best_of(cands, MIN_CONTRAST)
        if q is not None:
            return q, ("border_fallback" if boxes else "border_no_screen")
        return None, "none"

    if mode == "pooled":
        best, best_s, best_sup = None, -1e9, 0.0
        for q, c in cands:
            sup = screen_support(q, boxes)
            need = MIN_CONTRAST_ON_SCREEN if sup >= 0.5 else MIN_CONTRAST
            if c - jump(q) < need:
                continue
            s = c + YOLO_W * sup - jump(q)
            if s > best_s:
                best, best_s, best_sup = q, s, sup
        if best is None:
            return None, "none"
        return best, ("pooled_screen" if best_sup >= 0.5 else "pooled_border_only")

    raise ValueError(f"unknown detector mode {mode!r}")


def refine_corners(gray, q):
    return cv2.cornerSubPix(gray, q.reshape(-1, 1, 2).astype(np.float32).copy(), (5, 5), (-1, -1),
                            (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 30, 0.01)).reshape(4, 2)


def find_border(frame_bgr, prev=None, boxes=None, aspect=None, mode="border"):
    """Find the picture's black border (outer edge) in one frame.
    Returns (4 corners TL,TR,BR,BL or None, how it was decided)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    q, how = choose_border(border_candidates(gray, aspect), prev, boxes, mode)
    return (refine_corners(gray, q) if q is not None else None), how


class ScreenDetector:
    """Pretrained YOLO11n (COCO) boxes for 'tv' (62, i.e. monitors) and 'laptop' (63).
    Runs every `every` frames and reuses the last boxes in between."""

    def __init__(self, weights="yolo11n.pt", every=1, min_conf=0.25):
        try:
            from ultralytics import YOLO
        except ImportError:
            sys.exit("--detector cascade/pooled needs ultralytics: bash setup.sh --extras")
        self.model, self.every, self.min_conf = YOLO(weights), max(1, every), min_conf
        self.last, self.i = [], 0

    def __call__(self, frame):
        if self.i % self.every == 0:
            r = self.model.predict(frame, classes=[62, 63], conf=self.min_conf, verbose=False)[0]
            self.last = [(*b.xyxy[0].tolist(), float(b.conf[0])) for b in r.boxes]
        self.i += 1
        return self.last


def picture_ink(frame_bgr, quad, border_ratio):
    """Fraction of dark pixels inside the picture area (blank frame ~0, Cookie Theft picture ~0.05+)."""
    gray = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2GRAY)
    unit = np.float32([[0, 0], [1, 0], [1, 1], [0, 1]])
    Hq = cv2.getPerspectiveTransform(unit, quad.astype(np.float32))
    b = border_ratio / (1 + 2 * border_ratio)            # border as a fraction of the outer square
    inner = np.float32([[b, b], [1 - b, b], [1 - b, 1 - b], [b, 1 - b]])
    inner = (inner - .5) * 0.85 + .5                     # stay clear of the border itself
    poly = cv2.perspectiveTransform(inner.reshape(-1, 1, 2), Hq).reshape(-1, 2)
    m = np.zeros(gray.shape, np.uint8)
    cv2.fillConvexPoly(m, poly.astype(np.int32), 255)
    vals = gray[m > 0]
    if vals.size == 0:
        return np.nan
    return float((vals < 0.6 * np.median(vals)).mean())


def _edge_crossing(profile):
    """Sub-pixel index where a dark->light profile first crosses halfway between its dark and light levels."""
    dark, light = np.percentile(profile, 5), np.percentile(profile, 95)
    if light - dark < 40:
        return np.nan
    half = (dark + light) / 2
    above = np.where(profile > half)[0]
    above = above[above > np.argmin(profile[:len(profile) // 2])]   # first rise after the dark band
    if not len(above) or above[0] == 0:
        return np.nan
    k = above[0]
    return k - 1 + (half - profile[k - 1]) / max(profile[k] - profile[k - 1], 1e-6)


def estimate_border_ratio(video, size, K=None, D=None, n_frames=80, guess=0.019, progress=True):
    """Border width / picture width, measured from the scene video (for when the presenter log is missing).

    In frames where the border's outer edge is found, the outer quad is warped to a square
    (R x R px) and the border thickness is read on all four sides as the dark->light step from
    the outer edge inwards (median over many scan lines). With outer width W+2b and height H+2b:
        left/right thickness t_x = b/(W+2b)  ->  b/W = t_x / (1 - 2 t_x)
        top/bottom thickness t_y = b/(H+2b)  ->  b/W = t_y / (1 - 2 t_y) * H/W
    Returns (median ratio, per-frame estimates)."""
    W, H = size
    aspect = (W + 2 * guess * W) / (H + 2 * guess * W)
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 1
    und = Undistorter(K, D, (int(cap.get(3)), int(cap.get(4)))) if K is not None else None
    R, depth = 2000, 0.15                     # rectified size; scan the outer 15% of each side
    est = []
    for fi in np.linspace(0, n - 1, min(n_frames * 3, n)).astype(int):
        if len(est) >= n_frames:
            break
        cap.set(cv2.CAP_PROP_POS_FRAMES, int(fi))
        ok, frame = cap.read()
        if not ok:
            continue
        if und is not None:                        # straight edges, so the quad sides are true lines
            frame = und.frame(frame)
        q, _ = find_border(frame, None, None, aspect)
        if q is None:
            continue
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        Hq = cv2.getPerspectiveTransform(q.astype(np.float32), np.float32([[0, 0], [R, 0], [R, R], [0, R]]))
        rect = cv2.warpPerspective(gray, Hq, (R, R), flags=cv2.INTER_LINEAR).astype(np.float32)
        d = int(depth * R)
        lines = slice(int(.2 * R), int(.8 * R), 4)          # middle 60% of each side, away from corners
        sides = {"left": rect[lines, :d], "right": rect[lines, ::-1][:, :d],
                 "top": rect[:d, lines].T, "bottom": rect[::-1, lines][:d].T}
        t = {}
        for s, prof in sides.items():
            xs = [_edge_crossing(p) for p in prof]
            xs = np.array([x for x in xs if np.isfinite(x)])
            if len(xs) > 0.5 * len(prof):
                t[s] = np.median(xs) / R
        rx = [v / (1 - 2 * v) for k, v in t.items() if k in ("left", "right")]
        ry = [v / (1 - 2 * v) * H / W for k, v in t.items() if k in ("top", "bottom")]
        if rx and ry:
            est.append(float(np.median(rx + ry)))
    cap.release()
    est = np.array(est)
    if not len(est):
        sys.exit("Could not measure the border from the video - give --border-ratio by hand.")
    if progress:
        print(f"  border ratio from video: {np.median(est):.4f} "
              f"(IQR {np.percentile(est, 25):.4f}-{np.percentile(est, 75):.4f}, {len(est)} frames)")
    return float(np.median(est)), est


def detect_corners(video, frame_ts, aspect, mode="border", max_gap=6, progress=True, border_ratio=0.02,
                   yolo_every=1, screen_detector=None, K=None, D=None):
    """STEP 1 - corners for every frame (in original, distorted scene px); short gaps are interpolated.
    With K, D the search runs on undistorted frames (recommended for the wide-angle Neon camera).
    Also returns, per frame, how much 'ink' is inside the picture area (is the picture on screen?),
    how the border was decided, and the best YOLO screen confidence."""
    det = None
    if mode in ("cascade", "pooled"):
        det = screen_detector or ScreenDetector(every=yolo_every)
    cap = cv2.VideoCapture(str(video))
    n = len(frame_ts)
    C = np.full((n, 4, 2), np.nan, np.float32)
    ink = np.full(n, np.nan)
    how = np.full(n, "none", dtype=object)
    yconf = np.full(n, np.nan)
    und = None
    if K is not None:
        und = Undistorter(K, D, (int(cap.get(3)), int(cap.get(4))))
    prev = None                                     # last corners, in the search image's coordinates
    i = 0
    while i < n:
        ok, frame = cap.read()
        if not ok:
            break
        img = und.frame(frame) if und is not None else frame
        boxes = det(img) if det is not None else None
        if det is not None:
            yconf[i] = max((b[4] for b in boxes), default=0.0)
        q, how[i] = find_border(img, prev, boxes, aspect, mode)
        if q is not None:
            prev = q
            ink[i] = picture_ink(img, q, border_ratio)
            C[i] = und.distort_points(q) if und is not None else q
        if progress and i % 300 == 0:
            print(f"  step 1: frame {i}/{n}", end="\r")
        i += 1
    cap.release()
    status = np.where(np.isnan(C[:, 0, 0]), "missing", "detected").astype(object)
    # interpolate short gaps
    ok = ~np.isnan(C[:, 0, 0])
    idx = np.arange(n)
    if ok.sum() >= 2:
        gaps = np.split(idx[~ok], np.where(np.diff(idx[~ok]) > 1)[0] + 1)
        for gap in gaps:
            if len(gap) == 0 or len(gap) > max_gap or gap[0] == 0 or gap[-1] == n - 1:
                continue
            a, b = gap[0] - 1, gap[-1] + 1
            if ok[a] and ok[b]:
                for j in gap:
                    t = (j - a) / (b - a)
                    C[j] = (1 - t) * C[a] + t * C[b]
                    status[j] = "interpolated"
    if progress:
        print(f"  step 1: {(status == 'detected').mean():.1%} frames detected, "
              f"{(status == 'interpolated').mean():.1%} interpolated, {(status == 'missing').mean():.1%} missing")
        if mode != "border":
            print("          decided by: " + ", ".join(f"{k} {v}" for k, v in
                                                     pd.Series(how).value_counts().items()))
    return C, status, ink, how, yconf


def label_phases(frame_ts, ink, acc, fix, gaze, min_ink=0.02):
    """Label each fixation / gaze sample: 'calibration' (during a dot), 'picture' (picture on screen)
    or 'blank'. The picture counts as on screen in frames whose ink fraction is above min_ink
    (smoothed over ~0.3 s so single noisy frames don't flip it)."""
    k = 9
    sm = pd.Series(ink).ffill().bfill().rolling(k, center=True, min_periods=1).median().to_numpy()
    pic_on = sm > min_ink

    def phase_at(t_ns):
        if len(acc):
            for r in acc.itertuples():
                if r.t_start_ns <= t_ns <= r.t_end_ns:
                    return r.kind
        i = int(np.clip(np.searchsorted(frame_ts, t_ns), 0, len(frame_ts) - 1))
        return "picture" if pic_on[i] else "blank"

    fix = fix.copy()
    fix["phase"] = [phase_at((a + b) // 2) for a, b in zip(fix.start_ns, fix.end_ns)]
    gaze = gaze.copy()
    i = np.clip(np.searchsorted(frame_ts, gaze.t_ns.to_numpy()), 0, len(frame_ts) - 1)
    gaze["phase"] = np.where(pic_on[i], "picture", "blank")
    if len(acc):
        for r in acc.itertuples():
            gaze.loc[(gaze.t_ns >= r.t_start_ns) & (gaze.t_ns <= r.t_end_ns), "phase"] = r.kind
    on = np.where(pic_on)[0]
    span = (int(frame_ts[on[0]]), int(frame_ts[on[-1]])) if len(on) else (None, None)
    return fix, gaze, span


# ============================================================================ STEP 2: undistort
UNDIST_CRIT = (cv2.TERM_CRITERIA_COUNT | cv2.TERM_CRITERIA_EPS, 100, 1e-10)
# OpenCV's default (5 iterations) is off by up to ~0.9 px halfway out on the wide-angle Neon lens;
# 100 iterations is exact (<0.001 px) everywhere except the extreme fisheye corners.


def undistort_points(pts, K, D):
    """STEP 2 - distorted scene pixels -> undistorted scene pixels (same camera matrix)."""
    pts = np.asarray(pts, np.float64).reshape(-1, 1, 2)
    return cv2.undistortPoints(pts, K, D, R=None, P=K, criteria=UNDIST_CRIT).reshape(-1, 2)


# ============================================================================ STEP 3: homography + mapping
def frame_homographies(C, K, D, outer_tpl):
    """STEP 3a - one homography per frame: undistorted scene px -> picture px."""
    Hs = np.full((len(C), 3, 3), np.nan)
    for i, q in enumerate(C):
        if np.isnan(q[0, 0]):
            continue
        Hs[i] = cv2.getPerspectiveTransform(undistort_points(q, K, D).astype(np.float32), outer_tpl)
    return Hs


def apply_h(H, pts):
    p = np.c_[np.asarray(pts, float).reshape(-1, 2), np.ones(len(np.asarray(pts).reshape(-1, 2)))]
    q = p @ H.T
    return q[:, :2] / q[:, 2:3]


def map_gaze(rec, Hs, size):
    """STEP 3b - every gaze sample and every fixation into picture pixels."""
    K, D, fts = rec["K"], rec["D"], rec["frame_ts"]
    W, H = size
    g = rec["gaze"].copy()
    fi = np.clip(np.searchsorted(fts, g.t_ns.to_numpy()), 0, len(fts) - 1)
    prev_i = np.clip(fi - 1, 0, len(fts) - 1)
    closer_prev = np.abs(fts[prev_i] - g.t_ns.to_numpy()) < np.abs(fts[fi] - g.t_ns.to_numpy())
    fi = np.where(closer_prev, prev_i, fi)
    g["frame"] = fi
    und = undistort_points(g[["x", "y"]].to_numpy(), K, D)
    xy = np.full((len(g), 2), np.nan)
    for f in np.unique(fi):
        if np.isnan(Hs[f, 0, 0]):
            continue
        m = fi == f
        xy[m] = apply_h(Hs[f], und[m])
    g["x_img"], g["y_img"] = xy[:, 0], xy[:, 1]
    g["on_picture"] = (g.x_img >= 0) & (g.x_img < W) & (g.y_img >= 0) & (g.y_img < H)

    fx = rec["fix"].copy()
    if "fixation_id" in g:
        med = g.dropna(subset=["x_img"]).groupby("fixation_id")[["x_img", "y_img"]].median()
        fx = fx.merge(med, left_on="fixation_id", right_index=True, how="left")
    else:
        fx["x_img"] = fx["y_img"] = np.nan
    # fallback: map the fixation's own position with the frame at its midpoint
    miss = fx.x_img.isna()
    if miss.any():
        mid = ((fx.start_ns + fx.end_ns) // 2).to_numpy()
        f_mid = np.clip(np.searchsorted(fts, mid), 0, len(fts) - 1)
        und_f = undistort_points(fx[["x", "y"]].to_numpy(), K, D)
        for k in np.where(miss)[0]:
            Hk = Hs[f_mid[k]]
            if not np.isnan(Hk[0, 0]):
                fx.loc[fx.index[k], ["x_img", "y_img"]] = apply_h(Hk, und_f[k:k + 1])[0]
    fx["on_picture"] = (fx.x_img >= 0) & (fx.x_img < W) & (fx.y_img >= 0) & (fx.y_img < H)
    return g, fx


# ============================================================================ STEP 4: accuracy
def _rays(pts_undist, K):
    p = np.c_[np.asarray(pts_undist, float).reshape(-1, 2), np.ones(len(np.asarray(pts_undist).reshape(-1, 2)))]
    r = p @ np.linalg.inv(K).T
    return r / np.linalg.norm(r, axis=1, keepdims=True)


def angle_deg(a_und, b_und, K):
    ra, rb = _rays(a_und, K), _rays(b_und, K)
    return np.degrees(np.arccos(np.clip((ra * rb).sum(1), -1, 1)))


def red_dot_candidates(bgr, min_area=12, max_area_frac=0.01, min_surround=150):
    """Centres (x, y) of roughly-round saturated red blobs on a light background, largest first.
    The background test rejects red things that are not on the screen (a red mouse logo, the phone's
    record button), which are often bigger than the dot."""
    hsv = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    # hue 150-180 too: on some screens / white balance the dot comes out crimson (hue ~160)
    m = cv2.inRange(hsv, (0, 100, 90), (10, 255, 255)) | cv2.inRange(hsv, (150, 100, 90), (180, 255, 255))
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    max_area = max_area_frac * bgr.shape[0] * bgr.shape[1]
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    H, W = gray.shape
    out = []
    for c in cnts:
        a = cv2.contourArea(c)
        if a < min_area or a > max_area:
            continue
        (cx, cy), r = cv2.minEnclosingCircle(c)
        if a / (np.pi * r * r + 1e-9) < 0.4:  # not round enough (e.g. a red edge)
            continue
        # ring around the blob (1.6 to 3 radii) must be light: the dot is shown on white
        R = int(np.ceil(3 * r)) + 2
        x0, x1, y0, y1 = max(0, int(cx) - R), min(W, int(cx) + R + 1), max(0, int(cy) - R), min(H, int(cy) + R + 1)
        yy, xx = np.mgrid[y0:y1, x0:x1]
        d = np.hypot(xx - cx, yy - cy)
        ring = gray[y0:y1, x0:x1][(d > 1.6 * r + 1) & (d < 3 * r + 2)]
        if ring.size == 0 or np.median(ring) < min_surround:
            continue
        M = cv2.moments(c)
        out.append((a, (M["m10"] / M["m00"], M["m01"] / M["m00"])))
    return [p for a, p in sorted(out, key=lambda t: -t[0])]


def find_red_dot(bgr, min_area=12, max_area_frac=0.01):
    """Centre (x, y) of the largest round red blob on a light background, or None."""
    c = red_dot_candidates(bgr, min_area, max_area_frac)
    return c[0] if c else None


def picture_px_per_degree(Hs, size, K, fts):
    """Picture pixels per degree of visual angle at the picture centre (median over the recording)."""
    W, H = size
    ppd = []
    for i in range(0, len(fts), max(1, len(fts) // 50)):
        if np.isnan(Hs[i, 0, 0]):
            continue
        Hinv = np.linalg.inv(Hs[i])
        c, c2 = apply_h(Hinv, [[W / 2, H / 2]]), apply_h(Hinv, [[W / 2 + 20, H / 2]])
        ppd.append(20 / angle_deg(c, c2, K)[0])
    return float(np.median(ppd)) if ppd else np.nan


def measure_accuracy(rec, Hs, size, gaze_mapped, settle_s=0.3):
    """STEP 4 - find the red dot in each frame, name it by its position on the picture,
    and measure gaze error (degrees) while it is shown. Also returns picture-px per degree."""
    K, D, fts = rec["K"], rec["D"], rec["frame_ts"]
    W, H = size
    cap = cv2.VideoCapture(str(rec["video"]))
    dots = []                                      # (frame, dot_scene_undist, target_name)
    for i in range(len(fts)):
        ok, frame = cap.read()
        if not ok:
            break
        if np.isnan(Hs[i, 0, 0]):
            continue
        cands = red_dot_candidates(frame)
        if not cands:
            continue
        # keep the candidate that lands on a dot position of the picture (other red things don't)
        du = undistort_points(cands, K, D)
        p = apply_h(Hs[i], du) / [W, H]
        best = None
        for k in range(len(cands)):
            name = min(TARGETS, key=lambda n: np.hypot(*(np.array(TARGETS[n]) - p[k])))
            dist = np.hypot(*(np.array(TARGETS[name]) - p[k]))
            if dist < 0.08 and (best is None or dist < best[0]):
                best = (dist, du[k], name)
        if best:
            dots.append((i, best[1], best[2]))
    cap.release()
    ppd = picture_px_per_degree(Hs, size, K, fts)
    if not dots:
        return pd.DataFrame(), ppd

    # group consecutive frames into dot presentations
    pres, cur = [], [dots[0]]
    for d in dots[1:]:
        if d[2] == cur[-1][2] and d[0] - cur[-1][0] <= 5:
            cur.append(d)
        else:
            pres.append(cur); cur = [d]
    pres.append(cur)

    g = gaze_mapped
    und_g = undistort_points(g[["x", "y"]].to_numpy(), K, D)
    rows = []
    for k, p in enumerate(pres):
        f0, f1 = p[0][0], p[-1][0]
        t0 = fts[f0] + settle_s * 1e9
        m = (g.t_ns >= t0) & (g.t_ns <= fts[f1])
        if m.sum() < 5:
            continue
        dot_by_frame = {d[0]: d[1] for d in p}
        frames = g.frame[m].to_numpy()
        have = np.array([f in dot_by_frame for f in frames])
        if have.sum() < 5:
            continue
        dpos = np.array([dot_by_frame[f] for f in frames[have]])
        err = angle_deg(und_g[m.to_numpy()][have], dpos, K)
        rows.append({"presentation": k + 1, "target": p[0][2],
                     "kind": "validation" if p[0][2] in VAL_TARGETS else "calibration",
                     "t_start_ns": int(fts[f0]), "t_end_ns": int(fts[f1]),
                     "error_deg": float(np.median(err)), "n_samples": int(have.sum())})
    acc = pd.DataFrame(rows)
    if len(acc):
        # runs: consecutive presentations of the same kind (a new run when the kind changes or
        # there is a gap of more than 5 s, e.g. calibration, validation, ... validation at the end)
        new_run = (acc.kind != acc.kind.shift()) | ((acc.t_start_ns - acc.t_end_ns.shift()) > 5e9)
        acc.insert(2, "run", new_run.cumsum().astype(int))

    return acc, ppd


# ============================================================================ STEP 4b: gaze correction
def _dot_samples(gaze_mapped, acc, size, settle_s=0.3):
    """Per calibration dot: mapped gaze samples (picture px) and the dot's true position."""
    W, H = size
    out = []
    for r in acc.itertuples():
        m = ((gaze_mapped.t_ns >= r.t_start_ns + settle_s * 1e9) & (gaze_mapped.t_ns <= r.t_end_ns)
             & gaze_mapped.x_img.notna())
        p = gaze_mapped.loc[m, ["x_img", "y_img"]].to_numpy()
        if len(p) >= 5:
            tx, ty = TARGETS[r.target]
            out.append((r.target, p, np.array([tx * W, ty * H])))
    return out


def _fit(kind, dots):
    X = np.vstack([p for _, p, _ in dots])
    Y = np.vstack([np.repeat(t[None], len(p), 0) for _, p, t in dots])
    if kind == "shift":
        d = np.median(Y - X, 0)
        return np.array([[1, 0], [0, 1], d], float)                  # 3x2: [x y 1] @ M
    M, *_ = np.linalg.lstsq(np.c_[X, np.ones(len(X))], Y, rcond=None)
    return M


def apply_correction(xy, M):
    xy = np.asarray(xy, float).reshape(-1, 2)
    return np.c_[xy, np.ones(len(xy))] @ M


def fit_gaze_correction(gaze_mapped, acc, size, ppd, kind="affine", picture_on_ns=None):
    """Fit a correction of mapped gaze (picture px) on the CALIBRATION dots (key C) and measure
    accuracy on the VALIDATION dots (key V), which the fit never saw.

    - calibration run used: the last one before the picture appeared (after any redo)
    - every validation run is scored, raw and corrected; 'start' / 'end' = before / after the picture
    - the correction is applied only if it lowers the validation error (without validation dots:
      the leave-one-calibration-dot-out error)
    - accuracy_deg = error of the gaze as used downstream (corrected if applied), measured on the
      validation dots if there are any, else leave-one-out on the calibration dots; sets the padding
    Assumes the head stays roughly in place relative to the screen (true when seated)."""
    rep = {"method": kind, "applied": False, "accuracy_deg": None, "accuracy_source": None}
    if not len(acc) or not np.isfinite(ppd):
        rep["reason"] = "no calibration dots found"
        return None, rep

    def err(p, t):
        return float(np.median(np.hypot(*(p - t).T)) / ppd)

    def med(d):
        return round(float(np.median(list(d.values()))), 3) if d else None

    cal = acc[acc.kind == "calibration"]
    before = cal[cal.t_end_ns < picture_on_ns] if picture_on_ns else cal
    use = before if len(before) else cal
    if len(use):
        use = cal[cal.run == use.run.iloc[-1]]
    dots = _dot_samples(gaze_mapped, use, size)
    need = 3 if kind == "affine" else 2
    raw = {n: err(p, t) for n, p, t in dots}
    rep.update({"calibration_run": int(use.run.iloc[0]) if len(use) else None,
                "calibration_raw_deg": {k: round(v, 3) for k, v in raw.items()},
                "calibration_raw_median_deg": med(raw)})

    M, loo = None, {}
    if kind != "none" and len(dots) > need:
        for i, (n, p, t) in enumerate(dots):
            loo[n] = err(apply_correction(p, _fit(kind, dots[:i] + dots[i + 1:])), t)
        M = _fit(kind, dots)
        rep.update({"calibration_loo_deg": {k: round(v, 3) for k, v in loo.items()},
                    "calibration_loo_median_deg": med(loo), "matrix_3x2": np.round(M, 6).tolist()})
    elif kind != "none":
        rep["reason"] = f"only {len(dots)} usable calibration dots"

    # validation runs
    val = acc[acc.kind == "validation"]
    runs, v_raw_all, v_cor_all = [], [], []
    for run_id, grp in val.groupby("run"):
        vd = _dot_samples(gaze_mapped, grp, size)
        if not vd:
            continue
        r_raw = {n: err(p, t) for n, p, t in vd}
        r_cor = {n: err(apply_correction(p, M), t) for n, p, t in vd} if M is not None else {}
        when = ("start" if picture_on_ns and grp.t_end_ns.max() < picture_on_ns else
                "end" if picture_on_ns else f"run{run_id}")
        runs.append({"run": int(run_id), "when": when, "raw_deg": {k: round(v, 3) for k, v in r_raw.items()},
                     "raw_median_deg": med(r_raw), "corrected_deg": {k: round(v, 3) for k, v in r_cor.items()},
                     "corrected_median_deg": med(r_cor)})
        v_raw_all += list(r_raw.values()); v_cor_all += list(r_cor.values())
    rep["validation_runs"] = runs

    # apply?  judged on validation if available, else leave-one-out
    if M is not None:
        if v_raw_all:
            better = np.mean(v_cor_all) < np.mean(v_raw_all)
            rep["decided_on"] = "validation"
        else:
            better = np.mean(list(loo.values())) < np.mean(list(raw.values()))
            rep["decided_on"] = "calibration_leave_one_out"
        if better:
            rep["applied"] = True
        else:
            rep["reason"] = f"correction did not lower the {rep['decided_on']} error"
    Mu = M if rep["applied"] else None

    # accuracy of the gaze as used downstream
    if v_raw_all:
        rep["accuracy_deg"] = round(float(np.median(v_cor_all if Mu is not None else v_raw_all)), 3)
        rep["accuracy_source"] = "validation" + ("_corrected" if Mu is not None else "_raw")
    elif raw:
        rep["accuracy_deg"] = med(loo) if Mu is not None else med(raw)
        rep["accuracy_source"] = "calibration_leave_one_out" if Mu is not None else "calibration_raw"

    # slippage: validation before vs after the picture
    key = "corrected_median_deg" if Mu is not None else "raw_median_deg"
    st = [r[key] for r in runs if r["when"] == "start" and r[key] is not None]
    en = [r[key] for r in runs if r["when"] == "end" and r[key] is not None]
    if st and en:
        rep["drift_deg"] = round(en[-1] - st[-1], 3)
    return Mu, rep


# ============================================================================ STEP 5: AOIs
def load_masks(folder):
    return {Path(f).stem: cv2.imread(f, cv2.IMREAD_GRAYSCALE) > 127 for f in sorted(glob.glob(f"{folder}/*.png"))}


def ciu_membership(masks23_folder, objects):
    """{object AOI: [23-CIU names that contain it]} from composite_definitions.json
    (e.g. Boy -> Boy, Boy taking-stealing, Boy or stool falling, ...). 'whole picture' CIUs
    (Kitchen) are left out here: they come from the mask hit test."""
    p = Path(masks23_folder) / "composite_definitions.json"
    comp = json.loads(p.read_text()) if p.exists() else {}
    member = {o: [o] for o in objects}
    for ciu, parts in comp.items():
        if "+" not in parts:
            continue
        for o in (s.strip() for s in parts.split("+")):
            if o in member:
                member[o].append(ciu)
    return member


def assign_aois(fix, masks15, pad_px, masks23=None, ciu_members=None):
    """STEP 5 - one object AOI per fixation (smallest AOI wins on overlap; within pad_px of an
    AOI also counts), plus every 23-CIU label it falls in if masks23 is given.
    23-CIU labels = CIUs whose mask contains the fixation, plus every CIU that contains the
    assigned object (ciu_members), so a fixation given an object through the padding gets
    the same CIUs as one landing on the object itself."""
    names = sorted(masks15, key=lambda n: masks15[n].sum())          # smallest first
    H, W = next(iter(masks15.values())).shape
    pad = int(round(pad_px)) if np.isfinite(pad_px) else 0
    # distance from each pixel to each AOI (for padding)
    dist = {n: cv2.distanceTransform((~masks15[n]).astype(np.uint8), cv2.DIST_L2, 5) for n in names}
    labels, dists = [], []
    for x, y in fix[["x_img", "y_img"]].to_numpy():
        if not (np.isfinite(x) and 0 <= x < W and 0 <= y < H):
            labels.append("off_picture" if np.isfinite(x) else "unmapped"); dists.append(np.nan); continue
        xi, yi = int(x), int(y)
        hit = next((n for n in names if masks15[n][yi, xi]), None)
        if hit:
            labels.append(hit); dists.append(0.0); continue
        near = min(names, key=lambda n: dist[n][yi, xi])
        d = float(dist[near][yi, xi])
        labels.append(near if d <= pad else "Kitchen_background"); dists.append(d)
    out = fix.copy()
    out["aoi"] = labels
    out["dist_to_aoi_px"] = dists
    if masks23:
        members = {o: [n for n in v if n in masks23] for o, v in (ciu_members or {}).items()}

        def multi(x, y, obj):
            if not (np.isfinite(x) and 0 <= x < W and 0 <= y < H):
                return ""
            got = {n for n, m in masks23.items() if m[int(y), int(x)]} | set(members.get(obj, []))
            return ";".join(n for n in masks23 if n in got)          # stable (alphabetical) order
        out["ciu23"] = [multi(x, y, o) for (x, y), o in zip(fix[["x_img", "y_img"]].to_numpy(), labels)]
        out["ciu23_by_padding"] = [";".join(n for n in members.get(o, []) if not masks23[n][int(y), int(x)])
                                   if np.isfinite(x) and 0 <= x < W and 0 <= y < H else ""
                                   for (x, y), o in zip(fix[["x_img", "y_img"]].to_numpy(), labels)]
    return out


# ============================================================================ QA outputs
def draw_fixations(template_png, masks15, fx, path):
    img = cv2.imread(str(template_png))
    over = img.copy()
    rng = np.random.default_rng(1)
    for n, m in masks15.items():
        over[m] = (0.5 * over[m] + 0.5 * rng.integers(80, 255, 3)).astype(np.uint8)
    img = cv2.addWeighted(img, 0.5, over, 0.5, 0)
    pts = fx.dropna(subset=["x_img"])
    pts = pts[pts.on_picture]
    prev = None
    for k, r in enumerate(pts.itertuples()):
        p = (int(r.x_img), int(r.y_img))
        if prev:
            cv2.line(img, prev, p, (90, 90, 90), 1, cv2.LINE_AA)
        rad = int(np.clip(r.duration_ms / 40, 3, 18))
        cv2.circle(img, p, rad, (0, 0, 200), 2, cv2.LINE_AA)
        cv2.putText(img, str(k + 1), (p[0] + rad, p[1] - rad), cv2.FONT_HERSHEY_SIMPLEX, 0.35, (0, 0, 0), 1)
        prev = p
    cv2.imwrite(str(path), img)


def write_qa_video(rec, C, status, path, every=1):
    cap = cv2.VideoCapture(str(rec["video"]))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30
    w, h = int(cap.get(3)), int(cap.get(4))
    vw = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps / every, (w // 2, h // 2))
    g = rec["gaze"]
    fts = rec["frame_ts"]
    gi = np.clip(np.searchsorted(g.t_ns.to_numpy(), fts), 0, len(g) - 1)
    for i in range(len(fts)):
        ok, f = cap.read()
        if not ok:
            break
        if i % every:
            continue
        if not np.isnan(C[i, 0, 0]):
            col = (0, 200, 0) if status[i] == "detected" else (0, 200, 255)
            cv2.polylines(f, [C[i].astype(np.int32)], True, col, 3)
        cv2.circle(f, (int(g.x.iloc[gi[i]]), int(g.y.iloc[gi[i]])), 20, (0, 0, 255), 3)
        vw.write(cv2.resize(f, (w // 2, h // 2)))
    vw.release(); cap.release()


# ============================================================================ run all
def pipeline_version():
    """git commit of the code that produced the results (+ '-modified' if there are uncommitted changes)."""
    import subprocess
    here = Path(__file__).resolve().parent
    try:
        h = subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=here, capture_output=True,
                           text=True, check=True).stdout.strip()
        dirty = subprocess.run(["git", "status", "--porcelain", "--", "."], cwd=here,
                               capture_output=True, text=True).stdout.strip()
        return h + ("-modified" if dirty else "")
    except Exception:
        return "unknown"


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--template", required=True, help="aoi_template folder (cookie_theft.png + masks/)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", help="presenter log CSV (gives the border size)")
    ap.add_argument("--border-ratio", type=float, help="border width / picture width on screen (if no --log)")
    ap.add_argument("--masks23", help="folder with the 23-CIU masks")
    ap.add_argument("--pad-deg", type=float, default=None,
                    help="AOI padding in degrees (default: the median calibration error, capped at 2)")
    ap.add_argument("--detector", choices=["border", "cascade", "pooled"], default="border",
                    help="how to find the picture: border only (default); cascade = YOLO screen box first, "
                         "whole-frame border search as fallback; pooled = border contrast and YOLO evidence "
                         "combined into one score per candidate")
    ap.add_argument("--correct", choices=["affine", "shift", "none"], default="affine",
                    help="post-hoc gaze correction fitted to the 5 calibration dots in the recording "
                         "(default affine; applied only if it lowers the leave-one-dot-out error)")
    ap.add_argument("--yolo", action="store_true", help="old name for --detector cascade")
    ap.add_argument("--yolo-every", type=int, default=1,
                    help="run YOLO every N frames and reuse its boxes in between (faster; default 1)")
    ap.add_argument("--qa-video", action="store_true")
    a = ap.parse_args()
    if a.yolo and a.detector == "border":
        a.detector = "cascade"

    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    tpl = Path(a.template)
    template_png = tpl / "cookie_theft.png"
    print("Loading recording ...")
    rec = load_recording(a.rec)
    ratio_source = "log" if a.log else "given"
    if a.log is None and a.border_ratio is None:
        print("No presenter log: measuring the border width from the scene video")
        size0 = cv2.imread(str(template_png)).shape[1::-1]
        a.border_ratio, _ = estimate_border_ratio(rec["video"], size0, rec["K"], rec["D"])
        ratio_source = "measured_from_video"
    outer, size, ratio = template_outer_corners(template_png, a.log, a.border_ratio)
    aspect = (size[0] + 2 * ratio * size[0]) / (size[1] + 2 * ratio * size[0])

    print(f"STEP 1  detecting the border in every frame (detector: {a.detector})")
    C, status, ink, how, yconf = detect_corners(rec["video"], rec["frame_ts"], aspect, mode=a.detector,
                                                border_ratio=ratio, yolo_every=a.yolo_every,
                                                K=rec["K"], D=rec["D"])
    pd.DataFrame({"frame": np.arange(len(C)), "timestamp_ns": rec["frame_ts"][:len(C)], "status": status,
                  "decided_by": how, "yolo_screen_conf": yconf, "picture_ink": ink,
                  **{f"{c}_{xy}": C[:, k, j] for k, c in enumerate(["tl", "tr", "br", "bl"])
                     for j, xy in enumerate("xy")}}).to_csv(out / "corners.csv", index=False)

    print("STEP 2+3  undistorting and mapping gaze onto the picture")
    Hs = frame_homographies(C, rec["K"], rec["D"], outer)
    gm, fm = map_gaze(rec, Hs, size)

    print("STEP 4  accuracy at the calibration (C) and validation (V) dots, raw")
    acc, ppd = measure_accuracy(rec, Hs, size, gm)
    fm, gm, span = label_phases(rec["frame_ts"], ink, acc, fm, gm)
    acc.to_csv(out / "accuracy.csv", index=False)
    if len(acc):
        for r in acc.itertuples():
            print(f"    #{r.presentation} {r.kind:<11} {r.target:<15} {r.error_deg:.2f} deg  ({r.n_samples} samples)")
    else:
        print("    no calibration dots found")
    cal_acc = acc[acc.kind == "calibration"] if len(acc) else acc
    med_err = float(cal_acc.error_deg.median()) if len(cal_acc) else np.nan

    print(f"STEP 4b gaze correction ({a.correct})")
    M, corr = fit_gaze_correction(gm, acc, size, ppd, a.correct, span[0])
    W_, H_ = size
    for df in (gm, fm):
        df["x_img_raw"], df["y_img_raw"] = df["x_img"], df["y_img"]
        if M is not None:
            df[["x_img", "y_img"]] = apply_correction(df[["x_img_raw", "y_img_raw"]].to_numpy(), M)
            df["on_picture"] = (df.x_img >= 0) & (df.x_img < W_) & (df.y_img >= 0) & (df.y_img < H_)
    for vr in corr.get("validation_runs", []):
        c = f" -> corrected {vr['corrected_median_deg']:.2f}" if vr["corrected_median_deg"] is not None else ""
        print(f"    validation ({vr['when']}): raw {vr['raw_median_deg']:.2f} deg{c}")
    if M is not None:
        print(f"    correction applied (judged on {corr['decided_on'].replace('_', ' ')})")
    elif a.correct != "none":
        print(f"    correction not applied: {corr.get('reason')}")
    if corr.get("drift_deg") is not None:
        print(f"    start -> end validation: {corr['drift_deg']:+.2f} deg"
              + ("   <-- glasses may have slipped" if corr["drift_deg"] > 0.5 else ""))
    if corr["accuracy_deg"] is not None:
        med_err = corr["accuracy_deg"]            # padding from the accuracy of the gaze as used
        print(f"    accuracy used for padding: {med_err:.2f} deg ({corr['accuracy_source'].replace('_', ' ')})")
    (out / "gaze_correction.json").write_text(json.dumps(corr, indent=2))
    gm.to_csv(out / "gaze_mapped.csv", index=False)
    fm.to_csv(out / "fixations_mapped.csv", index=False)
    pad_deg = a.pad_deg if a.pad_deg is not None else (min(med_err, 2.0) if np.isfinite(med_err) else 1.0)
    pad_px = pad_deg * ppd if np.isfinite(ppd) else 0

    print(f"STEP 5  AOIs (padding {pad_deg:.2f} deg = {pad_px:.0f} picture px)")
    m15 = load_masks(tpl / "masks")
    m23 = load_masks(a.masks23) if a.masks23 else None
    pic = fm[fm.phase == "picture"].reset_index(drop=True)
    members = ciu_membership(a.masks23, m15) if a.masks23 else None
    fa = assign_aois(pic, m15, pad_px, m23, members)
    fa.insert(0, "order", np.arange(1, len(fa) + 1))
    fa.to_csv(out / "fixations_aoi.csv", index=False)
    draw_fixations(template_png, m15, pic, out / "fixations_on_template.png")
    if a.qa_video:
        write_qa_video(rec, C, status, out / "qa_border_gaze.mp4")

    summary = {
        "pipeline_version": pipeline_version(),
        "frames": int(len(C)),
        "detected_pct": round(100 * float((status == "detected").mean()), 1),
        "interpolated_pct": round(100 * float((status == "interpolated").mean()), 1),
        "missing_pct": round(100 * float((status == "missing").mean()), 1),
        "detector": a.detector,
        "decided_by": pd.Series(how).value_counts().to_dict(),
        "border_ratio": ratio, "border_ratio_source": ratio_source,
        "picture_px_per_degree": round(ppd, 2) if np.isfinite(ppd) else None,
        "accuracy_median_deg": round(float(cal_acc.error_deg.median()), 3) if len(cal_acc) else None,
        "gaze_correction": corr["method"] if corr["applied"] else "none",
        "accuracy_deg": corr["accuracy_deg"], "accuracy_source": corr["accuracy_source"],
        "validation_runs": {vr["when"]: vr["corrected_median_deg"] if corr["applied"] else vr["raw_median_deg"]
                            for vr in corr.get("validation_runs", [])},
        "drift_deg": corr.get("drift_deg"),
        "aoi_padding_deg": round(pad_deg, 2), "aoi_padding_px": round(float(pad_px), 1),
        "picture_on_ns": span[0], "picture_off_ns": span[1],
        "picture_viewing_s": round((span[1] - span[0]) / 1e9, 2) if span[0] else None,
        "fixations_total": int(len(fm)),
        "fixations_by_phase": fm.phase.value_counts().to_dict(),
        "picture_fixations": int(len(fa)), "picture_fixations_on_picture": int(fa.on_picture.sum()),
        "aoi_counts": fa.aoi.value_counts().to_dict(),
    }
    (out / "summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    print(f"\nDone -> {out.resolve()}")


if __name__ == "__main__":
    main()
