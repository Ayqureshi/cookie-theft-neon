"""
pipeline_demo.py - a click-through presentation of the whole pipeline on one participant.

    python tools/pipeline_demo.py --rec data/P01 --results results/P01

Builds ONE self-contained page, results/<PID>/demo.html (all images inside it, works offline on
any computer), and opens it in the browser. Next / Back or the arrow keys walk through 8 chapters:

    overview -> find the picture -> onto the picture -> accuracy and correction -> objects ->
    speech -> graphs -> explore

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
    """No-op: captions are shown by the page under each image, not burned into it."""
    return img


def side_by_side(a, b, la="", lb="", h=620, gap=20):
    """Two images at the same height, each with its heading drawn AFTER resizing (stays readable)."""
    def fit(x):
        return cv2.resize(x, (int(x.shape[1] * h / x.shape[0]), h), interpolation=cv2.INTER_AREA)
    a, b = fit(a), fit(b)                     # labels go in the page caption
    return np.hstack([a, np.full((h, gap, 3), (20, 15, 12), np.uint8), b])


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


# ============================================================================ chapter builder
class Book:
    """Chapters -> steps -> views. Images are stored once and referenced by id."""

    def __init__(self):
        self.imgs, self.stages = {}, []

    def img(self, im, max_w=1250, q=78):
        k = f"i{len(self.imgs)}"
        self.imgs[k] = jpg(im, max_w, q)
        return k

    def stage(self, key, tab, title, intro, frames=None, faq=None):
        st = {"key": key, "tab": tab, "title": title, "intro": intro, "frames": frames, "subs": [], "faq": faq or []}
        self.stages.append(st)
        return st

    @staticmethod
    def sub(st, title, text, views, *, stats=None, tech=None, code=None, big=None):
        """views: list of dicts with label + one of img / pf (one image per frame) / html, and an
        optional cap (caption) and npf (note per frame)."""
        st["subs"].append({"title": title, "text": text, "views": views, "stats": stats or [],
                           "tech": tech, "code": code, "big": big})

    def write(self, path, title):
        data = json.dumps({"imgs": self.imgs, "stages": self.stages}).replace("</", "<\\/")
        Path(path).write_text(PAGE.replace("%%TITLE%%", esc(title)).replace("%%DATA%%", data), encoding="utf-8")


def V(label, *, img=None, pf=None, html_=None, cap="", npf=None):
    return {"label": label, "img": img, "pf": pf, "html": html_, "cap": cap, "npf": npf}


def code(caption, where, *parts):
    body = "\n    ...\n".join(snip(*pt) for pt in parts)
    return (f'<div class="codecap"><b>{esc(caption)}</b><span>{esc(where)}</span></div>'
            f'<pre class="codeblock">{highlight(body)}</pre>')


# ---------------------------------------------------------------- image renderers
def quads_info(d, frame_idx):
    """Border-search internals for one frame: undistorted image, threshold, all quads with
    aspect and contrast, the chosen one."""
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
    """Small label above a quad, sized to the image so it stays readable after scaling down."""
    k = img.shape[1] / 1100
    x, y = q[:, 0].min(), q[:, 1].min()
    text(img, s, (int(x), int(max(40 * k, y - 16 * k))), 1.0 * k, col, max(3, int(2.5 * k)))


def stage1_images(book, d, fidx):
    per = {k: [] for k in "abcef"}
    notes = {k: [] for k in "ef"}
    for i in fidx:
        img, gray, blk, info, best = quads_info(d, i)
        per["a"].append(book.img(d.frames.get(i)))
        per["b"].append(book.img(img))
        per["c"].append(book.img(cv2.cvtColor(blk, cv2.COLOR_GRAY2BGR)))
        v, lines = img.copy(), []
        for k, it in enumerate(info):
            col = (0, 165, 255) if it["shape_ok"] else (150, 150, 150)
            cv2.polylines(v, [it["q"].astype(np.int32)], True, col, 6, cv2.LINE_AA)
            label_quad(v, it["q"], f"#{k + 1}  {it['asp']:.2f}", col)
            lines.append(f"#{k + 1}: width/height {it['asp']:.2f} → {'kept' if it['shape_ok'] else 'rejected'}")
        per["e"].append(book.img(v))
        notes["e"].append(f"Expected {d.aspect:.2f} (±25%: {0.75 * d.aspect:.2f}–{1.25 * d.aspect:.2f})<br>" + "<br>".join(lines))
        v, lines = img.copy(), []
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
            win = best is not None and np.allclose(q, best)
            if win:
                cv2.polylines(v, [q.astype(np.int32)], True, (0, 200, 0), 8, cv2.LINE_AA)
            label_quad(v, q, f"#{k + 1}  {it['con']:.0f}", (0, 140, 0) if win else (40, 40, 40))
            lines.append(f"#{k + 1}: outside − inside = <b>{it['con']:.0f}</b> "
                         f"({'≥' if it['con'] >= npl.MIN_CONTRAST else '<'} {npl.MIN_CONTRAST}){' → <b>chosen</b>' if win else ''}")
        per["f"].append(book.img(v))
        notes["f"].append("<br>".join(lines) if lines else "No candidate with the right shape → frame marked missing.")
    return per, notes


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
    return f


def corners_frame(d, i):
    f = d.frames.get(i).copy()
    if d.C is not None and not np.isnan(d.C[i, 0, 0]):
        cv2.polylines(f, [d.C[i].astype(np.int32)], True, (0, 200, 0), 3, cv2.LINE_AA)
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
    gp = (f"Gaze: video ({g.x:.0f}, {g.y:.0f}) → picture ({g.x_img_raw:.0f}, {g.y_img_raw:.0f})"
          if g is not None and pd.notna(g.get("x_img_raw", np.nan)) else "")
    return f'H for frame {i}<table class="mat">{rows}</table>{gp}'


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
    return img


def loo_images(d):
    """Leave-one-out: for each calibration dot, the correction fitted on the OTHER dots."""
    cal = d.acc[d.acc.kind == "calibration"] if "kind" in d.acc else d.acc
    dots = npl._dot_samples(d.gm.assign(x_img=d.gm.x_img_raw, y_img=d.gm.y_img_raw), cal, (d.W, d.H))
    out = []
    if len(dots) < 4:
        return out
    s = 2
    shown = set()
    for i, (name, p, t) in enumerate(dots):
        if name in shown:                      # calibration shown twice: one view per dot position
            continue
        shown.add(name)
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
        out.append((name, img, e0, e1, len(dots) - 1))
    return out


def affine_text(M):
    if M is None:
        return "No correction fitted."
    A = np.array(M)[:2].T
    tvec = np.array(M)[2]
    sx, sy = np.linalg.norm(A[:, 0]), np.linalg.norm(A[:, 1])
    rot = np.degrees(np.arctan2(A[1, 0], A[0, 0]))
    return (f"Fitted: shift {tvec[0]:+.0f}, {tvec[1]:+.0f} px · scale ×{sx:.3f} (x), ×{sy:.3f} (y) · "
            f"rotation {rot:+.2f}°.")


def label_change_image(d):
    s = 2
    img = cv2.resize(faded(d.tpl, 0.4), None, fx=s, fy=s, interpolation=cv2.INTER_CUBIC)
    fa = d.fa.dropna(subset=["x_img", "x_img_raw"])
    raw = npl.assign_aois(fa.assign(x_img=fa.x_img_raw, y_img=fa.y_img_raw), d.masks, d.pad_px)
    changed = raw.aoi.to_numpy() != fa.aoi.to_numpy()
    for (r, ch) in zip(fa.itertuples(), changed):
        a, b = (int(r.x_img_raw * s), int(r.y_img_raw * s)), (int(r.x_img * s), int(r.y_img * s))
        cv2.arrowedLine(img, a, b, (60, 60, 230) if ch else (170, 170, 170), 2 if ch else 1, cv2.LINE_AA, tipLength=0.3)
    pairs = pd.Series([f"{x} → {y}" for x, y, c in zip(raw.aoi, fa.aoi, changed) if c]).value_counts().head(4)
    return img, int(changed.sum()), len(fa), pairs


def overlap_image(d):
    stack = np.zeros((d.H, d.W), np.int32)
    for m in d.masks.values():
        stack += m
    img = faded(d.tpl, 0.4)
    for n, m in d.masks.items():
        mask_outline(img, m, colour(n), 2)
    ov = stack > 1
    img[ov] = (0.4 * img[ov] + 0.6 * np.array([60, 60, 220])).astype(np.uint8)
    return cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), float(ov.mean())


def winner_map(d):
    objs = sorted(d.masks, key=lambda n: d.masks[n].sum())
    img = faded(d.tpl, 0.5).astype(np.float32)
    for n in reversed(objs):                                  # smallest painted last = wins
        m = d.masks[n]
        img[m] = 0.45 * img[m] + 0.55 * np.array(colour(n), np.float32)
    return cv2.resize(img.astype(np.uint8), None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)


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
    return cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC), float(zone.mean())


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
        out.append((n, parts, cv2.resize(img, None, fx=2, fy=2, interpolation=cv2.INTER_CUBIC)))
    return out


# ---------------------------------------------------------------- charts (SVG, styled by the page)
def _ticks(T, width=1000, every=None):
    every = every or (10 if T <= 90 else 30 if T <= 300 else 60)
    return "".join(f'<span style="left:{s / T * 100:.2f}%">{s} s</span>' for s in range(0, int(T) + 1, every))


def chart_status(d):
    st = d.corners.status.to_numpy()
    n = len(st)
    T = d.t_of(n - 1)
    rects, k = [], 0
    while k < n:
        j = k
        while j + 1 < n and st[j + 1] == st[k]:
            j += 1
        rects.append(f'<rect class="s-{esc(st[k])}" x="{k / n * 1000:.2f}" y="0" width="{max((j - k + 1) / n * 1000, 0.6):.2f}" height="40"/>')
        k = j + 1
    keys = "".join(f'<span class="k s-{s}"><i></i>{s} <b>{np.mean(st == s) * 100:.1f}%</b></span>'
                   for s in ("detected", "interpolated", "missing"))
    return (f'<div class="chart"><h4>Picture border, frame by frame</h4>'
            f'<svg viewBox="0 0 1000 40" preserveAspectRatio="none" class="band">{"".join(rects)}</svg>'
            f'<div class="ticks">{_ticks(T)}</div><div class="keys">{keys}</div></div>')


def chart_ink(d):
    ink = d.corners.picture_ink.to_numpy(dtype=float)
    sm = pd.Series(ink).ffill().bfill().rolling(9, center=True, min_periods=1).median().to_numpy()
    n = len(ink)
    T = d.t_of(n - 1)
    top = max(np.nanmax(sm), 0.03) * 1.1
    Y = lambda v: 220 - min(v / top, 1) * 170                                      # noqa: E731
    step = max(1, n // 700)
    pts = " ".join(f"{k / n * 1000:.1f},{Y(v):.1f}" for k, v in list(enumerate(sm))[::step] if np.isfinite(v))
    t0 = d.rec["frame_ts"][0]
    span = (d.rec["frame_ts"][-1] - t0) or 1
    band = []
    for r in d.fm.itertuples():
        x0 = (r.start_ns - t0) / span * 1000
        band.append(f'<rect class="p-{esc(r.phase)}" x="{x0:.1f}" y="0" width="{max((r.end_ns - r.start_ns) / span * 1000, 0.8):.1f}" height="26"/>')
    thr = Y(0.02)
    keys = "".join(f'<span class="k p-{p}"><i></i>{p} <b>{c}</b></span>' for p, c in d.fm.phase.value_counts().items())
    return (f'<div class="chart"><h4>Fixations by phase, and the drawing detected inside the border</h4>'
            f'<svg viewBox="0 0 1000 226" preserveAspectRatio="none" class="ink">{"".join(band)}'
            f'<line class="thr" x1="0" x2="1000" y1="{thr:.1f}" y2="{thr:.1f}"/>'
            f'<polyline class="curve" points="{pts}"/></svg>'
            f'<div class="ticks">{_ticks(T)}</div><div class="keys">{keys}<span class="k thr"><i></i>picture-on threshold</span></div></div>')


def chart_evs(d):
    mn = d.mentions
    v = mn.eye_voice_span_ms.dropna().to_numpy() if mn is not None else np.array([])
    if not len(v):
        return '<div class="chart"><p class="muted">No eye-voice spans in this recording.</p></div>'
    bins = np.arange(0, 5001, 250)
    h, _ = np.histogram(v, bins)
    mx = max(h.max(), 1)
    bars = "".join(f'<rect x="{k * 50 + 4}" y="{200 - c / mx * 180:.1f}" width="42" height="{c / mx * 180:.1f}" rx="4"/>'
                   + (f'<text x="{k * 50 + 25}" y="{192 - c / mx * 180:.1f}">{c}</text>' if c else "")
                   for k, c in enumerate(h))
    med = float(np.median(v))
    xm = med / 5000 * 1000
    ticks = "".join(f'<span style="left:{s / 5 * 100:.0f}%">{s} s</span>' for s in range(6))
    return (f'<div class="chart"><h4>Last look at the object → naming it</h4>'
            f'<svg viewBox="0 0 1000 206" preserveAspectRatio="none" class="hist">{bars}'
            f'<line class="med" x1="{xm:.1f}" x2="{xm:.1f}" y1="0" y2="206"/></svg>'
            f'<div class="ticks">{ticks}</div><div class="keys"><span class="k med"><i></i>median <b>{med:.0f} ms</b></span>'
            f'<span class="k"><b>{len(v)}</b> spans</span></div></div>')


def chips(seq, limit=60):
    out = "".join(f'<span class="chip" style="--c:rgb{colour(n)[::-1]}">{esc(n)}</span>' for n in seq[:limit])
    return out + (f'<span class="more">+{len(seq) - limit}</span>' if len(seq) > limit else "")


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
        elif p_on and not (p_on <= on <= p_off):
            parts.append(f'<span class="dim">{esc(r.word)}</span>')
        else:
            parts.append(esc(r.word))
    imgs = "".join(f'<img src="{jpg(st.s8(j)[0], 900, 74)}"{" hidden" if j else ""} alt="mention {j + 1}">'
                   for j in range(len(mn)))
    return " ".join(parts), imgs


# ============================================================================ the chapters
def build(d, out):
    st, sm, B = Steps(d), d.summ, Book()
    corr, fa, mn = d.corr, d.fa, d.mentions
    f = d.feats.iloc[0] if d.feats is not None and len(d.feats) else {}
    getf = lambda k: f.get(k, np.nan) if hasattr(f, "get") else np.nan          # noqa: E731
    pid = d.res.name
    fidx = picture_frames(d, 8)
    frames = {"labels": [f"{d.t_of(i):.0f} s" for i in fidx],
              "thumbs": [B.img(cv2.resize(d.frames.get(i), (240, 180)), 240, 72) for i in fidx]}
    mid = fidx[len(fidx) // 2]
    acc_deg = fmt(sm.get("accuracy_deg"))
    has_acc = d.acc is not None and len(d.acc) > 0
    print("  overview + picture ...")

    # ================================================================ overview
    chapters = [("Find the picture", "border detection in an undistorted head-camera video"),
                ("Onto the picture", "per-frame homography, phases from the video"),
                ("Accuracy", "dot error, affine correction scored on unseen dots"),
                ("Objects", "15 AOIs, 23 CIUs, padding = measured accuracy"),
                ("Speech", "Whisper words on the gaze clock, eye-voice span"),
                ("Graphs", "spatio-semantic graphs from looking and from naming")]
    flow = "".join(f'<button class="fl" data-go="{k + 1}"><em>{k + 1:02d}</em><b>{t}</b><span>{x}</span></button>'
                   for k, (t, x) in enumerate(chapters))
    S = B.stage("start", "Overview", "Overview",
                f"From a head-mounted recording to what was looked at, in order, and whether it was named. "
                f"Recording <b>{esc(pid)}</b>.",
                frames,
                faq=[("Why mobile rather than screen-based eye tracking?",
                      "Head and speech stay natural, as in a clinic. The cost is that the picture must first be found "
                      "in a moving head-camera video – chapters 1 and 2."),
                     ("Processing time?", "A few minutes per participant on a laptop, one double-click.")])
    B.sub(S, "The recording at a glance",
          "Neon gives gaze in a moving scene video. Everything downstream turns that into fixations on the "
          "850 × 612 picture, object labels, and their relation to speech.",
          [V("Chapters", html_=f'<div class="flow">{flow}</div>'),
           V("Input", pf=[B.img(st.s0(i)[0]) for i in fidx], cap="Scene camera frame · red circle = Neon gaze"),
           V("Output", img=B.img(aoi_overview(d)), cap="Every picture fixation, coloured by the object it was assigned to")],
          stats=[("Recording", f"{d.t_of(len(d.rec['frame_ts']) - 1):.0f} s"),
                 ("Picture found", f"{fmt(sm.get('detected_pct'), '{:.1f}')}%"),
                 ("Accuracy", f"{acc_deg}°"), ("Picture fixations", f"{sm.get('picture_fixations', '–')}"),
                 ("Objects named", f"{len(mn) if mn is not None else '–'}"),
                 ("Looked just before", f"{fmt(getf('speech_looked_before_pct'), '{:.0f}')}%")])

    # ================================================================ 1 find the picture
    per, notes = stage1_images(B, d, fidx)
    S = B.stage("find", "Find", "Find the picture",
                "The head moves, so the picture is somewhere else in every frame. Its thick black border is what "
                "gets tracked.", frames,
                faq=[("Why a border instead of fiducial markers?",
                      "It is part of the stimulus, needs nothing stuck to the screen, and its four corners are exactly "
                      "what the homography needs."),
                     ("Would YOLO help?",
                      "It's available (--detector cascade/pooled). Here the misses are motion blur and camera start-up, "
                      "with no quadrilateral at all, so it can't recover them.")])
    B.sub(S, "Undo the lens distortion",
          "The scene camera is wide-angle, so straight edges bow. On raw frames the border was found in 8% of "
          "frames; after undistortion, in nearly all of them.",
          [V("Raw", pf=per["a"], cap="Raw scene frame"),
           V("Undistorted", pf=per["b"], cap="Undistorted onto an enlarged canvas, so the periphery isn't cropped"),
           V("Edges", pf=[B.img(st.s2(i)[0]) for i in fidx],
             cap="Left: raw – the border (green) bows away from straight lines (red) · Right: undistorted"),
           V("Lens model", img=B.img(distortion_grid(d, mid)), cap="A straight grid as the lens records it")],
          stats=[("Raw frames", "8%"), ("Undistorted", f"{fmt(sm.get('detected_pct'), '{:.1f}')}%")],
          tech="Factory intrinsics from scene_camera.json (camera matrix + 8 distortion coefficients). Frames are "
               "remapped onto a canvas larger than the sensor at the same focal length. Points are undistorted with "
               "100 iterations instead of OpenCV's 5, which is off by ~1–2 px towards the image edges – where the "
               "border corners often are.",
          code=code("Enlarged canvas, exact points", "neon_pipeline.py",
                    ("neon_pipeline.py", "# Undistorting stretches", "self.size = "),
                    ("neon_pipeline.py", "UNDIST_CRIT = ", "UNDIST_CRIT = ")))
    B.sub(S, "Detect the border",
          "Dark regions → convex quadrilaterals → keep the picture's proportions → the one that is dark just "
          "inside and white just outside wins.",
          [V("Threshold", pf=per["c"], cap="Adaptive threshold: dark structures in white"),
           V("Shape", pf=per["e"], npf=notes["e"], cap="Orange = right proportions · grey = rejected (e.g. the monitor bezel)"),
           V("Contrast", pf=per["f"], npf=notes["f"], cap="Red band inside, blue band outside · green = chosen")],
          tech=f"Blur 5 px → adaptive mean threshold (51 px, offset 25) → closing → contours simplified to 4 convex "
               f"vertices, 0.5–70% of the image. Aspect within ±25% of the expected ratio (~30° oblique viewing). "
               f"Score = mean grey just outside − just inside, ≥ {npl.MIN_CONTRAST}; small penalty for jumping from "
               f"the previous frame's corners; corners refined to sub-pixel.",
          code=code("Candidates and choice", "neon_pipeline.py · border_candidates(), choose_border()",
                    ("neon_pipeline.py", "blk = cv2.adaptiveThreshold", "cnts, _ = cv2.findContours"),
                    ("neon_pipeline.py", "# outer-edge aspect", "continue"),
                    ("neon_pipeline.py", "band = max(2, int(0.006 * wq))", "out.append((q, float")))
    B.sub(S, "Across the recording", "Every frame is searched independently; short gaps are filled from neighbours.",
          [V("Timeline", html_=chart_status(d))],
          stats=[("Found", f"{fmt(sm.get('detected_pct'), '{:.1f}')}%"), ("Filled in", f"{fmt(sm.get('interpolated_pct'), '{:.1f}')}%"),
                 ("Missing", f"{fmt(sm.get('missing_pct'), '{:.1f}')}%")],
          tech="Gaps ≤ 6 frames (~0.2 s) are interpolated linearly; longer gaps stay missing and their gaze is dropped.",
          code=code("Fill short gaps", "neon_pipeline.py · detect_corners()",
                    ("neon_pipeline.py", "# interpolate short gaps", "status[j] = \"interpolated\"")))

    # ================================================================ 2 onto the picture
    print("  mapping + accuracy ...")
    S = B.stage("map", "Map", "Onto the picture",
                "Four corners per frame give a homography from the video to the picture's own pixels – the same "
                "850 × 612 space for every participant.", frames,
                faq=[("Why is four corners exact?", "The screen is flat; a plane seen from any angle is fixed by four point pairs."),
                     ("Why take phases from the video, not the presenter log?",
                      "The log lives on another computer's clock. The video needs no syncing and works without the log.")])
    B.sub(S, "One homography per frame",
          "Each gaze sample is undistorted and mapped with the homography of its nearest frame.",
          [V("Unwarped", pf=[B.img(st.s3(i)[0]) for i in fidx], npf=[homography_text(d, i) for i in fidx],
             cap="Left: scene video · Right: the same frame warped onto the picture · red = gaze"),
           V("Corners", pf=[B.img(corners_frame(d, i)) for i in fidx], npf=[homography_text(d, i) for i in fidx],
             cap="The four border corners found in this frame")],
          tech=f"cv2.getPerspectiveTransform from the 4 undistorted corners to the border's outer corners on the "
               f"template (border = {d.ratio:.4f} × picture width, from the "
               f"{'presenter log' if sm.get('border_ratio_source') == 'log' else 'video'}).",
          code=code("A homography per frame", "neon_pipeline.py",
                    ("neon_pipeline.py", "def frame_homographies(", "return Hs"),
                    ("neon_pipeline.py", "for f in np.unique(fi):", "xy[m] = apply_h")))
    B.sub(S, "When the picture was on",
          "Drawn lines inside the border mean the picture is showing; an empty border means dots or blank. "
          "Only picture-phase fixations are analysed.",
          [V("Phases", html_=chart_ink(d))],
          stats=[("Picture shown", f"{fmt(sm.get('picture_viewing_s'), '{:.0f}')} s"),
                 ("Picture fixations", f"{sm.get('picture_fixations', '–')}")],
          tech="Ink = fraction of pixels inside the border darker than 0.6 × median; 0.3 s rolling median; on above "
               "0.02. Fixations inside a dot presentation are labelled calibration/validation by the dot's position.",
          code=code("Ink → on/off", "neon_pipeline.py · label_phases()", ("neon_pipeline.py", "sm = pd.Series(ink)", "pic_on = sm")))

    # ================================================================ 3 accuracy
    S = B.stage("acc", "Accuracy", "Accuracy and correction",
                "Red dots at known positions measure the error. An affine correction removes its systematic part – "
                "and is kept only if it helps on dots it never saw.",
                faq=[("Isn't fitting on the dots circular?",
                      "It's fitted on the calibration dots (C) and judged on the validation dots (V), or leave-one-out "
                      "without V. Raw coordinates are always kept."),
                     ("Why affine and not a shift?",
                      "Neon's error typically grows towards the bottom of the field: a shift plus a vertical stretch. "
                      "Six parameters capture that."),
                     ("Slippage?", "V shown again after the picture gives the drift between start and end.")])
    if has_acc:
        B.sub(S, "Error at the dots",
              "Each dot is found in the video, mapped onto the picture and named by its position – so C and V are "
              "told apart without the log.",
              [V("Raw error", img=B.img(st.s4(0)[0]), cap="Raw gaze samples per dot · green + = calibration (C) · purple + = validation (V)"),
               V("Pattern", img=B.img(correction_arrows(d)), cap="Median raw gaze (red) → calibration dot (green +)")],
              stats=[("Raw accuracy (median)", f"{fmt(sm.get('accuracy_median_deg'))}°"),
                     ("Dot presentations", str(len(d.acc))), ("1°", f"{d.ppd:.1f} picture px")],
              tech="Dot = round red blob (hue 0–10 or 150–180) on a light surround that maps onto a dot position; this "
                   "ignores red objects off the screen. First 0.3 s of each dot skipped; error = median angle between "
                   "gaze and dot rays from the camera model.",
              code=code("Find and name the dot", "neon_pipeline.py · measure_accuracy()",
                        ("neon_pipeline.py", "cands = red_dot_candidates(frame)", "dots.append((i, best[1], best[2]))")))
        loo = loo_images(d)
        vr = corr.get("validation_runs", [])
        views = [V("Fitted", img=B.img(st.s5(0)[0]), cap="Light red = raw · blue = corrected · arrows = how the correction moved each dot")]
        views += [V(f"Hold out {n.replace('_', ' ')}", img=B.img(im),
                    cap=f"Fit on the other {k}, tested on {n.replace('_', ' ')} (purple +): {e0:.2f}° → {e1:.2f}°")
                  for n, im, e0, e1, k in loo]
        raw_v = corr.get("calibration_raw_median_deg")
        if vr:
            raw_v = vr[0].get("raw_median_deg", raw_v)
        B.sub(S, "Fit and test the correction",
              f"Fitted on the calibration dots; {'applied, because it lowered' if corr.get('applied') else 'not applied, because it did not lower'} "
              f"the error on unseen dots.",
              views,
              big=f"{fmt(raw_v)}° <i>→</i> {fmt(corr.get('accuracy_deg'))}°",
              stats=([(f"Validation {v['when']}", f"{fmt(v['raw_median_deg'])}° → {fmt(v['corrected_median_deg'])}°") for v in vr]
                     + ([("Drift", f"{fmt(corr.get('drift_deg'))}°")] if corr.get("drift_deg") is not None else []))
                    if vr else [("Judged by", "leave-one-out on C")],
              tech=affine_text(corr.get("matrix_3x2")) + " The corrected error on unseen dots becomes the AOI padding.",
              code=code("Fit, then decide", "neon_pipeline.py",
                        ("neon_pipeline.py", "def _fit(", "return M"),
                        ("neon_pipeline.py", "# apply?", 'rep["applied"] = True')))
        lim, nch, ntot, pairs = label_change_image(d)
        B.sub(S, "Effect on object labels", f"{nch} of {ntot} fixations land on a different object after correction.",
              [V("Moves", img=B.img(lim), cap="Raw → corrected position of every fixation · red = object label changed")],
              stats=[(k, str(v)) for k, v in pairs.items()])
    else:
        B.sub(S, "No dots found", "This recording has no calibration or validation dots, so no correction was fitted.",
              [V("Picture", img=B.img(aoi_overview(d)))])

    # ================================================================ 4 objects
    print("  objects + speech ...")
    ov_img, ov = overlap_image(d)
    pimg, pz = padding_map(d)
    S = B.stage("aoi", "Objects", "Which object",
                "Each fixation gets one of 15 object AOIs and every content unit (23 CIUs) it belongs to.",
                faq=[("Why does the smallest AOI win?",
                      "Small objects sit on larger ones (the plate on the woman). Fixating the plate is the more "
                      "specific choice."),
                     ("Why can one fixation count for several CIUs?",
                      "A look at the boy is relevant to 'Boy', 'Boy taking the cookie' and 'Boy falling'; gaze alone "
                      "can't say which – speech helps.")])
    B.sub(S, "Assignment rules",
          f"Overlaps go to the smallest AOI. Near-misses within the measured accuracy ({fmt(sm.get('aoi_padding_deg'))}° "
          f"= {d.pad_px:.0f} px) count for the nearest object.",
          [V("Overlaps", img=B.img(ov_img), cap=f"Red = covered by two or more AOIs ({ov * 100:.1f}% of the picture)"),
           V("Smallest wins", img=B.img(winner_map(d)), cap="Each pixel coloured by the AOI a fixation there receives"),
           V("Padding", img=B.img(pimg), cap="Orange = padding zone, counts for the nearest AOI · grey = background")],
          stats=[("Padding", f"{fmt(sm.get('aoi_padding_deg'))}° · {d.pad_px:.0f} px"), ("Padding zone", f"{pz * 100:.0f}% of picture")],
          tech="Masks tested smallest first; distance to every AOI via a distance transform; padding capped at 2°.",
          code=code("Smallest first, then nearest within the padding", "neon_pipeline.py · assign_aois()",
                    ("neon_pipeline.py", "names = sorted(masks15", "names = sorted(masks15"),
                    ("neon_pipeline.py", "near = min(names", "labels.append(near if d")))
    civ = ciu_variant_images(d)
    if civ:
        B.sub(S, "Content units",
              "Eight of the 23 CIUs are actions built from objects. A fixation's CIUs follow its assigned object, so "
              "padded fixations get them too.",
              [V(n.replace("_", " "), img=B.img(im), cap=f"{n} = {parts.replace('+', ' + ')}") for n, parts, im in civ],
              code=code("CIUs follow the object", "neon_pipeline.py · assign_aois()", ("neon_pipeline.py", "got = {n for n", "got = {n for n")))
    cnt = fa.aoi.value_counts()
    cnt = cnt[[c in d.masks for c in cnt.index]]
    bars = "".join(f"<span>{esc(n)}</span><i><b style='width:{100 * v / cnt.max():.0f}%;background:rgb{colour(n)[::-1]}'></b></i><em>{v}</em>"
                   for n, v in cnt.items())
    B.sub(S, "Result", f"Most fixated: <b>{esc(cnt.index[0]) if len(cnt) else '–'}</b>. One row per fixation in "
          "fixations_aoi.csv.",
          [V("On the picture", img=B.img(aoi_overview(d)), cap="Picture fixations coloured by AOI"),
           V("Counts", html_=f'<div class="chart"><h4>Fixations per object</h4><div class="bars">{bars}</div></div>')])

    # ================================================================ 5 speech
    S = B.stage("speech", "Speech", "What was said",
                "Whisper word timestamps share the glasses' clock, so every word has a gaze position.",
                faq=[("Transcription errors?", "words.csv is cached – correct it by hand (and remove the experimenter), then re-run."),
                     ("Why isn't 'cookie' in 'cookie jar' counted?", "It modifies the jar; compounds count only the head noun.")])
    if mn is not None and d.words is not None:
        tr, imgs = transcript_html(d, st)
        legend = ('<div class="legend"><span class="y">looked at in the second before</span><span class="n">not looked at</span>'
                  '<span class="c">compound modifier</span><span class="o">outside the picture phase</span></div>')
        B.sub(S, "Words and gaze", "Object words are highlighted. Click one to see the fixations in the second before it.",
              [V("Transcript", html_=f'<div class="speech"><div>{legend}<div class="transcript">{tr}</div></div><div class="mimg">{imgs}</div></div>')],
              stats=[("Object words", str(len(mn))),
                     ("Looked just before", f"{fmt(getf('speech_looked_before_pct'), '{:.0f}')}%")],
              tech="Whisper large-v3-turbo word timestamps (~0.1–0.3 s). Keyword lists per object; compounds count the "
                   "head noun; only words during the picture phase.",
              code=code("Which words count", "align_speech.py · align()",
                        ("align_speech.py", "nxt = toks", "named = \"\""),
                        ("align_speech.py", "# instructions / chat", "named = \"\"")))
        B.sub(S, "Eye–voice span", "Time from the last look at an object to naming it.",
              [V("Distribution", html_=chart_evs(d))],
              stats=[("Median", f"{fmt(getf('eye_voice_span_median_ms'), '{:.0f}')} ms"),
                     ("Looked in the second before", f"{fmt(getf('speech_looked_before_pct'), '{:.0f}')}%")],
              tech="From the start of the last fixation on the named object to the word onset; bounded at 5 s.",
              code=code("Bounded span", "align_speech.py · align()",
                        ("align_speech.py", "since = ", "since = "),
                        ("align_speech.py", "\"eye_voice_span_ms\": round", "\"eye_voice_span_ms\": round")))
    else:
        B.sub(S, "No transcript", "Run align_speech.py on this participant to add speech.", [V("Picture", img=B.img(aoi_overview(d)))])

    # ================================================================ 6 graphs
    print("  graphs + explore ...")
    S = B.stage("graphs", "Graphs", "Looking order vs naming order",
                "Spatio-semantic graphs (Ng et al., 2021) built twice: from the order objects were looked at and the "
                "order they were named.",
                faq=[("What's new here?", "The same graph features from gaze and from speech, for the same person and picture."),
                     ("Comparable to Ng et al.?", "Not in absolute values – node positions and word matching differ. Within this study, yes.")])
    gseq = [a for a in fa.aoi if a in d.masks]
    vseq = [a for k, a in enumerate(gseq) if k == 0 or a != gseq[k - 1]]
    sseq = [a for a in (mn.sort_values("onset_ns").named_aoi if mn is not None else []) if a in d.masks]
    gviews = []
    gp, hp = d.res / "graphs.png", d.res / "heatmap.png"
    if gp.exists():
        gviews.append(V("Graphs", img=B.img(cv2.imread(str(gp)), 1600, 80),
                        cap="Nodes at object centroids · size = frequency · edge width = transitions · green = first, red = last"))
    gviews.append(V("Sequences", html_=(f'<div class="chart seqs"><h4>Looked at · visits ({len(vseq)})</h4><div>{chips(vseq, 50)}</div>'
                                         f'<h4>Named ({len(sseq)})</h4><div>{chips(sseq, 60)}</div></div>')))
    B.sub(S, "Two paths", "The same 15 nodes; edges follow the order.", gviews)
    rows = [("nodes", "items"), ("unique_nodes", "different objects"), ("total_path_px", "path length"),
            ("path_per_unique_node", "path per object"), ("cycles", "returns"), ("self_cycles", "immediate repeats"),
            ("quadrant_cross_ratio", "cross- vs within-quadrant")]
    tbl = "".join(f"<tr><td>{esc(v)}<small>{esc(k)}</small></td><td>{fmt(getf('gaze_' + k), '{:,.4g}')}</td>"
                  f"<td>{fmt(getf('speech_' + k), '{:,.4g}')}</td></tr>" for k, v in rows)
    fviews = [V("Features", html_=f'<div class="chart"><h4>Graph features</h4><table class="feat"><tr><th></th><th>looking</th><th>naming</th></tr>{tbl}</table></div>')]
    if hp.exists():
        fviews.append(V("Heatmap", img=B.img(cv2.imread(str(hp)), 1400, 80), cap="Duration-weighted fixation density, 1° smoothing"))
    B.sub(S, "Features and heatmap", "One row per participant in features.csv, ready for group statistics.", fviews,
          code=code("Graph features", "features.py · graph_features()", ("features.py", "steps = np.hypot", 'out["quadrant_cross_ratio"]')))

    # ================================================================ explore
    S = B.stage("explore", "Explore", "Explore", "Replay the viewing with speech, or inspect any fixation or pixel.")
    B.sub(S, "Replay and inspect", "<b>Play</b> replays the viewing with the words. Click a fixation for its "
          "assignment; click anywhere for that pixel's AOI and CIUs.", [V("Explore", html_=explore(d))])

    B.write(out, f"{pid} · pipeline walkthrough")
    return out


PAGE = r"""<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width, initial-scale=1">
<title>Pipeline walkthrough</title>
<style>
:root{--bg:#f4f2ee;--panel:#fbfaf8;--card:#fff;--ink:#16171b;--muted:#6c6f7a;--faint:#9a9ca5;--line:#e4e1da;
--accent:#5b4cf0;--accent2:#8b7cff;--soft:#eeebff;--good:#17945a;--warn:#e0a21b;--bad:#d64535;
--canvas:#0c0d12;--canvas2:#171925;--serif:ui-serif,"New York","Iowan Old Style",Georgia,serif;
--sans:-apple-system,BlinkMacSystemFont,"SF Pro Text","Segoe UI",Inter,system-ui,sans-serif;
--mono:ui-monospace,"SF Mono",Menlo,monospace;--r:18px}
@media (prefers-color-scheme:dark){:root{--bg:#0f1014;--panel:#14151a;--card:#1b1c23;--ink:#f2f2f4;--muted:#a3a5b0;
--faint:#6d6f7b;--line:#2a2b33;--accent:#8b7cff;--accent2:#b3a8ff;--soft:#23213d;--canvas:#08090c;--canvas2:#13141c}}
*{box-sizing:border-box}[hidden]{display:none!important}html,body{height:100%;margin:0}
body{background:var(--bg);color:var(--ink);font:15px/1.55 var(--sans);-webkit-font-smoothing:antialiased;
display:grid;grid-template-rows:auto 1fr auto;height:100vh;overflow:hidden}
button{font:inherit;color:inherit}
/* ---------- top bar */
.top{display:flex;align-items:center;gap:18px;padding:14px 22px 10px}
.brand{display:flex;align-items:center;gap:10px;flex:none}
.logo{width:26px;height:26px;border-radius:50%;background:radial-gradient(circle at 50% 50%,#fff 0 18%,var(--ink) 19% 34%,transparent 35%),
 conic-gradient(from 200deg,var(--accent),#ff7a59,#ffc857,var(--accent));box-shadow:0 0 0 1px var(--line)}
.brand b{font:600 14px/1.1 var(--sans);letter-spacing:-.01em}.brand span{display:block;color:var(--muted);font-size:12px}
.chap{flex:1;display:flex;gap:4px;justify-content:flex-end;overflow-x:auto;scrollbar-width:none}
.chap button{flex:none;display:flex;align-items:center;gap:7px;border:0;background:transparent;color:var(--muted);
 padding:7px 11px;border-radius:999px;cursor:pointer;font-size:13px;font-weight:550;transition:background .2s,color .2s}
.chap button i{font-style:normal;font:600 11px/1 var(--mono);opacity:.7}
.chap button:hover{background:var(--card);color:var(--ink)}
.chap button.on{background:var(--ink);color:var(--bg)}.chap button.on i{opacity:.6}
.chap button.done:not(.on){color:var(--ink)}.chap button.done:not(.on) i::after{content:" ✓";color:var(--good)}
/* ---------- main */
main{min-height:0;display:grid;grid-template-columns:minmax(0,1fr) 410px;gap:18px;padding:4px 22px 0}
.canvas{min-height:0;position:relative;border-radius:var(--r);overflow:hidden;display:flex;flex-direction:column;
 background:radial-gradient(120% 90% at 50% 0%,var(--canvas2),var(--canvas));box-shadow:0 30px 60px -30px rgba(10,10,30,.45),inset 0 0 0 1px rgba(255,255,255,.04)}
.seg{position:absolute;top:14px;left:14px;z-index:3;display:flex;gap:2px;padding:3px;border-radius:12px;max-width:calc(100% - 28px);overflow-x:auto;
 background:rgba(255,255,255,.08);backdrop-filter:blur(14px);-webkit-backdrop-filter:blur(14px);box-shadow:inset 0 0 0 1px rgba(255,255,255,.08);scrollbar-width:none}
.seg button{flex:none;border:0;background:transparent;color:rgba(255,255,255,.7);padding:6px 12px;border-radius:9px;cursor:pointer;font-size:12.5px;font-weight:600;white-space:nowrap}
.seg button:hover{color:#fff}.seg button.on{background:#fff;color:#111;box-shadow:0 2px 8px rgba(0,0,0,.3)}
.viz{flex:1;min-height:0;display:flex;align-items:center;justify-content:center;padding:62px 26px 12px}
.viz img.main{max-width:100%;max-height:100%;object-fit:contain;border-radius:12px;display:block;
 box-shadow:0 20px 50px -12px rgba(0,0,0,.6);animation:fade .35s ease}
.viz.paper{align-items:stretch;padding:62px 18px 14px}
.sheet{flex:1;min-height:0;overflow:auto;background:var(--card);color:var(--ink);border-radius:14px;padding:22px 24px;animation:fade .35s ease;
 display:flex;align-items:center;justify-content:center}
.sheet>*{width:100%}
@keyframes fade{from{opacity:0;transform:translateY(4px)}to{opacity:1;transform:none}}
.cap{color:rgba(255,255,255,.72);font-size:13px;text-align:center;padding:0 26px 12px;min-height:20px}
.film{display:flex;gap:8px;justify-content:center;padding:0 16px 16px;overflow-x:auto;scrollbar-width:none}
.film button{flex:none;position:relative;border:0;padding:0;background:none;border-radius:9px;cursor:pointer;opacity:.5;transition:opacity .2s,transform .2s}
.film button:hover{opacity:.85}.film button.on{opacity:1;transform:translateY(-2px);box-shadow:0 0 0 2px #fff}
.film img{display:block;width:84px;border-radius:9px}
.film em{position:absolute;left:6px;bottom:4px;font:600 10px/1 var(--mono);color:#fff;font-style:normal;text-shadow:0 1px 3px #000}
/* ---------- side panel */
aside{min-height:0;overflow:auto;padding:6px 4px 18px 2px;scrollbar-width:thin}
.kicker{display:flex;align-items:center;gap:8px;color:var(--accent);font:700 11.5px/1 var(--sans);letter-spacing:.12em;text-transform:uppercase}
.kicker::before{content:"";width:18px;height:2px;background:currentColor;border-radius:2px}
h2{font:600 32px/1.08 var(--serif);letter-spacing:-.02em;margin:12px 0 8px}
.intro{color:var(--muted);margin:0 0 18px;font-size:14.5px}
.steps{list-style:none;margin:0;padding:0;position:relative}
.steps::before{content:"";position:absolute;left:13px;top:16px;bottom:16px;width:2px;background:var(--line);border-radius:2px}
.steps li{position:relative;margin:0 0 6px}
.steps .h{all:unset;box-sizing:border-box;display:flex;gap:12px;align-items:center;width:100%;padding:7px 8px 7px 0;cursor:pointer;border-radius:10px}
.steps .h:focus-visible{outline:2px solid var(--accent)}
.steps .n{flex:none;position:relative;z-index:1;width:28px;height:28px;border-radius:50%;display:grid;place-items:center;
 font:700 12px/1 var(--mono);background:var(--bg);color:var(--faint);box-shadow:inset 0 0 0 2px var(--line);transition:all .2s}
.steps .t{font-weight:600;color:var(--muted);transition:color .2s}
.steps li.seen .n{color:var(--accent);box-shadow:inset 0 0 0 2px var(--accent)}
.steps li.on .n{background:var(--accent);color:#fff;box-shadow:0 0 0 5px var(--soft)}.steps li.on .t{color:var(--ink);font-size:16px}
.body{margin:2px 0 10px 40px;animation:fade .3s ease}.body p{margin:2px 0 12px;font-size:15px}
.big{font:600 46px/1 var(--serif);letter-spacing:-.03em;margin:6px 0 14px;font-variant-numeric:tabular-nums;
 background:linear-gradient(90deg,var(--accent),#ff7a59);-webkit-background-clip:text;background-clip:text;color:transparent}
.big i{font-style:normal;opacity:.5}
.stats{display:grid;grid-template-columns:1fr 1fr;gap:8px;margin:0 0 12px}
.stat{background:var(--card);border-radius:12px;padding:10px 12px;box-shadow:0 0 0 1px var(--line)}
.stat b{display:block;font:650 19px/1.2 var(--sans);letter-spacing:-.01em;font-variant-numeric:tabular-nums}
.stat span{color:var(--muted);font-size:11.5px}
.note{background:var(--card);box-shadow:0 0 0 1px var(--line);border-radius:12px;padding:10px 12px;font-size:12.5px;margin:0 0 12px;color:var(--muted)}
.note b{color:var(--ink)}
.more{display:flex;gap:6px;flex-wrap:wrap;margin:4px 0}
.more button{border:0;background:var(--card);box-shadow:0 0 0 1px var(--line);border-radius:999px;padding:5px 12px;font-size:12.5px;font-weight:600;cursor:pointer;color:var(--muted)}
.more button.on{background:var(--ink);color:var(--bg);box-shadow:none}
.pane{margin-top:10px;animation:fade .25s ease}
.techbody{font-size:13px;color:var(--muted);line-height:1.6}
table.mat{border-collapse:collapse;margin:6px 0;font:11.5px var(--mono)}table.mat td{padding:2px 8px;text-align:right;box-shadow:inset 0 -1px 0 var(--line)}
.codecap{margin:0 0 6px}.codecap b{font-size:12.5px;margin-right:8px}.codecap span{color:var(--faint);font:11px var(--mono)}
.codeblock{margin:0;background:#0e1016;color:#e6e6ea;border-radius:12px;padding:14px 16px;overflow:auto;
 font:12px/1.6 var(--mono);white-space:pre;max-height:360px;box-shadow:inset 0 0 0 1px rgba(255,255,255,.06)}
.tk{color:#ff7ab2}.ts{color:#ffb86b}.tc{color:#6f7a88;font-style:italic}.tn{color:#c9a5ff}.tf{color:#7cc4ff}
.faq{margin:18px 0 0;padding-top:14px;border-top:1px solid var(--line)}
.faq h3{font:700 11.5px/1 var(--sans);letter-spacing:.12em;text-transform:uppercase;color:var(--faint);margin:0 0 6px}
.faq details{border-bottom:1px solid var(--line)}.faq summary{cursor:pointer;list-style:none;padding:10px 0;font-weight:600;font-size:14px;display:flex;justify-content:space-between;gap:10px}
.faq summary::-webkit-details-marker{display:none}.faq summary::after{content:"+";color:var(--faint);font-weight:400;font-size:18px;line-height:1}
.faq details[open] summary::after{content:"–"}.faq p{margin:0 0 12px;color:var(--muted);font-size:13.5px}
/* ---------- footer */
footer{display:flex;align-items:center;gap:14px;padding:12px 22px 16px}
.nav{border:0;border-radius:999px;padding:11px 20px;font-weight:600;font-size:14px;cursor:pointer;background:var(--card);box-shadow:0 0 0 1px var(--line);transition:transform .15s}
.nav:hover:not(:disabled){transform:translateY(-1px)}.nav.primary{background:var(--accent);color:#fff;box-shadow:0 8px 20px -8px var(--accent)}
.nav:disabled{opacity:.35;cursor:default}
.prog{flex:1;display:flex;align-items:center;gap:14px}
.dots{flex:1;display:flex;gap:3px}.dots i{flex:1;height:4px;border-radius:4px;background:var(--line);cursor:pointer;transition:background .25s}
.dots i.done{background:color-mix(in srgb,var(--accent) 45%,var(--line))}.dots i.on{background:var(--accent)}.dots i.gap{margin-left:7px}
.pos{color:var(--muted);font:12px var(--mono);white-space:nowrap}
.keys-hint{color:var(--faint);font-size:12px;white-space:nowrap}.keys-hint kbd{font:11px var(--mono);border-radius:5px;padding:1px 5px;box-shadow:0 0 0 1px var(--line);background:var(--card)}
/* ---------- content inside the paper sheet */
.flow{display:grid;grid-template-columns:repeat(3,minmax(0,1fr));gap:12px;max-width:900px;margin:auto}
.fl{all:unset;cursor:pointer;background:var(--bg);border-radius:14px;padding:16px;display:flex;flex-direction:column;gap:4px;transition:transform .2s,box-shadow .2s}
.fl:hover{transform:translateY(-2px);box-shadow:0 10px 24px -12px rgba(0,0,0,.25)}
.fl em{font:600 12px var(--mono);color:var(--accent);font-style:normal}.fl b{font:600 19px/1.2 var(--serif)}.fl span{color:var(--muted);font-size:13px}
.chart{max-width:900px;margin:auto}.chart h4{margin:0 0 14px;font:600 20px/1.2 var(--serif)}
.chart svg{display:block;width:100%;border-radius:8px}.band{height:56px}.ink{height:240px}.hist{height:220px}
.s-detected{fill:var(--good)}.s-interpolated{fill:var(--warn)}.s-missing{fill:var(--bad)}
.p-picture{fill:var(--accent)}.p-calibration{fill:var(--good)}.p-validation{fill:#c04ad6}.p-blank{fill:var(--line)}
.ink .curve{fill:none;stroke:var(--ink);stroke-width:2;vector-effect:non-scaling-stroke}
.ink .thr,.hist .med{stroke:var(--bad);stroke-width:1.5;stroke-dasharray:5 4;vector-effect:non-scaling-stroke}
.hist rect{fill:var(--accent)}.hist text{fill:var(--muted);font:600 13px var(--sans);text-anchor:middle}
.ticks{position:relative;height:18px;margin-top:6px;color:var(--faint);font:11px var(--mono)}.ticks span{position:absolute;transform:translateX(-50%)}
.ticks span:first-child{transform:none}
.keys{display:flex;flex-wrap:wrap;gap:16px;margin-top:12px;font-size:13px;color:var(--muted)}.keys b{color:var(--ink)}
.k i{display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px;background:var(--faint)}
.k.s-detected i{background:var(--good)}.k.s-interpolated i{background:var(--warn)}.k.s-missing i{background:var(--bad)}
.k.p-picture i{background:var(--accent)}.k.p-calibration i{background:var(--good)}.k.p-validation i{background:#c04ad6}.k.p-blank i{background:var(--line)}
.k.thr i,.k.med i{height:2px;background:var(--bad)}
.bars{display:grid;grid-template-columns:130px 1fr 36px;gap:8px 14px;align-items:center;font-size:14px}
.bars i{display:block;height:12px;border-radius:6px;background:var(--bg)}.bars i b{display:block;height:100%;border-radius:6px}
.bars em{font-style:normal;color:var(--muted);text-align:right;font-variant-numeric:tabular-nums}
table.feat{width:100%;border-collapse:collapse;font-size:14px}table.feat th{text-align:right;color:var(--faint);font:600 11px var(--sans);letter-spacing:.1em;text-transform:uppercase;padding:0 0 8px}
table.feat td{padding:10px 0;border-top:1px solid var(--line)}table.feat td small{display:block;color:var(--faint);font:11px var(--mono)}
table.feat td+td{text-align:right;font:600 16px var(--sans);font-variant-numeric:tabular-nums}
.speech{display:grid;grid-template-columns:minmax(0,1fr) minmax(0,1fr);gap:20px;align-items:center;height:100%}
.transcript{max-height:calc(100vh - 330px);overflow:auto;font:17px/1.9 var(--serif);padding:2px}
.transcript mark{border-radius:6px;padding:1px 6px;cursor:pointer;color:inherit;font-family:var(--sans);font-size:14.5px;font-weight:600}
.transcript mark.y{background:color-mix(in srgb,var(--good) 22%,transparent)}.transcript mark.n{background:color-mix(in srgb,var(--bad) 20%,transparent)}
.transcript mark.sel{box-shadow:0 0 0 2px var(--accent)}.transcript .cmp{text-decoration:line-through;color:var(--faint)}.transcript .dim{color:var(--faint)}
.mimg img{max-width:100%;max-height:calc(100vh - 330px);border-radius:12px;display:block;margin:auto}
.legend{display:flex;flex-wrap:wrap;gap:14px;font-size:12px;color:var(--muted);margin:0 0 10px}
.legend span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;vertical-align:-1px}
.legend .y::before{background:var(--good)}.legend .n::before{background:var(--bad)}.legend .c::before{background:var(--line)}.legend .o::before{background:var(--faint)}
.seqs h4{font-size:16px;margin:18px 0 8px}.seqs h4:first-child{margin-top:0}
.chip{display:inline-block;margin:2px;padding:3px 9px;border-radius:999px;font-size:12px;font-weight:550;background:color-mix(in srgb,var(--c) 20%,transparent);box-shadow:inset 0 0 0 1px color-mix(in srgb,var(--c) 45%,transparent)}
.seqs .more{color:var(--faint);font-size:12px;margin-left:4px}
.explore{display:grid;grid-template-columns:minmax(0,1fr) 250px;gap:16px;align-items:start}
.xmain{display:flex;flex-direction:column;gap:10px;min-width:0}#xsvg{width:100%;height:auto;max-height:calc(100vh - 360px);border-radius:10px;cursor:crosshair;background:#fff}
.xbar{display:flex;align-items:center;gap:12px}.xbar input{flex:1;accent-color:var(--accent)}.cl{color:var(--muted);font:12px var(--mono);min-width:56px;text-align:right}
.pp{width:36px;height:36px;border-radius:50%;border:0;background:var(--accent);color:#fff;cursor:pointer}
.xsub{min-height:24px;font:15px var(--serif);color:var(--muted);text-align:center}.xsub b{color:var(--ink)}
.xinfo{background:var(--bg);border-radius:12px;padding:12px 14px;font-size:13px}
.xinfo h3{margin:0 0 8px;font:600 16px var(--serif)}.xinfo .muted{color:var(--muted)}.xinfo dl{display:grid;grid-template-columns:auto 1fr;gap:4px 10px;margin:6px 0 10px}
.xinfo dt{color:var(--muted)}.xinfo dd{margin:0}.xinfo .chip{background:var(--card);box-shadow:inset 0 0 0 1px var(--line)}
.muted{color:var(--muted)}
button:focus-visible{outline:2px solid var(--accent);outline-offset:2px}
@media (prefers-reduced-motion:reduce){*{animation:none!important;transition:none!important}}
@media (max-width:1050px){body{overflow:auto;height:auto;display:block}main{grid-template-columns:1fr}.canvas{height:70vh}
 .speech,.explore{grid-template-columns:1fr}.flow{grid-template-columns:1fr 1fr}.keys-hint{display:none}.chap{justify-content:flex-start}}
</style></head><body>
<div class="top"><div class="brand"><div class="logo"></div><div><b>%%TITLE%%</b><span>Cookie Theft · Neon</span></div></div>
<nav class="chap" id="chap" aria-label="Chapters"></nav></div>
<main><section class="canvas"><div class="seg" id="seg" hidden></div><div class="viz" id="viz"></div><div class="cap" id="cap"></div><div class="film" id="film"></div></section>
<aside id="side"></aside></main>
<footer><button class="nav" id="back">←</button><div class="prog"><div class="dots" id="dots"></div><span class="pos" id="pos"></span></div>
<span class="keys-hint"><kbd>←</kbd> <kbd>→</kbd> steps · <kbd>↑</kbd> <kbd>↓</kbd> chapters</span><button class="nav primary" id="next">Next →</button></footer>
<script id="data" type="application/json">%%DATA%%</script>
<script>
function explore(D){const NS='http://www.w3.org/2000/svg',svg=document.getElementById('xsvg'),info=document.getElementById('xinfo'),
 rng=document.getElementById('xt'),tl=document.getElementById('xtime'),sub=document.getElementById('xsub'),pb=document.getElementById('xplay');
 const el=(n,a)=>{const e=document.createElementNS(NS,n);for(const k in a)e.setAttribute(k,a[k]);return e};
 svg.appendChild(el('image',{href:D.pic,x:0,y:0,width:D.W,height:D.H,opacity:.55}));
 const path=el('polyline',{fill:'none',stroke:'#444','stroke-width':1.2,'stroke-opacity':.55});svg.appendChild(path);
 const ring=el('circle',{r:0,fill:'none',stroke:'#111','stroke-width':2.5,'stroke-dasharray':'5 4'});
 const probe=el('circle',{r:0,fill:'none',stroke:'#5b4cf0','stroke-width':2.5});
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
(()=>{const D=JSON.parse(document.getElementById('data').textContent),I=D.imgs,S=D.stages;
const flat=[];S.forEach((s,i)=>s.subs.forEach((_,j)=>flat.push([i,j])));
let si=0,sj=0,fr=3,vsel={},pane=null,seen=new Set();
const $=id=>document.getElementById(id),chap=$('chap'),viz=$('viz'),seg=$('seg'),cap=$('cap'),film=$('film'),side=$('side'),dots=$('dots');
S.forEach((s,i)=>{const b=document.createElement('button');b.innerHTML='<i>'+(i?String(i).padStart(2,'0'):'··')+'</i>'+s.tab;b.title=s.title;b.onclick=()=>go(i,0);chap.appendChild(b)});
flat.forEach(([a,b],k)=>{const d=document.createElement('i');if(k&&b===0)d.className='gap';d.title=S[a].title+' · '+S[a].subs[b].title;d.onclick=()=>go(a,b);dots.appendChild(d)});
function view(){const u=S[si].subs[sj],k=si+'.'+sj;return [u.views[Math.min(vsel[k]||0,u.views.length-1)],vsel[k]||0]}
function render(){const s=S[si],u=s.subs[sj];seen.add(si+'.'+sj);
 [...chap.children].forEach((b,i)=>{b.classList.toggle('on',i===si);b.classList.toggle('done',S[i].subs.every((_,j)=>seen.has(i+'.'+j)))});
 chap.children[si].scrollIntoView({block:'nearest',inline:'nearest'});
 const [v,vi]=view();
 // view switcher
 seg.innerHTML='';seg.hidden=u.views.length<2;
 u.views.forEach((x,k)=>{const b=document.createElement('button');b.textContent=x.label;b.className=k===vi?'on':'';b.onclick=()=>{vsel[si+'.'+sj]=k;render()};seg.appendChild(b)});
 // visual
 viz.innerHTML='';viz.classList.toggle('paper',!!v.html&&!v.img&&!v.pf);
 let src=v.pf?I[v.pf[Math.min(fr,v.pf.length-1)]]:(v.img?I[v.img]:null);
 if(src){const im=document.createElement('img');im.className='main';im.src=src;im.alt=v.cap||u.title;viz.appendChild(im)}
 else if(v.html){const sh=document.createElement('div');sh.className='sheet';sh.innerHTML=v.html;viz.appendChild(sh)}
 cap.textContent=v.cap||'';
 film.innerHTML='';if(v.pf&&s.frames){s.frames.thumbs.forEach((t,k)=>{const b=document.createElement('button');b.className=k===fr?'on':'';
  b.innerHTML='<img src="'+I[t]+'" alt=""><em>'+s.frames.labels[k]+'</em>';b.title='Frame at '+s.frames.labels[k];b.onclick=()=>{fr=k;render()};film.appendChild(b)})}
 wire();
 // side panel
 const stats=u.stats.length?'<div class="stats">'+u.stats.map(([l,x])=>'<div class="stat"><b>'+x+'</b><span>'+l+'</span></div>').join('')+'</div>':'';
 const note=v.npf?'<div class="note">'+v.npf[Math.min(fr,v.npf.length-1)]+'</div>':'';
 const opts=[u.tech&&['tech','How it works'],u.code&&['code','Code']].filter(Boolean);
 const more=opts.length?'<div class="more">'+opts.map(([k,l])=>'<button data-p="'+k+'" class="'+(pane===k?'on':'')+'">'+l+'</button>').join('')+'</div>'+
  (pane&&u[pane]?'<div class="pane">'+(pane==='tech'?'<div class="techbody">'+u.tech+'</div>':u.code)+'</div>':''):'';
 const faq=s.faq.length?'<div class="faq"><h3>Questions</h3>'+s.faq.map(([q,a])=>'<details><summary>'+q+'</summary><p>'+a+'</p></details>').join('')+'</div>':'';
 side.innerHTML='<div class="kicker">'+(si?'Chapter '+si+' of '+(S.length-1):'Pipeline walkthrough')+'</div><h2>'+s.title+'</h2><p class="intro">'+s.intro+'</p><ol class="steps">'+
  s.subs.map((x,j)=>'<li class="'+(j===sj?'on':'')+(seen.has(si+'.'+j)&&j!==sj?' seen':'')+'"><button class="h" data-j="'+j+'"><span class="n">'+(j+1)+'</span><span class="t">'+x.title+'</span></button>'+
  (j===sj?'<div class="body"><p>'+x.text+'</p>'+(x.big?'<div class="big">'+x.big+'</div>':'')+stats+note+more+'</div>':'')+'</li>').join('')+'</ol>'+faq;
 side.querySelectorAll('.steps .h').forEach(b=>b.onclick=()=>go(si,+b.dataset.j));
 side.querySelectorAll('.more button').forEach(b=>b.onclick=()=>{pane=pane===b.dataset.p?null:b.dataset.p;render()});
 const k=flat.findIndex(([a,b])=>a===si&&b===sj);
 [...dots.children].forEach((d,q)=>{d.classList.toggle('on',q===k);d.classList.toggle('done',q<k)});
 $('pos').textContent=String(k+1).padStart(2,'0')+' / '+flat.length;$('back').disabled=k===0;$('next').disabled=k===flat.length-1;
 try{history.replaceState(null,'','#'+si+'.'+(sj+1))}catch(e){}}
function go(i,j){si=i;sj=j;render()}
function step(d){const k=flat.findIndex(([a,b])=>a===si&&b===sj)+d;if(k>=0&&k<flat.length){[si,sj]=flat[k];render()}}
$('back').onclick=()=>step(-1);$('next').onclick=()=>step(1);
document.addEventListener('keydown',e=>{if(e.target.tagName==='INPUT')return;
 if(e.key==='ArrowRight'){e.preventDefault();step(1)}if(e.key==='ArrowLeft'){e.preventDefault();step(-1)}
 if(e.key==='ArrowDown'&&si<S.length-1){e.preventDefault();go(si+1,0)}if(e.key==='ArrowUp'&&si>0){e.preventDefault();go(si-1,0)}
 const [v]=view();if(v.pf){if(e.key==='.'){fr=Math.min(fr+1,v.pf.length-1);render()}if(e.key===','){fr=Math.max(fr-1,0);render()}}});
function wire(){viz.querySelectorAll('[data-go]').forEach(b=>b.onclick=()=>go(+b.dataset.go,0));
 viz.querySelectorAll('.speech').forEach(sp=>{const m=[...sp.querySelectorAll('mark')],im=[...sp.querySelectorAll('.mimg img')];
 m.forEach(x=>x.onclick=()=>{m.forEach(y=>y.classList.remove('sel'));x.classList.add('sel');im.forEach((y,q)=>y.hidden=q!==+x.dataset.k)})});
 const X=viz.querySelector('#xdata');if(X)explore(JSON.parse(X.textContent))}
const h=location.hash.slice(1).split('.').map(Number);if(h.length===2&&S[h[0]]&&S[h[0]].subs[h[1]-1]){si=h[0];sj=h[1]-1}
render()})();
</script>
</body></html>"""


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
