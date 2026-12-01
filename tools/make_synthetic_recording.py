"""Build a synthetic Neon export (with ground truth) to test neon_pipeline.py.

The presenter screen (blank frame -> 5 calibration dots (C) -> 5 validation dots (V) -> picture
-> 5 validation dots again) is placed in 3D, viewed by a moving head-mounted wide-angle camera
with lens distortion. Gaze is generated on known picture points (+ noise + a constant offset
+ a vertical error that grows towards the bottom, as seen on real Neon data) and written in
Neon's export format.
"""
import json, sys
from pathlib import Path
import cv2, numpy as np, pandas as pd

OUT = Path(sys.argv[1] if len(sys.argv) > 1 else "synthetic_export")
TPL = Path(sys.argv[2] if len(sys.argv) > 2 else "aoi_template")
OFFSET_DEG = (0.6, 0.0)          # constant gaze offset
GRAD_DEG = 0.8                   # extra vertical error from top (-0.4) to bottom (+0.4) of the picture
NOISE_DEG = 0.25
OUT.mkdir(parents=True, exist_ok=True)
rng = np.random.default_rng(7)

# ---------------- presenter screen (CSS px), same layout rules as cookie_theft_presenter.html
pic = cv2.imread(str(TPL / "cookie_theft.png"))
PH, PW = pic.shape[:2]
SW, SH, BORDER, MARGIN_PCT = 1512, 982, 24, 8
m = round(min(SW, SH) * MARGIN_PCT / 100)
s = min((SW - 2 * (m + BORDER)) / PW, (SH - 2 * (m + BORDER)) / PH)
iw, ih = PW * s, PH * s
il, it = (SW - iw) / 2, (SH - ih) / 2           # image area on screen


def screen(mode, dot=None):
    S = np.full((SH, SW, 3), 255, np.uint8)
    cv2.rectangle(S, (int(round(il - BORDER)), int(round(it - BORDER))),
                  (int(round(il + iw + BORDER)) - 1, int(round(it + ih + BORDER)) - 1), (0, 0, 0), -1)
    if mode == "picture":
        S[int(round(it)):int(round(it)) + int(round(ih)), int(round(il)):int(round(il)) + int(round(iw))] = \
            cv2.resize(pic, (int(round(iw)), int(round(ih))), interpolation=cv2.INTER_AREA)
    else:
        S[int(round(it)):int(round(it)) + int(round(ih)), int(round(il)):int(round(il)) + int(round(iw))] = 255
    if dot is not None:
        cx, cy = il + dot[0] * iw, it + dot[1] * ih
        cv2.circle(S, (int(cx), int(cy)), 22, (0, 0, 230), -1, cv2.LINE_AA)
        cv2.circle(S, (int(cx), int(cy)), 5, (0, 0, 0), -1, cv2.LINE_AA)
    # laptop: black bezel + silver body around the screen
    L = np.full((SH + 160, SW + 160, 3), (190, 190, 195), np.uint8)
    L[40:40 + SH + 80, 40:40 + SW + 80] = 15
    L[80:80 + SH, 80:80 + SW] = S
    return L


LX0 = 80                                        # screen origin inside the laptop canvas
MM_PER_PX = 0.2
def canvas_to_mm(u, v, Lshape):
    h, w = Lshape[:2]
    return np.stack([(u - w / 2) * MM_PER_PX, (v - h / 2) * MM_PER_PX, np.zeros_like(u)], -1)

# ---------------- camera
W, H = 1600, 1200
K = np.array([[760., 0, 800], [0, 760., 600], [0, 0, 1]])
D = np.array([-0.13, 0.11, 0.0005, -0.0003, -0.03])
grid = np.stack(np.meshgrid(np.arange(W, dtype=np.float32), np.arange(H, dtype=np.float32)), -1).reshape(-1, 1, 2)
und = cv2.undistortPoints(grid, K, D, P=K).reshape(H, W, 2)
map_x, map_y = und[..., 0].astype(np.float32), und[..., 1].astype(np.float32)


def pose(t):
    yaw = np.radians(4 * np.sin(2 * np.pi * t / 9) + 1.5)
    pitch = np.radians(3 * np.sin(2 * np.pi * t / 7 + 1) + 6)
    roll = np.radians(2.5 * np.sin(2 * np.pi * t / 11))
    R, _ = cv2.Rodrigues(np.array([pitch, yaw, roll]))
    tvec = np.array([25 * np.sin(2 * np.pi * t / 13), 60 + 15 * np.sin(2 * np.pi * t / 8), 600 + 30 * np.sin(2 * np.pi * t / 10)])
    return cv2.Rodrigues(R)[0], tvec


def project(P_mm, rvec, tvec, distort=True):
    pts, _ = cv2.projectPoints(P_mm.reshape(-1, 1, 3).astype(np.float64), rvec, tvec, K, D if distort else np.zeros(5))
    return pts.reshape(-1, 2)


def img_to_canvas(px, py):                   # picture px -> laptop-canvas px
    return LX0 + il + px * iw / PW, LX0 + it + py * ih / PH


# ---------------- timeline
FPS, GHZ = 30, 200
T_BLANK, T_DOT, T_GAP = 1.0, 2.0, 1.0
# same positions as the presenter (C = calibration, V = validation)
CAL = [(.5, .5), (.05, .05), (.95, .05), (.95, .95), (.05, .95)]
VAL = [(.25, .25), (.75, .25), (.75, .75), (.25, .75), (.5, .9)]
cents = pd.read_csv(TPL / "centroids.csv")
seq = cents.sample(len(cents), random_state=3)
segments = []                                 # (t0, t1, mode, dot, target_img_xy)
segments.append((0, T_BLANK, "blank", None, None))


def add_dots(t0, pts):
    for k, d in enumerate(pts):
        segments.append((t0 + k * T_DOT, t0 + (k + 1) * T_DOT, "dot", d, (d[0] * PW, d[1] * PH)))
    segments.append((t0 + len(pts) * T_DOT, t0 + len(pts) * T_DOT + T_GAP, "blank", None, None))
    return t0 + len(pts) * T_DOT + T_GAP


t = add_dots(T_BLANK, CAL)
t = add_dots(t, VAL)
t_pic0 = t
fix_targets = []
for r in seq.itertuples():
    dur = rng.uniform(0.35, 0.9)
    jitter = rng.normal(0, 8, 2)
    fix_targets.append((t, t + dur, (r.x + jitter[0], r.y + jitter[1]), r.ciu))
    t += dur
t_pic1 = t + 0.5
segments.append((t_pic0, t_pic1, "picture", None, None))
segments.append((t_pic1, t_pic1 + T_GAP, "blank", None, None))
T_END = add_dots(t_pic1 + T_GAP, VAL)        # validation again at the end

T0_NS = 1_700_000_000_000_000_000
frame_t = np.arange(0, T_END, 1 / FPS)
gaze_t = np.arange(0, T_END, 1 / GHZ)


def seg_at(tt):
    for sgm in segments:
        if sgm[0] <= tt < sgm[1]:
            return sgm
    return segments[-1]


def target_at(tt):
    """Ground-truth target in picture px + fixation id (None during saccades)."""
    sg = seg_at(tt)
    if sg[2] == "dot":
        return sg[4], ("dot", sg[0]) if tt - sg[0] > 0.06 else None
    if sg[2] == "picture":
        for k, (a, b, p, n) in enumerate(fix_targets):
            if a <= tt < b:
                return p, (k if tt - a > 0.04 else None)
        return fix_targets[-1][2], None
    return (PW / 2, PH / 2), None


# ---------------- render video
vw = cv2.VideoWriter(str(OUT / "scene_video.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
bg = np.clip(rng.normal(110, 25, (H, W, 3)), 0, 255).astype(np.uint8)
bg = cv2.GaussianBlur(bg, (0, 0), 6)
cv2.rectangle(bg, (100, 900), (1500, 1200), (70, 90, 120), -1)          # a desk
cache = {}
for i, tt in enumerate(frame_t):
    sg = seg_at(tt)
    key = (sg[2], sg[3])
    if key not in cache:
        cache[key] = screen(sg[2], sg[3])
    L = cache[key]
    rvec, tvec = pose(tt)
    h, w = L.shape[:2]
    corners_c = np.array([[0, 0], [w, 0], [w, h], [0, h]], float)
    P = canvas_to_mm(corners_c[:, 0], corners_c[:, 1], L.shape)
    dst = project(P, rvec, tvec, distort=False).astype(np.float32)
    Hm = cv2.getPerspectiveTransform(corners_c.astype(np.float32), dst)
    U = bg.copy()
    warped = cv2.warpPerspective(L, Hm, (W, H), flags=cv2.INTER_LINEAR)
    mask = cv2.warpPerspective(np.full(L.shape[:2], 255, np.uint8), Hm, (W, H)) > 0
    U[mask] = warped[mask]
    Dimg = cv2.remap(U, map_x, map_y, cv2.INTER_LINEAR, borderValue=(0, 0, 0))
    Dimg = cv2.GaussianBlur(Dimg, (3, 3), 0)
    vw.write(Dimg)
vw.release()

# ---------------- gaze
off = np.radians(OFFSET_DEG)
rows, truth, fix_rows = [], [], {}
for tt in gaze_t:
    p_img, fid = target_at(tt)
    rvec, tvec = pose(tt)
    cx, cy = img_to_canvas(np.array([p_img[0]]), np.array([p_img[1]]))
    P = canvas_to_mm(cx, cy, (SH + 160, SW + 160))
    # true direction in camera coords, then add offset + noise as small rotations
    R, _ = cv2.Rodrigues(rvec)
    ray = R @ P[0] + tvec
    ray /= np.linalg.norm(ray)
    az, el = np.arctan2(ray[0], ray[2]), np.arctan2(ray[1], np.hypot(ray[0], ray[2]))
    grad = np.radians(GRAD_DEG * (p_img[1] / PH - 0.5))
    az += off[0] + np.radians(rng.normal(0, NOISE_DEG)); el += off[1] + grad + np.radians(rng.normal(0, NOISE_DEG))
    d = np.array([np.sin(az) * np.cos(el), np.sin(el), np.cos(az) * np.cos(el)])
    g, _ = cv2.projectPoints(d.reshape(1, 1, 3), np.zeros(3), np.zeros(3), K, D)
    gx, gy = g.ravel()
    rows.append((int(T0_NS + tt * 1e9), gx, gy, fid))
    truth.append((int(T0_NS + tt * 1e9), p_img[0], p_img[1], fid))

ids, fixes, cur, nid = [], [], None, 0
for (tns, gx, gy, fid), tr in zip(rows, truth):
    if fid is None:
        cur = None; ids.append(""); continue
    if fid != cur:
        nid += 1; cur = fid
        fixes.append({"id": nid, "start": tns, "xs": [], "truth": (tr[1], tr[2]), "kind": "dot" if isinstance(fid, tuple) else "picture"})
    fixes[-1]["xs"].append((gx, gy)); fixes[-1]["end"] = tns
    ids.append(nid)

gaze = pd.DataFrame({"section id": "s1", "recording id": "r1", "timestamp [ns]": [r[0] for r in rows],
                     "gaze x [px]": [r[1] for r in rows], "gaze y [px]": [r[2] for r in rows],
                     "worn": 1, "fixation id": ids, "blink id": "", "azimuth [deg]": 0, "elevation [deg]": 0})
gaze.to_csv(OUT / "gaze.csv", index=False)
fx = pd.DataFrame([{"section id": "s1", "recording id": "r1", "fixation id": f["id"],
                    "start timestamp [ns]": f["start"], "end timestamp [ns]": f["end"],
                    "duration [ms]": (f["end"] - f["start"]) / 1e6,
                    "fixation x [px]": np.mean([p[0] for p in f["xs"]]),
                    "fixation y [px]": np.mean([p[1] for p in f["xs"]]),
                    "azimuth [deg]": 0, "elevation [deg]": 0} for f in fixes])
fx.to_csv(OUT / "fixations.csv", index=False)
pd.DataFrame({"section id": "s1", "recording id": "r1",
              "timestamp [ns]": (T0_NS + frame_t * 1e9).astype(np.int64)}).to_csv(OUT / "world_timestamps.csv", index=False)
json.dump({"camera_matrix": K.tolist(), "distortion_coefficients": D.tolist(), "serial_number": "SYNTH"},
          open(OUT / "scene_camera.json", "w"), indent=2)
pd.DataFrame([{"event": "stimulus_on", "border_px": BORDER, "img_w": iw, "img_h": ih}]).to_csv(OUT / "presenter_log.csv", index=False)
pd.DataFrame([{"fixation id": f["id"], "kind": f["kind"], "true_x_img": f["truth"][0], "true_y_img": f["truth"][1]}
              for f in fixes]).to_csv(OUT / "ground_truth_fixations.csv", index=False)
print(f"{len(frame_t)} frames, {len(gaze)} gaze samples, {len(fx)} fixations -> {OUT}")
