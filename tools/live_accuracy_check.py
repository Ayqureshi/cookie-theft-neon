"""
live_accuracy_check.py - live gaze-accuracy check for Neon during the calibration dots.

Watches Neon's scene camera + gaze in real time, finds the red calibration dot on the
screen, and shows the angle (in degrees) between where Neon says the person is looking
and where the dot actually is. After the 5 dots it shows a per-dot summary.

Setup (once, on your laptop):
    pip install pupil-labs-realtime-api opencv-python numpy

Run:
    python live_accuracy_check.py                     # finds the Neon phone automatically
    python live_accuracy_check.py --ip 192.168.1.23   # or give the phone's IP (shown in the Companion app)
    python live_accuracy_check.py --pid P01 --threshold 2.0
    python live_accuracy_check.py --demo              # simulated data, no Neon needed (to try it out)

Keys in the video window:  R = reset (before re-running the dots)   Q / Esc = quit

The laptop and the Neon phone must be on the same network. If the phone isn't found
(common on eduroam / university Wi-Fi), put both on the phone's hotspot.
"""
import argparse, csv, sys, time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

DOT_NAMES = ["centre", "top_left", "top_right", "bottom_right", "bottom_left"]  # presenter order (key C)
VAL_NAMES = ["v_top_left", "v_top_right", "v_bottom_right", "v_bottom_left", "v_bottom_centre"]  # key V
# normalised positions on the picture (same as the presenter and tools/neon_pipeline.py)
CAL_POS = {"centre": (.5, .5), "top_left": (.05, .05), "top_right": (.95, .05),
           "bottom_right": (.95, .95), "bottom_left": (.05, .95)}
VAL_POS = {"v_top_left": (.25, .25), "v_top_right": (.75, .25), "v_bottom_right": (.75, .75),
           "v_bottom_left": (.25, .75), "v_bottom_centre": (.5, .9)}


# --------------------------------------------------------------------------- geometry
class AngleCalc:
    """Angle between two scene-camera pixels, using the camera intrinsics."""

    def __init__(self, K, D):
        self.K = np.asarray(K, float).reshape(3, 3)
        self.D = np.asarray(D, float).reshape(-1)

    def rays(self, pts):
        pts = np.asarray(pts, float).reshape(-1, 1, 2)
        n = cv2.undistortPoints(pts, self.K, self.D).reshape(-1, 2)
        r = np.hstack([n, np.ones((len(n), 1))])
        return r / np.linalg.norm(r, axis=1, keepdims=True)

    def angle_deg(self, p, q):
        a, b = self.rays([p, q])
        return float(np.degrees(np.arccos(np.clip(a @ b, -1, 1))))

    def offset_deg(self, gaze, dot):
        """Horizontal / vertical offset of gaze from dot in degrees (+x right, +y down)."""
        g, d = self.rays([gaze, dot])
        dx = np.degrees(np.arctan2(g[0], g[2]) - np.arctan2(d[0], d[2]))
        dy = np.degrees(np.arctan2(g[1], g[2]) - np.arctan2(d[1], d[2]))
        return float(dx), float(dy)

    def angles_deg(self, p):
        """Direction of a scene pixel as (horizontal, vertical) angle in degrees."""
        r = self.rays([p])[0]
        return float(np.degrees(np.arctan2(r[0], r[2]))), float(np.degrees(np.arctan2(r[1], r[2])))


# --------------------------------------------------------------------------- live gaze correction
def fit_correction(rows):
    """Affine correction in angle space (gaze angle -> dot angle) from the calibration rows'
    sample pairs. Returns a 3x2 matrix M ([ax ay 1] @ M = corrected angle) or None."""
    G = [p for r in rows for p in r.get("pairs", [])]
    if len({r["dot"] for r in rows if r.get("pairs")}) < 4 or len(G) < 20:
        return None
    G = np.array(G, float)                       # columns: gaze ax, ay, dot ax, ay
    M, *_ = np.linalg.lstsq(np.c_[G[:, :2], np.ones(len(G))], G[:, 2:], rcond=None)
    return M


def corrected_rows(rows, M):
    """Copy of the summary rows with error/offsets recomputed after applying M."""
    out = []
    for r in rows:
        P = np.array(r.get("pairs", []), float).reshape(-1, 4)
        if M is None or not len(P):
            out.append(r); continue
        g = np.c_[P[:, :2], np.ones(len(P))] @ M
        o = g - P[:, 2:]
        e = np.hypot(o[:, 0], o[:, 1])
        out.append({**r, "median_deg": float(np.median(e)), "dx_deg": float(np.median(o[:, 0])),
                    "dy_deg": float(np.median(o[:, 1])), "offsets": o})
    return out


# --------------------------------------------------------------------------- red-dot detection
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


# --------------------------------------------------------------------------- dot sequencing
class DotTracker:
    """Splits the stream into separate dots and collects the error for each."""

    def __init__(self, settle_s=0.3, jump_px=60, gone_s=0.6, names=None):
        self.settle_s, self.jump_px, self.gone_s = settle_s, jump_px, gone_s
        self.names = names or DOT_NAMES
        self.reset()

    def reset(self):
        self.dots = []          # list of dicts: name, errors[]
        self.cur = None         # current dot dict
        self.last_pos = None
        self.start_t = None
        self.last_seen = None
        self.finished = False

    def update(self, t, dot_pos, err, offset=None, pair=None):
        """Feed one frame. Returns True if this frame's error was counted.
        pair = (gaze ax, ay, dot ax, ay) in degrees, kept for fitting a correction."""
        if dot_pos is None:
            if self.cur is not None and self.last_seen is not None and t - self.last_seen > self.gone_s:
                self._close()
                if len(self.dots) >= 1:
                    self.finished = True
            return False

        new_dot = (self.cur is None or
                   (self.last_pos is not None and np.hypot(dot_pos[0] - self.last_pos[0],
                                                          dot_pos[1] - self.last_pos[1]) > self.jump_px))
        if new_dot:
            self._close()
            idx = len(self.dots)
            self.cur = {"name": self.names[idx] if idx < len(self.names) else f"dot_{idx + 1}",
                        "errors": [], "offsets": [], "pairs": []}
            self.start_t = t
            self.finished = False
        self.last_pos, self.last_seen = dot_pos, t

        if err is not None and t - self.start_t >= self.settle_s:
            self.cur["errors"].append(err)
            if offset is not None:
                self.cur["offsets"].append(offset)
            if pair is not None:
                self.cur["pairs"].append(pair)
            return True
        return False

    def _close(self):
        if self.cur is not None:
            self.dots.append(self.cur)
            self.cur = None

    def summary(self):
        rows = []
        for d in self.dots:
            e = np.array(d["errors"])
            o = np.array(d.get("offsets", [])).reshape(-1, 2)
            rows.append({"dot": d["name"], "n_frames": len(e),
                         "median_deg": float(np.median(e)) if len(e) else np.nan,
                         "dx_deg": float(np.median(o[:, 0])) if len(o) else np.nan,
                         "dy_deg": float(np.median(o[:, 1])) if len(o) else np.nan,
                         "offsets": o, "pairs": list(d.get("pairs", []))})
        return rows


# --------------------------------------------------------------------------- data sources
class NeonSource:
    def __init__(self, ip=None, port=8080):
        from pupil_labs.realtime_api.simple import Device, discover_one_device
        if ip:
            print(f"Connecting to Neon at {ip}:{port} ...")
            self.dev = Device(address=ip, port=port)
        else:
            print("Searching for the Neon phone on this network (up to 10 s) ...")
            self.dev = discover_one_device(max_search_duration_seconds=10)
            if self.dev is None:
                sys.exit("No Neon found. Check the phone and laptop are on the same network, "
                         "or pass --ip with the address shown in the Companion app.")
        print(f"Connected: {self.dev.phone_name} ({self.dev.phone_ip})")
        cal = self.dev.get_calibration()
        K = self._field(cal, "scene_camera_matrix")
        D = self._field(cal, "scene_distortion_coefficients")
        self.angle = AngleCalc(K, D)

    @staticmethod
    def _field(cal, name):
        try:
            v = getattr(cal, name)
        except Exception:
            v = cal[name]
        return np.asarray(v, float)

    def read(self):
        item = self.dev.receive_matched_scene_video_frame_and_gaze(timeout_seconds=2)
        if item is None:
            return None
        g = item.gaze
        return (item.frame.timestamp_unix_seconds, item.frame.bgr_pixels,
                (float(g.x), float(g.y)), bool(getattr(g, "worn", True)))

    def close(self):
        self.dev.close()


class DemoSource:
    """Simulated Neon: a 1600x1200 scene with the 5 dots and slightly-off gaze."""

    W, H = 1600, 1200

    def __init__(self, offset_deg=(-0.8, 0.4), grad_deg=1.6, noise_px=4, end_after=13.0):
        f = 760.0
        self.K = np.array([[f, 0, self.W / 2], [0, f, self.H / 2], [0, 0, 1]])
        self.D = np.array([-0.13, 0.11, 0, 0, 0.0, 0, 0, 0])
        self.angle = AngleCalc(self.K, self.D)
        self.t0 = time.time()
        # like P01: gaze reads left and low, increasingly low towards the bottom of the picture
        self.offset_px = np.array(offset_deg) * f * np.pi / 180
        self.grad_px = grad_deg * f * np.pi / 180
        self.noise_px = noise_px
        self.kind = "calibration"
        self.rng = np.random.default_rng(0)
        self.end_after = end_after

    def _pos(self, nx, ny):                         # picture spans 511 x 356 px in the demo scene
        return 800 + (nx - .5) * 511, 600 + (ny - .5) * 356

    def restart(self, kind="calibration"):
        self.t0 = time.time()
        self.kind = kind

    def read(self):
        t = time.time() - self.t0
        time.sleep(1 / 30)
        img = np.full((self.H, self.W, 3), 255, np.uint8)
        cv2.rectangle(img, (500, 380), (1100, 820), (0, 0, 0), 14)  # the black border
        phase = t - 1.0                                              # 1 s blank, then 2 s per dot
        gaze = np.array([800.0, 600.0])
        if 0 <= phase < 10:
            names, pos = (VAL_NAMES, VAL_POS) if self.kind == "validation" else (DOT_NAMES, CAL_POS)
            name = names[int(phase // 2)]
            nx, ny = pos[name]
            p = np.array(self._pos(nx, ny), float)
            cv2.circle(img, tuple(int(v) for v in p), 9, (0, 0, 220), -1)
            cv2.circle(img, tuple(int(v) for v in p), 2, (0, 0, 0), -1)
            since = phase % 2
            target = p + self.offset_px + np.array([0, self.grad_px * (ny - .5)])
            gaze = target if since > 0.2 else gaze + (target - gaze) * since / 0.2
        gaze = gaze + self.rng.normal(0, self.noise_px, 2)
        if self.end_after is not None and t > self.end_after:
            return None
        return (time.time(), img, (float(gaze[0]), float(gaze[1])), True)

    def close(self):
        pass


# --------------------------------------------------------------------------- display
def draw(frame, gaze, dot, err_live, thr, tracker, scale, worn):
    img = cv2.resize(frame, None, fx=scale, fy=scale)
    G = (int(gaze[0] * scale), int(gaze[1] * scale))
    if dot is not None:
        Dp = (int(dot[0] * scale), int(dot[1] * scale))
        cv2.drawMarker(img, Dp, (255, 120, 0), cv2.MARKER_CROSS, 22, 2)
        cv2.line(img, Dp, G, (120, 120, 120), 1)
    cv2.circle(img, G, 14, (0, 200, 255), 3)

    def text(s, y, col=(30, 30, 30), sz=0.7):
        cv2.putText(img, s, (14, y), cv2.FONT_HERSHEY_SIMPLEX, sz, (255, 255, 255), 4, cv2.LINE_AA)
        cv2.putText(img, s, (14, y), cv2.FONT_HERSHEY_SIMPLEX, sz, col, 2, cv2.LINE_AA)

    y = 34
    if not worn:
        text("GLASSES NOT WORN", y, (0, 0, 220)); y += 32
    if err_live is not None:
        col = (0, 160, 0) if err_live <= thr else (0, 0, 220)
        name = tracker.cur["name"] if tracker.cur else ""
        text(f"{name}  error {err_live:.1f} deg", y, col, 0.9); y += 36
    elif not tracker.finished:
        text("waiting for red dot ...", y); y += 32

    rows = tracker.summary()
    if rows:
        for r in rows:
            m = r["median_deg"]
            ok = not np.isnan(m) and m <= thr
            text(f"{r['dot']:<13} {m:4.1f} deg" if not np.isnan(m) else f"{r['dot']:<13}  --",
                 y, (0, 160, 0) if ok else (0, 0, 220), 0.6); y += 24
    if tracker.finished:
        good = [r for r in rows if not np.isnan(r["median_deg"])]
        allok = len(good) >= 5 and all(r["median_deg"] <= thr for r in good)
        text("OK - go ahead (S)" if allok else "REDO: fix fit / offset correction, then C again  (R to reset)",
             y + 10, (0, 160, 0) if allok else (0, 0, 220), 0.7)
    text("R reset   Q quit", img.shape[0] - 14, (90, 90, 90), 0.5)
    return img


# --------------------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--ip", help="Neon phone IP (else auto-discover)")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--pid", default="unknown", help="participant ID for the saved summary")
    ap.add_argument("--threshold", type=float, default=2.0, help="OK limit in degrees (default 2.0)")
    ap.add_argument("--settle", type=float, default=0.3, help="seconds ignored after each dot appears")
    ap.add_argument("--scale", type=float, default=0.5, help="display size of the video window")
    ap.add_argument("--demo", action="store_true", help="simulated data, no Neon needed")
    a = ap.parse_args()

    src = DemoSource() if a.demo else NeonSource(a.ip, a.port)
    tracker = DotTracker(settle_s=a.settle)
    recent = deque(maxlen=10)
    saved_for = None
    win = "Neon live accuracy check"
    cv2.namedWindow(win, cv2.WINDOW_NORMAL)
    try:
        while True:
            r = src.read()
            if r is None:
                if a.demo:
                    break
                continue
            t, frame, gaze, worn = r
            dot = find_red_dot(frame)
            err = src.angle.angle_deg(gaze, dot) if dot is not None else None
            if tracker.update(t, dot, err):
                recent.append(err)
            elif dot is None:
                recent.clear()
            live = float(np.median(recent)) if recent else None

            cv2.imshow(win, draw(frame, gaze, dot, live, a.threshold, tracker, a.scale, worn))

            if tracker.finished and saved_for is not tracker.dots[-1]:
                saved_for = tracker.dots[-1]
                save_summary(tracker.summary(), a.pid, a.threshold)

            k = cv2.waitKey(1) & 0xFF
            if k in (ord("q"), 27):
                break
            if k == ord("r"):
                tracker.reset(); recent.clear(); saved_for = None
                print("\n-- reset --")
        if a.demo:
            cv2.waitKey(2500)
    finally:
        src.close()
        cv2.destroyAllWindows()


def save_summary(rows, pid, thr):
    print(f"\nAccuracy check ({pid})")
    for r in rows:
        m = r["median_deg"]
        flag = "" if (not np.isnan(m) and m <= thr) else "  <-- over threshold"
        print(f"  {r['dot']:<13} {m:5.2f} deg  ({r['n_frames']} frames){flag}")
    out = Path("accuracy_checks.csv")
    new = not out.exists()
    with out.open("a", newline="") as fh:
        w = csv.writer(fh)
        if new:
            w.writerow(["time", "participant", "dot", "median_error_deg", "n_frames", "threshold_deg"])
        now = datetime.now().isoformat(timespec="seconds")
        for r in rows:
            w.writerow([now, pid, r["dot"], f"{r['median_deg']:.3f}", r["n_frames"], thr])
    print(f"  saved to {out.resolve()}")


if __name__ == "__main__":
    main()
