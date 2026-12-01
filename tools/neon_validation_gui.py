"""
neon_validation_gui.py - EyeLink-style validation screen for Pupil Labs Neon.

Live scene video on the left; on the right a validation map with the 5 targets, where
the gaze landed for each one, the error per target, the average and maximum error and a
GOOD / FAIR / POOR rating. Accept saves the result to validations.csv.

Needs live_accuracy_check.py in the same folder.

Setup (once):
    pip install pupil-labs-realtime-api opencv-python numpy pillow

Run:
    python neon_validation_gui.py
    (click "Demo" to try it without the glasses)

Session flow (EyeLink-style: calibrate, then validate):
    1. Type the participant ID, click Connect (leave IP blank to auto-find the phone).
    2. Click "Calibrate", then press C in the presenter. 5 dots; a gaze correction is fitted
       from them (the pipeline fits its own from the same dots in the recording).
    3. Click "Validate", then press V in the presenter. 5 dots at OTHER places; the rating is
       the error after the correction, i.e. the accuracy you can expect in the analysis.
    4. Accept (saves both to validations.csv) or Redo (fix the fit / offset correction first).
    Repeat Validate at the end of the session (Phase = end) to check the glasses didn't slip.
"""
import csv, queue, threading
from datetime import datetime
from pathlib import Path
import tkinter as tk
from tkinter import ttk, messagebox

import cv2
import numpy as np
from PIL import Image, ImageTk

import live_accuracy_check as core

# ---- rating rules (degrees). Neon's typical accuracy is ~1.3-1.8 deg; adjust to taste.
GOOD = {"avg": 1.5, "max": 2.0}
FAIR = {"avg": 2.0, "max": 3.0}
RATING_COLOUR = {"GOOD": "#1a8f3a", "FAIR": "#c98a00", "POOR": "#c62828"}

# Target layout for the map (normalised: 0..1 across the picture, matching the presenter)
TARGET_POS = {"calibration": core.CAL_POS, "validation": core.VAL_POS}
NAMES = {"calibration": core.DOT_NAMES, "validation": core.VAL_NAMES}
KEY = {"calibration": "C", "validation": "V"}
LABEL = {"centre": "Centre", "top_left": "Top left", "top_right": "Top right",
         "bottom_right": "Bottom right", "bottom_left": "Bottom left",
         "v_top_left": "V top left", "v_top_right": "V top right", "v_bottom_right": "V bottom right",
         "v_bottom_left": "V bottom left", "v_bottom_centre": "V bottom centre"}
CSV_COLS = ["time", "participant", "phase", "kind", "target", "error_deg", "horiz_offset_deg",
            "vert_offset_deg", "n_frames", "avg_error_deg", "max_error_deg", "rating",
            "raw_error_deg", "raw_avg_error_deg", "corrected"]


def _upgrade_csv(path):
    """Bring an older validations.csv (no 'kind' / raw / corrected columns) to the current columns.
    Old rows were 5-dot runs at the calibration positions, uncorrected. A backup is kept."""
    if not path.exists():
        return
    with path.open(newline="") as fh:
        rd = csv.DictReader(fh)
        if rd.fieldnames == CSV_COLS:
            return
        rows = list(rd)
    backup = path.with_name(path.stem + "_before_upgrade.csv")
    if not backup.exists():
        backup.write_bytes(path.read_bytes())
    with path.open("w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=CSV_COLS)
        w.writeheader()
        for r in rows:
            r.setdefault("kind", "calibration")
            r.setdefault("raw_error_deg", r.get("error_deg", ""))
            r.setdefault("raw_avg_error_deg", r.get("avg_error_deg", ""))
            r.setdefault("corrected", 0)
            w.writerow({c: r.get(c, "") for c in CSV_COLS})


def rate(avg, mx):
    if avg <= GOOD["avg"] and mx <= GOOD["max"]:
        return "GOOD"
    if avg <= FAIR["avg"] and mx <= FAIR["max"]:
        return "FAIR"
    return "POOR"


class LatestQueue(queue.Queue):
    """Bounded queue that drops the oldest item instead of blocking (GUI never lags behind)."""

    def put(self, item, block=True, timeout=None):
        while self.full():
            try:
                self.get_nowait()
            except queue.Empty:
                break
        super().put(item, block=False)


# --------------------------------------------------------------------------- worker thread
class Worker(threading.Thread):
    """Reads Neon frames, finds the dot, measures the error, posts results to the GUI."""

    def __init__(self, src, out_q):
        super().__init__(daemon=True)
        self.src, self.q = src, out_q
        self.lock = threading.Lock()
        self.tracker = core.DotTracker(settle_s=0.3)
        self.collecting = False
        self.finished_event = False
        self.stop_flag = False

    def arm(self, kind="calibration"):
        with self.lock:
            self.tracker = core.DotTracker(settle_s=0.3, names=NAMES[kind])
            self.collecting = True
        if hasattr(self.src, "restart"):
            self.src.restart(kind)

    def disarm(self):
        with self.lock:
            self.collecting = False

    def run(self):
        recent = []
        while not self.stop_flag:
            try:
                r = self.src.read()
            except Exception as e:  # connection dropped etc.
                self.q.put(("error", str(e)))
                return
            if r is None:
                continue
            t, frame, gaze, worn = r
            dot = core.find_red_dot(frame)
            err = off = pair = None
            if dot is not None:
                err = self.src.angle.angle_deg(gaze, dot)
                off = self.src.angle.offset_deg(gaze, dot)
                pair = (*self.src.angle.angles_deg(gaze), *self.src.angle.angles_deg(dot))
            with self.lock:
                finished_now = False
                if self.collecting:
                    counted = self.tracker.update(t, dot, err, off, pair)
                    recent = (recent + [err])[-10:] if counted else ([] if dot is None else recent)
                    if self.tracker.finished:
                        self.collecting = False
                        self.finished_event = True
                        finished_now = True
                live = float(np.median(recent)) if recent else None
                cur = self.tracker.cur["name"] if self.tracker.cur else None
                rows = self.tracker.summary()
            self.q.put(("frame", frame, gaze, dot, live, cur, worn))
            self.q.put(("rows", rows, finished_now))


# --------------------------------------------------------------------------- GUI
class App:
    def __init__(self, root):
        self.root = root
        root.title("Neon validation")
        root.geometry("1280x800")
        root.minsize(1100, 700)
        self.q = LatestQueue(maxsize=8)
        self.worker = None
        self.src = None
        self.rows = []
        self.result = None
        self.history = []
        self.kind = "calibration"      # what the current / last run is
        self.M = None                  # live gaze correction from the last calibration
        self._build()
        root.after(30, self._poll)
        root.protocol("WM_DELETE_WINDOW", self._quit)

    # ---- layout
    def _build(self):
        s = ttk.Style()
        try:
            s.theme_use("clam")
        except tk.TclError:
            pass
        s.configure("Big.TLabel", font=("Helvetica", 26, "bold"))
        s.configure("Head.TLabel", font=("Helvetica", 12, "bold"))
        s.configure("Treeview", rowheight=24, font=("Helvetica", 11))
        s.configure("Treeview.Heading", font=("Helvetica", 11, "bold"))

        top = ttk.Frame(self.root, padding=(10, 8))
        top.pack(fill="x")
        ttk.Label(top, text="Participant").pack(side="left")
        self.pid = tk.StringVar(value="P01")
        ttk.Entry(top, textvariable=self.pid, width=8).pack(side="left", padx=(4, 14))
        ttk.Label(top, text="Phase").pack(side="left")
        self.phase = tk.StringVar(value="start")
        ttk.Combobox(top, textvariable=self.phase, values=["start", "end", "extra"],
                     width=7, state="readonly").pack(side="left", padx=(4, 14))
        ttk.Label(top, text="Phone IP (blank = auto)").pack(side="left")
        self.ip = tk.StringVar()
        ttk.Entry(top, textvariable=self.ip, width=15).pack(side="left", padx=(4, 8))
        self.btn_connect = ttk.Button(top, text="Connect", command=self.connect)
        self.btn_connect.pack(side="left")
        ttk.Button(top, text="Demo", command=self.demo).pack(side="left", padx=4)
        self.status = ttk.Label(top, text="Not connected", foreground="#888")
        self.status.pack(side="left", padx=14)

        body = ttk.Frame(self.root, padding=(10, 0, 10, 10))
        body.pack(fill="both", expand=True)
        body.columnconfigure(0, weight=1)
        body.columnconfigure(1, weight=0, minsize=470)
        body.rowconfigure(0, weight=1)

        # left: live video
        left = ttk.Frame(body)
        left.grid(row=0, column=0, sticky="nsew", padx=(0, 10))
        ttk.Label(left, text="Scene camera (live)", style="Head.TLabel").pack(anchor="w")
        vbox = tk.Frame(left, bg="#222")
        vbox.pack(fill="both", expand=True, pady=(4, 0))
        vbox.pack_propagate(False)            # the image never resizes its own container
        self.vbox = vbox
        self.video = tk.Label(vbox, bg="#222")
        self.video.pack(fill="both", expand=True)
        self.live_lbl = ttk.Label(left, text="", font=("Helvetica", 16, "bold"))
        self.live_lbl.pack(anchor="w", pady=4)

        # right: map, table, rating, buttons
        right = ttk.Frame(body, width=470)
        right.grid(row=0, column=1, sticky="nsew")
        right.pack_propagate(False)
        self.map_title = ttk.Label(right, text="Calibration map", style="Head.TLabel")
        self.map_title.pack(anchor="w")
        self.map = tk.Canvas(right, width=460, height=290, bg="white",
                             highlightthickness=1, highlightbackground="#ccc")
        self.map.pack(fill="x", pady=(4, 8))

        cols = ("err", "dx", "dy", "n")
        self.table = ttk.Treeview(right, columns=cols, height=5)
        self.table.heading("#0", text="Target")
        for c, h in zip(cols, ("Error °", "Horiz °", "Vert °", "Frames")):
            self.table.heading(c, text=h)
            self.table.column(c, width=78, anchor="e", stretch=False)
        self.table.column("#0", width=130, stretch=False)
        self.table.tag_configure("bad", foreground=RATING_COLOUR["POOR"])
        self.table.pack(fill="x")

        res = ttk.Frame(right)
        res.pack(fill="x", pady=10)
        self.rating_lbl = ttk.Label(res, text="—", style="Big.TLabel")
        self.rating_lbl.pack(side="left")
        self.summary_lbl = ttk.Label(res, text="", font=("Helvetica", 12))
        self.summary_lbl.pack(side="left", padx=14)

        btns = ttk.Frame(right)
        btns.pack(fill="x")
        self.btn_cal = ttk.Button(btns, text="Calibrate (C)", command=lambda: self.start("calibration"),
                                  state="disabled")
        self.btn_cal.pack(side="left")
        self.btn_val = ttk.Button(btns, text="Validate (V)", command=lambda: self.start("validation"),
                                  state="disabled")
        self.btn_val.pack(side="left", padx=6)
        self.btn_accept = ttk.Button(btns, text="Accept & save", command=self.accept, state="disabled")
        self.btn_accept.pack(side="left")
        self.btn_redo = ttk.Button(btns, text="Redo", command=lambda: self.start(self.kind), state="disabled")
        self.btn_redo.pack(side="left", padx=6)

        ttk.Label(right, text=f"GOOD: avg ≤ {GOOD['avg']}°, max ≤ {GOOD['max']}°   ·   "
                              f"FAIR: avg ≤ {FAIR['avg']}°, max ≤ {FAIR['max']}°",
                  foreground="#777").pack(anchor="w", pady=(6, 10))

        ttk.Label(right, text="This session", style="Head.TLabel").pack(anchor="w")
        self.hist = ttk.Treeview(right, columns=("pid", "phase", "kind", "avg", "max", "rating"),
                                 show="headings", height=4)
        for c, h, w in zip(("pid", "phase", "kind", "avg", "max", "rating"),
                           ("Participant", "Phase", "Run", "Avg °", "Max °", "Rating"), (80, 55, 95, 60, 60, 80)):
            self.hist.heading(c, text=h)
            self.hist.column(c, width=w, anchor="center", stretch=False)
        self.hist.pack(fill="both", expand=True)
        self._draw_map([])

    # ---- connection
    def _start_worker(self, src, label):
        self._stop_worker()
        self.src = src
        self.worker = Worker(src, self.q)
        self.worker.start()
        self.status.config(text=label, foreground="#1a8f3a")
        self.btn_cal.config(state="normal")
        self.btn_val.config(state="normal")

    def connect(self):
        self.status.config(text="Searching for Neon ...", foreground="#c98a00")
        self.root.update_idletasks()

        def go():
            try:
                src = core.NeonSource(self.ip.get().strip() or None)
                name = f"Connected: {src.dev.phone_name} ({src.dev.phone_ip})"
                self.root.after(0, lambda: self._start_worker(src, name))
            except SystemExit as e:          # bind the text now: Python clears 'e' after the block
                msg = str(e)
                self.root.after(0, lambda: self._conn_fail(msg))
            except Exception as e:
                msg = f"{type(e).__name__}: {e}"
                self.root.after(0, lambda: self._conn_fail(msg))
        threading.Thread(target=go, daemon=True).start()

    def _conn_fail(self, msg):
        self.status.config(text="Not connected", foreground="#c62828")
        messagebox.showerror("Could not connect", msg + "\n\nCheck that the laptop and the Neon phone are on "
                             "the same network (try the phone's hotspot), or type the phone's IP.")

    def demo(self):
        self._start_worker(core.DemoSource(end_after=None), "Demo mode (simulated Neon)")

    def _stop_worker(self):
        if self.worker:
            self.worker.stop_flag = True
        if self.src:
            try:
                self.src.close()
            except Exception:
                pass
        self.worker = self.src = None

    # ---- validation flow
    def start(self, kind="calibration"):
        if not self.worker:
            return
        if kind == "validation" and self.M is None and not messagebox.askyesno(
                "No calibration yet", "There is no calibration in this session, so validation will show "
                "the raw (uncorrected) error.\n\nValidate anyway?"):
            return
        self.kind = kind
        self.worker.arm(kind)
        self.result = None
        self.rows = []
        self.map_title.config(text=f"{kind.capitalize()} map")
        self.rating_lbl.config(text="Waiting for dots…", foreground="#555")
        self.summary_lbl.config(text=f"Press {KEY[kind]} in the presenter")
        for b in (self.btn_accept, self.btn_redo):
            b.config(state="disabled")
        self._fill_table([])
        self._draw_map([])

    @staticmethod
    def _stats(rows):
        good = [r for r in rows if not np.isnan(r["median_deg"])]
        errs = [r["median_deg"] for r in good]
        return good, (float(np.mean(errs)) if errs else np.nan), (float(np.max(errs)) if errs else np.nan)

    def _finish(self, rows):
        raw_good, raw_avg, raw_max = self._stats(rows)
        if not raw_good:
            return
        corrected = False
        if self.kind == "calibration":
            self.M = core.fit_correction(rows)       # used by the following validation
            shown = rows
            extra = ("   correction fitted: now Validate (V)" if self.M is not None
                     else "   too few dots for a correction")
        else:
            corrected = self.M is not None
            shown = core.corrected_rows(rows, self.M) if corrected else rows
            extra = f"   (raw avg {raw_avg:.2f}°)" if corrected else "   (raw, no calibration)"
        good, avg, mx = self._stats(shown)
        n_all = len(NAMES[self.kind])
        rating = rate(avg, mx) if len(good) >= n_all else "POOR"
        note = "" if len(good) >= n_all else f"  (only {len(good)} of {n_all} targets)"
        worst = max(good, key=lambda r: r["median_deg"])
        self.result = {"kind": self.kind, "rows": shown, "raw_rows": rows, "avg": avg, "max": mx,
                       "raw_avg": raw_avg, "rating": rating, "corrected": corrected}
        self.rows = shown
        self._fill_table(shown)
        self._draw_map(shown)
        label = rating if self.kind == "validation" else f"{rating} (raw)"
        self.rating_lbl.config(text=label, foreground=RATING_COLOUR[rating])
        self.summary_lbl.config(text=f"avg {avg:.2f}°   max {mx:.2f}° "
                                     f"({LABEL.get(worst['dot'], worst['dot'])}){note}{extra}")
        self.btn_accept.config(state="normal")
        self.btn_redo.config(state="normal")

    def accept(self):
        if not self.result:
            return
        pid, phase = self.pid.get().strip() or "unknown", self.phase.get()
        out = Path("validations.csv")
        _upgrade_csv(out)
        new = not out.exists()
        now = datetime.now().isoformat(timespec="seconds")
        res = self.result
        raw_by = {r["dot"]: r["median_deg"] for r in res["raw_rows"]}
        with out.open("a", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=CSV_COLS)
            if new:
                w.writeheader()
            for r in res["rows"]:
                w.writerow({"time": now, "participant": pid, "phase": phase, "kind": res["kind"],
                            "target": r["dot"], "error_deg": f"{r['median_deg']:.3f}",
                            "horiz_offset_deg": f"{r['dx_deg']:.3f}", "vert_offset_deg": f"{r['dy_deg']:.3f}",
                            "n_frames": r["n_frames"], "avg_error_deg": f"{res['avg']:.3f}",
                            "max_error_deg": f"{res['max']:.3f}", "rating": res["rating"],
                            "raw_error_deg": f"{raw_by.get(r['dot'], np.nan):.3f}",
                            "raw_avg_error_deg": f"{res['raw_avg']:.3f}", "corrected": int(res["corrected"])})
        self.hist.insert("", 0, values=(pid, phase, res["kind"], f"{res['avg']:.2f}",
                                        f"{res['max']:.2f}", res["rating"]))
        self.btn_accept.config(state="disabled")
        self.summary_lbl.config(text=self.summary_lbl.cget("text") + "   ✓ saved")

    # ---- drawing
    def _fill_table(self, rows):
        self.table.delete(*self.table.get_children())
        for r in rows:
            m = r["median_deg"]
            vals = ("—", "—", "—", r["n_frames"]) if np.isnan(m) else \
                (f"{m:.2f}", f"{r['dx_deg']:+.2f}", f"{r['dy_deg']:+.2f}", r["n_frames"])
            bad = (not np.isnan(m)) and m > FAIR["max"]
            self.table.insert("", "end", text=LABEL.get(r["dot"], r["dot"]), values=vals,
                              tags=("bad",) if bad else ())

    def _draw_map(self, rows, current=None):
        c = self.map
        c.delete("all")
        W = int(c.winfo_width()) if c.winfo_width() > 10 else 460
        H = int(c.winfo_height()) if c.winfo_height() > 10 else 290
        m = 48
        x0, y0, x1, y1 = m, m, W - m, H - m
        c.create_rectangle(x0 - 8, y0 - 8, x1 + 8, y1 + 8, outline="#222", width=4)   # picture frame
        px_per_deg = 16                                                                 # map scale
        c.create_line(W - 20 - px_per_deg, H - 14, W - 20, H - 14, width=2, fill="#777")
        c.create_text(W - 20 - px_per_deg / 2, H - 24, text="1°", fill="#777", font=("Helvetica", 9))
        by = {r["dot"]: r for r in rows}
        for name, (nx, ny) in TARGET_POS[self.kind].items():
            tx, ty = x0 + nx * (x1 - x0), y0 + ny * (y1 - y0)
            r = by.get(name)
            active = (name == current)
            # target
            c.create_line(tx - 9, ty, tx + 9, ty, width=2, fill="#c62828" if active else "#333")
            c.create_line(tx, ty - 9, tx, ty + 9, width=2, fill="#c62828" if active else "#333")
            if r is not None and len(r["offsets"]):
                o = r["offsets"]
                if len(o) > 60:
                    o = o[np.linspace(0, len(o) - 1, 60).astype(int)]
                for dx, dy in o:
                    gx, gy = tx + dx * px_per_deg, ty + dy * px_per_deg
                    c.create_oval(gx - 1.5, gy - 1.5, gx + 1.5, gy + 1.5, fill="#7aa7e0", outline="")
                if not np.isnan(r["median_deg"]):
                    mx_, my_ = tx + r["dx_deg"] * px_per_deg, ty + r["dy_deg"] * px_per_deg
                    col = RATING_COLOUR["GOOD"] if r["median_deg"] <= GOOD["max"] else \
                        RATING_COLOUR["FAIR"] if r["median_deg"] <= FAIR["max"] else RATING_COLOUR["POOR"]
                    c.create_line(tx, ty, mx_, my_, fill=col, width=2)
                    c.create_oval(mx_ - 4, my_ - 4, mx_ + 4, my_ + 4, fill=col, outline="")
                    lx = tx + (16 if nx < .5 else -16) if nx != .5 else tx
                    ly = ty + (22 if ny <= .5 else -22)
                    c.create_text(lx, ly, text=f"{r['median_deg']:.1f}°", fill=col,
                                  font=("Helvetica", 11, "bold"),
                                  anchor="w" if nx < .5 else "e" if nx > .5 else "center")

    def _show_frame(self, frame, gaze, dot, live, cur, worn):
        img = frame.copy()
        G = (int(gaze[0]), int(gaze[1]))
        if dot is not None:
            D = (int(dot[0]), int(dot[1]))
            cv2.drawMarker(img, D, (255, 120, 0), cv2.MARKER_CROSS, 40, 3)
            cv2.line(img, D, G, (150, 150, 150), 2)
        cv2.circle(img, G, 26, (0, 200, 255), 5)
        vw = max(self.vbox.winfo_width(), 320)
        vh = max(self.vbox.winfo_height(), 240)
        s = min(vw / img.shape[1], vh / img.shape[0])
        img = cv2.resize(img, (int(img.shape[1] * s), int(img.shape[0] * s)), interpolation=cv2.INTER_AREA)
        photo = ImageTk.PhotoImage(Image.fromarray(cv2.cvtColor(img, cv2.COLOR_BGR2RGB)))
        self.video.config(image=photo)
        self.video.image = photo
        if not worn:
            self.live_lbl.config(text="Glasses not worn", foreground=RATING_COLOUR["POOR"])
        elif live is not None and cur:
            col = RATING_COLOUR["GOOD"] if live <= GOOD["max"] else \
                RATING_COLOUR["FAIR"] if live <= FAIR["max"] else RATING_COLOUR["POOR"]
            self.live_lbl.config(text=f"{LABEL.get(cur, cur)}: {live:.1f}°", foreground=col)
        elif self.worker and self.worker.collecting:
            self.live_lbl.config(text="Waiting for red dot…", foreground="#555")
        else:
            self.live_lbl.config(text="")

    # ---- event loop
    def _poll(self):
        latest_frame = latest_rows = None
        finished = False
        try:
            while True:
                item = self.q.get_nowait()
                if item[0] == "frame":
                    latest_frame = item[1:]
                elif item[0] == "rows":
                    latest_rows = item[1]
                    finished = finished or item[2]
                elif item[0] == "error":
                    self.status.config(text="Connection lost", foreground="#c62828")
                    messagebox.showerror("Neon", item[1])
                    self._stop_worker()
        except queue.Empty:
            pass
        if latest_frame:
            self._show_frame(*latest_frame)
        if latest_rows is not None and (self.worker and (self.worker.collecting or finished)):
            self.rows = latest_rows
            self._fill_table(latest_rows)
            cur = latest_frame[4] if latest_frame else None
            self._draw_map(latest_rows, current=cur if self.worker.collecting else None)
        if self.worker and self.worker.finished_event:
            self.worker.finished_event = False
            with self.worker.lock:
                self.rows = self.worker.tracker.summary()
            self._fill_table(self.rows)
            self._draw_map(self.rows)
            self._finish(self.rows)
        self.root.after(30, self._poll)

    def _quit(self):
        self._stop_worker()
        self.root.destroy()


if __name__ == "__main__":
    root = tk.Tk()
    App(root)
    root.mainloop()
