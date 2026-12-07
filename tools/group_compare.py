"""
group_compare.py - pick recordings from Pupil Cloud, process them, and compare people and groups.

    python tools/group_compare.py            (or double-click "Compare groups.command")

Opens a local page in the browser (served only on 127.0.0.1; the Pupil Cloud token stays in this
process and is never sent to the page). Three tabs:

    Recordings    your Pupil Cloud recordings; tick some, give each a participant ID and a group,
                  "Download & process" runs the whole pipeline (export -> data/<PID>/, then
                  neon_pipeline, align_speech (optional), features)
    Participants  everyone processed in results/, with quality numbers; set / change groups
    Compare       heatmap of one person, of the whole sample, or group A vs group B
                  (+ difference map), share of looking time per object, key features per group

Heatmaps: each participant's picture fixations, weighted by duration, smoothed by 1 degree (their
own pixels-per-degree), normalised to sum 1 - so every PERSON counts equally in an average.
Maps shown side by side share one colour scale.

Groups are stored in groups.csv (participant,group) next to data/ - git-ignored, it's participant
information. Needs the token in ~/.pupil_cloud_token (see CLAUDE.md).
"""
import argparse, io, json, subprocess, sys, threading, time, traceback, urllib.request, webbrowser, zipfile
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

import cv2
import numpy as np
import pandas as pd

TOOLS = Path(__file__).resolve().parent
ROOT = TOOLS.parent

API = "https://api.cloud.pupil-labs.com/v2/"
TOKEN_FILE = Path.home() / ".pupil_cloud_token"
DATA, RESULTS, TPL = ROOT / "data", ROOT / "results", ROOT / "aoi_template"
GROUPS = ROOT / "groups.csv"
SAFE = set("ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_-")


# ============================================================================ Pupil Cloud
def token():
    if not TOKEN_FILE.exists():
        raise RuntimeError(f"No Pupil Cloud token: put it in {TOKEN_FILE}")
    return TOKEN_FILE.read_text().strip()


def cloud(path, raw=False, timeout=60):
    req = urllib.request.Request(API + path, headers={"api-key": token()})
    r = urllib.request.urlopen(req, timeout=timeout)
    return r if raw else json.load(r)["result"]


def local_index():
    """recording id -> local participant folder (data/<PID>/cloud_id.txt)."""
    out = {}
    for f in DATA.glob("*/cloud_id.txt"):
        out[f.read_text().strip()] = f.parent.name
    return out


def list_recordings():
    idx = local_index()
    rows = []
    for w in cloud("workspaces"):
        try:
            wearers = {x["id"]: x.get("name", "") for x in cloud(f"workspaces/{w['id']}/wearers/")}
        except Exception:
            wearers = {}
        for r in cloud(f"workspaces/{w['id']}/recordings/"):
            if r.get("trashed_at"):
                continue
            pid = idx.get(r["id"])
            rows.append({"id": r["id"], "ws": w["id"], "workspace": w["name"], "name": r["name"],
                         "recorded": r["recorded_at"], "duration_s": round((r.get("duration_ns") or 0) / 1e9),
                         "size_mb": round((r.get("size") or 0) / 1e6), "wearer": wearers.get(r.get("wearer_id"), ""),
                         "ready": bool(r.get("is_processed")) and r.get("gazepipeline_status") == "done",
                         "pid": pid, "processed": bool(pid and (RESULTS / pid / "summary.json").exists())})
    rows.sort(key=lambda r: r["recorded"], reverse=True)
    return rows


# ============================================================================ groups + participants
def read_groups():
    if GROUPS.exists():
        g = pd.read_csv(GROUPS, dtype=str).fillna("")
        return dict(zip(g.participant, g.group))
    return {}


def write_groups(m):
    pd.DataFrame(sorted(m.items()), columns=["participant", "group"]).to_csv(GROUPS, index=False)


def participants():
    groups = read_groups()
    out = []
    for s in sorted(RESULTS.glob("*/summary.json")):
        pid = s.parent.name
        if pid.startswith("_"):                       # _SELFTEST etc.
            continue
        sm = json.loads(s.read_text())
        out.append({"pid": pid, "group": groups.get(pid, ""), "detected_pct": sm.get("detected_pct"),
                    "accuracy_deg": sm.get("accuracy_deg") or sm.get("accuracy_median_deg"),
                    "fixations": sm.get("picture_fixations"), "viewing_s": sm.get("picture_viewing_s"),
                    "drift_deg": sm.get("drift_deg"), "speech": (s.parent / "mentions.csv").exists(),
                    "features": (s.parent / "features.csv").exists()})
    return out


# ============================================================================ processing jobs
JOBS, JOB_Q, JOB_LOCK = {}, [], threading.Lock()


def job_log(jid, **kw):
    with JOB_LOCK:
        JOBS[jid].update(kw)


def run_step(jid, label, cmd):
    job_log(jid, step=label)
    p = subprocess.run(cmd, cwd=ROOT, capture_output=True, text=True)
    if p.returncode != 0:
        tail = "\n".join((p.stdout + p.stderr).strip().splitlines()[-12:])
        raise RuntimeError(f"{label} failed:\n{tail}")


def process(jid):
    j = JOBS[jid]
    pid, rid, ws = j["pid"], j["id"], j["ws"]
    rec, res = DATA / pid, RESULTS / pid
    try:
        if not (rec / "gaze.csv").exists():
            job_log(jid, step="downloading from Pupil Cloud", progress=None)
            r = cloud(f"workspaces/{ws}/recordings:raw-data-export?ids={rid}", raw=True, timeout=1800)
            buf, done = io.BytesIO(), 0
            total = int(r.headers.get("Content-Length") or 0)     # Pupil Cloud streams the zip: often unknown
            while True:
                chunk = r.read(1 << 20)
                if not chunk:
                    break
                buf.write(chunk)
                done += len(chunk)
                job_log(jid, progress=min(99, int(100 * done / total)) if total else None, mb=round(done / 1e6))
            job_log(jid, step="unpacking")
            rec.mkdir(parents=True, exist_ok=True)
            with zipfile.ZipFile(buf) as z:
                for m in z.infolist():
                    name = Path(m.filename)
                    if m.is_dir() or len(name.parts) < 2:
                        continue                          # the recording's files sit in one sub-folder
                    if name.name.startswith(".") or ".." in name.parts:
                        continue
                    (rec / name.name).write_bytes(z.read(m))
            (rec / "cloud_id.txt").write_text(rid)
        py = sys.executable
        log = sorted(list(rec.glob("cookie_theft_log*.csv")) + list(rec.glob("presenter_log*.csv")))
        cmd = [py, "tools/neon_pipeline.py", "--rec", str(rec), "--template", "aoi_template",
               "--masks23", "ciu23_masks", "--out", str(res)] + (["--log", str(log[0])] if log else [])
        job_log(jid, progress=None)
        run_step(jid, "mapping gaze onto the picture (a few minutes)", cmd)
        if j.get("speech"):
            run_step(jid, "transcribing speech (Whisper)", [py, "tools/align_speech.py", "--rec", str(rec),
                                                             "--results", str(res), "--language", "en"])
        run_step(jid, "graphs and features", [py, "tools/features.py", "--results", str(res)])
        if j.get("group"):
            g = read_groups()
            g[pid] = j["group"]
            write_groups(g)
        job_log(jid, step="done", state="done", progress=100)
    except Exception as e:
        job_log(jid, state="error", step="failed", error=str(e) or traceback.format_exc())


def worker():
    while True:
        jid = None
        with JOB_LOCK:
            if JOB_Q:
                jid = JOB_Q.pop(0)
                JOBS[jid]["state"] = "running"
        if jid:
            process(jid)
        else:
            time.sleep(0.5)


# ============================================================================ heatmaps + group numbers
_DENS = {}
TEMPLATE = None


def template():
    global TEMPLATE
    if TEMPLATE is None:
        TEMPLATE = cv2.imread(str(TPL / "cookie_theft.png"))
    return TEMPLATE


def density(pid):
    """Duration-weighted fixation density on the picture, 1 degree smoothing, sums to 1."""
    f = RESULTS / pid / "fixations_aoi.csv"
    key = (pid, f.stat().st_mtime)
    if key in _DENS:
        return _DENS[key]
    H, W = template().shape[:2]
    fa = pd.read_csv(f)
    fa = fa[fa.on_picture & fa.x_img.notna()]
    acc = np.zeros((H, W), np.float32)
    for x, y, d in zip(fa.x_img, fa.y_img, fa.duration_ms):
        acc[int(np.clip(y, 0, H - 1)), int(np.clip(x, 0, W - 1))] += d
    sm = json.loads((RESULTS / pid / "summary.json").read_text())
    sigma = float(sm.get("picture_px_per_degree") or 20.0)
    dens = cv2.GaussianBlur(acc, (0, 0), sigma)
    dens = dens / dens.sum() if dens.sum() > 0 else dens
    _DENS[key] = dens
    return dens


def mean_density(pids):
    return np.mean([density(p) for p in pids], axis=0) if pids else None


def overlay(dens, vmax, title, sub=""):
    img = template()
    base = cv2.addWeighted(img, 0.55, np.full_like(img, 255), 0.45, 0).astype(np.float32)
    v = np.clip(dens / vmax, 0, 1) if vmax > 0 else dens * 0
    col = cv2.applyColorMap((v * 255).astype(np.uint8), cv2.COLORMAP_TURBO).astype(np.float32)
    a = np.clip(v * 1.6, 0, 0.78)[..., None]
    return finish((base * (1 - a) + col * a).astype(np.uint8), title, sub)


def diverging(diff, vmax, title, sub=""):
    """Blue = group B looked more, red = group A looked more."""
    img = template()
    base = cv2.addWeighted(img, 0.5, np.full_like(img, 255), 0.5, 0).astype(np.float32)
    v = np.clip(diff / vmax, -1, 1) if vmax > 0 else diff * 0
    red, blue = np.array([40, 40, 215], np.float32), np.array([200, 110, 30], np.float32)
    col = np.where(v[..., None] > 0, red, blue)
    a = np.clip(np.abs(v) * 1.5, 0, 0.8)[..., None]
    return finish((base * (1 - a) + col * a).astype(np.uint8), title, sub)


def finish(img, title, sub):
    img = cv2.resize(img, None, fx=1.5, fy=1.5, interpolation=cv2.INTER_CUBIC)
    bar = np.full((70, img.shape[1], 3), 255, np.uint8)
    cv2.putText(bar, title, (14, 32), cv2.FONT_HERSHEY_SIMPLEX, 0.9, (20, 20, 20), 2, cv2.LINE_AA)
    if sub:
        cv2.putText(bar, sub, (14, 58), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (110, 110, 110), 1, cv2.LINE_AA)
    return np.vstack([bar, img])


def png(img):
    return cv2.imencode(".png", img)[1].tobytes()


def compare_images(mode, a, b):
    """Returns a list of PNGs for the view."""
    groups = read_groups()
    everyone = [p["pid"] for p in participants()]
    if mode == "one":
        d = density(a)
        return [png(overlay(d, d.max(), f"{a}", f"group: {groups.get(a) or '-'}"))]
    if mode == "all":
        d = mean_density(everyone)
        return [png(overlay(d, d.max(), f"Whole sample (n = {len(everyone)})", "average, every person counts equally"))]
    ga = [p for p in everyone if groups.get(p) == a]
    gb = [p for p in everyone if groups.get(p) == b]
    if not ga or not gb:
        raise RuntimeError("Both groups need at least one processed participant.")
    da, db = mean_density(ga), mean_density(gb)
    vmax = max(da.max(), db.max())
    diff = da - db
    return [png(overlay(da, vmax, f"Group {a} (n = {len(ga)})", "same colour scale as the other group")),
            png(overlay(db, vmax, f"Group {b} (n = {len(gb)})", "same colour scale as the other group")),
            png(diverging(diff, np.abs(diff).max(), f"Difference: {a} minus {b}",
                          f"red = {a} looked more,  blue = {b} looked more"))]


def aoi_share(pid):
    fa = pd.read_csv(RESULTS / pid / "fixations_aoi.csv")
    fa = fa[fa.on_picture]
    tot = fa.duration_ms.sum()
    return (fa.groupby("aoi").duration_ms.sum() / tot).to_dict() if tot else {}


def numbers(mode, a, b):
    """AOI dwell shares and key features for the selected view."""
    groups = read_groups()
    everyone = [p["pid"] for p in participants()]
    sets = ({a: [a]} if mode == "one" else {"Whole sample": everyone} if mode == "all" else
            {a: [p for p in everyone if groups.get(p) == a], b: [p for p in everyone if groups.get(p) == b]})
    objs = sorted(p.stem for p in (TPL / "masks").glob("*.png"))
    share = {}
    for g, pids in sets.items():
        m = pd.DataFrame([aoi_share(p) for p in pids]).reindex(columns=objs).fillna(0)
        share[g] = {"mean": m.mean().round(4).to_dict(), "sd": m.std(ddof=1).fillna(0).round(4).to_dict(), "n": len(pids)}
    keys = [("accuracy_deg", "Accuracy (°)"), ("picture_viewing_s", "Viewing time (s)"),
            ("picture_fixations", "Fixations"), ("gaze_unique_nodes", "Objects looked at"),
            ("gaze_visit_total_path_px", "Gaze path, visits (px)"), ("speech_nodes", "Object words"),
            ("speech_unique_nodes", "Objects named"), ("speech_looked_before_pct", "Looked just before naming (%)"),
            ("eye_voice_span_median_ms", "Eye-voice span (ms)")]
    feats = {}
    for g, pids in sets.items():
        rows = [pd.read_csv(RESULTS / p / "features.csv").iloc[0] for p in pids if (RESULTS / p / "features.csv").exists()]
        df = pd.DataFrame(rows)
        feats[g] = {lab: ([round(float(df[k].mean()), 2), round(float(df[k].std(ddof=1)), 2) if len(df) > 1 else None]
                          if k in df and df[k].notna().any() else None) for k, lab in keys}
    return {"share": share, "objects": objs, "features": feats, "labels": [l for _, l in keys]}


# ============================================================================ web server
class H(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def send(self, body, ctype="application/json", code=200):
        if isinstance(body, (dict, list)):
            body = json.dumps(body).encode()
        elif isinstance(body, str):
            body = body.encode()
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(body)

    def fail(self, e, code=500):
        self.send({"error": str(e)}, code=code)

    def do_GET(self):
        u = urlparse(self.path)
        q = {k: v[0] for k, v in parse_qs(u.query).items()}
        try:
            if u.path == "/":
                return self.send(PAGE, "text/html; charset=utf-8")
            if u.path == "/api/recordings":
                return self.send(list_recordings())
            if u.path == "/api/participants":
                return self.send({"participants": participants(), "groups": sorted(set(read_groups().values()) - {""})})
            if u.path == "/api/jobs":
                with JOB_LOCK:
                    return self.send(list(JOBS.values()))
            if u.path == "/api/compare":
                imgs = compare_images(q.get("mode", "all"), q.get("a", ""), q.get("b", ""))
                import base64
                return self.send({"images": ["data:image/png;base64," + base64.b64encode(i).decode() for i in imgs],
                                  "numbers": numbers(q.get("mode", "all"), q.get("a", ""), q.get("b", ""))})
            return self.fail("not found", 404)
        except Exception as e:
            return self.fail(e)

    def do_POST(self):
        u = urlparse(self.path)
        try:
            n = int(self.headers.get("Content-Length") or 0)
            body = json.loads(self.rfile.read(n) or b"{}")
            if u.path == "/api/process":
                started = []
                for item in body.get("items", []):
                    pid = str(item.get("pid", "")).strip()
                    if not pid or not set(pid) <= SAFE:
                        raise RuntimeError(f"Participant ID '{pid}' must use only letters, digits, - and _")
                    owner = local_index().get(item["id"])
                    if (DATA / pid).exists() and owner not in (None, item["id"]) and owner != pid:
                        raise RuntimeError(f"data/{pid} already exists for another recording")
                    jid = f"{pid}-{int(time.time() * 1000)}"
                    with JOB_LOCK:
                        JOBS[jid] = {"job": jid, "pid": pid, "id": item["id"], "ws": item["ws"],
                                     "group": str(item.get("group", "")).strip(), "speech": bool(item.get("speech")),
                                     "size_mb": item.get("size_mb", 0), "name": item.get("name", ""),
                                     "state": "queued", "step": "waiting", "progress": 0}
                        JOB_Q.append(jid)
                    started.append(jid)
                return self.send({"jobs": started})
            if u.path == "/api/groups":
                g = read_groups()
                for pid, grp in body.get("groups", {}).items():
                    if (RESULTS / pid).exists():
                        g[pid] = str(grp).strip()
                write_groups(g)
                return self.send({"ok": True})
            return self.fail("not found", 404)
        except Exception as e:
            return self.fail(e, 400)


PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1"><title>Compare groups</title>
<style>
:root{--bg:#f5f4f1;--card:#fff;--ink:#1c1c1e;--muted:#6b6b70;--line:#e2e0db;--accent:#2f6fde;--soft:#eaf1fd;--good:#1f8a4c;--bad:#c2412d;--warn:#b7791f}
@media (prefers-color-scheme:dark){:root{--bg:#141415;--card:#1e1e20;--ink:#f1f1f1;--muted:#a0a0a6;--line:#323235;--accent:#5b93f0;--soft:#1f2a3d}}
*{box-sizing:border-box}[hidden]{display:none!important}body{margin:0;background:var(--bg);color:var(--ink);font:15px/1.5 -apple-system,BlinkMacSystemFont,"Segoe UI",Inter,sans-serif}
header{display:flex;align-items:center;gap:18px;padding:16px 24px 0}h1{font-size:18px;margin:0}
.tabs{display:flex;gap:6px;padding:12px 24px;border-bottom:1px solid var(--line)}
.tab{border:1px solid var(--line);background:var(--card);color:var(--muted);border-radius:999px;padding:7px 16px;font:600 14px/1 inherit;cursor:pointer}
.tab.on{background:var(--accent);border-color:var(--accent);color:#fff}
main{padding:18px 24px 40px;max-width:1500px}
.card{background:var(--card);border:1px solid var(--line);border-radius:14px;padding:16px 18px;margin-bottom:16px}
.card h2{margin:0 0 4px;font-size:17px}.hint{color:var(--muted);margin:0 0 12px;font-size:14px}
table{width:100%;border-collapse:collapse;font-size:14px}th,td{text-align:left;padding:8px 8px;border-bottom:1px solid var(--line);vertical-align:middle}
th{color:var(--muted);font-weight:600;font-size:12px;text-transform:uppercase;letter-spacing:.04em}
td.num{font-variant-numeric:tabular-nums;text-align:right}th.num{text-align:right}
input[type=text],select{font:inherit;padding:6px 8px;border:1px solid var(--line);border-radius:8px;background:var(--bg);color:var(--ink);width:120px}
.btn{border:1px solid var(--line);background:var(--card);color:var(--ink);border-radius:999px;padding:9px 18px;font:600 14px/1 inherit;cursor:pointer}
.btn.primary{background:var(--accent);border-color:var(--accent);color:#fff}.btn:disabled{opacity:.4;cursor:default}
.row{display:flex;gap:10px;align-items:center;flex-wrap:wrap}
.pill{display:inline-block;border-radius:999px;padding:2px 9px;font-size:12px;font-weight:600;background:var(--soft);color:var(--accent)}
.pill.ok{background:color-mix(in srgb,var(--good) 18%,transparent);color:var(--good)}.pill.no{background:var(--bg);color:var(--muted)}
.pill.warn{background:color-mix(in srgb,var(--warn) 20%,transparent);color:var(--warn)}
.jobs .job{display:grid;grid-template-columns:120px 1fr 60px;gap:12px;align-items:center;padding:6px 0;font-size:14px}
.bar{height:8px;background:var(--line);border-radius:4px;overflow:hidden}.bar i{display:block;height:100%;background:var(--accent);transition:width .4s}
.bar i.indet{width:35%!important;animation:slide 1.3s ease-in-out infinite alternate}@keyframes slide{from{margin-left:0}to{margin-left:65%}}
@media (prefers-reduced-motion:reduce){.bar i.indet{animation:none;width:100%!important;opacity:.5}}
.err{color:var(--bad);white-space:pre-wrap;font:12px ui-monospace,Menlo,monospace;grid-column:1/-1}
.seg{display:inline-flex;background:var(--bg);border:1px solid var(--line);border-radius:999px;padding:3px}
.seg button{border:0;background:transparent;color:var(--muted);padding:7px 16px;border-radius:999px;font:600 14px/1 inherit;cursor:pointer}
.seg button.on{background:var(--card);color:var(--ink);box-shadow:0 1px 3px rgba(0,0,0,.12)}
.maps{display:grid;gap:14px;margin-top:14px}.maps img{width:100%;border-radius:10px;border:1px solid var(--line);display:block}
.maps.n1{grid-template-columns:minmax(0,900px)}.maps.n3{grid-template-columns:repeat(3,minmax(0,1fr))}
.share{display:grid;grid-template-columns:110px 1fr;gap:6px 12px;align-items:center;font-size:13px;margin-top:8px}
.sb{display:flex;flex-direction:column;gap:3px}.sb div{display:flex;align-items:center;gap:8px}
.sb i{display:block;height:11px;border-radius:6px;min-width:1px}.sb em{font-style:normal;color:var(--muted);font-variant-numeric:tabular-nums;font-size:12px}
.legend{display:flex;gap:16px;font-size:13px;color:var(--muted);margin-top:6px}.legend span::before{content:"";display:inline-block;width:10px;height:10px;border-radius:3px;margin-right:6px;background:var(--c)}
.note{background:var(--bg);border-radius:10px;padding:10px 12px;font-size:13px;color:var(--muted);margin-top:12px}
.two{display:grid;grid-template-columns:minmax(0,1.3fr) minmax(0,1fr);gap:16px}
@media (max-width:1000px){.maps.n3,.two{grid-template-columns:1fr}}
</style></head><body>
<header><h1>Compare people and groups</h1><span class="hint" style="margin:0">runs on this Mac only · nothing is uploaded</span></header>
<nav class="tabs"><button class="tab on" data-t="rec">1 Recordings</button><button class="tab" data-t="par">2 Participants</button><button class="tab" data-t="cmp">3 Compare</button></nav>
<main>
<section id="rec">
 <div class="card"><h2>Your Pupil Cloud recordings</h2>
  <p class="hint">Tick the recordings to add, give each a participant ID (e.g. P02) and a group (e.g. control or patient), then <b>Download &amp; process</b>. Recordings already processed show their ID.</p>
  <div class="row" style="margin-bottom:10px"><label>Workspace <select id="ws" style="width:auto"></select></label>
   <label><input type="checkbox" id="speech"> also transcribe speech (adds ~2 min each)</label>
   <span style="flex:1"></span><button class="btn" id="reload">Refresh list</button><button class="btn primary" id="go" disabled>Download &amp; process</button></div>
  <div id="rectable" class="hint">Loading recordings from Pupil Cloud…</div></div>
 <div class="card" id="jobcard" hidden><h2>Processing</h2><div class="jobs" id="jobs"></div></div>
</section>
<section id="par" hidden>
 <div class="card"><h2>Processed participants</h2><p class="hint">Set each person's group, then <b>Save groups</b>. Check the quality columns before comparing: picture found should be above ~95%, accuracy below ~1.5°.</p>
  <div id="partable"></div><div class="row" style="margin-top:12px"><span style="flex:1"></span><button class="btn primary" id="saveg">Save groups</button></div></div>
</section>
<section id="cmp" hidden>
 <div class="card"><div class="row"><div class="seg" id="mode"><button data-m="one">One person</button><button data-m="all" class="on">Whole sample</button><button data-m="grp">Group vs group</button></div>
  <span id="pick-one" hidden>Person <select id="one"></select></span>
  <span id="pick-grp" hidden>Group A <select id="ga"></select> vs B <select id="gb"></select></span>
  <span style="flex:1"></span><button class="btn primary" id="show">Show</button></div>
  <div id="maps" class="maps n1"></div><div id="nums"></div>
  <div class="note">Each heatmap: picture fixations weighted by duration, smoothed by 1°, scaled so every person counts equally in an average. Maps shown together use one colour scale. With small groups, differences are descriptive only – no statistics are run here.</div></div>
</section>
</main>
<script>
const $=s=>document.querySelector(s),$$=s=>[...document.querySelectorAll(s)];
const esc=s=>String(s??'').replace(/[&<>"]/g,c=>({'&':'&amp;','<':'&lt;','>':'&gt;','"':'&quot;'}[c]));
async function api(p,body){const r=await fetch(p,body?{method:'POST',headers:{'Content-Type':'application/json'},body:JSON.stringify(body)}:{});
 const j=await r.json();if(!r.ok)throw new Error(j.error||r.statusText);return j}
$$('.tab').forEach(b=>b.onclick=()=>{$$('.tab').forEach(x=>x.classList.toggle('on',x===b));['rec','par','cmp'].forEach(t=>$('#'+t).hidden=t!==b.dataset.t);
 if(b.dataset.t==='par')loadPar();if(b.dataset.t==='cmp')loadCmpChoices()});
let RECS=[];
async function loadRecs(){$('#rectable').textContent='Loading recordings from Pupil Cloud…';
 try{RECS=await api('/api/recordings')}catch(e){$('#rectable').innerHTML='<span style="color:var(--bad)">'+esc(e.message)+'</span>';return}
 GROUPS=(await api('/api/participants')).groups;
 const wss=[...new Set(RECS.map(r=>r.workspace))],cur=$('#ws').value;
 $('#ws').innerHTML=wss.map(w=>'<option'+((cur?w===cur:!/demo/i.test(w))?' selected':'')+'>'+esc(w)+'</option>').join('')+'<option value="*">All workspaces</option>';
 drawRecs()}
let GROUPS=[];
function drawRecs(){const ws=$('#ws').value,groups=GROUPS;
 $('#rectable').innerHTML='<table><tr><th></th><th>Recording</th><th>Wearer</th><th class="num">Length</th><th>Status</th><th>Participant ID</th><th>Group</th></tr>'+
 RECS.map((r,i)=>ws!=='*'&&r.workspace!==ws?'':'<tr><td>'+(r.ready?'<input type="checkbox" data-i="'+i+'">':'')+'</td><td><b>'+esc(r.name)+'</b><br><span class="hint">'+esc(r.workspace)+'</span></td><td>'+esc(r.wearer)+'</td>'+
 '<td class="num">'+Math.floor(r.duration_s/60)+':'+String(r.duration_s%60).padStart(2,'0')+'</td><td>'+
 (r.processed?'<span class="pill ok">processed as '+esc(r.pid)+'</span>':r.pid?'<span class="pill warn">downloaded as '+esc(r.pid)+'</span>':r.ready?'<span class="pill no">in the cloud</span>':'<span class="pill no">not ready</span>')+
 '</td><td><input type="text" data-pid="'+i+'" value="'+esc(r.pid||'')+'" placeholder="ID"></td><td><input type="text" list="glist" data-grp="'+i+'" placeholder="group"></td></tr>').join('')+
 '</table><datalist id="glist">'+groups.map(g=>'<option value="'+esc(g)+'">').join('')+'</datalist>';
 $$('#rectable input[type=checkbox]').forEach(c=>c.onchange=()=>{$('#go').disabled=!$$('#rectable input[type=checkbox]:checked').length})}
$('#reload').onclick=loadRecs;$('#ws').onchange=drawRecs;
$('#go').onclick=async()=>{const items=$$('#rectable input[type=checkbox]:checked').map(c=>{const i=+c.dataset.i,r=RECS[i];
 return {id:r.id,ws:r.ws,name:r.name,size_mb:r.size_mb,pid:$('[data-pid="'+i+'"]').value.trim(),group:$('[data-grp="'+i+'"]').value.trim(),speech:$('#speech').checked}});
 const missing=items.filter(x=>!x.pid);if(missing.length){alert('Give every ticked recording a participant ID.');return}
 try{await api('/api/process',{items});$('#jobcard').hidden=false;pollJobs()}catch(e){alert(e.message)}};
let polling=false;
async function pollJobs(){if(polling)return;polling=true;
 while(true){const jobs=await api('/api/jobs');$('#jobcard').hidden=!jobs.length;
  $('#jobs').innerHTML=jobs.map(j=>'<div class="job"><b>'+esc(j.pid)+'</b><div><div class="hint" style="margin:0 0 4px">'+esc(j.step)+(j.mb?' · '+j.mb+' MB':'')+'</div><div class="bar"><i class="'+(j.state==='running'&&j.progress==null?'indet':'')+'" style="width:'+(j.state==='done'?100:j.progress||3)+'%"></i></div></div>'+
   '<span class="pill '+(j.state==='done'?'ok':j.state==='error'?'warn':'')+'">'+esc(j.state)+'</span>'+(j.error?'<div class="err">'+esc(j.error)+'</div>':'')+'</div>').join('');
  if(!jobs.some(j=>j.state==='queued'||j.state==='running')){polling=false;loadRecs();return}
  await new Promise(r=>setTimeout(r,1500))}}
async function loadPar(){const d=await api('/api/participants');
 if(!d.participants.length){$('#partable').innerHTML='<p class="hint">Nobody processed yet – use tab 1.</p>';return}
 const q=(v,good,warn)=>v==null?'–':'<span class="pill '+(good(v)?'ok':'warn')+'">'+v+'</span>';
 $('#partable').innerHTML='<table><tr><th>Participant</th><th>Group</th><th class="num">Picture found</th><th class="num">Accuracy</th><th class="num">Slippage</th><th class="num">Fixations</th><th class="num">Viewing</th><th>Speech</th></tr>'+
 d.participants.map(p=>'<tr><td><b>'+esc(p.pid)+'</b></td><td><input type="text" list="glist2" data-g="'+esc(p.pid)+'" value="'+esc(p.group)+'" placeholder="no group"></td>'+
 '<td class="num">'+q(p.detected_pct,v=>v>=95)+'%</td><td class="num">'+q(p.accuracy_deg,v=>v<=1.5)+'°</td><td class="num">'+(p.drift_deg==null?'–':q(p.drift_deg,v=>Math.abs(v)<=0.5)+'°')+'</td>'+
 '<td class="num">'+(p.fixations??'–')+'</td><td class="num">'+(p.viewing_s??'–')+' s</td><td>'+(p.speech?'yes':'<span class="hint">no</span>')+'</td></tr>').join('')+
 '</table><datalist id="glist2">'+d.groups.map(g=>'<option value="'+esc(g)+'">').join('')+'</datalist>'}
$('#saveg').onclick=async()=>{const g={};$$('[data-g]').forEach(i=>g[i.dataset.g]=i.value);await api('/api/groups',{groups:g});$('#saveg').textContent='Saved ✓';setTimeout(()=>$('#saveg').textContent='Save groups',1500)};
let MODE='all';
$$('#mode button').forEach(b=>b.onclick=()=>{MODE=b.dataset.m;$$('#mode button').forEach(x=>x.classList.toggle('on',x===b));
 $('#pick-one').hidden=MODE!=='one';$('#pick-grp').hidden=MODE!=='grp'});
async function loadCmpChoices(){const d=await api('/api/participants');
 $('#one').innerHTML=d.participants.map(p=>'<option>'+esc(p.pid)+'</option>').join('');
 const gs=d.groups;$('#ga').innerHTML=gs.map(g=>'<option>'+esc(g)+'</option>').join('');$('#gb').innerHTML=gs.map((g,i)=>'<option'+(i===1?' selected':'')+'>'+esc(g)+'</option>').join('')}
const COLS=['#2f6fde','#d9822b','#1f8a4c'];
$('#show').onclick=async()=>{const p=new URLSearchParams({mode:MODE==='grp'?'grp':MODE,a:MODE==='one'?$('#one').value:$('#ga').value,b:$('#gb').value});
 $('#maps').innerHTML='<p class="hint">Working…</p>';$('#nums').innerHTML='';
 let d;try{d=await api('/api/compare?'+p)}catch(e){$('#maps').innerHTML='<p style="color:var(--bad)">'+esc(e.message)+'</p>';return}
 $('#maps').className='maps n'+(d.images.length>1?3:1);$('#maps').innerHTML=d.images.map(s=>'<img src="'+s+'" alt="heatmap">').join('');
 const N=d.numbers,gs=Object.keys(N.share);
 const objs=N.objects.filter(o=>gs.some(g=>N.share[g].mean[o]>0)).sort((x,y)=>Math.max(...gs.map(g=>N.share[g].mean[y]))-Math.max(...gs.map(g=>N.share[g].mean[x])));
 const mx=Math.max(...objs.flatMap(o=>gs.map(g=>N.share[g].mean[o])),0.01);
 const share='<h2 style="margin-top:18px">Share of looking time per object</h2><div class="legend">'+gs.map((g,i)=>'<span style="--c:'+COLS[i]+'">'+esc(g)+' (n = '+N.share[g].n+')</span>').join('')+'</div><div class="share">'+
  objs.map(o=>'<span>'+esc(o)+'</span><div class="sb">'+gs.map((g,i)=>{const m=N.share[g].mean[o],s=N.share[g].sd[o];
   return '<div><i style="width:'+(m/mx*70)+'%;background:'+COLS[i]+'"></i><em>'+(m*100).toFixed(1)+'%'+(N.share[g].n>1?' ± '+(s*100).toFixed(1):'')+'</em></div>'}).join('')+'</div>').join('')+'</div>';
 const fe='<h2 style="margin-top:18px">Key numbers</h2><table><tr><th>Measure</th>'+gs.map(g=>'<th class="num">'+esc(g)+'</th>').join('')+'</tr>'+
  N.labels.map(l=>'<tr><td>'+esc(l)+'</td>'+gs.map(g=>{const v=N.features[g][l];return '<td class="num">'+(v?v[0]+(v[1]!=null?' <span class="hint">± '+v[1]+'</span>':''):'–')+'</td>'}).join('')+'</tr>').join('')+'</table>';
 $('#nums').innerHTML='<div class="two"><div>'+share+'</div><div>'+fe+'</div></div>'};
async function fromHash(){const h=decodeURIComponent(location.hash.slice(1)).split('/');if(h[0]!=='cmp')return;
 $$('.tab').find(b=>b.dataset.t==='cmp').click();await loadCmpChoices();const m=h[1]||'all';
 $$('#mode button').find(b=>b.dataset.m===m)?.click();if(m==='one'&&h[2])$('#one').value=h[2];
 if(m==='grp'){if(h[2])$('#ga').value=h[2];if(h[3])$('#gb').value=h[3]}$('#show').click()}
fromHash();
loadRecs();api('/api/jobs').then(j=>{if(j.some(x=>x.state==='queued'||x.state==='running'))pollJobs()});
</script></body></html>"""


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--port", type=int, default=0, help="port (default: any free one)")
    ap.add_argument("--no-open", action="store_true")
    a = ap.parse_args()
    if not (TPL / "cookie_theft.png").exists():
        sys.exit("aoi_template/cookie_theft.png is missing (see README).")
    DATA.mkdir(exist_ok=True)
    RESULTS.mkdir(exist_ok=True)
    threading.Thread(target=worker, daemon=True).start()
    srv = ThreadingHTTPServer(("127.0.0.1", a.port), H)
    url = f"http://127.0.0.1:{srv.server_address[1]}/"
    print(f"Compare groups running at {url}  (close this window or press Ctrl+C to stop)")
    if not a.no_open:
        webbrowser.open(url)
    try:
        srv.serve_forever()
    except KeyboardInterrupt:
        pass


if __name__ == "__main__":
    main()
