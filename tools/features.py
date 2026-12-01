"""
features.py - per-participant features and figures, after neon_pipeline.py (and align_speech.py).

    python tools/features.py --results results/P01 [--template aoi_template]

1. Spatio-semantic graphs (Ng et al., 2021), built twice from the same 15 object AOIs:
     gaze    the order in which AOIs were FIXATED (fixations_aoi.csv, picture phase)
     speech  the order in which AOIs were NAMED   (mentions.csv, if align_speech.py was run)
   Nodes sit at fixed coordinates (centroid of each AOI mask, aoi_template/centroids.csv);
   edges join consecutive items and are weighted by the distance between their nodes.
   Fixations on no object (background, off the picture, unmapped) are skipped, so the gaze
   sequence runs from object to object. Ng's 12 features are computed for both:
     avg_x, sd_x, avg_y, sd_y          mean / SD of node positions over the sequence (repeats count)
     total_path_px                     sum of edge lengths (picture px, 850 x 612 template)
     path_per_unique_node              total_path_px / unique_nodes
     self_cycles                       consecutive repeats of the same node
     cycles                            all repeats of an already-visited node
     nodes, unique_nodes               items in the sequence / distinct AOIs (of 15)
     quadrant_self_cycles              edges within one picture quadrant
     quadrant_cross_ratio              edges between quadrants / edges within quadrants
   Gaze-only extras: visits (runs of consecutive fixations on one AOI), and the same path
   measures on the visit sequence (self cycles are then 0 by definition).
   Coordinates are in the 850 x 612 template's pixels; *_norm columns divide by the picture
   width so they can be compared with other scales (Ng et al. used a 546 x 290 copy).

2. AOI features (as in Barral et al., 2020): per AOI fixation count, proportion, total / mean
   dwell, time to first and last fixation (s from picture onset), number of visits; and the
   AOI -> AOI transition matrix (between visits).

3. Heatmap: fixation density on the picture, each fixation weighted by its duration and spread
   by a Gaussian of 1 degree (sigma, from the recording's picture px per degree).

Writes to --results:
    features.csv           one row: graph features (gaze_*, speech_*) + summary numbers
    aoi_features.csv       one row per AOI
    transitions.csv        AOI x AOI transition counts (rows = from, columns = to)
    graph_gaze.png, graph_speech.png, graphs.png (side by side), heatmap.png
"""
import argparse, json
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

NOT_OBJECTS = {"Kitchen_background", "off_picture", "unmapped", ""}


# ============================================================================ graph features
def graph_features(seq, pos, size):
    """Ng et al. (2021) features for a sequence of node names. pos: {name: (x, y)}."""
    W, H = size
    seq = [s for s in seq if s in pos]
    out = {"nodes": len(seq), "unique_nodes": len(set(seq))}
    if not seq:
        return out
    xy = np.array([pos[s] for s in seq], float)
    out.update({"avg_x": xy[:, 0].mean(), "sd_x": xy[:, 0].std(ddof=1) if len(xy) > 1 else 0.0,
                "avg_y": xy[:, 1].mean(), "sd_y": xy[:, 1].std(ddof=1) if len(xy) > 1 else 0.0})
    steps = np.hypot(*np.diff(xy, axis=0).T) if len(xy) > 1 else np.array([])
    out["total_path_px"] = float(steps.sum())
    out["path_per_unique_node"] = out["total_path_px"] / out["unique_nodes"]
    out["self_cycles"] = int(sum(a == b for a, b in zip(seq, seq[1:])))
    seen, cyc = set(), 0
    for s in seq:
        cyc += s in seen
        seen.add(s)
    out["cycles"] = cyc
    quad = {n: (int(x >= W / 2), int(y >= H / 2)) for n, (x, y) in pos.items()}
    same = sum(quad[a] == quad[b] for a, b in zip(seq, seq[1:]))
    cross = len(seq) - 1 - same
    out["quadrant_self_cycles"] = int(same)
    out["quadrant_cross_ratio"] = cross / same if same else np.nan
    for k in ("avg_x", "sd_x", "avg_y", "sd_y", "total_path_px", "path_per_unique_node"):
        out[k + "_norm"] = out[k] / W
    return out


def runs(seq):
    """Collapse consecutive repeats: [A, A, B, A] -> [A, B, A]."""
    return [s for i, s in enumerate(seq) if i == 0 or s != seq[i - 1]]


# ============================================================================ AOI features
def aoi_features(fix, t0_ns, names):
    pic = fix[fix.aoi.isin(names)]
    seq = list(fix.aoi)
    visit_ids = np.cumsum([i == 0 or seq[i] != seq[i - 1] for i in range(len(seq))])
    fix = fix.assign(visit=visit_ids)
    rows = []
    for n in names:
        f = fix[fix.aoi == n]
        rows.append({"aoi": n, "fixations": len(f),
                     "proportion": len(f) / len(pic) if len(pic) else np.nan,
                     "dwell_ms": f.duration_ms.sum(), "mean_fixation_ms": f.duration_ms.mean() if len(f) else np.nan,
                     "visits": f.visit.nunique(),
                     "first_fixation_s": (f.start_ns.min() - t0_ns) / 1e9 if len(f) else np.nan,
                     "last_fixation_s": (f.start_ns.max() - t0_ns) / 1e9 if len(f) else np.nan})
    return pd.DataFrame(rows)


def transition_matrix(seq, names):
    v = [s for s in runs([s for s in seq if s in names])]
    T = pd.DataFrame(0, index=names, columns=names, dtype=int)
    for a, b in zip(v, v[1:]):
        T.loc[a, b] += 1
    return T


# ============================================================================ figures
def faded(img, keep=0.45):
    return cv2.addWeighted(img, keep, np.full_like(img, 255), 1 - keep, 0)


def draw_graph(img, seq, pos, title, scale=2):
    """Edges between consecutive nodes (darker = more often), nodes sized by count, numbered
    by order of first visit; start (green ring) and end (red ring)."""
    H, W = img.shape[:2]
    canvas = cv2.resize(faded(img), (W * scale, H * scale), interpolation=cv2.INTER_CUBIC)
    seq = [s for s in seq if s in pos]
    P = {n: (int(x * scale), int(y * scale)) for n, (x, y) in pos.items()}
    if seq:
        edges = pd.Series([tuple(sorted(e)) for e in zip(seq, seq[1:]) if e[0] != e[1]]).value_counts()
        emax = edges.max() if len(edges) else 1
        for (a, b), c in edges.items():
            w = c / emax
            col = tuple(int(v) for v in (np.array([235, 150, 60]) * (1 - w) + np.array([140, 40, 0]) * w))
            cv2.line(canvas, P[a], P[b], col, int(1 + 7 * w), cv2.LINE_AA)
        counts = pd.Series(seq).value_counts()
        first = {n: i + 1 for i, n in enumerate(dict.fromkeys(seq))}
        for n, c in counts.items():
            r = int(8 + 22 * np.sqrt(c / counts.max()))
            cv2.circle(canvas, P[n], r, (30, 30, 200), -1, cv2.LINE_AA)
            cv2.circle(canvas, P[n], r, (255, 255, 255), 2, cv2.LINE_AA)
            cv2.putText(canvas, str(first[n]), (P[n][0] - 7 * len(str(first[n])), P[n][1] + 7),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2, cv2.LINE_AA)
            label = f"{n} ({c})"
            (tw, _), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
            # label to the right unless another node sits there (then to the left)
            blocked = any(m != n and 0 < P[m][0] - P[n][0] < tw + r + 40 and abs(P[m][1] - P[n][1]) < 40
                          for m in counts.index)
            lx = P[n][0] - r - 6 - tw if blocked else P[n][0] + r + 4
            cv2.putText(canvas, label, (lx, P[n][1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (255, 255, 255), 5, cv2.LINE_AA)
            cv2.putText(canvas, label, (lx, P[n][1] + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                        (20, 20, 20), 2, cv2.LINE_AA)
        cv2.circle(canvas, P[seq[0]], 44, (0, 170, 0), 3, cv2.LINE_AA)
        cv2.circle(canvas, P[seq[-1]], 50, (0, 0, 220), 3, cv2.LINE_AA)
    _title(canvas, title)
    return canvas


def _title(canvas, text):
    cv2.rectangle(canvas, (0, 0), (canvas.shape[1], 44), (255, 255, 255), -1)
    cv2.putText(canvas, text, (14, 31), cv2.FONT_HERSHEY_SIMPLEX, 0.85, (20, 20, 20), 2, cv2.LINE_AA)


def heatmap(img, fix, sigma_px, title, scale=2):
    """Duration-weighted fixation density, Gaussian sigma = sigma_px (picture px)."""
    H, W = img.shape[:2]
    acc = np.zeros((H, W), np.float32)
    f = fix[fix.on_picture & fix.x_img.notna()]
    for x, y, d in zip(f.x_img, f.y_img, f.duration_ms):
        xi, yi = int(np.clip(x, 0, W - 1)), int(np.clip(y, 0, H - 1))
        acc[yi, xi] += d
    k = int(6 * sigma_px) | 1
    dens = cv2.GaussianBlur(acc, (k, k), sigma_px)
    dens = dens / dens.max() if dens.max() > 0 else dens
    colour = cv2.applyColorMap((dens * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
    alpha = np.clip(dens * 1.6, 0, 0.75)[..., None]            # transparent where nobody looked
    base = faded(img, 0.6).astype(np.float32)
    out = (base * (1 - alpha) + colour.astype(np.float32) * alpha).astype(np.uint8)
    out = cv2.resize(out, (W * scale, H * scale), interpolation=cv2.INTER_CUBIC)
    _title(out, title)
    # colour bar
    bar = cv2.applyColorMap(np.linspace(0, 255, 256).astype(np.uint8)[None].repeat(14, 0), cv2.COLORMAP_TURBO)
    bar = cv2.resize(bar, (260, 14))
    y0, x0 = out.shape[0] - 34, out.shape[1] - 290
    out[y0:y0 + 14, x0:x0 + 260] = bar
    cv2.putText(out, "low", (x0, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (20, 20, 20), 1, cv2.LINE_AA)
    cv2.putText(out, "high (fixation time)", (x0 + 120, y0 - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.45,
                (20, 20, 20), 1, cv2.LINE_AA)
    return out


# ============================================================================ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--results", required=True, help="neon_pipeline.py output folder")
    ap.add_argument("--template", default="aoi_template")
    ap.add_argument("--coords", help="CSV ciu,x,y to use as node positions (default: template centroids)")
    ap.add_argument("--heat-sigma-deg", type=float, default=1.0)
    a = ap.parse_args()

    res, tpl = Path(a.results), Path(a.template)
    img = cv2.imread(str(tpl / "cookie_theft.png"))
    H, W = img.shape[:2]
    cents = pd.read_csv(a.coords or tpl / "centroids.csv")
    pos = {r.ciu: (float(r.x), float(r.y)) for r in cents.itertuples()}
    names = sorted(pos)
    summ = json.loads((res / "summary.json").read_text())
    t0 = summ.get("picture_on_ns") or 0
    pid = res.name

    fix = pd.read_csv(res / "fixations_aoi.csv").sort_values("start_ns")
    gaze_seq = [s for s in fix.aoi.fillna("") if s not in NOT_OBJECTS]
    feats = {"participant": pid, "pipeline_version": summ.get("pipeline_version"),
             "accuracy_deg": summ.get("accuracy_deg"), "picture_viewing_s": summ.get("picture_viewing_s"),
             "picture_fixations": len(fix),
             "fixations_on_objects": len(gaze_seq)}
    feats.update({f"gaze_{k}": v for k, v in graph_features(gaze_seq, pos, (W, H)).items()})
    gv = graph_features(runs(gaze_seq), pos, (W, H))
    feats.update({"gaze_visits": gv["nodes"], "gaze_visit_total_path_px": gv.get("total_path_px"),
                  "gaze_visit_path_per_unique_node": gv.get("path_per_unique_node"),
                  "gaze_visit_cycles": gv.get("cycles"),
                  "gaze_visit_quadrant_cross_ratio": gv.get("quadrant_cross_ratio")})

    figs = [draw_graph(img, gaze_seq, pos, f"{pid}  gaze: {len(gaze_seq)} fixations on objects, "
                                           f"{len(set(gaze_seq))} AOIs")]
    speech_seq = []
    if (res / "mentions.csv").exists():
        mn = pd.read_csv(res / "mentions.csv").sort_values("onset_ns")
        speech_seq = [s for s in mn.named_aoi if s in pos]
        feats.update({f"speech_{k}": v for k, v in graph_features(speech_seq, pos, (W, H)).items()})
        if "looked_in_window" in mn:
            feats["speech_looked_before_pct"] = 100 * mn.looked_in_window.mean() if len(mn) else np.nan
            feats["eye_voice_span_median_ms"] = mn.eye_voice_span_ms.median()
        figs.append(draw_graph(img, speech_seq, pos, f"{pid}  speech: {len(speech_seq)} mentions, "
                                                     f"{len(set(speech_seq))} AOIs"))
    else:
        print("No mentions.csv (run align_speech.py): speech graph skipped.")

    cv2.imwrite(str(res / "graph_gaze.png"), figs[0])
    if len(figs) > 1:
        cv2.imwrite(str(res / "graph_speech.png"), figs[1])
        gap = np.full((figs[0].shape[0], 20, 3), 255, np.uint8)
        cv2.imwrite(str(res / "graphs.png"), np.hstack([figs[0], gap, figs[1]]))

    ppd = summ.get("picture_px_per_degree") or 20.0
    sigma = a.heat_sigma_deg * ppd
    cv2.imwrite(str(res / "heatmap.png"),
                heatmap(img, fix, sigma, f"{pid}  fixation heatmap ({len(fix)} fixations, "
                                         f"duration-weighted, sigma {a.heat_sigma_deg:g} deg)"))

    af = aoi_features(fix, t0, names)
    af.to_csv(res / "aoi_features.csv", index=False)
    transition_matrix(list(fix.aoi.fillna("")), names).to_csv(res / "transitions.csv")
    pd.DataFrame([feats]).to_csv(res / "features.csv", index=False)

    def show(prefix):
        keys = ["nodes", "unique_nodes", "total_path_px", "path_per_unique_node", "cycles",
                "self_cycles", "quadrant_cross_ratio"]
        return ", ".join(f"{k} {feats[prefix + k]:.4g}" for k in keys
                         if prefix + k in feats and pd.notna(feats[prefix + k]))
    print(f"{pid}\n  gaze graph:   {show('gaze_')}")
    if speech_seq:
        print(f"  speech graph: {show('speech_')}")
    print(f"Done -> {res.resolve()}/features.csv, aoi_features.csv, transitions.csv, "
          f"graph_gaze.png{', graph_speech.png, graphs.png' if speech_seq else ''}, heatmap.png")


if __name__ == "__main__":
    main()
