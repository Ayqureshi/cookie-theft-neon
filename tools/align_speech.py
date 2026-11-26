"""
align_speech.py - join what the participant SAID to where they were LOOKING.

Run after neon_pipeline.py. Transcribes the audio track of the Neon scene video with Whisper
(word timestamps), puts every word on Neon's clock, and looks up the fixations around it.

    python tools/align_speech.py --rec data/P01 --results results/P01

    --rec          the Neon export folder (scene video .mp4 with audio, world_timestamps.csv)
    --results      the neon_pipeline.py output folder (fixations_aoi.csv, summary.json)
    --lead-s       how far BEFORE a word to look for fixations (default 1.0 s; people
                   usually look at a thing 0.5-1 s before naming it)
    --language     e.g. en (default: Whisper guesses)
    --model        Whisper model (default: whisper-large-v3-turbo)
    --keywords     JSON {"Boy": ["boy", "son", ...], ...} to replace the built-in word lists
    --retranscribe ignore a saved words.csv and transcribe again

Writes to --results:
    words.csv          the transcript: one row per word, seconds from the start of the audio
                       (cached; edit it by hand to fix transcription errors, then re-run)
    speech_gaze.csv    every word + its Neon timestamp, the AOI fixated at word onset, and the
                       AOIs fixated in the lead window before it
    mentions.csv       only words that name a picture object (spoken while the picture is shown;
                       "cookie" in "cookie jar" etc. not counted), with whether that object was
                       looked at in the lead window and the eye-voice span (ms from the start
                       of the last fixation on it to the word onset; only if <= --max-span-s)

Needs: pip install mlx-whisper (Apple Silicon) or openai-whisper, plus ffmpeg.
Timing: Whisper word times are good to ~0.1-0.3 s. Audio t=0 is taken as the video's first
frame, corrected by the audio/video start offset in the .mp4 when ffprobe reports one.
"""
import argparse, glob, json, re, subprocess, sys
from pathlib import Path

import numpy as np
import pandas as pd

# Words that name each of the 15 object AOIs (matched on whole words, case-insensitive).
# Deliberately leaves out ambiguous words ("kid", "children", "it"). Edit or pass --keywords.
KEYWORDS = {
    "Boy":       ["boy", "boys", "son", "brother", "lad", "fellow"],
    "Girl":      ["girl", "girls", "daughter", "sister"],
    "Woman":     ["woman", "women", "lady", "mother", "mom", "mum", "mommy", "mummy", "mama"],
    "Cookie":    ["cookie", "cookies", "biscuit", "biscuits"],
    "Jar":       ["jar", "jars"],
    "Stool":     ["stool", "stools", "ladder", "chair"],
    "Cupboard":  ["cupboard", "cupboards", "cabinet", "cabinets", "shelf", "shelves", "pantry"],
    "Sink":      ["sink", "basin"],
    "Water":     ["water", "overflowing", "overflow", "overflows", "spilling", "spill", "spills",
                  "flooding", "flood", "running", "tap", "faucet", "puddle"],
    "Dishes":    ["dishes", "dish", "cups", "cup", "bowl", "bowls"],
    "Plate":     ["plate", "plates"],
    "Dishcloth": ["dishcloth", "cloth", "towel", "rag", "drying"],
    "Window":    ["window", "windows"],
    "Curtains":  ["curtain", "curtains", "drapes"],
    "Outside":   ["outside", "garden", "yard", "lawn", "grass", "tree", "trees", "bush", "bushes",
                  "path", "walkway", "driveway"],
}


# Two-word names where the FIRST word only modifies the second ("cookie jar" names the jar,
# not a cookie). The first word is then not counted as a mention; the second still is.
COMPOUNDS = {("cookie", "jar"), ("cookies", "jar"), ("biscuit", "jar"), ("biscuit", "tin"),
             ("dish", "towel"), ("dish", "cloth"), ("dish", "rag"), ("dish", "drying"),
             ("window", "sill"), ("window", "frame")}


def norm(w):
    return re.sub(r"[^a-z']", "", str(w).lower()).strip("'")


# ============================================================================ transcription
def transcribe(video, model, language):
    try:
        import mlx_whisper
        print(f"Transcribing with mlx-whisper ({model}) ...")
        r = mlx_whisper.transcribe(video, path_or_hf_repo=f"mlx-community/{model}",
                                   word_timestamps=True, language=language)
    except ImportError:
        try:
            import whisper
        except ImportError:
            sys.exit("Whisper isn't installed. Run:  bash setup.sh --extras   "
                     "(or pip install mlx-whisper), or give --transcript words.csv")
        name = "turbo" if "turbo" in model else model.replace("whisper-", "")
        print(f"Transcribing with openai-whisper ({name}) ...")
        r = whisper.load_model(name).transcribe(video, word_timestamps=True, language=language)
    rows = [{"word": w["word"].strip(), "start_s": round(float(w["start"]), 3),
             "end_s": round(float(w["end"]), 3), "probability": round(float(w.get("probability", np.nan)), 3)}
            for seg in r["segments"] for w in seg.get("words", [])]
    if not rows:
        sys.exit("Whisper found no speech. Was audio recording switched on in the Companion app?")
    return pd.DataFrame(rows)


def audio_offset_s(video):
    """Audio stream start minus video stream start (s), from the container. 0 if unknown."""
    try:
        out = subprocess.run(["ffprobe", "-v", "error", "-show_entries", "stream=codec_type,start_time",
                              "-of", "json", video], capture_output=True, text=True, timeout=30).stdout
        st = {s["codec_type"]: float(s.get("start_time", 0)) for s in json.loads(out)["streams"]}
        if "audio" not in st:
            print("WARNING: the scene video has no audio track.")
            return 0.0
        return st["audio"] - st.get("video", 0.0)
    except Exception as e:                                   # ffprobe missing / odd file
        print(f"WARNING: couldn't read the audio offset ({e}); assuming 0.")
        return 0.0


# ============================================================================ alignment
def align(words, fix, t0_ns, lead_s, keywords, max_span_s=5.0, picture_span=(None, None)):
    """picture_span = (on_ns, off_ns): only words spoken while the picture is shown count as mentions.
    eye_voice_span_ms is given only when the last look at the named object started at most
    max_span_s before the word (else NaN); ms_since_last_look keeps the raw value."""
    lookup = {w: aoi for aoi, ws in keywords.items() for w in ws}
    fs, fe = fix.start_ns.to_numpy(), fix.end_ns.to_numpy()
    toks = [norm(x) for x in words.word]
    p_on, p_off = picture_span
    rows, mentions = [], []
    for k, w in enumerate(words.itertuples()):
        on = t0_ns + int(round(w.start_s * 1e9))
        win0 = on - int(lead_s * 1e9)
        at = fix[(fs <= on) & (fe > on)]
        inwin = fix[(fe > win0) & (fs <= on)]
        dwell = {}                                            # ms on each AOI inside the window
        for f in inwin.itertuples():
            ms = (min(f.end_ns, on) - max(f.start_ns, win0)) / 1e6
            dwell[f.aoi] = dwell.get(f.aoi, 0) + ms
        tok = toks[k]
        named = lookup.get(tok, "")
        nxt = toks[k + 1] if k + 1 < len(toks) else ""
        if named and (tok, nxt) in COMPOUNDS:          # modifier of a compound ("cookie" in "cookie jar")
            named = ""
        if named and p_on and not (p_on <= on <= p_off):   # instructions / chat outside the picture
            named = ""
        rows.append({"word": w.word, "token": tok, "start_s": w.start_s, "end_s": w.end_s,
                     "onset_ns": on, "named_aoi": named,
                     "aoi_at_onset": at.aoi.iloc[0] if len(at) else "",
                     "fixation_order_at_onset": int(at.order.iloc[0]) if len(at) else np.nan,
                     "aois_in_window": ";".join(inwin.aoi.drop_duplicates()),
                     "window_dwell_ms": ";".join(f"{k}:{v:.0f}" for k, v in dwell.items())})
        if named:
            on_it = fix[(fix.aoi == named) & (fs <= on)]
            last = on_it.iloc[-1] if len(on_it) else None
            since = (on - last.start_ns) / 1e6 if last is not None else np.nan
            mentions.append({
                "word": w.word, "named_aoi": named, "start_s": w.start_s, "onset_ns": on,
                "looked_in_window": named in dwell,
                "dwell_in_window_ms": round(dwell.get(named, 0), 0),
                "looking_at_onset": len(at) > 0 and at.aoi.iloc[0] == named,
                "eye_voice_span_ms": round(since, 0) if since <= max_span_s * 1000 else np.nan,
                "ms_since_last_look": round(since, 0),
                "last_fixation_order": int(last.order) if last is not None else np.nan,
                "ever_looked_before": last is not None,
            })
    return pd.DataFrame(rows), pd.DataFrame(mentions)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--rec", required=True)
    ap.add_argument("--results", required=True)
    ap.add_argument("--transcript", help="use this words.csv (word,start_s,end_s) instead of Whisper")
    ap.add_argument("--lead-s", type=float, default=1.0)
    ap.add_argument("--max-span-s", type=float, default=5.0,
                    help="eye-voice span only if the last look at the object began at most this long "
                         "before the word (default 5 s)")
    ap.add_argument("--language", default=None)
    ap.add_argument("--model", default="whisper-large-v3-turbo")
    ap.add_argument("--keywords", help="JSON file {AOI: [words]} replacing the built-in lists")
    ap.add_argument("--retranscribe", action="store_true")
    a = ap.parse_args()

    rec, res = Path(a.rec), Path(a.results)
    if not (res / "fixations_aoi.csv").exists():
        sys.exit(f"No fixations_aoi.csv in {res} - run neon_pipeline.py first.")
    vids = sorted(glob.glob(str(rec / "*.mp4")))
    if not vids:
        sys.exit(f"No scene video (.mp4) in {rec}")
    ts = pd.read_csv(rec / "world_timestamps.csv")
    tcol = next(c for c in ts.columns if "timestamp" in c.lower())
    t0_ns = int(ts[tcol].iloc[0])

    cache = res / "words.csv"
    if a.transcript:
        words = pd.read_csv(a.transcript)
    elif cache.exists() and not a.retranscribe:
        print(f"Using saved transcript {cache} (--retranscribe to redo)")
        words = pd.read_csv(cache)
    else:
        words = transcribe(vids[0], a.model, a.language)
    words.to_csv(cache, index=False)

    off = audio_offset_s(vids[0])
    if abs(off) > 1e-3:
        print(f"Audio starts {off * 1000:+.0f} ms relative to the first video frame - corrected.")
    t0_ns += int(round(off * 1e9))

    keywords = json.loads(Path(a.keywords).read_text()) if a.keywords else KEYWORDS
    fix = pd.read_csv(res / "fixations_aoi.csv").sort_values("start_ns").reset_index(drop=True)
    summ = json.loads((res / "summary.json").read_text()) if (res / "summary.json").exists() else {}
    p_on, p_off = summ.get("picture_on_ns"), summ.get("picture_off_ns")
    sg, mn = align(words, fix, t0_ns, a.lead_s, keywords, a.max_span_s, (p_on, p_off))
    if p_on and p_off:
        sg.insert(5, "during_picture", (sg.onset_ns >= p_on) & (sg.onset_ns <= p_off))
    sg.to_csv(res / "speech_gaze.csv", index=False)
    mn.to_csv(res / "mentions.csv", index=False)

    print(f"\n{len(sg)} words, {len(mn)} name a picture object (lead window {a.lead_s:.1f} s)")
    if len(mn):
        hit = mn.looked_in_window.mean() * 100
        evs = mn.eye_voice_span_ms.dropna()
        print(f"  looked at the named object in the window before the word: {hit:.0f}%")
        if len(evs):
            print(f"  eye-voice span: median {evs.median():.0f} ms (n={len(evs)})")
        print("  mentions per object: " + ", ".join(f"{k} {v}" for k, v in mn.named_aoi.value_counts().items()))
    print(f"\nDone -> {res.resolve()}/speech_gaze.csv, mentions.csv")


if __name__ == "__main__":
    main()
