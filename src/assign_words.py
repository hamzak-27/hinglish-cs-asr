"""Turn joined-window word times (context_asr.py) back into per-clip hypotheses: a word goes to the clip holding its middle.
usage: python assign_words.py --split blind --tag turbo_r32_cf_e1 [--shift 0]   writes results/<split>/<tag>_ctx__hi.jsonl
"""
import argparse, glob, json
from bisect import bisect_right
from collections import defaultdict
from mucs import load_split, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--split", default="blind"); ap.add_argument("--tag", required=True)
ap.add_argument("--min_dur", type=float, default=.03, help="drop words shorter than this: zero-length words are run-on text after the audio ends")
ap.add_argument("--shift", type=float, default=0, help="seconds added to word times before assigning")
a = ap.parse_args()
W = defaultdict(list)
for p in glob.glob(str(ROOT / "results" / a.split / "words" / f"{a.tag}*.jsonl")):
    for j in map(json.loads, open(p, encoding="utf-8")): W[j["rec"]] += j["words"]
rows = load_split(a.split); by = defaultdict(list)
for r in rows: by[r["rec"]].append(r)
hyp = defaultdict(list)
for rec, R in by.items():
    R.sort(key=lambda r: r["start"]); starts = [r["start"] for r in R]
    for s, e, w in sorted(W.get(rec, [])):
        if e - s < a.min_dur: continue
        m = (s + e) / 2 + a.shift; k = bisect_right(starts, m) - 1
        if k >= 0 and m < R[k]["end"]: hyp[R[k]["id"]].append(w)
sfx = f"_ctx{a.shift:+g}" if a.shift else "_ctx"
with open(ROOT / "results" / a.split / f"{a.tag}{sfx}__hi.jsonl", "w", encoding="utf-8") as f:
    for r in rows:
        f.write(json.dumps({"id": r["id"], "ref": r["text"], "hyp": " ".join(hyp[r["id"]]), "lang": "hi", "dur": r["end"] - r["start"], "sec": 0}, ensure_ascii=False) + "\n")
print("recordings with words:", sum(1 for r in by if r in W), "of", len(by))
