"""Re-cut a split from word times instead of the rounded subtitle times (cf. Wiesner et al. 2021, "Toss" cleanup).

1. context_asr.py decodes long windows and gives every recognised word a time.
2. Each recording's full reference is aligned to its recognised words. A cut is allowed only between two reference words that
   were both recognised, back to back. Soft cuts snap to the quietest point nearby; hard cuts (--hard share) land on a whole
   second, like the MUCS clips, and a cut word goes to the side holding most of it (near-ties are not cut).
3. Pieces that disagree with the recogniser (WER > --max_wer) are thrown away. English words get Latin spelling (--map).
usage: python realign.py --split train [--root DIR] --words w0.jsonl w1.jsonl --map ../results/train/d2l.json --out m.jsonl
"""
import argparse, json, random
from collections import defaultdict
import numpy as np, soundfile as sf
from rapidfuzz.distance import Levenshtein
from metrics import normalize
from mucs import load_split


def cuts_for(rec, wav, ref, hyp, keys_r, keys_h, hard, rng):
    """ref index -> cut time placed before that word"""
    x, sr = sf.read(wav, dtype="float32")
    if x.ndim > 1: x = x.mean(1)
    h = sr // 50; e = np.sqrt(np.convolve((x[: len(x) // h * h].reshape(-1, h) ** 2).mean(1), np.ones(3) / 3, "same"))  # 20 ms
    m = {}
    for b in Levenshtein.opcodes(keys_r, keys_h):
        if b.tag == "equal":
            for k in range(b.src_end - b.src_start): m[b.src_start + k] = b.dest_start + k
    soft, hardc = {}, {}
    for i in range(1, len(ref)):
        a, b = m.get(i - 1), m.get(i)
        if a is None or b != a + 1: continue
        t = hyp[b][0]
        if not 0 <= t - hyp[a][1] + 1e-6 < 5: continue
        lo, hi = max(0, int((t - .25) * 50)), min(len(e), int((t + .15) * 50))
        if hi > lo: soft[i] = (lo + int(e[lo:hi].argmin()) + .5) / 50
        for T in {int(t), int(t) + 1}:  # whole second inside word a (T<t) or word b (T>=t)
            s0, s1 = (hyp[a][0], t) if T < t else (t, hyp[b][1])
            if not s0 <= T <= s1 or s1 - s0 > 1.5: continue
            lost = (t - T if T < t else T - t) / max(s1 - s0, .01)  # share of that word on the wrong side
            if lost <= .35: hardc[i] = float(T)
    return m, soft, hardc


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="train"); ap.add_argument("--root", default=None)
    ap.add_argument("--words", nargs="+", required=True); ap.add_argument("--map", default=""); ap.add_argument("--out", required=True)
    ap.add_argument("--max_s", type=float, default=28); ap.add_argument("--max_wer", type=float, default=.5)
    ap.add_argument("--hard", type=float, default=.5); ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args(); rng = random.Random(a.seed)
    M = json.load(open(a.map, encoding="utf-8")) if a.map else {}
    key = lambda w: "".join(M.get(v, v) for v in normalize(w).split())
    rows, H = defaultdict(list), defaultdict(list)
    for r in load_split(a.split, a.root): rows[r["rec"]].append(r)
    for p in a.words:
        for j in map(json.loads, open(p, encoding="utf-8")): H[j["rec"]] += j["words"]
    out, tossed, total, skipped = [], 0., 0., 0
    for rec in sorted(rows):
        if rec not in H: skipped += 1; continue
        R = sorted(rows[rec], key=lambda r: r["start"])
        ref = [M.get(w, w) for r in R for w in r["text"].split() if key(w)]
        hyp = [w for w in sorted(H[rec]) if key(w[2]) and w[1] - w[0] >= .03]  # zero-length words = run-on text after the audio ends
        kr, kh = [key(w) for w in ref], [key(w[2]) for w in hyp]
        m, soft, hardc = cuts_for(rec, R[0]["wav"], ref, hyp, kr, kh, a.hard, rng)
        total += sum(r["end"] - r["start"] for r in R)
        pts = sorted(set(soft) | set(hardc)); k = 0
        cut = lambda i: hardc[i] if i in hardc and (rng.random() < a.hard or i not in soft) else soft.get(i)
        if not pts: continue
        i, t = pts[0], cut(pts[0])
        while k < len(pts) - 1:
            cap = rng.uniform(1, rng.choice([10, a.max_s])); n = k + 1  # half short, like the MUCS clips
            if hyp[m[pts[n]]][0] - t > a.max_s: k = n; i, t = pts[k], cut(pts[k]); continue  # nothing trustworthy for too long
            while n + 1 < len(pts) and hyp[m[pts[n + 1]]][0] - t <= cap: n += 1
            j, u = pts[n], cut(pts[n])
            if u - t < .5: k = n; continue  # too short: let it grow into the next piece
            d = Levenshtein.distance(kr[i:j], kh[m[i]:m[j]])
            if d / (j - i) <= a.max_wer and u - t <= 30: out.append(dict(id=f"{rec}_{i}", rec=rec, start=round(t, 2), end=round(u, 2), text=" ".join(ref[i:j]), wer=round(d / (j - i), 3)))
            else: tossed += u - t
            k, i, t = n, j, u
    with open(a.out, "w", encoding="utf-8") as f:
        for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    L = np.array([o["end"] - o["start"] for o in out])
    print(f"realign: {len(out)} clips, {L.sum()/3600:.1f} h of {total/3600:.1f} h kept, {tossed/3600:.1f} h tossed for WER, "
          f"mean {L.mean():.1f} s, whole-second cuts {np.mean([o['start'] % 1 == 0 for o in out]):.0%}, recordings without words {skipped}")


if __name__ == "__main__":
    main()
