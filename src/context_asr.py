"""Decode with context: join neighbouring clips of a recording into windows (<= --max_s), decode once, keep word times.

MUCS clip times are rounded to whole seconds, so clip cuts fall inside words. Joined windows have fewer cuts.
usage: python context_asr.py --model ../models/turbo_r32_cf_e1_ct2 --tag turbo_r32_cf_e1 --split blind
writes results/<split>/words/<tag>.jsonl (resumable): {rec, s, e, ids, words: [[start, end, word], ...]}
"""
import argparse, json, time
import run_asr  # noqa: F401  (sets the CUDA DLL path on Windows)
from faster_whisper import WhisperModel
from mucs import load_split, read_audio, ROOT


def windows(rows, max_s, max_gap=1.0):
    g = []
    for r in sorted(rows, key=lambda r: (r["rec"], r["start"])):
        if g and r["rec"] == g[0]["rec"] and r["start"] - g[-1]["end"] <= max_gap and r["end"] - g[0]["start"] <= max_s:
            g.append(r)
        else:
            if g: yield g
            g = [r]
    if g: yield g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="blind"); ap.add_argument("--model", required=True); ap.add_argument("--tag", required=True)
    ap.add_argument("--max_s", type=float, default=28); ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--device", default="cuda"); ap.add_argument("--compute", default="int8_float16")
    ap.add_argument("--limit", type=int, default=0); ap.add_argument("--root", default=None, help="split dir, if not data/raw/<split>")
    ap.add_argument("--shard", default="0/1", help="i/n: decode every n-th window (one process per GPU)")
    a = ap.parse_args(); i, n_sh = map(int, a.shard.split("/")); sfx = f"_{i}of{n_sh}" if n_sh > 1 else ""
    outp = ROOT / "results" / a.split / "words" / f"{a.tag}{sfx}.jsonl"; outp.parent.mkdir(parents=True, exist_ok=True)
    done = {(j["rec"], j["s"]) for j in map(json.loads, open(outp, encoding="utf-8"))} if outp.exists() else set()
    m = WhisperModel(a.model, device=a.device, compute_type=a.compute); t0 = time.time(); n = 0
    G = list(windows(load_split(a.split, a.root), a.max_s))[i::n_sh]
    with open(outp, "a", encoding="utf-8") as f:
        for k, g in enumerate(G[:a.limit] if a.limit else G):
            s, e = g[0]["start"], g[-1]["end"]
            if (g[0]["rec"], s) in done: continue
            segs, _ = m.transcribe(read_audio(dict(g[0], end=e)), language="hi", beam_size=a.beam, word_timestamps=True,
                                   condition_on_previous_text=False, without_timestamps=True)
            w = [[round(s + x.start, 2), round(s + x.end, 2), x.word.strip()] for q in segs for x in q.words]
            f.write(json.dumps(dict(rec=g[0]["rec"], s=s, e=e, ids=[r["id"] for r in g], words=w), ensure_ascii=False) + "\n"); f.flush()
            n += 1
            if n % 100 == 0: print(f"{k+1}/{len(G)} windows, {time.time()-t0:.0f}s", flush=True)
    print("done", outp)


if __name__ == "__main__":
    main()
