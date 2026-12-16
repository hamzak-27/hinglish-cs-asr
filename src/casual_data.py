"""Casual Hinglish clips from IndicVoices Hindi (AI4Bharat, CC BY 4.0) for train_lora.py --manifest and run_asr.py --split.

Reads a parquet copy in which the annotators' English words are in Latin script. Consecutive clips of one speaker and task are
joined up to a random length (like realign.py), broken labels are dropped, and spoken short forms (वो, पे, ये) are kept.
usage: python casual_data.py train --wav_dir ../data/raw/train --out iv.jsonl --hours 60 [--pairs iv_pairs.json]
       python casual_data.py test --wav_dir ../data/raw/iv_test --hours 1.5      (Kaldi-style split, single clips)
       python casual_data.py hiacc --in Corpus.zip --wav_dir ../data/raw/hiacc   (HiACC adults, testing only)
       python casual_data.py mix --in a.jsonl:60 b.jsonl:60 --out mix.jsonl      (random hours from each manifest)
"""
import argparse, io, json, os, random, re, time, zlib
from collections import Counter, defaultdict
from pathlib import Path

REPO = "dianavdavidson/indic-voices-hinglish-nospeakeroverlap-spon3.3-acronyms-fixed2"
NSHARD = {"train": 67, "test": 15}
SPOKEN = {("वह", "वो"), ("पर", "पे"), ("यह", "ये"), ("न", "ना"), ("वह", "वोह")}  # (normalised label, what was said)
DEV, LAT = re.compile(r"[ऀ-ॿ]"), re.compile(r"[a-z]", re.I)


def label(r):
    """training text, or None if the label can't be trusted"""
    if "unintelligible" in f"{r['verbatim']} {r['unsanitized_verbatim']}": return None
    clean = lambda s: re.sub(r"\s+", " ", re.sub(r"[‌‍]", "", s or "").replace("-", " ").replace("–", " ")).strip()
    x, v = clean(r["hinglish_mixed_script_lowercase"]).split(), clean(r["verbatim"]).split()
    if not x or any((DEV.search(w) and LAT.search(w)) or re.search(r"[<>\[\]{}_]", w) for w in x): return None
    if len(x) == len(v): x = [b if (a, b) in SPOKEN else a for a, b in zip(x, v)]
    t = " ".join(x); cps = len(t) / max(r["duration"], .1)
    return t if 2 <= cps <= 30 else None


def shards(split, only=None):
    from huggingface_hub import hf_hub_download
    import pyarrow.parquet as pq
    cols = ["audio_filepath", "duration", "verbatim", "unsanitized_verbatim", "hinglish_mixed_script_lowercase", "no_noise_inds_merged_acronyms",
            "speaker_id", "scenario", "task_name", "count_english_words"]
    for k in range(NSHARD[split]) if only is None else only:
        name = f"data/{split}-{k:05d}-of-{NSHARD[split]:05d}.parquet"
        for t in range(8):
            if os.environ.get("IV_LOCAL"): p = os.environ["IV_LOCAL"]; break
            try: p = hf_hub_download(REPO, name, repo_type="dataset", local_dir="/tmp/iv"); break
            except Exception as e:
                if t == 7: raise
                print("retry", name, type(e).__name__, flush=True); time.sleep(30 * (t + 1))
        for b in pq.ParquetFile(p).iter_batches(batch_size=64, columns=cols):
            yield from b.to_pylist()
        if not os.environ.get("IV_LOCAL"): os.remove(p)
        print("shard", k, "done", flush=True)


def audio(r):
    import numpy as np, soundfile as sf
    x, sr = sf.read(io.BytesIO(r["audio_filepath"]["bytes"]), dtype="float32")
    assert sr == 16000, sr
    return x.mean(1) if x.ndim > 1 else x


def write_split(W, rows):
    """Kaldi-style files that mucs.load_split reads"""
    T = W / "transcripts"; T.mkdir(parents=True, exist_ok=True)
    for f, line in (("text", "{id} {text}"), ("utt2spk", "{id} {spk}"), ("segments", "{id} {rec} {start} {end}")):
        with open(T / f, "w", encoding="utf-8", newline="\n") as h: h.writelines(line.format(**o) + "\n" for o in rows)


def hiacc(zip_path, W):
    import csv, zipfile, soundfile as sf
    z = zipfile.ZipFile(zip_path); wav = {Path(n).name: n for n in z.namelist() if "/adult/audio/" in n and n.endswith(".wav")}
    rows, miss = [], 0
    for r in csv.DictReader(io.TextIOWrapper(z.open("Corpus/adult/metadata/sentence_stats.csv"), encoding="utf-8-sig")):
        f, t = r["audio"].strip(), " ".join(r["sentence"].split())
        if f not in wav or not t: miss += 1; continue
        x, sr = sf.read(io.BytesIO(z.read(wav[f])), dtype="float32"); assert sr == 16000, sr
        W.mkdir(parents=True, exist_ok=True); sf.write(W / f, x, sr, subtype="PCM_16")
        rows.append(dict(id=Path(f).stem, rec=Path(f).stem, start=0.0, end=round(len(x) / sr, 3), text=t, spk=f[:4]))
    write_split(W, rows); print(f"hiacc: {len(rows)} clips, {sum(r['end'] for r in rows) / 3600:.2f} h, speakers {len({r['spk'] for r in rows})}, skipped {miss}")


def keep(key, p):  # deterministic random choice
    return zlib.crc32(key.encode()) / 2**32 < p


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["train", "test", "hiacc", "mix"]); ap.add_argument("--wav_dir"); ap.add_argument("--out"); ap.add_argument("--pairs")
    ap.add_argument("--hours", type=float, default=60); ap.add_argument("--in", dest="inp", nargs="*"); ap.add_argument("--only", type=int, nargs="*")
    ap.add_argument("--p", type=float, nargs=4, default=[.6, .25, .12, .03], help="share kept: conversation with/without English, extempore with/without")
    ap.add_argument("--spk_max", type=float, default=600, help="train: most seconds kept per speaker")
    a = ap.parse_args(); rng = random.Random(0)
    if a.what == "mix":
        out = []
        for spec in a.inp:
            p, h = spec.rsplit(":", 1); R = [json.loads(l) for l in open(p, encoding="utf-8")]; rng.shuffle(R); s = n = 0
            for r in R:
                if s >= float(h) * 3600: break
                out.append(r); s += r["end"] - r["start"]; n += 1
            print(f"mix: {p} {n} of {len(R)} clips, {s / 3600:.1f} h")
            assert s >= .8 * float(h) * 3600 or os.environ.get("MIX_TAKE_ALL"), f"{p} has too little audio"
        with open(a.out, "w", encoding="utf-8") as f:
            for r in out: f.write(json.dumps(r, ensure_ascii=False) + "\n")
        return
    if a.what == "hiacc": return hiacc(a.inp[0], Path(a.wav_dir))
    import numpy as np, soundfile as sf
    W = Path(a.wav_dir); W.mkdir(parents=True, exist_ok=True)
    out, pairs, stat, spk, bad, n = [], defaultdict(Counter), Counter(), Counter(), 0, 0
    g, gs, cap = [], 0., 0.

    def flush():
        nonlocal g, gs
        if not g: return
        r, en = g[0][0], any(LAT.search(t) for _, t in g)
        conv = r["scenario"] == "Conversation"
        p = a.p[(0 if conv else 2) + (0 if en else 1)] if a.what == "train" else (.5 if conv else .1) * en
        uid = f"iv{n:06d}"
        if gs >= 1 and keep(f"{r['speaker_id']}{uid}", p) and spk[r["speaker_id"]] < (a.spk_max if a.what == "train" else 60):
            x = np.concatenate([audio(q) for q, _ in g]); sf.write(W / f"{uid}.wav", x, 16000, subtype="PCM_16"); d = len(x) / 16000
            out.append(dict(id=uid, rec=uid, start=0., end=round(d, 3), text=" ".join(t for _, t in g), spk=r["speaker_id"], kind=r["scenario"], wer=0))
            spk[r["speaker_id"]] += d; stat[r["scenario"]] += d / 3600
        g, gs = [], 0.

    for r in shards(a.what, a.only):
        n += 1; t = label(r)
        if a.pairs:
            for d, e in re.findall(r"(\S+)\s*\[([a-z]+)\]", (r["no_noise_inds_merged_acronyms"] or "").lower()): pairs[d][e] += 1
        if t is None or r["duration"] > 28: bad += 1; flush(); continue
        if g and (g[0][0]["speaker_id"], g[0][0]["task_name"]) != (r["speaker_id"], r["task_name"]): flush()
        if g and (a.what == "test" or gs + r["duration"] > cap): flush()
        if not g: cap = rng.uniform(1, rng.choice([10, 28]))
        g.append((r, t)); gs += r["duration"]
    flush()
    if a.what == "test":
        rng.shuffle(out); s, k = 0, []
        for o in out:
            if s < a.hours * 3600: k.append(o); s += o["end"]
        out = k; write_split(W, out)
    if a.out:
        with open(a.out, "w", encoding="utf-8") as f:
            for o in out: f.write(json.dumps(o, ensure_ascii=False) + "\n")
    if a.pairs: json.dump({d: c.most_common(3) for d, c in pairs.items()}, open(a.pairs, "w", encoding="utf-8"), ensure_ascii=False)
    H = sum(o["end"] for o in out) / 3600
    print(f"casual {a.what}: {n} rows read, {bad} dropped, {len(out)} clips, {H:.1f} h, mean {H * 3600 / max(len(out), 1):.1f} s, "
          f"speakers {len({o['spk'] for o in out})}, hours by kind before trimming {dict((k, round(v, 1)) for k, v in stat.items())}, "
          f"with English {np.mean([bool(LAT.search(o['text'])) for o in out]):.0%}")


if __name__ == "__main__":
    main()
