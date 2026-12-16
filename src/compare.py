"""Compare models on the clips they share, with paired bootstrap confidence intervals.

usage (from the repo root):
  python src/compare.py iv_test big=turbo_r32a32_big__hi__p0.2.jsonl trelis=trelis_mc__hi__sub450.jsonl --group speaker
  python src/compare.py blind big=turbo_r32a32_big__hi__p0.2.jsonl trelis=trelis_mc__hi__sub1000.jsonl --group recording

The first model is the reference for the "minus" lines. Files are read from results/<split>/.

Scores (errors per 100 reference words):
  strict          our normalisation (metrics.normalize): lowercase, no punctuation; script must match
  script-ignored  every Devanagari word with a known Latin spelling is replaced by it on both sides before scoring
                  (results/train/score_d2l.json from MUCS train + results/train/iv_pairs.json from IndicVoices train
                  annotations), so "टेक्नोलॉजी" and "technology" count as the same word
  sound-only      a rough consonant key for both scripts (diagnostic only)
Groups for the bootstrap: speaker (iv_test, needs data/raw/iv_test/transcripts/utt2spk), recording (MUCS), hiacc (speaker
prefix of the clip id), clip.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np, jiwer

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from metrics import normalize, script  # noqa: E402

d2l = json.load(open(ROOT / "results/train/score_d2l.json", encoding="utf-8"))
iv = json.load(open(ROOT / "results/train/iv_pairs.json", encoding="utf-8"))
M = {normalize(k): (v if isinstance(v, str) else v[0][0]) for k, v in d2l.items()}
for k, v in iv.items():
    n = sum(c for _, c in v)
    if v[0][1] >= 2 and v[0][1] / n > .5: M[normalize(k)] = v[0][0].lower()
hn = lambda w: w.replace('़', '').replace('ँ', 'ं')
M = {hn(k): v for k, v in M.items()}
L = lambda s: [M.get(hn(w), hn(w)) for w in normalize(s).split()]
C = dict(zip('कखगघचछजझटठडढणतथदधनपफबभमयरलवशषसह', 'k k g g c c j j t t d d n t t d d n p f b b m y r l v s s s h'.split()))


def sk(w):
    if script(w) == 'D': return ''.join({'ं': 'n'}.get(c, C.get(c, '')) for c in w)
    w = w.replace('tion', 'sn').replace('ph', 'f').replace('sh', 's').replace('ch', 'c').replace('th', 't').replace('ck', 'k') \
         .replace('x', 'ks').replace('w', 'v').replace('z', 'j').replace('q', 'k')
    w = re.sub(r'c(?=[eiy])', 's', w); w = re.sub(r'c(?![h])', 'k', w) if 'ch' not in w else w
    w = re.sub(r'(.)\1', r'\1', w); return re.sub('[aeiouyh]', '', w)


def snd(w):
    if script(w) != 'D': w = w.replace('aa', 'a').replace('ee', 'i').replace('oo', 'u')
    k = sk(w) if script(w) == 'L' else ''.join({'ं': 'n', 'ँ': 'n', 'ः': 'h'}.get(c, C.get(c, '')) for c in w.replace('़', ''))
    k = k.replace('y', '').replace('h', '').replace('c', 'k').replace('j', 'g').replace('v', 'b').replace('w', 'b') \
         .replace('t', 'd').replace('p', 'b')
    return re.sub(r'(.)\1+', r'\1', k) or '_'


def errs(o): return o.substitutions + o.deletions + o.insertions


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("split"); ap.add_argument("models", nargs="+", help="name=file.jsonl, first one is the reference")
    ap.add_argument("--group", default="clip", choices=["clip", "speaker", "recording", "hiacc"])
    a = ap.parse_args()
    models = dict(m.split("=", 1) for m in a.models); ref = next(iter(models))
    A = {m: {j['id']: j for j in map(json.loads, open(ROOT / "results" / a.split / f, encoding='utf-8'))} for m, f in models.items()}
    ids = sorted(set.intersection(*[set(x) for x in A.values()])); ids = [i for i in ids if normalize(A[ref][i]['ref'])]
    if a.group == "speaker":
        spk = {l.split()[0]: l.split()[1] for l in open(ROOT / "data/raw/iv_test/transcripts/utt2spk")}
        gf = lambda i: spk.get(i, i)
    else:
        gf = {"clip": lambda i: i, "recording": lambda i: i.rsplit('_', 1)[0], "hiacc": lambda i: i[:4]}[a.group]
    grp = np.array([gf(i) for i in ids]); print(f"== {a.split}: {len(ids)} clips, {len(set(grp))} groups ({a.group})")
    E = {}
    for m, x in A.items():
        X = []
        for i in ids:
            j = x[i]; r = A[ref][i]['ref']; rr, hh = normalize(r), normalize(j['hyp']) or '<e>'
            o2 = jiwer.process_words(' '.join(L(r)), ' '.join(L(j['hyp'])) or '<e>')
            o3 = jiwer.process_words(' '.join(snd(w) for w in rr.split()), ' '.join(snd(w) for w in hh.split()))
            X.append((errs(jiwer.process_words(rr, hh)), errs(o2), errs(o3), o2.insertions, len(rr.split()), j['sec']))
        X = np.array(X, float); E[m] = X; t = X[:, :4].sum(0) / X[:, 4].sum() * 100
        print(f"{m:10} strict {t[0]:5.1f}  script-ignored {t[1]:5.1f}  sound-only {t[2]:5.1f}  ins {t[3]:4.1f}  s/clip {X[:, 5].mean():.2f}")
    u = np.unique(grp); k = np.random.default_rng(0).integers(0, len(u), (4000, len(u)))
    G = {m: np.array([E[m][grp == g].sum(0) for g in u]) for m in E}
    for m in E:
        if m == ref: continue
        for c, nm in ((0, "strict"), (1, "script-ignored"), (2, "sound-only")):
            d = 100 * (G[ref][k, c].sum(1) - G[m][k, c].sum(1)) / G[m][k, 4].sum(1)
            pt = 100 * (G[ref][:, c].sum() - G[m][:, c].sum()) / G[m][:, 4].sum()
            print(f"   {ref} minus {m:8} {nm:14} {pt:+5.1f}  95% CI [{np.percentile(d, 2.5):+.1f}, {np.percentile(d, 97.5):+.1f}]")


if __name__ == "__main__":
    main()
