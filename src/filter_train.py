"""Flag training segments whose reference does not match the audio (MUCS segmentation/label noise).

A seed model's transcript (results/train/<run>.jsonl from run_asr.py) is compared with the reference;
a segment is flagged when both word and character error are very high, i.e. the hypothesis is a different
sentence rather than a spelling/script variant. Ordinary recognition errors (WER 0.5-0.8) are kept.

usage: python filter_train.py ../results/train/turbo_r32_e1__hi__b1.jsonl ../results/train/drop_ids.txt
"""
import json, sys
import jiwer
from metrics import normalize

WER_MIN, CER_MIN, MIN_WORDS = 0.9, 0.7, 3


def misaligned(ref, hyp):
    ref, hyp = normalize(ref), normalize(hyp)
    if len(ref.split()) < MIN_WORDS: return False
    hyp = hyp if hyp.split() else "x"
    return jiwer.wer(ref, hyp) >= WER_MIN and jiwer.cer(ref, hyp) >= CER_MIN


if __name__ == "__main__":
    src, dst = sys.argv[1], sys.argv[2]
    recs = [json.loads(l) for l in open(src, encoding="utf-8")]
    drop = [r for r in recs if misaligned(r["ref"], r["hyp"])]
    open(dst, "w", encoding="utf-8").write("".join(r["id"] + "\n" for r in drop))
    h = lambda rs: sum(r["dur"] for r in rs) / 3600
    print(f"flagged {len(drop)} of {len(recs)} segments ({100 * len(drop) / len(recs):.1f}%), "
          f"{h(drop):.1f} of {h(recs):.1f} h -> {dst}")
