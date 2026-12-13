"""Premature end-of-transcript recovery for a fine-tuned Whisper (after CrisperWhisper's early-EOT guard).

The fine-tuned model sometimes ends a transcript at a clause boundary with speech still left in the clip.
For each hypothesis from run_asr.py:
  1. teacher-force the hypothesis and read P(EOT) at the point where it stopped;
     a confident stop (P >= --keep_p, default 0.7) is left alone;
  2. otherwise forbid EOT at that one position and continue greedily;
  3. keep the longer transcript only if the continuation itself ends with a confident EOT
     (P >= --accept_p, default 0.9) within --max_new tokens and does not repeat itself; else revert.
Thresholds are CrisperWhisper's published values, not tuned on MUCS.

usage: python eos_recover.py --model <merged HF dir> --split blind --run turbo_r32_cf_e1__hi
writes results/<split>/<run>__eosfix.jsonl (same rows; hyp replaced where recovered, plus eos_* fields)
"""
import argparse, json
import torch
from transformers import WhisperForConditionalGeneration, WhisperProcessor
from mucs import load_split, read_audio, ROOT

ap = argparse.ArgumentParser()
ap.add_argument("--model", required=True); ap.add_argument("--split", default="blind")
ap.add_argument("--run", required=True, help="results/<split>/<run>.jsonl from run_asr.py")
ap.add_argument("--keep_p", type=float, default=0.7); ap.add_argument("--accept_p", type=float, default=0.9)
ap.add_argument("--max_new", type=int, default=120); ap.add_argument("--limit", type=int, default=0)
a = ap.parse_args()

dev = "cuda" if torch.cuda.is_available() else "cpu"; dt = torch.float16 if dev == "cuda" else torch.float32
proc = WhisperProcessor.from_pretrained(a.model, language="hindi", task="transcribe")
tok, fe = proc.tokenizer, proc.feature_extractor
tok.set_prefix_tokens(language="hindi", task="transcribe", predict_timestamps=False)
EOT = tok.eos_token_id
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=dt).to(dev).eval()

audio = {r["id"]: r for r in load_split(a.split)}
src = ROOT / "results" / a.split / f"{a.run}.jsonl"
outp = ROOT / "results" / a.split / f"{a.run}__eosfix{f'_lim{a.limit}' if a.limit else ''}.jsonl"
done = {json.loads(l)["id"] for l in open(outp, encoding="utf-8")} if outp.exists() else set()
rows = [r for r in map(json.loads, open(src, encoding="utf-8")) if r["id"] not in done]
if a.limit: rows = rows[: a.limit]


def repeats(ids, n=4, times=3):
    """True if some n-gram of new tokens occurs `times` or more (a decoding loop)."""
    grams = [tuple(ids[i:i + n]) for i in range(len(ids) - n + 1)]
    return any(grams.count(g) >= times for g in set(grams))


@torch.no_grad()
def recover(r):
    feats = fe(read_audio(audio[r["id"]]), sampling_rate=16000, return_tensors="pt").input_features.to(dev, dt)
    enc = model.model.encoder(feats).last_hidden_state
    prefix = tok(r["hyp"]).input_ids[:-1]  # SOT hi transcribe notimestamps <hyp tokens>, no EOT
    if len(prefix) + a.max_new > 440: return r["hyp"], None, None, "too_long"
    ids = torch.tensor([prefix], device=dev)
    out = model.model.decoder(input_ids=ids, encoder_hidden_states=enc, use_cache=True)
    logits = model.proj_out(out.last_hidden_state[:, -1]).float()
    p_stop = logits.softmax(-1)[0, EOT].item()
    if p_stop >= a.keep_p: return r["hyp"], p_stop, None, "confident_stop"
    past, new = out.past_key_values, []
    logits[0, EOT] = -float("inf")  # force past the premature stop, once
    for _ in range(a.max_new):
        nxt = int(logits.argmax(-1))
        if nxt == EOT:
            p_end = logits.softmax(-1)[0, EOT].item()
            if not new: return r["hyp"], p_stop, p_end, "empty"
            if p_end < a.accept_p: return r["hyp"], p_stop, p_end, "unsure_end"
            if repeats(new): return r["hyp"], p_stop, p_end, "loop"
            return tok.decode(prefix[4:] + new, skip_special_tokens=True).strip(), p_stop, p_end, "recovered"
        new.append(nxt)
        out = model.model.decoder(input_ids=torch.tensor([[nxt]], device=dev), encoder_hidden_states=enc,
                                  past_key_values=past, use_cache=True)
        past = out.past_key_values
        logits = model.proj_out(out.last_hidden_state[:, -1]).float()
    return r["hyp"], p_stop, None, "no_end"


from tqdm import tqdm
stats = {}
with open(outp, "a", encoding="utf-8") as f:
    for r in tqdm(rows):
        hyp, ps, pe, why = recover(r)
        stats[why] = stats.get(why, 0) + 1
        f.write(json.dumps(dict(r, hyp=hyp, eos_orig=r["hyp"], eos_p_stop=ps, eos_p_end=pe, eos_status=why),
                           ensure_ascii=False) + "\n"); f.flush()
print(stats)
