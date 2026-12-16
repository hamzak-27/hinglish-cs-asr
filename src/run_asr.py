"""Transcribe a MUCS split with faster-whisper (zero-shot or a fine-tuned CTranslate2 model).

usage: python run_asr.py --model small --lang hi [--subset 300] [--device cpu --compute int8]
writes results/<split>/<model>__<lang>[__sub<N>].jsonl  (resumable)
"""
import argparse, json, os, sys, time
from pathlib import Path
if sys.platform == "win32":  # CUDA libs from the nvidia-cublas-cu12 / nvidia-cudnn-cu12 wheels, if installed
    import site
    for sp in site.getsitepackages():
        for lib in ("cublas", "cudnn"):
            d = Path(sp) / "nvidia" / lib / "bin"
            if d.is_dir(): os.environ["PATH"] = str(d) + os.pathsep + os.environ["PATH"]
import numpy as np
from faster_whisper import WhisperModel
from mucs import load_split, read_audio, ROOT


def subset(rows, n):
    """Deterministic spread over all recordings: every k-th utterance."""
    if not n or n >= len(rows): return rows
    k = len(rows) / n
    return [rows[int(i * k)] for i in range(n)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", default="test"); ap.add_argument("--model", default="small")
    ap.add_argument("--lang", default="hi", help="hi | en | auto")
    ap.add_argument("--subset", type=int, default=0); ap.add_argument("--beam", type=int, default=5)
    ap.add_argument("--device", default="cpu"); ap.add_argument("--compute", default="int8")
    ap.add_argument("--tag", default="", help="name for the output file (defaults to model name)")
    ap.add_argument("--chunk", type=float, default=0,
                    help="split each clip at VAD pauses into pieces of at most this many seconds and decode them "
                         "separately (counters early stopping after the first sentence); 0 = whole clip")
    ap.add_argument("--vad_thr", type=float, default=0.3, help="Silero speech threshold for --chunk (lower keeps more audio)")
    ap.add_argument("--pad", type=float, default=0, help="seconds of silence added before each clip")
    ap.add_argument("--max_new", type=int, default=0, help="most tokens per 30 s window (faster-whisper default 224 cuts dense Devanagari speech; try 440)")
    ap.add_argument("--mark", default="", help="special token put after the language token, e.g. '<|mixedcode|>'")
    a = ap.parse_args()
    rows = subset(load_split(a.split), a.subset)
    name = a.tag or Path(a.model).name.replace("/", "_")
    suf = (f"__c{a.chunk:g}" if a.chunk else "") + (f"__b{a.beam}" if a.beam != 5 else "") + (f"__p{a.pad:g}" if a.pad else "")
    outp = ROOT / "results" / a.split / f"{name}__{a.lang}{suf}{f'__sub{a.subset}' if a.subset else ''}.jsonl"
    outp.parent.mkdir(parents=True, exist_ok=True)
    done = {json.loads(l)["id"] for l in open(outp, encoding="utf-8")} if outp.exists() else set()
    m = WhisperModel(a.model, device=a.device, compute_type=a.compute)
    if a.mark:
        mk, get = m.hf_tokenizer.token_to_id(a.mark), m.get_prompt; assert mk is not None, a.mark
        def prompt(tok, *x, **k):
            p = get(tok, *x, **k); i = p.index(tok.language) + 1; return p[:i] + [mk] + p[i:]
        m.get_prompt = prompt
    if a.chunk:
        from faster_whisper import BatchedInferencePipeline
        bm = BatchedInferencePipeline(m)
    from tqdm import tqdm
    with open(outp, "a", encoding="utf-8") as f:
        for r in tqdm([r for r in rows if r["id"] not in done]):
            if time.time() > float(os.environ.get("STOP_AT", "inf")): print("stopping for STOP_AT"); break
            x = read_audio(r); t0 = time.time()
            if a.pad: x = np.concatenate([np.zeros(int(a.pad * 16000), x.dtype), x])
            lang = None if a.lang == "auto" else a.lang
            if a.chunk:
                segs, info = bm.transcribe(x, language=lang, beam_size=a.beam, batch_size=8, chunk_length=a.chunk,
                                           vad_filter=True, vad_parameters={"threshold": a.vad_thr},
                                           condition_on_previous_text=False, without_timestamps=True)
            else:
                segs, info = m.transcribe(x, language=lang, beam_size=a.beam,
                                          condition_on_previous_text=False, without_timestamps=True,
                                          **({"max_new_tokens": a.max_new} if a.max_new else {}))
            hyp = " ".join(s.text.strip() for s in segs)
            f.write(json.dumps({"id": r["id"], "ref": r["text"], "hyp": hyp, "lang": info.language,
                                "dur": r["end"] - r["start"], "sec": time.time() - t0}, ensure_ascii=False) + "\n"); f.flush()


if __name__ == "__main__":
    main()
