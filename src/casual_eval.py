"""Score models on your own short clips. usage: python casual_eval.py <dir> <name=model[@pad]> ...
<dir> holds audio files plus refs.jsonl ({"file","ref"} per line); writes ../results/local_dev/casual/<name>__hi.jsonl"""
import gc, json, sys
from pathlib import Path
import run_asr, numpy as np, jiwer  # run_asr sets the CUDA dll path
from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio
from metrics import normalize

d = Path(sys.argv[1]); refs = [json.loads(l) for l in open(d / "refs.jsonl", encoding="utf-8")]
out = run_asr.ROOT / "results/local_dev/casual"; out.mkdir(parents=True, exist_ok=True)
for spec in sys.argv[2:]:
    name, m = spec.split("=", 1); m, _, pad = m.partition("@"); pad = float(pad or 0)
    W = WhisperModel(m, device="cuda", compute_type="int8_float16"); R, H = [], []
    with open(out / f"{name}__hi.jsonl", "w", encoding="utf-8") as f:
        for r in refs:
            x = np.concatenate([np.zeros(int(pad * 16000), "float32"), decode_audio(str(d / r["file"]))])
            s, _ = W.transcribe(x, language="hi", beam_size=5, condition_on_previous_text=False, without_timestamps=True)
            h = " ".join(z.text.strip() for z in s)
            f.write(json.dumps(dict(id=r["file"], ref=r["ref"], hyp=h), ensure_ascii=False) + "\n")
            R.append(normalize(r["ref"])); H.append(normalize(h))
            print(f"{name:10} {r['file'][:18]:18} {100 * jiwer.wer(R[-1], H[-1]):5.0f}  {h}")
    print(f"== {name}: WER {100 * jiwer.wer(R, H):.1f}\n", flush=True); del W; gc.collect()
