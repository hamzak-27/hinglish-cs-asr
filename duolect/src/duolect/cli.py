"""duolect talk.mp3                 print the transcript
duolect talk.mp3 -o talk.json     write JSON (text + timed segments)
duolect a.wav b.m4a -o out/       one JSON per file into a folder
"""
import argparse
import os
import sys


def main(argv=None):
    ap = argparse.ArgumentParser(prog="duolect", description="Hinglish speech recognition (offline).")
    ap.add_argument("audio", nargs="+", help="audio or video files (wav, mp3, m4a, mp4, ...)")
    ap.add_argument("-o", "--output", help="output .json file (one input) or folder")
    ap.add_argument("--format", choices=["json", "txt"], default=None, help="output format (default: from -o, else txt)")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--backend", default="faster-whisper", choices=["faster-whisper", "transformers"])
    ap.add_argument("--model", default=None, help="Hugging Face repo id or local folder")
    ap.add_argument("--beam_size", type=int, default=5)
    ap.add_argument("--version", action="version", version=f"duolect {__import__('duolect').__version__}")
    a = ap.parse_args(argv)
    try:
        sys.stdout.reconfigure(encoding="utf-8")
    except Exception:
        pass

    from .model import Duolect
    m = Duolect(model=a.model, backend=a.backend, device=a.device)
    print(f"[duolect] {m.model_name} on {m.device} ({m.compute_type})", file=sys.stderr)

    out = a.output
    many = len(a.audio) > 1 or (out and (out.endswith(("/", "\\")) or os.path.isdir(out)))
    if many and out:
        os.makedirs(out, exist_ok=True)
    for path in a.audio:
        t = m.transcribe(path, beam_size=a.beam_size)
        print(f"[duolect] {path}: {t.duration:.1f} s audio in {t.seconds:.1f} s", file=sys.stderr)
        fmt = a.format or ("json" if out and (many or out.endswith(".json")) else "txt")
        body = t.to_json() if fmt == "json" else t.text
        if not out:
            print(body)
            continue
        dest = os.path.join(out, os.path.splitext(os.path.basename(path))[0] + "." + fmt) if many else out
        with open(dest, "w", encoding="utf-8") as f:
            f.write(body + "\n")
        print(f"[duolect] wrote {dest}", file=sys.stderr)


if __name__ == "__main__":
    main()
