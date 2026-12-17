# Duolect

**An offline Hinglish speech recognition toolkit for developers.** Hinglish is speech that switches between Hindi and English in the same sentence.

You can build Duolect into subtitle generators, video editors, transcription pipelines, education tools and voice apps.

```
$ duolect meeting.m4a
यार अभी कोई meeting है क्या मैं थोड़ा late हो जाऊँगा
```

Hindi comes out in Devanagari and English in Latin letters, in one transcript, without translation. Under the hood it runs the [Duolect model](https://huggingface.co/Hamzakhan27/duolect-hinglish-turbo-ct2), a fine-tuned Whisper large-v3-turbo:
- **MUCS 2021 Hindi-English blind test:** 13.81 WER, against 16.43 for the best challenge entry.
- **Casual speech:** tied (strict scoring) with the strongest open model we tested, which is twice its size, and 1.76× faster.

The full results and their caveats are in the [technical report](https://github.com/hamzak-27/hinglish-cs-asr/blob/main/docs/REPORT.md).

Everything runs on your machine. No API key, and no audio leaves your computer.

## Install

```bash
pip install duolect            # CPU, or GPU if CUDA 12 + cuDNN 9 are already installed
pip install "duolect[gpu]"     # NVIDIA GPU: also installs the CUDA 12 libraries from pip
```

- **Python:** 3.10 or newer.
- **Tested:** on Linux, Windows and macOS (CPU) on every change, and on an NVIDIA GPU before each release.
- **First run:** the model (about 1.6 GB) downloads from Hugging Face once and is cached after that.
- **Audio formats:** WAV, MP3, M4A, MP4 and other common formats are read directly. FFmpeg is not needed.
- **Speed (about 5 s clips):**
  - GPU: about 0.4 s of processing per second of audio, on a consumer laptop GPU.
  - CPU: roughly real time; needs about 1 GB of RAM.

## Python

```python
import duolect

t = duolect.transcribe("talk.mp3")
print(t.text)
for s in t.segments:
    print(f"{s.start:6.1f} - {s.end:6.1f}  {s.text}")

t.to_json("talk.json")
```

To transcribe many files, load the model once:

```python
from duolect import Duolect

model = Duolect(device="auto")                  # "auto" | "cuda" | "cpu"
for path in ["a.wav", "b.m4a"]:
    print(model.transcribe(path).text)
```

You can also pass a 16 kHz mono `float32` numpy array instead of a file path.

### Backends

| Backend | Install | Model | When to use |
|---|---|---|---|
| `faster-whisper` (default) | included | `Hamzakhan27/duolect-hinglish-turbo-ct2` | Fastest, low memory |
| `transformers` | `pip install "duolect[transformers]"` | `Hamzakhan27/duolect-hinglish-turbo` | Existing PyTorch stack, fine-tuning |

```python
model = Duolect(backend="transformers", device="cuda")
```

## Command line

```bash
duolect talk.mp3                    # print the transcript
duolect talk.mp3 -o talk.json       # JSON with timed segments
duolect *.m4a -o transcripts/       # one JSON per file
duolect talk.mp3 --device cpu
```

## JSON output (example)

```json
{
  "text": "इस tutorial में हम impress window के बारे में सीखेंगे",
  "segments": [{"start": 0.0, "end": 4.2, "text": "इस tutorial में हम impress window के बारे में सीखेंगे"}],
  "duration": 4.4,
  "language": "hi",
  "model": "Hamzakhan27/duolect-hinglish-turbo-ct2",
  "backend": "faster-whisper",
  "device": "cuda",
  "seconds": 0.41,
  "settings": {"beam_size": 5, "pad_s": 0.2, "chunk_s": 15.0, "compute_type": "int8_float16"}
}
```

## Settings built in

These are the settings the published results were measured with:
- **Leading silence:** 0.2 s is added before short audio, so the first word isn't dropped.
- **Long audio:** anything over 20 s is cut at pauses into pieces of 15 s or less. One Whisper decode is limited to 30 s and 224 tokens, so long audio would otherwise lose text.
- **Decoding:** language fixed to Hindi, beam size 5.

## Limitations

- **No punctuation or capitals.**
- **Script:** a small share of English words still come out in Devanagari.
- **Segments** are pause-based, not subtitle-sized. Subtitle output (`.srt` / `.vtt`) is coming in v0.2.
- **Not yet tested:** phone-quality audio, heavy noise, overlapping speakers, English-only speech.
- **No streaming.**

## License

- **Code:** MIT.
- **Model weights:** CC BY-SA 4.0, because they were trained on MUCS 2021 data. See the [model card](https://huggingface.co/Hamzakhan27/duolect-hinglish-turbo-ct2).
