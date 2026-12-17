"""Duolect: Hinglish speech recognition."""
from __future__ import annotations

import json
import os
import sys
import time
import warnings
from dataclasses import asdict, dataclass, field
from typing import List, Optional, Union

import numpy as np

from . import _cuda

SAMPLE_RATE = 16000
CT2_MODEL = "Hamzakhan27/duolect-hinglish-turbo-ct2"
HF_MODEL = "Hamzakhan27/duolect-hinglish-turbo"
PAD_S = 0.2          # leading silence: the model was trained on clips that start right at the speech
SHORT_S = 20.0       # longer audio is cut at pauses into pieces (one decode is limited to 30 s / 224 tokens)
CHUNK_S = 15.0

AudioInput = Union[str, "os.PathLike[str]", np.ndarray]


@dataclass
class Segment:
    start: float
    end: float
    text: str


@dataclass
class Transcript:
    text: str
    segments: List[Segment]
    duration: float
    language: str = "hi"
    model: str = ""
    backend: str = ""
    device: str = ""
    seconds: float = 0.0  # processing time
    settings: dict = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    def to_json(self, path: Optional[str] = None, indent: int = 2) -> str:
        s = json.dumps(self.to_dict(), ensure_ascii=False, indent=indent)
        if path:
            with open(path, "w", encoding="utf-8") as f:
                f.write(s + "\n")
        return s

    def __str__(self) -> str:
        return self.text


def load_audio(audio: AudioInput) -> np.ndarray:
    """Any file PyAV can read (wav, mp3, m4a, mp4, flac, ogg, ...) or a 16 kHz mono float32 array."""
    if isinstance(audio, np.ndarray):
        x = audio.astype(np.float32)
        return x.mean(axis=1) if x.ndim > 1 else x
    return _decode(str(audio))


def _decode(path: str) -> np.ndarray:
    """Decode with PyAV to 16 kHz mono float32. Our own copy of faster_whisper.decode_audio, because
    faster-whisper 1.2.1 passes an argument that PyAV 19 removed (metadata_errors)."""
    import av
    try:
        container = av.open(path, mode="r", metadata_errors="ignore")
    except TypeError:
        container = av.open(path, mode="r")
    with container:
        if not container.streams.audio:
            raise ValueError(f"no audio stream in {path}")
        stream = container.streams.audio[0]
        resampler = av.audio.resampler.AudioResampler(format="s16", layout="mono", rate=SAMPLE_RATE)
        chunks = []
        try:
            for frame in container.decode(stream):
                for f in resampler.resample(frame):
                    chunks.append(f.to_ndarray().reshape(-1))
        except av.error.InvalidDataError:  # truncated file: keep what was decoded
            pass
        for f in resampler.resample(None):
            chunks.append(f.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _announce_download(name: str) -> None:
    """Tell the user once that the first run downloads the model (otherwise it looks stuck)."""
    if os.path.isdir(name):
        return
    try:
        from huggingface_hub import try_to_load_from_cache
        hit = try_to_load_from_cache(name, "config.json")
        if isinstance(hit, str):
            return
    except Exception:
        return
    print(f"[duolect] downloading model {name} (about 1.6 GB, first run only; cached after that)",
          file=sys.stderr, flush=True)


def vad_pieces(x: np.ndarray, max_s: float = CHUNK_S, threshold: float = 0.3):
    """Speech regions (Silero VAD, as in faster-whisper), joined with their neighbours into pieces of at most max_s
    seconds. Returns (start_sample, end_sample) pairs."""
    from faster_whisper.vad import VadOptions, get_speech_timestamps
    ts = get_speech_timestamps(x, VadOptions(threshold=threshold, max_speech_duration_s=max_s, speech_pad_ms=200))
    out, lim = [], int(max_s * SAMPLE_RATE)
    for t in ts:
        if out and t["end"] - out[-1][0] <= lim:
            out[-1][1] = t["end"]
        else:
            out.append([t["start"], t["end"]])
    return [(a, b) for a, b in out]


class Duolect:
    """Load once, transcribe many files.

    backend: "faster-whisper" (default, fastest) or "transformers" (needs `pip install duolect[transformers]`).
    device:  "auto" (GPU if it works, else CPU), "cuda" or "cpu".
    """

    def __init__(self, model: Optional[str] = None, backend: str = "faster-whisper", device: str = "auto",
                 compute_type: Optional[str] = None, cpu_threads: int = 0):
        if backend not in ("faster-whisper", "transformers"):
            raise ValueError("backend must be 'faster-whisper' or 'transformers'")
        self.backend = backend
        self.model_name = model or (CT2_MODEL if backend == "faster-whisper" else HF_MODEL)
        _announce_download(self.model_name)
        if backend == "faster-whisper":
            self._load_fw(device, compute_type, cpu_threads)
        else:
            self._load_tf(device)

    # ---- faster-whisper -------------------------------------------------------------------------
    def _load_fw(self, device, compute_type, cpu_threads):
        _cuda.setup()
        from faster_whisper import BatchedInferencePipeline, WhisperModel

        def build(dev):
            ct = compute_type or ("int8_float16" if dev == "cuda" else "int8")
            m = WhisperModel(self.model_name, device=dev, compute_type=ct, cpu_threads=cpu_threads)
            return m, ct

        if device == "auto":
            if _cuda.cuda_available():
                try:
                    m, ct = build("cuda")
                    list(m.transcribe(np.zeros(SAMPLE_RATE, np.float32), language="hi", beam_size=1)[0])  # CUDA libs load here
                    self.device = "cuda"
                except Exception as e:  # missing cuBLAS/cuDNN, out of memory, ...
                    warnings.warn(f"GPU not usable ({str(e).splitlines()[0]}); using CPU. "
                                  "For GPU support: pip install duolect[gpu]")
                    m, ct = build("cpu"); self.device = "cpu"
            else:
                m, ct = build("cpu"); self.device = "cpu"
        else:
            m, ct = build(device); self.device = device
        self.compute_type = ct
        self._fw = m
        self._batched = BatchedInferencePipeline(m)

    def _run_fw(self, x, beam_size, batch_size):
        opts = dict(language="hi", beam_size=beam_size, condition_on_previous_text=False, without_timestamps=True)
        dur = len(x) / SAMPLE_RATE
        if dur <= SHORT_S:
            padded = np.concatenate([np.zeros(int(PAD_S * SAMPLE_RATE), np.float32), x])
            segs, _ = self._fw.transcribe(padded, **opts)
            out = [Segment(max(0.0, s.start - PAD_S), max(0.0, min(dur, s.end - PAD_S)), s.text.strip()) for s in segs]
        else:
            segs, _ = self._batched.transcribe(x, batch_size=batch_size, chunk_length=int(CHUNK_S), vad_filter=True,
                                               vad_parameters={"threshold": 0.3}, **opts)
            out = [Segment(s.start, s.end, s.text.strip()) for s in segs]
        return out

    # ---- transformers ---------------------------------------------------------------------------
    def _load_tf(self, device):
        try:
            import torch
            from transformers import pipeline
        except ImportError as e:
            raise ImportError("The transformers backend needs: pip install duolect[transformers]") from e
        if device == "auto":
            device = "cuda" if torch.cuda.is_available() else "cpu"
        self.device = device
        self.compute_type = "float16" if device == "cuda" else "float32"
        import transformers
        major, minor = (int(p) for p in transformers.__version__.split(".")[:2])
        key = "dtype" if (major, minor) >= (4, 56) else "torch_dtype"  # renamed in 4.56, old name dropped in 5
        self._tf = pipeline("automatic-speech-recognition", model=self.model_name,
                            device="cuda:0" if device == "cuda" else "cpu",
                            **{key: torch.float16 if device == "cuda" else torch.float32})

    def _run_tf(self, x, beam_size, batch_size):
        dur = len(x) / SAMPLE_RATE
        gen = {"language": "hi", "task": "transcribe", "num_beams": beam_size}
        if dur <= SHORT_S:
            padded = np.concatenate([np.zeros(int(PAD_S * SAMPLE_RATE), np.float32), x])
            r = self._tf({"raw": padded, "sampling_rate": SAMPLE_RATE}, generate_kwargs=gen)
            return [Segment(0.0, round(dur, 3), r["text"].strip())] if r["text"].strip() else []
        pieces = vad_pieces(x)
        res = self._tf([{"raw": x[a:b], "sampling_rate": SAMPLE_RATE} for a, b in pieces],
                       batch_size=batch_size, generate_kwargs=gen)
        return [Segment(a / SAMPLE_RATE, b / SAMPLE_RATE, r["text"].strip())
                for (a, b), r in zip(pieces, res) if r["text"].strip()]

    # ---- public ---------------------------------------------------------------------------------
    def transcribe(self, audio: AudioInput, beam_size: int = 5, batch_size: int = 8) -> Transcript:
        """Transcribe a file path or a 16 kHz mono float32 numpy array."""
        x = load_audio(audio)
        t0 = time.time()
        run = self._run_fw if self.backend == "faster-whisper" else self._run_tf
        segs = run(x, beam_size, batch_size)
        for s in segs:
            s.start, s.end = round(s.start, 3), round(s.end, 3)
        return Transcript(text=" ".join(s.text for s in segs).strip(), segments=segs,
                          duration=round(len(x) / SAMPLE_RATE, 3), model=self.model_name, backend=self.backend,
                          device=self.device, seconds=round(time.time() - t0, 3),
                          settings={"beam_size": beam_size, "pad_s": PAD_S, "chunk_s": CHUNK_S,
                                    "compute_type": self.compute_type})


_default: Optional[Duolect] = None


def transcribe(audio: AudioInput, **kwargs) -> Transcript:
    """One-line use: duolect.transcribe("talk.mp3"). Loads the default model once and reuses it.

    Keyword arguments for the model (backend, device, model, compute_type) are used on the first call only.
    """
    global _default
    load_keys = {"backend", "device", "model", "compute_type", "cpu_threads"}
    load = {k: kwargs.pop(k) for k in list(kwargs) if k in load_keys}
    if _default is None:
        _default = Duolect(**load)
    return _default.transcribe(audio, **kwargs)
