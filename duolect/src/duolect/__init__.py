"""Duolect: offline Hinglish (Hindi-English code-switched) speech recognition.

    import duolect
    t = duolect.transcribe("talk.mp3")
    print(t.text)
    for s in t.segments: print(s.start, s.end, s.text)
"""
from .model import CT2_MODEL, HF_MODEL, Duolect, Segment, Transcript, load_audio, transcribe

__version__ = "0.1.1"
__all__ = ["Duolect", "Segment", "Transcript", "transcribe", "load_audio", "CT2_MODEL", "HF_MODEL", "__version__"]
