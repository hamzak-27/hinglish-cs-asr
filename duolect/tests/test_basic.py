"""Fast tests (no model download): python -m pytest duolect/tests"""
import json

import numpy as np

import duolect
from duolect.model import Segment, Transcript, load_audio


def test_version():
    assert duolect.__version__.count(".") == 2


def test_load_audio_array():
    x = load_audio(np.zeros((16000, 2), np.float64))
    assert x.dtype == np.float32 and x.shape == (16000,)


def test_transcript_json(tmp_path):
    t = Transcript(text="इस tutorial में", segments=[Segment(0.0, 1.5, "इस tutorial में")], duration=1.6)
    p = tmp_path / "t.json"
    t.to_json(str(p))
    d = json.loads(p.read_text(encoding="utf-8"))
    assert d["text"] == "इस tutorial में" and d["segments"][0]["end"] == 1.5
    assert str(t) == "इस tutorial में"


def test_cli_help(capsys):
    from duolect.cli import main
    try:
        main(["--version"])
    except SystemExit:
        pass
    assert "duolect" in capsys.readouterr().out
