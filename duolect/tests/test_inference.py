"""Real inference (downloads the model once, ~1.6 GB). Skipped unless DUOLECT_INFERENCE=1.

DUOLECT_DEVICE=cpu (default) or cuda; DUOLECT_BACKEND=faster-whisper (default) or transformers.
    DUOLECT_INFERENCE=1 python -m pytest -q tests/test_inference.py
"""
import json
import os
import unicodedata
from pathlib import Path

import pytest

import duolect

DATA = Path(__file__).parent / "data"
RUN = os.environ.get("DUOLECT_INFERENCE") == "1"
DEVICE = os.environ.get("DUOLECT_DEVICE", "cpu")
BACKEND = os.environ.get("DUOLECT_BACKEND", "faster-whisper")
pytestmark = pytest.mark.skipif(not RUN, reason="set DUOLECT_INFERENCE=1 to run real inference")


def words(s):
    s = unicodedata.normalize("NFC", s).lower()
    return "".join(c if c.isalnum() or c.isspace() or unicodedata.category(c).startswith("M") else " " for c in s).split()


def wer(ref, hyp):
    r, h = words(ref), words(hyp)
    d = list(range(len(h) + 1))
    for i in range(1, len(r) + 1):
        prev, d[0] = d[0], i
        for j in range(1, len(h) + 1):
            prev, d[j] = d[j], min(d[j] + 1, d[j - 1] + 1, prev + (r[i - 1] != h[j - 1]))
    return d[len(h)] / max(len(r), 1)


@pytest.fixture(scope="module")
def model():
    return duolect.Duolect(backend=BACKEND, device=DEVICE)


@pytest.mark.parametrize("name", ["mucs_test_1.wav", "mucs_test_2.wav"])
def test_transcribe(model, name):
    ref = json.loads((DATA / "refs.json").read_text(encoding="utf-8"))[name]["text"]
    t = model.transcribe(str(DATA / name))
    print(f"\n{name} [{t.device}, {t.seconds:.2f} s]: {t.text}")
    assert t.device == DEVICE
    assert t.segments and t.duration > 3
    assert wer(ref, t.text) <= 0.25, (ref, t.text)
    assert any(c.isascii() and c.isalpha() for c in t.text), "English words should come out in Latin script"


def test_cli_json(tmp_path):
    from duolect.cli import main
    out = tmp_path / "o.json"
    main([str(DATA / "mucs_test_2.wav"), "-o", str(out), "--device", DEVICE, "--backend", BACKEND])
    d = json.loads(out.read_text(encoding="utf-8"))
    assert d["text"] and d["device"] == DEVICE
