# Changelog

## 0.1.1
- **Fix:** reading audio files crashed with PyAV 19 (installed by default on Python 3.12+, e.g. fresh Linux installs): `open() got an unexpected keyword argument 'metadata_errors'`. Duolect now decodes audio itself.
- **Fix:** the transformers backend works with transformers 5 (`dtype` instead of `torch_dtype`).
- Releases are now built and published by GitHub Actions with PyPI Trusted Publishing, with provenance attestations.
- Tests run on Linux, Windows and macOS (Python 3.10 and 3.12), including real CPU inference on two public MUCS clips; GPU inference is tested before each release.
- Prints a one-time message while the model downloads on first run.
- Python 3.10 or newer is required. Current versions of the audio and tokenizer dependencies no longer support 3.9.

## 0.1.0
- First release: Python API (`duolect.transcribe`, `Duolect`), CLI, JSON output, faster-whisper and transformers backends, CPU/GPU auto-selection, WAV/MP3/M4A/MP4 input.
