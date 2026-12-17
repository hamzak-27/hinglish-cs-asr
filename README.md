# Duolect: offline Hinglish speech recognition

Many Indian speakers switch between Hindi and English inside one sentence: *"इस tutorial में हम impress window के बारे में सीखेंगे"*. Off-the-shelf Whisper struggles with this. It writes English words in Devanagari, misses words at the switch points, or translates instead of transcribing.

**Duolect** is a Whisper large-v3-turbo fine-tuned for Hinglish, plus a pip toolkit to use it offline.

- **MUCS 2021 Hindi-English blind test:** 13.81 WER (official scorer), against 16.43 for the best 2021 challenge entry.
- **Casual speech:** tied (strict scoring) with the strongest open model we tested, which is twice its size, and 1.76× faster.
- **Smaller models:** well ahead of the other open turbo-size or smaller Hinglish models we tested (9 to 11 WER points on MUCS blind, over 20 on casual speech).

```bash
pip install "duolect[gpu]"        # or: pip install duolect   (CPU)
duolect talk.mp3
```

| | |
|---|---|
| pip package | [`duolect`](https://pypi.org/project/duolect/), source in [`duolect/`](duolect/) |
| Models | [`Hamzakhan27/duolect-hinglish-turbo`](https://huggingface.co/Hamzakhan27/duolect-hinglish-turbo) (transformers), [`-ct2`](https://huggingface.co/Hamzakhan27/duolect-hinglish-turbo-ct2) (faster-whisper) |
| Technical report | [`docs/REPORT.md`](docs/REPORT.md): every result, the negative results, caveats, and how to check the numbers |

## Research code in this repo

- `src/mucs.py`: loader for MUCS 2021 (OpenSLR 104).
- `src/metrics.py`, `src/official.py`, `src/compare.py`: our scoring, the official MUCS scorer, and paired bootstrap comparisons between models.
- `src/run_asr.py`, `src/evaluate.py`: decode with faster-whisper and score.
- `src/train_lora.py`, `src/realign.py`, `src/casual_data.py`: LoRA training, re-cutting MUCS clips at word pauses, and preparing IndicVoices data.
- `results/<split>/*.jsonl`: model outputs behind the published numbers, for MUCS blind, MUCS test and IndicVoices.
- `notebooks/train_lora_gpu.ipynb`: training pipeline for Colab or Kaggle.

## License

- **Code:** MIT.
- **Model weights:** CC BY-SA 4.0.
- **MUCS 2021 data:** CC BY-SA 4.0 (OpenSLR 104).
- **IndicVoices:** CC BY 4.0 (AI4Bharat).
