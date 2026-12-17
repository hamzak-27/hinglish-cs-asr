---
license: cc-by-sa-4.0
language:
- hi
- en
base_model: openai/whisper-large-v3-turbo
pipeline_tag: automatic-speech-recognition
library_name: transformers
tags:
- whisper
- hinglish
- code-switching
- hindi
- speech-recognition
- faster-whisper
- ctranslate2
---

# Duolect: Hinglish speech recognition (Whisper turbo)

**Duolect** is a fine-tuned [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo) for **Hindi-English code-switched speech** (Hinglish), the way many Indian speakers actually talk:

> *"यार अभी कोई meeting है क्या, मैं थोड़ा late हो जाऊँगा"*

Hindi words come out in Devanagari and English words mostly in Latin letters, in one transcript, without translating anything.

- **MUCS 2021 Hindi-English blind test:** 13.81 WER, lower than every 2021 challenge entry (best: 16.43).
- **On casual speech, tied (strict scoring) with the strongest open model we tested, which is twice its size, and 1.76× faster.**
- **Well ahead of the other turbo-size or smaller open Hinglish models we tested** (DKube, Srota): 9 to 11 WER points on MUCS blind, over 20 on casual speech, 7 on HiACC (DKube). Srota is better on the MUCS test split.

Two formats:

| Repo | Format | Use with |
|---|---|---|
| [`Hamzakhan27/duolect-hinglish-turbo`](https://huggingface.co/Hamzakhan27/duolect-hinglish-turbo) | Hugging Face transformers (fp16 safetensors) | `transformers`, further fine-tuning |
| [`Hamzakhan27/duolect-hinglish-turbo-ct2`](https://huggingface.co/Hamzakhan27/duolect-hinglish-turbo-ct2) | CTranslate2 float16 | [`faster-whisper`](https://github.com/SYSTRAN/faster-whisper), fastest |

## Usage

### faster-whisper (recommended)

```python
import numpy as np
from faster_whisper import WhisperModel, BatchedInferencePipeline, decode_audio

model = WhisperModel("Hamzakhan27/duolect-hinglish-turbo-ct2",
                     device="cuda", compute_type="int8_float16")  # CPU: device="cpu", compute_type="int8"

audio = decode_audio("clip.wav", sampling_rate=16000)
audio = np.concatenate([np.zeros(3200, audio.dtype), audio])  # 0.2 s of leading silence helps (see below)

# Short clips (up to about 20 s)
segments, _ = model.transcribe(audio, language="hi", beam_size=5,
                               condition_on_previous_text=False)
print(" ".join(s.text.strip() for s in segments))

# Longer audio: cut at pauses into pieces of 15 s or less
batched = BatchedInferencePipeline(model)
segments, _ = batched.transcribe(audio, language="hi", beam_size=5, batch_size=8,
                                 chunk_length=15, vad_filter=True,
                                 vad_parameters={"threshold": 0.3},
                                 condition_on_previous_text=False)
for s in segments:
    print(f"[{s.start:6.1f} - {s.end:6.1f}] {s.text.strip()}")
```

### transformers

```python
from transformers import pipeline

asr = pipeline("automatic-speech-recognition", model="Hamzakhan27/duolect-hinglish-turbo",
               torch_dtype="float16", device="cuda:0")
print(asr("clip.wav", generate_kwargs={"language": "hi", "task": "transcribe"})["text"])
```

Always set `language="hi"`. With automatic language detection, English-heavy sentences may be translated or written fully in Latin letters.

## Results

### Metrics

- **WER:** word error rate, lower is better.
- **T-WER:** the official MUCS transliterated WER, which forgives an English word written in Devanagari.
- **Script-ignored WER:** both sides are converted to Latin letters before scoring, so *टेक्नोलॉजी* and *technology* count as the same word. It measures what was heard rather than which script was chosen.

All comparisons below use the same clips for every model, decoded with faster-whisper at beam 5. The exception is Srota, which has no CTranslate2 version and was run in transformers. Each "95% range" is a paired bootstrap 95% confidence interval for the gap between this model and the other one, resampled by speaker or by recording.

### MUCS 2021 Hindi-English blind test (official scorer)

The [MUCS 2021](https://www.openslr.org/104/) code-switching challenge, Subtask 2. Its blind test set is mostly Spoken Tutorial lectures.

| Model | WER | T-WER |
|---|---|---|
| **Duolect** (all 4,026 clips) | **13.81** | **13.14** |
| Best challenge entry, 2021 (JHU-CLSP / GoVivace) | 16.43 | 15.51 |
| Challenge baseline | 25.53 | 23.80 |

The same 1,000 blind clips (every 4th clip) for all models:

| Model | Size | WER | T-WER |
|---|---|---|---|
| **Duolect** | 809M | **13.85** | **13.27** |
| [Trelis/whisper-hinglish-preview](https://huggingface.co/Trelis/whisper-hinglish-preview) | 1.55B (large-v3) | 14.04 | 13.90 |
| [DKube-asr-hinglish-v1-0.8B](https://huggingface.co/dkubeio/DKube-asr-hinglish-v1-0.8B) | 809M | 22.63 | 20.99 |
| [Srota (Qwen3-ASR 0.6B Hinglish)](https://huggingface.co/moorlee/qwen3-asr-0.6b-hinglish) | 0.6B | 24.91 | 23.48 |
| Whisper large-v3-turbo, not fine-tuned | 809M | 31.96 | 26.48 |

The lead over Trelis is small but holds statistically: 0.86 WER, 95% range 0.06 to 1.70.

### Casual conversational speech (IndicVoices Hindi test, 450 clips, 256 speakers)

Unscripted speech from [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices). None of these speakers appear in the training data.

| Model | WER | Script-ignored WER |
|---|---|---|
| **Duolect** | **19.6** | 18.7 |
| Trelis (large-v3) | 19.8 | **17.3** |
| Srota | 44.8 | 41.2 |
| DKube | 49.5 | 45.3 |
| Whisper large-v3-turbo, not fine-tuned | 46.9 | 40.7 |

- **WER:** this model and Trelis are statistically tied (gap 0.2, 95% range −0.8 to 1.2).
- **Script-ignored WER:** Trelis is 1.4 points better (95% range 0.5 to 2.4).

### HiACC (accented Hindi-English, 800 clips)

[HiACC](https://zenodo.org/records/15551669) is read and spontaneous speech from 44 speakers.

| Model | WER | Script-ignored WER |
|---|---|---|
| Trelis (large-v3) | **12.0** | **10.8** |
| **Duolect** | 17.6 | 15.8 |
| DKube | 24.4 | 22.4 |
| Whisper large-v3-turbo, not fine-tuned | 32.1 | 28.4 |

Trelis is clearly better here. Srota is not in this table because it was trained on HiACC. On Srota's own held-out HiACC clips it scores 13.1 vs 16.1 for this model.

### Speed

The same 100 blind clips (566 s of audio), one clip at a time, on a consumer laptop GPU:

| Model | Seconds per clip | Real-time factor |
|---|---|---|
| **Duolect** (int8_float16) | **2.12** | **0.375** |
| DKube / Whisper turbo (int8_float16) | 2.13 to 2.15 | 0.38 |
| Trelis (large-v3, int8_float16) | 3.74 | 0.660 |
| Srota (transformers fp16) | 4.25 | 0.750 |

- **Data-centre GPU** (A40, fp16): real-time factor about 0.035.
- **CPU** (int8): about 1 GB of RAM, and transcribes roughly in real time. A 64 s file took 52 s.

## Training

- **Base:** `openai/whisper-large-v3-turbo`.
- **Stage 1:** a LoRA (rank 32, encoder and decoder) trained on [MUCS 2021](https://www.openslr.org/104/) Hindi-English train, then merged into the weights:
  - First 1 epoch on the original clips, then 1 epoch on 82 h of re-cut clips.
  - The original MUCS clip times follow the video rather than the speech. So the training audio was re-cut at pauses between words, using word timings from a first-pass model, and English words in the labels were written in Latin.
- **Stage 2:** a second LoRA (rank 32, alpha 32, encoder and decoder) for 1 epoch, merged into the weights:
  - Data: about 180 h of spontaneous Hindi from [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) (1,622 speakers; English words already written in Latin by the IndicVoices annotators), plus about 40 h of MUCS.
  - Settings: 4,869 steps, learning rate 3e-4, batch size 16, SpecAugment.
- **Full fine-tuning was also tried.** It was slightly worse on MUCS blind (14.26) and HiACC, because it forgot more of the base model.
- **Code:** [github.com/hamzak-27/hinglish-cs-asr](https://github.com/hamzak-27/hinglish-cs-asr).
- **Full technical report** (every result, negative results, caveats, how to check the numbers): [docs/REPORT.md](https://github.com/hamzak-27/hinglish-cs-asr/blob/main/docs/REPORT.md).

## Limitations

- **No punctuation or capitals.** The output is lowercase words with no punctuation, like the training transcripts.
- **Long audio must be cut up.** One decode is limited to a 30 s window and 224 tokens in faster-whisper. For anything over about 20 s, use the 15 s chunked mode above.
- **Start each clip with 0.2 s of silence.** Training clips started right at the speech, so speech at the very start of a file is sometimes cut. On MUCS blind the padding lowers WER by about 1.4 (14.64 to 13.20) and cuts the number of clips losing their first word from 975 to 275.
- **English words are not always in Latin.** A small share (roughly 3 to 4%) still comes out in Devanagari. Use a transliteration step if your application needs strict script rules.
- **Weaker on some domains.** Trelis is more accurate on accented read speech (HiACC) and long podcast-style recordings. On the MUCS *test* split, Srota scores better (34.3 vs 38.8 WER). Part of our gap there comes from clip times in that split that don't match the speech.
- **Not yet tested** on English-only speech, phone-quality audio, heavy noise, or overlapping speakers.
- **Streaming is not supported.** Like other Whisper models, it can occasionally repeat or invent words, especially on clips cut mid-sentence.

## License and attribution

The weights are released under **CC BY-SA 4.0** because they were trained on MUCS 2021 data (CC BY-SA 4.0).

- **Base model:** [Whisper large-v3-turbo](https://huggingface.co/openai/whisper-large-v3-turbo), OpenAI, MIT.
- **MUCS 2021 Hindi-English:** Microsoft, IIT Madras and partners. [OpenSLR 104](https://www.openslr.org/104/), CC BY-SA 4.0.
- **IndicVoices:** AI4Bharat. [ai4bharat/IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices), CC BY 4.0.

Evaluation-only sets (not used for training): HiACC and CoSHE.

```bibtex
@inproceedings{diwan21_interspeech,
  title     = {MUCS 2021: Multilingual and Code-Switching ASR Challenges for Low Resource Indian Languages},
  author    = {Diwan, Anuj and others},
  booktitle = {Interspeech},
  year      = {2021}
}
@inproceedings{javed2024indicvoices,
  title     = {IndicVoices: Towards building an Inclusive Multilingual Speech Dataset for Indian Languages},
  author    = {Javed, Tahir and others},
  booktitle = {Findings of ACL},
  year      = {2024}
}
@article{radford2023whisper,
  title   = {Robust Speech Recognition via Large-Scale Weak Supervision},
  author  = {Radford, Alec and others},
  journal = {ICML},
  year    = {2023}
}
```
