# Duolect: Hindi-English code-switched speech recognition with Whisper turbo

**Technical report, December 2026.** This report covers what was built, how it was trained and evaluated, every result behind the public claims, what did not work, and how to check the numbers yourself.

- **Model:** `Hamzakhan27/duolect-hinglish-turbo` (transformers) and `Hamzakhan27/duolect-hinglish-turbo-ct2` (faster-whisper)
- **Code:** [github.com/hamzak-27/hinglish-cs-asr](https://github.com/hamzak-27/hinglish-cs-asr)

---

## 1. Summary

Duolect is Whisper large-v3-turbo (809M parameters), fine-tuned with LoRA for Hinglish: speech that switches between Hindi and English inside a sentence. It writes Hindi in Devanagari and English in Latin letters, in one transcript.

| Claim | Evidence (section) |
|---|---|
| MUCS 2021 Hindi-English blind test: **13.81 WER / 13.14 T-WER**, lower than every 2021 challenge entry (best: 16.43 / 15.51) | §4, §5.2, official scorer |
| Ahead of the strongest open model, Trelis (large-v3, 1.55B), on MUCS blind: 0.9 WER, 95% CI 0.0 to 1.7 | §5.1 |
| Tied with Trelis on casual speech under strict scoring; Trelis is 1.4 better when script is ignored | §5.2 |
| 1.76× faster than Trelis on the same GPU, with the same settings | §6 |
| Ahead of the other open Hinglish models of turbo size or smaller that we tested (DKube, Srota) on MUCS blind (9 to 11 WER points), casual speech (over 20), HiACC (7, DKube) and CoSHE (earlier stage-7 model); Srota is better on the MUCS test split | §5 |

**Not claimed:** "best Hinglish model overall". Trelis is clearly more accurate on accented read speech (HiACC) and on podcasts (CoSHE). Srota scores better on the MUCS *test* split.

---

## 2. Task and data

### 2.1 Benchmark: MUCS 2021 Subtask 2, Hindi-English

- **Source:** [OpenSLR 104](https://www.openslr.org/104/), CC BY-SA 4.0. Mostly Spoken Tutorial lectures (software tutorials narrated in Hinglish).
- **Size:** 89.9 h train, 5.2 h test, 6.2 h blind.
- **Headline set: blind.** Test shares 33.9% of its sentences with train; blind shares 2.1%. Blind references were hand-edited by the organisers so that English words are in Latin script.
- **Scoring:** the official scorer (`compute_wer.py`, `hin2engwords.txt`) ships in the blind tarball. `src/official.py` wraps it unchanged. For the hypothesis side it lowercases, removes sentence punctuation and keeps symbols, as the reference convention requires. Scoring the references against themselves gives 0.16 WER on blind.
- **2021 leaderboard (blind, WER / T-WER):**
  - JHU-CLSP/GoVivace: 16.43 / 15.51
  - CSTR: 20.41 / 15.64
  - Sayint: 20.85 / 18.78
  - official baseline: 25.53 / 23.80
- **Known property:** per the JHU system paper (Wiesner et al., Interspeech 2021), Hindi MUCS has very few speakers, and the blind speakers also appear in train. Blind is therefore a same-speaker, same-domain test. That is why we also test on unseen speakers and other domains (§2.3).

### 2.2 Training data

| Data | Hours used | Licence | Notes |
|---|---|---|---|
| MUCS 2021 Hindi-English train | ~82 h after cleaning (stage 1); ~40 h sample (stage 2) | CC BY-SA 4.0 | Clip boundaries re-cut (§3.2) |
| [IndicVoices](https://huggingface.co/datasets/ai4bharat/IndicVoices) Hindi, spontaneous (AI4Bharat) | ~180 h (stage 2) | CC BY 4.0 | Conversation and extempore speech, 1,622 speakers; English words in Latin as written by IndicVoices' own annotators. Read via an ungated copy (`dianavdavidson/indic-voices-hinglish-nospeakeroverlap-spon3.3-acronyms-fixed2`) that keeps train and test speakers apart. |

### 2.3 Test sets

| Set | What it is | Clips used | Why |
|---|---|---|---|
| MUCS blind | Lectures, same speakers as train | 4,026 (all); 1,000 for model comparisons | The benchmark |
| MUCS test | Lectures | 3,132 | Reported, but clip times often don't match the speech (§8) |
| IndicVoices Hindi test ("casual") | Spontaneous speech, **no speaker shared with training** | 450 clips, 256 speakers (every k-th clip) | Everyday speech |
| [HiACC](https://zenodo.org/records/15551669) | Accented Hindi-English, read and spontaneous; adults only | 800 clips, 24 speakers | A domain the model was not trained on. Licence conflict (CC BY on Zenodo, CC BY-NC in the paper), so test only and transcripts not published. |
| CoSHE | Podcast-style long clips | 200 (91 where every model has 15 s-piece output) | Long, dense speech. CC BY-NC, test only, transcripts not published. |

**Overlap check:** 8-grams shared between training text and the casual and HiACC test sets: 0.000. No MUCS blind or test recording appears in the training manifest.

---

## 3. Model and training

### 3.1 Architecture

- **Base model:** `openai/whisper-large-v3-turbo`, a 32-layer encoder with a 4-layer decoder and 809M parameters.
- **Fine-tuning:** LoRA rank 32 on attention and MLP projections of both encoder and decoder (Hugging Face PEFT). Each stage's LoRA was merged into the weights, so the released model is a plain Whisper checkpoint with no adapter needed.
- **Language tag:** `<|hi|>`, task transcribe.

### 3.2 Training stages

| Stage | Data | Settings | Compute |
|---|---|---|---|
| **1a (`cf_e1`)** | MUCS train; 4.5% of clips dropped where a first-pass model's output was ≥90% word errors and ≥70% character errors against the label; neighbouring clips joined up to 28 s | LoRA r32, lr 5e-4, 1 epoch | ~1.7 h A40 |
| **1b (`ra_e1`)** | MUCS train **re-cut**: word times from stage 1a, aligned to the transcript, cuts placed only in pauses between words; clips with >50% WER dropped (81.9 of 89.6 h kept); English words in labels mapped to Latin | Continues 1a's LoRA, lr 2e-4, 1 epoch | Kaggle GPU (free tier) |
| **2 (`turbo_r32a32_big`)** | ~180 h IndicVoices spontaneous + ~40 h re-cut MUCS, on top of stage 1 merged | New LoRA r32, alpha 32, lr 3e-4, batch 16, 4,869 steps, SpecAugment, warmup 100 | 5.3 h A40 |

**Why the re-cut mattered.** The MUCS paper notes that train clip times follow the video, not the speech, so many clips start or end mid-word. Models trained on them learned to stop early: in one example the model output "इस tutorial में हमने सीखा" and then stopped, losing 21 words. Re-cutting cut blind WER by 5.5 points (§4).

### 3.3 Decoding

- **Runtime:** faster-whisper 1.2.1 / CTranslate2 4.9.0, beam 5, `condition_on_previous_text=False`, language forced to `hi`.
- **Padding:** 0.2 s of silence added before every clip. Training clips start right at the speech, so without padding the model sometimes drops the first word. The pad length was chosen on the MUCS **test** split only (two-stage check on separate recordings), then applied to blind once.
- **Long audio** (over about 20 s) is cut at VAD pauses into pieces of 15 s or less. CTranslate2 stops each decode at 224 tokens, which silently cut off the end of about 35% of 30 s CoSHE clips for both our model and Trelis.

---

## 4. Development history (MUCS blind, official scorer, all 4,026 clips)

Every step below is a single model, one decoding pass, scored with the official scorer.

| # | System | WER | T-WER | Change |
|---|---|---|---|---|
| 0 | Whisper large-v3-turbo, no fine-tuning (lang hi) | 31.45 | 25.81 | — |
| 1 | LoRA, 1 epoch on raw MUCS clips (`e1`, 0.91 epoch) | 21.32 | 19.29 | −10.1 |
| 2 | + drop noisy clips, join clips up to 28 s (`cf_e1`) | 20.12 | 18.01 | −1.2 |
| 3 | + second epoch (`cf_e2`) | 20.48 | 18.27 | no gain (CI crosses 0) |
| 4 | large-v3 with the same recipe | 20.81 | 18.65 | no gain on blind (better on test by 1.5) |
| 5 | **Re-cut training clips (`ra_e1`)** | **14.64** | **13.97** | −5.5 vs step 2 (CI −7.8 to −3.6) |
| 6 | + 0.2 s leading silence | **13.20** | **12.55** | −1.45 (CI −1.75 to −1.14) |
| 7 | + 60 h casual speech + 60 h MUCS (`mix_e1`) | 13.29 | 12.68 | tie with 6 (+0.02, CI −0.25 to +0.28) |
| 8 | **Release: + 180 h casual + 40 h MUCS (`turbo_r32a32_big`)** | **13.81** | **13.14** | +0.5 on blind, −1.5 on casual vs 7 |
| 9 | Same data, full fine-tuning instead of LoRA | 14.26 | 13.54 | worse on blind and HiACC |

**Why ship #8 and not #6 or #7?**
- **#6** is the best on MUCS, but it does not transfer: on casual IndicVoices speech it is no better than plain Whisper (script-ignored 42.9 vs 41.0).
- **#8 vs #7:** #8 is 1.5 points better on casual speech (CI 0.8 to 2.1, by speaker) and gives up 0.5 on blind and 0.4 on HiACC (CI crosses 0). We chose the general-purpose model.

### 4.1 What did not work (negative results)

| Idea | Result |
|---|---|
| Decoding fix for early stopping (CrisperWhisper-style: forbid end-of-text once when its probability is low) | Blind 20.12 → 20.51: the decoder invents words to finish sentences cut by the clip edge |
| VAD splitting of short clips to fix deletions | No change in tail deletions: the cause was the training clips, not length |
| Decoding joined 28 s windows, then assigning words back to clips | Blind 20.12 → 21.73: words at clip edges count as errors under the blind references |
| Word-level voting of 4 models (ROVER) + Devanagari→Latin spelling map | 19.13 → 17.70: helped before the re-cut, but **hurts** after it (16.33 with the re-cut model), so dropped |
| Larger model (large-v3, same recipe) | Better on MUCS test (−1.5), not on blind (+0.6), and 4.7× slower |
| Full fine-tuning (lr 1e-5) instead of LoRA | Best casual (17.4) but worse on blind (+0.45) and HiACC (+1.3): it forgets more, as reported in arXiv 2603.06310 |
| 3× more casual data (60 → 180 h) | Only ~1.5–2 points better on casual speech, nothing on HiACC |

---

## 5. Comparison with other open models

### 5.1 Models and settings

| Model | Size | Licence | How we ran it |
|---|---|---|---|
| **Duolect** (this work) | 809M | CC BY-SA 4.0 | faster-whisper int8_float16, beam 5, lang `hi`, 0.2 s pad |
| [Trelis/whisper-hinglish-preview](https://huggingface.co/Trelis/whisper-hinglish-preview) | 1.55B (large-v3) | Apache-2.0 | faster-whisper int8_float16, beam 5, with its `<|mixedcode|>` token |
| [dkubeio/DKube-asr-hinglish-v1-0.8B](https://huggingface.co/dkubeio/DKube-asr-hinglish-v1-0.8B) | 809M (turbo) | MIT | faster-whisper int8_float16, beam 5, lang `en`. Byte-identical weights to `Deepro713/whisper-large-v3-turbo-hinglish` (same safetensors hash). |
| [moorlee/qwen3-asr-0.6b-hinglish](https://huggingface.co/moorlee/qwen3-asr-0.6b-hinglish) ("Srota") | Qwen3-ASR 0.6B | Apache-2.0 | `qwen-asr` 0.0.6, transformers fp16, automatic language |
| Whisper large-v3-turbo / large-v3 | 809M / 1.55B | MIT | faster-whisper int8_float16, beam 5, lang `hi` |

- **Same clips:** every model in a table is scored on exactly the same clips.
- **Subsets:** where we used a subset, it is every k-th clip (deterministic).
- **Confidence intervals:** paired bootstrap, 4,000 resamples, over speakers (casual, HiACC) or recordings (MUCS), so that clips from one speaker are not treated as independent.

### 5.2 MUCS blind, 1,000 clips (official scorer)

| Model | WER | T-WER |
|---|---|---|
| **Duolect** | **13.85** | **13.27** |
| Trelis | 14.04 | 13.90 |
| DKube | 22.63 | 20.99 |
| Srota | 24.91 | 23.48 |
| Whisper large-v3-turbo | 31.96 | 26.48 |
| Whisper large-v3 (953 of the 1,000 clips) | 30.41 | — |

On our normalisation, grouped by the 35 recordings:
- **Duolect minus Trelis:** −0.9 strict (CI −1.7 to −0.0) and −1.7 script-ignored (CI −2.4 to −0.9).
- **Insertions:** Srota inserts 6.5 words per 100 against 3.1 for ours, mostly repeated loops and invented continuations of cut-off sentences.

### 5.3 Casual speech: IndicVoices Hindi test, 450 clips, 256 unseen speakers

| Model | Strict | Script-ignored | Sound-only | Insertions |
|---|---|---|---|---|
| **Duolect** | **19.6** | 18.7 | 14.1 | 2.3 |
| Trelis | 19.8 | **17.3** | **13.4** | **1.1** |
| Srota | 44.8 | 41.2 | 35.0 | 6.4 |
| DKube | 49.5 | 45.3 | 35.2 | 2.2 |
| Whisper large-v3-turbo | 46.9 | 40.7 | 30.7 | 1.9 |

Duolect minus Trelis:

| Scoring | Gap | 95% CI | Reading |
|---|---|---|---|
| Strict | −0.2 | −1.2 to +0.8 | tie |
| Script-ignored | +1.4 | +0.5 to +2.4 | Trelis better |
| Sound-only | +0.6 | −0.2 to +1.4 | tie |

Duolect minus every other model: −20 to −27 points.

### 5.4 HiACC, 800 clips, 24 speakers

| Model | Strict | Script-ignored | Sound-only |
|---|---|---|---|
| Trelis | **12.0** | **10.8** | **6.9** |
| Duolect | 17.6 | 15.8 | 10.2 |
| DKube | 24.4 | 22.4 | 15.5 |
| Whisper large-v3-turbo | 32.1 | 28.4 | 20.2 |

- **Against Trelis:** Duolect is 5.0 points behind when script is ignored (CI 3.9 to 6.3).
- **Against DKube:** Duolect is 6.6 points ahead (CI 4.5 to 9.0).
- **Srota is left out of this table** because it was trained on the HiACC train split. On Srota's own held-out HiACC clips (664, from its published predictions), Srota scores 13.1 and Duolect 16.1.

### 5.5 CoSHE (podcasts), long clips cut into pieces of 15 s or less

91 clips where every model has 15 s-piece output. The Duolect row here is the earlier stage-7 model (`mix_e1`); the release model has not been run on this set. On HiACC the two scored within 0.4 points of each other.

| Model | Strict | Script-ignored |
|---|---|---|
| Trelis | **15.6** | **14.3** |
| Duolect (stage 7) | 20.1 | 17.7 |
| DKube | 39.9 | 37.0 |
| Srota | 45.4 | 42.3 |

- **Against Trelis:** Duolect (stage 7) is 3.4 points behind when script is ignored (CI 1.9 to 5.0).
- **Against Srota:** Duolect is 24.7 points ahead (CI 20.0 to 29.8).

### 5.6 MUCS test (per clip)

| Model | WER (our normalisation) |
|---|---|
| Srota (its published predictions, 3,132 clips) | **34.3** |
| Duolect | 38.8 |

- **Gap:** Duolect minus Srota is +4.4 (CI 2.2 to 6.2).
- **Release model, official scorer:** test WER 39.91.
- **Why this number is so high:** the test clip times often don't match the speech (§8).

---

## 6. Speed and footprint

The same 100 blind clips (566 s of audio), one clip at a time, beam 5, on a consumer laptop GPU:

| Model | Runtime | Seconds per clip | Real-time factor |
|---|---|---|---|
| **Duolect** | faster-whisper int8_float16 | **2.12** | **0.375** |
| Whisper large-v3-turbo | same | 2.15 | 0.380 |
| DKube | same | 2.13 | 0.377 |
| Trelis (large-v3) | same | 3.74 | 0.660 |
| Srota | transformers fp16 (no CTranslate2 version) | 4.25 | 0.750 |

- **Fine-tuning costs no speed:** Duolect runs at the same speed as base turbo.
- **Data-centre GPU** (A40, fp16): real-time factor ~0.035; the whole 6.2 h blind set in ~14 min.
- **CPU** (8 threads, int8): 1.0 GB RAM, 7.7 s to load; a 64 s file in 52 s (RTF 0.82). This was measured while another GPU job was running, so it is pessimistic.
- **Size:** 1.6 GB (fp16 CTranslate2 / safetensors).

---

## 7. Scoring definitions

- **WER / T-WER (official):** the MUCS 2021 scorer, unchanged (`src/official.py`). T-WER also maps Devanagari spellings of English words to Latin using the organisers' list.
- **Strict:** our normalisation (`src/metrics.py`): Unicode NFC, lowercase, punctuation removed, glued Devanagari and Latin runs split apart. The script must match.
- **Script-ignored:** before scoring, every word on both sides that has a known Latin spelling is replaced by it, so *टेक्नोलॉजी* and *technology* count as the same word. The map comes from training data only:
  - `results/train/score_d2l.json`: 605 pairs learned from MUCS train;
  - `results/train/iv_pairs.json`: pairs written by the IndicVoices annotators.
  
  Because the map is built from *our* training data, it may favour our spelling slightly. The sound-only column is the check on that.
- **Sound-only:** a rough consonant key computed the same way for both scripts. Diagnostic only.
- **Bootstrap:** `src/compare.py`, paired, seed 0, 4,000 resamples of speakers or recordings.

---

## 8. Caveats and threats to validity

Please read these before citing the numbers.

1. **Blind was scored many times during development.** It was used to compare about 15 variants (§4). The decoding choice (0.2 s pad) was made on the test split only, but the choice of *training recipe* was informed by blind scores, so 13.81 carries some selection bias. Trelis and the other models were never tuned on anything of ours. The 95% CI on blind for the stage-6 model was 11.9 to 14.7.
2. **Blind is a same-speaker, same-domain test** (§2.1). The casual and HiACC sets are the fairer tests of generalisation, and there Trelis is equal or better.
3. **Whisper's pretraining data is unknown,** so overlap with Spoken Tutorial videos cannot be ruled out. The same applies to Trelis.
4. **The casual test comes from the same source** (IndicVoices) **and the same annotation style as our training data,** although no speaker is shared. Trelis's training data is not public, so we can't say whether it saw IndicVoices.
5. **The MUCS test split's clip times often don't match the audio,** so references are cut short or include words outside the clip. Models trained on re-cut clips write what is actually in the clip and get penalised. Scored per whole recording (a diagnostic, not a leaderboard number), the re-cut model (stage 5) improves test WER from 25.6 (stage 2) to 18.6.
6. **Decoding settings for other models were chosen by us.** Each used the language setting or special token it was released with, but a different setting might score better.
7. **Srota ran on a different runtime** (transformers) and with automatic language detection, so its speed is not like-for-like.
8. **Subsets:** comparisons use every k-th clip (1,000 of 4,026 blind; 450 of the casual test; 800 of HiACC; 200 of CoSHE). Large-v3 has 953 of the 1,000 blind clips.
9. **HiACC and CoSHE transcripts are not published** because of their licences; only scores are. To check them, get the sets from their owners and re-run.
10. **Not tested:** English-only speech, phone-quality audio, heavy noise, overlapping speakers, punctuation.

---

## 9. How to check the results

All model outputs for MUCS blind, MUCS test and the casual IndicVoices test are in `results/<split>/*.jsonl`. Each line holds the reference, the hypothesis, the audio duration and the decode time.

```bash
git clone https://github.com/hamzak-27/hinglish-cs-asr && cd hinglish-cs-asr
pip install faster-whisper jiwer pandas soundfile tqdm numpy

# 1. Official MUCS blind scores for every saved output (needs the blind tarball from OpenSLR 104,
#    extracted to data/raw/subtask2_blindtest_wReadme; it contains the references and the official scorer)
cd src && python evaluate.py blind && cd ..

# 2. Paired comparisons with confidence intervals
python src/compare.py blind big=turbo_r32a32_big__hi__p0.2.jsonl trelis=trelis_mc__hi__sub1000.jsonl \
    srota=srota__hi__sub1000.jsonl dkube=deepro__en__sub1000.jsonl --group recording
python src/compare.py iv_test big=turbo_r32a32_big__hi__p0.2.jsonl trelis=trelis_mc__hi__sub450.jsonl \
    srota=srota__hi__sub450.jsonl dkube=deepro__en__sub450.jsonl turbo=large-v3-turbo__hi.jsonl --group speaker
#    (--group speaker needs data/raw/iv_test, made by: python src/casual_data.py test --wav_dir data/raw/iv_test --hours 1.5)

# 3. Re-decode from scratch with the released model (writes results/blind/<tag>__hi__p0.2.jsonl)
cd src && python run_asr.py --split blind --model <path to duolect-hinglish-turbo-ct2> --lang hi --pad 0.2 --tag mine
```

File names: `results/<split>/<model>__<lang>[__c15 = 15 s pieces][__p0.2 = pad][__subN = every k-th clip].jsonl`. The `t_*` files are the timing runs from §6.

---

## 10. Licence and attribution

- **Model weights:** CC BY-SA 4.0, because they were trained on MUCS 2021 data (CC BY-SA 4.0).
- **Code:** MIT.
- **Base model:** Whisper large-v3-turbo (OpenAI, MIT).
- **Training data:** MUCS 2021 (Diwan et al., Interspeech 2021; OpenSLR 104) and IndicVoices (Javed et al., Findings of ACL 2024; AI4Bharat, CC BY 4.0).
- **Evaluation-only data:** HiACC and CoSHE, used with the licence limits described above.
- **Prior work we build on:**
  - Wiesner et al. 2021 (re-segmentation and "Toss" cleaning of MUCS);
  - CrisperWhisper (early end-of-text guard, a negative result here);
  - arXiv 2606.07608 (LoRA alpha and forgetting);
  - arXiv 2603.06310 (full fine-tuning forgets more).
