"""LoRA fine-tuning of Whisper on MUCS 2021 Hindi-English (HF transformers + PEFT).

usage (Kaggle T4):
  python train_lora.py --model openai/whisper-large-v3-turbo --train_dir /kaggle/tmp/train --out out/turbo_r32
smoke test (CPU):
  python train_lora.py --model openai/whisper-tiny --train_dir ../data/raw/test --max_steps 2 --bs 2 --limit 8 --out ../out/smoke
"""
import argparse, json, random
from pathlib import Path
import numpy as np, torch
from torch.utils.data import Dataset
from transformers import (WhisperForConditionalGeneration, WhisperProcessor, Seq2SeqTrainer,
                          Seq2SeqTrainingArguments)
from peft import LoraConfig, get_peft_model
from mucs import load_split, read_audio

ap = argparse.ArgumentParser()
ap.add_argument("--model", default="openai/whisper-large-v3-turbo"); ap.add_argument("--train_dir", required=True)
ap.add_argument("--out", required=True); ap.add_argument("--rank", type=int, default=32)
ap.add_argument("--targets", default="both", help="both | encoder | decoder")
ap.add_argument("--lr", type=float, default=5e-4); ap.add_argument("--bs", type=int, default=16)
ap.add_argument("--accum", type=int, default=1); ap.add_argument("--epochs", type=float, default=2)
ap.add_argument("--max_steps", type=int, default=-1); ap.add_argument("--limit", type=int, default=0)
ap.add_argument("--hours", type=float, default=0, help="subsample training audio to this many hours")
ap.add_argument("--specaug", action="store_true"); ap.add_argument("--save_steps", type=int, default=500)
ap.add_argument("--seed", type=int, default=0)
ap.add_argument("--drop_ids", default="", help="file of segment ids to leave out (from filter_train.py)")
ap.add_argument("--concat", type=float, default=0, help="join adjacent segments of a recording into samples up to this many seconds (0 = off; try 28)")
ap.add_argument("--init_adapter", default="", help="continue training this saved LoRA adapter dir (e.g. a 2nd epoch) instead of a fresh one")
ap.add_argument("--manifest", default="", help="train on re-cut clips from realign.py instead of the original segments")
ap.add_argument("--warmup", type=int, default=200)
ap.add_argument("--alpha", type=float, default=0, help="LoRA alpha (default 2 x rank; arXiv 2606.07608 finds 2r too high for Whisper)")
ap.add_argument("--base_from_adapter", default="", help="merge this LoRA adapter into the base model first, then train on top (new LoRA or --full)")
ap.add_argument("--full", action="store_true", help="full fine-tuning (all weights) instead of LoRA; use a small --lr like 1e-5")
ap.add_argument("--merge_from", default="", help="finish early: merge this checkpoint dir into the base model and save; no training, no train data needed")
a = ap.parse_args()
random.seed(a.seed); torch.manual_seed(a.seed)

proc = WhisperProcessor.from_pretrained(a.model, language="hindi", task="transcribe")
tok, fe = proc.tokenizer, proc.feature_extractor
tok.set_prefix_tokens(language="hindi", task="transcribe", predict_timestamps=False)  # from_pretrained kwargs alone don't stick
_pre = tok.convert_ids_to_tokens(tok("x").input_ids[:4])
assert _pre == ["<|startoftranscript|>", "<|hi|>", "<|transcribe|>", "<|notimestamps|>"], _pre

if a.merge_from:  # same save layout as the end of a normal run: {out}/adapter + {out}/merged
    from peft import PeftModel
    ck = Path(a.merge_from)
    assert (ck / "adapter_model.safetensors").exists(), f"no adapter weights in {ck}"
    st = json.load(open(ck / "trainer_state.json"))
    print(f"finishing early from {ck.name}: step {st['global_step']} of {st['max_steps']}")
    base = WhisperForConditionalGeneration.from_pretrained(
        a.model, torch_dtype=torch.float16 if torch.cuda.is_available() else torch.float32)
    base.config.forced_decoder_ids = None; base.generation_config.forced_decoder_ids = None
    base.generation_config.language, base.generation_config.task = "hindi", "transcribe"
    model = PeftModel.from_pretrained(base, str(ck))
    model.save_pretrained(f"{a.out}/adapter")
    model.merge_and_unload().save_pretrained(f"{a.out}/merged"); proc.save_pretrained(f"{a.out}/merged")
    json.dump({"finished_early_from": ck.name, "global_step": st["global_step"], "max_steps": st["max_steps"]},
              open(f"{a.out}/finished_early.json", "w"), indent=1)
    json.dump(vars(a), open(f"{a.out}/train_args.json", "w"), indent=1)
    print(f"saved {a.out}/merged"); raise SystemExit(0)

if a.manifest:
    rows = [dict(j, wav=str(Path(a.train_dir) / f"{j['rec']}.wav")) for j in map(json.loads, open(a.manifest, encoding="utf-8"))]
else:
    rows = [r for r in load_split("train", a.train_dir) if r["end"] - r["start"] <= 30.0]
if a.drop_ids:  # misaligned segments flagged by filter_train.py; dropped before concat so groups never bridge them
    drop = {l.strip() for l in open(a.drop_ids, encoding="utf-8") if l.strip()}
    n0 = len(rows); rows = [r for r in rows if r["id"] not in drop]
    print(f"drop_ids: removed {n0 - len(rows)} of {n0} segments")


def concat_adjacent(rows, max_s, max_gap=1.0):
    """Join consecutive segments of the same recording into longer samples, so the model also sees
    multi-sentence targets (a 1-sentence-per-clip model learns to stop after the first sentence).
    Each group gets a random length cap in [0, max_s], so short single segments stay common."""
    by_rec = {}
    for r in rows: by_rec.setdefault(r["rec"], []).append(r)
    out = []
    for segs in by_rec.values():
        segs.sort(key=lambda r: r["start"]); g = [segs[0]]; cap = random.uniform(0, max_s)
        for r in segs[1:]:
            gap = r["start"] - g[-1]["end"]
            if -0.5 <= gap <= max_gap and r["end"] - g[0]["start"] <= cap:
                g.append(r); continue
            out.append(g); g = [r]; cap = random.uniform(0, max_s)
        out.append(g)
    return [g[0] if len(g) == 1 else dict(g[0], id=g[0]["id"] + f"+{len(g) - 1}", end=g[-1]["end"],
                                          text=" ".join(x["text"] for x in g)) for g in out]


if a.concat:
    n0 = len(rows); rows = concat_adjacent(rows, a.concat)
    print(f"concat: {n0} segments -> {len(rows)} samples, {sum('+' in r['id'] for r in rows)} joined")
random.shuffle(rows)
if a.hours:
    acc, keep = 0.0, []
    for r in rows:
        if acc >= a.hours * 3600: break
        keep.append(r); acc += r["end"] - r["start"]
    rows = keep
if a.limit: rows = rows[: a.limit]
print(f"train utterances: {len(rows)}, hours: {sum(r['end'] - r['start'] for r in rows) / 3600:.1f}")


class DS(Dataset):
    def __len__(self): return len(rows)

    def __getitem__(self, i):
        r = rows[i]
        feats = fe(read_audio(r), sampling_rate=16000).input_features[0]
        labels = tok(r["text"]).input_ids[:448]
        return {"input_features": feats, "labels": labels}


def collate(batch):
    x = torch.tensor(np.stack([b["input_features"] for b in batch]))
    L = max(len(b["labels"]) for b in batch)
    y = torch.full((len(batch), L), -100, dtype=torch.long)
    for i, b in enumerate(batch): y[i, : len(b["labels"])] = torch.tensor(b["labels"])
    if (y[:, 0] == model.config.decoder_start_token_id).all(): y = y[:, 1:]  # model prepends SOT itself
    return {"input_features": x, "labels": y}


cuda = torch.cuda.is_available()
bf16 = cuda and a.full and torch.cuda.is_bf16_supported()  # full FT: fp32 master weights + bf16 autocast
model = WhisperForConditionalGeneration.from_pretrained(a.model, torch_dtype=torch.float16 if cuda and not a.full else torch.float32)
if a.base_from_adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.base_from_adapter).merge_and_unload(); print("merged into base:", a.base_from_adapter)
model.config.forced_decoder_ids = None; model.generation_config.forced_decoder_ids = None
model.generation_config.language, model.generation_config.task = "hindi", "transcribe"
if a.specaug:
    model.config.apply_spec_augment = True; model.config.mask_time_prob = 0.05; model.config.mask_feature_prob = 0.05

mods = ["q_proj", "k_proj", "v_proj", "out_proj", "fc1", "fc2"]
pref = {"both": r"model\.(encoder|decoder)", "encoder": r"model\.encoder", "decoder": r"model\.decoder"}[a.targets]
cfg = LoraConfig(r=a.rank, lora_alpha=a.alpha or 2 * a.rank, lora_dropout=0.05,
                 target_modules=rf"{pref}\.layers\.\d+\..*({'|'.join(mods)})")
if a.full:
    assert not a.init_adapter, "--full cannot continue a LoRA adapter; use --base_from_adapter"
    for q in model.parameters(): q.requires_grad_(True)
    n = sum(q.numel() for q in model.parameters()); print(f"full fine-tuning: {n / 1e6:.0f}M trainable parameters")
elif a.init_adapter:
    from peft import PeftModel
    model = PeftModel.from_pretrained(model, a.init_adapter, is_trainable=True)
    print("continuing adapter", a.init_adapter)
else:
    model = get_peft_model(model, cfg)
if not a.full:
    model.print_trainable_parameters()
    # gradient checkpointing with a frozen base: the encoder input must require grad
    model.base_model.model.model.encoder.conv1.register_forward_hook(lambda m, i, o: o.requires_grad_(True))

args = Seq2SeqTrainingArguments(
    output_dir=a.out, per_device_train_batch_size=a.bs, gradient_accumulation_steps=a.accum,
    learning_rate=a.lr, warmup_steps=min(200, max(a.max_steps // 10, 1)) if a.max_steps > 0 else a.warmup,
    num_train_epochs=a.epochs, max_steps=a.max_steps, lr_scheduler_type="linear",
    fp16=cuda and not bf16, bf16=bf16, gradient_checkpointing=True, gradient_checkpointing_kwargs={"use_reentrant": False},
    logging_steps=25, save_steps=a.save_steps, save_total_limit=2, report_to=[],
    dataloader_num_workers=4 if cuda else 0, remove_unused_columns=False, label_names=["labels"], seed=a.seed,
    ddp_find_unused_parameters=False)  # multi-GPU: launch with torchrun --nproc_per_node N; --bs is per GPU
trainer = Seq2SeqTrainer(model=model, args=args, train_dataset=DS(), data_collator=collate)
ckpts = sorted(Path(a.out).glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
W = "model.safetensors" if a.full else "adapter_model.safetensors"
bad = [p.name for p in ckpts if not (((p / W).exists() or a.full and any(p.glob("model-*.safetensors"))) and (p / "optimizer.pt").exists())]
if bad: print("skipping incomplete checkpoints (weights or optimizer missing):", bad)
ckpts = [p for p in ckpts if p.name not in bad]
print("resuming from", ckpts[-1].name if ckpts else "scratch")
trainer.train(resume_from_checkpoint=str(ckpts[-1]) if ckpts else None)

# save adapter + merged full model (for CTranslate2 conversion); with several GPUs only the main process saves
if not trainer.is_world_process_zero(): raise SystemExit(0)
if a.full:
    merged = model.half() if cuda else model
else:
    model.save_pretrained(f"{a.out}/adapter")
    merged = model.merge_and_unload()
merged.save_pretrained(f"{a.out}/merged"); proc.save_pretrained(f"{a.out}/merged")
json.dump(vars(a), open(f"{a.out}/train_args.json", "w"), indent=1)
print("saved", a.out)
