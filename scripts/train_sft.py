#!/usr/bin/env python3
"""Full-parameter math SFT for Qwen3.5-0.8B on a single 24GB GPU.
Data: JSONL with {"prompt": str, "target": str}.
Only target tokens contribute to loss.
"""
import argparse, json, os, random, time
import torch
from torch.utils.data import Dataset
from transformers import AutoTokenizer, AutoModelForImageTextToText, Trainer, TrainingArguments


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--model_path", default="/root/models/Qwen3.5-0.8B")
    p.add_argument("--train_file", default="/root/data/math_sft_train.jsonl")
    p.add_argument("--output_dir", default="/root/outputs/qwen35_08b_math_sft")
    p.add_argument("--max_len", type=int, default=2048)
    p.add_argument("--batch_size", type=int, default=1)
    p.add_argument("--grad_accum", type=int, default=16)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup_steps", type=int, default=30)
    p.add_argument("--max_steps", type=int, default=-1)
    p.add_argument("--limit", type=int, default=0)
    p.add_argument("--save_steps", type=int, default=200)
    p.add_argument("--logging_steps", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--freeze_vision", action="store_true")
    p.add_argument("--resume_from_checkpoint", default=None)
    return p.parse_args()


class MathSFTDataset(Dataset):
    def __init__(self, path, tok, max_len, limit=0, seed=42):
        with open(path, "r", encoding="utf-8") as f:
            rows = [json.loads(line) for line in f if line.strip()]
        random.Random(seed).shuffle(rows)
        if limit and limit > 0:
            rows = rows[:limit]
        self.rows = rows
        self.tok = tok
        self.max_len = max_len

    def __len__(self):
        return len(self.rows)

    def __getitem__(self, i):
        r = self.rows[i]
        p_ids = self.tok(r["prompt"], add_special_tokens=False)["input_ids"]
        t_ids = self.tok(r["target"], add_special_tokens=False)["input_ids"]
        ids = p_ids + t_ids
        labels = [-100] * len(p_ids) + list(t_ids)
        if len(ids) > self.max_len:
            ids = ids[: self.max_len]
            labels = labels[: self.max_len]
        return {"input_ids": torch.tensor(ids, dtype=torch.long),
                "labels": torch.tensor(labels, dtype=torch.long),
                "length": len(ids)}


class PadCollator:
    def __init__(self, pad_id):
        self.pad_id = pad_id

    def __call__(self, features):
        maxlen = max(len(f["input_ids"]) for f in features)
        input_ids, attn, labels = [], [], []
        for f in features:
            n = len(f["input_ids"])
            pad = maxlen - n
            input_ids.append(torch.cat([f["input_ids"], torch.full((pad,), self.pad_id, dtype=torch.long)]))
            labels.append(torch.cat([f["labels"], torch.full((pad,), -100, dtype=torch.long)]))
            attn.append(torch.cat([torch.ones(n, dtype=torch.long), torch.zeros(pad, dtype=torch.long)]))
        return {"input_ids": torch.stack(input_ids), "attention_mask": torch.stack(attn), "labels": torch.stack(labels)}


def main():
    args = parse_args()
    print("ARGS:", vars(args), flush=True)
    os.makedirs(args.output_dir, exist_ok=True)

    tok = AutoTokenizer.from_pretrained(args.model_path, trust_remote_code=True, local_files_only=True)
    if tok.pad_token_id is None:
        tok.pad_token_id = tok.eos_token_id

    ds = MathSFTDataset(args.train_file, tok, args.max_len, args.limit, args.seed)
    lengths = [len(tok(r["prompt"], add_special_tokens=False)["input_ids"]) + len(tok(r["target"], add_special_tokens=False)["input_ids"]) for r in ds.rows[:200]]
    print("dataset rows:", len(ds), "sample lengths:", sorted(lengths)[:5], "median", sorted(lengths)[len(lengths)//2] if lengths else None, "max", max(lengths) if lengths else None, flush=True)

    kwargs = dict(dtype=torch.bfloat16, trust_remote_code=True, local_files_only=True)
    try:
        model = AutoModelForImageTextToText.from_pretrained(args.model_path, use_kernels=False, **kwargs)
    except Exception as e:
        print("load with use_kernels=False failed:", repr(e)[:300], "retrying without", flush=True)
        model = AutoModelForImageTextToText.from_pretrained(args.model_path, **kwargs)

    model.config.use_cache = False
    if args.freeze_vision:
        frozen = 0
        for n, p in model.named_parameters():
            if any(k in n.lower() for k in ("visual", "vision")):
                p.requires_grad = False
                frozen += 1
        print("frozen vision tensors:", frozen, flush=True)
    total = sum(p.numel() for p in model.parameters())
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    print("params total:", total, "trainable:", trainable, flush=True)
    model.to("cuda")
    if hasattr(model, "enable_input_require_grads"):
        try:
            model.enable_input_require_grads()
        except Exception as e:
            print("enable_input_require_grads warn:", repr(e)[:200], flush=True)

    training_args = TrainingArguments(
        output_dir=args.output_dir,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        max_steps=args.max_steps,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_steps=args.warmup_steps,
        weight_decay=0.01,
        bf16=True,
        fp16=False,
        logging_steps=args.logging_steps,
        logging_first_step=True,
        save_steps=args.save_steps,
        save_strategy="steps",
        save_total_limit=2,
        report_to=[],
        remove_unused_columns=False,
        gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        dataloader_num_workers=2,
        dataloader_pin_memory=True,
        seed=args.seed,
        optim="adamw_torch",
        include_num_input_tokens_seen=True,
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=ds,
        data_collator=PadCollator(tok.pad_token_id),
    )
    print("START TRAIN", time.strftime("%Y-%m-%d %H:%M:%S"), flush=True)
    t0 = time.time()
    trainer.train(resume_from_checkpoint=args.resume_from_checkpoint)
    print("TRAIN DONE in", round(time.time() - t0, 1), "s", flush=True)
    out = os.path.join(args.output_dir, "final")
    trainer.save_model(out)
    tok.save_pretrained(out)
    print("SAVED", out, flush=True)


if __name__ == "__main__":
    main()
