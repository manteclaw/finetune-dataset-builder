#!/usr/bin/env python3
"""
QLoRA fine-tune with Unsloth, on a single 80GB GPU (developed against
Qwen/Qwen3-32B on an A100 80GB; the base model is an argument).

Headless usage:
    python train.py --data train.jsonl --out ./out

Design notes:
  - 4-bit (QLoRA) base load, LoRA r=16 on all linear layers, gradient
    checkpointing ("unsloth" mode) -- fits a 32B model + activations on 80GB.
  - Checkpoints are saved every --save-steps steps into <out>/checkpoints so
    an interruption (e.g. a spot instance going away) loses at most one save
    interval. Re-running the same command resumes automatically from the
    newest checkpoint.
  - On completion the merged 16-bit model is written to <out>/merged
    (safetensors), ready to upload to Hugging Face or serve locally.

Requires: unsloth, trl, transformers, datasets, torch (see requirements.txt).
"""
import argparse
import os
import sys


def parse_args():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=os.environ.get("TRAIN_DATA"),
                    help="train.jsonl (chat format); or set TRAIN_DATA")
    ap.add_argument("--out", default=os.environ.get("TRAIN_OUT", "./out"))
    ap.add_argument("--base", default=os.environ.get("BASE_MODEL",
                                                     "Qwen/Qwen3-32B"))
    ap.add_argument("--epochs", type=float, default=3.0)
    ap.add_argument("--lr", type=float, default=1e-4)
    ap.add_argument("--batch", type=int, default=2, help="per-device batch size")
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--max-seq-len", type=int, default=2048)
    ap.add_argument("--save-steps", type=int, default=25)
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    if not args.data:
        ap.error("--data is required (or set the TRAIN_DATA env var)")
    return args


def newest_checkpoint(out_dir):
    ckpt_root = os.path.join(out_dir, "checkpoints")
    if not os.path.isdir(ckpt_root):
        return None
    cands = [d for d in os.listdir(ckpt_root) if d.startswith("checkpoint-")]
    if not cands:
        return None
    cands.sort(key=lambda d: int(d.split("-")[-1]))
    return os.path.join(ckpt_root, cands[-1])


def main():
    args = parse_args()
    # Import order matters: unsloth must be imported before transformers/trl.
    from unsloth import FastLanguageModel
    from datasets import load_dataset
    from trl import SFTConfig, SFTTrainer

    os.makedirs(args.out, exist_ok=True)

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=args.base,
        max_seq_length=args.max_seq_len,
        load_in_4bit=True,
        dtype=None,  # auto (bf16 on A100)
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=16,
        lora_alpha=16,
        lora_dropout=0.0,
        bias="none",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                        "gate_proj", "up_proj", "down_proj"],
        use_gradient_checkpointing="unsloth",
        random_state=args.seed,
    )

    ds = load_dataset("json", data_files=args.data, split="train")

    def to_text(example):
        return {"text": tokenizer.apply_chat_template(
            example["messages"], tokenize=False, add_generation_prompt=False)}

    ds = ds.map(to_text, remove_columns=ds.column_names)

    resume_from = newest_checkpoint(args.out)
    if resume_from:
        print(f"[train] resuming from {resume_from}", flush=True)

    cfg = SFTConfig(
        output_dir=os.path.join(args.out, "checkpoints"),
        per_device_train_batch_size=args.batch,
        gradient_accumulation_steps=args.grad_accum,
        num_train_epochs=args.epochs,
        learning_rate=args.lr,
        lr_scheduler_type="cosine",
        warmup_ratio=0.05,
        logging_steps=5,
        save_steps=args.save_steps,
        save_total_limit=None,          # keep every checkpoint on disk (disk is cheap, spot loss is not)
        bf16=True,
        optim="adamw_8bit",
        seed=args.seed,
        report_to=[],                   # no wandb / no external reporting
        dataset_text_field="text",
        max_length=args.max_seq_len,
        packing=False,
    )
    trainer = SFTTrainer(model=model, args=cfg, train_dataset=ds,
                         processing_class=tokenizer)
    trainer.train(resume_from_checkpoint=resume_from)

    merged = os.path.join(args.out, "merged")
    print(f"[train] saving merged model to {merged}", flush=True)
    model.save_pretrained_merged(merged, tokenizer, save_method="merged_16bit")
    print("[train] done", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
