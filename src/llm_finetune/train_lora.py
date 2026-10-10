"""
LoRA fine-tunes a base LLM on the dentistry-filtered MIRIAD subset.

Matches proposal Section 11.2:
  - Base model: LLaMA-3-8B or Qwen2.5-7B
  - Method: LoRA (parameter-efficient)
  - Library: Hugging Face Transformers + PEFT

Defaults to 4-bit QLoRA so it fits comfortably on a single 16GB GPU
(Kaggle P100/T4). Drop --load-in-4bit on a 24GB card for a cleaner fine-tune.

Usage:
    python src/llm_finetune/train_lora.py \\
        --data data/miriad_dental.jsonl \\
        --base-model Qwen/Qwen2.5-7B-Instruct \\
        --load-in-4bit
"""
import argparse
import glob
import json
import os

import torch
from datasets import Dataset
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    BitsAndBytesConfig,
    TrainingArguments,
    Trainer,
    DataCollatorForLanguageModeling,
)
from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training


PROMPT_TEMPLATE = (
    "You are a dental assistant AI helping explain diagnostic findings to "
    "patients and clinicians in plain, culturally appropriate language.\n\n"
    "Question: {question}\nAnswer: {answer}"
)


def load_jsonl_dataset(path, tokenizer, max_length=512, max_samples=None, seed=42):
    records = []
    with open(path) as f:
        for line in f:
            records.append(json.loads(line))

    def format_and_tokenize(example):
        text = PROMPT_TEMPLATE.format(question=example["question"], answer=example["answer"])
        tokenized = tokenizer(text, truncation=True, max_length=max_length, padding="max_length")
        tokenized["labels"] = tokenized["input_ids"].copy()
        return tokenized

    if max_samples and len(records) > max_samples:
        import random
        random.Random(seed).shuffle(records)
        records = records[:max_samples]
        print(f"Using a fixed random subset of {max_samples:,} examples (seed {seed})")
    ds = Dataset.from_list(records)
    return ds.map(format_and_tokenize, remove_columns=ds.column_names)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, help="jsonl from prepare_miriad_dataset.py")
    ap.add_argument("--base-model", default="Qwen/Qwen2.5-7B-Instruct")
    ap.add_argument("--out", default="checkpoints/lora_dental_llm")
    ap.add_argument("--epochs", type=int, default=3)
    ap.add_argument("--batch-size", type=int, default=2)
    ap.add_argument("--grad-accum", type=int, default=8)
    ap.add_argument("--lr", type=float, default=2e-4)
    ap.add_argument("--load-in-4bit", action="store_true", help="QLoRA — needed on <=16GB GPUs")
    ap.add_argument("--lora-r", type=int, default=16)
    ap.add_argument("--lora-alpha", type=int, default=32)
    ap.add_argument("--max-samples", type=int, default=20000,
                    help="Subset size. All 161k pairs x 3 epochs would take days on a T4; 0 = use everything")
    ap.add_argument("--resume", action="store_true",
                     help="Resume from the latest checkpoint under --out if one exists — "
                          "use this after any interruption instead of restarting from step 0")
    args = ap.parse_args()

    print(f"Loading tokenizer + base model: {args.base_model}")
    tokenizer = AutoTokenizer.from_pretrained(args.base_model)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    quant_config = None
    if args.load_in_4bit:
        quant_config = BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
            bnb_4bit_use_double_quant=True,
        )

    model = AutoModelForCausalLM.from_pretrained(
        args.base_model,
        quantization_config=quant_config,
        device_map="auto",
        torch_dtype=torch.bfloat16 if not args.load_in_4bit else None,
    )

    if args.load_in_4bit:
        model = prepare_model_for_kbit_training(model)

    lora_config = LoraConfig(
        r=args.lora_r,
        lora_alpha=args.lora_alpha,
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
        lora_dropout=0.05,
        bias="none",
        task_type="CAUSAL_LM",
    )
    model = get_peft_model(model, lora_config)
    model.print_trainable_parameters()

    print(f"Loading and tokenizing dataset: {args.data}")
    train_ds = load_jsonl_dataset(args.data, tokenizer, max_samples=args.max_samples or None)
    print(f"Training examples: {len(train_ds)}")

    training_args = TrainingArguments(
        output_dir=args.out,
        num_train_epochs=args.epochs,
        per_device_train_batch_size=args.batch_size,
        gradient_accumulation_steps=args.grad_accum,
        learning_rate=args.lr,
        bf16=True,
        logging_steps=10,
        save_strategy="epoch",
        save_total_limit=2,
        report_to="none",
    )

    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=train_ds,
        data_collator=DataCollatorForLanguageModeling(tokenizer, mlm=False),
    )

    resume_ckpt = None
    if args.resume:
        existing = sorted(glob.glob(os.path.join(args.out, "checkpoint-*")))
        if existing:
            resume_ckpt = existing[-1]
            print(f"Resuming from {resume_ckpt}")
        else:
            print(f"--resume was set but no checkpoint-* found under {args.out} — starting fresh.")

    # save_strategy='epoch' above already checkpoints after every epoch on its own —
    # resume_from_checkpoint just tells it to pick that back up instead of starting over.
    trainer.train(resume_from_checkpoint=resume_ckpt)
    model.save_pretrained(args.out)
    tokenizer.save_pretrained(args.out)
    print(f"\nDone. LoRA adapter saved to {args.out}")
    print("Target from proposal: BLEU/ROUGE > 0.75 on medical response generation — "
          "run a held-out eval separately with a BLEU/ROUGE scorer against this checkpoint.")


if __name__ == "__main__":
    main()
