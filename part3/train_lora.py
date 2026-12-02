"""Fit a GoEmotions LoRA adapter on JSON-label completions."""

import argparse
import time
from pathlib import Path

from goemotions import MODEL, answer_message, load_model, load_splits, locate_data, messages, sha256, write_json


def training_examples(frame, labels, tokenizer, max_length):
    examples = []
    skipped = 0
    for row in frame.itertuples(index=False):
        prompt = messages(row.text, labels, "direct")
        completion = answer_message([label for i, label in enumerate(labels) if i in row.label_ids])
        prefix = tokenizer.apply_chat_template(prompt, add_generation_prompt=True, tokenize=True)
        sequence = tokenizer.apply_chat_template(prompt + [completion], tokenize=True)
        if sequence[:len(prefix)] != prefix or len(sequence) <= len(prefix):
            raise ValueError("The tokenizer chat template did not preserve the training prompt prefix")
        if len(sequence) > max_length:
            skipped += 1
            continue
        examples.append({"input_ids": sequence, "labels": [-100] * len(prefix) + sequence[len(prefix):]})
    if not examples:
        raise ValueError("No complete training or validation examples fit --max-length")
    return examples, skipped


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--rank", type=int, default=8)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--epochs", type=float, default=1)
    parser.add_argument("--learning-rate", type=float, default=2e-4)
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--accumulate", type=int, default=8)
    parser.add_argument("--max-length", type=int, default=512)
    parser.add_argument("--train-limit", type=int)
    parser.add_argument("--dev-limit", type=int)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cuda")
    args = parser.parse_args()
    sizes = [args.rank, args.epochs, args.learning_rate, args.batch_size, args.accumulate, args.max_length]
    sizes.extend(limit for limit in (args.train_limit, args.dev_limit) if limit is not None)
    if min(sizes) <= 0:
        parser.error("Training sizes, limits and learning rate must be positive")
    if (args.out / "adapter").exists():
        parser.error("Use a new --out directory for each adapter run")

    import torch
    from datasets import Dataset
    from peft import LoraConfig, get_peft_model
    from transformers import DataCollatorForSeq2Seq, Trainer, TrainingArguments, set_seed

    data = args.data or locate_data()
    frames, _, labels = load_splits(data)
    device = torch.device(args.device)
    set_seed(args.seed)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    tokenizer, model = load_model(args.model, device, training=True)
    model.config.use_cache = False
    model = get_peft_model(model, LoraConfig(
        r=args.rank, lora_alpha=2 * args.rank, lora_dropout=0.05, task_type="CAUSAL_LM",
        target_modules=["q_proj", "k_proj", "v_proj", "o_proj"],
    ))
    train_frame = frames["train"]
    if args.train_limit is not None:
        train_frame = train_frame.sample(n=min(args.train_limit, len(train_frame)), random_state=args.seed)
    train, skipped_train = training_examples(train_frame, labels, tokenizer, args.max_length)
    dev, skipped_dev = training_examples(frames["dev"].iloc[:args.dev_limit], labels, tokenizer, args.max_length)
    bf16 = device.type == "cuda" and torch.cuda.is_bf16_supported()
    training = TrainingArguments(
        output_dir=str(args.out / "checkpoints"), use_cpu=device.type == "cpu",
        seed=args.seed, num_train_epochs=args.epochs, learning_rate=args.learning_rate,
        per_device_train_batch_size=args.batch_size, per_device_eval_batch_size=args.batch_size,
        gradient_accumulation_steps=args.accumulate, gradient_checkpointing=True,
        gradient_checkpointing_kwargs={"use_reentrant": False},
        bf16=bf16, fp16=device.type == "cuda" and not bf16,
        eval_strategy="epoch", save_strategy="epoch", save_total_limit=1,
        prediction_loss_only=True, report_to="none",
    )
    trainer = Trainer(
        model=model, args=training, processing_class=tokenizer,
        train_dataset=Dataset.from_list(train), eval_dataset=Dataset.from_list(dev),
        data_collator=DataCollatorForSeq2Seq(tokenizer, pad_to_multiple_of=8),
    )
    start = time.perf_counter()
    trainer.train()
    elapsed = time.perf_counter() - start
    trainer.save_model(str(args.out / "adapter"))
    write_json(args.out / "training.json", {
        "config": {key: str(value) if isinstance(value, Path) else value for key, value in vars(args).items()}
        | {"data": str(data), "hashes": {name: sha256(data / name) for name in ("train.tsv", "dev.tsv", "emotions.txt")}},
        "train_examples": len(train), "validation_examples": len(dev),
        "skipped_train": skipped_train, "skipped_dev": skipped_dev,
        "trainable_parameters": model.get_nb_trainable_parameters()[0],
        "training_seconds_including_validation": elapsed,
        "peak_gpu_mib": torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
        "log": trainer.state.log_history,
    })


if __name__ == "__main__":
    main()
