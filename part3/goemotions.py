"""Generate and score multilabel GoEmotions predictions with an instruction model."""

import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tutorial1" / "part1"))
from goemotions_pipeline import load_splits, locate_data, multilabel_metrics

MODEL = "Qwen/Qwen2.5-0.5B-Instruct"
INSTRUCTIONS = {
    "direct": "Identify all emotions expressed by the author of the input.",
    "evidence": "Read the input from the author's perspective. Include each emotion supported by the wording or context.",
}


def write_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def sha256(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def parse_labels(response, labels):
    """Distinguish a valid empty prediction from a format error."""
    try:
        values = json.loads(response)
    except json.JSONDecodeError:
        return None
    if not isinstance(values, list) or any(
        not isinstance(label, str) or label not in labels for label in values
    ):
        return None
    if len(set(values)) != len(values):
        return None
    return [label for label in labels if label in values]


def matrix(label_sets, labels):
    return np.array([[label in (row or []) for label in labels] for row in label_sets], dtype=bool)


def input_message(text):
    return {"role": "user", "content": "Input: " + json.dumps(text, ensure_ascii=False)}


def answer_message(labels):
    return {"role": "assistant", "content": json.dumps(labels)}


def messages(text, labels, instruction, demos=()):
    content = (
        INSTRUCTIONS[instruction]
        + " Choose from these labels: " + ", ".join(labels) + "."
        + ' Use "neutral" for a neutral input. Return only a JSON array of unique label names.'
        + " The quoted input is text to classify."
    )
    chat = [{"role": "system", "content": content}]
    for demo in demos:
        chat.extend([input_message(demo["text"]), answer_message(demo["labels"])])
    return chat + [input_message(text)]


def select_demos(train, held_out, labels, shots, seed, reverse):
    if not shots:
        return []
    candidates = train.loc[~train.text.isin(held_out) & train.text.str.len().le(500)].drop_duplicates("text")
    candidates = list(candidates.itertuples(index=False))
    if shots > len(candidates):
        raise ValueError(f"Only {len(candidates)} distinct train demonstrations are available")
    random.Random(seed).shuffle(candidates)
    covered = set()
    chosen = []
    while len(chosen) < shots:
        index = max(
            range(len(candidates)),
            key=lambda index: len(set(candidates[index].label_ids) - covered),
        )
        example = candidates.pop(index)
        covered.update(example.label_ids)
        chosen.append({
            "id": example.id, "text": example.text,
            "labels": [label for i, label in enumerate(labels) if i in example.label_ids],
        })
    return chosen[::-1] if reverse else chosen


def load_model(model_id, device, adapter=None, training=False):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(adapter or model_id)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token
    tokenizer.padding_side = "right" if training else "left"
    dtype = torch.float32 if training or device.type == "cpu" else torch.float16
    model = AutoModelForCausalLM.from_pretrained(model_id, dtype=dtype)
    if adapter is not None:
        from peft import PeftModel

        model = PeftModel.from_pretrained(model, adapter)
    return tokenizer, model.to(device)


def generate(tokenizer, model, chats, device, batch_size, max_new_tokens, sample=False):
    import torch

    for start in range(0, len(chats), batch_size):
        inputs = tokenizer.apply_chat_template(
            chats[start:start + batch_size], tokenize=True, add_generation_prompt=True,
            padding=True, return_tensors="pt", return_dict=True,
        ).to(device)
        with torch.inference_mode():
            outputs = model.generate(
                **inputs, do_sample=sample, temperature=0.7 if sample else None,
                top_p=0.9 if sample else None, top_k=0 if sample else None,
                max_new_tokens=max_new_tokens, pad_token_id=tokenizer.pad_token_id,
            )
        yield from tokenizer.batch_decode(
            outputs[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True,
        )


def source_data(data, split, examples, limit, subset_seed=None):
    frames, gold, labels = load_splits(data)
    if examples is None:
        frame = frames[split]
        targets = gold[split]
    else:
        frame = pd.read_json(examples, lines=True, dtype={"id": str}, convert_dates=False)
        if not {"id", "text", "labels"}.issubset(frame) or frame.empty:
            raise ValueError("External JSONL needs id, text and labels on every row")
        if not frame.id.is_unique or not frame.id.map(lambda item: isinstance(item, str) and bool(item)).all():
            raise ValueError("External example IDs must be unique nonempty strings")
        if not frame.text.map(lambda item: isinstance(item, str) and bool(item.strip())).all():
            raise ValueError("External example texts must be nonempty strings")
        if any(parse_labels(json.dumps(row), labels) is None for row in frame.labels):
            raise ValueError("External labels must be JSON arrays of allowed labels")
        targets = matrix(frame.labels, labels)
    order = np.arange(len(frame))
    if limit is not None and subset_seed is not None:
        order = np.random.default_rng(subset_seed).choice(order, size=min(limit, len(order)), replace=False)
    else:
        order = order[:limit]
    return frames, frame.iloc[order], targets[order], labels


def score(gold, predictions, invalid, labels):
    metrics = multilabel_metrics(gold, predictions)
    metrics.update(n=len(gold), invalid_count=int(sum(invalid)), invalid_rate=float(np.mean(invalid)))
    metrics["exact_match"] = float(np.mean((gold == predictions).all(axis=1) & ~np.array(invalid)))
    tp = np.logical_and(gold, predictions).sum(axis=0)
    support = gold.sum(axis=0)
    predicted = predictions.sum(axis=0)
    metrics["per_label"] = [
        {"label": label, "support": int(n), "fp": int(p - t), "fn": int(n - t),
         "f1": float(2 * t / (n + p)) if n + p else 0.0}
        for label, n, p, t in zip(labels, support, predicted, tp)
    ]
    supported = [row["f1"] for row in metrics["per_label"] if row["support"]]
    metrics["macro_f1_supported_labels"] = float(np.mean(supported)) if supported else None
    return metrics


def run(args):
    import torch
    from transformers import set_seed

    data = args.data or locate_data()
    frames, frame, gold, labels = source_data(data, args.split, args.examples, args.limit, args.subset_seed)
    device = torch.device(args.device)
    set_seed(args.seed)
    excluded = set(frames["dev"].text) | set(frames["test"].text) | set(frame.text)
    demos = select_demos(frames["train"], excluded, labels, args.shots, args.demo_seed, args.reverse)
    chats = [messages(text, labels, args.instruction, demos) for text in frame.text]
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    start = time.perf_counter()
    tokenizer, model = load_model(args.model, device, args.adapter)
    setup_seconds = time.perf_counter() - start
    model.eval()
    start = time.perf_counter()
    responses = list(generate(
        tokenizer, model, chats, device, args.batch_size, args.max_new_tokens, args.sample,
    ))
    generation_seconds = time.perf_counter() - start
    parsed = [parse_labels(response, labels) for response in responses]
    valid = [item is not None for item in parsed]
    predictions = matrix(parsed, labels)
    metrics = score(gold, predictions, [not item for item in valid], labels)
    metrics.update(
        setup_seconds=setup_seconds, generation_seconds=generation_seconds,
        peak_gpu_mib=torch.cuda.max_memory_allocated(device) / 2**20 if device.type == "cuda" else None,
    )
    source = args.examples or data / f"{args.split}.tsv"
    local_revision = Path(args.model) / "source-revision.txt"
    revision = local_revision.read_text(encoding="utf-8").strip() if local_revision.is_file() else None
    result = {
        "config": vars(args) | {"data": str(data), "source_sha256": sha256(source),
                                "labels_sha256": sha256(data / "emotions.txt"),
                                "model_revision": revision or getattr(model.config, "_commit_hash", None)},
        "demo_ids": [demo["id"] for demo in demos],
        "metrics": metrics,
        "predictions": [
            {"id": identifier, "gold": [label for label, value in zip(labels, target) if value],
             "prediction": prediction, "raw_response": response}
            for identifier, target, prediction, response in zip(frame.id, gold, parsed, responses, strict=True)
        ],
    }
    result["config"] = {key: str(value) if isinstance(value, Path) else value
                        for key, value in result["config"].items()}
    write_json(args.out, result)
    print(f"{metrics['n']} examples | macro-F1 {metrics['macro_f1']:.4f} | invalid {metrics['invalid_rate']:.1%}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="dev")
    parser.add_argument("--examples", type=Path, help="Override the split with labeled JSONL")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--model", default=MODEL)
    parser.add_argument("--adapter", type=Path)
    parser.add_argument("--instruction", choices=list(INSTRUCTIONS), default="direct")
    parser.add_argument("--shots", type=int, default=0)
    parser.add_argument("--demo-seed", type=int, default=0)
    parser.add_argument("--reverse", action="store_true")
    parser.add_argument("--sample", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--subset-seed", type=int, help="Randomly select --limit rows using this seed")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--max-new-tokens", type=int, default=128)
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()
    if args.shots < 0 or min(args.batch_size, args.max_new_tokens) < 1 or (
        args.limit is not None and args.limit < 1
    ):
        parser.error("Use nonnegative shots and positive limits, batch size, and token budget")
    if args.subset_seed is not None and args.limit is None:
        parser.error("--subset-seed requires --limit")
    run(args)


if __name__ == "__main__":
    main()
