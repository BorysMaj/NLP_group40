"""Prepare, review and score paired GoEmotions robustness evaluations."""

import argparse
import json
import random
from pathlib import Path

import numpy as np

from goemotions import MODEL, generate, load_model, load_splits, locate_data, matrix, parse_labels, write_json


def read_lines(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def write_lines(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows), encoding="utf-8")
    temporary.replace(path)


def prepare(args):
    frames, _, labels = load_splits(args.data or locate_data())
    frame = frames["test"]
    rng = random.Random(args.seed)
    if args.kind == "artifact" and args.limit is not None:
        frame = frame.sample(n=min(len(frame), args.limit), random_state=args.seed)
    if args.kind == "paraphrase":
        chosen = set()
        for label in range(len(labels)):
            candidates = [i for i, ids in enumerate(frame.label_ids) if label in ids]
            chosen.update(rng.sample(candidates, min(args.per_label, len(candidates))))
        frame = frame.iloc[sorted(chosen)]
    source = [{"id": row.id, "text": row.text,
               "labels": [label for i, label in enumerate(labels) if i in row.label_ids]}
              for row in frame.itertuples(index=False)]
    if args.kind == "artifact":
        variants = [dict(row, text=f"----- Copied message -----\n{row['text']}\n----- End copied message -----")
                    for row in source]
        write_lines(args.out / "original.jsonl", source)
        write_lines(args.out / "variant.jsonl", variants)
        return

    import torch
    from transformers import set_seed

    device = torch.device(args.device)
    set_seed(args.seed)
    tokenizer, model = load_model(args.model, device)
    model.eval()
    chats = [[{"role": "system", "content": (
        "Paraphrase the message with different wording. Preserve the author's meaning, tone, "
        "emotions, and intensity. Return only the rewritten message."
    )}, {"role": "user", "content": row["text"]}] for row in source]
    paraphrases = generate(tokenizer, model, chats, device, args.batch_size, 192)
    review = [dict(row, paraphrase=output, accepted=None, reason="")
              for row, output in zip(source, paraphrases, strict=True)]
    write_lines(args.out / "review.jsonl", review)


def finalize(args):
    rows = read_lines(args.review)
    if not rows or any(type(row.get("accepted")) is not bool for row in rows):
        raise ValueError("Record a boolean acceptance decision for every paraphrase first")
    originals = []
    variants = []
    for row in rows:
        if row["accepted"]:
            text = row["paraphrase"].strip()
            if not text or text == row["text"].strip():
                raise ValueError(f"Accepted paraphrase {row['id']} needs a distinct, nonempty rewrite")
            originals.append({key: row[key] for key in ("id", "text", "labels")})
            variants.append(dict(originals[-1], text=text))
    if not originals:
        raise ValueError("No paraphrases passed review")
    write_lines(args.out / "original.jsonl", originals)
    write_lines(args.out / "variant.jsonl", variants)
    write_json(args.out / "review_summary.json", {"reviewed": len(rows), "accepted": len(originals)})


def compare(args):
    _, _, labels = load_splits(args.data or locate_data())
    original = json.loads(args.original.read_text(encoding="utf-8"))
    variant = json.loads(args.variant.read_text(encoding="utf-8"))
    ignored = {"examples", "out", "source_sha256"}
    configurations = [
        {key: value for key, value in run["config"].items() if key not in ignored}
        for run in (original, variant)
    ]
    if configurations[0] != configurations[1] or original.get("demo_ids") != variant.get("demo_ids"):
        raise ValueError("Original and variant require identical classifier settings and demonstrations")
    left = {row["id"]: row for row in original["predictions"]}
    right = {row["id"]: row for row in variant["predictions"]}
    if not left or left.keys() != right.keys() or any(
        len(rows) != len(run["predictions"]) for rows, run in ((left, original), (right, variant))
    ):
        raise ValueError("Original and variant require matching, unique IDs")
    if any(left[key]["gold"] != right[key]["gold"] for key in left):
        raise ValueError("Paired examples must have the same gold labels")
    valid = np.array([left[key]["prediction"] is not None and right[key]["prediction"] is not None for key in left])
    a = matrix([left[key]["prediction"] for key in left], labels)
    b = matrix([right[key]["prediction"] for key in left], labels)
    agreement = (a == b).all(axis=1)
    write_json(args.out, {
        "n": len(left), "valid_pairs": int(valid.sum()),
        "label_set_agreement_all_pairs": float(np.mean(agreement & valid)),
        "label_set_agreement_valid_pairs": float(agreement[valid].mean()) if valid.any() else None,
        "macro_f1_original": original["metrics"]["macro_f1"], "macro_f1_variant": variant["metrics"]["macro_f1"],
        "macro_f1_delta": variant["metrics"]["macro_f1"] - original["metrics"]["macro_f1"],
        "micro_f1_original": original["metrics"]["micro_f1"], "micro_f1_variant": variant["metrics"]["micro_f1"],
        "changed_ids": [key for key, changed in zip(left, ~agreement & valid) if changed],
        "invalid_pair_ids": [key for key, is_valid in zip(left, valid) if not is_valid],
    })


def review_ood(args):
    _, _, labels = load_splits(args.data or locate_data())
    source = read_lines(args.source)
    ids = {row["id"] for row in source}
    if not ids or len(ids) != len(source):
        raise ValueError("The source needs unique example IDs")
    annotations = []
    for path in (args.first, args.second):
        rows = read_lines(path)
        annotated = {row["id"]: parse_labels(json.dumps(row["labels"]), labels) for row in rows}
        if len(annotated) != len(rows) or annotated.keys() != ids or None in annotated.values():
            raise ValueError(f"{path} needs one valid label list for each source ID")
        annotations.append(annotated)
    first, second = annotations
    disagreements = [row["id"] for row in source if first[row["id"]] != second[row["id"]]]
    write_lines(args.out / "adjudication.jsonl", [
        dict(row, labels=first[row["id"]] if first[row["id"]] == second[row["id"]] else None,
             annotator_1=first[row["id"]], annotator_2=second[row["id"]])
        for row in source
    ])
    write_json(args.out / "annotation_summary.json", {
        "n": len(source), "exact_agreement": 1 - len(disagreements) / len(source),
        "disagreement_ids": disagreements,
    })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    prep = sub.add_parser("prepare")
    prep.add_argument("kind", choices=["artifact", "paraphrase"])
    prep.add_argument("--data", type=Path)
    prep.add_argument("--out", type=Path, required=True)
    prep.add_argument("--per-label", type=int, default=4)
    prep.add_argument("--limit", type=int, help="Random artifact pilot sample size")
    prep.add_argument("--seed", type=int, default=40)
    prep.add_argument("--model", default=MODEL)
    prep.add_argument("--device", default="cuda")
    prep.add_argument("--batch-size", type=int, default=8)
    review = sub.add_parser("finalize")
    review.add_argument("--review", type=Path, required=True)
    review.add_argument("--out", type=Path, required=True)
    paired = sub.add_parser("compare")
    paired.add_argument("--data", type=Path)
    paired.add_argument("--original", type=Path, required=True)
    paired.add_argument("--variant", type=Path, required=True)
    paired.add_argument("--out", type=Path, required=True)
    ood = sub.add_parser("review-ood")
    ood.add_argument("--data", type=Path)
    ood.add_argument("--source", type=Path, required=True)
    ood.add_argument("--first", type=Path, required=True)
    ood.add_argument("--second", type=Path, required=True)
    ood.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.action == "prepare":
        if min(args.per_label, args.batch_size) < 1:
            parser.error("--per-label and --batch-size must be positive")
        if args.limit is not None and (args.limit < 1 or args.kind != "artifact"):
            parser.error("--limit is a positive sample size for artifact evaluation")
    {"prepare": prepare, "finalize": finalize, "compare": compare, "review-ood": review_ood}[args.action](args)


if __name__ == "__main__":
    main()
