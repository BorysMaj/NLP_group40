"""Refit the selected Part 2 BPE classifier and predict on external examples."""

import argparse
import json
from pathlib import Path

from sklearn.feature_extraction.text import CountVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.multiclass import OneVsRestClassifier
from tokenizers import Tokenizer

from goemotions import load_splits, locate_data, score, sha256, source_data, write_json


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--baselines", type=Path, default=Path("part2/results/extended"))
    parser.add_argument("--examples", type=Path, nargs="+", required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if len({path.stem for path in args.examples}) != len(args.examples):
        parser.error("Use a unique file name for each example set")

    data = args.data or locate_data()
    frames, targets, _ = load_splits(data)
    hashes = json.loads((args.baselines / "search_plan.json").read_text(encoding="utf-8"))["data_hashes"]
    if any(sha256(data / f"{split}.tsv") != hashes[split] for split in frames):
        raise ValueError("The local splits differ from the Part 2 run")
    selected = json.loads((args.baselines / "selection.json").read_text(encoding="utf-8"))["BPE"][0]
    tokenizer = Tokenizer.from_file(str(args.baselines / f"bpe_v{selected['vocab']}.json"))
    vectorizer = CountVectorizer(
        analyzer=lambda text: tokenizer.encode(text).tokens, vocabulary=tokenizer.get_vocab(), binary=True,
    )
    model = OneVsRestClassifier(LogisticRegression(
        solver="liblinear", C=selected["C"], max_iter=300, random_state=0,
    ))
    model.fit(vectorizer.transform(frames["train"].text), targets["train"])
    for path in args.examples:
        _, frame, gold, labels = source_data(data, "test", path, None)
        prediction = model.predict_proba(vectorizer.transform(frame.text)) >= selected["threshold"]
        rows = [
            {"id": identifier, "gold": [label for label, value in zip(labels, truth) if value],
             "prediction": [label for label, value in zip(labels, pred) if value]}
            for identifier, truth, pred in zip(frame.id, gold, prediction, strict=True)
        ]
        write_json(args.out / f"{path.stem}.json", {
            "config": {"baseline": selected, "source_sha256": sha256(path)},
            "metrics": score(gold, prediction, [False] * len(frame), labels),
            "predictions": rows,
        })


if __name__ == "__main__":
    main()
