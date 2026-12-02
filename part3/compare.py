"""Compare Part 3 runs and cached Part 2 finalists on identical GoEmotions IDs."""

import argparse
import json
from pathlib import Path

import numpy as np

from goemotions import load_splits, locate_data, matrix, score, sha256, write_json


def load_run(path, ids, gold, labels):
    run = json.loads(path.read_text(encoding="utf-8"))
    rows = {row["id"]: row for row in run["predictions"]}
    if len(rows) != len(run["predictions"]) or set(rows) != set(ids):
        raise ValueError(f"{path} does not contain exactly the official comparison IDs")
    if not np.array_equal(matrix([rows[key]["gold"] for key in ids], labels), gold):
        raise ValueError(f"{path} has different gold labels")
    predictions = [rows[key]["prediction"] for key in ids]
    return matrix(predictions, labels), [row is None for row in predictions]


def load_baselines(results, data, split, shape):
    plan = json.loads((results / "search_plan.json").read_text(encoding="utf-8"))
    for name in ("train", "dev", "test"):
        if sha256(data / f"{name}.tsv") != plan["data_hashes"][name]:
            raise ValueError(f"The local {name} set differs from the Part 2 run")
    selected = json.loads((results / "selection.json").read_text(encoding="utf-8"))
    baselines = {}
    for system, fits in selected.items():
        baselines[system] = []
        for fit in fits:
            with np.load(results / f"{fit['id']}.npz") as cache:
                predictions = cache[split] >= fit["threshold"]
            if predictions.shape != shape:
                raise ValueError(f"Unexpected prediction shape for {fit['id']}")
            baselines[system].append((predictions, [False] * shape[0]))
    return baselines


def bootstrap(gold, left, right, samples, seed):
    rng = np.random.default_rng(seed)

    def mean_f1(predictions, index, truth):
        f1 = []
        support = truth.sum(0)
        for prediction in predictions:
            pred = prediction[index]
            numerator = 2 * (truth & pred).sum(0)
            denominator = support + pred.sum(0)
            f1.append(np.divide(numerator, denominator, where=denominator > 0,
                                out=np.zeros_like(numerator, dtype=float)).mean())
        return np.mean(f1)

    deltas = []
    for _ in range(samples):
        index = rng.integers(len(gold), size=len(gold))
        truth = gold[index]
        deltas.append(mean_f1(left, index, truth) - mean_f1(right, index, truth))
    lower, upper = np.quantile(deltas, [0.025, 0.975])
    return {"lower": float(lower), "upper": float(upper), "samples": samples}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path)
    parser.add_argument("--split", choices=["dev", "test"], default="test")
    parser.add_argument("--run", action="append", default=[], metavar="NAME=PATH",
                        help="Repeat a name for multiple fits of the same configuration")
    parser.add_argument("--baselines", type=Path, help="Part 2 extended results directory")
    parser.add_argument("--pair", nargs=2, action="append", default=[], metavar=("LEFT", "RIGHT"))
    parser.add_argument("--bootstrap", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=40)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    if args.bootstrap < 1:
        parser.error("--bootstrap must be positive")

    data = args.data or locate_data()
    frames, targets, labels = load_splits(data)
    ids, gold = frames[args.split].id.tolist(), targets[args.split].astype(bool)
    baselines = load_baselines(args.baselines, data, args.split, gold.shape) if args.baselines else {}
    runs = dict(baselines)
    for name_path in args.run:
        name, separator, path = name_path.partition("=")
        if not separator or not name or not path or name in baselines:
            parser.error("--run requires NAME=PATH and a name distinct from Part 2 baselines")
        runs.setdefault(name, []).append(load_run(Path(path), ids, gold, labels))
    if not runs or any(left not in runs or right not in runs for left, right in args.pair):
        parser.error("Provide at least one system and use its name in --pair")
    summary = {}
    measures = ("macro_f1", "micro_f1", "invalid_rate", "exact_match")
    for name, fits in runs.items():
        scores = [score(gold, prediction, invalid, labels) for prediction, invalid in fits]
        summary[name] = {"fits": len(scores), "mean": {
            metric: float(np.mean([row[metric] for row in scores])) for metric in measures
        }, "per_fit": scores}
    pairs = []
    for left, right in args.pair:
        pairs.append({
            "left": left, "right": right,
            "macro_f1_delta": summary[left]["mean"]["macro_f1"] - summary[right]["mean"]["macro_f1"],
            **bootstrap(gold, [fit[0] for fit in runs[left]], [fit[0] for fit in runs[right]],
                        args.bootstrap, args.seed),
        })
    write_json(args.out, {"split": args.split, "n": len(ids), "systems": summary, "comparisons": pairs})
    for name, stats in summary.items():
        print(f"{name}: macro-F1 {stats['mean']['macro_f1']:.4f}, micro-F1 {stats['mean']['micro_f1']:.4f}")


if __name__ == "__main__":
    main()
