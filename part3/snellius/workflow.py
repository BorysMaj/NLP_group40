"""Run named stages of the full GoEmotions experiment inside Slurm jobs."""

import argparse
import json
from pathlib import Path
import subprocess
import sys


RESULTS = Path("part3/results")
BASELINES = Path("part2/results/extended")
ZERO = {"zero-direct": ["--instruction", "direct"], "zero-evidence": ["--instruction", "evidence"]}
FEW = {
    "few-2": ["--shots", "2"],
    "few-4": ["--shots", "4"],
    "few-4-choice": ["--shots", "4", "--demo-seed", "1"],
    "few-4-reverse": ["--shots", "4", "--reverse"],
    "few-4-sample": ["--shots", "4", "--sample"],
}
RANK = {"rank8": 8, "rank16": 16}
REPEAT = {"repeat3": 3, "repeat5": 5}


def run(script, *args):
    command = [sys.executable, "-u", f"part3/{script}.py", *map(str, args)]
    print(subprocess.list2cmdline(command), flush=True)
    subprocess.run(command, check=True)


def predict(model, name, split, *options, directory=None):
    directory = directory or (RESULTS / split)
    run("goemotions", "--model", model, "--split", split, "--batch-size", 32,
        "--out", directory / f"{name}.json", *options)


def best(candidates):
    def score(candidate):
        metrics = json.loads((RESULTS / "dev" / f"{candidate}.json").read_bytes())["metrics"]
        return metrics["macro_f1"], metrics["micro_f1"]

    return max(candidates, key=score)


def adapter(rank, seed):
    return RESULTS / "train" / f"r{rank}-s{seed}" / "adapter"


def fit(model, rank, seed):
    path = adapter(rank, seed)
    run("train_lora", "--model", model, "--rank", rank, "--seed", seed,
        "--batch-size", 8, "--accumulate", 2, "--out", path.parent)
    predict(model, f"r{rank}-s{seed}", "dev", "--adapter", path)


def selected():
    return best(ZERO), best(FEW), int(best(["r8-s0", "r16-s0"]).split("-")[0][1:])


def test(model):
    zero, few, rank = selected()
    predict(model, "zero", "test", *ZERO[zero])
    predict(model, "few", "test", *ZERO[zero], *FEW[few])
    for seed in (0, *REPEAT.values()):
        predict(model, f"lora-s{seed}", "test", "--adapter", adapter(rank, seed))
    comparison = ["--baselines", BASELINES, "--pair", "LoRA", "GRU"] if BASELINES.is_dir() else []
    run("compare", *comparison, "--pair", "Few", "Zero",
        "--run", "Zero=part3/results/test/zero.json", "--run", "Few=part3/results/test/few.json",
        *(arg for seed in (0, *REPEAT.values())
          for arg in ("--run", f"LoRA=part3/results/test/lora-s{seed}.json")),
        "--out", RESULTS / "test" / "comparison.json")
    (RESULTS / "selection.json").write_text(json.dumps({
        "zero": zero, "few": few, "rank": rank, "lora_seeds": [0, *REPEAT.values()],
    }, indent=2) + "\n", encoding="utf-8")


def robustness(model):
    zero, few, rank = selected()
    lora = f"r{rank}-s0"
    settings = {zero: ZERO[zero], few: [*ZERO[zero], *FEW[few]], lora: ["--adapter", adapter(rank, 0)]}
    finalist = best(settings)
    directory = RESULTS / "artifact"
    run("robustness", "prepare", "artifact", "--out", directory)
    examples = [directory / f"{name}.jsonl" for name in ("original", "variant")]
    for example in examples:
        predict(model, example.stem, "test", *settings[finalist], "--examples", example,
                directory=directory / "llm")
    systems = ["llm"]
    if BASELINES.is_dir():
        run("bpe_baseline", "--examples", *examples, "--out", directory / "bpe")
        systems.append("bpe")
    for system in systems:
        pair = directory / system
        run("robustness", "compare", "--original", pair / "original.json",
            "--variant", pair / "variant.json", "--out", pair / "comparison.json")
    run("robustness", "prepare", "paraphrase", "--model", model, "--batch-size", 16,
        "--out", RESULTS / "paraphrases")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["zero", "few", *RANK, *REPEAT, "test", "robustness"])
    parser.add_argument("--model", type=Path, required=True)
    args = parser.parse_args()
    stage, model = args.stage, args.model
    if stage == "zero":
        for name, options in ZERO.items():
            predict(model, name, "dev", *options)
    elif stage == "few":
        wording = ZERO[best(ZERO)]
        for name, options in FEW.items():
            predict(model, name, "dev", *wording, *options)
    elif stage in RANK:
        fit(model, RANK[stage], 0)
    elif stage in REPEAT:
        rank = int(best(["r8-s0", "r16-s0"]).split("-")[0][1:])
        fit(model, rank, REPEAT[stage])
    elif stage == "test":
        test(model)
    else:
        robustness(model)


if __name__ == "__main__":
    main()
