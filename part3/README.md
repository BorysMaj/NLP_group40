# GoEmotions Part 3

## Launch the full run on Snellius

From `NLP_group40` on your laptop, run:

```powershell
python part3/launch_snellius.py
```

Enter your Snellius username and authenticate in that terminal. You can also pass your username after the script name. If SSH access requires the university network, connect through Eduroam or your university VPN first. Use `--account ACCOUNT` only if you need to choose a Slurm allocation other than your default.

The launcher transfers the tracked Part 3 files, the official GoEmotions splits, and the selected Part 2 baseline artifacts over one SSH connection. It prints a unique Snellius run directory and the submitted job IDs, then exits. The jobs continue without your terminal.

The setup job follows the environment steps in the [NLP1 Snellius guide](https://docs.google.com/document/d/18Ql8Hv-ibAGCTBvqmPVSaXBNNBSl1mtnpT8tIyoRPZM/edit). It creates a virtual environment, upgrades pip from PyPI, and installs the Part 3 requirements. It uses the official CUDA 12.4 PyTorch wheel for the loaded Python version and resolves its dependencies from PyPI. It also pins the Qwen snapshot and caches the environment and model for later runs. Slurm starts the dependent jobs automatically once setup has trained and loaded a tiny LoRA adapter on an A100.

Slurm runs the two rank-8 and rank-16 LoRA jobs and the prompt sweep, selects the final settings using dev macro-F1 and micro-F1, and repeats the winning rank with seeds 3 and 5. It then scores the official test set, compares against Part 2, runs the copy-paste stress test, and drafts paraphrases for review. The automation uses nine jobs including setup. Workplace annotation and paraphrase acceptance still require review.

The run directory contains `jobs.tsv`, `logs/`, and `part3/results/`. The final comparison is `part3/results/test/comparison.json`. Use the printed `squeue` command to see active jobs. If your clone lacks the local Part 2 artifacts, locate them with `--baselines PATH`, or use `--skip-baselines` to launch the LLM runs on their own. `--check` validates the upload locally without connecting.

After the jobs finish, run `python part3/download_snellius.py YOUR_USERNAME` on your laptop. It downloads the most recent run with a test comparison into `part3/results/snellius/`. Use `--run RUN_ID` to select an earlier run or `--adapter` to download only the selected seed-0 LoRA adapter for local evaluation.

## Manual runs

The group experiments use the official GoEmotions train, dev, and test files and all 28 labels. Start in the repository root with a Python environment that already has CUDA-enabled PyTorch if you are using a GPU. Install the other dependencies with `python -m pip install -r part3/requirements.txt`. Pass `--data PATH` if GoEmotions is outside the repository or its workspace parent. The data folder must contain `train.tsv`, `dev.tsv`, `test.tsv`, and `emotions.txt`.

The course notebooks and scripts document the AG News exercise. The commands below run the group's experiments. Outputs, local models, and adapters live under Git-ignored `part3/results/`.

## Smoke test

```powershell
python part3/goemotions.py --limit 8 --batch-size 4 --out part3/results/smoke/zero.json
python part3/goemotions.py --limit 8 --batch-size 4 --shots 3 --out part3/results/smoke/few.json
python part3/train_lora.py --train-limit 16 --dev-limit 4 --batch-size 1 --accumulate 4 --out part3/results/smoke/lora
python part3/goemotions.py --adapter part3/results/smoke/lora/adapter --limit 8 --out part3/results/smoke/lora-predictions.json
```

Use `--model PATH` consistently to use a local Qwen snapshot, and `--device cpu` for a CPU check. Smoke runs check the pipeline on a handful of examples. Use the complete official splits for reported in-domain scores.

## Tune on dev

Use the same Qwen2.5-0.5B-Instruct snapshot. Predictions are JSON arrays of unique label names, including `neutral` when expressed. The scorer records malformed, unknown-label, and duplicate-label output as invalid. Invalid outputs have no positive predictions for F1 and count as failures for exact match. A valid empty array has its own status.

| Study | Dev configurations |
|---|---|
| Zero-shot wording | `--instruction direct` and `--instruction evidence` with greedy decoding |
| Few-shot count | With the better dev wording, compare `--shots 2` and `--shots 4` |
| Few-shot choice and order | At four shots, vary `--demo-seed 1` and `--reverse` separately |
| Generation | Compare greedy with `--sample` (temperature 0.7, top-p 0.9) on the same few-shot prompt |
| LoRA | Rank 8 and 16 with alpha set to 2 × rank, one epoch, learning rate 2e-4, attention projections, and completion-only loss. Score each adapter with the direct zero-shot prompt. |

Use one output file or directory per configuration. Primary selection is dev macro-F1, with micro-F1 as the tie-breaker. Record invalid rate, demonstration IDs, generation time, and peak GPU memory. LoRA logs also include training time, trainable parameter count, and skipped examples that exceed the input budget. Repeat the chosen rank with seeds 3 and 5 if resources permit. A rank comparison at constant alpha/r also changes the number of trainable weights. For local screening, `--limit 48 --subset-seed 40` keeps the same random dev IDs across configurations.

For Snellius, submit from the repository root and set `PART3_VENV` to the environment directory on the cluster. Adjust the job time, partition, and batch size to the allocation and observed pilot throughput.

```bash
sbatch part3/run-part3.sh predict --split dev --out part3/results/dev/direct.json
sbatch part3/run-part3.sh train --rank 8 --out part3/results/train/r8-s0
sbatch part3/run-part3.sh predict --split dev --adapter part3/results/train/r8-s0/adapter --out part3/results/dev/r8-s0.json
```

Run the adapter prediction after its training job succeeds. For each dev-selected system, replace `--split dev` with `--split test` and use a new output file. Compare the completed runs by official comment ID and check the Part 2 input hashes before reusing its saved predictions.

```powershell
python part3/compare.py --baselines part2/results/extended --run Zero=part3/results/test/zero.json --run Few=part3/results/test/few.json --run LoRA=part3/results/test/lora.json --pair LoRA GRU --pair Few Zero --out part3/results/test/comparison.json
```

Repeat a `--run LoRA=PATH` argument for additional trained seeds. The paired bootstrap resamples comments across systems, averages the available fits, and conditions on the fitted models and fixed test split.

## Robustness

- **Constructed domain shift.** `ood-workplace.jsonl` contains 28 drafted workplace messages. The project notebook reports the exploratory results using a single assistant-authored reference in `ood-workplace-annotations.jsonl`. For an independent check, have two people annotate the original texts with the GoEmotions label list, each returning JSONL with an `id` and an array of `labels`. Run `python part3/robustness.py review-ood --source part3/ood-workplace.jsonl --first FIRST.jsonl --second SECOND.jsonl --out part3/results/ood` to measure exact agreement and create `adjudication.jsonl`. Resolve the remaining null labels, then run each selected system with `--examples PATH`. Report label support and treat the result as a small synthetic register shift.
- **Paraphrases.** Run `python part3/robustness.py prepare paraphrase --out part3/results/paraphrases`. This uses an instruction model to draft the rewrites. A separate reviewer checks `review.jsonl` for preserved meaning, emotion, and intensity. Record a boolean `accepted` and a brief reason on each row. Run `python part3/robustness.py finalize --review part3/results/paraphrases/review.jsonl --out part3/results/paraphrases` to create the matched sets and record the acceptance rate.
- **Copy-paste artifacts.** Run `python part3/robustness.py prepare artifact --out part3/results/artifact` to add fixed message delimiters around each official test comment. Predict on the two JSONL files with identical classifier settings and compare by ID with `python part3/robustness.py compare --original ORIGINAL_RUN.json --variant VARIANT_RUN.json --out COMPARISON.json`. This also works for the accepted paraphrase pairs.
- **Earlier-model robustness.** Evaluate BPE using `python part3/bpe_baseline.py --examples part3/results/artifact/original.jsonl part3/results/artifact/variant.jsonl --out part3/results/artifact/bpe`. The runner refits the previous setup from the saved tokenizer and dev-selected settings. It also accepts reviewed paraphrases or the annotated workplace examples.

Compare supported labels, scores, format errors, and qualitative failure cases. For the mitigation discussion, check whether disagreement between the two instruction wordings flags unreliable predictions. On reviewed dev examples, compare error among accepted outputs with the proportion covered. Pick the rule on dev before evaluating it on held-out examples.
