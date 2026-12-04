"""Download the completed Part 3 metrics and logs over one SSH connection."""

import argparse
from pathlib import Path, PurePosixPath
import re
import shlex
import subprocess
import tarfile
import tempfile

from launch_snellius import HOST, ROOT


RUN_ID = re.compile(r"20\d{6}-\d{6}-[a-f0-9]{8}")


def remote_command(run, adapter_only=False):
    select = (
        f"runs=({shlex.quote(run)})" if run else
        'shopt -s nullglob; runs=(20??????-??????-????????)'
    )
    files = """rank=$(python3 -c 'import json, sys; print(json.load(open(sys.argv[1]))["rank"])' "$run/part3/results/selection.json")
    [[ "$rank" =~ ^[0-9]+$ ]]
    files=("$run/part3/results/train/r${rank}-s0/adapter")
    [[ -s "${files[0]}/adapter_model.safetensors" ]]""" if adapter_only else """files=("$run/jobs.tsv" "$run/logs")
    for path in selection.json dev test artifact/llm artifact/bpe paraphrases/review.jsonl; do
        if [[ -e "$run/part3/results/$path" ]]; then
            files+=("$run/part3/results/$path")
        fi
    done
    for path in "$run"/part3/results/train/*/training.json; do
        if [[ -f "$path" ]]; then
            files+=("$path")
        fi
    done"""
    return f"""set -eu
cd "$HOME/nlp_group40-part3"
{select}
for ((index=${{#runs[@]}}-1; index>=0; index--)); do
    run=${{runs[index]}}
    [[ -s "$run/part3/results/test/comparison.json" ]] || continue
    {files}
    printf 'Downloading %s from Snellius.\\n' "$run" >&2
    exec tar -czf - "${{files[@]}}"
done
echo "No completed Part 3 test comparison was found." >&2
exit 1
"""


def unpack(archive, destination, adapter_only=False):
    with tarfile.open(archive, "r:gz") as bundle:
        members = bundle.getmembers()
        names = [PurePosixPath(member.name) for member in members]
        run_ids = {name.parts[0] for name in names if name.parts}
        if len(run_ids) != 1 or not RUN_ID.fullmatch(next(iter(run_ids))):
            raise ValueError("The archive does not contain one recognized run directory")
        run = next(iter(run_ids))
        if adapter_only:
            weights = [name for member, name in zip(members, names, strict=True)
                       if member.isfile() and re.fullmatch(
                           rf"{run}/part3/results/train/r[0-9]+-s0/adapter/adapter_model\.safetensors",
                           name.as_posix(),
                       )]
            if len(weights) != 1:
                raise ValueError("The archive does not contain one selected adapter")
            entry = weights[0].parent
        else:
            expected = f"{run}/part3/results/test/comparison.json"
            if not any(member.name == expected and member.isfile() for member in members):
                raise ValueError("The archive does not contain the completed test comparison")
            entry = PurePosixPath(run)
        for member, name in zip(members, names, strict=True):
            valid = (
                name.parts[1:2] == ("logs",)
                or name.parts[1:] == ("jobs.tsv",)
                or name.parts[1:3] == ("part3", "results")
            )
            if adapter_only:
                valid = name.is_relative_to(entry)
            if (not valid or name.is_absolute() or ".." in name.parts or "\\" in member.name
                    or not (member.isfile() or member.isdir())):
                raise ValueError(f"Unexpected archive entry: {member.name}")
        with tempfile.TemporaryDirectory(prefix="extract-", dir=destination) as staging:
            bundle.extractall(staging, filter="data")
            target = destination.joinpath(*entry.parts)
            if target.exists():
                raise FileExistsError(f"Results already downloaded to {target}")
            target.parent.mkdir(parents=True, exist_ok=True)
            Path(staging).joinpath(*entry.parts).rename(target)
    return target


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username", help="Snellius username")
    parser.add_argument("--run", help="Run directory name. Defaults to the latest with a test comparison.")
    parser.add_argument("--adapter", action="store_true", help="Download only the selected seed-0 LoRA adapter")
    args = parser.parse_args()
    if not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.username):
        parser.error("Use your Snellius username without @snellius.surf.nl")
    if args.run and not RUN_ID.fullmatch(args.run):
        parser.error("Use the run directory name printed by the launcher")
    destination = ROOT / "part3" / "results" / "snellius"
    destination.mkdir(parents=True, exist_ok=True)
    print("Authenticate when SSH prompts you.", flush=True)
    try:
        with tempfile.TemporaryDirectory(prefix="download-", dir=destination) as temporary:
            archive = Path(temporary) / "results.tar.gz"
            with archive.open("wb") as stream:
                subprocess.run(
                    ["ssh", "-T", f"{args.username}@{HOST}",
                     "bash -c " + shlex.quote(remote_command(args.run, args.adapter))],
                    stdout=stream, check=True,
                )
            target = unpack(archive, destination, args.adapter)
    except (OSError, ValueError, tarfile.TarError, subprocess.CalledProcessError) as error:
        parser.exit(1, f"Could not download the results: {error}\n")
    print(f"Downloaded to {target}")


if __name__ == "__main__":
    main()
