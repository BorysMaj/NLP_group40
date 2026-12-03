"""Transfer the Part 3 inputs and submit the workflow in one SSH connection."""

import argparse
from datetime import datetime, timezone
import hashlib
import io
import json
from pathlib import Path
import re
import shlex
import subprocess
import tarfile
import tempfile
import uuid


ROOT = Path(__file__).resolve().parents[1]
DATA_FILES = ("train.tsv", "dev.tsv", "test.tsv", "emotions.txt")
HOST = "snellius.surf.nl"


def project_files():
    tracked = subprocess.check_output(
        ["git", "-C", str(ROOT), "ls-files", "-z", "--", "part3", "tutorial1/part1/goemotions_pipeline.py"]
    )
    return [ROOT / path.decode("utf-8") for path in tracked.split(b"\0") if path]


def baseline_files(baselines, data):
    plan = baselines / "search_plan.json"
    selection = baselines / "selection.json"
    hashes = json.loads(plan.read_bytes())["data_hashes"]
    for split in ("train", "dev", "test"):
        if hashlib.sha256((data / f"{split}.tsv").read_bytes()).hexdigest() != hashes[split]:
            raise ValueError(f"{split}.tsv differs from the Part 2 experiment")
    selected = json.loads(selection.read_bytes())
    return [plan, selection, baselines / f"bpe_v{selected['BPE'][0]['vocab']}.json"] + [
        baselines / f"{fit['id']}.npz" for fits in selected.values() for fit in fits
    ]


def package(path, data, baselines, skip_baselines):
    sources = {item.relative_to(ROOT).as_posix(): item for item in project_files()}
    sources.update({f"data/{name}": data / name for name in DATA_FILES})
    if not skip_baselines:
        sources.update({
            f"part2/results/extended/{item.name}": item
            for item in baseline_files(baselines, data)
        })
    for name in ("part3/snellius/submit.sh", "part3/snellius/job.sh", "part3/snellius/workflow.py"):
        if name not in sources:
            raise ValueError(f"{name} must be present in the Git index")
    with tarfile.open(path, "w:gz", compresslevel=3) as bundle:
        for name, item in sorted(sources.items()):
            if not item.is_file() or item.is_symlink():
                raise ValueError(f"Expected a regular file at {item}")
            if name.endswith(".sh"):
                contents = item.read_bytes().replace(b"\r\n", b"\n")
                info = tarfile.TarInfo(name)
                info.size = len(contents)
                info.mode = 0o600
                bundle.addfile(info, io.BytesIO(contents))
            else:
                bundle.add(item, arcname=name, recursive=False)
    return len(sources)


def remote_command(run_id, account):
    args = shlex.join([account] if account else [])
    return (
        'set -eu; umask 077; base="$HOME/nlp_group40-part3"; '
        f'run="$base/{run_id}"; mkdir -p "$base"; mkdir "$run"; '
        'tar -xzf - -C "$run"; cd "$run"; '
        f'exec bash part3/snellius/submit.sh {args}'
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("username", nargs="?", help="Snellius username")
    parser.add_argument("--account", help="Slurm account, when using a non-default allocation")
    parser.add_argument("--data", type=Path, default=ROOT.parent / "data")
    parser.add_argument("--baselines", type=Path, default=ROOT / "part2" / "results" / "extended")
    parser.add_argument("--skip-baselines", action="store_true", help="Run without local Part 2 artifacts")
    parser.add_argument("--check", action="store_true", help="Build and validate the upload without connecting")
    args = parser.parse_args()
    username = args.username
    if not username and not args.check:
        username = input("Snellius username: ").strip()
    if username and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", username):
        parser.error("Use your Snellius username without @snellius.surf.nl")
    if not args.check and not username:
        parser.error("Enter your Snellius username")
    if args.account and not re.fullmatch(r"[a-zA-Z0-9][a-zA-Z0-9._-]*", args.account):
        parser.error("Invalid Slurm account name")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
    with tempfile.TemporaryDirectory(prefix="nlp1-snellius-") as directory:
        path = Path(directory) / "part3.tar.gz"
        try:
            count = package(path, args.data, args.baselines, args.skip_baselines)
        except (OSError, KeyError, ValueError, subprocess.CalledProcessError) as error:
            parser.exit(1, f"Could not prepare the upload: {error}\n")
        print(f"Prepared {count} files ({path.stat().st_size / 2**20:.1f} MiB).", flush=True)
        if args.check:
            return
        print(f"Run directory: ~/nlp_group40-part3/{run_id}", flush=True)
        print("Authenticate in this terminal when SSH prompts you.", flush=True)
        try:
            with path.open("rb") as stream:
                result = subprocess.run(
                    ["ssh", "-T", f"{username}@{HOST}", remote_command(run_id, args.account)],
                    stdin=stream,
                )
        except OSError as error:
            parser.exit(1, f"Could not start OpenSSH: {error}\n")
        if result.returncode:
            parser.exit(result.returncode, "SSH or Slurm submission failed. See the terminal output above.\n")


if __name__ == "__main__":
    main()
