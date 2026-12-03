#!/bin/bash -l
set -euo pipefail
umask 077

stage=$1
revision=7ae557604adf67be50417f59c2c2f167def9a775
cache="${PWD%/*}/shared"
mkdir -p "$cache"
environment="$cache/venv-pip-cu124-$(sha256sum part3/requirements.txt | cut -c1-16)"
model="$cache/qwen-$revision"
export HF_HOME="$cache/huggingface"
export HF_HUB_DISABLE_XET=1
export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

choose_python() {
    local stack
    if type module >/dev/null 2>&1; then
        for stack in 2025 2024 2023; do
            if module load "$stack" 2>/dev/null && module load Python/3.12 2>/dev/null; then
                printf '%s\n%s\n' "$stack" Python/3.12 > "$environment/python-modules"
                return
            fi
            module unload "$stack" 2>/dev/null || true
        done
        if module load 2023 2>/dev/null && module load Python/3.11.3-GCCcore-12.3.0 2>/dev/null; then
            printf '%s\n%s\n' 2023 Python/3.11.3-GCCcore-12.3.0 > "$environment/python-modules"
            return
        fi
    fi
    python3 -c 'import sys; assert (3, 10) <= sys.version_info[:2] <= (3, 13)'
    : > "$environment/python-modules"
}

load_python_modules() {
    if [[ -s "$environment/python-modules" ]]; then
        mapfile -t modules < "$environment/python-modules"
        module load "${modules[0]}"
        module load "${modules[1]}"
    fi
}

if [[ "$stage" == setup ]]; then
    exec 9>"$cache/setup.lock"
    flock 9
    mkdir -p "$environment"
    if [[ ! -f "$environment/ready" ]]; then
        choose_python
        python3 -m venv "$environment"
        python="$environment/bin/python"
        "$python" -m pip --isolated install --retries 2 --index-url https://pypi.org/simple --upgrade pip
        python_tag=$("$python" -c 'import sys; print(f"cp{sys.version_info.major}{sys.version_info.minor}")')
        torch_wheel="https://download.pytorch.org/whl/cu124/torch-2.6.0%2Bcu124-${python_tag}-${python_tag}-linux_x86_64.whl"
        "$python" -m pip --isolated install --retries 2 --index-url https://pypi.org/simple \
            --only-binary=:all: "$torch_wheel" -r part3/requirements.txt
        "$python" -m pip check
        touch "$environment/ready"
    fi
    load_python_modules
    if [[ ! -f "$model/source-revision.txt" ]]; then
        "$environment/bin/python" - "$model" "$revision" <<'PY'
import sys
from pathlib import Path
from huggingface_hub import snapshot_download

target, revision = sys.argv[1:]
snapshot_download(
    repo_id="Qwen/Qwen2.5-0.5B-Instruct", revision=revision, local_dir=target,
    allow_patterns=["*.json", "merges.txt", "model.safetensors"],
)
(Path(target) / "source-revision.txt").write_text(revision + "\n")
PY
    fi
    flock -u 9
    export HF_HUB_OFFLINE=1
    smoke=part3/results/setup-smoke
    "$environment/bin/python" -u part3/train_lora.py --model "$model" --train-limit 16 --dev-limit 4 \
        --batch-size 8 --accumulate 2 --out "$smoke/lora"
    "$environment/bin/python" -u part3/goemotions.py --model "$model" --adapter "$smoke/lora/adapter" \
        --limit 8 --batch-size 32 --out "$smoke/predictions.json"
    exit
fi

load_python_modules
export HF_HUB_OFFLINE=1
exec "$environment/bin/python" part3/snellius/workflow.py "$stage" --model "$model"
