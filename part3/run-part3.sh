#!/usr/bin/env bash
#SBATCH --time=02:00:00
#SBATCH --partition=gpu_a100
#SBATCH --nodes=1
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus=1

set -euo pipefail

cd "${SLURM_SUBMIT_DIR:-$PWD}"
if [[ -n "${PART3_VENV:-}" ]]; then
    source "$PART3_VENV/bin/activate"
fi

command="${1:-}"
if [[ -z "$command" ]]; then
    echo "Use predict, train, or paraphrase followed by runner arguments" >&2
    exit 2
fi
shift
case "$command" in
    predict) runner=part3/goemotions.py ;;
    train) runner=part3/train_lora.py ;;
    paraphrase) runner=part3/robustness.py; set -- prepare paraphrase "$@" ;;
    *) echo "Unknown runner: $command" >&2; exit 2 ;;
esac
exec python "$runner" "$@"
