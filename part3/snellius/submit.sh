#!/usr/bin/env bash
set -Eeuo pipefail
umask 077

account=()
if [[ -n "${1:-}" ]]; then
    account=(--account="$1")
fi

mkdir -p logs
if [[ -s jobs.tsv ]]; then
    echo "This run directory already has a Slurm submission in jobs.tsv." >&2
    exit 1
fi
submitted=()

cancel_partial_submission() {
    if (("${#submitted[@]}" > 0)); then
        if scancel "${submitted[@]}"; then
            printf 'Requested cancellation of partially submitted jobs: %s\n' "${submitted[*]}" >&2
        else
            printf 'Could not cancel these jobs automatically: %s\n' "${submitted[*]}" >&2
        fi
    fi
}
trap cancel_partial_submission ERR

submit() {
    local stage=$1 time=$2 dependency=$3 result
    local depends=()
    if [[ -n "$dependency" ]]; then
        depends=(--dependency="afterok:$dependency" --kill-on-invalid-dep=yes)
    fi
    if ! result=$(sbatch --parsable "${account[@]}" "${depends[@]}" \
        --partition=gpu_a100 --nodes=1 --ntasks=1 --gpus=1 --cpus-per-task=4 --mem=24G \
        --job-name="nlp3-$stage" --time="$time" \
        --output="$PWD/logs/$stage-%j.log" --chdir="$PWD" \
        part3/snellius/job.sh "$stage"); then
        return 1
    fi
    job_id=${result%%;*}
    [[ "$job_id" =~ ^[0-9]+$ ]]
    submitted+=("$job_id")
    printf '%s\t%s\n' "$stage" "$job_id" >> jobs.tsv
    printf '%-16s %s\n' "$stage" "$job_id"
}

submit setup 00:45:00 ""
setup=$job_id
submit zero 00:45:00 "$setup"
zero=$job_id
submit few 02:30:00 "$zero"
few=$job_id
submit rank8 03:00:00 "$setup"
rank8=$job_id
submit rank16 03:00:00 "$setup"
rank16=$job_id
submit repeat3 03:00:00 "$rank8:$rank16"
repeat3=$job_id
submit repeat5 03:00:00 "$rank8:$rank16"
repeat5=$job_id
submit test 02:30:00 "$few:$repeat3:$repeat5"
test_job=$job_id
submit robustness 03:00:00 "$test_job"
trap - ERR

printf '\nResults: %s/part3/results\nLogs: %s/logs\n' "$PWD" "$PWD"
(IFS=,; printf 'Active jobs: squeue -j %s\nJob history: sacct -j %s\n' "${submitted[*]}" "${submitted[*]}")
