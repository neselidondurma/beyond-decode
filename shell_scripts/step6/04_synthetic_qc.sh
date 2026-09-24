#!/bin/bash
#SBATCH --job-name=step6_qc
#SBATCH --nodes=1
#SBATCH --array=0-23
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=03:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/step6/manifests

CONFIG="${1:-config/step6_synthetic.yaml}"

if [[ ! -f "results/step6/synthetic_audio_manifest.csv" ]]; then
    echo "MISSING: results/step6/synthetic_audio_manifest.csv -- run 03_aggregate_synthetic.sh first" >&2
    exit 1
fi

TASK_IDX=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
LOG="logs/step6_04_qc_shard${TASK_IDX}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Synthetic QC shard ${TASK_IDX}/${N_TASKS} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step6_synthetic_qc.py \
    --config "$CONFIG" \
    --num-shards "$N_TASKS" \
    --shard "$TASK_IDX" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Shard ${TASK_IDX} done"
