#!/bin/bash
#SBATCH --job-name=step3_pat_extract
#SBATCH --nodes=1
#SBATCH --array=0-11
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=8G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/step3/manifests

CONFIG="${1:-config/pat_streams.yaml}"

TASK_IDX=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
LOG="logs/step3_04_extract_pat_shard${TASK_IDX}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] PAT extraction shard ${TASK_IDX}/${N_TASKS} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step3_extract_pat_chunks.py \
    --config "$CONFIG" \
    --num-shards "$N_TASKS" \
    --shard "$TASK_IDX" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Shard ${TASK_IDX} done"
