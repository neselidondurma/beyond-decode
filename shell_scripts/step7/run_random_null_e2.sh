#!/bin/bash
#SBATCH --job-name=e2_random_null
#SBATCH --nodes=1
#SBATCH --array=0-7
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu-galvani,bethge
#SBATCH --mem=24G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/random_direction_null

CONFIG="${1:-config/step7_exp2.yaml}"
BACKBONE="${2:-hubert}"
shift 2 2>/dev/null || true
EXTRA_ARGS=("$@")

TASK_IDX=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
LOG="logs/e2_random_null_${BACKBONE}_shard${TASK_IDX}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] E2 random-direction null, backbone ${BACKBONE}, shard ${TASK_IDX}/${N_TASKS} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step7_random_null_e2.py \
    --config "$CONFIG" \
    --backbone "$BACKBONE" \
    --num-shards "$N_TASKS" \
    --shard "$TASK_IDX" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] shard ${TASK_IDX} done; results/random_direction_null/e2/${BACKBONE}/per_unit/"
