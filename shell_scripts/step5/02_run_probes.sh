#!/bin/bash
#SBATCH --job-name=step5_probe
#SBATCH --nodes=1
#SBATCH --array=0-9
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step5/shards

CONFIG="${1:-config/step5_probing.yaml}"
CONFIG_TAG="$(basename "$CONFIG" .yaml)"
[ "$CONFIG_TAG" = "step5_probing" ] && CONFIG_TAG=""

TASK_IDX=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
LOG="logs/step5_02_probe_shard${TASK_IDX}${CONFIG_TAG:+_$CONFIG_TAG}.log"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export LOKY_MAX_CPU_COUNT="${SLURM_CPUS_PER_TASK:-4}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Probing shard ${TASK_IDX}/${N_TASKS} (host $(hostname), job ${SLURM_JOB_ID:-manual}, ${LOKY_MAX_CPU_COUNT} cpus)"

python -u src/step5_run_probes.py \
    --config "$CONFIG" \
    --num-shards "$N_TASKS" \
    --shard "$TASK_IDX" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Shard ${TASK_IDX} done; results under results/hubert/step5/shards/"
