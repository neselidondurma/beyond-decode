#!/bin/bash
#SBATCH --job-name=step7_score
#SBATCH --nodes=1
#SBATCH --array=0-47
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step7/shards

CONFIG="${1:-config/step7_exp2.yaml}"

if [[ ! -f "results/hubert/step7/step7_intervention_index.csv" ]]; then
    echo "MISSING: results/hubert/step7/step7_intervention_index.csv -- run 01_build_intervention_index.sh first" >&2
    exit 1
fi

TASK_IDX=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
LOG="logs/step7_02_score_shard${TASK_IDX}.log"

export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Scoring shard ${TASK_IDX}/${N_TASKS} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step7_score_interventions.py \
    --config "$CONFIG" \
    --num-shards "$N_TASKS" \
    --shard "$TASK_IDX" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Shard ${TASK_IDX} done; results under results/hubert/step7/shards/"
