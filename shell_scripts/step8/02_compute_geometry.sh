#!/bin/bash
#SBATCH --job-name=step8_geometry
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
mkdir -p logs results/hubert/step8/shards results/hubert/step8/displacements

CONFIG="${1:-config/step8_exp3a.yaml}"

if [[ ! -f "results/hubert/step8/step8_geometry_index.csv" ]]; then
    echo "MISSING: results/hubert/step8/step8_geometry_index.csv -- run 01_build_geometry_index.sh first" >&2
    exit 1
fi

TASK_IDX=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
LOG="logs/step8_02_geometry_shard${TASK_IDX}.log"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Geometry shard ${TASK_IDX}/${N_TASKS} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step8_compute_geometry.py \
    --config "$CONFIG" \
    --num-shards "$N_TASKS" \
    --shard "$TASK_IDX" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Shard ${TASK_IDX} done; results under results/hubert/step8/shards/"
