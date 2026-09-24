#!/bin/bash
#SBATCH --job-name=e2_random_null_agg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu-galvani,bethge
#SBATCH --mem=32G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/random_direction_null

CONFIG="${1:-config/step7_exp2.yaml}"
BACKBONE="${2:-hubert}"
LOG="logs/e2_random_null_${BACKBONE}_aggregate.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] E2 random-null aggregation, backbone ${BACKBONE} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step7_random_null_e2.py \
    --config "$CONFIG" \
    --backbone "$BACKBONE" \
    --aggregate 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done; results/random_direction_null/e2/${BACKBONE}/e2_random_null_stats.csv"
