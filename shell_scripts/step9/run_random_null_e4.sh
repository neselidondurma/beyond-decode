#!/bin/bash
#SBATCH --job-name=e4_random_null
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

BACKBONE="${1:-hubert}"
shift 1 2>/dev/null || true
EXTRA_ARGS=("$@")
LOG="logs/e4_random_null_${BACKBONE}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] E4 random-direction null, backbone ${BACKBONE} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/random_null_e4.py \
    --backbone "$BACKBONE" \
    ${EXTRA_ARGS[@]+"${EXTRA_ARGS[@]}"} 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done; results/random_direction_null/e4/${BACKBONE}/"
