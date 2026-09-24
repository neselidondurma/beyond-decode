#!/bin/bash
#SBATCH --job-name=e3_random_null_flip
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu-galvani,bethge
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs

BACKBONE="${1:?usage: run_random_null_e3_flip_table.sh <backbone label under results/step9_random_null_only/>}"
LOG="logs/e3_random_null_flip_${BACKBONE}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] E3B flip-rate random-null table, backbone ${BACKBONE} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step9_random_null_e3_flip_table.py --backbone "$BACKBONE" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done; results/random_direction_null/e3/${BACKBONE}/e3_random_null_flip_stats.csv"
