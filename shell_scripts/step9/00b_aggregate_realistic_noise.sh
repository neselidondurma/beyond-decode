#!/bin/bash
#SBATCH --job-name=step9_calibrate_noise_agg
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs

CONFIG="${1:-config/step9_exp3b.yaml}"
LOG="logs/step9_calibrate_noise_agg.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] realistic-noise calibration aggregation (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step9_aggregate_realistic_noise.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] done; results/hubert/step9/step9_realistic_noise_percentiles.csv"
