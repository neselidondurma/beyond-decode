#!/bin/bash
#SBATCH --job-name=step9_directions
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step9 reports/hubert/step9

CONFIG="${1:-config/step9_exp3b.yaml}"
LOG="logs/step9_02_estimate_directions.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Estimating the Experiment 3B steering directions (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step9_estimate_directions.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Directions written to results/hubert/step9/directions/"
