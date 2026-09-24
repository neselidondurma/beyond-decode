#!/bin/bash
#SBATCH --job-name=step9_validate
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step9 reports/hubert/step9

CONFIG="${1:-config/step9_exp3b.yaml}"
LOG="logs/step9_07_validate_and_report.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validating and reporting Experiment 3B (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step9_validate_and_report.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done; results/hubert/step9/step9_validation_report.txt, reports/hubert/step9/exp3b_report.txt (+ .tex)"
