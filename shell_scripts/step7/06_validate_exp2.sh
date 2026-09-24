#!/bin/bash
#SBATCH --job-name=step7_validate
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
mkdir -p logs results/hubert/step7 reports/hubert/step7

CONFIG="${1:-config/step7_exp2.yaml}"
LOG="logs/step7_06_validate_exp2.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validating Experiment 2 (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step7_validate_exp2.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validation passed; report: results/hubert/step7/step7_validation_report.txt"
