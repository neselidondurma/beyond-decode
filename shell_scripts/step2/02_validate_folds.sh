#!/bin/bash
#SBATCH --job-name=step2_validate_folds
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
mkdir -p logs results/step2

CONFIG="${1:-config/folds.yaml}"
LOG="logs/step2_02_validate_folds.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validating frozen outer folds (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step2_validate_folds.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validation passed; report: results/step2/step2_validation_report.txt"
