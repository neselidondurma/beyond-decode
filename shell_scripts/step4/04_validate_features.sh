#!/bin/bash
#SBATCH --job-name=step4_validate
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=8G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step4

CONFIG="${1:-config/step4_features.yaml}"
LOG="logs/step4_04_validate_features.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validating the Step 4 feature tree (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step4_validate_features.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validation passed; report: results/hubert/step4/step4_validation_report.txt"
