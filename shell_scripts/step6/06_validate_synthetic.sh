#!/bin/bash
#SBATCH --job-name=step6_validate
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
mkdir -p logs results/step6 reports/step6

CONFIG="${1:-config/step6_synthetic.yaml}"
LOG="logs/step6_06_validate.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validating Step 6 (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step6_validate_synthetic.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: results/step6/step6_validation_report.txt"
