#!/bin/bash
#SBATCH --job-name=step11_validate
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=cpu-galvani
#SBATCH --mem=8G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/step11

CONFIG="${1:-config/step11_test.yaml}"
LOG="logs/step11_12_validate_and_report.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Running the Step 11 validation gate (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step11_validate_and_report.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: results/step11/step11_validation_report.txt (only if PASS)"
