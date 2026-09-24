#!/bin/bash
#SBATCH --job-name=step8_validate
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
mkdir -p logs results/hubert/step8 reports/hubert/step8

CONFIG="${1:-config/step8_exp3a.yaml}"
LOG="logs/step8_06_validate_geometry.log"

python -u src/step8_validate_geometry.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validation passed; report: results/hubert/step8/step8_validation_report.txt"
