#!/bin/bash
#SBATCH --job-name=step1_validate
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
mkdir -p logs results/qc

CONFIG="${1:-config/qc_values.yaml}"
LOG="logs/step1_05_validate_qc.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validating Step 1 outputs (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step1_validate_qc.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validation passed; report: results/qc/step1_validation_report.txt"
