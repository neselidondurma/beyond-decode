#!/bin/bash
#SBATCH --job-name=step3_validate_sil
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
mkdir -p logs results/step3

CONFIG="${1:-config/sil_streams.yaml}"
LOG="logs/step3_10_validate_sil.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validating SIL corpus (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step3_validate_sil.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validation passed; report: results/step3/step3_sil_validation_report.txt"
