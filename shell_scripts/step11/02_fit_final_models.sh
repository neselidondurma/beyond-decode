#!/bin/bash
#SBATCH --job-name=step11_fit_final
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/step11/models results/step11/directions

CONFIG="${1:-config/step11_test.yaml}"
LOG="logs/step11_02_fit_final_models.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Fitting Step 11's final DEV-only models (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step11_fit_final_models.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Final models written to results/step11/models/, results/step11/directions/"
