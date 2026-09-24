#!/bin/bash
#SBATCH --job-name=step11_figures
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=cpu-galvani
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs reports/step11

CONFIG="${1:-config/step11_test.yaml}"
LOG="logs/step11_11_figures.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Making Step 11 test figures (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step11_figures.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: reports/step11/"
