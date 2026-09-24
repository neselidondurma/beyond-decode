#!/bin/bash
#SBATCH --job-name=step11_test_index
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
LOG="logs/step11_03_build_test_index.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Building the Step 11 FINAL_TEST index (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step11_build_test_index.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Index written to results/step11/step11_test_index.csv -- FINAL_TEST now opened"
