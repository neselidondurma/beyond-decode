#!/bin/bash
#SBATCH --job-name=step11_lock
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=cpu-galvani
#SBATCH --mem=4G
#SBATCH --time=00:15:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/step11/lock reports/step11

CONFIG="${1:-config/step11_test.yaml}"
LOG="logs/step11_01_lock_manifest.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Writing the Step 11 pre-test lock manifest (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step11_lock_manifest.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Manifest written to results/step11/lock/test_lock_manifest.json -- FINAL_TEST not opened"
