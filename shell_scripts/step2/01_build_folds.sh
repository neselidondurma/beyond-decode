#!/bin/bash
#SBATCH --job-name=step2_build_folds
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
mkdir -p logs results/step2

CONFIG="${1:-config/folds.yaml}"
TARGET="results/step2/folds_fixed.csv"
LOG="logs/step2_01_build_folds.log"

if [[ -f "$TARGET" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists -- the folds are frozen"
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Building fixed outer folds into $TARGET (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step2_build_folds.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
