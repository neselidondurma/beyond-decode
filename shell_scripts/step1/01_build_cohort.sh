#!/bin/bash
#SBATCH --job-name=step1_cohort
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/step1

CONFIG="${1:-config/qc_values.yaml}"
TARGET="results/step1/cohort.csv"
LOG="logs/step1_01_build_cohort.log"

if [[ -f "$TARGET" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists (delete it to re-run)"
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Building cohort from $CONFIG (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step1_build_cohort.py \
    --config "$CONFIG" \
    --out-csv "$TARGET" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
