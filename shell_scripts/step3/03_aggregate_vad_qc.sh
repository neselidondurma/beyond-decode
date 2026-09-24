#!/bin/bash
#SBATCH --job-name=step3_vad_qc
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

CONFIG="${1:-config/step3_vad.yaml}"
TARGET="results/step3/qc/file_summary.csv"
LOG="logs/step3_03_aggregate_vad_qc.log"

if [[ -f "$TARGET" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists (delete it to re-run)"
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Aggregating VAD QC from existing timelines (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step1_generate_vad_annotations.py --config "$CONFIG" --qc-only 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
