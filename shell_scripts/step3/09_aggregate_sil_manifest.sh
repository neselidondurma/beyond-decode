#!/bin/bash
#SBATCH --job-name=step3_sil_manifest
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
mkdir -p logs results/step3

CONFIG="${1:-config/sil_streams.yaml}"
TARGET="results/step3/sil_chunks_manifest.csv"
LOG="logs/step3_09_aggregate_sil_manifest.log"

if [[ -f "$TARGET" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists (delete it to re-run)"
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Aggregating SIL manifest into $TARGET (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step3_aggregate_sil.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
