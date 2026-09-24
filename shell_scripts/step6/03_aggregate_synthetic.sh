#!/bin/bash
#SBATCH --job-name=step6_aggregate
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
mkdir -p logs results/step6

CONFIG="${1:-config/step6_synthetic.yaml}"
TARGET="results/step6/synthetic_audio_manifest.csv"
LOG="logs/step6_03_aggregate_synthetic.log"

if [[ -f "$TARGET" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists (delete it to re-run)"
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Aggregating synthetic manifests (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step6_aggregate_synthetic.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
