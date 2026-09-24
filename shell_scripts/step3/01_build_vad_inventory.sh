#!/bin/bash
#SBATCH --job-name=step3_inventory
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

CONFIG="${1:-config/pat_streams.yaml}"
TARGET="results/step3/inventory.csv"
LOG="logs/step3_01_build_vad_inventory.log"

if [[ -f "$TARGET" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists (delete it to re-run)"
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Building VAD inventory into $TARGET (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step3_build_vad_inventory.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
