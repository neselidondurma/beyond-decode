#!/bin/bash
#SBATCH --job-name=step3_sil_table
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
mkdir -p logs reports/step3

CONFIG="${1:-config/sil_streams.yaml}"
TARGET="reports/step3/sil_summary_table.tex"
LOG="logs/step3_11_sil_summary_table.log"

if [[ -f "$TARGET" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists (delete it to re-render)"
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Rendering SIL summary table into $TARGET (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step3_sil_table.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
