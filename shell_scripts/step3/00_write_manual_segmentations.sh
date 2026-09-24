#!/bin/bash
#SBATCH --job-name=step3_manual_seg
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
mkdir -p logs results/step3

CONFIG="${1:-config/manual_segmentations.yaml}"
LOG="logs/step3_00_write_manual_segmentations.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Writing manually verified segmentation (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step3_write_manual_segmentations.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: results/step3/manual_segmentations_written.csv"
