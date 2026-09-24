#!/bin/bash
#SBATCH --job-name=step4_index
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
mkdir -p logs results/hubert/step4

CONFIG="${1:-config/step4_features.yaml}"
LOG="logs/step4_01_build_feature_index.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Building the Step 4 extraction index (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step4_build_feature_index.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: results/hubert/step4/step4_extraction_index.csv"
