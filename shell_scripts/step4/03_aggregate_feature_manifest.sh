#!/bin/bash
#SBATCH --job-name=step4_manifest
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
LOG="logs/step4_03_aggregate_feature_manifest.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Aggregating the Step 4 feature manifest (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step4_aggregate_features.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: results/hubert/step4/hubert_feature_manifest.csv"
