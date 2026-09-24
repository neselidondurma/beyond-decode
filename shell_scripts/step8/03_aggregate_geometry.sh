#!/bin/bash
#SBATCH --job-name=step8_aggregate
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
mkdir -p logs results/hubert/step8

CONFIG="${1:-config/step8_exp3a.yaml}"
LOG="logs/step8_03_aggregate_geometry.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Aggregating the Experiment 3A geometry (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step8_aggregate_geometry.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Corpus results under results/hubert/step8/"
