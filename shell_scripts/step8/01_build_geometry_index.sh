#!/bin/bash
#SBATCH --job-name=step8_index
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step8 reports/hubert/step8

CONFIG="${1:-config/step8_exp3a.yaml}"
LOG="logs/step8_01_build_geometry_index.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Building the Experiment 3A geometry index (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step8_build_geometry_index.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Index written to results/hubert/step8/step8_geometry_index.csv"
