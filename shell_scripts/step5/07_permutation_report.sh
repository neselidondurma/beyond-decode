#!/bin/bash
#SBATCH --job-name=step5_perm_report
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
mkdir -p logs results/hubert/step5/permutation reports/hubert/step5

CONFIG="${1:-config/step5_probing.yaml}"
LOG="logs/step5_07_permutation_report.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Building the Experiment 1 permutation report (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step5_permutation_report.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Report: results/hubert/step5/step5_permutation_report.txt"
