#!/bin/bash
#SBATCH --job-name=step9_apply_readout
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=64G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step9

CONFIG="${1:-config/step9_exp3b.yaml}"
LOG="logs/step9_04_apply_readout.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Scoring Step 9 pooled vectors through the frozen readout (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step9_apply_readout.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done; results/hubert/step9/exp3b_{subject,control}_steering.csv, exp3b_sanity_checks.csv, exp3b_activation_qc.csv"
