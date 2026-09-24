#!/bin/bash
#SBATCH --job-name=step9_alpha_dose_response_audit
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step9

CONFIG="${1:-config/step9_exp3b.yaml}"
LOG="logs/step9_08_alpha_dose_response_audit.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Alpha dose-response / monotonicity audit (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step9_alpha_dose_response_audit.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done; results/hubert/step9/e3_alpha_{subject_level,group_summary,monotonicity,reversibility}.csv"
