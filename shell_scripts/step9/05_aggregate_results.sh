#!/bin/bash
#SBATCH --job-name=step9_aggregate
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
mkdir -p logs results/hubert/step9

CONFIG="${1:-config/step9_exp3b.yaml}"
LOG="logs/step9_05_aggregate_results.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Aggregating Experiment 3B results (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step9_aggregate_results.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done; results/hubert/step9/exp3b_{fold_summary,summary,summary_by_diagnosis,dose_response,sign_symmetry,statistical_tests,observed_vs_controls}.csv"
