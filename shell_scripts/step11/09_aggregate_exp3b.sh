#!/bin/bash
#SBATCH --job-name=step11_aggregate_exp3b
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=cpu-galvani
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/step11/experiment3b

CONFIG="${1:-config/step11_test.yaml}"
LOG="logs/step11_09_aggregate_exp3b.log"

if [[ ! -f "results/step11/experiment3b/step11_exp3b_subject_steering.csv" ]]; then
    echo "MISSING: results/step11/experiment3b/step11_exp3b_subject_steering.csv -- run 08_apply_readout.sh first" >&2
    exit 1
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Aggregating Test Experiment 3B results (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step11_aggregate_exp3b.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: results/step11/experiment3b/step11_exp3b_summary.csv"
