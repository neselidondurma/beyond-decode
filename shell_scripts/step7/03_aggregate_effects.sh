#!/bin/bash
#SBATCH --job-name=step7_aggregate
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
mkdir -p logs results/hubert/step7

CONFIG="${1:-config/step7_exp2.yaml}"
LOG="logs/step7_03_aggregate_effects.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Aggregating the Step 7 effect shards (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step7_aggregate_effects.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: results/hubert/step7/exp2_subject_effects.csv"
