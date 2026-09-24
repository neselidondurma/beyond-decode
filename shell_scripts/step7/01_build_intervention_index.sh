#!/bin/bash
#SBATCH --job-name=step7_index
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=00:30:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step7

CONFIG="${1:-config/step7_exp2.yaml}"
LOG="logs/step7_01_build_intervention_index.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Building the Step 7 intervention index (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step7_build_intervention_index.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Index written to results/hubert/step7/step7_intervention_index.csv"
