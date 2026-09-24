#!/bin/bash
#SBATCH --job-name=step8_nulls
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=8
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step8

CONFIG="${1:-config/step8_exp3a.yaml}"
LOG="logs/step8_04_null_controls.log"

export OMP_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export OPENBLAS_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"
export MKL_NUM_THREADS="${SLURM_CPUS_PER_TASK:-4}"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Building the Experiment 3A nulls (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step8_null_controls.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Tests: results/hubert/step8/exp3a_statistical_tests.csv"
