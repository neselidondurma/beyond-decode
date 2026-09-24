#!/bin/bash
#SBATCH --job-name=step5_validate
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
mkdir -p logs results/hubert/step5

CONFIG="${1:-config/step5_probing.yaml}"
CONFIG_TAG="$(basename "$CONFIG" .yaml)"
[ "$CONFIG_TAG" = "step5_probing" ] && CONFIG_TAG=""
LOG="logs/step5_04_validate_probes${CONFIG_TAG:+_$CONFIG_TAG}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validating Experiment 1 (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step5_validate_probes.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Validation passed; report: results/hubert/step5/step5_validation_report.txt"
