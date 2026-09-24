#!/bin/bash
#SBATCH --job-name=step11_final_report
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=cpu-galvani
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs reports/step11

CONFIG="${1:-config/step11_test.yaml}"
LOG="logs/step11_13_final_report.log"

if [[ ! -f "results/step11/step11_validation_report.txt" ]]; then
    echo "MISSING: results/step11/step11_validation_report.txt -- run 12_validate_and_report.sh first (and it must PASS)" >&2
    exit 1
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Writing the Step 11 final test report (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step11_final_report.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: reports/step11/final_test_report.md"
