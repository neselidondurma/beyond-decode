#!/bin/bash
#SBATCH --job-name=e3_random_null_geom
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=cpu-galvani,bethge
#SBATCH --mem=32G
#SBATCH --time=02:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/random_direction_null

CONFIG="${1:-config/step9_random_null_only_hubert.yaml}"
BACKBONE="$(awk '/^backbone:/ { print $2; exit }' "$CONFIG")"
LOG="logs/e3_random_null_geometry_${BACKBONE:-unknown}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] E3 random-direction null geometry, config ${CONFIG} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step9_random_null_geometry_e3.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done; results/random_direction_null/e3/${BACKBONE}/"
