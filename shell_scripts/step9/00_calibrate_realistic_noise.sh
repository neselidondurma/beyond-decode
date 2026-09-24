#!/bin/bash
#SBATCH --job-name=step9_calibrate_noise
#SBATCH --nodes=1
#SBATCH --array=0-4
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --partition=2080-galvani,v100-galvani
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step9/realistic_noise_calibration/shards

CONFIG="${1:-config/step9_exp3b.yaml}"
N_SHARDS="${2:-${SLURM_ARRAY_TASK_COUNT:-5}}"

if [[ -z "${HF_TOKEN:-}" ]]; then
    TOKEN_FILE="data/hugging_face_token.txt"
    if [[ -f "$TOKEN_FILE" ]]; then
        HF_TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
        export HF_TOKEN
    fi
fi

SHARD=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
LOG="logs/step9_calibrate_noise_shard${SHARD}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] realistic-noise calibration, shard ${SHARD}/${N_SHARDS} (host $(hostname), job ${SLURM_JOB_ID:-manual})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null \
    || echo "WARNING: no GPU visible -- this step will fall back to CPU and be far slower"

python -u src/step9_calibrate_realistic_noise.py \
    --config "$CONFIG" \
    --shard "$SHARD" --num-shards "$N_SHARDS" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] shard ${SHARD} done; results/hubert/step9/realistic_noise_calibration/shards/shard_${SHARD}.csv"
