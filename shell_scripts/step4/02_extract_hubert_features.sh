#!/bin/bash
#SBATCH --job-name=step4_hubert
#SBATCH --nodes=1
#SBATCH --array=0-47
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --partition=2080-galvani
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/hubert/step4/manifests

CONFIG="${1:-config/step4_features.yaml}"

if [[ -z "${HF_TOKEN:-}" ]]; then
    TOKEN_FILE="data/hugging_face_token.txt"
    if [[ -f "$TOKEN_FILE" ]]; then
        HF_TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
        export HF_TOKEN
    fi
fi

TASK_IDX=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
N_TASKS=${SLURM_ARRAY_TASK_COUNT:-1}
LOG="logs/step4_02_hubert_shard${TASK_IDX}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] HuBERT extraction shard ${TASK_IDX}/${N_TASKS} (host $(hostname), job ${SLURM_JOB_ID:-manual})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null \
    || echo "WARNING: no GPU visible -- this step will fall back to CPU and be far slower"

python -u src/step4_extract_hubert.py \
    --config "$CONFIG" \
    --num-shards "$N_TASKS" \
    --shard "$TASK_IDX" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Shard ${TASK_IDX} done; features under features/hubert_large_ft/"
