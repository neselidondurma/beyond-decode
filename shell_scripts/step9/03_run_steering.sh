#!/bin/bash
#SBATCH --job-name=step9_steering
#SBATCH --nodes=1
#SBATCH --array=0-14
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --partition=2080-galvani,v100-galvani
#SBATCH --mem=64G
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO_ROOT"
mkdir -p logs

CONFIG="${1:-config/step9_exp3b.yaml}"

if [[ -z "${HF_TOKEN:-}" ]]; then
    TOKEN_FILE="data/hugging_face_token.txt"
    if [[ -f "$TOKEN_FILE" ]]; then
        HF_TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
        export HF_TOKEN
    fi
fi

SHARD=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
LOG="logs/step9_03_run_steering_shard${SHARD}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Experiment 3B steering, shard ${SHARD} (host $(hostname), job ${SLURM_JOB_ID:-manual})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null \
    || echo "WARNING: no GPU visible -- this step will fall back to CPU and be far slower"

python -u src/step9_run_steering.py \
    --config "$CONFIG" \
    --shard "$SHARD" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Shard ${SHARD} done; see this config's outputs.shard_dir for pooled/QC/run-metadata files"
