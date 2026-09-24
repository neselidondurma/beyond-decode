#!/bin/bash
#SBATCH --job-name=step11_steering
#SBATCH --nodes=1
#SBATCH --array=0-1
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
mkdir -p logs results/step11/shards

if [[ -z "${HF_TOKEN:-}" ]]; then
    TOKEN_FILE="data/hugging_face_token.txt"
    if [[ -f "$TOKEN_FILE" ]]; then
        HF_TOKEN="$(tr -d '[:space:]' < "$TOKEN_FILE")"
        export HF_TOKEN
    fi
fi

nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null \
    || echo "WARNING: no GPU visible -- this step will fall back to CPU and be far slower"

CONFIG="${1:-config/step11_test.yaml}"

if [[ ! -f "results/step11/step11_test_index.csv" ]]; then
    echo "MISSING: results/step11/step11_test_index.csv -- run 03_build_test_index.sh first" >&2
    exit 1
fi

SHARD=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
LOG="logs/step11_07_run_steering_shard${SHARD}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Steering shard ${SHARD} (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step11_run_steering.py --config "$CONFIG" --shard "$SHARD" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Shard ${SHARD} done; results under results/step11/shards/"
