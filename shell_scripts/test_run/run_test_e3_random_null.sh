#!/bin/bash
#SBATCH --job-name=test_run_3c_e3_random_null
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --array=0-2
#SBATCH --partition=2080-galvani,v100-galvani,a100-galvani
#SBATCH --mem=32G
#SBATCH --time=08:00:00
#SBATCH --output=logs/%x_%A_%a.out
#SBATCH --error=logs/%x_%A_%a.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO_ROOT"
mkdir -p logs

CONFIG="${1:-config/test_run.yaml}"

BACKBONES=(hubert wav2vec2 wavlm)
TASK_IDX=$(( ${SLURM_ARRAY_TASK_ID:-0} - ${SLURM_ARRAY_TASK_MIN:-0} ))
BACKBONE="${BACKBONES[$TASK_IDX]}"
LOG="logs/test_run_03c_e3_random_null_${BACKBONE}.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Stage 3c: E3 Test random-null TRUE replay, backbone=$BACKBONE (host $(hostname), job ${SLURM_JOB_ID:-manual}, array task ${SLURM_ARRAY_TASK_ID:-manual})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null \
    || echo "WARNING: no GPU visible -- this stage will fall back to CPU and be far slower"

python -u src/test_run_stage3c_e3_test_random_null_gpu.py --config "$CONFIG" --backbones "$BACKBONE" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Stage 3c done for $BACKBONE; results/test_run/$BACKBONE/test_e3_random_null_per_draw.parquet"
