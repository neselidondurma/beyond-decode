#!/bin/bash
#SBATCH --job-name=test_run_3b_e4_gpu
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --gpus-per-task=1
#SBATCH --partition=v100-galvani,a100-galvani
#SBATCH --mem=32G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

cd "$REPO_ROOT"
mkdir -p logs

CONFIG="${1:-config/test_run.yaml}"
LOG="logs/test_run_03b_e4_gpu.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] run_test_all Stage 3b: E4 test propagation (host $(hostname), job ${SLURM_JOB_ID:-manual})"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null \
    || echo "WARNING: no GPU visible -- this stage will fall back to CPU and be far slower"

python -u src/test_run_stage3b_test_infer_gpu.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Stage 3b done; results/test_run/<backbone>/test_exp4_steering.csv"
