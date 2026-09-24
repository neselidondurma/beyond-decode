#!/bin/bash
#SBATCH --job-name=step1_preprocess
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=01:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/step1

CONFIG="${1:-config/qc_values.yaml}"

mapfile -t PARTITIONS < <(python -c "
import yaml, sys
print('\n'.join(yaml.safe_load(open('$CONFIG'))['partitions']))")
TARGET_SR=$(python -c "
import yaml
print(yaml.safe_load(open('$CONFIG'))['preprocessing']['target_sample_rate_hz'])")

for PARTITION in "${PARTITIONS[@]}"; do
    LOWER="${PARTITION,,}"
    COHORT="results/step1/cohort_${LOWER}.csv"
    TARGET="results/step1/preprocessed_${LOWER}.csv"
    LOG="logs/step1_02_preprocess_${LOWER}.log"

    if [[ ! -f "$COHORT" ]]; then
        echo "ERROR: $COHORT not found -- run 01_build_cohort.sh first" >&2
        exit 1
    fi

    if [[ -f "$TARGET" ]]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists for $PARTITION"
        continue
    fi

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Preprocessing $PARTITION to ${TARGET_SR} Hz mono float32 (host $(hostname), job ${SLURM_JOB_ID:-manual})"

    python -u src/data/preprocessing/preprocessing.py \
        --manifest "$COHORT" \
        --out-csv "$TARGET" \
        --target-sr "$TARGET_SR" > "$LOG" 2>&1

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
done
