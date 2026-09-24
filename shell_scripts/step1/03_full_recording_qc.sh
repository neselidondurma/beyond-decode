#!/bin/bash
#SBATCH --job-name=step1_qc
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=04:00:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/step1

CONFIG="${1:-config/qc_values.yaml}"

mapfile -t PARTITIONS < <(python -c "
import yaml
print('\n'.join(yaml.safe_load(open('$CONFIG'))['partitions']))")

for PARTITION in "${PARTITIONS[@]}"; do
    LOWER="${PARTITION,,}"
    MANIFEST="results/step1/preprocessed_${LOWER}.csv"
    TARGET="results/step1/qc_metrics_${LOWER}.csv"
    LOG="logs/step1_03_qc_${LOWER}.log"

    if [[ ! -f "$MANIFEST" ]]; then
        echo "ERROR: $MANIFEST not found -- run 02_preprocess_audio.sh first" >&2
        exit 1
    fi

    if [[ -f "$TARGET" ]]; then
        echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists for $PARTITION"
        continue
    fi

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] QC sweep over $PARTITION, preprocessed audio (host $(hostname), job ${SLURM_JOB_ID:-manual})"

    python -u src/data/qc/audio_qc.py \
        --audio-source preprocessed \
        --manifest "$MANIFEST" \
        --out-csv "$TARGET" \
        --config "$CONFIG" > "$LOG" 2>&1

    echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
done
