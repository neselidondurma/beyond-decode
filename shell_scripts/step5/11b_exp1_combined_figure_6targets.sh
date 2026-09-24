#!/bin/bash
#SBATCH --job-name=step5_exp1_combined_figure_6targets
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=8G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs reports/hubert/step5

LOG="logs/step5_11b_exp1_combined_figure_6targets.log"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Rendering the extended (6-target) Experiment 1 figure (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step5_exp1_combined_figure_6targets.py \
    --configs config/step5_probing.yaml config/step5_probing_mmse.yaml \
              config/step5_probing_wada_snr_db.yaml config/step5_probing_srmr.yaml \
              config/step5_probing_snr_db_vad.yaml config/step5_probing_lufs.yaml \
    2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Figure: reports/hubert/step5/exp1_combined_layerwise_extended.{pdf,png} + _source_data.csv"
