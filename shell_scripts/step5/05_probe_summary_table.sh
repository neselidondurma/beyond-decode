#!/bin/bash
#SBATCH --job-name=step5_table
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=8G
#SBATCH --time=00:20:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs reports/hubert/step5

CONFIG="${1:-config/step5_probing.yaml}"
CONFIG_TAG="$(basename "$CONFIG" .yaml)"
[ "$CONFIG_TAG" = "step5_probing" ] && CONFIG_TAG=""
LOG="logs/step5_05_probe_summary_table${CONFIG_TAG:+_$CONFIG_TAG}.log"
TARGET="$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['outputs']['summary_table_tex'])" "$CONFIG")"

if [[ -f "$TARGET" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists"
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Rendering the Experiment 1 table (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step5_probe_table.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Table and figure under reports/hubert/step5/"
