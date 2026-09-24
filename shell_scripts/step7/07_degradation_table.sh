#!/bin/bash
#SBATCH --job-name=step7_degradation_table
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=2
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=4G
#SBATCH --time=00:10:00
#SBATCH --output=logs/%x_%j.out
#SBATCH --error=logs/%x_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs

CONFIG="${1:-config/step7_exp2.yaml}"
TARGET="$(python3 -c "import yaml,sys; print(yaml.safe_load(open(sys.argv[1]))['outputs']['degradation_table_tex'])" "$CONFIG")"
mkdir -p "$(dirname "$TARGET")"
LOG="logs/step7_07_degradation_table.log"

if [[ -f "$TARGET" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $TARGET already exists (delete it to re-render)"
    exit 0
fi

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Rendering degradation-effects table into $TARGET (host $(hostname), job ${SLURM_JOB_ID:-manual})"

python -u src/step7_degradation_table.py --config "$CONFIG" 2>&1 | tee "$LOG"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done: $TARGET"
