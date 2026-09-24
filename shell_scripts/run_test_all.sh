#!/usr/bin/env bash
#SBATCH --job-name=run_test_all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=08:00:00
#SBATCH --output=logs/run_test_all_%j.out
#SBATCH --error=logs/run_test_all_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"

cd "$REPO_ROOT"
mkdir -p logs results/test_run

CONFIG="${1:-config/test_run.yaml}"

log() { echo ""; echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

submit() {
    local script="$1"; shift
    if command -v sbatch >/dev/null 2>&1; then
        log "submitting $script with sbatch --wait"
        env -u SBATCH_PARTITION -u SBATCH_TIMELIMIT -u SBATCH_JOB_NAME \
            -u SBATCH_ACCOUNT -u SBATCH_MEM_PER_NODE -u SBATCH_MEM_PER_CPU \
            -u SBATCH_CPUS_PER_TASK -u SBATCH_GPUS_PER_TASK -u SBATCH_EXPORT \
            -u SBATCH_RESERVATION -u SBATCH_QOS -u SBATCH_ARRAY_INX \
            sbatch --wait ${ICASSP_SBATCH_ARGS:-} "$script" "$@"
    else
        log "sbatch not found -- running $script in the foreground"
        bash "$script" "$@"
    fi
}

run_stage3c() {
    local missing=0
    for b in hubert wav2vec2 wavlm; do
        [[ -f "results/test_run/$b/test_e3_random_null_per_draw.parquet" ]] || missing=1
    done
    if [[ $missing -eq 0 ]]; then
        log "SKIP Stage 3c: results/test_run/*/test_e3_random_null_per_draw.parquet already exist"
    else
        log "--- Stage 3c: E3 Test random-null TRUE replay, GPU (sbatch array, one task per backbone) ---"
        submit shell_scripts/test_run/run_test_e3_random_null.sh "$CONFIG"
    fi
}

log "=== run_test_all: pipeline start (config: $CONFIG) ==="

log "--- Stage 0: validate repository and inputs (DEV only) ---"
python -u src/test_run_stage0_validate.py --config "$CONFIG" 2>&1 | tee logs/test_run_00_validate.log

log "--- Stage 1: freeze all Dev-derived decisions (DEV only) ---"
python -u src/test_run_stage1_freeze.py --config "$CONFIG" 2>&1 | tee logs/test_run_01_freeze.log

log "--- Stage 2: train final models on all n=166 DEV subjects (DEV only) ---"
python -u src/test_run_stage2_fit_final.py --config "$CONFIG" 2>&1 | tee logs/test_run_02_fit_final.log

log "=== run_test_all: Dev-side stages (0-2) complete -- FINAL_TEST not yet opened ==="

if [[ -f results/test_run/07_summary.txt ]]; then
    log "SKIP Stage 3-5: results/test_run/07_summary.txt already exists"
    log "     (rm -rf results/test_run to redo it -- this re-opens FINAL_TEST)"
    log "--- Stage 4b: Test-side E4 random-direction null (CPU, no new FINAL_TEST access) ---"
    python -u src/test_run_stage4b_random_null.py --config "$CONFIG" 2>&1 | tee logs/test_run_04b_random_null.log
    run_stage3c
    log "--- Stage 3d: E4-repr TRUE-REPLAY z_A (CPU, reads Stage 3c's output if present) ---"
    python -u src/test_run_stage3d_e3_true_zcos.py --config "$CONFIG" 2>&1 | tee logs/test_run_03d_e4_repr_true_zcos.log
    exit 0
fi

log "--- Stage 3a: Test inference WITHOUT labels -- E1/E2/E3, CPU (cached features only) ---"
python -u src/test_run_stage3a_test_infer_cpu.py --config "$CONFIG" 2>&1 | tee logs/test_run_03a_test_infer_cpu.log

log "--- Stage 3b: Test inference WITHOUT labels -- E4 steering, GPU (sbatch) ---"
submit shell_scripts/test_run/03b_test_inference_gpu.sh "$CONFIG"

log "--- Stage 4: FIRST STAGE PERMITTED TO OPEN results/step1/cohort_final_test.csv's diagnosis column ---"
python -u src/test_run_stage4_score.py --config "$CONFIG" 2>&1 | tee logs/test_run_04_score.log

log "--- Stage 4b: Test-side E4 random-direction null (CPU) ---"
python -u src/test_run_stage4b_random_null.py --config "$CONFIG" 2>&1 | tee logs/test_run_04b_random_null.log

run_stage3c
log "--- Stage 3d: E4-repr TRUE-REPLAY z_A (CPU, reads Stage 3c's output if present) ---"
python -u src/test_run_stage3d_e3_true_zcos.py --config "$CONFIG" 2>&1 | tee logs/test_run_03d_e4_repr_true_zcos.log

log "--- Stage 5: final compact cross-backbone comparison report ---"
python -u src/test_run_stage5_summary.py --config "$CONFIG" 2>&1 | tee logs/test_run_05_summary.log

log "=== run_test_all: complete. THE n=71 FINAL_TEST COHORT IS NOW CONSUMED. ==="
log "    Read results/test_run/07_summary.txt and results/test_run/final_results.tsv."
