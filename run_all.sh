#!/usr/bin/env bash
#SBATCH --job-name=run_all
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani,v100-galvani
#SBATCH --mem=16G
#SBATCH --time=2-00:00:00
#SBATCH --output=logs/run_all_%j.out
#SBATCH --error=logs/run_all_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"
CONFIG="${1:-config/qc_values.yaml}"
FOLDS_CONFIG="${2:-config/folds.yaml}"
PAT_CONFIG="${3:-config/pat_streams.yaml}"
VAD_CONFIG="${4:-config/step3_vad.yaml}"
MANUAL_SEG_CONFIG="${6:-config/manual_segmentations.yaml}"
FEATURES_CONFIG="${5:-config/step4_features.yaml}"
PROBING_CONFIG="${7:-config/step5_probing.yaml}"
SYNTHETIC_CONFIG="${8:-config/step6_synthetic.yaml}"
EXP2_CONFIG="${9:-config/step7_exp2.yaml}"
EXP3A_CONFIG="${10:-config/step8_exp3a.yaml}"
EXP3B_CONFIG="${11:-config/step9_exp3b.yaml}"
SYNTHESIS_CONFIG="${12:-config/step10_synthesis.yaml}"
FINAL_TEST_CONFIG="${13:-config/step11_test.yaml}"
MMSE_CONFIG="${14:-config/step5_probing_mmse.yaml}"
WADA_SNR_CONFIG="${15:-config/step5_probing_wada_snr_db.yaml}"
SRMR_CONFIG="${16:-config/step5_probing_srmr.yaml}"
SNR_DB_VAD_CONFIG="${17:-config/step5_probing_snr_db_vad.yaml}"
LUFS_CONFIG="${18:-config/step5_probing_lufs.yaml}"
SIL_CONFIG="${19:-config/sil_streams.yaml}"

cd "$REPO_ROOT"
mkdir -p logs

log() { echo ""; echo "[$(date '+%Y-%m-%d %H:%M:%S')] $*"; }

submit() {
    local sbatch_opts=()
    while [[ "$1" == --* ]]; do
        sbatch_opts+=("$1"); shift
    done
    local script="$1"; shift
    if command -v sbatch >/dev/null 2>&1; then
        log "submitting $script with sbatch --wait ${sbatch_opts[*]}"
        env -u SBATCH_PARTITION -u SBATCH_TIMELIMIT -u SBATCH_JOB_NAME \
            -u SBATCH_ACCOUNT -u SBATCH_MEM_PER_NODE -u SBATCH_MEM_PER_CPU \
            -u SBATCH_CPUS_PER_TASK -u SBATCH_GPUS_PER_TASK -u SBATCH_EXPORT \
            -u SBATCH_RESERVATION -u SBATCH_QOS -u SBATCH_ARRAY_INX \
            sbatch --wait ${ICASSP_SBATCH_ARGS:-} "${sbatch_opts[@]}" "$script" "$@"
    else
        log "sbatch not found -- running $script in the foreground as a single task"
        bash "$script" "$@"
    fi
}

n_active_units_step7() {
    python3 - "$1" <<'PY'
import sys
sys.path.insert(0, "src")
import yaml
import exp_control
cfg = yaml.safe_load(open(sys.argv[1]))
ec = exp_control.load_exp_control()
print(len(cfg["streams"]) * len(exp_control.active_intervention_ids(ec)))
PY
}

n_active_units_step8() {
    python3 - "$1" <<'PY'
import os
import sys
sys.path.insert(0, "src")
import yaml
import exp_control
cfg = yaml.safe_load(open(sys.argv[1]))
ec = exp_control.load_exp_control()

lsm_path = os.path.join("config", "layer_sweep_mode.yaml")
lsm = {}
if os.path.exists(lsm_path):
    with open(lsm_path) as f:
        lsm = yaml.safe_load(f) or {}
if lsm.get("sweep_all_layers", False):
    n_layers = int(cfg["layers"]["n_layers_in_npz"])
elif lsm.get("target_layers", []):
    n_layers = len(lsm["target_layers"])
else:
    n_layers = len(exp_control.exp3a_layers(ec))

print(len(cfg["streams"]) * n_layers * len(exp_control.active_intervention_ids(ec)))
PY
}

log "=== run_all: pipeline start (config: $CONFIG) ==="

log "--- Step 1.0: harmonise ADReSSo train/test label and segmentation schema ---"
if [[ -f data/Adresso/test_split/adresso-test-mmse-scores.csv && -d data/Adresso/train_split/segmentation ]]; then
    log "SKIP Step 1.0: data/Adresso/test_split/adresso-test-mmse-scores.csv and data/Adresso/train_split/segmentation/ exist"
else
    bash shell_scripts/step1/00_harmonise_adresso.sh
fi

log "--- Step 1a/1f: cohort reconstruction and partition audit ---"
bash shell_scripts/step1/01_build_cohort.sh "$CONFIG"

log "--- Step 1b/1f: unified preprocessing (16 kHz, mono, float32) ---"
submit shell_scripts/step1/02_preprocess_audio.sh "$CONFIG"

log "--- Step 1c/1f: full-recording QC (WADA-SNR, SRMR, diagnostics) ---"
submit shell_scripts/step1/03_full_recording_qc.sh "$CONFIG"

log "--- Step 1d/1f: canonical QC table and partition views ---"
bash shell_scripts/step1/04_aggregate_qc.sh "$CONFIG"

log "--- Step 1e/1f: validation gate ---"
bash shell_scripts/step1/05_validate_qc.sh "$CONFIG"

log "--- Step 1f/1f: LaTeX QC summary table ---"
bash shell_scripts/step1/06_qc_latex_table.sh "$CONFIG"

log "=== run_all: Step 1 complete ==="

log "--- Step 2a/2c: construct and freeze the five DEV-166 outer folds ---"
bash shell_scripts/step2/01_build_folds.sh "$FOLDS_CONFIG"

log "--- Step 2b/2c: fold validation gate ---"
bash shell_scripts/step2/02_validate_folds.sh "$FOLDS_CONFIG"

log "--- Step 2c/2c: fold-balance table ---"
bash shell_scripts/step2/03_fold_balance_table.sh "$FOLDS_CONFIG"

log "=== run_all: Step 2 complete ==="

skip_if_complete() {
    local label="$1" have="$2" want="$3"
    if [[ "$have" -ge "$want" && "$want" -gt 0 ]]; then
        log "SKIP $label: $have/$want outputs already present"
        return 0
    fi
    log "$label: $have/$want outputs present -- running"
    return 1
}

cfg_field() {
    local file="$1" section="$2" field="$3"
    awk -v sec="^${section}:" -v pat="^[[:space:]]+${field}:" '
        $0 ~ sec { insec = 1; next }
        insec && /^[A-Za-z_]/ { insec = 0 }
        insec && $0 ~ pat {
            sub(pat, "", $0)
            gsub(/^[[:space:]]+/, "", $0)
            sub(/[[:space:]]*(#.*)?$/, "", $0)
            gsub(/"/, "", $0)
            print
            exit
        }
    ' "$file"
}

n_vad_timelines() { find results/step3/annotations -name '*.csv' 2>/dev/null | wc -l; }
n_inventory_rows() {
    if [[ -f results/step3/inventory.csv ]]; then
        echo $(( $(wc -l < results/step3/inventory.csv) - 1 ))
    else
        echo 0
    fi
}

log "--- Step 3.0/3g: manually verified segmentation annotations ---"
bash shell_scripts/step3/00_write_manual_segmentations.sh "$MANUAL_SEG_CONFIG"

log "--- Step 3a/3g: VAD inventory and input audit ---"
bash shell_scripts/step3/01_build_vad_inventory.sh "$PAT_CONFIG"

log "--- Step 3b/3g: pyannote VAD (GPU array) ---"
skip_if_complete "Step 3b (VAD)" "$(n_vad_timelines)" "$(n_inventory_rows)" \
    || submit shell_scripts/step3/02_generate_vad_annotations.sh "$VAD_CONFIG"

log "--- Step 3c/3g: corpus-level VAD QC tables ---"
bash shell_scripts/step3/03_aggregate_vad_qc.sh "$VAD_CONFIG"

log "--- Step 3d/3g: cut the PAT chunks (CPU array) ---"
if [[ -f results/step3/pat_chunks_manifest.csv ]]; then
    log "SKIP Step 3d (PAT chunks): results/step3/pat_chunks_manifest.csv already exists"
else
    submit shell_scripts/step3/04_extract_pat_chunks.sh "$PAT_CONFIG"
fi

log "--- Step 3e/3g: canonical PAT manifest and participant summary ---"
bash shell_scripts/step3/05_aggregate_pat_manifest.sh "$PAT_CONFIG"

log "--- Step 3f/3g: PAT validation gate ---"
bash shell_scripts/step3/06_validate_pat.sh "$PAT_CONFIG"

log "--- Step 3g/3g: PAT summary table ---"
bash shell_scripts/step3/07_pat_summary_table.sh "$PAT_CONFIG"

log "--- Step 3h/3k: cut the SIL chunks (CPU array) ---"
if [[ -f results/step3/sil_chunks_manifest.csv ]]; then
    log "SKIP Step 3h (SIL chunks): results/step3/sil_chunks_manifest.csv already exists"
else
    submit shell_scripts/step3/08_extract_sil_chunks.sh "$SIL_CONFIG"
fi

log "--- Step 3i/3k: canonical SIL manifest and participant summary ---"
bash shell_scripts/step3/09_aggregate_sil_manifest.sh "$SIL_CONFIG"

log "--- Step 3j/3k: SIL validation gate ---"
bash shell_scripts/step3/10_validate_sil.sh "$SIL_CONFIG"

log "--- Step 3k/3k: SIL summary table ---"
bash shell_scripts/step3/11_sil_summary_table.sh "$SIL_CONFIG"

log "--- Step 1g: dataset-statistics table (HC vs AD, Train and Test) ---"
bash shell_scripts/step1/07_dataset_stats_table.sh "$CONFIG"

log "=== run_all: Step 3 complete ==="

log "--- Step 6.0a/6f: fetch the OpenSLR-28 RIRS_NOISES corpus (real RIRs) ---"
bash shell_scripts/step6/00_fetch_rirs_noises.sh

log "--- Step 6.0b/6f: fetch the OpenSLR-17 MUSAN corpus (real noise) ---"
bash shell_scripts/step6/00b_fetch_musan.sh

log "--- Step 6a/6f: generation index, calibrated/selected RIRs, MUSAN screening ---"
submit shell_scripts/step6/01_build_synthetic_index.sh "$SYNTHETIC_CONFIG"

log "--- Step 6b/6f: synthetic FULL + PAT from frozen timestamps (CPU array) ---"
if [[ -f results/step6/synthetic_audio_manifest.csv ]]; then
    log "SKIP Step 6b (generation): results/step6/synthetic_audio_manifest.csv already exists"
else
    submit shell_scripts/step6/02_generate_synthetic.sh "$SYNTHETIC_CONFIG"
fi

log "--- Step 6c/6f: canonical manifests and the section 22 assertion ---"
bash shell_scripts/step6/03_aggregate_synthetic.sh "$SYNTHETIC_CONFIG"

log "--- Step 6d/6f: WADA-SNR and SRMR on every FULL, every condition (CPU array) ---"
if [[ -f results/step6/synthetic_qc.csv ]]; then
    log "SKIP Step 6d (QC): results/step6/synthetic_qc.csv already exists"
else
    submit shell_scripts/step6/04_synthetic_qc.sh "$SYNTHETIC_CONFIG"
fi

log "--- Step 6e/6f: paired deltas, cross-effects and severity ordering ---"
bash shell_scripts/step6/05_aggregate_qc.sh "$SYNTHETIC_CONFIG"

log "--- Step 6f/6f: Step 6 validation gate ---"
submit shell_scripts/step6/06_validate_synthetic.sh "$SYNTHETIC_CONFIG"

log "=== run_all: Step 6 complete ==="
log "    The twenty synthetic conditions in config/step4_features.yaml are ENABLED,"
log "    so Step 4 below extracts all 21 conditions x 3 streams. Read"
log "    results/step6/step6_validation_report.txt and"
log "    reports/step6/manipulation_check.txt before trusting Step 7 onwards."

log "--- Step 4a/4d: extraction index and short-audio audit ---"
bash shell_scripts/step4/01_build_feature_index.sh "$FEATURES_CONFIG"

log "--- Step 4b/4d: frozen HuBERT-large feature extraction (GPU array) ---"
STEP4_MANIFEST="$(cfg_field "$FEATURES_CONFIG" outputs feature_manifest_csv)"
STEP4_EXTRACTION_INDEX="$(cfg_field "$FEATURES_CONFIG" outputs extraction_index_csv)"
step4_uncovered_ids() {
    comm -23 \
        <(awk -F, 'NR>1 {print $3}' "$STEP4_EXTRACTION_INDEX" | sort -u) \
        <(awk -F, 'NR>1 {print $3}' "$STEP4_MANIFEST" | sort -u)
}
if [[ -f "$STEP4_MANIFEST" ]] \
   && [[ -z "$(step4_uncovered_ids)" ]]; then
    log "SKIP Step 4b ($FEATURES_CONFIG): manifest already covers every enabled dataset id"
    log "     (rm -rf $STEP4_MANIFEST to re-extract from scratch)"
else
    if [[ -f "$STEP4_MANIFEST" ]]; then
        log "Step 4b: manifest does NOT cover $(step4_uncovered_ids | tr '\n' ' ')-- re-extracting"
    fi
    submit shell_scripts/step4/02_extract_hubert_features.sh "$FEATURES_CONFIG"
fi

log "--- Step 4c/4d: corpus feature manifest and chunk audit ---"
bash shell_scripts/step4/03_aggregate_feature_manifest.sh "$FEATURES_CONFIG"

log "--- Step 4d/4d: feature validation gate ---"
bash shell_scripts/step4/04_validate_features.sh "$FEATURES_CONFIG"

log "=== run_all: Step 4 complete ==="

step5_section_enabled() {
    local file="$1" section="$2"
    awk -v sec="^${section}:" '
        $0 ~ sec { insec = 1; next }
        insec && /^[A-Za-z]/ { insec = 0 }
        insec && /^  enabled:/ { print $2; exit }
    ' "$file"
}

step5_cfg_field() {
    grep -m1 "^[[:space:]]*$2:" "$1" | sed -E 's/^[[:space:]]*[A-Za-z_]+:[[:space:]]*//; s/[[:space:]]*(#.*)?$//'
}

run_step5_target() {
    local cfg="$1" label="$2"
    local results_dir shard_dir
    results_dir="$(cfg_field "$cfg" outputs step5_dir)"
    shard_dir="$(cfg_field "$cfg" outputs shard_dir)"

    if [[ "$(step5_section_enabled "$cfg" target)" != "true" ]]; then
        log "SKIP Step 5 target '$label': target.enabled is false in $cfg"
        return 1
    fi

    log "--- Step 5a: probing index and preconditions ($label) ---"
    bash shell_scripts/step5/01_build_probe_index.sh "$cfg"

    log "--- Step 5b: 50 layer-wise logistic-regression probes ($label, CPU array) ---"
    _s5b_have() { find "$shard_dir" -name 'run_metadata_shard*.json' 2>/dev/null | wc -l; }
    _s5b_want() {
        awk '/^#SBATCH --array=/ {
            sub(/^#SBATCH --array=/, ""); split($0, a, "-"); print a[2] - a[1] + 1; exit
        }' shell_scripts/step5/02_run_probes.sh
    }
    skip_if_complete "Step 5b ($label)" "$(_s5b_have)" "$(_s5b_want)" \
        || submit shell_scripts/step5/02_run_probes.sh "$cfg"

    log "--- Step 5c: corpus results, summary and predictions ($label) ---"
    bash shell_scripts/step5/03_aggregate_probe_results.sh "$cfg"

    log "--- Step 5d: Experiment 1 validation gate ($label) ---"
    bash shell_scripts/step5/04_validate_probes.sh "$cfg"

    log "--- Step 5e: layer-wise table and figure ($label) ---"
    bash shell_scripts/step5/05_probe_summary_table.sh "$cfg"

    if [[ "$(step5_section_enabled "$cfg" permutation)" == "true" ]]; then
        local perm_report
        perm_report=$(step5_cfg_field "$cfg" report_txt)
        if [[ -f "$perm_report" ]]; then
            log "SKIP Step 5f+5g permutation ($label): $perm_report already exists"
        else
            log "--- Step 5f: the permutation null ($label, CPU array, hours) ---"
            submit shell_scripts/step5/06_run_permutations.sh "$cfg"
            log "--- Step 5g: p-values, max-statistic correction and the report ($label) ---"
            bash shell_scripts/step5/07_permutation_report.sh "$cfg"
        fi
    else
        log "SKIP Step 5f+5g permutation ($label): permutation.enabled is false in $cfg"
    fi

    if [[ "$(step5_section_enabled "$cfg" layer_selection)" == "true" ]]; then
        local layersel_report
        layersel_report=$(step5_cfg_field "$cfg" report_md)
        if [[ -f "$layersel_report" ]]; then
            log "SKIP Step 5h+5i layer selection ($label): $layersel_report already exists"
        else
            log "--- Step 5h: inner-validation scores ($label, CPU array) ---"
            _s5h_have() { find "$shard_dir" -name 'inner_layer_scores_metadata_shard*.json' 2>/dev/null | wc -l; }
            _s5h_want() {
                awk '/^#SBATCH --array=/ {
                    sub(/^#SBATCH --array=/, ""); split($0, a, "-"); print a[2] - a[1] + 1; exit
                }' shell_scripts/step5/08_layer_selection.sh
            }
            skip_if_complete "Step 5h ($label)" "$(_s5h_have)" "$(_s5h_want)" \
                || submit shell_scripts/step5/08_layer_selection.sh "$cfg"
            log "--- Step 5i: the nested estimate, its gate and its report ($label) ---"
            bash shell_scripts/step5/09_layer_selection_report.sh "$cfg"
        fi
    else
        log "SKIP Step 5h+5i layer selection ($label): layer_selection.enabled is false in $cfg"
    fi

    return 0
}

diagnosis_ran=1; mmse_ran=1; wada_ran=1; srmr_ran=1; vad_ran=1; lufs_ran=1
run_step5_target "$PROBING_CONFIG"    "diagnosis"   || diagnosis_ran=0
run_step5_target "$MMSE_CONFIG"       "mmse"        || mmse_ran=0
run_step5_target "$WADA_SNR_CONFIG"   "wada_snr_db" || wada_ran=0
run_step5_target "$SRMR_CONFIG"       "srmr"        || srmr_ran=0
run_step5_target "$SNR_DB_VAD_CONFIG" "snr_db_vad"  || vad_ran=0
run_step5_target "$LUFS_CONFIG"       "lufs"        || lufs_ran=0

log "--- Step 5j: the ORIGINAL combined best-layer figure, diagnosis+mmse+wada_snr_db+srmr only ---"
if [[ "$diagnosis_ran" == 1 && "$mmse_ran" == 1 && "$wada_ran" == 1 && "$srmr_ran" == 1 ]]; then
    bash shell_scripts/step5/11_exp1_combined_figure.sh
else
    log "SKIP Step 5j (original combined figure): not all 4 original targets are enabled" \
        "(diagnosis=$diagnosis_ran mmse=$mmse_ran wada_snr_db=$wada_ran srmr=$srmr_ran)" \
        "-- set target.enabled: true in every config/step5_probing*.yaml to get it"
fi

log "--- Step 5j: the best-layer table + EXTENDED figure across all 6 targets ---"
if [[ "$diagnosis_ran" == 1 && "$mmse_ran" == 1 && "$wada_ran" == 1 && "$srmr_ran" == 1 \
      && "$vad_ran" == 1 && "$lufs_ran" == 1 ]]; then
    bash shell_scripts/step5/10_best_layer_table.sh
    bash shell_scripts/step5/11b_exp1_combined_figure_6targets.sh
else
    log "SKIP Step 5j (6-target table + extended figure): not all 6 targets are enabled" \
        "(diagnosis=$diagnosis_ran mmse=$mmse_ran wada_snr_db=$wada_ran srmr=$srmr_ran" \
        "snr_db_vad=$vad_ran lufs=$lufs_ran)" \
        "-- set target.enabled: true in every config/step5_probing*.yaml to get it"
fi

log "=== run_all: Step 5 complete ==="

STEP7_VALIDATION_REPORT="$(cfg_field "$EXP2_CONFIG" outputs validation_report_txt)"
STEP7_SHARD_DIR="$(cfg_field "$EXP2_CONFIG" outputs shard_dir)"
STEP7_DIR="$(cfg_field "$EXP2_CONFIG" outputs step7_dir)"
STEP7_REPORTS_DIR="$(cfg_field "$EXP2_CONFIG" outputs reports_dir)"
if [[ -f "$STEP7_VALIDATION_REPORT" ]]; then
    log "SKIP Step 7 (Experiment 2): $STEP7_VALIDATION_REPORT exists"
    log "     (rm -rf $STEP7_DIR $STEP7_REPORTS_DIR to redo it)"
else
    log "--- Step 7a/7f: intervention index, frozen-model audit, timestamp identity ---"
    submit shell_scripts/step7/01_build_intervention_index.sh "$EXP2_CONFIG"

    log "--- Step 7b/7f: score every subject twice with the frozen probes (CPU array) ---"
    n_effect_shards() { find "$STEP7_SHARD_DIR" -name 'run_metadata_shard*.json' 2>/dev/null | wc -l; }
    n_effect_shards_expected="$(n_active_units_step7 "$EXP2_CONFIG")"
    skip_if_complete "Step 7b (scoring)" "$(n_effect_shards)" "$n_effect_shards_expected" \
        || submit --array=0-$((n_effect_shards_expected - 1)) \
                  shell_scripts/step7/02_score_interventions.sh "$EXP2_CONFIG"

    log "--- Step 7c/7f: canonical paired table and the coverage assertions ---"
    bash shell_scripts/step7/03_aggregate_effects.sh "$EXP2_CONFIG"

    log "--- Step 7d/7f: subject-level sign-flip test, max-statistic correction ---"
    bash shell_scripts/step7/04_permutation_test.sh "$EXP2_CONFIG"

    log "--- Step 7f/7f: Experiment 2 validation gate ---"
    bash shell_scripts/step7/06_validate_exp2.sh "$EXP2_CONFIG"
fi

log "--- Step 7g/7f: degradation-effects paper table (primary layer only) ---"
bash shell_scripts/step7/07_degradation_table.sh "$EXP2_CONFIG"

log "=== run_all: Step 7 complete ==="

STEP8_FINAL_REPORT="$(cfg_field "$EXP3A_CONFIG" outputs final_report_txt)"
STEP8_SHARD_DIR="$(cfg_field "$EXP3A_CONFIG" outputs shard_dir)"
STEP8_DIR="$(cfg_field "$EXP3A_CONFIG" outputs step8_dir)"
STEP8_REPORTS_DIR="$(cfg_field "$EXP3A_CONFIG" outputs reports_dir)"
if [[ -f "$STEP8_FINAL_REPORT" ]]; then
    log "SKIP Step 8 (Experiment 3a): $STEP8_FINAL_REPORT exists"
    log "     (rm -rf $STEP8_DIR $STEP8_REPORTS_DIR to redo it)"
else
    log "--- Step 8a/8g: geometry index, frozen-probe re-hash, AD orientation ---"
    submit shell_scripts/step8/01_build_geometry_index.sh "$EXP3A_CONFIG"

    log "--- Step 8b/8g: cos, projection and Delta z per subject (CPU array) ---"
    n_geometry_shards() { find "$STEP8_SHARD_DIR" -name 'run_metadata_shard*.json' 2>/dev/null | wc -l; }
    n_geometry_shards_expected="$(n_active_units_step8 "$EXP3A_CONFIG")"
    skip_if_complete "Step 8b (geometry)" "$(n_geometry_shards)" "$n_geometry_shards_expected" \
        || submit --array=0-$((n_geometry_shards_expected - 1)) \
                  shell_scripts/step8/02_compute_geometry.sh "$EXP3A_CONFIG"

    log "--- Step 8c/8g: subject/fold/cross-fitted tables, subject-clustered CIs ---"
    bash shell_scripts/step8/03_aggregate_geometry.sh "$EXP3A_CONFIG"

    log "--- Step 8d/8g: null and specificity controls, Experiment 2 cross-check ---"
    submit shell_scripts/step8/04_null_controls.sh "$EXP3A_CONFIG"

    log "--- Step 8f/8g: validation gate and leakage audit ---"
    submit shell_scripts/step8/06_validate_geometry.sh "$EXP3A_CONFIG"

    log "--- Step 8g/8g: Experiment 3a final report ---"
    bash shell_scripts/step8/07_final_report.sh "$EXP3A_CONFIG"
fi

log "=== run_all: Step 8 complete ==="

STEP9_FINAL_REPORT="$(cfg_field "$EXP3B_CONFIG" outputs final_report_txt)"
STEP9_DIR="$(cfg_field "$EXP3B_CONFIG" outputs step9_dir)"
STEP9_REPORTS_DIR="$(cfg_field "$EXP3B_CONFIG" outputs reports_dir)"
STEP9_CALIB_SHARD_DIR="$(cfg_field "$EXP3B_CONFIG" realistic_noise_calibration shard_dir)"
STEP9_STEERING_SHARD_DIR="$(cfg_field "$EXP3B_CONFIG" outputs shard_dir)"
if [[ -f "$STEP9_FINAL_REPORT" ]]; then
    log "SKIP Step 9 (Experiment 3b): $STEP9_FINAL_REPORT exists"
    log "     (rm -rf $STEP9_DIR $STEP9_REPORTS_DIR to redo it)"
else
    log "--- Step 9a0: exact empirical calibration for the relative-perturbation QC flag ---"
    log "     (independent of 9a-9g; real noise-induced HuBERT shifts, not artificial steering)"
    n_calib_shards() { find "$STEP9_CALIB_SHARD_DIR" -name 'shard_*.csv' 2>/dev/null | wc -l; }
    n_calib_shards_expected() {
        awk '/^#SBATCH --array=/ {
            sub(/^#SBATCH --array=/, ""); split($0, a, "-"); print a[2] - a[1] + 1; exit
        }' shell_scripts/step9/00_calibrate_realistic_noise.sh
    }
    skip_if_complete "Step 9a0 (realistic-noise calibration)" "$(n_calib_shards)" "$(n_calib_shards_expected)" \
        || submit shell_scripts/step9/00_calibrate_realistic_noise.sh "$EXP3B_CONFIG"
    submit shell_scripts/step9/00b_aggregate_realistic_noise.sh "$EXP3B_CONFIG"

    log "--- Step 9a: steering index + every precondition ---"
    submit shell_scripts/step9/01_build_steering_index.sh "$EXP3B_CONFIG"

    log "--- Step 9b: nuisance directions, scales and controls ---"
    submit shell_scripts/step9/02_estimate_directions.sh "$EXP3B_CONFIG"

    log "--- Step 9c: GPU steering pass (GPU array) ---"
    n_steering_shards() { find "$STEP9_STEERING_SHARD_DIR" -name 'run_metadata_*.json' 2>/dev/null | wc -l; }
    n_steering_shards_expected() {
        awk '/^#SBATCH --array=/ {
            sub(/^#SBATCH --array=/, ""); split($0, a, "-"); print a[2] - a[1] + 1; exit
        }' shell_scripts/step9/03_run_steering.sh
    }
    skip_if_complete "Step 9c (steering)" "$(n_steering_shards)" "$(n_steering_shards_expected)" \
        || submit shell_scripts/step9/03_run_steering.sh "$EXP3B_CONFIG"

    log "--- Step 9d: score every pooled vector through its fold's own frozen readout ---"
    submit shell_scripts/step9/04_apply_readout.sh "$EXP3B_CONFIG"

    log "--- Step 9d2: attach the empirical realistic-noise percentile to every QC row ---"
    submit shell_scripts/step9/04b_join_realistic_noise_percentiles.sh "$EXP3B_CONFIG"

    log "--- Step 9d3: direct layer-12 steering control (CPU, no HuBERT replay) ---"
    submit shell_scripts/step9/04c_direct_layer12_control.sh "$EXP3B_CONFIG"

    log "--- Step 9e: corpus-level aggregation, dose-response, sign-flip test, controls ---"
    submit shell_scripts/step9/05_aggregate_results.sh "$EXP3B_CONFIG"

    log "--- Step 9h: E3b representation-space standardized-cosine geometry (CPU) ---"
    submit shell_scripts/step9/05b_compute_geometry.sh "$EXP3B_CONFIG"

    log "--- Step 9g: validation gate + leakage audit + final report (sections A-M) ---"
    submit shell_scripts/step9/07_validate_and_report.sh "$EXP3B_CONFIG"
fi

STEP9_ALPHA_REVERSIBILITY_CSV="$(cfg_field "$EXP3B_CONFIG" outputs alpha_reversibility_csv)"
log "--- Step 9i: alpha dose-response / monotonicity audit (section 6F, diagnostic, not gated) ---"
if [[ -f "$STEP9_ALPHA_REVERSIBILITY_CSV" ]]; then
    log "SKIP Step 9i: $STEP9_ALPHA_REVERSIBILITY_CSV exists"
    log "     (rm results/hubert/step9*/e3_alpha_*.csv to redo it)"
else
    submit shell_scripts/step9/08_alpha_dose_response_audit.sh "$EXP3B_CONFIG"
fi

log "=== run_all: Step 9 complete ==="

if [[ "${STOP_BEFORE_STEP11:-0}" == "1" ]]; then
    log "=== run_all: STOP_BEFORE_STEP11=1 -- stopping after Step 9, FINAL_TEST not opened ==="
    exit 0
fi

if [[ -f reports/step11/final_test_report.md ]]; then
    log "SKIP Step 11 (final locked test evaluation): reports/step11/final_test_report.md exists"
    log "     (rm -rf results/step11 reports/step11 to redo it -- read mcp/step11.md's warning first)"
else
    log "--- Step 11a: mandatory pre-test lock manifest (reads nothing under FINAL_TEST) ---"
    bash shell_scripts/step11/01_lock_manifest.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11b: fit final DEV-166-only models (AD readout, nuisance decoders, steering direction/scale) ---"
    submit shell_scripts/step11/02_fit_final_models.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11c: build the FINAL_TEST index -- FIRST STAGE PERMITTED TO OPEN FINAL_TEST ---"
    bash shell_scripts/step11/03_build_test_index.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11d: Test Experiment 1 -- independent nuisance decoding at layer 12 ---"
    bash shell_scripts/step11/04_test_experiment1.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11e: Test Experiment 2 -- independent counterfactual sensitivity ---"
    bash shell_scripts/step11/05_test_experiment2.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11f: Test Experiment 3A -- independent geometry ---"
    bash shell_scripts/step11/06_test_experiment3a.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11g: Test Experiment 3B GPU steering pass (GPU array, one task per stream) ---"
    n_step11_shards() { find results/step11/shards -name 'run_metadata_*.json' 2>/dev/null | wc -l; }
    n_step11_shards_expected() {
        awk '/^#SBATCH --array=/ {
            sub(/^#SBATCH --array=/, ""); split($0, a, "-"); print a[2] - a[1] + 1; exit
        }' shell_scripts/step11/07_run_steering.sh
    }
    skip_if_complete "Step 11g (steering)" "$(n_step11_shards)" "$(n_step11_shards_expected)" \
        || submit shell_scripts/step11/07_run_steering.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11h: score every pooled vector through 11b's frozen AD readout ---"
    bash shell_scripts/step11/08_apply_readout.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11i: corpus-level Test Experiment 3B results ---"
    bash shell_scripts/step11/09_aggregate_exp3b.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11 (dev-vs-test): development-vs-test comparison table ---"
    bash shell_scripts/step11/10_dev_vs_test_comparison.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11j: the required test figures ---"
    bash shell_scripts/step11/11_figures.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11k: validation gate + leakage audit ---"
    bash shell_scripts/step11/12_validate_and_report.sh "$FINAL_TEST_CONFIG"

    log "--- Step 11: the final test report (sections A-M) ---"
    bash shell_scripts/step11/13_final_report.sh "$FINAL_TEST_CONFIG"
fi

log "=== run_all: Step 11 complete ==="
log "    THE n=71 FINAL_TEST COHORT IS NOW CONSUMED. Read reports/step11/final_test_report.md."

log "--- Step 12: random-direction null (n=100), HuBERT / Wav2Vec2 / WavLM ---"
for RN_SPEC in \
    "hubert:config/step7_exp2.yaml:config/step9_random_null_only_hubert.yaml" \
    "wav2vec2:config/step7_exp2_wav2vec2.yaml:config/step9_random_null_only_wav2vec2.yaml" \
    "wavlm:config/step7_exp2_wavlm.yaml:config/step9_random_null_only_wavlm.yaml"
do
    IFS=":" read -r RN_BACKBONE RN_E2_CONFIG RN_E3_CONFIG <<< "$RN_SPEC"
    RN_E4_OUT="results/random_direction_null/e4/${RN_BACKBONE}"

    if [[ -d "$RN_E4_OUT" ]] && [[ -n "$(ls -A "$RN_E4_OUT" 2>/dev/null)" ]]; then
        log "SKIP Step 12a-12d ($RN_BACKBONE): $RN_E4_OUT already populated"
        log "     (rm -rf $RN_E4_OUT to redo it)"
    else
        log "--- Step 12a ($RN_BACKBONE): E2 random-null (build shards + aggregate) ---"
        submit shell_scripts/step7/run_random_null_e2.sh "$RN_E2_CONFIG" "$RN_BACKBONE"
        submit shell_scripts/step7/run_random_null_e2_aggregate.sh "$RN_E2_CONFIG" "$RN_BACKBONE"

        log "--- Step 12b ($RN_BACKBONE): E3 random-null (isolated 9a-9d replay) ---"
        submit shell_scripts/step9/run_random_null_only.sh "$RN_E3_CONFIG"

        log "--- Step 12c ($RN_BACKBONE): E3 random-null geometry/statistics ---"
        submit shell_scripts/step9/run_random_null_geometry_e3.sh "$RN_E3_CONFIG"

        log "--- Step 12d ($RN_BACKBONE): E4 orientation-specificity null ---"
        submit shell_scripts/step9/run_random_null_e4.sh "$RN_BACKBONE"
    fi

    log "--- Step 12e ($RN_BACKBONE): E2 flip-rate null table (CPU, always re-run) ---"
    submit shell_scripts/step7/run_random_null_e2_flip_table.sh "$RN_BACKBONE"

    log "--- Step 12f ($RN_BACKBONE): E3 flip-rate null table (CPU, always re-run) ---"
    submit shell_scripts/step9/run_random_null_e3_flip_table.sh "$RN_BACKBONE"
done
log "=== run_all: Step 12 (random-direction null) complete ==="

log "--- Step 13: cross-backbone generalization test (run_test_all.sh) ---"
submit shell_scripts/run_test_all.sh config/test_run.yaml
log "=== run_all: Step 13 (cross-backbone generalization) complete ==="
log "    Read results/test_run/07_summary.txt and results/test_run/final_results.tsv."

log "=== run_all: complete. Paper figures and Table 1: notebooks/paper_figures.ipynb ==="
