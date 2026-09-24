#!/usr/bin/env bash
#SBATCH --job-name=run_random_null_only
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=4
#SBATCH --partition=bethge,cpu-galvani
#SBATCH --mem=16G
#SBATCH --time=20:00:00
#SBATCH --output=logs/%x_%A_%j.out
#SBATCH --error=logs/%x_%A_%j.err

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"
cd "$REPO_ROOT"
mkdir -p logs

CONFIG="${1:?usage: run_random_null_only.sh <path to config/step9_random_null_only_<backbone>.yaml>}"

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

BACKBONE="$(awk '/^backbone:/ { print $2; exit }' "$CONFIG")"
: "${BACKBONE:?could not read the top-level backbone: field from $CONFIG}"
MYLOGS="logs/step9_random_null_only/${BACKBONE}"
STASH="${MYLOGS}/.stashed_shared_logs"
mkdir -p "$MYLOGS" "$STASH"

stash_logs() {
    local pattern="$1" f
    for f in $pattern; do
        [[ -e "$f" ]] && mv "$f" "$STASH/$(basename "$f")"
    done
    return 0
}

harvest_logs() {
    local pattern="$1" f
    for f in $pattern; do
        [[ -e "$f" ]] || continue
        cp "$f" "$MYLOGS/$(basename "$f")"
        rm -f "$f"
    done
    local g
    for g in "$STASH"/*; do
        [[ -e "$g" ]] || continue
        mv "$g" "logs/$(basename "$g")"
    done
    return 0
}

run_stage() {
    local pattern="$1"; shift
    stash_logs "$pattern"
    local rc=0
    "$@" || rc=$?
    harvest_logs "$pattern"
    return $rc
}

log "=== run_random_null_only: start (config: $CONFIG, backbone: $BACKBONE) ==="
log "--- effective control plan ---"
awk '
    /^controls:/            { inctrl = 1 }
    inctrl && /^[A-Za-z_]/ && !/^controls:/ { inctrl = 0 }
    inctrl && /^  [a-z_]+:/ { fam = $1 }
    inctrl && /^    (enabled|n_draws|n_permutations|alphas|seed):/ {
        printf "    %-28s %s\n", fam, $0
    }
    /^exploratory_layer_sweep:/ { insweep = 1; next }
    insweep && /^[A-Za-z_]/ { insweep = 0 }
    insweep && /^  enabled:/ { printf "    %-28s %s\n", "exploratory_layer_sweep:", $0 }
' "$CONFIG"

STEP9_STEERING_SHARD_DIR="$(cfg_field "$CONFIG" outputs shard_dir)"

log "--- 9a: steering index + every precondition (CPU) ---"
run_stage "logs/step9_01_build_steering_index.log" \
    submit shell_scripts/step9/01_build_steering_index.sh "$CONFIG"

log "--- 9b: directions, scales and the 100 random unit directions (CPU) ---"
run_stage "logs/step9_02_estimate_directions.log" \
    submit shell_scripts/step9/02_estimate_directions.sh "$CONFIG"

log "--- 9c: GPU steering pass (GPU array 0-14) ---"
n_steering_shards() { find "$STEP9_STEERING_SHARD_DIR" -name 'run_metadata_*.json' 2>/dev/null | wc -l; }
n_steering_shards_expected() {
    awk '/^#SBATCH --array=/ {
        sub(/^#SBATCH --array=/, ""); split($0, a, "-"); print a[2] - a[1] + 1; exit
    }' shell_scripts/step9/03_run_steering.sh
}
if ! skip_if_complete "9c (steering)" "$(n_steering_shards)" "$(n_steering_shards_expected)"; then
    run_stage "logs/step9_03_run_steering_shard*.log" \
        submit shell_scripts/step9/03_run_steering.sh "$CONFIG"
fi

log "--- 9d: score every pooled vector through its fold's own frozen readout (CPU) ---"
run_stage "logs/step9_04_apply_readout.log" \
    submit shell_scripts/step9/04_apply_readout.sh "$CONFIG"

log "=== run_random_null_only complete (config: $CONFIG) ==="
log "    next: sbatch shell_scripts/step9/run_random_null_geometry_e3.sh $CONFIG"
