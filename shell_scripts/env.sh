REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
export ICASSP_REPO_ROOT="$REPO_ROOT"
ICASSP_CONDA_ENV="${ICASSP_CONDA_ENV:-speech_ssh}"
export ICASSP_CONDA_ENV

if [[ -n "${ICASSP_CONDA_BASE:-}" ]]; then
    source "$ICASSP_CONDA_BASE/etc/profile.d/conda.sh"
    conda activate "$ICASSP_CONDA_ENV"
elif [[ "$(basename "${CONDA_PREFIX:-}")" != "$ICASSP_CONDA_ENV" ]]; then
    if [[ -z "${CONDA_EXE:-}" ]]; then
        echo "conda not found: set ICASSP_CONDA_BASE or activate $ICASSP_CONDA_ENV" >&2
        exit 1
    fi
    source "$(dirname "$(dirname "$CONDA_EXE")")/etc/profile.d/conda.sh"
    conda activate "$ICASSP_CONDA_ENV"
fi
export ICASSP_CONDA_BASE="${ICASSP_CONDA_BASE:-}"
export LD_LIBRARY_PATH="$CONDA_PREFIX/lib:${LD_LIBRARY_PATH:-}"
