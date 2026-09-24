#!/bin/bash

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"
cd "$REPO_ROOT"

CORPUS_URL="https://www.openslr.org/resources/28/rirs_noises.zip"
DEST_ROOT="data/external/RIRS_NOISES"
REAL_RIR_DIR="$DEST_ROOT/RIRS_NOISES/real_rirs_isotropic_noises"
PROVENANCE_JSON="$DEST_ROOT/download_provenance.json"

write_provenance() {
    local archive_path="$1" timestamp="$2"
    local size sha
    size=$(stat -c%s "$archive_path")
    sha=$(sha256sum "$archive_path" | cut -d' ' -f1)
    cat > "$PROVENANCE_JSON" <<EOF
{
  "dataset_name": "RIRS_NOISES",
  "openslr_id": "SLR28",
  "download_url": "$CORPUS_URL",
  "archive_filename": "rirs_noises.zip",
  "local_archive_path": "$archive_path",
  "archive_size_bytes": $size,
  "local_sha256": "$sha",
  "extraction_root": "$DEST_ROOT/RIRS_NOISES",
  "license": "Apache 2.0",
  "download_timestamp": "$timestamp"
}
EOF
    echo "  wrote $PROVENANCE_JSON"
}

if [[ -d "$REAL_RIR_DIR" && -n "$(ls -A "$REAL_RIR_DIR" 2>/dev/null)" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $REAL_RIR_DIR "
    echo "already populated (delete it to re-download)"
    if [[ ! -f "$PROVENANCE_JSON" ]]; then
        LEFTOVER_ZIP=$(find "$DEST_ROOT" -maxdepth 1 -iname 'rirs_noises.zip*' | sort | head -n1)
        if [[ -n "$LEFTOVER_ZIP" ]]; then
            echo "  backfilling provenance from leftover archive $LEFTOVER_ZIP ..."
            write_provenance "$LEFTOVER_ZIP" "$(date -r "$LEFTOVER_ZIP" '+%Y-%m-%dT%H:%M:%S')"
        else
            echo "  WARNING: no provenance JSON and no leftover archive found;" \
                 "external_acoustic_datasets_manifest.csv will show this dataset's" \
                 "archive fields as NA."
        fi
    fi
    exit 0
fi

mkdir -p "$DEST_ROOT"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Downloading $CORPUS_URL ..."
ZIP_PATH="$TMP_DIR/rirs_noises.zip"
if command -v wget >/dev/null 2>&1; then
    wget -q --show-progress -O "$ZIP_PATH" "$CORPUS_URL"
else
    curl -fL -o "$ZIP_PATH" "$CORPUS_URL"
fi
write_provenance "$ZIP_PATH" "$(date '+%Y-%m-%dT%H:%M:%S')"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Extracting real_rirs_isotropic_noises/ only "
echo "(pointsource_noises/ and simulated_rirs/ are skipped -- unused here) ..."
unzip -q "$ZIP_PATH" "RIRS_NOISES/real_rirs_isotropic_noises/*" -d "$TMP_DIR"

rm -rf "$REAL_RIR_DIR"
mkdir -p "$DEST_ROOT/RIRS_NOISES"
mv "$TMP_DIR/RIRS_NOISES/real_rirs_isotropic_noises" "$REAL_RIR_DIR"

n_rir=$(find "$REAL_RIR_DIR" -iname '*.wav' | wc -l)

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done."
echo "  $REAL_RIR_DIR: $n_rir wav file(s)"
echo "Next: bash shell_scripts/step6/00b_fetch_musan.sh"
