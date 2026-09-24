#!/bin/bash

set -euo pipefail

source "${ICASSP_REPO_ROOT:-$PWD}/shell_scripts/env.sh"
cd "$REPO_ROOT"

CORPUS_URL="https://www.openslr.org/resources/17/musan.tar.gz"
DEST_ROOT="data/external/openslr/SLR17_MUSAN"
NOISE_DIR="$DEST_ROOT/musan/noise"
PROVENANCE_JSON="$DEST_ROOT/download_provenance.json"

write_provenance() {
    local archive_path="$1" timestamp="$2"
    local size sha
    size=$(stat -c%s "$archive_path")
    sha=$(sha256sum "$archive_path" | cut -d' ' -f1)
    cat > "$PROVENANCE_JSON" <<EOF
{
  "dataset_name": "MUSAN",
  "openslr_id": "SLR17",
  "download_url": "$CORPUS_URL",
  "archive_filename": "musan.tar.gz",
  "local_archive_path": "$archive_path",
  "archive_size_bytes": $size,
  "local_sha256": "$sha",
  "extraction_root": "$DEST_ROOT/musan",
  "license": "CC BY 4.0",
  "download_timestamp": "$timestamp"
}
EOF
    echo "  wrote $PROVENANCE_JSON"
}

if [[ -d "$NOISE_DIR" && -n "$(find "$NOISE_DIR" -iname '*.wav' -print -quit 2>/dev/null)" ]]; then
    echo "[$(date '+%Y-%m-%d %H:%M:%S')] SKIP: $NOISE_DIR already populated "
    echo "(delete it to re-download)"
    if [[ ! -f "$PROVENANCE_JSON" ]]; then
        echo "  WARNING: no provenance JSON found and the downloaded archive is not" \
             "kept on disk (deleted after extraction); "\
             "external_acoustic_datasets_manifest.csv will show this dataset's" \
             "archive fields as NA. Delete $NOISE_DIR and re-run this script to" \
             "regenerate provenance from a fresh download."
    fi
    exit 0
fi

mkdir -p "$DEST_ROOT"
TMP_DIR="$(mktemp -d)"
trap 'rm -rf "$TMP_DIR"' EXIT

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Downloading $CORPUS_URL ..."
ARCHIVE_PATH="$TMP_DIR/musan.tar.gz"
if command -v wget >/dev/null 2>&1; then
    wget -q --show-progress -O "$ARCHIVE_PATH" "$CORPUS_URL"
else
    curl -fL -o "$ARCHIVE_PATH" "$CORPUS_URL"
fi
write_provenance "$ARCHIVE_PATH" "$(date '+%Y-%m-%dT%H:%M:%S')"

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Extracting musan/noise/ only "
echo "(musan/music/ and musan/speech/ are skipped -- not eligible for SNR_REAL) ..."
tar -xzf "$ARCHIVE_PATH" -C "$TMP_DIR" musan/noise

rm -rf "$DEST_ROOT/musan/noise"
mkdir -p "$DEST_ROOT/musan"
mv "$TMP_DIR/musan/noise" "$NOISE_DIR"

n_noise=$(find "$NOISE_DIR" -iname '*.wav' | wc -l)

echo "[$(date '+%Y-%m-%d %H:%M:%S')] Done."
echo "  $NOISE_DIR: $n_noise wav file(s)"
echo "Next: sbatch shell_scripts/step6/01_build_synthetic_index.sh"
