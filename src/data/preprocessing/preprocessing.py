#!/usr/bin/env python3
import argparse
import os
import sys
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf

TARGET_SR = 16000


def preprocess_audio(path, target_sr=TARGET_SR):
    x, sr = sf.read(path, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != target_sr:
        x = librosa.resample(x, orig_sr=sr, target_sr=target_sr)
    return x.astype(np.float32)


def out_path_for(path):
    path = Path(path)
    return path.parent / "preprocessed" / path.name


def process_file(manifest_row, target_sr=TARGET_SR):
    row = dict(manifest_row)
    src = Path(row["path"])
    dst = out_path_for(src)
    row["preprocessed_path"] = str(dst)
    row["preprocess_error"] = ""

    if dst.exists():
        return row

    try:
        audio = preprocess_audio(src, target_sr)
        dst.parent.mkdir(parents=True, exist_ok=True)
        tmp_dst = dst.with_name(f"{dst.name}.tmp.{os.getpid()}")
        sf.write(tmp_dst, audio, target_sr, subtype="FLOAT", format="WAV")
        tmp_dst.rename(dst)
    except Exception as e:
        row["preprocess_error"] = f"{type(e).__name__}: {e}"

    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True,
                         help="Manifest csv (path,dataset,group,filename,...)")
    parser.add_argument("--out-csv", required=True,
                         help="Output manifest csv (adds preprocessed_path/preprocess_error columns)")
    parser.add_argument("--target-sr", type=int, default=TARGET_SR,
                         help=f"Output sample rate in Hz (default: {TARGET_SR})")
    args = parser.parse_args()

    out_csv = Path(args.out_csv)
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    manifest = pd.read_csv(args.manifest)
    if manifest.empty:
        print(f"Manifest {args.manifest} has no rows", file=sys.stderr)
        sys.exit(1)

    records = manifest.to_dict("records")
    rows = []
    for i, rec in enumerate(records, 1):
        print(f"[{i}/{len(records)}] {rec['group']}/{rec['filename']}", file=sys.stderr)
        rows.append(process_file(rec, args.target_sr))

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    n_err = (df["preprocess_error"] != "").sum()
    print(f"\nWrote {len(df)} rows to {out_csv} ({n_err} with errors)", file=sys.stderr)


if __name__ == "__main__":
    main()
