#!/usr/bin/env python3
import argparse
import glob
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def die(msg):
    print(f"\nSTEP 4c FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def read_shards(pattern, columns):
    paths = sorted(glob.glob(str(resolve(pattern.format(shard="*")))))
    frames = [pd.read_csv(p) for p in paths]
    frames = [f for f in frames if not f.empty]
    if not frames:
        return pd.DataFrame(columns=columns), paths
    return pd.concat(frames, ignore_index=True), paths


def row_from_npz(row, cfg):
    path = resolve(row["feature_path"])
    if not path.exists():
        return None
    with np.load(path, allow_pickle=False) as z:
        meta = json.loads(str(z["meta_json"]))
        shape = z["embeddings"].shape
    if list(shape) != list(cfg["validation"]["assert_feature_shape"]):
        return None
    return {
        "participant_id": row["participant_id"], "partition": row["partition"],
        "dataset_id": row["dataset_id"], "condition": row["condition"],
        "distortion": row["distortion"], "strength": row["strength"],
        "stream": row["stream"], "feature_path": row["feature_path"],
        "n_source_segments": meta.get("n_source_segments"),
        "n_pooled_segments": meta.get("n_pooled_segments"),
        "n_subframe_segments": meta.get("n_subframe_segments"),
        "audio_duration_sec": meta.get("audio_duration_sec"),
        "pooled_duration_sec": meta.get("pooled_duration_sec"),
        "total_valid_hubert_frames": meta.get("total_valid_hubert_frames"),
        "n_processing_windows": meta.get("n_processing_windows"),
        "n_layers": meta.get("n_layers"), "hidden_dim": meta.get("hidden_dim"),
        "pooling_method": meta.get("pooling_method"),
        "chunk_seconds": meta.get("chunk_seconds"),
        "overlap_seconds": meta.get("overlap_seconds"),
        "sample_rate_hz": meta.get("sample_rate"),
        "model_id": meta.get("model_id"), "device": meta.get("device"),
        "status": (cfg["degenerate"]["participant_status_with_subframe"]
                   if meta.get("n_subframe_segments") else "ok"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step4_features.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]

    index_path = resolve(out["extraction_index_csv"])
    if not index_path.exists():
        die(f"{index_path} missing -- run src/step4_build_feature_index.py first")
    index = pd.read_csv(index_path)

    manifest, manifest_shards = read_shards(out["shard_manifest_pattern"],
                                            out["manifest_columns"])
    audit, audit_shards = read_shards(out["shard_audit_pattern"],
                                      out["chunk_audit_columns"])
    if not manifest_shards:
        die(f"no shard manifests under {out['shard_dir']} -- run "
            f"shell_scripts/step4/02_extract_hubert_features.sh first")

    dup = manifest.duplicated(subset=["dataset_id", "participant_id"])
    if dup.any():
        die(f"{int(dup.sum())} duplicated (dataset_id, participant_id) row(s) across "
            f"shards -- shards must partition the index, not overlap")

    policy = cfg["resume"]["policy"]
    may_recover = policy == "validate_then_skip"

    have = set(zip(manifest["dataset_id"], manifest["participant_id"]))
    recovered, missing = [], []
    for row in index.to_dict("records"):
        key = (row["dataset_id"], row["participant_id"])
        if key in have:
            continue
        rebuilt = row_from_npz(row, cfg) if may_recover else None
        if rebuilt is None:
            missing.append(row)
        else:
            recovered.append(rebuilt)
    if recovered:
        manifest = pd.concat([manifest, pd.DataFrame(recovered)], ignore_index=True)
    for row in missing:
        manifest = pd.concat([manifest, pd.DataFrame([{
            **{c: "" for c in out["manifest_columns"]},
            "participant_id": row["participant_id"], "partition": row["partition"],
            "dataset_id": row["dataset_id"], "condition": row["condition"],
            "distortion": row["distortion"], "strength": row["strength"],
            "stream": row["stream"], "feature_path": row["feature_path"],
            "n_source_segments": row["n_source_segments"],
            "total_valid_hubert_frames": 0, "status": "MISSING",
        }])], ignore_index=True)

    manifest = manifest[out["manifest_columns"]].sort_values(
        ["dataset_id", "partition", "participant_id"], kind="mergesort"
    ).reset_index(drop=True)
    if not audit.empty:
        audit = audit[out["chunk_audit_columns"]].sort_values(
            ["dataset_id", "participant_id", "segment_id"], kind="mergesort"
        ).reset_index(drop=True)

    resolve(out["feature_manifest_csv"]).parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(resolve(out["feature_manifest_csv"]), index=False)
    audit.to_csv(resolve(out["chunk_audit_csv"]), index=False)

    failure_paths = sorted(glob.glob(
        str(resolve(str(Path(out["failures_csv"]).with_suffix("")) + "_shard*.csv"))))
    failures = (pd.concat([pd.read_csv(p) for p in failure_paths], ignore_index=True)
                if failure_paths else
                pd.DataFrame(columns=["participant_id", "partition", "dataset_id",
                                      "stream", "segment_id", "failure_reason"]))
    failures.to_csv(resolve(out["failures_csv"]), index=False)

    shard_meta = []
    for p in sorted(glob.glob(str(resolve(out["shard_metadata_pattern"].format(shard="*"))))):
        with open(p) as f:
            shard_meta.append(json.load(f))
    devices = sorted({m["device"] for m in shard_meta})
    metadata = {
        "step": "step4_hubert_feature_extraction",
        "config": str(args.config),
        "model_meta": shard_meta[0]["model_meta"] if shard_meta else {},
        "preflight": shard_meta[0]["preflight"] if shard_meta else {},
        "devices_used": devices,
        "cpu_fallback_detected": any(d.startswith("cpu") for d in devices),
        "n_shards": len(shard_meta),
        "shards": [{k: m[k] for k in ("shard", "num_shards", "device", "n_assigned",
                                      "n_written", "n_skipped_up_to_date",
                                      "n_failed_segments", "elapsed_sec")}
                   for m in shard_meta],
        "n_datasets": int(manifest["dataset_id"].nunique()),
        "n_feature_files": int((manifest["status"].isin(
            ["ok", cfg["degenerate"]["participant_status_with_subframe"]])).sum()),
        "n_manifest_rows": len(manifest),
        "n_rows_recovered_from_npz": len(recovered),
        "n_missing": len(missing),
        "n_failed_segments": len(failures),
        "total_valid_hubert_frames": int(
            pd.to_numeric(manifest["total_valid_hubert_frames"], errors="coerce")
            .fillna(0).sum()),
    }
    with open(resolve(out["run_metadata_json"]), "w") as f:
        json.dump(metadata, f, indent=2)

    print("\nSTEP 4c -- FEATURE MANIFEST\n")
    print(f"  shards merged      {len(manifest_shards)} manifest, {len(audit_shards)} audit")
    for dataset_id, g in manifest.groupby("dataset_id", sort=True):
        print(f"  {dataset_id:<22} {len(g):>4} rows  {g['status'].value_counts().to_dict()}")
    if recovered:
        print(f"\n  {len(recovered)} row(s) rebuilt from existing npz metadata (resumed run)")
    if missing:
        print(f"  {len(missing)} participant-dataset(s) MISSING -- the gate will fail")
    if len(failures):
        print(f"  {len(failures)} failed segment(s) -> {out['failures_csv']}")
    if metadata["cpu_fallback_detected"]:
        print("\n  WARNING: a shard ran on CPU -- check devices_used in the run metadata")
    print(f"\n  manifest    {out['feature_manifest_csv']}")
    print(f"  chunk audit {out['chunk_audit_csv']} ({len(audit)} rows)")
    print(f"  failures    {out['failures_csv']}")
    print(f"  provenance  {out['run_metadata_json']}\n")


if __name__ == "__main__":
    main()
