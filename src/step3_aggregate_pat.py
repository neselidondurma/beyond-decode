#!/usr/bin/env python3
import argparse
import datetime as dt
import glob
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ASSUMED_PAR = "missing_segmentation_assumed_par"
SRC_MANUAL = "manual_segmentation_verified"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def git_revision():
    try:
        rev = subprocess.run(["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
                             capture_output=True, text=True, timeout=10).stdout.strip()
        dirty = subprocess.run(["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
                               capture_output=True, text=True, timeout=10).stdout.strip()
        return f"{rev}{'-dirty' if dirty else ''}" if rev else "unknown"
    except Exception:
        return "unknown"


def die(msg):
    print(f"\nSTEP 3e FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/pat_streams.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]
    vad_cfg = load_config(resolve(cfg["input"]["vad_config"]))

    inv = pd.read_csv(resolve(out["vad_inventory_csv"]))
    inv["recording_id"] = inv["recording_id"].astype(str)

    pattern = str(resolve(out["shard_manifest_pattern"].format(shard="*")))
    shard_files = sorted(glob.glob(pattern))
    if not shard_files:
        die(f"no shard manifests matched {pattern}\n"
            f"Run shell_scripts/step3/04_extract_pat_chunks.sh first.")
    man = pd.concat([pd.read_csv(f) for f in shard_files], ignore_index=True)
    man["participant_id"] = man["participant_id"].astype(str)

    print(f"  merged {len(shard_files)} shard manifest(s), {len(man)} chunk rows")

    man = man.sort_values(["partition", "participant_id", "start_sec"],
                          kind="mergesort").reset_index(drop=True)
    man = man[out["manifest_columns"]]
    man_path = resolve(out["manifest_csv"])
    man.to_csv(man_path, index=False)

    bad_files = sorted(glob.glob(str(resolve(out["shard_dir"]) /
                                     "pat_invalid_shard*.csv")))
    extraction_bad = pd.concat([pd.read_csv(f) for f in bad_files],
                               ignore_index=True) if bad_files else pd.DataFrame()
    audit_path = resolve(out["invalid_intervals_csv"])
    audit_bad = pd.read_csv(audit_path) if audit_path.is_file() else pd.DataFrame()
    if len(extraction_bad):
        combined = pd.concat([audit_bad, extraction_bad], ignore_index=True)
        combined.to_csv(audit_path, index=False)

    very_short = float(cfg["short_chunks"]["very_short_sec"])
    zero_label = cfg["zero_pat"]["status_label"]
    by_pid = dict(list(man.groupby("participant_id")))

    rows = []
    for rec in inv.itertuples():
        pid = rec.recording_id
        g = by_pid.get(pid)
        full_dur = float(rec.duration_sec)
        if g is None or g.empty:
            rows.append({
                "participant_id": pid, "partition": rec.partition,
                "n_pat_chunks": 0, "total_pat_duration_sec": 0.0,
                "full_duration_sec": full_dur, "pat_fraction": 0.0,
                "status": zero_label,
                "segmentation_status": "annotated" if rec.has_annotation
                                       else "assumed_par",
                "n_very_short_chunks": 0, "min_chunk_sec": np.nan,
                "median_chunk_sec": np.nan, "max_chunk_sec": np.nan,
            })
            continue
        d = g["duration_sec"].astype(float)
        assumed = (g["segmentation_source"] == SRC_ASSUMED_PAR).any()
        manual = (g["segmentation_source"] == SRC_MANUAL).any()
        rows.append({
            "participant_id": pid, "partition": rec.partition,
            "n_pat_chunks": int(len(g)),
            "total_pat_duration_sec": float(d.sum()),
            "full_duration_sec": full_dur,
            "pat_fraction": float(d.sum() / full_dur) if full_dur > 0 else np.nan,
            "status": "ok",
            "segmentation_status": ("assumed_par" if assumed
                                    else "manual_verified" if manual
                                    else "annotated"),
            "n_very_short_chunks": int((d < very_short).sum()),
            "min_chunk_sec": float(d.min()),
            "median_chunk_sec": float(d.median()),
            "max_chunk_sec": float(d.max()),
        })

    summary = pd.DataFrame(rows, columns=out["summary_columns"])
    summary = summary.sort_values(["partition", "participant_id"],
                                  kind="mergesort").reset_index(drop=True)
    summary_path = resolve(out["participant_summary_csv"])
    summary.to_csv(summary_path, index=False)

    d = man["duration_sec"].astype(float)
    qs = cfg["short_chunks"]["report_quantiles"]
    metadata = {
        "step": "step3_pat_stream_generation",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_revision": git_revision(),
        "config_path": "config/pat_streams.yaml",
        "config": cfg,
        "vad_config": vad_cfg,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "n_shard_manifests": len(shard_files),
        "concatenation_performed": False,
        "audio": {
            "sample_rate_hz": int(cfg["audio"]["expected_sample_rate_hz"]),
            "channels": int(cfg["audio"]["expected_channels"]),
            "subtype": cfg["audio"]["output_subtype"],
            "source": "Step 1 preprocessed audio; chunks are byte-exact slices",
            "resampling_applied": False,
            "normalisation_applied": False,
        },
        "counts": {
            p: {
                "participants": int((summary.partition == p).sum()),
                "with_chunks": int(((summary.partition == p) &
                                    (summary.n_pat_chunks > 0)).sum()),
                "zero_pat": int(((summary.partition == p) &
                                 (summary.n_pat_chunks == 0)).sum()),
                "chunks": int((man.partition == p).sum()),
                "pat_duration_sec": float(
                    man.loc[man.partition == p, "duration_sec"].sum()),
            }
            for p in cfg["partitions"]
        },
        "chunk_duration_sec": {f"q{q}": float(d.quantile(q)) for q in qs} if len(d) else {},
        "outputs": {
            "manifest_csv": out["manifest_csv"],
            "participant_summary_csv": out["participant_summary_csv"],
        },
    }
    meta_path = resolve(out["run_metadata_json"])
    meta_path.write_text(json.dumps(metadata, indent=2, default=str) + "\n")

    print("")
    print("STEP 3e -- PAT MANIFEST AGGREGATION")
    print("")
    for p in cfg["partitions"]:
        c = metadata["counts"][p]
        print(f"  {p:<11} {c['participants']:>3} participants   "
              f"{c['with_chunks']:>3} with chunks   "
              f"{c['zero_pat']:>2} zero-PAT   "
              f"{c['chunks']:>5} chunks   "
              f"{c['pat_duration_sec'] / 60:8.1f} min")
    print("")
    if len(d):
        print("  CHUNK DURATION (s)   " +
              "  ".join(f"q{q} {d.quantile(q):.3f}" for q in qs))
        print(f"  very short (< {very_short}s)  "
              f"{int((d < very_short).sum())} chunk(s)")
    print("")
    assumed = summary[summary.segmentation_status == "assumed_par"]
    if len(assumed):
        print(f"  ASSUMED-PAR ({len(assumed)}) -- no shipped segmentation; all "
              f"VAD+ speech treated as participant")
        for _, r in assumed.iterrows():
            print(f"    {r['partition']}/{r['participant_id']}: "
                  f"{r['n_pat_chunks']} chunks, "
                  f"{r['total_pat_duration_sec']:.1f}s")
        print("")
    manual = summary[summary.segmentation_status == "manual_verified"]
    if len(manual):
        print(f"  MANUALLY VERIFIED ({len(manual)}) -- PAR annotation written by "
              f"us after listening, not shipped by ADReSSo")
        for _, r in manual.iterrows():
            print(f"    {r['partition']}/{r['participant_id']}: "
                  f"{r['n_pat_chunks']} chunks, "
                  f"{r['total_pat_duration_sec']:.1f}s")
        print("  See config/manual_segmentations.yaml for what was heard, by "
              "whom and when.")
        print("")
    print(f"  Wrote {man_path}")
    print(f"  Wrote {summary_path}")
    print(f"  Wrote {meta_path}")


if __name__ == "__main__":
    main()
