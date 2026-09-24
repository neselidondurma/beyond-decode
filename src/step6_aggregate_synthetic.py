#!/usr/bin/env python3
import argparse
import glob
import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step6_synthesis import sec_to_sample  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

TIMESTAMP_KEYS = ["start_sec", "end_sec", "duration_sec",
                  "start_sample", "end_sample", "n_samples"]

SIL_MANIFEST_COLUMNS = [
    "participant_id", "partition", "source_audio", "chunk_id", "chunk_path",
    "start_sec", "end_sec", "duration_sec", "vad_positive", "segment_label",
    "sample_rate_hz", "channels", "n_samples",
]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def die(msg):
    print(f"\nSTEP 6c FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def read_shards(pattern):
    paths = sorted(glob.glob(str(resolve(pattern.format(shard="*")))))
    if not paths:
        die(f"no shard files match {pattern.format(shard='*')}. "
            "Has the generation array finished?")
    frames = [pd.read_csv(p) for p in paths]
    return pd.concat(frames, ignore_index=True), paths


def original_audio_rows(cfg, index, columns):
    rows = []
    for pid, group in index.groupby("participant_id", sort=False):
        first = group.iloc[0]
        row = {c: "NA" for c in columns}
        row.update({
            "participant_id": pid,
            "partition": first["partition"],
            "condition": "ORIGINAL",
            "distortion": "none",
            "strength": "none",
            "original_full_path": first["original_full_path"],
            "synthetic_full_path": first["original_full_path"],
            "original_num_samples": int(first["original_num_samples"]),
            "synthetic_num_samples": int(first["original_num_samples"]),
            "sample_rate_hz": int(first["sample_rate_hz"]),
            "clip_guard_scale": 1.0,
            "status": "original_not_regenerated",
        })
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def original_segment_rows(cfg, manifest, columns, stream):
    sample_rate = int(cfg["sample_rate_hz"])
    rows = []
    for chunk in manifest.itertuples(index=False):
        row = {c: "NA" for c in columns}
        row.update({
            "participant_id": chunk.participant_id,
            "partition": chunk.partition,
            "condition": "ORIGINAL",
            "distortion": "none",
            "strength": "none",
            "stream": stream,
            "segment_id": chunk.chunk_id,
            "start_sec": float(chunk.start_sec),
            "end_sec": float(chunk.end_sec),
            "duration_sec": float(chunk.duration_sec),
            "start_sample": sec_to_sample(chunk.start_sec, sample_rate),
            "end_sample": sec_to_sample(chunk.end_sec, sample_rate),
            "n_samples": int(chunk.n_samples),
            "source_full_path": chunk.source_audio,
            "output_chunk_path": chunk.chunk_path,
            "status": "original_not_regenerated",
        })
        rows.append(row)
    return pd.DataFrame(rows, columns=columns)


def assert_timestamp_identity(segments, expected_conditions):
    problems = []
    n_expected = len(expected_conditions)

    counts = segments.groupby(["participant_id", "stream", "segment_id"]).size()
    short = counts[counts != n_expected]
    if len(short):
        example = short.index[0]
        problems.append(
            f"{len(short)} (participant, stream, segment) key(s) do not appear in "
            f"exactly {n_expected} conditions, e.g. {example} appears "
            f"{int(short.iloc[0])} time(s)")

    dupes = segments.groupby(
        ["participant_id", "stream", "segment_id", "condition"]).size()
    dupes = dupes[dupes > 1]
    if len(dupes):
        problems.append(f"{len(dupes)} (segment, condition) pair(s) appear more than "
                        f"once, e.g. {dupes.index[0]}")

    for key in TIMESTAMP_KEYS:
        spread = segments.groupby(["participant_id", "stream", "segment_id"])[key].nunique()
        bad = spread[spread > 1]
        if len(bad):
            problems.append(f"{len(bad)} segment(s) whose {key} differs between "
                            f"conditions, e.g. {bad.index[0]}")

    collisions = segments.groupby("output_chunk_path").size()
    collisions = collisions[collisions > 1]
    if len(collisions):
        problems.append(f"{len(collisions)} output chunk path(s) written by more than "
                        f"one segment, e.g. {collisions.index[0]}")
    return problems


def aggregate(cfg):
    outputs = cfg["outputs"]
    audio_columns = outputs["audio_manifest_columns"]
    segment_columns = outputs["segment_manifest_columns"]

    print("STEP 6c -- CANONICAL SYNTHETIC MANIFESTS")

    index = pd.read_csv(resolve(outputs["generation_index_csv"]))
    pat = pd.read_csv(resolve(cfg["input"]["pat_manifest_csv"]))
    sil_enabled = bool(cfg["streams"].get("SIL", {}).get("enabled", False))
    sil = (pd.read_csv(resolve(cfg["input"]["sil_manifest_csv"])) if sil_enabled
           else pd.DataFrame(columns=SIL_MANIFEST_COLUMNS))
    audio, audio_paths = read_shards(outputs["shard_audio_manifest_pattern"])
    segments, segment_paths = read_shards(outputs["shard_segment_manifest_pattern"])
    print(f"  shards          : {len(audio_paths)} audio, {len(segment_paths)} segment")
    print(f"  synthetic rows  : {len(audio)} audio, {len(segments)} segment")

    expected = set(zip(index["participant_id"], index["condition"]))
    produced = set(zip(audio["participant_id"], audio["condition"]))
    missing = expected - produced
    if missing:
        sample = sorted(missing)[:5]
        die(f"{len(missing)} (participant, condition) pair(s) in the index have no "
            f"manifest row, e.g. {sample}. The generation array is incomplete.")
    extra = produced - expected
    if extra:
        die(f"{len(extra)} manifest row(s) not in the index, e.g. {sorted(extra)[:5]}")

    dupes = audio.groupby(["participant_id", "condition"]).size()
    dupes = dupes[dupes > 1]
    if len(dupes):
        die(f"{len(dupes)} (participant, condition) pair(s) appear in more than one "
            f"shard, e.g. {dupes.index[0]}. The shards overlap.")

    audio = pd.concat([original_audio_rows(cfg, index, audio_columns),
                       audio.reindex(columns=audio_columns)], ignore_index=True)
    segments = pd.concat([original_segment_rows(cfg, pat, segment_columns, "PAT"),
                          original_segment_rows(cfg, sil, segment_columns, "SIL"),
                          segments.reindex(columns=segment_columns)], ignore_index=True)

    materialised = [c for c in cfg["conditions"] if c in set(audio["condition"])]
    print(f"  conditions      : {len(materialised)} materialised "
          f"({', '.join(materialised)})")

    problems = assert_timestamp_identity(segments, materialised)
    if problems:
        die("the five conditions are NOT the same segments of the same recordings:\n"
            "    - " + "\n    - ".join(problems))
    n_keys = segments.groupby(["participant_id", "stream", "segment_id"]).ngroups
    print(f"  section 22      : verified, {n_keys} segments identical in timestamp "
          f"across all {len(materialised)} conditions")

    synth = audio[audio["condition"] != "ORIGINAL"]
    mismatch = synth[synth["original_num_samples"].astype(int)
                     != synth["synthetic_num_samples"].astype(int)]
    if len(mismatch):
        die(f"{len(mismatch)} synthetic recording(s) changed length, e.g. "
            f"{mismatch.iloc[0]['participant_id']} {mismatch.iloc[0]['condition']}")
    print(f"  section 8       : verified, all {len(synth)} synthetic recordings "
          f"preserve the original sample count")

    snr = audio[audio["distortion"] == "snr_additive"]
    if len(snr):
        seeds = snr.groupby("participant_id")["noise_seed"].nunique()
        if (seeds > 1).any():
            die(f"{int((seeds > 1).sum())} participant(s) received more than one noise "
                f"seed across SNR strengths, e.g. {seeds[seeds > 1].index[0]}")
        ids = snr.groupby("participant_id")["noise_id"].nunique()
        if (ids > 1).any():
            die(f"noise_id differs across strengths for "
                f"{int((ids > 1).sum())} participant(s)")
        alphas = snr.groupby("participant_id")["snr_alpha"].nunique()
        if (alphas < 2).any():
            die(f"{int((alphas < 2).sum())} participant(s) got the same noise gain at "
                f"both strengths, e.g. {alphas[alphas < 2].index[0]}")
        print(f"  section 5       : verified, one noise realization per participant, "
              f"two distinct gains")

    audio = audio.sort_values(["partition", "participant_id", "condition"])
    segments = segments.sort_values(
        ["partition", "participant_id", "condition", "segment_id"])
    audio_out = resolve(outputs["audio_manifest_csv"])
    segment_out = resolve(outputs["segment_manifest_csv"])
    audio_out.parent.mkdir(parents=True, exist_ok=True)
    audio.to_csv(audio_out, index=False)
    segments.to_csv(segment_out, index=False)

    failures = sorted(glob.glob(str(resolve(outputs["shard_dir"]) / "failures_shard*.csv")))
    n_failures = 0
    if failures:
        merged = pd.concat([pd.read_csv(p) for p in failures], ignore_index=True)
        merged.to_csv(resolve(outputs["failures_csv"]), index=False)
        n_failures = len(merged)
        print(f"  FAILURES        : {n_failures} -> {outputs['failures_csv']}")

    print(f"\n  {len(audio)} audio rows   -> {outputs['audio_manifest_csv']}")
    print(audio.groupby(["condition", "partition"]).size().to_string())
    print(f"\n  {len(segments)} segment rows -> {outputs['segment_manifest_csv']}")

    metadata = {
        "step": "6c",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_audio_rows": int(len(audio)),
        "n_segment_rows": int(len(segments)),
        "n_participants": int(audio["participant_id"].nunique()),
        "conditions_materialised": materialised,
        "n_segments_per_condition": int(n_keys),
        "n_failures": n_failures,
        "timestamp_identity_verified": True,
        "sample_count_preserved": True,
        "vad_rerun": False,
    }
    with open(resolve(outputs["shard_dir"]) / "aggregate_metadata.json", "w") as f:
        json.dump(metadata, f, indent=2, default=str)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step6_synthetic.yaml")
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    cfg["_config_path"] = args.config
    aggregate(cfg)


if __name__ == "__main__":
    main()
