#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step4_pooling import RECEPTIVE_FIELD_SAMPLES, n_valid_frames  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

SEGMENT_COLUMNS = [
    "participant_id", "partition", "dataset_id", "condition", "distortion",
    "strength", "stream", "segment_id", "wav_path", "duration_sec", "n_samples",
    "sample_rate_hz", "n_expected_frames", "status",
]

INDEX_COLUMNS = [
    "participant_id", "partition", "dataset_id", "condition", "distortion",
    "strength", "stream", "feature_path", "n_source_segments", "n_usable_segments",
    "n_subframe_segments", "n_missing_segments", "audio_duration_sec",
    "pooled_duration_sec", "status",
]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def rel(path):
    p = Path(path)
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def die(msg):
    print(f"\nSTEP 4a FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def distortion_dir(cfg, condition, spec):
    if condition == "ORIGINAL":
        return cfg["outputs"]["original_dir_name"]
    return f"{spec['distortion']}/{spec['strength']}"


def feature_path(cfg, partition, condition, spec, stream, participant_id):
    return cfg["outputs"]["feature_path_pattern"].format(
        feature_root=cfg["outputs"]["feature_root"],
        model_key=cfg["model"]["key"],
        partition=partition,
        distortion_dir=distortion_dir(cfg, condition, spec),
        stream=stream,
        participant_id=participant_id,
    )


def rewrite_path(path, spec, split):
    rewrite = spec.get("path_rewrite")
    if not rewrite:
        return path
    frm = rewrite["from"].format(split=split)
    to = rewrite["to"].format(split=split)
    if frm not in path:
        die(f"path_rewrite pattern {frm!r} does not match {path!r}")
    return path.replace(frm, to, 1)


def original_segments(cfg, stream, qc, pat, sil):
    out = {pid: [] for pid in qc["participant_id"]}

    if stream == "FULL":
        for r in qc.itertuples():
            path = resolve(r.preprocessed_path)
            if not path.exists():
                out[r.participant_id].append({
                    "segment_id": r.participant_id, "wav_path": rel(path),
                    "duration_sec": float(r.duration_sec), "n_samples": 0,
                    "sample_rate_hz": 0, "status": "missing_file",
                })
                continue
            info = sf.info(str(path))
            out[r.participant_id].append({
                "segment_id": r.participant_id,
                "wav_path": rel(path),
                "duration_sec": info.frames / info.samplerate,
                "n_samples": int(info.frames),
                "sample_rate_hz": int(info.samplerate),
                "status": "ok",
            })
        return out

    if stream == "PAT":
        for r in pat.itertuples():
            out.setdefault(r.participant_id, []).append({
                "segment_id": r.chunk_id,
                "wav_path": rel(resolve(r.chunk_path)),
                "duration_sec": float(r.duration_sec),
                "n_samples": int(r.n_samples),
                "sample_rate_hz": int(r.sample_rate_hz),
                "status": "ok",
            })
        for pid in out:
            out[pid].sort(key=lambda s: s["segment_id"])
        return out

    if stream == "SIL":
        for r in sil.itertuples():
            out.setdefault(r.participant_id, []).append({
                "segment_id": r.chunk_id,
                "wav_path": rel(resolve(r.chunk_path)),
                "duration_sec": float(r.duration_sec),
                "n_samples": int(r.n_samples),
                "sample_rate_hz": int(r.sample_rate_hz),
                "status": "ok",
            })
        for pid in out:
            out[pid].sort(key=lambda s: s["segment_id"])
        return out

    die(f"stream {stream!r} has no source implementation")


def build(cfg):
    audio_cfg = cfg["audio"]
    family = cfg["model"].get("family", "wav2vec2_style")
    target_sr = int(audio_cfg["target_sample_rate_hz"])
    receptive_field = int(cfg["degenerate"]["hubert_receptive_field_samples"])
    if receptive_field != RECEPTIVE_FIELD_SAMPLES:
        die(f"config receptive field {receptive_field} != "
            f"src/step4_pooling.py's {RECEPTIVE_FIELD_SAMPLES}")
    subframe_label = cfg["degenerate"]["subframe_status_label"]
    zero_label = cfg["degenerate"]["zero_chunk_status_label"]

    qc = pd.read_csv(resolve(cfg["input"]["qc_table_csv"]))
    for partition, spec in cfg["partitions"].items():
        n = int((qc["partition"] == partition).sum())
        if n != int(spec["expected_n"]):
            die(f"{partition} has {n} participants in the QC table, expected "
                f"{spec['expected_n']}")
    partition_of = dict(zip(qc["participant_id"], qc["partition"]))
    split_of = {p: s["split"] for p, s in cfg["partitions"].items()}

    pat = pd.read_csv(resolve(cfg["input"]["pat_manifest_csv"]))
    sil = (pd.read_csv(resolve(cfg["input"]["sil_manifest_csv"]))
           if cfg["streams"].get("SIL", {}).get("enabled", False) else None)

    streams = [s for s, spec in cfg["streams"].items() if spec.get("enabled", False)]
    conditions = [c for c, spec in cfg["conditions"].items() if spec.get("enabled", False)]
    if not streams or not conditions:
        die("no enabled stream/condition pair in config/step4_features.yaml")

    base = {stream: original_segments(cfg, stream, qc, pat, sil) for stream in streams}

    segment_rows, index_rows = [], []
    for stream in streams:
        for condition in conditions:
            spec = cfg["conditions"][condition]
            dataset_id = cfg["dataset_id_pattern"].format(
                condition=condition, stream=stream)

            for pid, segments in base[stream].items():
                partition = partition_of[pid]
                split = split_of[partition]

                n_usable = n_subframe = n_missing = 0
                total_dur = pooled_dur = 0.0
                for seg in segments:
                    path = rewrite_path(seg["wav_path"], spec, split)
                    status = seg["status"]

                    if status == "ok" and not resolve(path).exists():
                        status = "missing_file"
                    if status == "ok" and seg["sample_rate_hz"] != target_sr:
                        status = "unexpected_sample_rate"
                    if status == "ok" and seg["n_samples"] < receptive_field:
                        status = subframe_label

                    frames = (n_valid_frames(seg["n_samples"], family)
                              if status == "ok" else 0)
                    if status == "ok":
                        n_usable += 1
                        pooled_dur += seg["duration_sec"]
                    elif status == subframe_label:
                        n_subframe += 1
                    else:
                        n_missing += 1
                    total_dur += seg["duration_sec"]

                    segment_rows.append({
                        "participant_id": pid, "partition": partition,
                        "dataset_id": dataset_id, "condition": condition,
                        "distortion": spec["distortion"], "strength": spec["strength"],
                        "stream": stream, "segment_id": seg["segment_id"],
                        "wav_path": path, "duration_sec": round(seg["duration_sec"], 6),
                        "n_samples": seg["n_samples"],
                        "sample_rate_hz": seg["sample_rate_hz"],
                        "n_expected_frames": frames, "status": status,
                    })

                if n_missing:
                    status = cfg["degenerate"]["incomplete_status_label"]
                elif n_usable == 0:
                    status = zero_label
                elif n_subframe:
                    status = cfg["degenerate"]["participant_status_with_subframe"]
                else:
                    status = "pending"

                index_rows.append({
                    "participant_id": pid, "partition": partition,
                    "dataset_id": dataset_id, "condition": condition,
                    "distortion": spec["distortion"], "strength": spec["strength"],
                    "stream": stream,
                    "feature_path": feature_path(cfg, partition, condition, spec,
                                                 stream, pid),
                    "n_source_segments": len(segments),
                    "n_usable_segments": n_usable,
                    "n_subframe_segments": n_subframe,
                    "n_missing_segments": n_missing,
                    "audio_duration_sec": round(total_dur, 4),
                    "pooled_duration_sec": round(pooled_dur, 4),
                    "status": status,
                })

    segments_df = pd.DataFrame(segment_rows, columns=SEGMENT_COLUMNS)
    index_df = pd.DataFrame(index_rows, columns=INDEX_COLUMNS)
    index_df = index_df.sort_values(["dataset_id", "partition", "participant_id"],
                                    kind="mergesort").reset_index(drop=True)

    for stream in streams:
        ref_id = cfg["dataset_id_pattern"].format(condition="ORIGINAL", stream=stream)
        if ref_id not in set(segments_df["dataset_id"]):
            continue
        ref = (segments_df[segments_df["dataset_id"] == ref_id]
               .groupby("participant_id")["segment_id"].apply(list).to_dict())
        for condition in conditions:
            if condition == "ORIGINAL":
                continue
            did = cfg["dataset_id_pattern"].format(condition=condition, stream=stream)
            other = (segments_df[segments_df["dataset_id"] == did]
                     .groupby("participant_id")["segment_id"].apply(list).to_dict())
            if other != ref:
                bad = [p for p in ref if ref[p] != other.get(p)]
                die(f"{did} segment ids differ from {ref_id} for {len(bad)} "
                    f"participant(s), first: {bad[:3]} -- segment identity must "
                    f"be frozen upstream (section 39)")

    return segments_df, index_df


def short_audio_audit(cfg, segments_df):
    thresholds = cfg["short_audio_audit"]["thresholds_sec"]
    chunk_seconds = float(cfg["windowing"]["chunk_seconds"])
    rows = []
    for dataset_id, g in segments_df.groupby("dataset_id", sort=True):
        d = g["duration_sec"]
        row = {
            "dataset_id": dataset_id,
            "condition": g["condition"].iloc[0],
            "stream": g["stream"].iloc[0],
            "n_participants": g["participant_id"].nunique(),
            "n_segments": len(g),
            "min_sec": round(float(d.min()), 4),
            "median_sec": round(float(d.median()), 4),
            "mean_sec": round(float(d.mean()), 4),
            "max_sec": round(float(d.max()), 4),
            "total_sec": round(float(d.sum()), 2),
        }
        for t in thresholds:
            row[f"n_under_{t:g}s"] = int((d < t).sum())
        row[f"n_over_chunk_seconds_{chunk_seconds:g}s"] = int((d > chunk_seconds).sum())
        row["n_below_receptive_field"] = int(
            (g["status"] == cfg["degenerate"]["subframe_status_label"]).sum())
        row["padded_to_chunk_seconds"] = "NO"
        rows.append(row)
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step4_features.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    segments_df, index_df = build(cfg)
    audit_df = short_audio_audit(cfg, segments_df)

    out = cfg["outputs"]
    for key in ("segment_index_csv", "extraction_index_csv", "short_audio_audit_csv"):
        resolve(out[key]).parent.mkdir(parents=True, exist_ok=True)
    segments_df.to_csv(resolve(out["segment_index_csv"]), index=False)
    index_df.to_csv(resolve(out["extraction_index_csv"]), index=False)
    audit_df.to_csv(resolve(out["short_audio_audit_csv"]), index=False)

    n_enabled = len(index_df["dataset_id"].unique())
    n_matrix = len(cfg["conditions"]) * len(cfg["streams"])
    print("\nSTEP 4a -- EXTRACTION INDEX\n")
    print(f"  dataset matrix       {n_matrix} ids "
          f"({len(cfg['conditions'])} conditions x {len(cfg['streams'])} streams)")
    print(f"  enabled now          {n_enabled}: {', '.join(sorted(index_df['dataset_id'].unique()))}")
    disabled = sorted(
        cfg["dataset_id_pattern"].format(condition=c, stream=s)
        for c in cfg["conditions"] for s in cfg["streams"]
        if not (cfg["conditions"][c].get("enabled") and cfg["streams"][s].get("enabled"))
    )
    print(f"  awaiting audio       {len(disabled)}: {', '.join(disabled)}")
    print()
    for dataset_id, g in index_df.groupby("dataset_id", sort=True):
        counts = g["status"].value_counts().to_dict()
        print(f"  {dataset_id:<24} {len(g):>4} participants, "
              f"{int(g['n_source_segments'].sum()):>5} segments, "
              f"{int(g['n_usable_segments'].sum()):>5} usable  {counts}")
    print("\n  SHORT-AUDIO AUDIT (natural segment durations; chunk_seconds is a "
          "computational maximum, not a definition of 'short')\n")
    print("  " + audit_df.to_string(index=False).replace("\n", "\n  "))
    print(f"\n  segment index    {out['segment_index_csv']}")
    print(f"  extraction index {out['extraction_index_csv']}")
    print(f"  short-audio      {out['short_audio_audit_csv']}")

    pending = int((index_df["status"] != cfg["degenerate"]["zero_chunk_status_label"]).sum())
    print(f"\n  {pending} participant-datasets to extract "
          f"({len(index_df) - pending} with no usable audio, reported not dropped)\n")


if __name__ == "__main__":
    main()
