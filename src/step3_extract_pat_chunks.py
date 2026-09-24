#!/usr/bin/env python3
import argparse
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

SRC_ASSUMED_PAR = "missing_segmentation_assumed_par"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def die(msg):
    print(f"\nSTEP 3d FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def par_rows(timeline_path, label):
    df = pd.read_csv(timeline_path, keep_default_na=False, na_values=[])
    df = df[df["label"] == label].copy()
    df["start_time"] = df["start_time"].astype(float)
    df["end_time"] = df["end_time"].astype(float)
    return df.sort_values("start_time", kind="mergesort").reset_index(drop=True)


def planned_chunks(rows, pid, duration, cfg):
    naming = cfg["naming"]
    temporal = cfg["temporal"]
    sr = int(cfg["audio"]["expected_sample_rate_hz"])
    tol = float(temporal["overshoot_tolerance_sec"])

    plan, invalid = [], []
    index = int(naming["index_from"])
    for _, r in rows.iterrows():
        start, end = float(r["start_time"]), float(r["end_time"])

        if temporal["require_start_non_negative"] and start < 0:
            invalid.append((start, end, "negative_start"))
            continue
        if temporal["require_end_after_start"] and end <= start:
            invalid.append((start, end, "end_not_after_start"))
            continue
        if end > duration + tol:
            invalid.append((start, end, "end_beyond_recording"))
        if temporal["clip_to_duration"]:
            end = min(end, duration)
            start = max(start, 0.0)
        if end <= start:
            invalid.append((start, end, "empty_after_clip"))
            continue

        i0, i1 = int(round(start * sr)), int(round(end * sr))
        if i1 - i0 < int(temporal["min_samples"]):
            invalid.append((start, end, "empty_sample_span"))
            continue

        plan.append({
            "chunk_id": naming["pattern"].format(
                participant_id=pid, index=index).removesuffix(".wav"),
            "filename": naming["pattern"].format(participant_id=pid, index=index),
            "start_sec": start,
            "end_sec": end,
            "i0": i0,
            "i1": i1,
            "segment_label": str(r["label"]),
            "segmentation_source": str(r.get("source", "")),
            "annotation_reason": str(r.get("reason", "")),
            "vad_positive": True,
        })
        index += 1
    return plan, invalid


def matches_existing(pat_dir, plan):
    if not pat_dir.is_dir():
        return False
    on_disk = sorted(p.name for p in pat_dir.glob("*.wav"))
    return on_disk == sorted(c["filename"] for c in plan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/pat_streams.yaml")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true",
                        help="rebuild every participant, ignoring the skip check")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]
    vad_cfg = load_config(resolve(cfg["input"]["vad_config"]))
    labels = vad_cfg["annotation"]["output_labels"]

    if cfg["concatenate"]:
        die("pat_streams.yaml sets concatenate: true, which section 8 of "
            "mcp/step3.md forbids and no code path here implements")
    extract = list(cfg["pat"]["extract_labels"])
    if extract != ["PAR"]:
        die(f"pat.extract_labels must be ['PAR']; got {extract}")
    par_label = labels["participant"]

    inv_path = resolve(out["vad_inventory_csv"])
    if not inv_path.is_file():
        die(f"inventory not found: {inv_path}\n"
            f"Run shell_scripts/step3/01_build_vad_inventory.sh first.")
    inv = pd.read_csv(inv_path)
    inv["recording_id"] = inv["recording_id"].astype(str)
    inv = inv.sort_values(["split", "recording_id"]).reset_index(drop=True)

    if not 0 <= args.shard < args.num_shards:
        die(f"--shard {args.shard} outside [0, {args.num_shards})")
    mine = inv.iloc[args.shard::args.num_shards] if args.num_shards > 1 else inv
    print(f"shard {args.shard}/{args.num_shards}: {len(mine)} of {len(inv)} recordings")

    ann_root = resolve(vad_cfg["data"]["output_root"]) / "annotations"
    pat_dirs = {p: resolve(s["pat_dir"]) for p, s in cfg["partitions"].items()}
    audio = cfg["audio"]

    manifest, invalid_rows = [], []
    n_skipped = n_written = n_zero = 0

    for n, rec in enumerate(mine.itertuples(), start=1):
        pid, partition = rec.recording_id, rec.partition
        timeline = ann_root / rec.split / f"{pid}.csv"
        if not timeline.is_file():
            die(f"timeline missing: {timeline.relative_to(REPO_ROOT)}\n"
                f"The VAD array has not finished for every recording -- rerun "
                f"shell_scripts/step3/02_generate_vad_annotations.sh for the "
                f"missing shard rather than extracting a partial corpus.")

        duration = float(rec.duration_sec)
        rows = par_rows(timeline, par_label)
        plan, invalid = planned_chunks(rows, pid, duration, cfg)

        for start, end, reason in invalid:
            invalid_rows.append({"participant_id": pid, "partition": partition,
                                 "start_sec": start, "end_sec": end,
                                 "duration_sec": duration, "reason": reason,
                                 "detail": "PAT interval not extracted"})

        pat_dir = pat_dirs[partition] / pid
        wav_path = resolve(rec.audio_path)

        if not args.overwrite and matches_existing(pat_dir, plan):
            n_skipped += 1
        else:
            if pat_dir.exists():
                shutil.rmtree(pat_dir)
            pat_dir.mkdir(parents=True, exist_ok=True)

            data, sr = sf.read(wav_path, dtype="float32", always_2d=False)
            if sr != int(audio["expected_sample_rate_hz"]):
                die(f"{pid}: source is {sr} Hz, expected "
                    f"{audio['expected_sample_rate_hz']} Hz")
            if data.ndim != 1 and audio["expected_channels"] == 1:
                die(f"{pid}: source has {data.shape[1]} channels, expected mono")

            for c in plan:
                seg = data[c["i0"]:min(c["i1"], len(data))]
                if len(seg) < int(cfg["temporal"]["min_samples"]):
                    invalid_rows.append({
                        "participant_id": pid, "partition": partition,
                        "start_sec": c["start_sec"], "end_sec": c["end_sec"],
                        "duration_sec": duration, "reason": "empty_after_read",
                        "detail": "sample span empty against the decoded file"})
                    continue
                sf.write(pat_dir / c["filename"], seg,
                         int(audio["expected_sample_rate_hz"]),
                         subtype=audio["output_subtype"])
            n_written += 1

        if not plan:
            n_zero += 1

        for c in plan:
            path = pat_dir / c["filename"]
            n_samples = c["i1"] - c["i0"]
            manifest.append({
                "participant_id": pid,
                "partition": partition,
                "source_audio": str(wav_path.relative_to(REPO_ROOT)),
                "chunk_id": c["chunk_id"],
                "chunk_path": str(path.relative_to(REPO_ROOT)),
                "start_sec": round(c["start_sec"], 6),
                "end_sec": round(c["end_sec"], 6),
                "duration_sec": round(c["end_sec"] - c["start_sec"], 6),
                "vad_positive": c["vad_positive"],
                "segment_label": c["segment_label"],
                "segmentation_source": c["segmentation_source"],
                "annotation_reason": c["annotation_reason"],
                "sample_rate_hz": int(audio["expected_sample_rate_hz"]),
                "channels": int(audio["expected_channels"]),
                "n_samples": n_samples,
            })

        if n % 25 == 0 or n == len(mine):
            print(f"  {n}/{len(mine)} recordings")

    shard_dir = resolve(out["shard_dir"])
    shard_dir.mkdir(parents=True, exist_ok=True)
    man = pd.DataFrame(manifest, columns=out["manifest_columns"])
    man_path = resolve(out["shard_manifest_pattern"].format(shard=args.shard))
    man.to_csv(man_path, index=False)

    inv_cols = ["participant_id", "partition", "start_sec", "end_sec",
                "duration_sec", "reason", "detail"]
    bad_path = shard_dir / f"pat_invalid_shard{args.shard}.csv"
    pd.DataFrame(invalid_rows, columns=inv_cols).to_csv(bad_path, index=False)

    assumed = man[man.segmentation_source == SRC_ASSUMED_PAR]
    print("")
    print(f"  recordings      {len(mine)}  "
          f"({n_written} rebuilt, {n_skipped} already current)")
    print(f"  PAT chunks      {len(man)}")
    print(f"  zero-PAT        {n_zero}")
    print(f"  assumed-PAR     {len(assumed)} chunks from "
          f"{assumed.participant_id.nunique()} recording(s) with no segmentation")
    if invalid_rows:
        print(f"  invalid rows    {len(invalid_rows)} (recorded, not extracted)")
    print(f"  Wrote {man_path}")
    print(f"  Wrote {bad_path}")


if __name__ == "__main__":
    main()
