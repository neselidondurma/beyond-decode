#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

INVENTORY_COLUMNS = ["split", "partition", "recording_id", "audio_path",
                     "annotation_path", "has_annotation", "duration_sec",
                     "sample_rate", "channels"]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def die(msg):
    print(f"\nSTEP 3a FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def load_frozen_cohort(cfg):
    qc_cfg = load_config(resolve(cfg["input"]["qc_config"]))
    canonical = resolve(qc_cfg["outputs"]["canonical_qc_csv"])
    if not canonical.is_file():
        die(f"Step 1 QC table not found: {canonical}\n"
            f"Run shell_scripts/step1/04_aggregate_qc.sh first.")
    qc = pd.read_csv(canonical)
    qc["participant_id"] = qc["participant_id"].astype(str)

    folds_cfg = load_config(resolve(cfg["input"]["folds_config"]))
    folds_path = resolve(folds_cfg["outputs"]["folds_csv"])
    if not folds_path.is_file():
        die(f"Frozen folds not found: {folds_path}\n"
            f"Run shell_scripts/step2/01_build_folds.sh first.")
    folds = pd.read_csv(folds_path)
    folds["participant_id"] = folds["participant_id"].astype(str)
    return qc, folds, qc_cfg


def audit_segmentation(seg_path, duration, temporal, seg_cfg):
    tol = float(temporal["overshoot_tolerance_sec"])
    scale = 1000.0 if seg_cfg["time_unit"] == "ms" else 1.0
    try:
        seg = pd.read_csv(seg_path)
    except Exception as exc:
        return 0, [{"reason": "unreadable_segmentation", "detail": str(exc),
                    "start_sec": "", "end_sec": "", "speaker": ""}]

    for col in (seg_cfg["speaker_column"], seg_cfg["begin_column"],
                seg_cfg["end_column"]):
        if col not in seg.columns:
            return 0, [{"reason": "invalid_segmentation",
                        "detail": f"missing column {col!r}",
                        "start_sec": "", "end_sec": "", "speaker": ""}]

    invalid = []
    for _, r in seg.iterrows():
        start = float(r[seg_cfg["begin_column"]]) / scale
        end = float(r[seg_cfg["end_column"]]) / scale
        speaker = str(r[seg_cfg["speaker_column"]])
        row = {"speaker": speaker, "start_sec": start, "end_sec": end}
        if temporal["require_start_non_negative"] and start < 0:
            invalid.append({**row, "reason": "negative_start",
                            "detail": f"start {start:.3f} < 0"})
        elif temporal["require_end_after_start"] and end <= start:
            invalid.append({**row, "reason": "end_not_after_start",
                            "detail": f"end {end:.3f} <= start {start:.3f}"})
        elif end > duration + tol:
            invalid.append({**row, "reason": "end_beyond_recording",
                            "detail": f"end {end:.3f} > duration "
                                      f"{duration:.3f} by {end - duration:.3f}s "
                                      f"(tolerance {tol}s)"})
    return len(seg), invalid


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/pat_streams.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]
    vad_cfg = load_config(resolve(cfg["input"]["vad_config"]))
    seg_cfg = vad_cfg["segmentation"]
    temporal = cfg["temporal"]

    qc, folds, qc_cfg = load_frozen_cohort(cfg)

    rows, missing, invalid_rows = [], [], []
    for partition, spec in cfg["partitions"].items():
        expected = int(qc_cfg["partitions"][partition]["expected_n"])
        sel = qc[qc["partition"] == partition]
        if len(sel) != expected:
            die(f"N_{partition} == {expected} violated: QC table has {len(sel)}")

        audio_dir = resolve(spec["audio_dir"])
        seg_dir = resolve(spec["segmentation_dir"])

        for _, r in sel.sort_values("participant_id").iterrows():
            pid = r["participant_id"]
            wav = audio_dir / f"{pid}.wav"
            seg = seg_dir / f"{pid}.csv"
            duration = float(r["duration_sec"])

            if not wav.is_file():
                missing.append({"participant_id": pid, "partition": partition,
                                "missing_component": "full_audio",
                                "reason": "missing_full_audio",
                                "detail": str(wav.relative_to(REPO_ROOT))})
                continue
            if r["failure_status"] != "ok":
                missing.append({"participant_id": pid, "partition": partition,
                                "missing_component": "usable_audio",
                                "reason": str(r["failure_status"]),
                                "detail": str(r["failure_reason"])})

            has_seg = seg.is_file()
            if not has_seg:
                missing.append({"participant_id": pid, "partition": partition,
                                "missing_component": "segmentation",
                                "reason": "missing_segmentation",
                                "detail": f"policy="
                                          f"{vad_cfg['missing_segmentation']['policy']}"})
            else:
                n_seg, bad = audit_segmentation(seg, duration, temporal, seg_cfg)
                for b in bad:
                    invalid_rows.append({"participant_id": pid,
                                         "partition": partition,
                                         "duration_sec": duration, **b})

            rows.append({
                "split": spec["split"],
                "partition": partition,
                "recording_id": pid,
                "audio_path": str(wav.relative_to(REPO_ROOT)),
                "annotation_path": str(seg.relative_to(REPO_ROOT)) if has_seg else "",
                "has_annotation": has_seg,
                "duration_sec": duration,
                "sample_rate": int(r["preproc_sample_rate_hz"]),
                "channels": int(r["preproc_channels"]),
            })

    inv = pd.DataFrame(rows, columns=INVENTORY_COLUMNS)
    inv = inv.sort_values(["split", "recording_id"]).reset_index(drop=True)

    dup = inv[inv.duplicated("recording_id", keep=False)]
    if len(dup):
        die(f"recording_id appears in more than one split: "
            f"{sorted(dup.recording_id.unique())}")

    dev_ids = set(inv.loc[inv.partition == "DEV", "recording_id"])
    fold_ids = set(folds["participant_id"])
    if dev_ids != fold_ids:
        die(f"DEV inventory does not match folds_fixed.csv: "
            f"{len(fold_ids - dev_ids)} missing, {len(dev_ids - fold_ids)} extra")

    step3_dir = resolve(out["step3_dir"])
    step3_dir.mkdir(parents=True, exist_ok=True)
    inv_path = resolve(out["vad_inventory_csv"])
    inv.to_csv(inv_path, index=False)

    miss_cols = ["participant_id", "partition", "missing_component", "reason", "detail"]
    pd.DataFrame(missing, columns=miss_cols).to_csv(
        resolve(out["missing_inputs_csv"]), index=False)

    inv_cols = ["participant_id", "partition", "speaker", "start_sec",
                "end_sec", "duration_sec", "reason", "detail"]
    pd.DataFrame(invalid_rows, columns=inv_cols).to_csv(
        resolve(out["invalid_intervals_csv"]), index=False)

    print("STEP 3a -- VAD INVENTORY AND INPUT AUDIT")
    print("")
    for partition in cfg["partitions"]:
        sel = inv[inv.partition == partition]
        n_seg = int(sel.has_annotation.sum())
        print(f"  {partition:<11} {len(sel):>3} recordings   "
              f"segmentation {n_seg}/{len(sel)}   "
              f"duration {sel.duration_sec.sum() / 60:.1f} min")
    print("")

    no_seg = [m for m in missing if m["reason"] == "missing_segmentation"]
    if no_seg:
        print(f"  MISSING SEGMENTATION ({len(no_seg)}) -- policy "
              f"{vad_cfg['missing_segmentation']['policy']}, not dropped")
        for m in no_seg:
            print(f"    {m['partition']}/{m['participant_id']}")
        print("")

    hard = [m for m in missing if m["reason"] != "missing_segmentation"]
    if hard:
        print(f"  MISSING / UNUSABLE INPUTS ({len(hard)})")
        for m in hard:
            print(f"    {m['partition']}/{m['participant_id']}: "
                  f"{m['missing_component']} -- {m['reason']}")
        print("")

    if invalid_rows:
        beyond = [r for r in invalid_rows if r["reason"] == "end_beyond_recording"]
        print(f"  INVALID SEGMENTATION INTERVALS ({len(invalid_rows)}) "
              f"beyond the {temporal['overshoot_tolerance_sec']}s tolerance")
        for r in invalid_rows:
            print(f"    {r['partition']}/{r['participant_id']} "
                  f"{r['speaker']} [{r['start_sec']:.3f}, {r['end_sec']:.3f}] "
                  f"-- {r['reason']}")
        if beyond:
            print("    These are recorded, not dropped. VAD cannot fire past")
            print("    end-of-file, so the excess intersects nothing and can")
            print("    never become a PAT chunk.")
        print("")

    print("  AUDIO")
    print(f"    VAD and chunking read the Step 1 preprocessed audio "
          f"({cfg['audio']['expected_sample_rate_hz']} Hz, "
          f"{cfg['audio']['expected_channels']} ch, "
          f"{cfg['audio']['expected_subtype']}), not the delivered files.")
    print("")
    print(f"  Wrote {inv_path}")
    print(f"  Wrote {resolve(out['missing_inputs_csv'])}")
    print(f"  Wrote {resolve(out['invalid_intervals_csv'])}")

    if hard and cfg["validation"]["fail_on_missing_input"]:
        die(f"{len(hard)} participant(s) are missing a required input")


if __name__ == "__main__":
    main()
