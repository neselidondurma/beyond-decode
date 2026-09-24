#!/usr/bin/env python3
import argparse
import csv
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

WRITTEN_COLUMNS = [
    "participant_id", "partition", "split", "rule", "path", "n_rows_written",
    "n_par_rows", "n_inv_rows_kept", "par_start_ms", "par_end_ms",
    "audio_duration_sec", "verified_by", "verified_on", "version", "status",
]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def die(msg):
    print(f"\nSTEP 3.0 FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def read_shipped(path, cfg):
    if not path.exists():
        return None, 0, 0
    df = pd.read_csv(path)
    speakers = df["speaker"].astype(str).str.strip().str.upper()
    par = int((speakers == cfg["output"]["participant_label"]).sum())
    inv = int((speakers == cfg["output"]["interviewer_label"]).sum())
    return df, par, inv


def existing_rows(shipped, cfg):
    rows = [(str(r.speaker).strip().upper(), int(float(r.begin)), int(float(r.end)))
            for r in shipped.itertuples()]
    return sorted(rows, key=lambda r: (r[1], r[2]))


def audio_duration_sec(participant_id, split, qc):
    row = qc[qc["participant_id"] == participant_id]
    if row.empty:
        die(f"{participant_id} is not in the Step 1 QC table")
    path = resolve(row["preprocessed_path"].iloc[0])
    if not path.exists():
        die(f"{participant_id}: preprocessed audio {path} not found -- run Step 1b first")
    info = sf.info(str(path))
    return info.frames / info.samplerate


def build_rows(participant_id, spec, cfg, qc):
    rule_name = spec["rule"]
    rule = cfg["rules"][rule_name]
    safety = cfg["safety"]
    par_label = cfg["output"]["participant_label"]

    seg_dir = resolve(cfg["output"]["segmentation_dir_pattern"].format(split=spec["split"]))
    path = seg_dir / cfg["output"]["filename_pattern"].format(participant_id=participant_id)
    shipped, n_par, n_inv = read_shipped(path, cfg)

    duration = audio_duration_sec(participant_id, spec["split"], qc)
    duration_ms = int(round(duration * 1000))

    if rule_name == "full_recording_par":
        rows = [(par_label, 0, duration_ms)]

    elif rule_name == "par_before_shipped_inv":
        if shipped is None:
            return path, None, (f"refused: rule par_before_shipped_inv needs the "
                                f"shipped file, and {path.name} does not exist")
        if safety["require_shipped_inv_for_before_rule"] and n_inv == 0:
            return path, None, (f"refused: {path.name} has no INV row to anchor the "
                                f"participant interval to")
        inv_rows = shipped[shipped["speaker"].astype(str).str.strip().str.upper()
                           == cfg["output"]["interviewer_label"]]
        first_inv_begin = int(inv_rows["begin"].astype(float).min())
        if first_inv_begin <= 0:
            return path, None, (f"refused: {path.name} interviewer starts at "
                                f"{first_inv_begin} ms, leaving no room for the "
                                f"participant interval that precedes it")
        rows = [(par_label, 0, first_inv_begin)]
        for r in shipped.itertuples():
            speaker = str(getattr(r, "speaker")).strip().upper()
            if speaker == par_label:
                continue
            rows.append((speaker, int(float(getattr(r, "begin"))),
                         int(float(getattr(r, "end")))))

    else:
        die(f"{participant_id}: unknown rule {rule_name!r}")

    rows.sort(key=lambda r: (r[1], r[2]))

    if shipped is not None and existing_rows(shipped, cfg) == rows:
        return path, rows, "already_current"

    if safety["refuse_if_existing_par_rows"] and n_par > 0:
        return path, None, (f"refused: {path.name} already has {n_par} PAR row(s) "
                            f"that differ from this config -- corpus-native "
                            f"annotation is never overwritten")

    if (rule_name == "full_recording_par" and shipped is not None
            and safety["refuse_if_file_exists_for_full_recording_rule"]):
        return path, None, (f"refused: {path.name} exists and annotates "
                            f"{n_inv} interviewer row(s), but rule "
                            f"full_recording_par asserts the recording is "
                            f"participant-only")

    return path, rows, ""


def write_csv(path, rows, cfg):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".csv.tmp")
    with open(tmp, "w", newline="") as f:
        w = csv.writer(f, quoting=csv.QUOTE_ALL)
        w.writerow(cfg["output"]["columns"])
        for i, (speaker, begin, end) in enumerate(rows, 1):
            w.writerow([str(i), speaker, str(begin), str(end)])
    tmp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/manual_segmentations.yaml")
    parser.add_argument("--qc-config", default="config/step4_features.yaml",
                        help="only used to locate the Step 1 QC table")
    parser.add_argument("--dry-run", action="store_true",
                        help="report what would be written, write nothing")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    meta = cfg["metadata"]

    qc_path = resolve("results/qc/full_recording_qc.csv")
    if not qc_path.exists():
        die(f"{qc_path} missing -- Step 1 must have run before segmentation is written")
    qc = pd.read_csv(qc_path)
    cohort = set(qc["participant_id"])

    written, refused = [], []
    for participant_id, spec in cfg["recordings"].items():
        if cfg["safety"]["require_in_cohort"] and participant_id not in cohort:
            die(f"{participant_id} is listed in {args.config} but is not in the cohort")

        path, rows, note = build_rows(participant_id, spec, cfg, qc)
        already = note == "already_current"
        if note and not already:
            refused.append((participant_id, note))
            continue

        par_rows = [r for r in rows if r[0] == cfg["output"]["participant_label"]]
        record = {
            "participant_id": participant_id,
            "partition": spec["partition"], "split": spec["split"],
            "rule": spec["rule"],
            "path": str(path.relative_to(REPO_ROOT)),
            "n_rows_written": len(rows), "n_par_rows": len(par_rows),
            "n_inv_rows_kept": len(rows) - len(par_rows),
            "par_start_ms": par_rows[0][1], "par_end_ms": par_rows[0][2],
            "audio_duration_sec": round(audio_duration_sec(
                participant_id, spec["split"], qc), 4),
            "verified_by": meta["verified_by"], "verified_on": meta["verified_on"],
            "version": meta["version"],
            "status": ("dry_run" if args.dry_run
                       else "already_current" if already else "written"),
        }
        if not args.dry_run and not already:
            write_csv(path, rows, cfg)
        written.append(record)

    print("\nSTEP 3.0 -- MANUALLY VERIFIED SEGMENTATION\n")
    print(f"  config      {args.config}")
    print(f"  verified by {meta['verified_by']} on {meta['verified_on']} "
          f"(version {meta['version']})")
    print(f"  method      {meta['method']}\n")
    if written:
        df = pd.DataFrame(written, columns=WRITTEN_COLUMNS)
        print("  " + df[["participant_id", "partition", "rule", "n_rows_written",
                         "n_par_rows", "n_inv_rows_kept", "par_start_ms",
                         "par_end_ms", "status"]].to_string(index=False)
              .replace("\n", "\n  "))
        if not args.dry_run:
            out = resolve(cfg["output"]["written_manifest_csv"])
            out.parent.mkdir(parents=True, exist_ok=True)
            df.to_csv(out, index=False)
            print(f"\n  record written to {cfg['output']['written_manifest_csv']}")
    if refused:
        print(f"\n  {len(refused)} recording(s) NOT written:")
        for participant_id, why in refused:
            print(f"    {participant_id}: {why}")
        die(f"{len(refused)} recording(s) could not be written; the config and "
            f"the shipped corpus disagree")
    print("\n  These annotations are OURS, not ADReSSo's. Every chunk derived from")
    print("  them is tagged manual_segmentation_verified in the timeline and the")
    print("  PAT manifest, so any analysis can exclude them.\n")


if __name__ == "__main__":
    main()
