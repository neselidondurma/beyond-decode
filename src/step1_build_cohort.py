#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(config_path):
    with open(config_path) as f:
        return yaml.safe_load(f)


def scan_partition(name, spec, labels_cfg, audio_cfg):
    problems = []

    audio_dir = REPO_ROOT / spec["audio_dir"]
    if not audio_dir.is_dir():
        problems.append(f"{name}: audio_dir does not exist: {spec['audio_dir']}")
        return [], problems

    ext = audio_cfg["extension"]
    wav_by_id = {p.stem: p for p in sorted(audio_dir.glob(f"*{ext}"))}

    labels_path = REPO_ROOT / spec["labels_csv"]
    if not labels_path.is_file():
        problems.append(f"{name}: labels_csv does not exist: {spec['labels_csv']}")
        return [], problems

    labels = pd.read_csv(labels_path)
    id_col = labels_cfg["id_col"]
    dx_col = labels_cfg["diagnosis_col"]
    mmse_col = labels_cfg["mmse_col"]
    for col in (id_col, dx_col, mmse_col):
        if col not in labels.columns:
            problems.append(
                f"{name}: labels_csv {spec['labels_csv']} has no column '{col}' "
                f"(has: {list(labels.columns)})"
            )
    if problems:
        return [], problems

    dup_labels = labels[id_col][labels[id_col].duplicated()].unique().tolist()
    if dup_labels:
        problems.append(f"{name}: duplicated participant_id in labels_csv: {dup_labels}")

    label_by_id = {str(r[id_col]): r for _, r in labels.iterrows()}

    only_audio = sorted(set(wav_by_id) - set(label_by_id))
    only_label = sorted(set(label_by_id) - set(wav_by_id))
    if only_audio:
        problems.append(
            f"{name}: {len(only_audio)} recording(s) have audio but no label row: {only_audio}"
        )
    if only_label:
        problems.append(
            f"{name}: {len(only_label)} label row(s) have no audio file: {only_label}"
        )

    dx_map = labels_cfg["diagnosis_map"]
    rows = []
    for pid in sorted(set(wav_by_id) | set(label_by_id)):
        wav = wav_by_id.get(pid)
        lab = label_by_id.get(pid)

        if wav is None:
            status, reason = "missing_audio", "no audio file for this label row"
        elif lab is None:
            status, reason = "missing_label", "audio present but absent from labels csv"
        else:
            status, reason = "ok", ""

        raw_dx = str(lab[dx_col]).strip().lower() if lab is not None else None
        if lab is not None and raw_dx not in dx_map:
            problems.append(f"{name}/{pid}: unmapped diagnosis value {raw_dx!r}")
        diagnosis = dx_map.get(raw_dx) if lab is not None else None

        rows.append({
            "participant_id": pid,
            "partition": name,
            "diagnosis": diagnosis,
            "mmse": lab[mmse_col] if lab is not None else None,
            "cohort_status": status,
            "cohort_reason": reason,
            "path": str(wav) if wav is not None else "",
            "dataset": "adresso",
            "group": diagnosis if diagnosis is not None else "UNKNOWN",
            "filename": wav.name if wav is not None else f"{pid}{ext}",
            "subject_id": pid,
            "visit": None,
            "task": None,
            "lang": None,
        })

    return rows, problems


def audit(df, cfg):
    failures = []
    partitions = cfg["partitions"]

    for name, spec in partitions.items():
        expected = spec["expected_n"]
        observed = int((df["partition"] == name).sum())
        if observed != expected:
            failures.append(
                f"{name}: expected N = {expected}, observed N = {observed} "
                f"(difference {observed - expected:+d})"
            )
        sub = df[df["partition"] == name]
        dups = sub["participant_id"][sub["participant_id"].duplicated()].unique().tolist()
        if dups:
            failures.append(f"{name}: duplicated participant_id within partition: {dups}")

    names = list(partitions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = sorted(
                set(df.loc[df["partition"] == a, "participant_id"])
                & set(df.loc[df["partition"] == b, "participant_id"])
            )
            if overlap:
                failures.append(
                    f"{a} and {b} are not disjoint -- {len(overlap)} shared id(s): {overlap}"
                )

    unknown = sorted(set(df["partition"]) - set(partitions))
    if unknown:
        failures.append(f"rows with a partition outside {list(partitions)}: {unknown}")

    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/qc_values.yaml")
    parser.add_argument("--out-csv", default=None,
                        help="default: outputs.cohort_csv from the config")
    args = parser.parse_args()

    cfg = load_config(REPO_ROOT / args.config if not Path(args.config).is_absolute()
                      else args.config)
    out_csv = Path(args.out_csv) if args.out_csv else REPO_ROOT / cfg["outputs"]["cohort_csv"]

    all_rows, all_problems = [], []
    for name, spec in cfg["partitions"].items():
        rows, problems = scan_partition(name, spec, cfg["labels"], cfg["audio"])
        all_rows.extend(rows)
        all_problems.extend(problems)

    if not all_rows:
        print("STEP 1a FAILED -- no participants found at all", file=sys.stderr)
        for p in all_problems:
            print(f"  - {p}", file=sys.stderr)
        sys.exit(1)

    df = pd.DataFrame(all_rows)
    failures = audit(df, cfg)

    print("STEP 1a -- COHORT AUDIT")
    print("")
    for name, spec in cfg["partitions"].items():
        sub = df[df["partition"] == name]
        dx = sub["diagnosis"].value_counts().to_dict()
        print(f"  {name:<11} expected {spec['expected_n']:>4}   observed {len(sub):>4}   {dx}")
    print("")

    if all_problems:
        print("  COHORT PROBLEMS")
        for p in all_problems:
            print(f"    - {p}")
        print("")

    if failures:
        print("  STATUS: FAIL")
        print("")
        for f in failures:
            print(f"    ! {f}")
        print("")
        print("  Step 1 stops here. Section 2 of mcp/step1.md requires the observed",
              file=sys.stderr)
        print("  cohort to match the expected counts, or the discrepancy to be",
              file=sys.stderr)
        print("  explicitly resolved and documented, before any QC is computed.",
              file=sys.stderr)
        sys.exit(1)

    out_csv.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(out_csv, index=False)

    partition_paths = []
    pattern = cfg["outputs"]["cohort_partition_pattern"]
    for name in cfg["partitions"]:
        p = REPO_ROOT / pattern.format(partition=name.lower())
        df[df["partition"] == name].to_csv(p, index=False)
        partition_paths.append(p)

    summary = {
        "n_total": len(df),
        "partitions": {
            name: {
                "expected_n": spec["expected_n"],
                "observed_n": int((df["partition"] == name).sum()),
                "diagnosis_counts": df.loc[df["partition"] == name, "diagnosis"]
                                      .value_counts().to_dict(),
            }
            for name, spec in cfg["partitions"].items()
        },
        "problems": all_problems,
    }
    summary_path = out_csv.parent / "cohort_summary.json"
    with open(summary_path, "w") as f:
        json.dump(summary, f, indent=2)

    print("  STATUS: PASS")
    print("")
    print(f"  Wrote {len(df)} rows to {out_csv}")
    for p in partition_paths:
        print(f"  Wrote {p}")
    print(f"  Wrote {summary_path}")


if __name__ == "__main__":
    main()
