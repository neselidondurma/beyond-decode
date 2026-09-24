#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def fmt_stats(values, decimals=2):
    v = pd.to_numeric(pd.Series(values), errors="coerce").dropna()
    if v.empty:
        return "n/a"
    return (f"mean {v.mean():.{decimals}f}  SD {v.std(ddof=1):.{decimals}f}  "
            f"range [{v.min():.{decimals}f}, {v.max():.{decimals}f}]")


def validate(df, cfg):
    failures, warnings = [], []
    partitions = cfg["partitions"]
    val = cfg["validation"]

    for name, spec in partitions.items():
        observed = int((df["partition"] == name).sum())
        if observed != spec["expected_n"]:
            failures.append(
                f"N_{name} == {spec['expected_n']} violated: observed {observed}"
            )

    unknown = sorted(set(df["partition"].dropna()) - set(partitions))
    if unknown:
        failures.append(
            f"partition must be one of {list(partitions)}; found {unknown}"
        )

    names = list(partitions)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            overlap = sorted(
                set(df.loc[df["partition"] == a, "participant_id"])
                & set(df.loc[df["partition"] == b, "participant_id"])
            )
            if overlap:
                failures.append(
                    f"{a} n {b} must be empty; shared id(s): {overlap}"
                )

    for name in partitions:
        sub = df[df["partition"] == name]
        dups = sub["participant_id"][sub["participant_id"].duplicated()].unique().tolist()
        if dups:
            failures.append(f"{name}: duplicated participant_id: {dups}")

    if df["participant_id"].isna().any():
        failures.append("rows with a null participant_id")

    allowed = set(cfg["failure_handling"]["statuses"])
    bad_status = sorted(set(df["failure_status"].dropna()) - allowed)
    if bad_status:
        failures.append(f"failure_status outside the configured list: {bad_status}")
    if df["failure_status"].isna().any():
        n = int(df["failure_status"].isna().sum())
        failures.append(f"{n} row(s) with no failure_status -- silently unaccounted for")

    ok = df["failure_status"] == "ok"

    for col in val["require_finite"]:
        if col not in df.columns:
            failures.append(f"required column '{col}' missing from the QC table")
            continue
        vals = pd.to_numeric(df.loc[ok, col], errors="coerce")
        bad = df.loc[ok][~np.isfinite(vals)]
        if len(bad):
            failures.append(
                f"{col} must be finite for every successfully processed recording; "
                f"{len(bad)} non-finite: {bad['participant_id'].tolist()}"
            )

    for col in val["require_positive"]:
        if col not in df.columns:
            continue
        vals = pd.to_numeric(df.loc[ok, col], errors="coerce")
        bad = df.loc[ok][~(vals > 0)]
        if len(bad):
            failures.append(
                f"{col} must be > 0; {len(bad)} violation(s): "
                f"{bad['participant_id'].tolist()}"
            )

    pre = cfg["preprocessing"]
    sr_bad = df.loc[ok & (df["preproc_sample_rate_hz"] != pre["target_sample_rate_hz"])]
    if len(sr_bad):
        failures.append(
            f"preprocessed audio must be {pre['target_sample_rate_hz']} Hz; "
            f"{len(sr_bad)} file(s) are not: {sr_bad['participant_id'].tolist()[:10]}"
        )
    ch_bad = df.loc[ok & (df["preproc_channels"] != pre["target_channels"])]
    if len(ch_bad):
        failures.append(
            f"preprocessed audio must have {pre['target_channels']} channel(s); "
            f"{len(ch_bad)} file(s) do not: {ch_bad['participant_id'].tolist()[:10]}"
        )
    st_bad = df.loc[ok & (df["preproc_subtype"].astype(str) != "FLOAT")]
    if len(st_bad):
        failures.append(
            f"preprocessed audio must be float32 (subtype FLOAT); "
            f"{len(st_bad)} file(s) are not: {st_bad['participant_id'].tolist()[:10]}"
        )

    n_failed = int((~ok).sum())
    if n_failed and val["fail_on_any_error"]:
        failures.append(
            f"{n_failed} recording(s) did not process successfully "
            f"(validation.fail_on_any_error is true)"
        )

    lo, hi = val["warn_duration_min_sec"], val["warn_duration_max_sec"]
    dur = pd.to_numeric(df["duration_sec"], errors="coerce")
    odd = df[ok & ((dur < lo) | (dur > hi))]
    for _, r in odd.iterrows():
        warnings.append(
            f"{r['partition']}/{r['participant_id']}: duration "
            f"{r['duration_sec']:.1f}s outside [{lo}, {hi}]s (kept, not excluded)"
        )

    return failures, warnings


def build_report(df, cfg, failures, warnings):
    partitions = list(cfg["partitions"])
    lines = []
    add = lines.append

    add("STEP 1 -- FULL-RECORDING QC")
    add("")
    add("TOP-LEVEL PARTITIONS")
    for name in partitions:
        add(f"  N_{name} = {int((df['partition'] == name).sum())} "
            f"(expected {cfg['partitions'][name]['expected_n']})")
    add("")

    add("PARTITION OVERLAP")
    a, b = partitions[0], partitions[1]
    overlap = sorted(set(df.loc[df["partition"] == a, "participant_id"])
                     & set(df.loc[df["partition"] == b, "participant_id"]))
    add(f"  {a} n {b} = {overlap if overlap else '{} (empty)'}")
    add("")

    ok = df["failure_status"] == "ok"
    add("QC COMPLETENESS")
    for name in partitions:
        sel = df["partition"] == name
        add(f"  {name} successful = {int((sel & ok).sum())} / "
            f"{cfg['partitions'][name]['expected_n']}")
    add("")

    for col, title, dec in (("wada_snr_db", "WADA-SNR (dB)", 2),
                            ("srmr", "SRMR", 2),
                            ("duration_sec", "DURATION (s)", 1)):
        add(title)
        for name in partitions:
            sel = (df["partition"] == name) & ok
            add(f"  {name}: {fmt_stats(df.loc[sel, col], dec)}")
        add("")

    add("DIAGNOSIS / MMSE")
    for name in partitions:
        sel = df["partition"] == name
        dx = df.loc[sel, "diagnosis"].value_counts().to_dict()
        add(f"  {name}: {dx}   MMSE {fmt_stats(df.loc[sel, 'mmse'], 1)}")
    add("")

    add("FAILED SUBJECTS")
    failed = df[~ok]
    if failed.empty:
        add("  none")
    else:
        for _, r in failed.iterrows():
            add(f"  {r['partition']}/{r['participant_id']}: "
                f"{r['failure_status']} -- {r['failure_reason']}")
    add("")

    if warnings:
        add("WARNINGS (reported only; nothing was excluded)")
        for w in warnings:
            add(f"  {w}")
        add("")

    out = cfg["outputs"]
    add("OUTPUT FILES")
    for key in ("cohort_csv", "canonical_qc_csv", "qc_dev_csv", "qc_final_test_csv",
                "run_metadata_json", "validation_report_txt"):
        add(f"  {out[key]}")
    add("")

    add("PARTITION ISOLATION")
    add("  Preprocessing and QC were run once per partition, from separate")
    add("  manifests. No statistic, scaler, threshold or normalisation was fitted")
    add("  in Step 1, so nothing was pooled across DEV and FINAL_TEST. Raw")
    add("  continuous QC values are retained for fold-specific fitting later.")
    add("")

    if failures:
        add("ASSERTION FAILURES")
        for f in failures:
            add(f"  ! {f}")
        add("")

    add(f"STATUS")
    add(f"  {'PASS' if not failures else 'FAIL'}")
    return "\n".join(lines)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/qc_values.yaml")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_config(cfg_path)
    out = cfg["outputs"]

    canonical = REPO_ROOT / out["canonical_qc_csv"]
    if not canonical.is_file():
        print(f"Canonical QC table not found: {canonical}", file=sys.stderr)
        print("Run shell_scripts/step1/04_aggregate_qc.sh first.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(canonical)
    df["participant_id"] = df["participant_id"].astype(str)

    failures, warnings = validate(df, cfg)
    report = build_report(df, cfg, failures, warnings)

    report_path = REPO_ROOT / out["validation_report_txt"]
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n")

    print(report)

    if failures:
        print("", file=sys.stderr)
        print("Step 1 validation FAILED -- not proceeding to Step 2.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
