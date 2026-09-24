#!/usr/bin/env python3
import argparse
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

COHORT_COLS = [
    "participant_id", "partition", "diagnosis", "mmse",
    "cohort_status", "cohort_reason", "path",
    "dataset", "group", "filename", "visit", "task", "lang",
]

FRONT_COLS = [
    "participant_id", "partition", "diagnosis", "mmse",
    "failure_status", "failure_reason",
    "wada_snr_db", "srmr",
    "duration_sec", "rms", "peak_amplitude",
    "clipdetect_clipped_frac_max_channel",
    "sample_rate_hz", "channels", "subtype",
    "preproc_sample_rate_hz", "preproc_channels", "preproc_subtype",
]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def git_revision():
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        rev = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return f"{rev}{'-dirty' if dirty else ''}" if rev else "unknown"
    except Exception:
        return "unknown"


def as_text(value):
    if value is None or (isinstance(value, float) and np.isnan(value)):
        return ""
    text = str(value).strip()
    return "" if text.lower() in ("nan", "none") else text


def classify_failure(row, cfg):
    checks = cfg["basic_checks"]

    if row.get("cohort_status") == "missing_audio":
        return "missing_audio", "no audio file for this label row"
    if row.get("cohort_status") == "missing_label":
        return "missing_label", "audio present but absent from labels csv"

    preprocess_error = as_text(row.get("preprocess_error"))
    if preprocess_error:
        return "preprocess_error", preprocess_error

    if not bool(row.get("_qc_present", False)):
        return "audio_read_error", "no QC row produced for this recording"

    error = as_text(row.get("error"))
    if error:
        return "audio_read_error", error

    duration = row.get("duration_sec")
    if duration is None or not np.isfinite(duration) or duration <= 0:
        return "invalid_duration", f"duration_sec = {duration!r}"
    if duration < checks["min_duration_sec"]:
        return "invalid_duration", (
            f"duration_sec = {duration:.3f} < min_duration_sec "
            f"= {checks['min_duration_sec']}"
        )

    wada = row.get("wada_snr_db")
    if wada is None or not np.isfinite(wada):
        return "wada_failure", f"wada_snr_db = {wada!r}"

    srmr = row.get("srmr")
    if srmr is None or not np.isfinite(srmr):
        return "srmr_failure", f"srmr = {srmr!r}"

    for col in cfg["validation"]["require_finite"]:
        val = row.get(col)
        if val is None or not np.isfinite(val):
            return "non_finite_metric", f"{col} = {val!r}"

    return "ok", ""


def preprocessed_header(path):
    if not path or not Path(path).is_file():
        return (np.nan, np.nan, "")
    try:
        info = sf.info(path)
        return (info.samplerate, info.channels, info.subtype)
    except Exception:
        return (np.nan, np.nan, "")


def db_to_linear(series):
    vals = pd.to_numeric(series, errors="coerce")
    return np.where(np.isfinite(vals), 10.0 ** (vals / 20.0), np.nan)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/qc_values.yaml")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_config(cfg_path)
    out = cfg["outputs"]

    cohort = pd.read_csv(REPO_ROOT / out["cohort_csv"])
    cohort["participant_id"] = cohort["participant_id"].astype(str)

    frames = []
    missing_inputs = []
    for name in cfg["partitions"]:
        qc_path = REPO_ROOT / out["qc_metrics_pattern"].format(partition=name.lower())
        if not qc_path.is_file():
            missing_inputs.append(str(qc_path))
            continue
        qc = pd.read_csv(qc_path)
        qc = qc.drop(columns=[c for c in COHORT_COLS if c in qc.columns],
                     errors="ignore")
        qc["participant_id"] = qc["subject_id"].astype(str)
        qc = qc.drop(columns=["subject_id"])
        qc["_qc_present"] = True
        frames.append(qc)

    if missing_inputs:
        print("Missing per-partition QC report(s):", file=sys.stderr)
        for m in missing_inputs:
            print(f"  - {m}", file=sys.stderr)
        print("Run shell_scripts/step1/03_full_recording_qc.sh first.", file=sys.stderr)
        sys.exit(1)

    qc_all = pd.concat(frames, ignore_index=True)

    df = cohort.merge(qc_all, on="participant_id", how="left", validate="one_to_one")
    df["_qc_present"] = df["_qc_present"].fillna(False).astype(bool)

    df["rms"] = db_to_linear(df.get("rms_db"))
    df["peak_amplitude"] = db_to_linear(df.get("peak_db"))
    df["snr_wada_db"] = df.get("wada_snr_db")

    headers = [preprocessed_header(p) for p in df.get("preprocessed_path", pd.Series([""] * len(df)))]
    df["preproc_sample_rate_hz"] = [h[0] for h in headers]
    df["preproc_channels"] = [h[1] for h in headers]
    df["preproc_subtype"] = [h[2] for h in headers]

    statuses = [classify_failure(r, cfg) for r in df.to_dict("records")]
    df["failure_status"] = [s[0] for s in statuses]
    df["failure_reason"] = [s[1] for s in statuses]

    allowed = set(cfg["failure_handling"]["statuses"])
    bad = sorted(set(df["failure_status"]) - allowed)
    if bad:
        print(f"Internal error: failure_status values outside the configured "
              f"list: {bad}", file=sys.stderr)
        sys.exit(1)

    df = df.drop(columns=["_qc_present"])
    ordered = [c for c in FRONT_COLS if c in df.columns]
    df = df[ordered + [c for c in df.columns if c not in ordered]]
    df = df.sort_values(["partition", "participant_id"]).reset_index(drop=True)

    qc_dir = REPO_ROOT / out["qc_dir"]
    qc_dir.mkdir(parents=True, exist_ok=True)

    canonical = REPO_ROOT / out["canonical_qc_csv"]
    df.to_csv(canonical, index=False)

    view_paths = {"DEV": out["qc_dev_csv"], "FINAL_TEST": out["qc_final_test_csv"]}
    for name, rel in view_paths.items():
        df[df["partition"] == name].to_csv(REPO_ROOT / rel, index=False)

    metadata = {
        "step": "step1_full_recording_qc",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_revision": git_revision(),
        "config_path": str(cfg_path.relative_to(REPO_ROOT)),
        "config": cfg,
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "soundfile": sf.__version__,
        "input_roots": {n: s["audio_dir"] for n, s in cfg["partitions"].items()},
        "labels_csvs": {n: s["labels_csv"] for n, s in cfg["partitions"].items()},
        "counts": {
            name: {
                "expected": cfg["partitions"][name]["expected_n"],
                "rows": int((df["partition"] == name).sum()),
                "successful": int(((df["partition"] == name)
                                   & (df["failure_status"] == "ok")).sum()),
                "failed": int(((df["partition"] == name)
                               & (df["failure_status"] != "ok")).sum()),
            }
            for name in cfg["partitions"]
        },
        "failures": (
            df.loc[df["failure_status"] != "ok",
                   ["participant_id", "partition", "failure_status", "failure_reason"]]
              .to_dict("records")
        ),
        "outputs": {
            "canonical_qc_csv": out["canonical_qc_csv"],
            "qc_dev_csv": out["qc_dev_csv"],
            "qc_final_test_csv": out["qc_final_test_csv"],
        },
    }
    meta_path = REPO_ROOT / out["run_metadata_json"]
    with open(meta_path, "w") as f:
        json.dump(metadata, f, indent=2, default=str)

    print("STEP 1d -- AGGREGATION")
    print("")
    for name in cfg["partitions"]:
        c = metadata["counts"][name]
        print(f"  {name:<11} rows {c['rows']:>4}   ok {c['successful']:>4}   "
              f"failed {c['failed']:>4}   (expected {c['expected']})")
    print("")
    print(f"  Wrote {canonical}")
    for name, rel in view_paths.items():
        print(f"  Wrote {REPO_ROOT / rel}")
    print(f"  Wrote {meta_path}")


if __name__ == "__main__":
    main()
