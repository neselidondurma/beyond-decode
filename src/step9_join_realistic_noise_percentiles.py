#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import fail, load_config, resolve  # noqa: E402

STAGE = "d2"


def die(msg):
    fail(STAGE, msg)


QUANTILE_COLUMNS = ["p05", "p25", "p50", "p75", "p90", "p95", "p99"]


def percentile_of(value, row):
    xp = [row[c] for c in QUANTILE_COLUMNS if c in row and not pd.isna(row[c])]
    fp = [int(c[1:]) for c in QUANTILE_COLUMNS if c in row and not pd.isna(row[c])]
    if len(xp) < 2 or pd.isna(value):
        return np.nan
    order = np.argsort(xp)
    xp, fp = np.array(xp)[order], np.array(fp)[order]
    return float(np.interp(value, xp, fp))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    out, rcfg = cfg["outputs"], cfg["realistic_noise_calibration"]

    qc_path = resolve(out["activation_qc_csv"])
    if not qc_path.exists():
        die(f"{qc_path} not found -- run 9d first (shell_scripts/step9/04_apply_readout.sh)")
    qc = pd.read_csv(qc_path)
    if "steering_layer" not in qc.columns:
        die(f"{qc_path} has no steering_layer column -- re-run 9d "
            f"(src/step9_apply_readout.py's ACTIVATION_QC_COLUMNS was fixed to include it "
            f"2026-09-08; this file predates that fix)")

    pct_path = resolve(rcfg["outputs"]["percentile_csv"])
    if not pct_path.exists():
        die(f"{pct_path} not found -- run 9a0 + 9a0-agg first "
            f"(shell_scripts/step9/00_calibrate_realistic_noise.sh, then 00b_...sh)")
    pct = pd.read_csv(pct_path)

    joined = qc.merge(
        pct.rename(columns={"layer": "steering_layer"}),
        on=["stream", "outer_fold", "condition", "steering_layer"],
        how="left", suffixes=("", "_noise_pct"))

    have_match = joined[QUANTILE_COLUMNS[0]].notna() if QUANTILE_COLUMNS[0] in joined.columns \
        else pd.Series(False, index=joined.index)
    joined["empirical_noise_percentile"] = np.nan
    if have_match.any():
        joined.loc[have_match, "empirical_noise_percentile"] = joined.loc[have_match].apply(
            lambda r: percentile_of(r["relative_perturbation_layer_k"], r), axis=1)
    joined["percentile_source_note"] = np.where(
        have_match, "interpolated against outer-train real-noise percentiles at this "
                    "(stream, outer_fold, condition, steering_layer)",
        "no matching realistic_noise_calibration row for this "
        "(stream, outer_fold, condition, steering_layer) -- that combination was not "
        "included in realistic_noise_calibration's streams/conditions, or 9a0/9a0-agg "
        "have not been (re-)run since this steering_layer was added to the sweep")

    n_matched = int(have_match.sum())
    print(f"[9d2] {n_matched}/{len(joined)} rows matched a realistic-noise percentile row "
          f"({100 * n_matched / max(len(joined), 1):.1f}%)")
    if n_matched == 0:
        print("[9d2] WARNING: zero rows matched -- check that 9a0/9a0-agg used the same "
              "streams/conditions/layers as this run's steering, and that outer_fold dtypes "
              "agree (int vs float) between the two tables", file=sys.stderr)

    out_path = resolve(out["activation_qc_csv"]).with_name(
        resolve(out["activation_qc_csv"]).stem + "_with_noise_percentiles.csv")
    joined.to_csv(out_path, index=False)
    print(f"[9d2] wrote {len(joined)} row(s) to {out_path}")


if __name__ == "__main__":
    main()
