#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import apply_exp_control, fail, load_config, resolve, write_json  # noqa: E402

STAGE = "a0-agg"


def die(msg):
    fail(STAGE, msg)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    args = ap.parse_args()

    cfg = apply_exp_control(load_config(resolve(args.config)))
    rcfg, part = cfg["realistic_noise_calibration"], cfg["partition"]
    out = rcfg["outputs"]

    shard_dir = resolve(out["shard_dir"])
    shard_files = sorted(shard_dir.glob("shard_*.csv"))
    if not shard_files:
        die(f"no shard files in {shard_dir} -- run 9a0 first "
            f"(shell_scripts/step9/00_calibrate_realistic_noise.sh)")
    df = pd.concat([pd.read_csv(f) for f in shard_files], ignore_index=True)
    if (df["partition"] == part["forbidden"]).any():
        die(f"{part['forbidden']} row(s) among the shards -- refusing to aggregate")

    folds = pd.read_csv(resolve(cfg["input"]["folds_csv"]))
    folds = folds[folds["partition"] == part["use"]][["participant_id", "outer_fold"]]
    n_dev = folds["participant_id"].nunique()
    if n_dev != int(part["expected_n"]):
        die(f"{n_dev} DEV participants in {cfg['input']['folds_csv']}, "
            f"expected {part['expected_n']}")

    df = df.merge(folds, on="participant_id", how="left")
    missing_fold = df[df["outer_fold"].isna()]["participant_id"].unique()
    if len(missing_fold):
        die(f"{len(missing_fold)} participant(s) in the calibration shards have no outer "
            f"fold, e.g. {sorted(missing_fold)[:3]}")
    missing_participants = set(folds["participant_id"]) - set(df["participant_id"])
    if missing_participants:
        die(f"{len(missing_participants)} DEV participant(s) missing from the calibration "
            f"shards, e.g. {sorted(missing_participants)[:3]} -- some 9a0 shard(s) did not "
            f"finish")

    subject_path = resolve(out["subject_csv"])
    subject_path.parent.mkdir(parents=True, exist_ok=True)
    df.to_csv(subject_path, index=False)

    percentiles = list(rcfg["percentiles"])
    outer_folds = sorted(df["outer_fold"].unique())
    rows = []
    for stream in rcfg["streams"]:
        for outer_fold in outer_folds:
            train_mask = (df["stream"] == stream) & (df["outer_fold"] != outer_fold)
            for condition in rcfg["conditions"]:
                cond_mask = train_mask & (df["condition"] == condition)
                for layer in sorted(df["layer"].unique()):
                    vals = df.loc[cond_mask & (df["layer"] == layer), "r_actual"].dropna()
                    if vals.empty:
                        die(f"{stream}/outer_fold={outer_fold}/{condition}/layer={layer}: "
                            f"no outer-train r_actual values")
                    row = {"stream": stream, "outer_fold": int(outer_fold),
                          "condition": condition, "layer": int(layer),
                          "n_outer_train_subjects": int(len(vals))}
                    for q in percentiles:
                        row[f"p{int(round(q * 100)):02d}"] = float(np.quantile(vals, q))
                    rows.append(row)

    pct = pd.DataFrame(rows)
    pct_path = resolve(out["percentile_csv"])
    pct_path.parent.mkdir(parents=True, exist_ok=True)
    pct.to_csv(pct_path, index=False)

    write_json(resolve(out["run_metadata_json"]), {
        "stage": "9a0-agg", "n_shard_files": len(shard_files), "n_subject_rows": len(df),
        "n_percentile_rows": len(pct), "n_dev_participants": n_dev,
        "outer_folds": [int(f) for f in outer_folds],
        "percentiles_requested": percentiles,
    })
    print(f"[9a0-agg] wrote {len(df)} subject row(s) to {subject_path}")
    print(f"[9a0-agg] wrote {len(pct)} percentile row(s) to {pct_path}")

    primary_k = int(cfg["steering"]["layer_k"])
    preview = pct[pct["layer"] == primary_k].sort_values(["stream", "condition", "outer_fold"])
    if not preview.empty:
        cols = ["stream", "condition", "outer_fold", "p50", "p95", "p99"]
        cols = [c for c in cols if c in preview.columns]
        print(f"\n[9a0-agg] layer {primary_k} (primary steering layer) preview:")
        print(preview[cols].to_string(index=False))


if __name__ == "__main__":
    main()
