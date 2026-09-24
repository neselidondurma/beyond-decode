#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import random_null_stats as rns  # noqa: E402
from plotting.formatting_data import _annotate_conditions  # noqa: E402

STAGE = "e3_random_null_flip_table"
EXPERIMENT = "E3"
RANDOM_ALPHA = 1.0
FDR_FAMILY_KEYS = ["backbone", "experiment", "stream", "steering_layer", "statistic"]


def fail(msg):
    rns.fail(STAGE, msg)


def build_table(subject_csv, control_csv, args):
    subj = pd.read_csv(subject_csv, low_memory=False)
    ctrl = pd.read_csv(control_csv, low_memory=False)

    if not (subj["direction_source"] == "nuisance").all():
        fail(f"{subject_csv} has a direction_source other than 'nuisance' -- "
             f"wrong file for the observed rows")
    if not (ctrl["direction_source"] == "random").all():
        fail(f"{control_csv} has a direction_source other than 'random' -- "
             f"wrong file for the null draws")

    obs = subj[np.isclose(subj["alpha"].to_numpy(dtype=float), RANDOM_ALPHA)].copy()
    if obs.empty:
        fail(f"{subject_csv}: no alpha == {RANDOM_ALPHA} rows")
    rnd = ctrl[np.isclose(ctrl["alpha"].to_numpy(dtype=float), RANDOM_ALPHA)].copy()
    if rnd.empty:
        fail(f"{control_csv}: no alpha == {RANDOM_ALPHA} rows")

    group_cols = ["stream", "condition", "steering_layer"]

    obs_rate = (
        obs.groupby(group_cols, as_index=False)["prediction_flip"].mean()
        .rename(columns={"prediction_flip": "flip_rate_observed"})
    )
    n_participants = (
        obs.groupby(group_cols, as_index=False)["participant_id"].nunique()
        .rename(columns={"participant_id": "n_participants"})
    )

    null_per_draw = (
        rnd.groupby(group_cols + ["direction_draw"], as_index=False)["prediction_flip"].mean()
        .rename(columns={"prediction_flip": "null_flip_rate"})
    )

    recs = []
    for key, g_obs in obs_rate.groupby(group_cols):
        stream, condition, steering_layer = key
        null_g = null_per_draw[
            (null_per_draw["stream"] == stream) & (null_per_draw["condition"] == condition)
            & (null_per_draw["steering_layer"] == steering_layer)
        ]
        if null_g.empty:
            fail(f"(stream={stream}, condition={condition}, steering_layer="
                 f"{steering_layer}) has no random draws in {control_csv}")
        stats = rns.flip_rate_null_stats(
            float(g_obs["flip_rate_observed"].iloc[0]),
            null_g["null_flip_rate"].to_numpy(dtype=np.float64),
        )
        n_part = n_participants[
            (n_participants["stream"] == stream) & (n_participants["condition"] == condition)
            & (n_participants["steering_layer"] == steering_layer)
        ]["n_participants"].iloc[0]
        recs.append({
            "backbone": args.backbone, "experiment": EXPERIMENT,
            "stream": stream, "condition": condition, "steering_layer": int(steering_layer),
            "n_participants": int(n_part),
            **{k: v for k, v in stats.items() if k != "n_draws"},
            "n_draws": stats["n_draws"],
        })

    df = pd.DataFrame(recs)
    df = _annotate_conditions(df, condition_col="condition")
    df["statistic"] = "flip_rate"
    df = rns.add_bh(df, "p_empirical", "q_BH", FDR_FAMILY_KEYS)
    df["fdr_family_definition"] = " | ".join(FDR_FAMILY_KEYS)
    return df


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True,
                    help="e.g. hubert (r=11 only), hubert_layers9_10 (r in 9,10,11), "
                         "hubert_all_layers (r in 0..11, once its GPU run finishes)")
    ap.add_argument("--step9-only-root", default="results/step9_random_null_only")
    ap.add_argument("--out-root", default="results/random_direction_null")
    args = ap.parse_args()

    step9_dir = rns.resolve(args.step9_only_root) / args.backbone
    subject_csv = step9_dir / "exp3b_subject_steering.csv"
    control_csv = step9_dir / "exp3b_control_steering.csv"
    if not subject_csv.exists() or not control_csv.exists():
        fail(f"{subject_csv} or {control_csv} not found -- run "
             f"shell_scripts/step9/run_random_null_only.sh for this backbone first")

    df = build_table(subject_csv, control_csv, args)

    out_dir = rns.resolve(args.out_root) / "e3" / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    stats_path = rns.write_csv(df, out_dir / "e3_random_null_flip_stats.csv")
    rns.write_parquet(df, out_dir / "e3_random_null_flip_stats.parquet")

    layers_covered = sorted(int(l) for l in df["steering_layer"].unique())
    rns.write_json({
        "experiment": EXPERIMENT, "backbone": args.backbone,
        "statistic": "flip_rate",
        "generated_new_random_draws": False,
        "reused_from": {"subject_csv": str(subject_csv), "control_csv": str(control_csv)},
        "formula": "null_flip_rate_per_draw = mean(prediction_flip) over the group's "
                   "participants for random rows sharing direction_draw; "
                   "flip_observed = mean(prediction_flip) over nuisance rows at alpha=+1 "
                   "(both prediction_flip columns already written by 9d/04_apply_readout.sh)",
        "steering_layers_covered": layers_covered,
        "n_rows": int(len(df)),
        "n_conditions": int(df["condition"].nunique()),
        "fdr_family_keys": FDR_FAMILY_KEYS,
        "git_commit": rns.git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "device": "cpu",
    }, out_dir / "run_metadata_flip.json")

    n_sig = int((df["p_empirical"] < 0.05).sum())
    n_sig_q = int((df["q_BH"] < 0.05).sum())
    print(f"{stats_path}: {len(df)} rows, steering layers covered: {layers_covered}")
    print(f"  p_empirical < 0.05: {n_sig}/{len(df)}; q_BH < 0.05: {n_sig_q}/{len(df)}")


if __name__ == "__main__":
    main()
