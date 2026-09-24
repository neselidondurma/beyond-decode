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

STAGE = "e2_random_null_flip_table"
EXPERIMENT = "E2"
FDR_FAMILY_KEYS = ["backbone", "experiment", "stream", "layer", "statistic"]


def fail(msg):
    rns.fail(STAGE, msg)


def build_table(out_dir, observed, args):
    unit_dir = out_dir / "per_unit"
    rows_files = sorted(unit_dir.glob("*_rows.parquet"))
    if not rows_files:
        fail(f"no *_rows.parquet under {unit_dir} -- run src/step7_random_null_e2.py first")

    obs_key = observed[["subject_id", "stream", "condition", "layer", "z_clean", "prediction_flip"]]

    recs = []
    for rows_path in rows_files:
        rows = pd.read_parquet(rows_path)
        npz_path = Path(str(rows_path)[: -len("_rows.parquet")] + ".npz")
        with np.load(npz_path, allow_pickle=False) as z:
            DZ = np.asarray(z["delta_z_rand"], dtype=np.float64)
        if DZ.shape[0] != len(rows):
            fail(f"{rows_path}: {len(rows)} rows but {DZ.shape[0]} draw rows in {npz_path}")

        merged = rows.merge(
            obs_key, on=["subject_id", "stream", "condition", "layer"],
            how="left", validate="one_to_one",
        )
        if merged["z_clean"].isna().any():
            missing = merged[merged["z_clean"].isna()]
            fail(f"{rows_path}: {len(missing)} row(s) have no matching observed "
                 f"z_clean in {args.step7_dir}/exp2_subject_effects.csv")

        z_clean = merged["z_clean"].to_numpy(dtype=np.float64)
        z_rand = z_clean[:, None] + DZ
        flip_random = np.sign(z_clean)[:, None] != np.sign(z_rand)
        flip_observed_row = merged["prediction_flip"].to_numpy(dtype=bool)

        merged["_flip_observed"] = flip_observed_row
        n_draws = DZ.shape[1]

        for layer, g in merged.groupby("layer"):
            idx = g.index.to_numpy()
            obs_rate = float(g["_flip_observed"].mean())
            null_per_draw = flip_random[idx].mean(axis=0)
            stats = rns.flip_rate_null_stats(obs_rate, null_per_draw)
            recs.append({
                "backbone": args.backbone, "experiment": EXPERIMENT,
                "stream": g["stream"].iloc[0], "condition": g["condition"].iloc[0],
                "layer": int(layer), "n_subjects": len(g), "n_draws": n_draws,
                **{k: v for k, v in stats.items() if k != "n_draws"},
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
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out-root", default="results/random_direction_null")
    ap.add_argument("--step7-dir", default=None,
                    help="default: results/<backbone>/step7")
    args = ap.parse_args()
    if args.step7_dir is None:
        args.step7_dir = f"results/{args.backbone}/step7"

    out_dir = rns.resolve(args.out_root) / "e2" / args.backbone
    if not out_dir.exists():
        fail(f"{out_dir} not found -- run src/step7_random_null_e2.py for this backbone first")

    observed_path = rns.resolve(args.step7_dir) / "exp2_subject_effects.csv"
    if not observed_path.exists():
        fail(f"{observed_path} not found")
    observed = pd.read_csv(observed_path)

    df = build_table(out_dir, observed, args)

    stats_path = rns.write_csv(df, out_dir / "e2_random_null_flip_stats.csv")
    rns.write_parquet(df, out_dir / "e2_random_null_flip_stats.parquet")
    rns.write_json({
        "experiment": EXPERIMENT, "backbone": args.backbone,
        "statistic": "flip_rate",
        "generated_new_random_draws": False,
        "reused_from": str(out_dir / "per_unit"),
        "formula": "z_rand = z_clean + delta_z_rand; "
                   "flip_random = sign(z_clean) != sign(z_rand); "
                   "null_flip_rate_per_draw = mean over group subjects, per draw",
        "n_rows": int(len(df)),
        "n_layers": int(df["layer"].nunique()),
        "n_conditions": int(df["condition"].nunique()),
        "fdr_family_keys": FDR_FAMILY_KEYS,
        "observed_source": str(observed_path),
        "git_commit": rns.git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "device": "cpu",
    }, out_dir / "run_metadata_flip.json")

    n_sig = int((df["p_empirical"] < 0.05).sum())
    n_sig_q = int((df["q_BH"] < 0.05).sum())
    print(f"{stats_path}: {len(df)} rows ({df['layer'].nunique()} layers x "
          f"{df['condition'].nunique()} conditions x {df['stream'].nunique()} streams)")
    print(f"  p_empirical < 0.05: {n_sig}/{len(df)}; q_BH < 0.05: {n_sig_q}/{len(df)}")


if __name__ == "__main__":
    main()
