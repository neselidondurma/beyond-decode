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

STAGE = "e4_random_null"
FDR_FAMILY_KEYS = ["backbone", "source_experiment", "stream", "layer", "statistic"]

E2_ID_COLUMNS = ["backbone", "subject_id", "diagnosis", "stream", "condition",
                 "concept", "severity", "layer", "layer_id", "analysis_role",
                 "fold", "partition", "representation_dim", "model_path",
                 "d_norm_standardized", "w_norm", "base_seed",
                 "row_seed", "seed_parts"]


def fail(msg):
    rns.fail(STAGE, msg)


def load_e2(root, backbone):
    unit_dir = root / "e2" / backbone / "per_unit"
    rows_files = sorted(unit_dir.glob("*_rows.parquet"))
    if not rows_files:
        fail(f"no E2 per-draw output under {unit_dir} -- run "
             f"src/step7_random_null_e2.py first")
    frames = []
    for rp in rows_files:
        rows = pd.read_parquet(rp)
        with np.load(Path(str(rp)[: -len("_rows.parquet")] + ".npz"),
                     allow_pickle=False) as z:
            CS = np.asarray(z["cosine_rand"], dtype=np.float64)
        if CS.shape[0] != len(rows):
            fail(f"{rp}: {len(rows)} rows but {CS.shape[0]} draw blocks")
        stats = rns.cosine_null_stats_matrix(rows["cosine_observed"].to_numpy(), CS)
        keep = [c for c in E2_ID_COLUMNS if c in rows.columns]
        out = pd.concat([rows[keep].reset_index(drop=True), stats], axis=1)
        out["source_experiment"] = "E2"
        out["outer_fold"] = rows["fold"].to_numpy()
        out["unit_id"] = rows["subject_id"].astype(str)
        frames.append(out)
    return pd.concat(frames, ignore_index=True)


def load_e3(root, backbone):
    d = root / "e3" / backbone
    obs_p, draw_p = d / "e3_observed.parquet", d / "e3_random_null_per_draw.parquet"
    if not obs_p.exists() or not draw_p.exists():
        fail(f"no E3 per-draw output under {d} -- run "
             f"src/step9_random_null_geometry_e3.py first")
    obs = pd.read_parquet(obs_p)
    rnd = pd.read_parquet(draw_p)
    keys = ["backbone", "stream", "outer_fold", "participant_id", "condition",
            "steering_layer"]
    grouped = {k: g["cosine_AD"].to_numpy() for k, g in rnd.groupby(keys, sort=False)}
    recs = []
    for r in obs.itertuples(index=False):
        k = tuple(getattr(r, c) for c in keys)
        null = grouped.get(k)
        if null is None or null.size == 0:
            fail(f"E3 observed row {k} has no random draws")
        st = rns.cosine_null_stats(r.cosine_AD, null)
        recs.append({
            "backbone": r.backbone, "source_experiment": "E3",
            "subject_id": r.participant_id, "unit_id": str(r.participant_id),
            "diagnosis": r.diagnosis, "stream": r.stream, "outer_fold": r.outer_fold,
            "fold": r.outer_fold, "condition": r.condition,
            "concept": r.concept, "severity": r.severity,
            "layer": r.steering_layer, "layer_id": f"steering_layer_{r.steering_layer}",
            "analysis_role": r.analysis_role, "partition": r.partition,
            "representation_dim": r.representation_dim, "model_path": r.model_path,
            "d_norm_standardized": r.d_norm_standardized, "w_norm": r.w_norm,
            "alpha": r.alpha, "rho_steering_scale_s_k": r.rho_steering_scale_s_k,
            "base_seed": r.direction_seed, "row_seed": r.direction_seed,
            "seed_parts": f"(stream, outer_fold, condition) = "
                          f"({r.stream}, {r.outer_fold}, {r.condition})",
            **st,
        })
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--backbone", required=True)
    ap.add_argument("--out-root", default="results/random_direction_null")
    ap.add_argument("--sources", nargs="*", default=["E2", "E3"],
                    choices=["E2", "E3"])
    ap.add_argument("--self-check", type=int, default=200,
                    help="re-run this many randomly chosen E2 rows through the "
                         "scalar reference implementation and fail on any "
                         "disagreement (0 disables)")
    args = ap.parse_args()

    root = rns.resolve(args.out_root)
    frames = []
    if "E2" in args.sources:
        frames.append(load_e2(root, args.backbone))
    if "E3" in args.sources:
        frames.append(load_e3(root, args.backbone))
    if not frames:
        fail("no source experiments selected")
    df = pd.concat(frames, ignore_index=True)

    if not np.isfinite(df["A_observed"].to_numpy(dtype=float)).all():
        fail("non-finite observed cosine reached E4")
    if float(np.nanmax(np.abs(df["A_observed"].to_numpy(dtype=float)))) > 1.0 + 1e-6:
        fail("observed cosine outside [-1, 1]")

    if args.self_check and "E2" in args.sources:
        e2 = df[df["source_experiment"] == "E2"]
        rng = np.random.default_rng(0)
        idx = rng.choice(len(e2), size=min(args.self_check, len(e2)), replace=False)
        sub = e2.iloc[idx]
        recomputed_p = (1.0 + sub["n_null_ge_observed_A"]) / (sub["n_draws"] + 1.0)
        err = float(np.max(np.abs(recomputed_p - sub["p_empirical_A"])))
        if err > 1e-12:
            fail(f"E2 p_A disagrees with its own counts by {err:.3e}")
        print(f"self-check: {len(sub)} E2 rows reproduce p_A from their counts "
              f"(max error {err:.1e})")

    df["statistic"] = "signed_cosine_AD"
    df = rns.add_bh(df, "p_empirical_A", "q_BH_A", FDR_FAMILY_KEYS)
    df = df.rename(columns={"fdr_family": "fdr_family_A"})
    df["fdr_family_definition"] = " | ".join(FDR_FAMILY_KEYS)

    out_dir = root / "e4" / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)
    rns.write_csv(df, out_dir / "e4_random_null_stats.csv")
    rns.write_parquet(df, out_dir / "e4_random_null_stats.parquet")

    axis = ["source_experiment", "stream", "layer", "condition"]
    summary = df.groupby(axis, sort=True).apply(
        lambda g: pd.Series({
            "n_tests": len(g),
            "n_draws_per_test": float(g["n_draws"].median()),
            "median_A_observed": float(g["A_observed"].median()),
            "mean_A_observed": float(g["A_observed"].mean()),
            "median_null_mean_A": float(g["null_mean_A"].median()),
            "median_null_mean_abs_A": float(g["null_mean_abs_A"].median()),
            "median_z_A": float(g["z_A"].median()),
            "median_p_empirical_A": float(g["p_empirical_A"].median()),
            "frac_p_lt_0p05": float((g["p_empirical_A"] < 0.05).mean()),
            "frac_q_lt_0p05": float((g["q_BH_A"] < 0.05).mean()),
        }), include_groups=False).reset_index()
    rns.write_csv(summary, out_dir / "e4_summary_by_axis.csv")

    rns.write_json({
        "experiment": "E4", "backbone": args.backbone,
        "spec": "mcp/random_baselines_for_exp2_3_4.md section 5",
        "generated_new_random_draws": False,
        "reused_from": {
            "E2": str(root / "e2" / args.backbone),
            "E3": str(root / "e3" / args.backbone),
        },
        "control_family": "random_direction ONLY",
        "not_related_to": "src/step8_null_controls.py's separate Step 8 "
                          "random-direction null (untouched by this analysis)",
        "sources": args.sources,
        "n_tests": int(len(df)),
        "n_tests_by_source": df["source_experiment"].value_counts().to_dict(),
        "fdr_family_keys": FDR_FAMILY_KEYS,
        "git_commit": rns.git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "device": "cpu",
    }, out_dir / "run_metadata.json")

    print(f"{out_dir}/e4_random_null_stats.csv: {len(df)} tests "
          f"({df['source_experiment'].value_counts().to_dict()})")
    print(f"{out_dir}/e4_summary_by_axis.csv: {len(summary)} rows")


if __name__ == "__main__":
    main()
