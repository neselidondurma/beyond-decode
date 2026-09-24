#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import (cluster_bootstrap_ci, empirical_p, fail,  # noqa: E402
                            git_commit, load_config, resolve, sha256_of,
                            write_json)

STAGE = "e"

STATS = [("delta_z_ad", "delta_z_ad"), ("delta_p_ad", "delta_p_ad")]


def p_and_floor(observed, null_values, two_sided=True):
    null_values = np.asarray(null_values, dtype=np.float64)
    B = int(null_values.size)
    p = empirical_p(observed, null_values, two_sided=two_sided)
    floor = 1.0 / (B + 1.0)
    cnt = int(round(p * (B + 1.0) - 1.0)) if B else 0
    return p, cnt, floor


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def describe(df, cfg, seed_offset=0, bootstrap=True):
    ddof = int(cfg["uncertainty"]["fold_summary"]["std_ddof"])
    unit_col = cfg["uncertainty"]["bootstrap"]["cluster_unit"]
    row = {"n": int(len(df)), "n_subjects": int(df[unit_col].nunique())}
    for i, (name, col) in enumerate(STATS):
        v = df[col].to_numpy(dtype=np.float64)
        finite = v[np.isfinite(v)]
        row[f"mean_{name}"] = float(finite.mean()) if finite.size else float("nan")
        row[f"median_{name}"] = float(np.median(finite)) if finite.size else float("nan")
        row[f"sd_{name}"] = float(finite.std(ddof=ddof)) if finite.size > ddof else float("nan")
        row[f"n_{name}"] = int(finite.size)
        if bootstrap:
            info = cluster_bootstrap_ci(df, col, cfg, seed_offset=seed_offset * 100 + i,
                                        stage=STAGE)
            row[f"ci95_low_{name}"] = info["ci_low"]
            row[f"ci95_high_{name}"] = info["ci_high"]

    row["prediction_flip_rate"] = float(df["prediction_flip"].mean()) if len(df) else float("nan")
    tgt = cfg["target"]
    y_true = (df["diagnosis"] == tgt["positive_class"]).astype(int).to_numpy()
    two_class = len(y_true) and len(np.unique(y_true)) == 2
    if two_class:
        from sklearn.metrics import balanced_accuracy_score, roc_auc_score
        row["balanced_accuracy_baseline"] = float(
            balanced_accuracy_score(y_true, df["pred_baseline"].to_numpy()))
        row["balanced_accuracy_after_steering"] = float(
            balanced_accuracy_score(y_true, df["pred_steered"].to_numpy()))
        row["auc_baseline"] = float(
            roc_auc_score(y_true, df["z_ad_baseline"].to_numpy()))
        row["auc_after_steering"] = float(
            roc_auc_score(y_true, df["z_ad_steered"].to_numpy()))
    else:
        row["balanced_accuracy_baseline"] = float("nan")
        row["balanced_accuracy_after_steering"] = float("nan")
        row["auc_baseline"] = float("nan")
        row["auc_after_steering"] = float("nan")
    row["mean_relative_perturbation_layer_k"] = float(
        df["relative_perturbation_layer_k"].mean()) if len(df) else float("nan")
    row["n_large_perturbation_flagged"] = int(
        df["qc_flags"].astype(str).str.contains("large_perturbation").sum())
    return row


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    out, part = cfg["outputs"], cfg["partition"]
    dr_cfg = cfg["dose_response"]

    subject = read_csv(out["subject_csv"], "9d")
    controls = read_csv(out["controls_csv"], "9d")

    if (subject["partition"] == part["forbidden"]).any():
        die(f"{part['forbidden']} rows reached 9e via {out['subject_csv']}")
    if (controls["partition"] == part["forbidden"]).any():
        die(f"{part['forbidden']} rows reached 9e via {out['controls_csv']}")

    prim = subject[subject["analysis_role"] == "primary"].copy()
    if prim.empty:
        die(f"no analysis_role == 'primary' rows in {out['subject_csv']}")
    streams = sorted(prim["stream"].unique())
    conditions = sorted(prim["condition"].unique())
    alphas = sorted(prim["alpha"].unique())
    ddof = int(cfg["uncertainty"]["fold_summary"]["std_ddof"])

    fold_rows = []
    for (stream, cond, alpha, k), g in prim.groupby(
            ["stream", "condition", "alpha", "outer_fold"], sort=True):
        row = {"stream": stream, "condition": cond, "alpha": float(alpha),
              "alpha_band": g["alpha_band"].iloc[0], "outer_fold": int(k),
              "analysis_role": g["analysis_role"].iloc[0],
              "model_path": g["model_path"].iloc[0]}
        row.update(describe(g, cfg, bootstrap=False))
        fold_rows.append(row)
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(resolve(out["fold_summary_csv"]), index=False)

    sum_rows = []
    for i, ((stream, cond, alpha), g) in enumerate(
            prim.groupby(["stream", "condition", "alpha"], sort=True)):
        row = {"stream": stream, "condition": cond, "alpha": float(alpha),
              "alpha_band": g["alpha_band"].iloc[0],
              "analysis_role": g["analysis_role"].iloc[0],
              "reference_condition": g["reference_condition"].iloc[0],
              "steering_layer": int(g["steering_layer"].iloc[0]),
              "readout_layer": int(g["readout_layer"].iloc[0]),
              "n_outer_folds": int(g["outer_fold"].nunique())}
        row.update(describe(g, cfg, seed_offset=i, bootstrap=True))
        f = folds_df[(folds_df["stream"] == stream) & (folds_df["condition"] == cond)
                     & (folds_df["alpha"] == alpha)]
        for name, _ in STATS:
            row[f"fold_mean_of_mean_{name}"] = float(f[f"mean_{name}"].mean())
            row[f"fold_sd_of_mean_{name}"] = (float(f[f"mean_{name}"].std(ddof=ddof))
                                             if len(f) > ddof else float("nan"))
        sum_rows.append(row)
    summary = pd.DataFrame(sum_rows)
    summary.to_csv(resolve(out["summary_csv"]), index=False)

    if cfg["uncertainty"]["by_diagnosis"]["enabled"]:
        rows = []
        for i, ((stream, cond, alpha, dx), g) in enumerate(
                prim.groupby(["stream", "condition", "alpha", "diagnosis"], sort=True)):
            row = {"stream": stream, "condition": cond, "alpha": float(alpha),
                  "diagnosis": dx, "diagnosis_display": g["diagnosis_display"].iloc[0],
                  "role": cfg["uncertainty"]["by_diagnosis"]["role"]}
            row.update(describe(g, cfg, seed_offset=1000 + i, bootstrap=True))
            rows.append(row)
        pd.DataFrame(rows).to_csv(resolve(out["by_diagnosis_csv"]), index=False)

    dose_rows = []
    for (pid, stream, cond), g in prim.groupby(
            ["participant_id", "stream", "condition"], sort=True):
        g = g.sort_values("alpha")
        a = g["alpha"].to_numpy(dtype=np.float64)
        z = g["delta_z_ad"].to_numpy(dtype=np.float64)
        finite = np.isfinite(a) & np.isfinite(z)
        n_points = int(finite.sum())
        if n_points >= 2 and np.ptp(a[finite]) > 0:
            slope, intercept = np.polyfit(a[finite], z[finite], 1)
            slope, intercept = float(slope), float(intercept)
        else:
            slope, intercept = float("nan"), float("nan")
        rho = (pd.Series(a[finite]).corr(pd.Series(z[finite]), method="spearman")
              if n_points >= 3 else float("nan"))
        dose_rows.append({
            "participant_id": pid, "stream": stream, "condition": cond,
            "diagnosis": g["diagnosis"].iloc[0], "outer_fold": int(g["outer_fold"].iloc[0]),
            "n_alpha_points": n_points, "ols_slope_delta_z_per_alpha": slope,
            "ols_intercept": intercept,
            "spearman_rho_monotonicity": (float(rho) if pd.notna(rho) else float("nan")),
        })
    dose_df = pd.DataFrame(dose_rows)
    dose_df.to_csv(resolve(out["dose_response_csv"]), index=False)

    sym_rows = []
    for i, (neg, pos) in enumerate(dr_cfg["symmetry"]["pairs"]):
        neg, pos = float(neg), float(pos)
        for stream in streams:
            for cond in conditions:
                gneg = prim[(prim["stream"] == stream) & (prim["condition"] == cond)
                           & (prim["alpha"] == neg)][["participant_id", "delta_z_ad"]]
                gpos = prim[(prim["stream"] == stream) & (prim["condition"] == cond)
                           & (prim["alpha"] == pos)][["participant_id", "delta_z_ad"]]
                m = gneg.merge(gpos, on="participant_id", suffixes=("_neg", "_pos"))
                if m.empty:
                    continue
                m["paired_sum"] = m["delta_z_ad_pos"] + m["delta_z_ad_neg"]
                m["abs_asymmetry"] = m["paired_sum"].abs()
                m["stream"] = stream
                info_sum = cluster_bootstrap_ci(m, "paired_sum", cfg,
                                                seed_offset=5000 + i, stage=STAGE)
                info_abs = cluster_bootstrap_ci(m, "abs_asymmetry", cfg,
                                                seed_offset=6000 + i, stage=STAGE)
                sym_rows.append({
                    "stream": stream, "condition": cond,
                    "alpha_negative": neg, "alpha_positive": pos,
                    "n_subjects": int(len(m)),
                    "mean_sum_of_paired_deltas": info_sum["mean"],
                    "ci95_low_sum": info_sum["ci_low"], "ci95_high_sum": info_sum["ci_high"],
                    "mean_abs_asymmetry": info_abs["mean"],
                    "ci95_low_abs_asymmetry": info_abs["ci_low"],
                    "ci95_high_abs_asymmetry": info_abs["ci_high"],
                    "perfect_symmetry_not_required": True,
                })
    pd.DataFrame(sym_rows).to_csv(resolve(out["symmetry_csv"]), index=False)

    sf_cfg = dr_cfg["sign_flip_test"]
    B = int(sf_cfg["n_permutations"])
    sf_enabled = bool(sf_cfg.get("enabled", True))
    test_rows = []
    family_std_null, family_std_obs = {}, {}
    if not sf_enabled:
        print("dose_response.sign_flip_test.enabled = false -- "
              "statistical_tests_csv will have zero rows")
    else:
        for si, stream in enumerate(streams):
            sdose = dose_df[dose_df["stream"] == stream]
            participants = sorted(sdose["participant_id"].unique())
            n = len(participants)
            rng = np.random.default_rng(int(sf_cfg["seed"]) + si)
            S = rng.choice(np.array([-1.0, 1.0]), size=(B, n))
            family_std_null[stream], family_std_obs[stream] = {}, {}
            for cond in conditions:
                g = sdose[sdose["condition"] == cond].set_index("participant_id")
                g = g.reindex(participants)
                slopes = g["ols_slope_delta_z_per_alpha"].to_numpy(dtype=np.float64)
                finite = np.isfinite(slopes)
                if finite.sum() < 2:
                    continue
                n_eff = int(finite.sum())
                slopes_e = slopes[finite]
                S_e = S[:, finite]
                observed_mean = float(slopes_e.mean())
                flipped = S_e * slopes_e
                null_mean = flipped.mean(axis=1)
                sd = flipped.std(axis=1, ddof=1)
                with np.errstate(invalid="ignore", divide="ignore"):
                    null_std = np.where(sd > 0, null_mean / (sd / np.sqrt(n_eff)), np.nan)
                obs_sd = slopes_e.std(ddof=1)
                observed_std = (observed_mean / (obs_sd / np.sqrt(n_eff))
                               if obs_sd > 0 else float("nan"))
                p, cnt, floor = p_and_floor(observed_mean, null_mean,
                                            two_sided=bool(sf_cfg["two_sided"]))
                family_std_null[stream][cond] = null_std
                family_std_obs[stream][cond] = observed_std
                test_rows.append({
                    "null_type": "sign_flip", "stream": stream, "condition": cond,
                    "statistic": "mean_per_subject_ols_slope", "observed": observed_mean,
                    "n_subjects": n_eff, "n_draws": B, "p_empirical": p, "p_floor": floor,
                    "n_at_least": cnt, "p_max_statistic": float("nan"),
                    "two_sided": bool(sf_cfg["two_sided"]),
                    "null_mean": float(np.nanmean(null_mean)), "null_sd": float(np.nanstd(null_mean)),
                    "null_q025": float(np.nanpercentile(null_mean, 2.5)),
                    "null_q975": float(np.nanpercentile(null_mean, 97.5)),
                    "alpha_level": float(sf_cfg["alpha_level"]),
                    "note": "H0: mean per-subject dose-response slope is zero; the observed "
                            "SLOPES are sign-flipped, nothing is refit and no noise is "
                            "regenerated",
                })
        if sf_cfg.get("max_statistic_correction", True):
            for stream in streams:
                members = family_std_null[stream]
                if not members:
                    continue
                stack = np.vstack([np.abs(v) for v in members.values()])
                max_null = np.nanmax(stack, axis=0)
                n_members = stack.shape[0]
                for cond, observed_std in family_std_obs[stream].items():
                    p, cnt, floor = p_and_floor(observed_std, max_null, two_sided=True)
                    unc = [r for r in test_rows if r["null_type"] == "sign_flip"
                          and r["stream"] == stream and r["condition"] == cond]
                    bonf = min(1.0, unc[0]["p_empirical"] * n_members) if unc else float("nan")
                    test_rows.append({
                        "null_type": "sign_flip_max_statistic", "stream": stream,
                        "condition": cond, "statistic": "standardized_mean_slope",
                        "observed": observed_std, "n_draws": int(max_null.size),
                        "p_empirical": float("nan"), "p_floor": floor, "n_at_least": cnt,
                        "p_max_statistic": p, "two_sided": True,
                        "null_mean": float(np.nanmean(max_null)),
                        "null_sd": float(np.nanstd(max_null)),
                        "null_q025": float(np.nanpercentile(max_null, 2.5)),
                        "null_q975": float(np.nanpercentile(max_null, 97.5)),
                        "alpha_level": float(sf_cfg["alpha_level"]),
                        "note": (f"family-wise over {n_members} condition(s) of stream {stream}; "
                                f"Bonferroni reference p = {bonf:.4g}, which decides nothing"),
                    })
    tests_df = pd.DataFrame(test_rows)
    tests_df.to_csv(resolve(out["statistical_tests_csv"]), index=False)

    ctrl_rows = []
    for stream in streams:
        for cond in conditions:
            for alpha in [-1.0, 1.0]:
                obs = prim[(prim["stream"] == stream) & (prim["condition"] == cond)
                          & (prim["alpha"] == alpha)]
                if obs.empty:
                    continue
                observed_mean = float(obs["delta_z_ad"].mean())
                observed_abs_mean = float(obs["delta_z_ad"].abs().mean())
                observed_p_mean = float(obs["delta_p_ad"].mean())
                for source in ("random", "shuffled", "random_orthogonal"):
                    c = controls[(controls["stream"] == stream) & (controls["condition"] == cond)
                                & (controls["alpha"] == alpha)
                                & (controls["direction_source"] == source)]
                    if c.empty:
                        continue
                    per_draw = c.groupby("direction_draw").agg(
                        mean_delta_z=("delta_z_ad", "mean"),
                        mean_abs_delta_z=("delta_z_ad", lambda v: v.abs().mean()),
                        mean_delta_p=("delta_p_ad", "mean"))
                    null_z = per_draw["mean_delta_z"].to_numpy(dtype=np.float64)
                    null_abs_z = per_draw["mean_abs_delta_z"].to_numpy(dtype=np.float64)
                    null_p = per_draw["mean_delta_p"].to_numpy(dtype=np.float64)
                    p_z, cnt_z, floor_z = p_and_floor(observed_mean, null_z, two_sided=True)
                    p_abs, cnt_abs, floor_abs = p_and_floor(observed_abs_mean, null_abs_z,
                                                            two_sided=True)
                    ctrl_rows.append({
                        "stream": stream, "condition": cond, "alpha": alpha,
                        "control_type": source, "n_draws": int(len(per_draw)),
                        "observed_mean_delta_z": observed_mean,
                        "observed_mean_abs_delta_z": observed_abs_mean,
                        "observed_mean_delta_p_ad": observed_p_mean,
                        "null_mean_delta_z": float(null_z.mean()),
                        "null_sd_delta_z": float(null_z.std(ddof=1)) if len(null_z) > 1 else float("nan"),
                        "null_q025_delta_z": float(np.percentile(null_z, 2.5)),
                        "null_q975_delta_z": float(np.percentile(null_z, 97.5)),
                        "p_empirical_delta_z": p_z, "p_floor_delta_z": floor_z,
                        "null_mean_abs_delta_z": float(null_abs_z.mean()),
                        "p_empirical_abs_delta_z": p_abs, "p_floor_abs_delta_z": floor_abs,
                        "null_mean_delta_p_ad": float(null_p.mean()),
                    })
    pd.DataFrame(ctrl_rows).to_csv(resolve(out["control_comparison_csv"]), index=False)

    write_json(str(resolve(out["step9_dir"]) / "step9e_run_metadata.json"), {
        "step": "step9e", "partition": part["use"], "final_test_used": False,
        "streams": streams, "conditions": conditions, "alphas": [float(a) for a in alphas],
        "n_subject_rows": int(len(prim)), "n_dose_response_rows": int(len(dose_df)),
        "n_symmetry_rows": int(len(sym_rows)), "n_statistical_test_rows": int(len(tests_df)),
        "n_control_comparison_rows": int(len(ctrl_rows)),
        "sign_flip_seed_base": int(sf_cfg["seed"]), "sign_flip_n_permutations": B,
        "bootstrap": cfg["uncertainty"]["bootstrap"],
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(),
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    })

    print(f"\n  {out['fold_summary_csv']}  ({len(folds_df)} rows)")
    print(f"  {out['summary_csv']}  ({len(summary)} rows)")
    print(f"  {out['by_diagnosis_csv']}")
    print(f"  {out['dose_response_csv']}  ({len(dose_df)} rows)")
    print(f"  {out['symmetry_csv']}  ({len(sym_rows)} rows)")
    print(f"  {out['statistical_tests_csv']}  ({len(tests_df)} rows)")
    print(f"  {out['control_comparison_csv']}  ({len(ctrl_rows)} rows)")
    print()
    for row in summary[summary["alpha"] == 1.0].to_dict("records"):
        print(f"  {row['stream']:5s} {row['condition']:16s} alpha=+1  "
              f"dz {row['mean_delta_z_ad']:+.4f} "
              f"[{row['ci95_low_delta_z_ad']:+.4f}, {row['ci95_high_delta_z_ad']:+.4f}]")
    print("\n[step9e] OK -- corpus-level Experiment 3B results written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
