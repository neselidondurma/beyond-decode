#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import (cluster_bootstrap_ci, fail, git_commit,  # noqa: E402
                            load_config, resolve, sha256_of, write_json)

STAGE = "_alpha_dose_response_audit"
GROUP_KEYS = ["stream", "condition", "steering_layer"]


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def spearman(x, y):
    x, y = np.asarray(x, dtype=np.float64), np.asarray(y, dtype=np.float64)
    finite = np.isfinite(x) & np.isfinite(y)
    if finite.sum() < 3 or np.ptp(x[finite]) == 0:
        return float("nan")
    r = pd.Series(x[finite]).corr(pd.Series(y[finite]), method="spearman")
    return float(r) if pd.notna(r) else float("nan")


def sign_consistent(vals):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v) & (v != 0)]
    if v.size == 0:
        return float("nan")
    return bool(np.all(v > 0) or np.all(v < 0))


def any_sign_reversal(vals):
    v = np.asarray(vals, dtype=np.float64)
    v = v[np.isfinite(v) & (v != 0)]
    if v.size < 2:
        return float("nan")
    signs = np.sign(v)
    return bool(np.any(signs[1:] != signs[:-1]))


def saturation_flag(abs_alpha, abs_delta):
    a, d = np.asarray(abs_alpha, dtype=np.float64), np.asarray(abs_delta, dtype=np.float64)
    finite = np.isfinite(a) & np.isfinite(d)
    a, d = a[finite], d[finite]
    if a.size < 2:
        return float("nan")
    order = np.argsort(a)
    a, d = a[order], d[order]
    return bool(d[-1] < np.max(d[:-1]))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    out, part = cfg["outputs"], cfg["partition"]
    boot_cfg = cfg["uncertainty"]["bootstrap"]

    subject = read_csv(out["subject_csv"], "9d")
    if (subject["partition"] == part["forbidden"]).any():
        die(f"{part['forbidden']} rows reached 9i via {out['subject_csv']}")

    df = subject.copy()
    df["steering_layer"] = df["steering_layer"].astype(int)
    df["abs_alpha"] = df["alpha"].abs()
    df["abs_delta_z_ad"] = df["delta_z_ad"].abs()

    streams = sorted(df["stream"].unique())
    conditions = sorted(df["condition"].unique())
    layers = sorted(df["steering_layer"].unique())

    subj_rows = []
    key_cols = ["participant_id", "stream", "condition", "steering_layer"]
    for (pid, stream, cond, layer), g in df.groupby(key_cols, sort=True):
        g = g.sort_values("alpha")
        alpha = g["alpha"].to_numpy(dtype=np.float64)
        dz = g["delta_z_ad"].to_numpy(dtype=np.float64)
        finite = np.isfinite(alpha) & np.isfinite(dz)
        a, z = alpha[finite], dz[finite]

        rho = spearman(a, z)
        mono_inc = bool(np.all(np.diff(z) >= 0)) if z.size >= 2 else float("nan")
        mono_dec = bool(np.all(np.diff(z) <= 0)) if z.size >= 2 else float("nan")
        mono_either = (bool(mono_inc or mono_dec)
                       if isinstance(mono_inc, bool) and isinstance(mono_dec, bool)
                       else float("nan"))

        pos = g[g["alpha"] > 0].sort_values("alpha")
        neg = g[g["alpha"] < 0].sort_values("abs_alpha")
        pos_consistent = sign_consistent(pos["delta_z_ad"])
        neg_consistent = sign_consistent(neg["delta_z_ad"])
        pos_reversal = any_sign_reversal(pos["delta_z_ad"])
        neg_reversal = any_sign_reversal(neg["delta_z_ad"])

        both_branches = pd.concat([pos, neg])
        sat_flag = saturation_flag(both_branches["abs_alpha"], both_branches["abs_delta_z_ad"])

        subj_rows.append({
            "participant_id": pid, "stream": stream, "condition": cond,
            "steering_layer": int(layer),
            "diagnosis": g["diagnosis"].iloc[0], "outer_fold": int(g["outer_fold"].iloc[0]),
            "n_alpha_points": int(z.size),
            "spearman_rho": rho,
            "monotonic_increasing": mono_inc, "monotonic_decreasing": mono_dec,
            "monotonic_either": mono_either,
            "positive_alpha_sign_consistent": pos_consistent,
            "negative_alpha_sign_consistent": neg_consistent,
            "sign_reversal_positive_alpha": pos_reversal,
            "sign_reversal_negative_alpha": neg_reversal,
            "saturation_or_reversal_flag": sat_flag,
        })
    subj_df = pd.DataFrame(subj_rows)

    qc_path = resolve(out.get("activation_qc_csv", ""))
    if out.get("activation_qc_csv") and qc_path.exists():
        qc = pd.read_csv(qc_path)
        qc = qc.rename(columns={
            "hidden_norm_layer_readout_baseline": "norm_h_original",
            "hidden_norm_layer_readout_steered": "norm_h_steered",
            "relative_change_layer_readout": "relative_norm_change",
        })
        diag_cols = ["row_id", "stream", "outer_fold", "condition", "alpha", "steering_layer",
                     "norm_h_original", "norm_h_steered", "relative_norm_change"]
        diag_cols = [c for c in diag_cols if c in qc.columns]
        diag = qc[diag_cols].drop_duplicates(
            subset=["row_id", "stream", "outer_fold", "condition", "alpha", "steering_layer"])
        per_alpha = df.merge(
            diag, on=["row_id", "stream", "outer_fold", "condition", "alpha", "steering_layer"],
            how="left") if "row_id" in df.columns else None
        if per_alpha is not None:
            per_alpha_diag = (per_alpha.groupby(key_cols + ["alpha"], sort=True)[
                ["norm_h_original", "norm_h_steered", "relative_norm_change"]].mean()
                .reset_index())
            per_alpha_diag_csv = str(resolve(out["step9_dir"]) / "e3_alpha_activation_diagnostics.csv")
            per_alpha_diag.to_csv(per_alpha_diag_csv, index=False)
        else:
            per_alpha_diag_csv = None
    else:
        per_alpha_diag_csv = None

    subj_out = resolve(out["alpha_subject_level_csv"])
    subj_df.to_csv(subj_out, index=False)

    group_rows = []
    i = 0
    for (stream, cond, layer, alpha), g in df.groupby(GROUP_KEYS + ["alpha"], sort=True):
        info = cluster_bootstrap_ci(g, "delta_z_ad", cfg, seed_offset=i, stage=STAGE)
        i += 1
        z = g["delta_z_ad"].to_numpy(dtype=np.float64)
        finite = z[np.isfinite(z)]
        group_rows.append({
            "stream": stream, "condition": cond, "steering_layer": int(layer),
            "alpha": float(alpha), "n": int(g["participant_id"].nunique()),
            "mean_delta_z": float(finite.mean()) if finite.size else float("nan"),
            "median_delta_z": float(np.median(finite)) if finite.size else float("nan"),
            "std_delta_z": float(finite.std(ddof=1)) if finite.size > 1 else float("nan"),
            "ci95_low_delta_z": info["ci_low"], "ci95_high_delta_z": info["ci_high"],
            "fraction_positive_delta": float((finite > 0).mean()) if finite.size else float("nan"),
            "fraction_negative_delta": float((finite < 0).mean()) if finite.size else float("nan"),
            "prediction_flip_rate": float(g["prediction_flip"].mean()) if "prediction_flip" in g else float("nan"),
        })

    for (stream, cond, layer), g in subj_df.groupby(GROUP_KEYS, sort=True):
        def frac_true(col):
            v = g[col]
            valid = v.isin([True, False])
            return float(v[valid].mean()) if valid.any() else float("nan")

        group_rows.append({
            "stream": stream, "condition": cond, "steering_layer": int(layer),
            "alpha": float("nan"), "n": int(g["participant_id"].nunique()),
            "median_participant_spearman_rho": float(g["spearman_rho"].median()),
            "mean_participant_spearman_rho": float(g["spearman_rho"].mean()),
            "fraction_monotonic_either": frac_true("monotonic_either"),
            "fraction_positive_alpha_sign_consistent": frac_true("positive_alpha_sign_consistent"),
            "fraction_negative_alpha_sign_consistent": frac_true("negative_alpha_sign_consistent"),
            "fraction_sign_reversal": float(
                pd.concat([g["sign_reversal_positive_alpha"], g["sign_reversal_negative_alpha"]])
                .dropna().astype(bool).mean()) if g[["sign_reversal_positive_alpha",
                                                      "sign_reversal_negative_alpha"]].notna().any().any() else float("nan"),
            "fraction_saturation_or_reversal_flag": frac_true("saturation_or_reversal_flag"),
        })
    group_df = pd.DataFrame(group_rows)
    group_df.to_csv(resolve(out["alpha_group_summary_csv"]), index=False)

    ord_subj_rows = []
    for (pid, stream, cond, layer), g in df.groupby(key_cols, sort=True):
        for sign_label, gg in [("positive", g[g["alpha"] > 0]), ("negative", g[g["alpha"] < 0])]:
            rho = spearman(gg["abs_alpha"], gg["abs_delta_z_ad"])
            ord_subj_rows.append({
                "participant_id": pid, "stream": stream, "condition": cond,
                "steering_layer": int(layer), "alpha_sign": sign_label,
                "spearman_rho_abs_alpha_vs_abs_delta": rho,
            })
    ord_subj_df = pd.DataFrame(ord_subj_rows)

    mono_rows = []
    for i, ((stream, cond, layer, sign_label), g) in enumerate(ord_subj_df.groupby(
            ["stream", "condition", "steering_layer", "alpha_sign"], sort=True)):
        rho = g["spearman_rho_abs_alpha_vs_abs_delta"].to_numpy(dtype=np.float64)
        finite = rho[np.isfinite(rho)]
        gg = g.rename(columns={"spearman_rho_abs_alpha_vs_abs_delta": "value"})[
            ["participant_id", "stream", "value"]]
        info = cluster_bootstrap_ci(gg, "value", cfg, seed_offset=i, stage=STAGE)
        mono_rows.append({
            "stream": stream, "condition": cond, "steering_layer": int(layer),
            "alpha_sign": sign_label, "n_participants": int(finite.size),
            "mean_spearman_rho": float(finite.mean()) if finite.size else float("nan"),
            "median_spearman_rho": float(np.median(finite)) if finite.size else float("nan"),
            "ci95_low_spearman_rho": info["ci_low"], "ci95_high_spearman_rho": info["ci_high"],
            "fraction_positive_correlation": float((finite > 0).mean()) if finite.size else float("nan"),
        })
    mono_df = pd.DataFrame(mono_rows)
    mono_df.to_csv(resolve(out["alpha_monotonicity_csv"]), index=False)

    dr_cfg = cfg.get("dose_response", {})
    pairs = dr_cfg.get("symmetry", {}).get("pairs", [[-0.5, 0.5], [-1.0, 1.0], [-2.0, 2.0]])

    rev_rows = []
    seed_i = 0
    for neg, pos in pairs:
        neg, pos = float(neg), float(pos)
        for stream in streams:
            for cond in conditions:
                for layer in layers:
                    seed_i += 1
                    gneg = df[(df["stream"] == stream) & (df["condition"] == cond)
                              & (df["steering_layer"] == layer) & (df["alpha"] == neg)][
                        ["participant_id", "delta_z_ad"]].rename(columns={"delta_z_ad": "delta_minus"})
                    gpos = df[(df["stream"] == stream) & (df["condition"] == cond)
                              & (df["steering_layer"] == layer) & (df["alpha"] == pos)][
                        ["participant_id", "delta_z_ad"]].rename(columns={"delta_z_ad": "delta_plus"})
                    m = gpos.merge(gneg, on="participant_id", how="inner")
                    if m.empty:
                        continue
                    m["opposite_sign"] = np.sign(m["delta_plus"]) != np.sign(m["delta_minus"])
                    m["symmetry_error"] = m["delta_plus"] + m["delta_minus"]
                    with np.errstate(divide="ignore", invalid="ignore"):
                        m["magnitude_ratio"] = m["delta_plus"].abs() / m["delta_minus"].abs()
                    m["neg_delta_minus"] = -m["delta_minus"]

                    finite_se = m["symmetry_error"].to_numpy(dtype=np.float64)
                    finite_se = finite_se[np.isfinite(finite_se)]
                    m["stream"] = stream
                    info = cluster_bootstrap_ci(m, "symmetry_error", cfg,
                                                seed_offset=seed_i, stage=STAGE)
                    pear = (m["delta_plus"].corr(m["neg_delta_minus"], method="pearson")
                            if len(m) >= 2 else float("nan"))
                    spear = (m["delta_plus"].corr(m["neg_delta_minus"], method="spearman")
                            if len(m) >= 2 else float("nan"))
                    rev_rows.append({
                        "stream": stream, "condition": cond, "steering_layer": int(layer),
                        "alpha_neg": neg, "alpha_pos": pos, "n_participants": int(len(m)),
                        "fraction_opposite_sign": float(m["opposite_sign"].mean()),
                        "median_symmetry_error": float(np.median(finite_se)) if finite_se.size else float("nan"),
                        "ci95_low_symmetry_error": info["ci_low"], "ci95_high_symmetry_error": info["ci_high"],
                        "median_magnitude_ratio": float(np.nanmedian(
                            m["magnitude_ratio"].replace([np.inf, -np.inf], np.nan).to_numpy(dtype=np.float64))),
                        "pearson_delta_plus_vs_neg_delta_minus": float(pear) if pd.notna(pear) else float("nan"),
                        "spearman_delta_plus_vs_neg_delta_minus": float(spear) if pd.notna(spear) else float("nan"),
                    })
    rev_df = pd.DataFrame(rev_rows)
    rev_df.to_csv(resolve(out["alpha_reversibility_csv"]), index=False)

    write_json(str(resolve(out["step9_dir"]) / "step9i_run_metadata.json"), {
        "step": "step9i", "partition": part["use"], "final_test_used": False,
        "streams": streams, "conditions": conditions, "steering_layers": [int(k) for k in layers],
        "n_subject_level_rows": int(len(subj_df)), "n_group_summary_rows": int(len(group_df)),
        "n_monotonicity_rows": int(len(mono_df)), "n_reversibility_rows": int(len(rev_df)),
        "activation_diagnostics_csv": per_alpha_diag_csv,
        "bootstrap": boot_cfg,
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(),
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    })

    print(f"\n  {out['alpha_subject_level_csv']}  ({len(subj_df)} rows)")
    print(f"  {out['alpha_group_summary_csv']}  ({len(group_df)} rows)")
    print(f"  {out['alpha_monotonicity_csv']}  ({len(mono_df)} rows)")
    print(f"  {out['alpha_reversibility_csv']}  ({len(rev_df)} rows)")
    if per_alpha_diag_csv:
        print(f"  {per_alpha_diag_csv}  (optional section E diagnostics)")
    print("\n[step9i] OK -- alpha dose-response / monotonicity audit written.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
