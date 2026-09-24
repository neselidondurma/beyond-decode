#!/usr/bin/env python3
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import balanced_accuracy_score

from step9_steering import load_readout, random_directions  # noqa: E402
from random_null_stats import cosine_null_stats, flip_rate_null_stats  # noqa: E402
from test_run_stage4b_random_null import null_cosines_for_group  # noqa: E402

from test_run_common import (backbones_of, load_registry, load_yaml,
                              read_output_dir, read_output_file, resolve,
                              resolve_or_backup)
import test_run_table2_aggregate as t2

N_PERM_E1 = 10000
PERM_SEED = 20260920
TEST_E4_BASE_SEED = 20260920


def _dev_e2_by_condition(backbone, readout_layer, stream):
    df = pd.read_csv(resolve(f"results/{backbone}/step7/exp2_subject_effects.csv"))
    g = df[(df["stream"] == stream) & (df["layer"] == readout_layer)]
    return g.groupby("condition")["prediction_flip"].mean()


def _dev_e3_by_condition(backbone, steering_layer, stream):
    df = pd.read_csv(resolve(f"results/{backbone}/step9/exp3b_subject_steering.csv"))
    g = df[(df["stream"] == stream) & (df["steering_layer"] == steering_layer)
           & (np.isclose(df["alpha"], t2.PRIMARY_ALPHA))]
    if "partition" in g.columns:
        g = g[g["partition"] == "DEV"]
    return g.groupby("condition")["prediction_flip"].mean()


def _dev_e4_input_by_condition(backbone, readout_layer, stream):
    df = pd.read_csv(resolve_or_backup(f"results/random_direction_null/e2/{backbone}/e2_random_null_stats.csv"))
    g = df[(df["stream"] == stream) & (df["layer"] == readout_layer)]
    return g.groupby("condition")["z_A"].mean()


def _dev_e4_repr_by_condition(backbone, steering_layer, stream):
    path = resolve_or_backup(f"results/random_direction_null/e3/{backbone}/e3_random_null_stats.csv")
    if not path.exists():
        return pd.Series(dtype=float)
    df = pd.read_csv(path)
    g = df[(df["stream"] == stream) & (df["steering_layer"] == steering_layer)
           & (np.isclose(df["alpha"], t2.PRIMARY_ALPHA))]
    return g.groupby("condition")["z_A"].mean()


def _test_e2_by_condition(bcfg, stream):
    out_dir = read_output_dir(bcfg)
    delta = pd.read_csv(out_dir / "test_exp2_delta.csv")
    baseline = pd.read_csv(out_dir / "test_baseline.csv")
    blogit = {(r["stream"], r["participant_id"]): r["ad_logit"] for _, r in baseline.iterrows()}
    d = delta[delta["stream"] == stream].copy()
    d["baseline_ad_logit"] = [blogit[(s, p)] for s, p in zip(d["stream"], d["participant_id"])]
    d["prediction_flip"] = (d["baseline_ad_logit"] > 0) != ((d["baseline_ad_logit"] + d["delta_ad_logit"]) > 0)
    return d.groupby("condition")["prediction_flip"].mean()


def _test_e3_by_condition(bcfg, stream):
    path = read_output_dir(bcfg) / "test_exp4_steering.csv"
    df = pd.read_csv(path)
    d = df[(df["stream"] == stream) & (np.isclose(df["alpha"], t2.PRIMARY_ALPHA))].copy()
    d["baseline_ad_logit"] = d["ad_logit"] - d["delta_steer"]
    d["prediction_flip"] = (d["baseline_ad_logit"] > 0) != (d["ad_logit"] > 0)
    return d.groupby("condition")["prediction_flip"].mean()


def _test_e4_input_by_condition(bcfg, stream):
    path = read_output_file(bcfg, "test_e4_input_random_null.csv")
    df = pd.read_csv(path)
    g = df[df["stream"] == stream]
    return g.groupby("condition")["z_A"].mean()


def _test_e4_repr_by_condition(bcfg, stream):
    true_path = read_output_file(bcfg, "test_e4_repr_true_random_null.csv")
    path = true_path if true_path.exists() else read_output_file(bcfg, "test_e4_repr_random_null.csv")
    df = pd.read_csv(path)
    g = df[df["stream"] == stream]
    return g.groupby("condition")["z_A"].mean()


METRIC_FNS = {
    "e2_flip": (_dev_e2_by_condition, _test_e2_by_condition, "readout"),
    "e3_flip": (_dev_e3_by_condition, _test_e3_by_condition, "steering"),
    "e4_input_zcos": (_dev_e4_input_by_condition, _test_e4_input_by_condition, "readout"),
    "e4_repr_zcos": (_dev_e4_repr_by_condition, _test_e4_repr_by_condition, "steering"),
}


def per_condition_table(registry, metric_key, stream=None):
    stream = stream or t2.PRIMARY_STREAM
    dev_fn, test_fn, layer_kind = METRIC_FNS[metric_key]
    rows = []
    for key, bcfg in [(k, v) for k, v in registry["backbones"].items() if k in t2.BACKBONES]:
        readout_layer, steering_layer = t2.exp_control_layers(key)
        layer = steering_layer if layer_kind == "steering" else readout_layer
        dev_series = dev_fn(key, layer, stream)
        test_series = test_fn(bcfg, stream)
        for cond in sorted(set(dev_series.index) & set(test_series.index)):
            rows.append({"backbone": key, "condition": cond,
                        "dev": float(dev_series[cond]), "test": float(test_series[cond])})
    return pd.DataFrame(rows)


def concordance_correlation_coefficient(x, y):
    x = np.asarray(x, dtype=np.float64)
    y = np.asarray(y, dtype=np.float64)
    mx, my = x.mean(), y.mean()
    vx, vy = x.var(ddof=0), y.var(ddof=0)
    sxy = np.mean((x - mx) * (y - my))
    denom = vx + vy + (mx - my) ** 2
    return float(2.0 * sxy / denom) if denom > 0 else np.nan


def pearson_summary(df):
    def _row(g):
        r, p = pearsonr(g["dev"], g["test"])
        rho, rho_p = spearmanr(g["dev"], g["test"])
        ccc = concordance_correlation_coefficient(g["dev"], g["test"])
        mae = float(np.mean(np.abs(g["dev"] - g["test"])))
        return {"pearson_r": r, "p": p, "spearman_rho": rho, "spearman_p": rho_p,
                "ccc": ccc, "mae": mae}

    out = []
    for key, g in df.groupby("backbone"):
        out.append({"backbone": key, "n_conditions": len(g), **_row(g)})
    out.append({"backbone": "POOLED", "n_conditions": len(df), **_row(df)})
    return pd.DataFrame(out)


def transfer_sentence(summ_row, digits=2, mae_digits=3):
    row = summ_row
    return (f"Development and held-out effects showed strong correspondence "
            f"across conditions ($r={row['pearson_r']:.{digits}f}$) and close "
            f"quantitative agreement (CCC$={row['ccc']:.{digits}f}$; "
            f"MAE$={row['mae']:.{mae_digits}f}$).")


def test_e1_permutation_p(bcfg, registry, n_perm=N_PERM_E1, seed=PERM_SEED):
    out_dir = read_output_dir(bcfg)
    baseline = pd.read_csv(out_dir / "test_baseline.csv")
    g = baseline[baseline["stream"] == t2.PRIMARY_STREAM]
    y_of = pd.read_csv(resolve(registry["shared"]["cohort_final_test_csv"]))
    tgt = registry["shared"]["target"]
    label_of = {row["participant_id"]: (tgt["positive_label_value"] if row[tgt["column"]] == tgt["positive_class"]
                                        else tgt["negative_label_value"])
               for _, row in y_of.iterrows()}
    y_true = np.array([label_of[p] for p in g["participant_id"]])
    y_pred = (g["ad_logit"].to_numpy() > 0).astype(int)
    obs_ba = balanced_accuracy_score(y_true, y_pred)

    rng = np.random.default_rng(seed)
    perm_ba = np.empty(n_perm)
    for b in range(n_perm):
        y_shuf = rng.permutation(y_true)
        perm_ba[b] = balanced_accuracy_score(y_shuf, y_pred)
    ge = int(np.sum(perm_ba >= obs_ba))
    p = (1.0 + ge) / (n_perm + 1.0)
    return {"n": len(y_true), "observed_ba": float(obs_ba), "n_perm": n_perm,
           "null_mean_ba": float(perm_ba.mean()), "null_sd_ba": float(perm_ba.std(ddof=1)),
           "p_empirical": float(p)}


def _pooled_flip_significance(key, bcfg, exp3b_cfg, readouts, source_df,
                              seed_tag, layer_for_seed):
    stream = t2.PRIMARY_STREAM
    d = source_df[source_df["stream"] == stream].reset_index(drop=True)
    coef_ad = readouts[stream]["coef_ad"]
    w_norm = float(np.linalg.norm(coef_ad))
    dim = coef_ad.shape[0]

    null_flip = np.zeros((len(d), 100), dtype=np.float64)
    for i, r in enumerate(d.itertuples(index=False)):
        parts = (seed_tag, key, stream, r.condition, int(layer_for_seed), "TEST", r.participant_id)
        R = random_directions(100, dim, TEST_E4_BASE_SEED, *parts)
        proj = R @ coef_ad
        dz_rand = getattr(r, "shift_norm_std") * proj
        pred_rand = (getattr(r, "baseline_ad_logit") + dz_rand) > 0
        pred_obs = getattr(r, "baseline_ad_logit") > 0
        null_flip[i, :] = (pred_rand != pred_obs).astype(np.float64)

    observed_flip_rate = float(d["prediction_flip"].mean())
    null_flip_rate_per_draw = null_flip.mean(axis=0)
    stats = flip_rate_null_stats(observed_flip_rate, null_flip_rate_per_draw)
    stats["n_rows"] = len(d)
    return stats


def test_flip_pooled_significance(key, bcfg, kind):
    exp3b_cfg = load_yaml(bcfg["exp3b_config"])
    readouts = {t2.PRIMARY_STREAM: load_readout(
        str(read_output_dir(bcfg) / "models" / f"ad_readout_{t2.PRIMARY_STREAM}.joblib"), exp3b_cfg, "4c")}
    readout_layer, steering_layer = t2.exp_control_layers(key)

    if kind == "e2":
        out_dir = read_output_dir(bcfg)
        path = out_dir / "test_exp3_alignment.csv"
        df = pd.read_csv(path)
        baseline = pd.read_csv(out_dir / "test_baseline.csv")
        blogit = {(r["stream"], r["participant_id"]): r["ad_logit"] for _, r in baseline.iterrows()}
        df["baseline_ad_logit"] = [blogit[(s, p)] for s, p in zip(df["stream"], df["participant_id"])]
        df["prediction_flip"] = (df["baseline_ad_logit"] > 0) != ((df["baseline_ad_logit"] + df["delta_z_ad"]) > 0)
        return _pooled_flip_significance(key, bcfg, exp3b_cfg, readouts, df,
                                         "E4_TEST_INPUT", readout_layer)
    elif kind == "e3":
        path = read_output_dir(bcfg) / "test_exp4_steering.csv"
        df = pd.read_csv(path)
        df = df[np.isclose(df["alpha"], t2.PRIMARY_ALPHA)].copy()
        df["baseline_ad_logit"] = df["ad_logit"] - df["delta_steer"]
        df["prediction_flip"] = (df["baseline_ad_logit"] > 0) != (df["ad_logit"] > 0)
        return _pooled_flip_significance(key, bcfg, exp3b_cfg, readouts, df,
                                         "E4_TEST_REPR", steering_layer)
    raise ValueError(kind)


def dev_flip_significance_summary(key, kind):
    readout_layer, steering_layer = t2.exp_control_layers(key)
    if kind == "e2":
        path = resolve_or_backup(f"results/random_direction_null/e2/{key}/e2_random_null_flip_stats.csv")
        if not path.exists():
            return None
        df = pd.read_csv(path)
        df = df[(df["stream"] == t2.PRIMARY_STREAM) & (df["layer"] == readout_layer)]
    else:
        path = resolve_or_backup(f"results/random_direction_null/e3/{key}/e3_random_null_flip_stats.csv")
        if not path.exists():
            return None
        df = pd.read_csv(path)
        df = df[(df["stream"] == t2.PRIMARY_STREAM) & (df["steering_layer"] == steering_layer)]
    if len(df) == 0:
        return None
    p_col = "p_empirical" if "p_empirical" in df.columns else "p_empirical_flip_rate"
    q_col = "q_BH" if "q_BH" in df.columns else [c for c in df.columns if c.startswith("q_BH")][0]
    return {"n_cells": len(df), "n_p_lt_05": int((df[p_col] < 0.05).sum()),
           "n_q_lt_05": int((df[q_col] < 0.05).sum())}


def _pooled_cosine_significance(obs_mean, null_mean_per_draw, n_rows):
    stats = cosine_null_stats(obs_mean, null_mean_per_draw)
    null = np.asarray(null_mean_per_draw, dtype=np.float64)
    finite = null[np.isfinite(null)]
    n = int(finite.size)
    le = int(np.sum(finite <= obs_mean))
    stats["p_lower"] = (1.0 + le) / (n + 1.0) if n else np.nan
    stats["n_rows"] = n_rows
    return stats


def dev_e4_pooled_significance(key, kind):
    readout_layer, steering_layer = t2.exp_control_layers(key)
    if kind == "input":
        stats = pd.read_csv(resolve_or_backup(f"results/random_direction_null/e2/{key}/e2_random_null_stats.csv"))
        s = stats[(stats["stream"] == t2.PRIMARY_STREAM) & (stats["layer"] == readout_layer)]
        draws = pd.read_parquet(resolve_or_backup(
            f"results/random_direction_null/e2/{key}/e2_random_null_per_draw_primary_layer.parquet"))
        d = draws[(draws["stream"] == t2.PRIMARY_STREAM) & (draws["layer"] == readout_layer)]
        null_col = "cosine_AD_random"
    elif kind == "repr":
        stats = pd.read_csv(resolve_or_backup(f"results/random_direction_null/e3/{key}/e3_random_null_stats.csv"))
        s = stats[(stats["stream"] == t2.PRIMARY_STREAM) & (stats["steering_layer"] == steering_layer)
                  & (np.isclose(stats["alpha"], t2.PRIMARY_ALPHA))]
        draws = pd.read_parquet(resolve_or_backup(
            f"results/random_direction_null/e3/{key}/e3_random_null_per_draw.parquet"))
        d = draws[(draws["stream"] == t2.PRIMARY_STREAM) & (draws["steering_layer"] == steering_layer)
                  & (np.isclose(draws["alpha"], t2.PRIMARY_ALPHA))]
        null_col = "cosine_AD"
    else:
        raise ValueError(kind)
    if len(s) == 0 or len(d) == 0:
        return None
    draw_col = "draw_id" if "draw_id" in d.columns else "direction_draw"
    null_mean_per_draw = d.groupby(draw_col)[null_col].mean().to_numpy()
    return _pooled_cosine_significance(float(s["A_observed"].mean()), null_mean_per_draw, len(s))


def test_e4_pooled_significance(key, bcfg, kind):
    exp3b_cfg = load_yaml(bcfg["exp3b_config"])
    readout = load_readout(
        str(read_output_dir(bcfg) / "models" / f"ad_readout_{t2.PRIMARY_STREAM}.joblib"), exp3b_cfg, "4b")
    coef_ad = readout["coef_ad"]
    w_norm = float(np.linalg.norm(coef_ad))
    readout_layer, steering_layer = t2.exp_control_layers(key)
    out_dir = read_output_dir(bcfg)

    if kind == "input":
        df = pd.read_csv(out_dir / "test_exp3_alignment.csv")
        df = df[df["stream"] == t2.PRIMARY_STREAM].reset_index(drop=True)
        parts = [("E4_TEST_INPUT", key, r.stream, r.condition, int(r.layer), "TEST", r.participant_id)
                for r in df.itertuples(index=False)]
    elif kind == "repr":
        df = pd.read_csv(out_dir / "test_exp4_steering.csv")
        df = df[(df["stream"] == t2.PRIMARY_STREAM) & (np.isclose(df["alpha"], t2.PRIMARY_ALPHA))].reset_index(drop=True)
        parts = [("E4_TEST_REPR", key, r.stream, r.condition, int(r.layer_k), "TEST", r.participant_id)
                for r in df.itertuples(index=False)]
    else:
        raise ValueError(kind)
    if len(df) == 0:
        return None

    null = null_cosines_for_group(coef_ad, w_norm, parts, coef_ad.shape[0])
    null_mean_per_draw = null.mean(axis=0)
    return _pooled_cosine_significance(float(df["cosine_ad_std"].mean()), null_mean_per_draw, len(df))


def test_e3_repr_true_replay_pooled_significance(key, bcfg):
    out_dir = read_output_dir(bcfg)
    path = out_dir / "test_e3_random_null_per_draw.parquet"
    if not path.exists():
        from test_run_common import BACKUP_ROOT
        alt = BACKUP_ROOT / "test_run" / out_dir.name / "test_e3_random_null_per_draw.parquet"
        path = alt if alt.exists() else None
    if path is None:
        return None

    draws = pd.read_parquet(path)
    draws = draws[(draws["stream"] == t2.PRIMARY_STREAM) & (np.isclose(draws["alpha"], t2.PRIMARY_ALPHA))]
    if len(draws) == 0:
        return None

    obs = pd.read_csv(out_dir / "test_exp4_steering.csv")
    obs = obs[(obs["stream"] == t2.PRIMARY_STREAM) & (np.isclose(obs["alpha"], t2.PRIMARY_ALPHA))].copy()
    obs["baseline_ad_logit"] = obs["ad_logit"] - obs["delta_steer"]
    obs["prediction_flip"] = (obs["baseline_ad_logit"] > 0) != (obs["ad_logit"] > 0)

    null_mean_A_per_draw = draws.groupby("direction_draw")["cosine_AD_random"].mean().to_numpy()
    alignment = _pooled_cosine_significance(float(obs["cosine_ad_std"].mean()), null_mean_A_per_draw, len(obs))

    d = draws.copy()
    d["pred_rand"] = (d["baseline_ad_logit"] + d["delta_logit_random"]) > 0
    d["pred_obs"] = d["baseline_ad_logit"] > 0
    d["flip_rand"] = d["pred_rand"] != d["pred_obs"]
    null_flip_rate_per_draw = d.groupby("direction_draw")["flip_rand"].mean().to_numpy()
    flip = flip_rate_null_stats(float(obs["prediction_flip"].mean()), null_flip_rate_per_draw)
    flip["n_rows"] = len(obs)

    return {"alignment": alignment, "flip": flip, "n_draw_rows": len(draws)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)

    for metric in METRIC_FNS:
        df = per_condition_table(registry, metric)
        summ = pearson_summary(df)
        print(f"\n=== {metric}: Dev-vs-Test Pearson across conditions ===")
        print(summ.to_string(index=False))

    for key, bcfg in [(k, v) for k, v in registry["backbones"].items() if k in t2.BACKBONES]:
        print(f"\n=== {key}: Test-side significance ===")
        e1 = test_e1_permutation_p(bcfg, registry)
        print(f"  E1 permutation p={e1['p_empirical']:.4f} (obs BA={e1['observed_ba']:.4f}, "
              f"null mean={e1['null_mean_ba']:.4f} +/- {e1['null_sd_ba']:.4f})")
        e2 = test_flip_pooled_significance(key, bcfg, "e2")
        print(f"  E2 pooled flip-rate: obs={e2['flip_rate_observed']:.4f} "
              f"z={e2['z']:.2f} p={e2['p_empirical']:.4f}")
        e3 = test_flip_pooled_significance(key, bcfg, "e3")
        print(f"  E3 pooled flip-rate: obs={e3['flip_rate_observed']:.4f} "
              f"z={e3['z']:.2f} p={e3['p_empirical']:.4f}")
        dev2 = dev_flip_significance_summary(key, "e2")
        dev3 = dev_flip_significance_summary(key, "e3")
        print(f"  Dev E2 significant cells: {dev2}")
        print(f"  Dev E3 significant cells: {dev3}")

        for kind in ("input", "repr"):
            dev4 = dev_e4_pooled_significance(key, kind)
            test4 = test_e4_pooled_significance(key, bcfg, kind)
            print(f"  Dev  E4 {kind} pooled: A={dev4['A_observed']:.4f} z={dev4['z_A']:.2f} "
                  f"p_upper={dev4['p_empirical_A']:.4f} p_lower={dev4['p_lower']:.4f}")
            print(f"  Test E4 {kind} pooled: A={test4['A_observed']:.4f} z={test4['z_A']:.2f} "
                  f"p_upper={test4['p_empirical_A']:.4f} p_lower={test4['p_lower']:.4f}")


if __name__ == "__main__":
    main()
