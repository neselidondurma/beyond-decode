#!/usr/bin/env python3
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def fail(stage, msg):
    print(f"\n[{stage}] FAILED: {msg}\n", file=sys.stderr)
    sys.exit(1)


def _atomic(path, write_fn):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp{os.getpid()}{path.suffix}")
    try:
        write_fn(tmp)
        os.replace(tmp, path)
    finally:
        if tmp.exists():
            tmp.unlink()
    return path


def write_csv(df, path):
    return _atomic(path, lambda p: df.to_csv(p, index=False))


def write_parquet(df, path):
    return _atomic(path, lambda p: df.to_parquet(p, index=False,
                                                 compression="zstd"))


def write_npz(path, **arrays):
    return _atomic(path, lambda p: np.savez_compressed(p, **arrays))


def write_json(obj, path):
    return _atomic(path, lambda p: Path(p).write_text(json.dumps(obj, indent=2,
                                                                 default=str)))


def _mu_sd(x):
    x = np.asarray(x, dtype=np.float64)
    finite = x[np.isfinite(x)]
    if finite.size == 0:
        return np.nan, np.nan
    return float(finite.mean()), float(finite.std(ddof=1)) if finite.size > 1 else np.nan


def delta_z_null_stats(obs, null):
    null = np.asarray(null, dtype=np.float64)
    a_obs = abs(float(obs))
    a_null = np.abs(null)
    n = int(np.isfinite(null).sum())
    ge = int(np.sum(a_null[np.isfinite(a_null)] >= a_obs))
    mu_s, sd_s = _mu_sd(null)
    mu_a, sd_a = _mu_sd(a_null)
    return {
        "n_draws": n,
        "delta_z_observed_signed": float(obs),
        "delta_z_observed_abs": a_obs,
        "null_mean_delta_z_signed": mu_s,
        "null_sd_delta_z_signed": sd_s,
        "null_mean_delta_z_abs": mu_a,
        "null_sd_delta_z_abs": sd_a,
        "null_median_delta_z_abs": float(np.nanmedian(a_null)) if n else np.nan,
        "n_null_ge_observed_abs": ge,
        "p_empirical_delta_z": (1.0 + ge) / (n + 1.0) if n else np.nan,
        "percentile_delta_z": (100.0 * float(np.mean(a_null[np.isfinite(a_null)] < a_obs))
                               if n else np.nan),
        "z_delta_z": (a_obs - mu_a) / sd_a if (sd_a and np.isfinite(sd_a) and sd_a > 0)
                     else np.nan,
    }


def cosine_null_stats(obs, null):
    null = np.asarray(null, dtype=np.float64)
    a_obs = float(obs)
    finite = null[np.isfinite(null)]
    n = int(finite.size)
    ge = int(np.sum(finite >= a_obs))
    mu, sd = _mu_sd(null)
    return {
        "n_draws": n,
        "A_observed": a_obs,
        "null_mean_A": mu,
        "null_sd_A": sd,
        "null_median_A": float(np.median(finite)) if n else np.nan,
        "null_mean_abs_A": float(np.mean(np.abs(finite))) if n else np.nan,
        "n_null_ge_observed_A": ge,
        "p_empirical_A": (1.0 + ge) / (n + 1.0) if n else np.nan,
        "percentile_A": 100.0 * float(np.mean(finite < a_obs)) if n else np.nan,
        "z_A": (a_obs - mu) / sd if (sd and np.isfinite(sd) and sd > 0) else np.nan,
    }


def cosine_null_stats_matrix(obs, null):
    obs = np.asarray(obs, dtype=np.float64)
    null = np.asarray(null, dtype=np.float64)
    finite = np.isfinite(null)
    n = finite.sum(axis=1)
    ge = (finite & (null >= obs[:, None])).sum(axis=1)
    lt = (finite & (null < obs[:, None])).sum(axis=1)
    with np.errstate(invalid="ignore", divide="ignore"):
        mu = np.nanmean(np.where(finite, null, np.nan), axis=1)
        sd = np.nanstd(np.where(finite, null, np.nan), axis=1, ddof=1)
        med = np.nanmedian(np.where(finite, null, np.nan), axis=1)
        mabs = np.nanmean(np.where(finite, np.abs(null), np.nan), axis=1)
        z = np.where(sd > 0, (obs - mu) / sd, np.nan)
        pct = np.where(n > 0, 100.0 * lt / np.maximum(n, 1), np.nan)
    return pd.DataFrame({
        "n_draws": n.astype(int),
        "A_observed": obs,
        "null_mean_A": mu,
        "null_sd_A": sd,
        "null_median_A": med,
        "null_mean_abs_A": mabs,
        "n_null_ge_observed_A": ge.astype(int),
        "p_empirical_A": (1.0 + ge) / (n + 1.0),
        "percentile_A": pct,
        "z_A": z,
    })


def flip_rate_null_stats(observed_flip_rate, null_flip_rate_per_draw):
    null = np.asarray(null_flip_rate_per_draw, dtype=np.float64)
    obs = float(observed_flip_rate)
    finite = null[np.isfinite(null)]
    n = int(finite.size)
    ge = int(np.sum(finite >= obs))
    mu, sd = _mu_sd(null)
    return {
        "n_draws": n,
        "flip_rate_observed": obs,
        "null_mean_flip_rate": mu,
        "null_sd_flip_rate": sd,
        "null_median_flip_rate": float(np.median(finite)) if n else np.nan,
        "n_null_ge_observed": ge,
        "p_empirical": (1.0 + ge) / (n + 1.0) if n else np.nan,
        "percentile": 100.0 * float(np.mean(finite < obs)) if n else np.nan,
        "z": (obs - mu) / sd if (sd and np.isfinite(sd) and sd > 0) else np.nan,
    }


def identity_errors(delta_z, w_norm, d_norm_std, cosine, dot_w_dhat):
    delta_z = np.asarray(delta_z, dtype=np.float64)
    dot_w_dhat = np.asarray(dot_w_dhat, dtype=np.float64)
    decomp = float(w_norm) * np.asarray(d_norm_std, dtype=np.float64) \
        * np.asarray(cosine, dtype=np.float64)
    return np.abs(delta_z - dot_w_dhat), np.abs(delta_z - decomp)


def bh_qvalues(p):
    p = np.asarray(p, dtype=np.float64)
    q = np.full(p.shape, np.nan)
    ok = np.isfinite(p)
    m = int(ok.sum())
    if m == 0:
        return q
    idx = np.where(ok)[0]
    order = idx[np.argsort(p[idx], kind="mergesort")]
    ranked = p[order] * m / np.arange(1, m + 1)
    q[order] = np.minimum.accumulate(ranked[::-1])[::-1].clip(max=1.0)
    return q


def add_bh(df, p_col, q_col, family_keys, family_col="fdr_family"):
    df = df.copy()
    df[family_col] = df[family_keys].astype(str).agg(" | ".join, axis=1)
    df[family_col + "_definition"] = " | ".join(family_keys)
    df[q_col] = np.nan
    for _, g in df.groupby(family_col, sort=False):
        df.loc[g.index, q_col] = bh_qvalues(g[p_col].to_numpy())
    return df
