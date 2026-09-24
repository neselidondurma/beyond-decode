#!/usr/bin/env python3
import argparse
import hashlib
import json
import platform
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import scipy.stats
import sklearn.metrics
import yaml

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 7d FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def build_sign_flips(subjects, n_permutations, seed):
    material = f"{seed}|{','.join(subjects)}".encode()
    subject_digest = hashlib.sha256(",".join(subjects).encode()).hexdigest()
    derived = int.from_bytes(hashlib.sha256(material).digest()[:8], "big")
    rng = np.random.default_rng(derived)
    S = rng.integers(0, 2, size=(n_permutations, len(subjects)), dtype=np.int8)
    S = (S * 2 - 1).astype(np.float64)
    digest = hashlib.sha256(S.astype(np.int8).tobytes()).hexdigest()
    return S, digest, subject_digest


def paired_stats(d, ddof):
    n = len(d)
    mean = float(np.mean(d))
    sd = float(np.std(d, ddof=ddof))
    se = sd / np.sqrt(n) if sd > 0 else 0.0
    t = mean / se if se > 0 else 0.0
    return n, mean, sd, se, float(t)


def null_abs_t(S, D, ddof):
    n, n_layers = D.shape
    means = (S @ D) / n
    ss = np.sum(D ** 2, axis=0)
    var = (ss[None, :] - n * means ** 2) / (n - ddof)
    var = np.clip(var, 0.0, None)
    se = np.sqrt(var / n)
    with np.errstate(divide="ignore", invalid="ignore"):
        t = np.where(se > 0, means / se, 0.0)
    return np.abs(t)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step7_exp2.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out, stats_cfg = cfg["outputs"], cfg["statistics"]
    part, tgt, layers_cfg = cfg["partition"], cfg["target"], cfg["layers"]
    eff_cfg = stats_cfg["effect"]
    perm_cfg = stats_cfg["permutation"]
    corr_cfg = stats_cfg["correction"]
    sec_cfg = stats_cfg["secondary"]
    sub_cfg = stats_cfg["subgroups"]
    streams = cfg["streams"]
    exp_ctrl = exp_control.load_exp_control(resolve(cfg["input"]["exp_control_config"]))
    layers = exp_control.exp2_layers(exp_ctrl)
    roles = layers_cfg["analysis_role"]
    primary_layer = exp_ctrl["layers"]["readout_layer"]
    conditions = exp_control.active_intervention_ids(exp_ctrl)
    ddof = eff_cfg["std_ddof"]
    B = perm_cfg["n_permutations"]
    started = time.time()

    src = resolve(out["subject_effects_csv"])
    if not src.exists():
        fail(f"{out['subject_effects_csv']} not found -- run 03_aggregate_effects.sh first")
    eff = pd.read_csv(src)
    if (eff["partition"] != part["use"]).any():
        fail(f"a non-{part['use']} row reached {out['subject_effects_csv']}")

    if perm_cfg["statistic"] != "abs_t":
        fail(f"statistics.permutation.statistic is '{perm_cfg['statistic']}'; this "
             f"module implements 'abs_t' (see the module docstring for why)")
    if perm_cfg["tail"] != "two_sided":
        fail(f"statistics.permutation.tail is '{perm_cfg['tail']}'; H0 is "
             f"E[delta z] = 0, which is two sided")

    subjects = sorted(eff["subject_id"].unique())
    S, flip_digest, subject_digest = build_sign_flips(subjects, B,
                                                      perm_cfg["sign_flip_seed"])
    print(f"sign flips: {B} draws x {len(subjects)} subjects, "
          f"seed {perm_cfg['sign_flip_seed']}, sha256 {flip_digest[:16]}...")
    print(f"            reused across {perm_cfg['shared_across']}; the identity flip "
          f"is the '+1' of (1 + count) / (B + 1), not a row of the matrix")

    pos, neg = tgt["positive_class"], tgt["negative_class"]
    subgroup_cols = tgt["subgroup_column_names"]
    p_floor = 1.0 / (B + 1)
    perm_enabled = bool(perm_cfg.get("enabled", True)) and bool(stats_cfg.get("controls_on", True))
    if not perm_enabled:
        print(f"statistics.permutation.enabled={perm_cfg.get('enabled', True)}, "
              f"statistics.controls_on={stats_cfg.get('controls_on', True)} -- writing "
              f"mean/CI only; p_perm, p_perm_maxT and the null columns are NaN")

    rows, max_null_rows = [], []
    for stream in streams:
        for condition in conditions:
            spec = exp_ctrl["active_conditions"][condition]
            sub = eff[(eff["stream"] == stream) & (eff["condition"] == condition)]
            if len(sub) == 0:
                fail(f"no rows for {stream}/{condition} in {out['subject_effects_csv']}")

            wide = sub.pivot(index="subject_id", columns="layer", values="delta_z")
            wide = wide.reindex(index=subjects, columns=layers)
            if wide.isna().any().any():
                fail(f"{stream}/{condition}: missing delta_z for "
                     f"{int(wide.isna().sum().sum())} (subject, layer) cell(s)")
            D = wide.to_numpy(dtype=np.float64)

            if perm_enabled:
                null = null_abs_t(S, D, ddof)
                t_max = null.max(axis=1)
                for b in range(B):
                    max_null_rows.append({"stream": stream, "condition": condition,
                                          "permutation": b, "max_abs_t": float(t_max[b])})

            per_subject = sub.drop_duplicates("subject_id").set_index("subject_id")
            if sub.groupby("subject_id")["diagnosis"].nunique().max() > 1:
                fail(f"{stream}/{condition}: a subject carries two diagnoses")
            groups = per_subject.reindex(subjects)["diagnosis"].to_numpy()

            for j, layer in enumerate(layers):
                layer_id = layers_cfg["id_pattern"].format(index=layer)
                d = D[:, j]
                n, mean, sd, se, t = paired_stats(d, ddof)
                abs_t = abs(t)

                crit = scipy.stats.t.ppf(0.5 + eff_cfg["ci"]["level"] / 2.0, n - 1)
                ci_low, ci_high = mean - crit * se, mean + crit * se

                if perm_enabled:
                    n_ge = int(np.sum(null[:, j] >= abs_t))
                    n_ge_max = int(np.sum(t_max >= abs_t))
                    p_perm = (1 + n_ge) / (B + 1)
                    p_maxt = (1 + n_ge_max) / (B + 1)
                    p_bonf = min(1.0, p_perm * len(layers))
                    null_mean_abs_t = float(np.mean(null[:, j]))
                    null_sd_abs_t = float(np.std(null[:, j], ddof=ddof))
                    null_q95_abs_t = float(np.quantile(null[:, j], 1 - corr_cfg["alpha"]))
                    maxnull_q95_abs_t = float(np.quantile(t_max, 1 - corr_cfg["alpha"]))
                    significant_uncorrected = bool(p_perm <= corr_cfg["alpha"])
                    significant_maxT = bool(p_maxt <= corr_cfg["alpha"])
                else:
                    n_ge = n_ge_max = None
                    p_perm = p_maxt = p_bonf = float("nan")
                    null_mean_abs_t = null_sd_abs_t = float("nan")
                    null_q95_abs_t = maxnull_q95_abs_t = float("nan")
                    significant_uncorrected = significant_maxT = None

                by_group = {}
                for g in sub_cfg["groups"]:
                    dg = d[groups == g]
                    by_group[g] = (len(dg), float(np.mean(dg)) if len(dg) else np.nan,
                                   float(np.std(dg, ddof=ddof)) if len(dg) > 1 else np.nan)

                layer_rows = sub[sub["layer"] == layer].set_index("subject_id") \
                    .reindex(subjects)
                y = layer_rows["y_true"].to_numpy()
                ba_clean = sklearn.metrics.balanced_accuracy_score(
                    y, layer_rows["pred_clean"].to_numpy()) if sec_cfg["balanced_accuracy"] else np.nan
                ba_degr = sklearn.metrics.balanced_accuracy_score(
                    y, layer_rows["pred_degraded"].to_numpy()) if sec_cfg["balanced_accuracy"] else np.nan
                auc_clean = sklearn.metrics.roc_auc_score(
                    y, layer_rows["z_clean"].to_numpy()) if sec_cfg["auc"] else np.nan
                auc_degr = sklearn.metrics.roc_auc_score(
                    y, layer_rows["z_degraded"].to_numpy()) if sec_cfg["auc"] else np.nan
                n_flips = int(layer_rows["prediction_flip"].sum())

                rows.append({
                    "stream": stream, "layer": layer,
                    "concept": spec["concept"], "severity": spec["strength"],
                    "n": n, "mean_delta_z": mean,
                    "ci95_low": ci_low, "ci95_high": ci_high,
                    "p_perm": p_perm,
                    subgroup_cols[pos]: by_group[pos][1],
                    subgroup_cols[neg]: by_group[neg][1],
                    "delta_balanced_accuracy": ba_degr - ba_clean,
                    "delta_auc": auc_degr - auc_clean,
                    "flip_rate": n_flips / n,
                    "p_perm_maxT": p_maxt,
                    "condition": condition, "layer_id": layer_id,
                    "analysis_role": roles["primary"] if layer == primary_layer
                        else roles["exploratory"],
                    "sd_delta_z": sd, "se_delta_z": se,
                    "t_statistic": t, "abs_t_observed": abs_t,
                    "n_AD": by_group[pos][0], "n_HC": by_group[neg][0],
                    "sd_delta_z_AD": by_group[pos][2], "sd_delta_z_HC": by_group[neg][2],
                    "balanced_accuracy_clean": ba_clean,
                    "balanced_accuracy_degraded": ba_degr,
                    "auc_clean": auc_clean, "auc_degraded": auc_degr,
                    "n_flips": n_flips, "n_permutations": B,
                    "n_ge_observed": n_ge, "n_ge_observed_maxnull": n_ge_max,
                    "p_bonferroni": p_bonf,
                    "null_mean_abs_t": null_mean_abs_t,
                    "null_sd_abs_t": null_sd_abs_t,
                    "null_q95_abs_t": null_q95_abs_t,
                    "maxnull_q95_abs_t": maxnull_q95_abs_t,
                    "significant_uncorrected": significant_uncorrected,
                    "significant_maxT": significant_maxT,
                    "family": f"{stream}|{condition}",
                })

    summary = pd.DataFrame(rows)[out["summary_columns"]]
    summary = summary.sort_values(["stream", "condition", "layer"]).reset_index(drop=True)
    summary.to_csv(resolve(out["summary_csv"]), index=False)

    if perm_enabled:
        bad = summary[summary["p_perm_maxT"] < summary["p_perm"] - 1e-12]
        if len(bad):
            fail(f"{len(bad)} configuration(s) have p_perm_maxT < p_perm -- the "
                 f"max-statistic was not taken over the {corr_cfg['over']} family")
        if float(summary["p_perm"].min()) < p_floor - 1e-12:
            fail(f"a p-value below the exact floor {p_floor:.6g} = 1 / (B + 1)")

    max_null = pd.DataFrame(max_null_rows)
    max_null.to_csv(resolve(out["max_null_csv"]), index=False)

    meta = {
        "step": "step7d_permutation_test",
        "enabled": perm_enabled,
        "n_permutations": B,
        "sign_flip_seed": perm_cfg["sign_flip_seed"],
        "sign_flip_sha256": flip_digest,
        "subject_order_sha256": subject_digest,
        "n_subjects": len(subjects),
        "shared_across": perm_cfg["shared_across"],
        "statistic": perm_cfg["statistic"], "tail": perm_cfg["tail"],
        "p_value_formula": perm_cfg["p_value_formula"],
        "p_floor": p_floor,
        "correction": corr_cfg["method"], "family": corr_cfg["family"],
        "corrected_over": corr_cfg["over"], "alpha": corr_cfg["alpha"],
        "primary_layer": primary_layer,
        "primary_layer_pvalue_column": corr_cfg["primary_layer_pvalue"],
        "ci_method": eff_cfg["ci"]["method"], "ci_level": eff_cfg["ci"]["level"],
        "null_from": "sign flips of the observed paired deltas",
        "null_from_new_noise": False,
        "partition": part["use"], "final_test_used": part["final_test_used"],
        "elapsed_sec": round(time.time() - started, 1),
        "host": platform.node(), "python": platform.python_version(),
        "numpy": np.__version__, "scipy": scipy.__version__,
        "sklearn": sklearn.__version__, "pandas": pd.__version__,
        "git_commit": git_commit(),
    }
    resolve(out["permutation_metadata_json"]).write_text(json.dumps(meta, indent=2))

    prim = summary[summary["layer"] == primary_layer]
    print()
    print(f"PRIMARY LAYER {primary_layer} (prespecified; every other layer is "
          f"{roles['exploratory']})")
    print(f"  {'stream':<6} {'condition':<17} {'mean dz':>9} {'95% CI':>20} "
          f"{'p_perm':>9} {'p_maxT':>9}")
    for r in prim.itertuples():
        print(f"  {r.stream:<6} {r.condition:<17} {r.mean_delta_z:>9.4f} "
              f"[{r.ci95_low:>8.4f},{r.ci95_high:>8.4f}] {r.p_perm:>9.5f} "
              f"{r.p_perm_maxT:>9.5f}")
    print()
    print(f"  summary  = {out['summary_csv']} ({len(summary)} rows)")
    print(f"  max null = {out['max_null_csv']} ({len(max_null)} rows)")
    print(f"  metadata = {out['permutation_metadata_json']}")
    print(f"  p floor  = {p_floor:.6g} = 1 / ({B} + 1)")
    print("\nSTATUS: PASS")


if __name__ == "__main__":
    main()
