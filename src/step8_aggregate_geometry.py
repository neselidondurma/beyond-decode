#!/usr/bin/env python3
import argparse
import json
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step8_geometry import (cluster_bootstrap_ci, fail, git_commit, load_config,  # noqa: E402
                            resolve, resolve_layers, write_json)

STAGE = "c"

STATS = [
    ("signed_cosine_standardized", "signed_cosine_standardized"),
    ("signed_projection_standardized", "signed_projection_standardized"),
    ("signed_cosine", "signed_cosine"),
    ("signed_projection", "signed_projection"),
    ("delta_z", "delta_z_direct"),
    ("delta_p_ad", "delta_p_ad"),
    ("d_norm", "d_norm"),
]


def describe(df, cfg, seed_offset=0, bootstrap=True):
    unit_col = cfg["uncertainty"]["bootstrap"]["cluster_unit"]
    ddof = int(cfg["uncertainty"]["fold_summary"]["std_ddof"])
    row = {"n": int(len(df)),
           "n_subjects": int(df[unit_col].nunique())}
    for i, (name, col) in enumerate(STATS):
        v = df[col].to_numpy(dtype=np.float64)
        finite = v[np.isfinite(v)]
        row[f"mean_{name}"] = float(np.mean(finite)) if finite.size else np.nan
        row[f"median_{name}"] = float(np.median(finite)) if finite.size else np.nan
        row[f"sd_{name}"] = (float(np.std(finite, ddof=ddof))
                             if finite.size > ddof else np.nan)
        row[f"n_{name}"] = int(finite.size)
        if bootstrap:
            _, lo, hi, _ = cluster_bootstrap_ci(v, df[unit_col].to_numpy(), cfg,
                                                seed_offset=seed_offset * 100 + i)
            row[f"ci95_low_{name}"] = lo
            row[f"ci95_high_{name}"] = hi
    thr = float(cfg["geometry"]["sign_split"]["threshold"])
    col = cfg["geometry"]["sign_split"]["on_column"]
    p = df[col].to_numpy(dtype=np.float64)
    finite = np.isfinite(p)
    row["n_toward_ad"] = int(np.sum(p[finite] > thr))
    row["n_away_from_ad"] = int(np.sum(p[finite] < thr))
    row["n_sign_split_denominator"] = int(finite.sum())
    row["prop_toward_ad"] = (row["n_toward_ad"] / finite.sum()) if finite.sum() else np.nan
    row["flip_rate"] = float(df["prediction_flip"].mean()) if len(df) else np.nan
    row["n_near_zero_displacement"] = int(df["near_zero_displacement"].sum())
    row["n_cosine_undefined"] = int((~df["cosine_defined"].astype(bool)).sum())
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step8_exp3a.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out = cfg["input"], cfg["outputs"]
    part = cfg["partition"]
    streams = cfg["streams"]
    layers = resolve_layers(cfg)
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    primary_layer = exp_ctrl["layers"]["readout_layer"]
    conditions = exp_control.active_intervention_ids(exp_ctrl)

    shard_dir = resolve(out["shard_dir"])
    metas = sorted(shard_dir.glob(Path(out["shard_metadata_pattern"]).name
                                  .replace("{shard}", "*")))
    if not metas:
        fail(STAGE, f"no shard metadata under {out['shard_dir']} -- run "
                    f"02_compute_geometry.sh first")
    meta_objs = [json.loads(p.read_text()) for p in metas]
    sizes = {m["num_shards"] for m in meta_objs}
    if len(sizes) != 1:
        fail(STAGE, f"shards came from arrays of different sizes {sorted(sizes)} -- delete "
                    f"{out['shard_dir']} and re-run 8b")
    n_shards = sizes.pop()
    if len(meta_objs) != n_shards:
        fail(STAGE, f"{len(meta_objs)} of {n_shards} shard(s) finished; a partial array cannot "
                    f"be aggregated")

    frames = []
    for m in meta_objs:
        p = resolve(out["shard_geometry_pattern"].format(shard=m["shard"]))
        if not p.exists():
            fail(STAGE, f"{p} is missing although its metadata exists")
        frames.append(pd.read_csv(p))
    subj = pd.concat(frames, ignore_index=True)

    want_units = {(s, l, c) for s in streams for l in layers for c in conditions}
    got_units = set(zip(subj["stream"], subj["layer"], subj["condition"]))
    if got_units != want_units:
        fail(STAGE, f"unit coverage mismatch: missing {sorted(want_units - got_units)}, "
                    f"unexpected {sorted(got_units - want_units)}")

    folds_fixed = pd.read_csv(resolve(inp["folds_csv"]))
    dev = folds_fixed[folds_fixed["partition"] == part["use"]]
    fold_by_pid = dict(zip(dev["participant_id"], dev["outer_fold"]))
    counts = subj.groupby(["stream", "layer", "condition"])["participant_id"].agg(
        ["count", "nunique"])
    if not ((counts["count"] == len(dev)).all() and (counts["nunique"] == len(dev)).all()):
        fail(STAGE, f"a unit does not contain each of the {len(dev)} DEV subjects exactly "
                    f"once: counts range {int(counts['count'].min())}.."
                    f"{int(counts['count'].max())}")
    wrong_fold = subj[subj["outer_fold"] != subj["participant_id"].map(fold_by_pid)]
    if len(wrong_fold):
        fail(STAGE, f"{len(wrong_fold)} row(s) scored by a fold that is not the subject's "
                    f"OUTER_TEST fold -- that would be an out-of-fold violation")

    subj = subj.sort_values(["stream", "layer", "condition", "participant_id"])
    subj_path = resolve(out["subject_csv"])
    subj.to_csv(subj_path, index=False)

    fold_rows = []
    for (stream, layer, cond, k), g in subj.groupby(
            ["stream", "layer", "condition", "outer_fold"], sort=True):
        row = {"stream": stream, "layer": int(layer), "layer_id": g["layer_id"].iloc[0],
               "analysis_role": g["analysis_role"].iloc[0], "condition": cond,
               "outer_fold": int(k),
               "model_path": g["model_path"].iloc[0]}
        row.update(describe(g, cfg, bootstrap=False))
        fold_rows.append(row)
    folds_df = pd.DataFrame(fold_rows)
    folds_df.to_csv(resolve(out["fold_summary_csv"]), index=False)

    ddof = int(cfg["uncertainty"]["fold_summary"]["std_ddof"])
    sum_rows = []
    for i, ((stream, layer, cond), g) in enumerate(
            subj.groupby(["stream", "layer", "condition"], sort=True)):
        row = {"stream": stream, "layer": int(layer), "layer_id": g["layer_id"].iloc[0],
               "analysis_role": g["analysis_role"].iloc[0], "condition": cond,
               "reference_condition": g["reference_condition"].iloc[0],
               "intervention_orientation": g["intervention_orientation"].iloc[0],
               "coordinate_system": g["coordinate_system"].iloc[0],
               "ad_orientation_sign": float(g["ad_orientation_sign"].iloc[0]),
               "n_outer_folds": int(g["outer_fold"].nunique())}
        row.update(describe(g, cfg, seed_offset=i, bootstrap=True))
        f = folds_df[(folds_df["stream"] == stream) & (folds_df["layer"] == layer)
                     & (folds_df["condition"] == cond)]
        for name, _ in STATS:
            row[f"fold_mean_of_mean_{name}"] = float(f[f"mean_{name}"].mean())
            row[f"fold_sd_of_mean_{name}"] = (float(f[f"mean_{name}"].std(ddof=ddof))
                                             if len(f) > ddof else np.nan)
        row["max_identity_abs_error"] = float(g["identity_abs_error"].max())
        row["n_identity_violations"] = int((~g["identity_ok"].astype(bool)).sum())
        sum_rows.append(row)
    summary = pd.DataFrame(sum_rows)
    summary.to_csv(resolve(out["summary_csv"]), index=False)

    if cfg["uncertainty"]["by_diagnosis"]["enabled"]:
        rows = []
        for i, ((stream, layer, cond, dx), g) in enumerate(
                subj.groupby(["stream", "layer", "condition", "diagnosis"], sort=True)):
            row = {"stream": stream, "layer": int(layer), "condition": cond,
                   "diagnosis": dx, "diagnosis_display": g["diagnosis_display"].iloc[0],
                   "analysis_role": g["analysis_role"].iloc[0],
                   "role": cfg["uncertainty"]["by_diagnosis"]["role"]}
            row.update(describe(g, cfg, seed_offset=1000 + i, bootstrap=True))
            rows.append(row)
        pd.DataFrame(rows).to_csv(resolve(out["by_diagnosis_csv"]), index=False)

    ident = cfg["geometry"]["identity_check"]
    id_rows = []
    for (stream, layer, cond), g in subj.groupby(["stream", "layer", "condition"], sort=True):
        denom = np.abs(g["delta_z_direct"].to_numpy())
        rel = np.where(denom > 0, g["identity_abs_error"].to_numpy() / np.maximum(denom, 1e-300),
                       np.nan)
        id_rows.append({
            "stream": stream, "layer": int(layer), "condition": cond,
            "n": int(len(g)),
            "lhs": "w_eff . d   (w_eff = coef_ / scaler.scale_)",
            "rhs": "pipeline.decision_function(h_do(C)) - pipeline.decision_function(h_ORIGINAL)",
            "coordinate_system": g["coordinate_system"].iloc[0],
            "max_abs_error": float(g["identity_abs_error"].max()),
            "mean_abs_error": float(g["identity_abs_error"].mean()),
            "max_rel_error": float(np.nanmax(rel)) if np.isfinite(rel).any() else np.nan,
            "atol": float(ident["atol"]), "rtol": float(ident["rtol"]),
            "n_violations": int((~g["identity_ok"].astype(bool)).sum()),
            "interpretation": "LINEAR IDENTITY -- implementation check only, NOT evidence",
        })
    pd.DataFrame(id_rows).to_csv(resolve(out["identity_check_csv"]), index=False)

    write_json(out["run_metadata_json"], {
        "stage": "step8c_aggregate_geometry",
        "n_shards": n_shards, "n_units": len(want_units),
        "n_subject_rows": len(subj), "n_dev": len(dev),
        "streams": streams, "layers": layers,
        "primary_layer": primary_layer,
        "conditions": conditions,
        "reference_condition": exp_ctrl["reference_condition"],
        "intervention_orientation": cfg["interventions"]["orientation"],
        "coordinate_system": cfg["readout"]["coordinate_system"],
        "w_eff_formula": cfg["readout"]["w_eff_formula"],
        "identity_violations_total": int((~subj["identity_ok"].astype(bool)).sum()),
        "identity_is_not_evidence": cfg["geometry"]["identity_check"]["identity_is_not_evidence"],
        "bootstrap": cfg["uncertainty"]["bootstrap"],
        "models_refitted": 0, "final_test_used": False, "device": "cpu",
        "host": platform.node(), "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "git_commit": git_commit(),
    })

    print()
    print(f"subjects   = {out['subject_csv']} ({len(subj)} rows, "
          f"{subj['participant_id'].nunique()} participants)")
    print(f"folds      = {out['fold_summary_csv']} ({len(folds_df)} rows)")
    print(f"summary    = {out['summary_csv']} ({len(summary)} rows)")
    print(f"identity   = {out['identity_check_csv']} "
          f"({int((~subj['identity_ok'].astype(bool)).sum())} violation(s))")
    print()
    for row in summary.to_dict("records"):
        print(f"  {row['stream']:<5} {row['layer_id']} {row['condition']:<16} "
              f"cos(std) {row['mean_signed_cosine_standardized']:+.4f} "
              f"[{row['ci95_low_signed_cosine_standardized']:+.4f}, "
              f"{row['ci95_high_signed_cosine_standardized']:+.4f}]  "
              f"proj(std) {row['mean_signed_projection_standardized']:+.4f}  "
              f"dz {row['mean_delta_z']:+.4f}  "
              f"toward AD {row['n_toward_ad']}/{row['n_sign_split_denominator']}  "
              f"[raw-space cos {row['mean_signed_cosine']:+.4f}]")


if __name__ == "__main__":
    main()
