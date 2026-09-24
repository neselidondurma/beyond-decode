#!/usr/bin/env python3
import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_control  # noqa: E402
import random_null_stats as rns  # noqa: E402
from step9_geometry import near_zero_mask, rowwise_cosine  # noqa: E402
from step9_steering import (apply_controls_on, apply_exp_control,  # noqa: E402
                            load_config, load_readout, resolve)

STAGE = "e3_random_null"
EXPERIMENT = "E3"
RANDOM_SOURCE = "random"
OBSERVED_SOURCE = "nuisance"
BASELINE_SOURCE = "none_baseline"
RANDOM_ALPHA = 1.0

FDR_FAMILY_KEYS = ["backbone", "experiment", "stream", "steering_layer", "statistic"]

ID_COLUMNS = [
    "backbone", "experiment", "participant_id", "partition", "diagnosis",
    "diagnosis_display", "stream", "outer_fold", "condition",
    "reference_condition", "concept", "severity", "distortion", "source_kind",
    "steering_layer", "readout_layer", "analysis_role", "alpha",
    "direction_source", "direction_draw", "direction_seed",
    "rho_steering_scale_s_k", "injected_direction_norm", "perturbation_norm",
    "representation_dim", "model_path", "row_id",
]


def fail(msg):
    rns.fail(STAGE, msg)


def condition_metadata(exp_ctrl):
    meta = {}
    for cid, spec in exp_ctrl["active_conditions"].items():
        distortion = str(spec.get("distortion", "none"))
        meta[cid] = {
            "concept": spec.get("concept"),
            "severity": spec.get("strength"),
            "distortion": distortion,
            "source_kind": ("real" if ("real" in distortion or "rir" in distortion)
                            else ("synthetic" if distortion != "none" else "none")),
        }
    return meta


def load_directions(cfg, stream, fold, condition, k, cache):
    key = (stream, int(fold), condition, int(k))
    if key in cache:
        return cache[key]
    path = Path(str(resolve(cfg["outputs"]["directions_pattern"])).format(
        stream=stream, outer_fold=int(fold), condition=condition, k=int(k)))
    if not path.exists():
        fail(f"{path} not found -- 9b must have run for this config")
    with np.load(path, allow_pickle=False) as z:
        R = np.asarray(z["random_directions"], dtype=np.float64)
        s_k = float(z["s_k"])
    if R.shape[0] == 0:
        fail(f"{path} carries no random_directions -- controls.random_direction "
             f"was disabled when 9b ran")
    norms = np.linalg.norm(R, axis=1)
    if np.max(np.abs(norms - 1.0)) > 1e-9:
        fail(f"{path}: random directions are not unit norm before scaling "
             f"(max |norm - 1| = {float(np.max(np.abs(norms - 1.0))):.3e})")
    cache[key] = {"R": R, "s_k": s_k, "path": str(path)}
    return cache[key]


def geometry_for_shard(stream, fold, cfg, readout_index, delta_z_by_row, cond_meta,
                       dir_cache, args):
    out = cfg["outputs"]
    primary_k = int(cfg["steering"]["layer_k"])
    readout_layer = int(cfg["steering"]["readout_layer"])

    qc_path = resolve(out["shard_qc_pattern"].format(stream=stream, outer_fold=fold))
    pooled_path = resolve(out["shard_pooled_pattern"].format(stream=stream, outer_fold=fold))
    if not qc_path.exists() or not pooled_path.exists():
        fail(f"{stream}/fold {fold}: missing {qc_path} or {pooled_path}")

    qc = pd.read_csv(qc_path)
    n_before = len(qc)
    qc = qc.merge(delta_z_by_row, on=["row_id", "stream", "outer_fold"], how="left")
    if len(qc) != n_before:
        fail(f"{stream}/fold {fold}: delta_z_ad merge changed row count "
             f"{n_before} -> {len(qc)} -- join key is not unique")

    with np.load(pooled_path, allow_pickle=False) as z:
        pooled = np.asarray(z["pooled_vectors"])
        row_id = np.asarray(z["row_id"])
    if len(qc) != pooled.shape[0] or not np.array_equal(qc["row_id"].to_numpy(), row_id):
        fail(f"{stream}/fold {fold}: qc rows and pooled vectors disagree on row_id order")

    present = set(qc["direction_source"].dropna().unique())
    forbidden = present & {"shuffled", "random_orthogonal"}
    if forbidden and not args.smoke_test:
        fail(f"{stream}/fold {fold}: this run contains {sorted(forbidden)} rows -- "
             f"the random-direction-only scope was violated "
             f"")
    if forbidden:
        print(f"  [smoke-test] {stream}/fold {fold} contains {sorted(forbidden)} rows "
              f"from the pre-existing run; they are IGNORED, not read, not written")

    model_paths = qc["model_path"].unique()
    if len(model_paths) != 1:
        fail(f"{stream}/fold {fold}: qc rows disagree on model_path")
    model_path = model_paths[0]
    rrow = readout_index[(readout_index["stream"] == stream)
                         & (readout_index["outer_fold"] == fold)]
    if len(rrow) != 1:
        fail(f"{stream}/fold {fold}: {len(rrow)} readout_index row(s), expected 1")
    if str(rrow.iloc[0]["model_path"]) != str(model_path):
        fail(f"{stream}/fold {fold}: qc model_path disagrees with step9_readout_index.csv")

    readout = load_readout(model_path, cfg, STAGE)
    scale, coef_ad = readout["scale_"], readout["coef_ad"]
    w_norm = float(np.linalg.norm(coef_ad))
    dim = int(coef_ad.shape[-1])
    if pooled.shape[1] != dim:
        fail(f"{stream}/fold {fold}: pooled dim {pooled.shape[1]} != classifier "
             f"coef_ dim {dim}")

    base_mask = ((qc["direction_source"] == BASELINE_SOURCE)
                 & (qc["steering_layer"] == primary_k))
    base_rows = qc[base_mask]
    dup = base_rows.groupby("participant_id").size()
    if len(dup) == 0 or (dup != 1).any():
        fail(f"{stream}/fold {fold}: baseline rows at steering layer {primary_k} are "
             f"not exactly one per participant")
    base_by_pid = {pid: pooled[i] for pid, i in
                   zip(base_rows["participant_id"], base_rows.index)}

    frames = []
    for source, alpha in ((OBSERVED_SOURCE, RANDOM_ALPHA), (RANDOM_SOURCE, RANDOM_ALPHA)):
        mask = ((qc["direction_source"] == source)
                & (qc["status"] == "ok")
                & (np.isclose(qc["alpha"].to_numpy(dtype=float), alpha)))
        sel = qc[mask].copy()
        if sel.empty:
            fail(f"{stream}/fold {fold}: no {source} rows at alpha = {alpha}")
        missing = set(sel["participant_id"]) - set(base_by_pid)
        if missing:
            fail(f"{stream}/fold {fold}: {len(missing)} participant(s) have {source} "
                 f"rows but no baseline row: {sorted(missing)[:5]}")

        H_base = np.stack([base_by_pid[p] for p in sel["participant_id"]]).astype(np.float64)
        H = pooled[sel.index.to_numpy()].astype(np.float64)
        D = H - H_base
        d_norm = np.linalg.norm(D, axis=1)
        defined, floor, median_norm = near_zero_mask(d_norm)
        D_std = D / scale
        d_norm_std = np.linalg.norm(D_std, axis=1)
        cos_std = rowwise_cosine(D_std, coef_ad, valid=defined)

        delta_z = sel["delta_z_ad"].to_numpy(dtype=np.float64)
        dot = D_std @ coef_ad
        err_dot, err_decomp = rns.identity_errors(delta_z, w_norm, d_norm_std,
                                                  cos_std, dot)

        res = pd.DataFrame({
            "backbone": cfg["backbone"], "experiment": EXPERIMENT,
            "participant_id": sel["participant_id"].to_numpy(),
            "partition": sel["partition"].to_numpy() if "partition" in sel else np.nan,
            "diagnosis": sel["diagnosis"].to_numpy(),
            "diagnosis_display": (sel["diagnosis_display"].to_numpy()
                                  if "diagnosis_display" in sel else np.nan),
            "stream": stream, "outer_fold": int(fold),
            "condition": sel["condition"].to_numpy(),
            "reference_condition": cfg["direction"]["reference_condition"],
            "steering_layer": sel["steering_layer"].to_numpy(),
            "readout_layer": readout_layer,
            "analysis_role": sel["analysis_role"].to_numpy(),
            "alpha": sel["alpha"].to_numpy(dtype=float),
            "direction_source": source,
            "direction_draw": sel["direction_draw"].to_numpy(),
            "direction_seed": sel["direction_seed"].to_numpy(),
            "rho_steering_scale_s_k": sel["steering_scale_s_k"].to_numpy(dtype=float),
            "perturbation_norm": (sel["perturbation_norm"].to_numpy(dtype=float)
                                  if "perturbation_norm" in sel else np.nan),
            "representation_dim": dim,
            "model_path": str(model_path),
            "row_id": sel["row_id"].to_numpy(),
            "d_norm_raw": d_norm,
            "d_norm_standardized": d_norm_std,
            "w_norm": w_norm,
            "delta_logit": delta_z,
            "delta_logit_recomputed": dot,
            "cosine_AD": cos_std,
            "delta_z_identity_error": err_dot,
            "delta_m_identity_error": err_decomp / w_norm if w_norm else np.nan,
            "near_zero_floor": floor,
            "median_d_norm": median_norm,
            "coordinate_system": "standardized_feature_space",
        })
        inj = []
        for r in res.itertuples(index=False):
            d = load_directions(cfg, stream, fold, r.condition, int(r.steering_layer),
                                dir_cache)
            inj.append(abs(float(r.alpha)) * d["s_k"])
        res["injected_direction_norm"] = inj
        for key in ("concept", "severity", "distortion", "source_kind"):
            res[key] = [cond_meta.get(c, {}).get(key) for c in res["condition"]]
        frames.append(res)

    df = pd.concat(frames, ignore_index=True)
    bad = float(np.nanmax(df["delta_z_identity_error"].to_numpy()))
    if bad > args.identity_atol:
        fail(f"{stream}/fold {fold}: section-7 identity fails -- max "
             f"|delta_z_ad - w.d_hat| = {bad:.3e} > {args.identity_atol:.1e}. "
             f"That is a coordinate-system error, not a result.")
    if np.nanmax(np.abs(df["cosine_AD"].to_numpy())) > 1.0 + 1e-6:
        fail(f"{stream}/fold {fold}: cosine outside [-1, 1]")
    return df


def build_stats(df, args):
    keys = ["backbone", "experiment", "stream", "outer_fold", "participant_id",
            "condition", "steering_layer"]
    obs = df[df["direction_source"] == OBSERVED_SOURCE]
    rnd = df[df["direction_source"] == RANDOM_SOURCE]
    grouped = {k: g for k, g in rnd.groupby(keys, sort=False)}

    recs = []
    for r in obs.itertuples(index=False):
        k = tuple(getattr(r, c) for c in keys)
        g = grouped.get(k)
        if g is None or g.empty:
            fail(f"observed row {k} has no random draws -- the null is missing")
        dz = rns.delta_z_null_stats(r.delta_logit, g["delta_logit"].to_numpy())
        cs = rns.cosine_null_stats(r.cosine_AD, g["cosine_AD"].to_numpy())
        if dz["n_draws"] != args.n_draws_expected and not args.smoke_test:
            fail(f"observed row {k} has {dz['n_draws']} draws, expected "
                 f"{args.n_draws_expected} -- the GPU run is incomplete")
        recs.append({
            **{c: getattr(r, c) for c in ID_COLUMNS if c in obs.columns},
            "d_norm_raw_observed": r.d_norm_raw,
            "d_norm_standardized_observed": r.d_norm_standardized,
            "w_norm": r.w_norm,
            "null_mean_d_norm_standardized": float(g["d_norm_standardized"].mean()),
            **dz, **{kk: vv for kk, vv in cs.items() if kk != "n_draws"},
        })
    return pd.DataFrame(recs)


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/step9_random_null_only_hubert.yaml")
    ap.add_argument("--out-root", default="results/random_direction_null")
    ap.add_argument("--identity-atol", type=float, default=1e-5)
    ap.add_argument("--n-draws-expected", type=int, default=None,
                    help="default: controls.random_direction.n_draws from --config")
    ap.add_argument("--streams", nargs="*", default=None,
                    help="restrict to these streams (smoke tests only)")
    ap.add_argument("--folds", type=int, nargs="*", default=None,
                    help="restrict to these outer folds (smoke tests only)")
    ap.add_argument("--smoke-test", action="store_true",
                    help="section 10's tiny end-to-end check ONLY. Relaxes the "
                         "three scope gates below (random-only config, "
                         "alphas == [1.0], no shuffled/orthogonal rows in the "
                         "data) so this file's geometry can be exercised "
                         "READ-ONLY against an already-finished Step 9 tree that "
                         "still carries the other control families. It still "
                         "selects only direction_source == 'random' at "
                         "alpha = +1, it writes nowhere except --out-root, and "
                         "its output is NOT a scientific result. Never pass it "
                         "for the real analysis.")
    args = ap.parse_args()

    cfg = apply_controls_on(apply_exp_control(load_config(resolve(args.config))))
    ctrl = cfg["controls"]
    if not bool(ctrl["random_direction"].get("enabled", False)):
        fail(f"{args.config}: controls.random_direction.enabled is false -- there is "
             f"no random-direction null in this run")
    scope_problems = []
    for other in ("shuffled_nuisance", "random_orthogonal"):
        if bool(ctrl.get(other, {}).get("enabled", False)):
            scope_problems.append(f"controls.{other}.enabled is true")
    rand_alphas = [float(a) for a in ctrl["random_direction"]["alphas"]]
    if rand_alphas != [RANDOM_ALPHA]:
        scope_problems.append(f"controls.random_direction.alphas is {rand_alphas}, "
                              f"expected [{RANDOM_ALPHA}] (section 3)")
    if scope_problems and not args.smoke_test:
        fail(f"{args.config}: " + "; ".join(scope_problems) + " -- this analysis is "
             f"random_direction ONLY at alpha = +1 "
             f"")
    if scope_problems:
        print("[smoke-test] scope gates RELAXED for: " + "; ".join(scope_problems))
        print("[smoke-test] output is a code-path check, NOT a scientific result")
    if args.n_draws_expected is None:
        args.n_draws_expected = int(ctrl["random_direction"]["n_draws"])

    out = cfg["outputs"]
    backbone = cfg["backbone"]
    out_dir = rns.resolve(args.out_root) / "e3" / backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    exp_ctrl = exp_control.load_exp_control(resolve(cfg["input"]["exp_control_config"]))
    cond_meta = condition_metadata(exp_ctrl)

    readout_index = pd.read_csv(resolve(out["readout_index_csv"]))
    delta_z_by_row = pd.concat([
        pd.read_csv(resolve(out["subject_csv"]))[
            ["row_id", "stream", "outer_fold", "delta_z_ad"]],
        pd.read_csv(resolve(out["controls_csv"]))[
            ["row_id", "stream", "outer_fold", "delta_z_ad"]],
    ], ignore_index=True).drop_duplicates(subset=["row_id", "stream", "outer_fold"])

    units = readout_index[["stream", "outer_fold"]].drop_duplicates()
    if args.streams:
        units = units[units["stream"].isin(args.streams)]
    if args.folds is not None:
        units = units[units["outer_fold"].isin(args.folds)]
    if units.empty:
        fail("no (stream, outer_fold) units selected")

    started = time.time()
    dir_cache = {}
    frames, checks = [], []
    for stream, fold in units.itertuples(index=False):
        t0 = time.time()
        df = geometry_for_shard(stream, int(fold), cfg, readout_index, delta_z_by_row,
                                cond_meta, dir_cache, args)
        frames.append(df)
        checks.append({
            "stream": stream, "outer_fold": int(fold), "n_rows": len(df),
            "n_random_rows": int((df["direction_source"] == RANDOM_SOURCE).sum()),
            "n_observed_rows": int((df["direction_source"] == OBSERVED_SOURCE).sum()),
            "max_delta_z_identity_error": float(np.nanmax(df["delta_z_identity_error"])),
            "max_delta_m_identity_error": float(np.nanmax(df["delta_m_identity_error"])),
            "max_abs_cosine": float(np.nanmax(np.abs(df["cosine_AD"]))),
            "n_non_finite": int((~np.isfinite(df["delta_logit"].to_numpy())).sum()),
        })
        print(f"{stream}/fold {fold}: {len(df)} rows in {time.time() - t0:.1f}s "
              f"(max identity err {checks[-1]['max_delta_z_identity_error']:.2e})",
              flush=True)

    df = pd.concat(frames, ignore_index=True)
    obs = df[df["direction_source"] == OBSERVED_SOURCE].reset_index(drop=True)
    rnd = df[df["direction_source"] == RANDOM_SOURCE].reset_index(drop=True)

    stats = build_stats(df, args)
    dz = rns.add_bh(stats.assign(statistic="abs_delta_z"),
                    "p_empirical_delta_z", "q_BH_delta_z", FDR_FAMILY_KEYS)
    cs = rns.add_bh(stats.assign(statistic="signed_cosine_AD"),
                    "p_empirical_A", "q_BH_A", FDR_FAMILY_KEYS)
    stats["q_BH_delta_z"] = dz["q_BH_delta_z"].to_numpy()
    stats["q_BH_A"] = cs["q_BH_A"].to_numpy()
    stats["fdr_family_delta_z"] = dz["fdr_family"].to_numpy()
    stats["fdr_family_A"] = cs["fdr_family"].to_numpy()
    stats["fdr_family_definition"] = " | ".join(FDR_FAMILY_KEYS)

    rns.write_parquet(rnd, out_dir / "e3_random_null_per_draw.parquet")
    rns.write_parquet(obs, out_dir / "e3_observed.parquet")
    rns.write_csv(stats, out_dir / "e3_random_null_stats.csv")
    rns.write_parquet(stats, out_dir / "e3_random_null_stats.parquet")
    rns.write_csv(pd.DataFrame(checks), out_dir / "e3_identity_check.csv")
    rns.write_json({
        "experiment": EXPERIMENT, "backbone": backbone,
        "spec": "mcp/random_baselines_for_exp2_3_4.md",
        "config": str(args.config),
        "smoke_test": bool(args.smoke_test),
        "control_family": "random_direction ONLY -- shuffled_nuisance and "
                          "random_orthogonal were disabled in the config AND "
                          "verified absent from every shard's QC rows",
        "n_draws": int(ctrl["random_direction"]["n_draws"]),
        "random_direction_seed": int(ctrl["random_direction"]["seed"]),
        "random_direction_alphas": rand_alphas,
        "real_alpha_grid_untouched": [float(a) for a in cfg["steering"]["alphas"]],
        "steering_layer": int(cfg["steering"]["layer_k"]),
        "readout_layer": int(cfg["steering"]["readout_layer"]),
        "exploratory_layer_sweep_enabled": bool(
            cfg.get("exploratory_layer_sweep", {}).get("enabled", False)),
        "identity_atol": float(args.identity_atol),
        "fdr_family_keys": FDR_FAMILY_KEYS,
        "reusable_injected_directions": out["directions_pattern"],
        "reusable_final_layer_vectors": out["shard_pooled_pattern"],
        "reusable_join_key": "row_id (unique within a (stream, outer_fold) shard)",
        "n_observed_rows": int(len(obs)), "n_random_rows": int(len(rnd)),
        "n_test_rows": int(len(stats)),
        "git_commit": rns.git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "device": "cpu",
        "elapsed_sec": round(time.time() - started, 1),
    }, out_dir / "run_metadata.json")

    print()
    print(f"{out_dir}: {len(obs)} observed rows, {len(rnd)} random draws, "
          f"{len(stats)} tests in {time.time() - started:.1f}s")


if __name__ == "__main__":
    main()
