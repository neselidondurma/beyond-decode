#!/usr/bin/env python3
import argparse
import platform
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

import exp_control  # noqa: E402
import random_null_stats as rns  # noqa: E402
from step7_score_interventions import load_condition_features  # noqa: E402
from step9_steering import _seed_for, random_directions  # noqa: E402

STAGE = "e2_random_null"
E2_BASE_SEED = 20260915
EXPERIMENT = "E2"

FDR_FAMILY_KEYS = ["backbone", "experiment", "stream", "layer", "statistic"]

ROW_COLUMNS = [
    "backbone", "experiment", "subject_id", "diagnosis", "stream", "condition",
    "concept", "severity", "layer", "layer_id", "analysis_role", "fold",
    "partition", "representation_dim", "model_path",
    "d_norm_raw", "d_norm_standardized", "w_norm",
    "delta_z_observed", "delta_z_observed_recomputed", "cosine_observed",
    "n_draws", "base_seed", "row_seed", "seed_parts",
]


def fail(msg):
    rns.fail(STAGE, msg)


def unit_paths(out_dir, stream, condition):
    stem = out_dir / "per_unit" / f"{stream}__{condition}"
    return (Path(str(stem) + ".npz"), Path(str(stem) + "_rows.parquet"),
            Path(str(stem) + "_stats.parquet"), Path(str(stem) + ".done.json"))


def load_pipeline(cache, cfg, stream, layer_id, fold):
    key = (stream, layer_id, int(fold))
    if key in cache:
        return cache[key]
    mdl = cfg["models"]
    rel = mdl["path_pattern"].format(models_dir=mdl["dir"], condition=mdl["condition"],
                                     stream=stream, layer_id=layer_id, outer_fold=int(fold))
    path = rns.resolve(rel)
    if not path.exists():
        fail(f"frozen model {rel} not found")
    pipe = joblib.load(path)
    names = [type(est).__name__ for _, est in pipe.steps]
    if names != ["StandardScaler", "LogisticRegression"]:
        fail(f"{rel}: pipeline is {names}, expected "
             f"['StandardScaler', 'LogisticRegression'] -- the coordinate system "
             f"this whole analysis is expressed in is not what it claims to be")
    scaler, lr = pipe.steps[0][1], pipe.steps[1][1]
    scale = np.asarray(scaler.scale_, dtype=np.float64)
    if not np.all(scale > 0):
        fail(f"{rel}: scaler.scale_ has non-positive entries")
    classes = [int(c) for c in lr.classes_]
    if classes != [0, 1]:
        fail(f"{rel}: classes_ {classes} -- the AD logit is not AD-positive")
    w = np.asarray(lr.coef_[0], dtype=np.float64)
    cache[key] = {"scale": scale, "w": w, "w_norm": float(np.linalg.norm(w)),
                  "path": str(rel), "dim": int(lr.coef_.shape[-1])}
    return cache[key]


def compute_unit(stream, condition, cfg, exp_ctrl, index, observed, args, out_dir):
    npz_path, rows_path, stats_path, done_path = unit_paths(out_dir, stream, condition)
    if done_path.exists() and not args.force:
        return f"{stream}/{condition}: SKIP (done marker present)"

    t0 = time.time()
    reference = exp_ctrl["reference_condition"]
    layers = list(args.layers) if args.layers else exp_control.exp2_layers(exp_ctrl)
    primary_layer = int(exp_ctrl["layers"]["readout_layer"])
    roles = cfg["layers"]["analysis_role"]
    id_pattern = cfg["layers"]["id_pattern"]
    spec = exp_ctrl["active_conditions"][condition]
    expect_shape = cfg["evaluation"]["assert_feature_shape"]
    n_draws = int(args.n_draws)

    X0, meta0 = load_condition_features(index, stream, reference, expect_shape)
    XC, metaC = load_condition_features(index, stream, condition, expect_shape)
    if list(meta0["participant_id"]) != list(metaC["participant_id"]):
        fail(f"{stream}/{condition}: the two arms do not cover the same participants "
             f"in the same order")

    pids = meta0["participant_id"].to_numpy()
    folds = meta0["outer_fold"].to_numpy()
    diagnosis = meta0["diagnosis"].to_numpy()
    if args.smoke_test:
        keep = np.array([0])
        pids, folds, diagnosis = pids[keep], folds[keep], diagnosis[keep]
        X0, XC = X0[keep], XC[keep]

    obs_unit = observed[(observed["stream"] == stream)
                       & (observed["condition"] == condition)]
    obs_lookup = {(r.subject_id, int(r.layer)): float(r.delta_z)
                  for r in obs_unit.itertuples(index=False)}

    cache = {}
    rows, dz_blocks, cos_blocks = [], [], []
    max_err_obs = 0.0
    max_err_rand = 0.0
    max_unit_norm_err = 0.0

    for layer in layers:
        layer_id = id_pattern.format(index=int(layer))
        role = roles["primary"] if int(layer) == primary_layer else roles["exploratory"]
        for i, pid in enumerate(pids):
            fold = int(folds[i])
            ro = load_pipeline(cache, cfg, stream, layer_id, fold)
            scale, w, w_norm, dim = ro["scale"], ro["w"], ro["w_norm"], ro["dim"]

            d = XC[i, int(layer), :] - X0[i, int(layer), :]
            if d.shape[-1] != dim:
                fail(f"{stream}/{condition}/{layer_id}/fold {fold}: displacement dim "
                     f"{d.shape[-1]} != classifier coef_ dim {dim}")
            d_hat = d / scale
            d_hat_norm = float(np.linalg.norm(d_hat))
            dz_recomputed = float(w @ d_hat)
            cos_obs = (float(w @ d_hat) / (d_hat_norm * w_norm)
                       if d_hat_norm > 0 and w_norm > 0 else np.nan)

            dz_obs = obs_lookup.get((pid, int(layer)), np.nan)
            if np.isfinite(dz_obs):
                max_err_obs = max(max_err_obs, abs(dz_obs - dz_recomputed))
                if np.isfinite(cos_obs):
                    max_err_obs = max(max_err_obs,
                                      abs(dz_obs - w_norm * d_hat_norm * cos_obs))

            parts = (EXPERIMENT, args.backbone, stream, condition, int(layer), fold, str(pid))
            R = random_directions(n_draws, dim, int(args.base_seed), *parts)
            unit_norms = np.linalg.norm(R, axis=1)
            max_unit_norm_err = max(max_unit_norm_err, float(np.max(np.abs(unit_norms - 1.0))))
            proj = R @ w
            dz_rand = d_hat_norm * proj
            cos_rand = proj / w_norm if w_norm > 0 else np.full(n_draws, np.nan)
            max_err_rand = max(max_err_rand,
                               float(np.max(np.abs(dz_rand - w_norm * d_hat_norm * cos_rand))))

            rows.append({
                "backbone": args.backbone, "experiment": EXPERIMENT,
                "subject_id": pid, "diagnosis": diagnosis[i], "stream": stream,
                "condition": condition, "concept": spec["concept"],
                "severity": spec["strength"], "layer": int(layer), "layer_id": layer_id,
                "analysis_role": role, "fold": fold,
                "partition": cfg["partition"]["use"],
                "representation_dim": dim, "model_path": ro["path"],
                "d_norm_raw": float(np.linalg.norm(d)),
                "d_norm_standardized": d_hat_norm, "w_norm": w_norm,
                "delta_z_observed": dz_obs,
                "delta_z_observed_recomputed": dz_recomputed,
                "cosine_observed": cos_obs,
                "n_draws": n_draws, "base_seed": int(args.base_seed),
                "row_seed": int(_seed_for(int(args.base_seed), *parts)),
                "seed_parts": "|".join(str(p) for p in parts),
            })
            dz_blocks.append(dz_rand.astype(np.float32))
            cos_blocks.append(cos_rand.astype(np.float32))

    if max_err_obs > args.identity_atol:
        fail(f"{stream}/{condition}: section-7 identity fails on OBSERVED rows -- max "
             f"|delta_z(step7 pipeline) - w.d_hat| / |...- ||w||*||d_hat||*cos| = "
             f"{max_err_obs:.3e} > {args.identity_atol:.1e}. This is a "
             f"coordinate-system error (wrong scaler, wrong classifier or wrong "
             f"feature file), not a result.")
    if max_err_rand > args.identity_atol:
        fail(f"{stream}/{condition}: section-7 identity fails on RANDOM rows -- max "
             f"error {max_err_rand:.3e} > {args.identity_atol:.1e}")
    if max_unit_norm_err > 1e-9:
        fail(f"{stream}/{condition}: random directions are not unit norm before "
             f"scaling -- max |norm(u) - 1| = {max_unit_norm_err:.3e}")

    row_df = pd.DataFrame(rows)[ROW_COLUMNS]
    DZ = np.stack(dz_blocks).astype(np.float32)
    CS = np.stack(cos_blocks).astype(np.float32)
    if not np.isfinite(DZ).all() or not np.isfinite(CS).all():
        fail(f"{stream}/{condition}: non-finite value in the random null")
    if np.abs(CS).max() > 1.0 + 1e-6:
        fail(f"{stream}/{condition}: random cosine outside [-1, 1] "
             f"(max |cos| = {float(np.abs(CS).max()):.6f})")

    stats_df = per_row_stats(row_df, DZ, CS)

    rns.write_npz(npz_path, delta_z_rand=DZ, cosine_rand=CS,
                  row_seed=row_df["row_seed"].to_numpy(np.int64),
                  d_norm_standardized=row_df["d_norm_standardized"].to_numpy(np.float64),
                  w_norm=row_df["w_norm"].to_numpy(np.float64),
                  delta_z_observed=row_df["delta_z_observed"].to_numpy(np.float64),
                  cosine_observed=row_df["cosine_observed"].to_numpy(np.float64))
    rns.write_parquet(row_df, rows_path)
    rns.write_parquet(stats_df, stats_path)
    rns.write_json({
        "stream": stream, "condition": condition, "backbone": args.backbone,
        "experiment": EXPERIMENT, "n_rows": int(len(row_df)), "n_draws": n_draws,
        "base_seed": int(args.base_seed), "layers": [int(l) for l in layers],
        "smoke_test": bool(args.smoke_test),
        "max_identity_error_observed": max_err_obs,
        "max_identity_error_random": max_err_rand,
        "identity_atol": float(args.identity_atol),
        "git_commit": rns.git_commit(), "host": platform.node(),
        "elapsed_sec": round(time.time() - t0, 1),
    }, done_path)
    return (f"{stream}/{condition}: {len(row_df)} rows x {n_draws} draws in "
            f"{time.time() - t0:.1f}s (max identity err obs {max_err_obs:.2e}, "
            f"rand {max_err_rand:.2e})")


def per_row_stats(row_df, DZ, CS):
    recs = []
    for i, r in enumerate(row_df.itertuples(index=False)):
        dz = rns.delta_z_null_stats(r.delta_z_observed, DZ[i])
        cs = rns.cosine_null_stats(r.cosine_observed, CS[i])
        base = {c: getattr(r, c) for c in ROW_COLUMNS}
        recs.append({**base, **dz, **{k: v for k, v in cs.items() if k != "n_draws"}})
    return pd.DataFrame(recs)


def aggregate(out_dir, args, cfg, exp_ctrl):
    unit_dir = out_dir / "per_unit"
    stats_files = sorted(unit_dir.glob("*_stats.parquet"))
    if not stats_files:
        fail(f"no *_stats.parquet under {unit_dir} -- run the per-unit shards first")
    stats = pd.concat([pd.read_parquet(p) for p in stats_files], ignore_index=True)

    dz = rns.add_bh(stats.assign(statistic="abs_delta_z"),
                    "p_empirical_delta_z", "q_BH_delta_z", FDR_FAMILY_KEYS)
    cs = rns.add_bh(stats.assign(statistic="signed_cosine_AD"),
                    "p_empirical_A", "q_BH_A", FDR_FAMILY_KEYS)
    stats["q_BH_delta_z"] = dz["q_BH_delta_z"].to_numpy()
    stats["q_BH_A"] = cs["q_BH_A"].to_numpy()
    stats["fdr_family_delta_z"] = dz["fdr_family"].to_numpy()
    stats["fdr_family_A"] = cs["fdr_family"].to_numpy()
    stats["fdr_family_definition"] = " | ".join(FDR_FAMILY_KEYS)
    stats_path = rns.write_csv(stats, out_dir / "e2_random_null_stats.csv")
    rns.write_parquet(stats, out_dir / "e2_random_null_stats.parquet")

    primary_layer = int(exp_ctrl["layers"]["readout_layer"])
    long_frames = []
    for rows_path in sorted(unit_dir.glob("*_rows.parquet")):
        rows = pd.read_parquet(rows_path)
        sel = rows.index[rows["layer"] == primary_layer].to_numpy()
        if sel.size == 0:
            continue
        npz_path = Path(str(rows_path)[: -len("_rows.parquet")] + ".npz")
        with np.load(npz_path, allow_pickle=False) as z:
            DZ = z["delta_z_rand"][sel]
            CS = z["cosine_rand"][sel]
        sub = rows.loc[sel].reset_index(drop=True)
        n = DZ.shape[1]
        rep = sub.loc[np.repeat(np.arange(len(sub)), n)].reset_index(drop=True)
        rep["draw_id"] = np.tile(np.arange(n), len(sub))
        rep["delta_z_random"] = DZ.reshape(-1)
        rep["cosine_AD_random"] = CS.reshape(-1)
        rep["d_norm_standardized_random"] = rep["d_norm_standardized"]
        long_frames.append(rep)
    long_df = pd.concat(long_frames, ignore_index=True)
    long_path = rns.write_parquet(
        long_df, out_dir / "e2_random_null_per_draw_primary_layer.parquet")

    meta = {
        "experiment": EXPERIMENT, "backbone": args.backbone,
        "spec": "mcp/random_baselines_for_exp2_3_4.md",
        "control_family": "random_direction ONLY "
                          "(shuffled_nuisance and random_orthogonal are not "
                          "computed, read or written by this analysis)",
        "n_draws": int(args.n_draws), "base_seed": int(args.base_seed),
        "seed_parts_convention": "(experiment, backbone, stream, condition, layer, "
                                 "fold, subject_id) hashed by "
                                 "step9_steering._seed_for",
        "direction_generator": "step9_steering.random_directions "
                               "(isotropic gaussian, L2-normalised)",
        "magnitude_matching": "d_hat_rand = ||d_hat||_2 * u_b  (section 1)",
        "identity_atol": float(args.identity_atol),
        "fdr_family_keys": FDR_FAMILY_KEYS,
        "fdr_family_note": "one family per (backbone, experiment, stream, layer, "
                           "statistic); the |Delta z| and signed-cosine tests are "
                           "separate families",
        "n_test_rows": int(len(stats)),
        "n_units": len(stats_files),
        "primary_layer": primary_layer,
        "config": str(args.config),
        "models_dir": cfg["models"]["dir"],
        "exp_control_config": cfg["input"]["exp_control_config"],
        "observed_source": cfg["outputs"]["subject_effects_csv"],
        "git_commit": rns.git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__, "device": "cpu",
    }
    rns.write_json(meta, out_dir / "run_metadata.json")
    print(f"{stats_path}: {len(stats)} test rows")
    print(f"{long_path}: {len(long_df)} per-draw rows (primary layer {primary_layer})")


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", default="config/step7_exp2.yaml")
    ap.add_argument("--backbone", required=True,
                    help="output label, e.g. hubert | wav2vec2 | wavlm -- also part "
                         "of every draw's seed, so two backbones never share draws")
    ap.add_argument("--out-root", default="results/random_direction_null")
    ap.add_argument("--n-draws", type=int, default=100)
    ap.add_argument("--base-seed", type=int, default=E2_BASE_SEED)
    ap.add_argument("--identity-atol", type=float, default=1e-6)
    ap.add_argument("--num-shards", type=int, default=1)
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--layers", type=int, nargs="*", default=None,
                    help="restrict to these layers (smoke tests only)")
    ap.add_argument("--streams", nargs="*", default=None)
    ap.add_argument("--conditions", nargs="*", default=None)
    ap.add_argument("--smoke-test", action="store_true",
                    help="one subject only, for section 10's tiny end-to-end check")
    ap.add_argument("--aggregate", action="store_true",
                    help="corpus-level tables + BH FDR; run once, after every shard")
    ap.add_argument("--force", action="store_true", help="ignore .done.json markers")
    args = ap.parse_args()

    cfg = rns.resolve(args.config)
    import yaml
    cfg = yaml.safe_load(open(cfg))
    exp_ctrl = exp_control.load_exp_control(rns.resolve(cfg["input"]["exp_control_config"]))
    out_dir = rns.resolve(args.out_root) / "e2" / args.backbone
    out_dir.mkdir(parents=True, exist_ok=True)

    if args.aggregate:
        aggregate(out_dir, args, cfg, exp_ctrl)
        return

    index_path = rns.resolve(cfg["outputs"]["intervention_index_csv"])
    if not index_path.exists():
        fail(f"{index_path} not found -- Step 7a must have run for this backbone")
    index = pd.read_csv(index_path)
    observed = pd.read_csv(rns.resolve(cfg["outputs"]["subject_effects_csv"]))

    streams = list(args.streams) if args.streams else list(cfg["streams"])
    conditions = (list(args.conditions) if args.conditions
                  else exp_control.active_intervention_ids(exp_ctrl))
    units = [(s, c) for s in streams for c in conditions]
    mine = units[args.shard::args.num_shards]
    print(f"shard {args.shard}/{args.num_shards} owns {len(mine)} of {len(units)} "
          f"(stream, condition) units; n_draws={args.n_draws}, "
          f"base_seed={args.base_seed}")
    for stream, condition in mine:
        print(compute_unit(stream, condition, cfg, exp_ctrl, index, observed,
                           args, out_dir), flush=True)


if __name__ == "__main__":
    main()
