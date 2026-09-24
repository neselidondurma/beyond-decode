#!/usr/bin/env python3
import argparse
import hashlib
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import (alpha_band_of, apply_exp_control, estimate_direction,  # noqa: E402
                            estimate_scale, fail, git_commit, layer_candidates,
                            layer_id_of, leave_one_out_scale, load_config,
                            load_layer_embedding, pairing_permutation_is_invariant,
                            random_directions, random_orthogonal_directions,
                            resolve, sha256_of,
                            shuffled_nuisance_directions, write_json)

STAGE = "b"


def die(msg):
    fail(STAGE, msg)


def rel_path(path):
    p = Path(path)
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def id_digest(ids):
    return hashlib.sha256("|".join(sorted(map(str, ids))).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    args = ap.parse_args()

    cfg = apply_exp_control(load_config(resolve(args.config)))
    out, st, dcfg = cfg["outputs"], cfg["steering"], cfg["direction"]
    part = cfg["partition"]
    k = int(st["layer_k"])
    layers = layer_candidates(cfg)
    dtype = dcfg["dtype"]
    streams = list(cfg["streams"])
    conditions = list(dcfg["conditions"])
    ref_condition = dcfg["reference_condition"]

    idx_path = resolve(out["displacement_index_csv"])
    if not idx_path.exists():
        die(f"{out['displacement_index_csv']} not found -- run 9a first")
    idx = pd.read_csv(idx_path)
    if (idx["partition"] == part["forbidden"]).any():
        die(f"{part['forbidden']} row(s) in the displacement index")
    idx_layers = sorted(int(l) for l in idx["steering_layer"].unique())
    if idx_layers != sorted(layers):
        die(f"the displacement index was built for layer(s) {idx_layers}, "
            f"config/layer_sweep_mode.yaml + config/step9_exp3b.yaml resolve to "
            f"{sorted(layers)} -- re-run 9a")

    folds = sorted(idx["outer_fold"].unique())
    dirs_dir = resolve(out["directions_dir"])
    dirs_dir.mkdir(parents=True, exist_ok=True)

    ctrl = cfg["controls"]
    rand_cfg, shuf_cfg = ctrl["random_direction"], ctrl["shuffled_nuisance"]
    orth_cfg = ctrl.get("random_orthogonal", {"enabled": False})

    summary_rows, calib_rows = [], []
    if layers != [k]:
        print(f"[step9b] LAYER SWEEP ACTIVE: estimating directions at layers {layers} "
              f"(primary = {k}); every non-primary layer is written "
              f"analysis_role = exploratory\n")

    for k_i in layers:
      analysis_role = "primary" if k_i == k else "exploratory"
      print(f"[step9b] layer {k_i} ({layer_id_of(cfg, k_i)}, {analysis_role}), "
            f"{len(streams)} streams x {len(conditions)} conditions x {len(folds)} folds\n")
      idx_k = idx[idx["steering_layer"] == k_i]
      for stream in streams:
        for condition in conditions:
            unit = idx_k[(idx_k["stream"] == stream) & (idx_k["condition"] == condition)]
            unit = unit.sort_values("participant_id").reset_index(drop=True)
            if unit.empty:
                die(f"no displacement rows for {stream}/{condition}")
            if unit["participant_id"].duplicated().any():
                die(f"{stream}/{condition}: duplicate participant rows")

            if set(unit["reference_condition"]) != {ref_condition}:
                die(f"{stream}/{condition}: reference condition is "
                    f"{sorted(set(unit['reference_condition']))}, expected {ref_condition}")
            if (unit["reference_feature_path"] == unit["intervened_feature_path"]).any():
                die(f"{stream}/{condition}: a row pairs a file with itself")

            pids = unit["participant_id"].tolist()
            H_ref = np.stack([load_layer_embedding(p, k_i, cfg, STAGE)
                              for p in unit["reference_feature_path"]]).astype(dtype)
            H_int = np.stack([load_layer_embedding(p, k_i, cfg, STAGE)
                              for p in unit["intervened_feature_path"]]).astype(dtype)
            D = H_int - H_ref
            fold_of = dict(zip(unit["participant_id"], unit["outer_fold"].astype(int)))

            for fold in folds:
                is_test = np.array([fold_of[p] == fold for p in pids])
                train_idx = np.flatnonzero(~is_test)
                test_idx = np.flatnonzero(is_test)
                if train_idx.size == 0 or test_idx.size == 0:
                    die(f"{stream}/{condition}/fold {fold}: empty train or test side")
                D_train, D_test = D[train_idx], D[test_idx]
                train_ids = [pids[i] for i in train_idx]
                test_ids = [pids[i] for i in test_idx]

                u, ddiag = estimate_direction(D_train, cfg, STAGE)
                s, sdiag = estimate_scale(D_train, u, cfg, STAGE)
                s_loo = (leave_one_out_scale(D_train, cfg, STAGE)
                         if st["scale"].get("also_report_leave_one_out", False)
                         else float("nan"))

                ok, inv_err = pairing_permutation_is_invariant(
                    D_train, H_ref[train_idx], H_int[train_idx],
                    int(shuf_cfg["seed"]), stream, fold, condition,
                    atol=float(shuf_cfg["invariance_check_atol"]))
                if not ok:
                    die(f"{stream}/{condition}/fold {fold}: re-pairing changed the mean "
                        f"displacement by {inv_err:.3e}. d_i is then not a within-subject "
                        f"difference and the direction would be estimated from the wrong "
                        f"thing.")

                R = random_directions(int(rand_cfg["n_draws"]), D.shape[1],
                                      int(rand_cfg["seed"]), stream, fold, condition)
                S = shuffled_nuisance_directions(
                    D_train, int(shuf_cfg["n_permutations"]), int(shuf_cfg["seed"]),
                    stream, fold, condition, dtype=np.dtype(dtype).type)
                if "n_draws" in orth_cfg:
                    RO = random_orthogonal_directions(
                        int(orth_cfg["n_draws"]), u, int(orth_cfg["seed"]),
                        stream, fold, condition,
                        tol=float(orth_cfg.get("orthogonality_tol", 1e-6)))
                else:
                    RO = np.zeros((0, D.shape[1]), dtype=dtype)

                proj_test = D_test @ u
                norms_test = np.linalg.norm(D_test, axis=1)

                npz_path = Path(str(resolve(out["directions_pattern"])).format(
                    stream=stream, outer_fold=fold, condition=condition, k=k_i))
                npz_path.parent.mkdir(parents=True, exist_ok=True)
                np.savez_compressed(
                    npz_path,
                    u=u, s_k=np.array(s), random_directions=R, shuffled_directions=S,
                    random_orthogonal_directions=RO,
                    train_participant_ids=np.array(train_ids),
                    test_participant_ids=np.array(test_ids),
                    train_delta_norm=ddiag["train_delta_norm"],
                    train_signed_projection=ddiag["train_signed_projection"],
                    train_cosine_to_mean=ddiag["train_cosine_to_mean"],
                    layer=np.array(k_i), stream=np.array(stream),
                    condition=np.array(condition), outer_fold=np.array(fold),
                    orientation=np.array(dcfg["orientation"]),
                    estimator=np.array(dcfg["estimator"]),
                    scale_estimator=np.array(st["scale"]["estimator"]),
                    train_id_sha256=np.array(id_digest(train_ids)),
                )

                cos_rand = float(np.abs(R @ u).mean())
                cos_shuf = float(np.abs(S @ u).mean())
                cos_orth = float(np.abs(RO @ u).max()) if RO.shape[0] else float("nan")
                summary_rows.append({
                    "stream": stream, "condition": condition, "outer_fold": int(fold),
                    "steering_layer": k_i, "layer_id": layer_id_of(cfg, k_i),
                    "analysis_role": analysis_role,
                    "orientation": dcfg["orientation"],
                    "direction_estimator": dcfg["estimator"],
                    "scale_estimator": st["scale"]["estimator"],
                    "estimated_on": dcfg["estimated_on"],
                    "n_train": int(train_idx.size), "n_test": int(test_idx.size),
                    "train_id_sha256": id_digest(train_ids),
                    "test_id_sha256": id_digest(test_ids),
                    "u_norm": float(np.linalg.norm(u)),
                    "s_k": s,
                    "s_k_leave_one_out_train": s_loo,
                    "s_k_in_sample_inflation": (s / s_loo) if s_loo > 0 else float("nan"),
                    "mean_displacement_norm": ddiag["mean_displacement_norm"],
                    "displacement_norm_median_train": ddiag["displacement_norm_median"],
                    "train_direction_consistency": ddiag["train_direction_consistency"],
                    "projection_signed_mean_train": sdiag["projection_signed_mean"],
                    "fraction_positive_projection_train":
                        sdiag["fraction_positive_projection"],
                    "projection_abs_median_test": float(np.median(np.abs(proj_test))),
                    "projection_signed_mean_test": float(proj_test.mean()),
                    "fraction_positive_projection_test": float((proj_test > 0).mean()),
                    "displacement_norm_median_test": float(np.median(norms_test)),
                    "pairing_invariance_max_error": inv_err,
                    "n_random_directions": int(R.shape[0]),
                    "n_shuffled_directions": int(S.shape[0]),
                    "n_random_orthogonal_directions": int(RO.shape[0]),
                    "mean_abs_cos_random_vs_u": cos_rand,
                    "mean_abs_cos_shuffled_vs_u": cos_shuf,
                    "mean_abs_cos_random_orthogonal_vs_u": cos_orth,
                    "directions_npz": rel_path(npz_path),
                })

                med_norm_train = ddiag["displacement_norm_median"]
                for alpha in [float(a) for a in st["alphas"]]:
                    calib_rows.append({
                        "stream": stream, "condition": condition,
                        "steering_layer": k_i, "analysis_role": analysis_role,
                        "outer_fold": int(fold), "alpha": alpha,
                        "alpha_band": alpha_band_of(cfg, alpha),
                        "s_k": s,
                        "perturbation_norm": abs(alpha) * s,
                        "median_abs_projection_train": s,
                        "ratio_to_median_projection_train": abs(alpha),
                        "median_displacement_norm_train": med_norm_train,
                        "ratio_to_median_displacement_norm":
                            (abs(alpha) * s / med_norm_train)
                            if med_norm_train > 0 else float("nan"),
                        "s_k_leave_one_out_train": s_loo,
                        "ratio_to_loo_projection_train":
                            (abs(alpha) * s / s_loo) if s_loo > 0 else float("nan"),
                        "median_abs_projection_test":
                            float(np.median(np.abs(proj_test))),
                        "ratio_to_median_projection_test":
                            (abs(alpha) * s / float(np.median(np.abs(proj_test))))
                            if np.median(np.abs(proj_test)) > 0 else float("nan"),
                    })

            this_unit = [r for r in summary_rows if r["stream"] == stream
                        and r["condition"] == condition and r["steering_layer"] == k_i]
            print(f"  layer {k_i:2d}  {stream:5s} {condition:16s} "
                  f"s_k = {np.mean([r['s_k'] for r in this_unit]):8.3f} "
                  f"(mean over folds), consistency = "
                  f"{np.mean([r['train_direction_consistency'] for r in this_unit]):.3f}")

    summary = pd.DataFrame(summary_rows)
    calib = pd.DataFrame(calib_rows)
    resolve(out["directions_summary_csv"]).parent.mkdir(parents=True, exist_ok=True)
    summary.to_csv(resolve(out["directions_summary_csv"]), index=False)
    calib.to_csv(resolve(out["calibration_csv"]), index=False)

    steering_index = pd.read_csv(resolve(out["steering_index_csv"]))
    for r in summary.itertuples():
        expected_test = set(steering_index[(steering_index["stream"] == r.stream)
                                           & (steering_index["outer_fold"] == r.outer_fold)]
                            ["participant_id"])
        if r.n_test != len(expected_test):
            die(f"{r.stream}/{r.condition}/fold {r.outer_fold}: {r.n_test} test subjects "
                f"but fold {r.outer_fold} has {len(expected_test)}")
        if r.n_train + r.n_test != int(part["expected_n"]):
            die(f"{r.stream}/{r.condition}/fold {r.outer_fold}: "
                f"{r.n_train} + {r.n_test} != {part['expected_n']}")

    write_json(str(resolve(out["step9_dir"]) / "step9b_run_metadata.json"), {
        "step": "step9b",
        "partition": part["use"], "final_test_used": False,
        "steering_layer": k,
        "steering_layers_analysed": layers,
        "layer_sweep_active": layers != [k],
        "n_units": len(summary),
        "streams": streams, "conditions": conditions,
        "direction_estimator": dcfg["estimator"],
        "direction_estimated_on": dcfg["estimated_on"],
        "scale_estimator": st["scale"]["estimator"],
        "n_random_directions": int(rand_cfg["n_draws"]),
        "n_shuffled_directions": int(shuf_cfg["n_permutations"]),
        "n_random_orthogonal_directions": int(orth_cfg["n_draws"]) if "n_draws" in orth_cfg else 0,
        "random_seed": int(rand_cfg["seed"]),
        "shuffled_seed": int(shuf_cfg["seed"]),
        "random_orthogonal_seed": int(orth_cfg["seed"]) if "seed" in orth_cfg else None,
        "shuffled_permutes": shuf_cfg["permute"],
        "pairing_permutation_role": "implementation_check_not_control",
        "max_pairing_invariance_error": float(summary["pairing_invariance_max_error"].max()),
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
    })

    print(f"\n  {out['directions_summary_csv']}  ({len(summary)} units)")
    print(f"  {out['calibration_csv']}  ({len(calib)} rows)")
    print(f"  {out['directions_dir']}/  ({len(summary)} npz)")
    print(f"\n[step9b] OK -- every u and s_k estimated on outer-train subjects only "
          f"({int(summary['n_train'].min())}-{int(summary['n_train'].max())} per fold); "
          f"pairing invariance held to {summary['pairing_invariance_max_error'].max():.1e}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
