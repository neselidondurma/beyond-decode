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
from step9_steering import (ad_logit, ad_prediction, ad_probability,        # noqa: E402
                            alpha_band_of, apply_exp_control, estimate_direction,
                            estimate_scale, fail, git_commit, load_config,
                            load_layer_embedding, load_readout, resolve,
                            sha256_of, write_json)

STAGE = "_direct_layer12_control"
ANALYSIS_ROLE = "direct_layer12_control"
DIRECTION_SOURCE = "direct_layer12"


def die(msg):
    fail(STAGE, msg)


def id_digest(ids):
    return hashlib.sha256("|".join(sorted(map(str, ids))).encode()).hexdigest()


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    args = ap.parse_args()

    cfg = apply_exp_control(load_config(resolve(args.config)))
    out, st, dcfg, part = cfg["outputs"], cfg["steering"], cfg["direction"], cfg["partition"]
    primary_k = int(st["layer_k"])
    readout_layer = int(st["readout_layer"])
    dtype = dcfg["dtype"]
    streams = list(cfg["streams"])
    conditions = list(dcfg["conditions"])
    ref_condition = dcfg["reference_condition"]
    alphas = [float(a) for a in st["alphas"]]
    same_cfg = cfg["controls"]["same_layer_linear_identity"]
    atol = float(same_cfg["atol"])

    idx_path = resolve(out["displacement_index_csv"])
    if not idx_path.exists():
        die(f"{out['displacement_index_csv']} not found -- run 9a first")
    idx_all = pd.read_csv(idx_path)
    if (idx_all["partition"] == part["forbidden"]).any():
        die(f"{part['forbidden']} row(s) in the displacement index")
    idx = idx_all[idx_all["steering_layer"] == primary_k]
    if idx.empty:
        die(f"no displacement rows at steering_layer == {primary_k} (primary layer) -- "
            f"cannot recover the participant/path index for the layer-12 control")

    readout_index = pd.read_csv(resolve(out["readout_index_csv"]))
    readout_cache = {}

    def get_readout(stream, fold):
        key = (stream, int(fold))
        if key not in readout_cache:
            rrow = readout_index[(readout_index["stream"] == stream)
                                & (readout_index["outer_fold"] == fold)]
            if len(rrow) != 1:
                die(f"{stream}/fold {fold}: {len(rrow)} readout_index row(s), expected 1")
            rrow = rrow.iloc[0]
            readout_cache[key] = (load_readout(rrow["model_path"], cfg, STAGE),
                                  rrow["model_path"], rrow["sha256"])
        return readout_cache[key]

    folds = sorted(idx["outer_fold"].unique())
    rows = []
    n_analytic_checked, n_analytic_failed = 0, 0

    print(f"[step9{STAGE}] direct control at layer {readout_layer} (no replay), "
          f"{len(streams)} streams x {len(conditions)} conditions x {len(folds)} folds, "
          f"{len(alphas)} alphas")

    for stream in streams:
        for condition in conditions:
            unit = idx[(idx["stream"] == stream) & (idx["condition"] == condition)]
            unit = unit.sort_values("participant_id").reset_index(drop=True)
            if unit.empty:
                die(f"no displacement rows for {stream}/{condition}")
            if unit["participant_id"].duplicated().any():
                die(f"{stream}/{condition}: duplicate participant rows")
            if set(unit["reference_condition"]) != {ref_condition}:
                die(f"{stream}/{condition}: reference condition is "
                    f"{sorted(set(unit['reference_condition']))}, expected {ref_condition}")

            pids = unit["participant_id"].tolist()
            H_ref = np.stack([load_layer_embedding(p, readout_layer, cfg, STAGE)
                              for p in unit["reference_feature_path"]]).astype(dtype)
            H_int = np.stack([load_layer_embedding(p, readout_layer, cfg, STAGE)
                              for p in unit["intervened_feature_path"]]).astype(dtype)
            D = H_int - H_ref
            fold_of = dict(zip(unit["participant_id"], unit["outer_fold"].astype(int)))
            diag_of = dict(zip(unit["participant_id"], unit["diagnosis"]))

            for fold in folds:
                is_test = np.array([fold_of[p] == fold for p in pids])
                train_idx = np.flatnonzero(~is_test)
                test_idx = np.flatnonzero(is_test)
                if train_idx.size == 0 or test_idx.size == 0:
                    die(f"{stream}/{condition}/fold {fold}: empty train or test side")
                D_train = D[train_idx]
                train_ids = [pids[i] for i in train_idx]
                test_ids = [pids[i] for i in test_idx]

                u12, _ = estimate_direction(D_train, cfg, STAGE)
                rho12, _ = estimate_scale(D_train, u12, cfg, STAGE)

                readout, model_path, model_sha = get_readout(stream, fold)
                if readout["scale_"].shape[0] != H_ref.shape[1]:
                    die(f"{stream}/fold {fold}: readout expects "
                        f"{readout['scale_'].shape[0]}-dim input but the cached layer-{readout_layer} "
                        f"embedding is {H_ref.shape[1]}-dim -- the classifier was not trained on "
                        f"this layer's representation")
                w_dot_u12 = float(readout["w_eff"] @ u12)

                H_test = H_ref[test_idx]
                z_base = ad_logit(readout, H_test)
                p_base = ad_probability(readout, H_test)
                pred_base = ad_prediction(readout, H_test)

                for alpha in alphas:
                    H_tilde = H_test + alpha * rho12 * u12
                    z_steer = ad_logit(readout, H_tilde)
                    p_steer = ad_probability(readout, H_tilde)
                    pred_steer = ad_prediction(readout, H_tilde)
                    delta_z = z_steer - z_base
                    delta_p = p_steer - p_base

                    expected_delta_z = alpha * rho12 * w_dot_u12
                    abs_err = np.abs(delta_z - expected_delta_z)
                    n_analytic_checked += abs_err.size
                    n_analytic_failed += int((abs_err > atol).sum())

                    for j, pid in enumerate(test_ids):
                        rows.append({
                            "participant_id": pid, "partition": part["use"],
                            "diagnosis": diag_of[pid],
                            "stream": stream, "outer_fold": int(fold),
                            "condition": condition, "reference_condition": ref_condition,
                            "steering_layer": readout_layer, "readout_layer": readout_layer,
                            "analysis_role": ANALYSIS_ROLE,
                            "direction_source": DIRECTION_SOURCE,
                            "direction_definition": (
                                f"mean_outer_train [h_{readout_layer}(do({condition})) - "
                                f"h_{readout_layer}({ref_condition})] at layer {readout_layer}, "
                                f"L2-normalised, injected directly at layer {readout_layer} "
                                f"with no encoder block replayed"),
                            "direction_estimated_on": dcfg["estimated_on"],
                            "alpha": alpha, "alpha_band": alpha_band_of(cfg, alpha),
                            "steering_scale_rho_12": rho12,
                            "w_eff_dot_u12": w_dot_u12,
                            "model_path": model_path, "model_sha256": model_sha,
                            "coordinate_system": cfg["readout"]["coordinate_system"],
                            "z_ad_baseline": float(z_base[j]), "z_ad_steered": float(z_steer[j]),
                            "delta_z_ad": float(delta_z[j]),
                            "p_ad_baseline": float(p_base[j]), "p_ad_steered": float(p_steer[j]),
                            "delta_p_ad": float(delta_p[j]),
                            "pred_baseline": int(pred_base[j]), "pred_steered": int(pred_steer[j]),
                            "prediction_flip": bool(pred_base[j] != pred_steer[j]),
                            "expected_delta_z_ad_analytic": float(expected_delta_z),
                            "analytic_identity_abs_error": float(abs_err[j]),
                            "analytic_identity_atol": atol,
                            "analytic_identity_passed": bool(abs_err[j] <= atol),
                            "n_train": int(train_idx.size), "n_test": int(test_idx.size),
                            "train_id_sha256": id_digest(train_ids),
                        })

    result = pd.DataFrame(rows)
    out_path = resolve(out["step9_dir"]) / "exp3b_direct_layer12_control.csv"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    result.to_csv(out_path, index=False)

    write_json(str(resolve(out["step9_dir"]) / "step9_direct_layer12_control_run_metadata.json"), {
        "step": "step9_direct_layer12_control",
        "partition": part["use"], "final_test_used": False,
        "steering_layer": readout_layer, "readout_layer": readout_layer,
        "no_encoder_block_replayed": True,
        "never_promoted_over_primary": True,
        "primary_steering_layer": primary_k,
        "n_rows": len(result), "n_streams": len(streams), "n_conditions": len(conditions),
        "n_folds": len(folds), "alphas": alphas,
        "analytic_identity_atol": atol,
        "n_analytic_identity_checked": n_analytic_checked,
        "n_analytic_identity_failed": n_analytic_failed,
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(),
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    })

    print(f"\n  {out_path}  ({len(result)} rows)")
    if n_analytic_failed:
        print(f"\n[step9{STAGE}] FAILED -- {n_analytic_failed}/{n_analytic_checked} rows violate "
              f"the linear identity Delta_AD == alpha * rho_12 * (w_eff . u_12) to atol "
              f"{atol:.1e}. The readout is supposed to be affine; do not trust this table "
              f"until this is debugged.", file=sys.stderr)
        return 1

    print(f"\n[step9{STAGE}] OK -- {len(result)} rows, {len(streams)} streams x "
          f"{len(conditions)} conditions x {len(folds)} folds x {len(alphas)} alphas; "
          f"direction/scale estimated on outer-train only, scored on outer-test only; "
          f"linear identity held for all {n_analytic_checked} rows to atol {atol:.1e}.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
