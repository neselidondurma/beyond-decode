#!/usr/bin/env python3
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import fail as _step9_fail  # noqa: E402
from step9_steering import apply_exp_control, load_config, load_readout, resolve  # noqa: E402

STAGE = "geom"

NEAR_ZERO_ABS_TOL = 1.0e-8
NEAR_ZERO_RELATIVE_TOL_OF_MEDIAN = 1.0e-3

IDENTITY_ATOL = 1.0e-5


def fail(msg):
    _step9_fail(STAGE, msg)


def near_zero_mask(norms):
    norms = np.asarray(norms, dtype=np.float64)
    finite = norms[np.isfinite(norms)]
    median = float(np.median(finite)) if finite.size else 0.0
    floor = max(NEAR_ZERO_ABS_TOL, NEAR_ZERO_RELATIVE_TOL_OF_MEDIAN * median)
    return norms > floor, floor, median


def rowwise_cosine(D, w, valid):
    D = np.asarray(D, dtype=np.float64)
    w = np.asarray(w, dtype=np.float64)
    nw = float(np.linalg.norm(w))
    norms = np.linalg.norm(D, axis=1)
    out = np.full(D.shape[0], np.nan, dtype=np.float64)
    ok = (norms > 0) & np.asarray(valid, dtype=bool)
    if nw > 0:
        out[ok] = (D[ok] @ w) / (norms[ok] * nw)
    return out


def geometry_for_shard(stream, fold, cfg, readout_index, subject_delta_z):
    out = cfg["outputs"]
    primary_k = int(cfg["steering"]["layer_k"])

    qc_path = resolve(out["shard_qc_pattern"].format(stream=stream, outer_fold=fold))
    pooled_path = resolve(out["shard_pooled_pattern"].format(stream=stream, outer_fold=fold))
    if not qc_path.exists() or not pooled_path.exists():
        fail(f"{stream}/fold {fold}: missing {qc_path} or {pooled_path}")

    qc = pd.read_csv(qc_path)
    qc["backbone"] = cfg["backbone"]
    n_before = len(qc)
    qc = qc.merge(subject_delta_z, on=["row_id", "stream", "outer_fold"], how="left")
    if len(qc) != n_before:
        fail(f"{stream}/fold {fold}: delta_z_ad merge changed row count "
             f"{n_before} -> {len(qc)} -- join key is not unique")
    with np.load(pooled_path, allow_pickle=False) as z:
        pooled = np.asarray(z["pooled_vectors"])
        row_id = np.asarray(z["row_id"])
    if len(qc) != pooled.shape[0] or not np.array_equal(qc["row_id"].to_numpy(), row_id):
        fail(f"{stream}/fold {fold}: qc rows and pooled vectors disagree on row_id order")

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
    scale = readout["scale_"]
    coef_ad = readout["coef_ad"]

    base_mask = (qc["direction_source"] == "none_baseline") & (qc["steering_layer"] == primary_k)
    base_rows = qc[base_mask]
    dup = base_rows.groupby("participant_id").size()
    if (dup != 1).any():
        fail(f"{stream}/fold {fold}: {int((dup != 1).sum())} participant(s) have != 1 "
             f"baseline row at steering layer {primary_k}")
    base_by_pid = {pid: pooled[i] for pid, i in
                   zip(base_rows["participant_id"], base_rows.index)}

    steer_mask = (qc["direction_source"] == "nuisance") & (qc["status"] == "ok")
    steer = qc[steer_mask].copy()
    missing = set(steer["participant_id"]) - set(base_by_pid)
    if missing:
        fail(f"{stream}/fold {fold}: {len(missing)} participant(s) have steering rows "
             f"but no baseline row: {sorted(missing)[:5]}")

    H_base = np.stack([base_by_pid[pid] for pid in steer["participant_id"]]).astype(np.float64)
    H_steer = pooled[steer.index.to_numpy()].astype(np.float64)
    D = H_steer - H_base

    d_norm = np.linalg.norm(D, axis=1)
    defined, floor, median_norm = near_zero_mask(d_norm)

    D_std = D / scale
    cos_std = rowwise_cosine(D_std, coef_ad, valid=defined)
    d_norm_std = np.linalg.norm(D_std, axis=1)

    w_norm = float(np.linalg.norm(coef_ad))
    delta_z_ad = steer["delta_z_ad"].to_numpy(dtype=np.float64)
    delta_m_ad = delta_z_ad / w_norm

    coef_dot_d_std = D_std @ coef_ad
    delta_z_identity_error = np.abs(delta_z_ad - coef_dot_d_std)
    delta_m_identity_error = np.abs(delta_m_ad - d_norm_std * cos_std)

    result = steer[[
        "backbone", "row_id", "participant_id", "partition", "diagnosis", "diagnosis_display",
        "stream", "outer_fold", "condition", "reference_condition",
        "steering_layer", "readout_layer", "analysis_role",
        "direction_definition", "direction_estimated_on", "alpha", "alpha_band",
        "model_path",
    ]].copy()
    result["intervention_type"] = "representation"
    result["d_norm"] = d_norm
    result["d_norm_standardized"] = d_norm_std
    result["shift_norm_std"] = d_norm_std
    result["cosine_standardized"] = cos_std
    result["cosine_ad_std"] = cos_std
    result["w_norm"] = w_norm
    result["delta_z_ad"] = delta_z_ad
    result["delta_m_ad"] = delta_m_ad
    result["delta_z_identity_error"] = delta_z_identity_error
    result["delta_m_identity_error"] = delta_m_identity_error
    result["near_zero_floor"] = floor
    result["median_d_norm"] = median_norm
    result["coordinate_system"] = "standardized_feature_space"
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step9_exp3b.yaml")
    args = parser.parse_args()

    cfg = apply_exp_control(load_config(resolve(args.config)))
    out = cfg["outputs"]

    readout_index = pd.read_csv(resolve(out["readout_index_csv"]))
    units = readout_index[["stream", "outer_fold"]].drop_duplicates().itertuples(index=False)

    subject_delta_z = pd.read_csv(resolve(out["subject_csv"]))[
        ["row_id", "stream", "outer_fold", "delta_z_ad"]]

    started = time.time()
    frames = []
    for stream, fold in units:
        t0 = time.time()
        frames.append(geometry_for_shard(stream, int(fold), cfg, readout_index, subject_delta_z))
        print(f"{stream}/fold {fold}: {len(frames[-1])} rows in {time.time() - t0:.1f}s")

    df = pd.concat(frames, ignore_index=True)

    max_dz_err = float(np.nanmax(df["delta_z_identity_error"].to_numpy()))
    max_dm_err = float(np.nanmax(df["delta_m_identity_error"].to_numpy()))
    print(f"identity checks: max delta_z_identity_error = {max_dz_err:.3e}, "
          f"max delta_m_identity_error = {max_dm_err:.3e} (tol {IDENTITY_ATOL:.1e})")
    if max_dz_err > IDENTITY_ATOL or max_dm_err > IDENTITY_ATOL:
        fail(f"identity error exceeds tolerance {IDENTITY_ATOL:.1e}: "
             f"max delta_z_identity_error = {max_dz_err:.3e}, "
             f"max delta_m_identity_error = {max_dm_err:.3e}. This is a "
             f"coordinate-system error, not a result -- investigate before "
             f"reporting anything.")

    out_path = resolve(out["step9_dir"]) / "exp3b_subject_geometry.csv"
    df.to_csv(out_path, index=False)

    print()
    print(f"{out_path}: {len(df)} rows in {time.time() - started:.1f}s total")


if __name__ == "__main__":
    main()
