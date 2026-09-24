#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import (ad_logit, ad_prediction, ad_probability,        # noqa: E402
                            apply_exp_control, estimate_direction,
                            estimate_scale, fail, git_commit, load_config,
                            load_layer_embedding, load_readout, resolve,
                            sha256_of, write_json)

STAGE = "d"


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def score_shard(stream, fold, cfg, readout_index):
    out = cfg["outputs"]

    qc_path = Path(str(resolve(out["shard_qc_pattern"])).format(
        stream=stream, outer_fold=fold))
    pooled_path = Path(str(resolve(out["shard_pooled_pattern"])).format(
        stream=stream, outer_fold=fold))
    if not qc_path.exists() or not pooled_path.exists():
        die(f"{stream}/fold {fold}: missing {qc_path} or {pooled_path} -- 9c must "
            f"have completed this shard first")

    qc = pd.read_csv(qc_path)
    with np.load(pooled_path, allow_pickle=False) as z:
        pooled = np.asarray(z["pooled_vectors"], dtype=np.float64)
        row_id = np.asarray(z["row_id"])
    if len(qc) != pooled.shape[0]:
        die(f"{qc_path}: {len(qc)} qc rows but {pooled_path} has {pooled.shape[0]} "
            f"pooled vectors")
    if not np.array_equal(qc["row_id"].to_numpy(), row_id):
        die(f"{qc_path}/{pooled_path}: row_id order disagrees between the qc table "
            f"and the pooled vectors -- 'pooled_row_index' can no longer be trusted "
            f"to index into pooled_vectors")
    if not (qc["pooled_row_index"].to_numpy() == np.arange(len(qc))).all():
        die(f"{qc_path}: 'pooled_row_index' is not a plain 0..n-1 range in file order")

    model_paths = qc["model_path"].unique()
    model_shas = qc["model_sha256"].unique()
    if len(model_paths) != 1 or len(model_shas) != 1:
        die(f"{stream}/fold {fold}: qc rows disagree on model_path/model_sha256")
    model_path, model_sha = model_paths[0], model_shas[0]

    rrow = readout_index[(readout_index["stream"] == stream)
                        & (readout_index["outer_fold"] == fold)]
    if len(rrow) != 1:
        die(f"{stream}/fold {fold}: {len(rrow)} readout_index row(s), expected 1")
    rrow = rrow.iloc[0]
    if str(rrow["model_path"]) != str(model_path) or str(rrow["sha256"]) != str(model_sha):
        die(f"{stream}/fold {fold}: qc rows point at {model_path} ({model_sha[:12]}) but "
            f"step9_readout_index.csv says {rrow['model_path']} ({str(rrow['sha256'])[:12]})")

    readout = load_readout(model_path, cfg, STAGE)
    if cfg["readout"].get("verify_sha256", True):
        actual_sha = sha256_of(model_path)
        if actual_sha != str(model_sha):
            die(f"{model_path}: sha256 on disk ({actual_sha[:12]}) no longer matches "
                f"the shard's recorded model_sha256 ({str(model_sha)[:12]}) -- the "
                f"frozen model file changed since 9c ran")

    z_ad = ad_logit(readout, pooled)
    p_ad = ad_probability(readout, pooled)
    pred = ad_prediction(readout, pooled)

    scored = qc.copy()
    scored["z_ad"] = z_ad
    scored["p_ad"] = p_ad
    scored["pred"] = pred
    scored["w_eff_norm"] = readout["w_eff_norm"]
    return scored, readout, pooled


def attach_baseline(scored, cfg):
    primary_k = int(cfg["steering"]["layer_k"])
    base = scored[(scored["direction_source"] == "none_baseline")
                 & (scored["steering_layer"] == primary_k)]
    dup = base.groupby("participant_id").size()
    if (dup != 1).any():
        die(f"{int((dup != 1).sum())} participant(s) have != 1 baseline row at "
            f"the primary steering layer ({primary_k}): "
            f"{list(dup[dup != 1].index[:5])}")
    base_by_pid = base.set_index("participant_id")[["z_ad", "p_ad", "pred"]]
    base_by_pid.columns = ["z_ad_baseline", "p_ad_baseline", "pred_baseline"]

    missing = set(scored["participant_id"]) - set(base_by_pid.index)
    if missing:
        die(f"{len(missing)} participant(s) have steering rows but no baseline row: "
            f"{sorted(missing)[:5]}")

    merged = scored.merge(base_by_pid, left_on="participant_id", right_index=True,
                          how="left", validate="many_to_one")
    merged["z_ad_steered"] = merged["z_ad"]
    merged["p_ad_steered"] = merged["p_ad"]
    merged["pred_steered"] = merged["pred"]
    merged["delta_z_ad"] = merged["z_ad_steered"] - merged["z_ad_baseline"]
    merged["delta_p_ad"] = merged["p_ad_steered"] - merged["p_ad_baseline"]
    merged["prediction_flip"] = (merged["pred_steered"] != merged["pred_baseline"])
    return merged


SUBJECT_COLUMNS = [
    "backbone", "row_id",
    "participant_id", "partition", "outer_fold", "diagnosis", "diagnosis_display",
    "stream", "condition", "reference_condition", "steering_layer", "readout_layer",
    "analysis_role", "direction_definition", "direction_estimated_on",
    "direction_source", "direction_draw", "direction_seed",
    "steering_scale_s_k", "alpha", "alpha_band",
    "ad_orientation_sign", "model_path", "coordinate_system",
    "z_ad_baseline", "z_ad_steered", "delta_z_ad",
    "p_ad_baseline", "p_ad_steered", "delta_p_ad",
    "pred_baseline", "pred_steered", "prediction_flip",
    "perturbation_norm", "relative_perturbation_layer_k",
    "hidden_norm_layer_k", "hidden_norm_layer_readout_baseline",
    "hidden_norm_layer_readout_steered",
    "projection_on_u_layer_k_before", "projection_on_u_layer_k_after",
    "projection_on_u_readout_before", "projection_on_u_readout_after",
    "n_pooled_segments", "n_processing_windows", "total_valid_hubert_frames",
    "zero_steering_ok", "qc_flags", "status",
]

ACTIVATION_QC_COLUMNS = [
    "backbone", "row_id",
    "participant_id", "stream", "outer_fold", "diagnosis", "condition",
    "steering_layer", "direction_source", "direction_draw", "direction_seed",
    "analysis_role", "alpha",
    "steering_scale_s_k", "perturbation_norm", "relative_perturbation_layer_k",
    "hidden_norm_layer_k", "hidden_norm_layer_readout_baseline",
    "hidden_norm_layer_readout_steered", "relative_change_layer_readout",
    "qc_flags", "zero_steering_ok",
]


def finalize_subject_like(frame, cfg):
    out = frame.rename(columns={
        "projection_on_u_layer_k_after_expected": "projection_on_u_layer_k_after",
    }).copy()
    for col in SUBJECT_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    return out[SUBJECT_COLUMNS]


def same_layer_direction(stream, fold, condition, cfg, displacement_index, stage=""):
    st = cfg["steering"]
    primary_k = int(st["layer_k"])
    npz_path = Path(str(resolve(cfg["outputs"]["directions_pattern"]))
                    .format(stream=stream, outer_fold=int(fold), condition=condition,
                            k=primary_k))
    with np.load(npz_path, allow_pickle=False) as z:
        train_ids = [str(p) for p in z["train_participant_ids"]]
    disp = displacement_index[(displacement_index["stream"] == stream)
                              & (displacement_index["condition"] == condition)
                              & (displacement_index.get("steering_layer", primary_k) == primary_k)
                              & (displacement_index["participant_id"].isin(train_ids))]
    if len(disp) != len(train_ids):
        fail(stage, f"{stream}/fold {fold}/{condition}: {len(disp)} displacement rows for "
                    f"{len(train_ids)} outer-train ids -- cannot re-derive the same-layer "
                    f"direction 9c used")
    H_ref = np.stack([load_layer_embedding(p, st["readout_layer"], cfg, stage)
                      for p in disp["reference_feature_path"]]).astype(np.float64)
    H_int = np.stack([load_layer_embedding(p, st["readout_layer"], cfg, stage)
                      for p in disp["intervened_feature_path"]]).astype(np.float64)
    D = H_int - H_ref
    u12, _ = estimate_direction(D, cfg, stage)
    s12, _ = estimate_scale(D, u12, cfg, stage)
    return u12, s12


def build_sanity_checks(all_scored, readouts_by_unit, cfg, displacement_index):
    ctrl = cfg["controls"]
    rows = []

    zero = all_scored[(all_scored["direction_source"] == "nuisance")
                      & (all_scored["alpha"] == 0.0)]
    for r in zero.itertuples():
        z_err = abs(float(r.z_ad_steered) - float(r.z_ad_baseline))
        p_err = abs(float(r.p_ad_steered) - float(r.p_ad_baseline))
        rows.append({
            "check": "zero_steering_reproduces_baseline",
            "participant_id": r.participant_id, "stream": r.stream,
            "outer_fold": r.outer_fold, "condition": r.condition,
            "expected": 0.0, "observed": z_err, "observed_secondary": p_err,
            "atol": float(ctrl["zero_steering"]["atol"]),
            "passed": bool(z_err <= float(ctrl["zero_steering"]["atol"])
                         and bool(r.zero_steering_ok)),
            "note": "z_ad and p_ad at alpha=0 vs this participant's baseline row; "
                    "zero_steering_ok is 9c's own comparison against the cached "
                    "Step 4 .npz feature",
        })

    same = all_scored[all_scored["direction_source"] == "nuisance_same_layer"]
    same_cfg = ctrl["same_layer_linear_identity"]
    atol = float(same_cfg["atol"])
    u12_cache = {}
    for (stream, fold), grp in same.groupby(["stream", "outer_fold"]):
        readout = readouts_by_unit[(stream, int(fold))]
        w_eff = readout["w_eff"]
        for condition, cgrp in grp.groupby("condition"):
            key = (stream, int(fold), condition)
            if key not in u12_cache:
                u12_cache[key] = same_layer_direction(stream, fold, condition, cfg,
                                                      displacement_index, STAGE)
            u12, s12 = u12_cache[key]
            for r in cgrp.itertuples():
                if abs(float(r.steering_scale_s_k) - s12) > 1e-6 * max(1.0, abs(s12)):
                    fail(STAGE, f"{stream}/fold {fold}/{condition}: 9c's recorded "
                                f"steering_scale_s_k ({r.steering_scale_s_k}) does not match "
                                f"the re-derived s_12 ({s12}) -- the same-layer direction has "
                                f"drifted between 9c and 9d")
                expected = float(r.alpha) * s12 * float(w_eff @ u12)
                observed = float(r.delta_z_ad)
                rows.append({
                    "check": "same_layer_linear_identity",
                    "participant_id": r.participant_id, "stream": stream,
                    "outer_fold": int(fold), "condition": r.condition,
                    "expected": expected, "observed": observed,
                    "observed_secondary": float("nan"),
                    "atol": atol, "passed": bool(abs(observed - expected) <= atol),
                    "note": "sanity_check_not_evidence -- delta z = alpha * s_12 * "
                            "w_eff . u_12 by construction, not a Step 9B result "
                            "",
                })

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    args = ap.parse_args()

    cfg = apply_exp_control(load_config(resolve(args.config)))
    out, part = cfg["outputs"], cfg["partition"]

    steering_index = read_csv(out["steering_index_csv"], "9a")
    readout_index = read_csv(out["readout_index_csv"], "9a")
    displacement_index = read_csv(out["displacement_index_csv"], "9a")
    units = steering_index[["stream", "outer_fold"]].drop_duplicates() \
        .sort_values(["stream", "outer_fold"]).values.tolist()
    expected_units = int(cfg["sharding"]["expected_units"])
    if len(units) != expected_units:
        die(f"steering index names {len(units)} (stream, outer_fold) units, "
            f"expected {expected_units}")

    backbone = cfg.get("backbone")
    if not backbone:
        die("config has no top-level 'backbone' field -- add one (see "
            "config/step9_exp3b_wav2vec2.yaml for the convention) so every row can be "
            "traced back to which backbone produced it")

    all_scored_frames, readouts_by_unit = [], {}
    for stream, fold in units:
        fold = int(fold)
        scored, readout, _pooled = score_shard(stream, fold, cfg, readout_index)
        merged = attach_baseline(scored, cfg)
        if "partition" in merged.columns and (merged["partition"] == part["forbidden"]).any():
            die(f"{stream}/fold {fold}: {part['forbidden']} rows reached 9d")
        all_scored_frames.append(merged)
        readouts_by_unit[(stream, fold)] = readout
        print(f"  {stream:5s} fold {fold}: {len(merged)} rows scored through "
              f"{Path(readout['path']).name}")

    all_scored = pd.concat(all_scored_frames, ignore_index=True)
    all_scored["backbone"] = backbone

    subject = finalize_subject_like(
        all_scored[all_scored["direction_source"] == "nuisance"], cfg)
    controls = finalize_subject_like(
        all_scored[all_scored["direction_source"].isin(
            ["random", "shuffled", "random_orthogonal"])], cfg)
    sanity = build_sanity_checks(all_scored, readouts_by_unit, cfg, displacement_index)
    for col in ACTIVATION_QC_COLUMNS:
        if col not in all_scored.columns:
            all_scored[col] = np.nan
    activation_qc = all_scored[ACTIVATION_QC_COLUMNS].copy()

    n_zero_fail = int((~sanity[sanity["check"] == "zero_steering_reproduces_baseline"]
                       ["passed"]).sum())
    n_same_layer_fail = int((~sanity[sanity["check"] == "same_layer_linear_identity"]
                             ["passed"]).sum())

    resolve(out["step9_dir"]).mkdir(parents=True, exist_ok=True)
    subject_path, controls_path = resolve(out["subject_csv"]), resolve(out["controls_csv"])
    if n_zero_fail or n_same_layer_fail:
        for p in (subject_path, controls_path):
            p.unlink(missing_ok=True)
    else:
        subject.to_csv(subject_path, index=False)
        controls.to_csv(controls_path, index=False)
    sanity.to_csv(resolve(out["sanity_checks_csv"]), index=False)
    activation_qc.to_csv(resolve(out["activation_qc_csv"]), index=False)

    write_json(str(resolve(out["step9_dir"]) / "step9d_run_metadata.json"), {
        "step": "step9d", "partition": part["use"], "final_test_used": False,
        "n_units": len(units), "n_scored_rows": int(len(all_scored)),
        "n_subject_rows": int(len(subject)), "n_control_rows": int(len(controls)),
        "n_zero_steering_failures": n_zero_fail,
        "n_same_layer_identity_failures": n_same_layer_fail,
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(),
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
    })

    print(f"\n  {out['subject_csv']}  ({len(subject)} rows)")
    print(f"  {out['controls_csv']}  ({len(controls)} rows)")
    print(f"  {out['sanity_checks_csv']}  ({len(sanity)} rows)")
    print(f"  {out['activation_qc_csv']}  ({len(activation_qc)} rows)")

    if n_zero_fail or n_same_layer_fail:
        print(f"\n[step9d] FAILED sanity checks -- {n_zero_fail} zero-steering, "
              f"{n_same_layer_fail} same-layer-identity. Do not trust any Step 9B "
              f"result until these are debugged (section 12, section 3 of "
              f"mcp/step9.md).", file=sys.stderr)
        return 1

    print(f"\n[step9d] OK -- {len(units)} units, {len(all_scored)} rows scored through "
          f"their own fold's frozen readout; zero-steering and same-layer identity "
          f"both hold to tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
