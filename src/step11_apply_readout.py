#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import (ad_logit, ad_prediction, ad_probability,   # noqa: E402
                            estimate_direction, estimate_scale,
                            load_layer_embedding, load_readout)
from step11_common import fail, git_commit, load_config, resolve, sha256_of, write_json  # noqa: E402

STAGE = "h"


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def score_shard(stream, cfg):
    out, fm = cfg["outputs"], cfg["final_models"]
    qc_path = resolve(Path(str(out["shard_qc_pattern"]).format(stream=stream)))
    pooled_path = resolve(Path(str(out["shard_pooled_pattern"]).format(stream=stream)))
    if not qc_path.exists() or not pooled_path.exists():
        die(f"{stream}: missing {qc_path} or {pooled_path} -- 11g must have completed "
            f"this shard first")

    qc = pd.read_csv(qc_path)
    with np.load(pooled_path, allow_pickle=False) as z:
        pooled = np.asarray(z["pooled_vectors"], dtype=np.float64)
        row_id = np.asarray(z["row_id"])
    if len(qc) != pooled.shape[0]:
        die(f"{qc_path}: {len(qc)} qc rows but {pooled_path} has {pooled.shape[0]} "
            f"pooled vectors")
    if not np.array_equal(qc["row_id"].to_numpy(), row_id):
        die(f"{qc_path}/{pooled_path}: row_id order disagrees between the qc table and "
            f"the pooled vectors -- 'pooled_row_index' can no longer be trusted to index "
            f"into pooled_vectors")
    if not (qc["pooled_row_index"].to_numpy() == np.arange(len(qc))).all():
        die(f"{qc_path}: 'pooled_row_index' is not a plain 0..n-1 range in file order")

    model_paths = qc["model_path"].unique()
    model_shas = qc["model_sha256"].unique()
    if len(model_paths) != 1 or len(model_shas) != 1:
        die(f"{stream}: qc rows disagree on model_path/model_sha256")
    model_path, model_sha = model_paths[0], model_shas[0]

    models_out = fm["outputs"]
    expected_path = str(Path(str(models_out["ad_path_pattern"]).format(
        models_dir=models_out["models_dir"], stream=stream)))
    if str(model_path) != expected_path:
        die(f"{stream}: qc rows point at {model_path}, expected {expected_path} "
            f"(11b's final AD readout for this stream)")

    readout = load_readout(model_path, cfg, STAGE)
    if cfg["readout"].get("verify_sha256", True):
        actual_sha = sha256_of(model_path)
        if actual_sha != str(model_sha):
            die(f"{model_path}: sha256 on disk ({actual_sha[:12]}) no longer matches the "
                f"shard's recorded model_sha256 ({str(model_sha)[:12]}) -- the frozen "
                f"model file changed since 11g ran")

    z_ad = ad_logit(readout, pooled)
    p_ad = ad_probability(readout, pooled)
    pred = ad_prediction(readout, pooled)

    scored = qc.copy()
    scored["z_ad"] = z_ad
    scored["p_ad"] = p_ad
    scored["pred"] = pred
    scored["w_eff_norm"] = readout["w_eff_norm"]
    return scored, readout


def attach_baseline(scored):
    base = scored[scored["direction_source"] == "none_baseline"]
    dup = base.groupby("participant_id").size()
    if (dup != 1).any():
        die(f"{int((dup != 1).sum())} participant(s) have != 1 baseline row: "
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
    "participant_id", "partition", "diagnosis", "diagnosis_display",
    "stream", "condition", "reference_condition", "steering_layer", "readout_layer",
    "analysis_role", "direction_source", "direction_draw", "steering_scale_s_k",
    "alpha", "alpha_band", "ad_orientation_sign", "model_path", "coordinate_system",
    "z_ad_baseline", "z_ad_steered", "delta_z_ad",
    "p_ad_baseline", "p_ad_steered", "delta_p_ad",
    "pred_baseline", "pred_steered", "prediction_flip",
    "perturbation_norm", "relative_perturbation_layer_k",
    "hidden_norm_layer_k", "hidden_norm_layer_readout_baseline",
    "hidden_norm_layer_readout_steered",
    "projection_on_u_layer_k_before", "projection_on_u_layer_readout_before",
    "projection_on_u_layer_readout_after",
    "n_pooled_segments", "n_processing_windows", "total_valid_hubert_frames",
    "zero_steering_ok", "qc_flags", "status",
]

ACTIVATION_QC_COLUMNS = [
    "participant_id", "stream", "diagnosis", "condition",
    "direction_source", "direction_draw", "analysis_role", "alpha",
    "steering_scale_s_k", "perturbation_norm", "relative_perturbation_layer_k",
    "hidden_norm_layer_k", "hidden_norm_layer_readout_baseline",
    "hidden_norm_layer_readout_steered", "relative_change_layer_readout",
    "qc_flags", "zero_steering_ok",
]


def finalize_subject_like(frame):
    out = frame.copy()
    for col in SUBJECT_COLUMNS:
        if col not in out.columns:
            out[col] = np.nan
    return out[SUBJECT_COLUMNS]


def dev_direction_at_layer(stream, condition, layer, cfg, folds, man, part):
    dev = folds[folds["partition"] == part["fit_on"]]
    dev_participants = sorted(dev["participant_id"])
    man_dev = man[(man["partition"] == part["fit_on"]) & (man["stream"] == stream)]

    def feature_path(pid, cond):
        sub = man_dev[(man_dev["participant_id"] == pid) & (man_dev["condition"] == cond)]
        if len(sub) != 1:
            die(f"{len(sub)} manifest row(s) for DEV {pid}/{stream}/{cond}, expected 1")
        return sub.iloc[0]["feature_path"]

    H_ref = np.stack([load_layer_embedding(feature_path(p, cfg["reference_condition"]),
                                           layer, cfg, STAGE) for p in dev_participants])
    H_int = np.stack([load_layer_embedding(feature_path(p, condition), layer, cfg, STAGE)
                      for p in dev_participants])
    D = H_int - H_ref
    u, _ = estimate_direction(D, cfg, STAGE)
    s, _ = estimate_scale(D, u, cfg, STAGE)
    return u, s


def build_sanity_checks(all_scored, readouts_by_stream, cfg, folds, man):
    ctrl, part = cfg["controls"], cfg["partition"]
    readout_layer = int(cfg["steering"]["readout_layer"])
    rows = []

    zero = all_scored[(all_scored["direction_source"] == "nuisance") & (all_scored["alpha"] == 0.0)]
    for r in zero.itertuples():
        z_err = abs(float(r.z_ad_steered) - float(r.z_ad_baseline))
        p_err = abs(float(r.p_ad_steered) - float(r.p_ad_baseline))
        rows.append({
            "check": "zero_steering_reproduces_baseline", "participant_id": r.participant_id,
            "stream": r.stream, "condition": r.condition, "expected": 0.0, "observed": z_err,
            "observed_secondary": p_err, "atol": float(ctrl["zero_steering"]["atol"]),
            "passed": bool(z_err <= float(ctrl["zero_steering"]["atol"])
                         and bool(r.zero_steering_ok)),
            "note": "z_ad and p_ad at alpha=0 vs this participant's baseline row; "
                    "zero_steering_ok is 11g's own comparison against the cached "
                    "Step 4 .npz feature",
        })

    same = all_scored[all_scored["direction_source"] == "nuisance_same_layer"]
    same_cfg = ctrl["same_layer_linear_identity"]
    atol = float(same_cfg["atol"])
    u12_cache = {}
    for stream, grp in same.groupby("stream"):
        readout = readouts_by_stream[stream]
        w_eff = readout["w_eff"]
        for condition, cgrp in grp.groupby("condition"):
            key = (stream, condition)
            if key not in u12_cache:
                u12_cache[key] = dev_direction_at_layer(stream, condition, readout_layer,
                                                        cfg, folds, man, part)
            u12, s12 = u12_cache[key]
            for r in cgrp.itertuples():
                if abs(float(r.steering_scale_s_k) - s12) > 1e-6 * max(1.0, abs(s12)):
                    fail(STAGE, f"{stream}/{condition}: 11g's recorded steering_scale_s_k "
                                f"({r.steering_scale_s_k}) does not match the re-derived s_12 "
                                f"({s12}) -- the same-layer direction has drifted between "
                                f"11g and 11h")
                expected = float(r.alpha) * s12 * float(w_eff @ u12)
                observed = float(r.delta_z_ad)
                rows.append({
                    "check": "same_layer_linear_identity", "participant_id": r.participant_id,
                    "stream": stream, "condition": r.condition, "expected": expected,
                    "observed": observed, "observed_secondary": float("nan"), "atol": atol,
                    "passed": bool(abs(observed - expected) <= atol),
                    "note": "sanity_check_not_evidence -- delta z = alpha * s_12 * w_eff . u_12 "
                            "by construction, not an Experiment 3B result",
                })

    return pd.DataFrame(rows)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    out, part, inp = cfg["outputs"], cfg["partition"], cfg["input"]
    streams = sorted(cfg["streams"])

    all_scored_frames, readouts_by_stream = [], {}
    for stream in streams:
        scored, readout = score_shard(stream, cfg)
        merged = attach_baseline(scored)
        if (merged["partition"] != part["evaluate_on"]).any():
            die(f"{stream}: non-{part['evaluate_on']} rows reached 11h")
        all_scored_frames.append(merged)
        readouts_by_stream[stream] = readout
        print(f"  {stream:5s}: {len(merged)} rows scored through {Path(readout['path']).name}")

    all_scored = pd.concat(all_scored_frames, ignore_index=True)

    subject = finalize_subject_like(all_scored[all_scored["direction_source"] == "nuisance"])
    controls = finalize_subject_like(
        all_scored[all_scored["direction_source"].isin(["random", "shuffled"])])
    folds = read_csv(inp["folds_csv"], "Step 2")
    man = read_csv(inp["feature_manifest_csv"], "Step 4")
    sanity = build_sanity_checks(all_scored, readouts_by_stream, cfg, folds, man)
    activation_qc = all_scored[ACTIVATION_QC_COLUMNS].copy()

    resolve(out["subject_csv"]).parent.mkdir(parents=True, exist_ok=True)
    subject.to_csv(resolve(out["subject_csv"]), index=False)
    controls.to_csv(resolve(out["controls_csv"]), index=False)
    sanity.to_csv(resolve(out["sanity_checks_csv"]), index=False)
    activation_qc.to_csv(resolve(out["activation_qc_csv"]), index=False)

    n_zero_fail = int((~sanity[sanity["check"] == "zero_steering_reproduces_baseline"]
                       ["passed"]).sum())
    n_same_layer_fail = int((~sanity[sanity["check"] == "same_layer_linear_identity"]
                             ["passed"]).sum())

    write_json(Path(out["step11_dir"]) / "step11h_run_metadata.json", {
        "step": "step11h", "partition": part["evaluate_on"], "final_test_used": True,
        "n_streams": len(streams), "n_scored_rows": int(len(all_scored)),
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
        print(f"\n[step11h] FAILED sanity checks -- {n_zero_fail} zero-steering, "
              f"{n_same_layer_fail} same-layer-identity. Do not trust any Experiment 3B "
              f"test result until these are debugged.", file=sys.stderr)
        return 1

    print(f"\n[step11h] OK -- {len(streams)} streams, {len(all_scored)} rows scored through "
          f"their stream's frozen final AD readout; zero-steering and same-layer identity "
          f"both hold to tolerance.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
