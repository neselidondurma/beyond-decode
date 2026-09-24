#!/usr/bin/env python3
import argparse
import json
from datetime import datetime, timezone

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from test_run_common import (backbones_of, die, load_registry, load_yaml,
                              resolve, sha256_of_text, warn, write_json,
                              write_text)

from cv_folds import stratified_folds                                # noqa: E402
from metric_specs import load_metric_spec                             # noqa: E402
from step9_steering import load_layer_embedding                       # noqa: E402
import exp_control                                                    # noqa: E402

STAGE = "1"


def build_inner_splits(fold_of_row, n_inner):
    fold_of_row = np.asarray(fold_of_row)
    return [(np.flatnonzero(fold_of_row != i), np.flatnonzero(fold_of_row == i))
            for i in range(n_inner)]


def select_readout_layer(bcfg):
    df = pd.read_csv(resolve(bcfg["probe_best_layer_csv"]))
    primary_stream = "FULL"
    rows = df[(df["stream"] == primary_stream) & (df["condition"] == "real")]
    if len(rows) != 1:
        die(STAGE, f"{bcfg['probe_best_layer_csv']}: expected exactly one "
                    f"stream=={primary_stream}, condition==real row, found {len(rows)}")
    row = rows.iloc[0]
    layer = int(row["layer"])
    mean_ba = float(row["mean"])
    fold_bas = [float(x) for x in str(row["fold_values"]).split(";")]

    ec = exp_control.load_exp_control(resolve(bcfg["exp_control_config"]))
    configured = int(ec["layers"]["readout_layer"])
    match = configured == layer
    if not match:
        warn(STAGE, f"{bcfg['exp_control_config']}: readout_layer={configured} "
                    f"disagrees with probe_best_layer.csv argmax={layer} for "
                    f"stream={primary_stream} -- probe_best_layer.csv is authoritative "
                    f"here")
    return {
        "readout_layer": layer,
        "selected_on": f"DEV outer-fold mean balanced_accuracy, stream={primary_stream}, "
                        f"argmax over all probed layers (results/hubert/step5*/probe_best_layer.csv)",
        "mean_outer_fold_ba": mean_ba,
        "fold_bas": fold_bas,
        "tie_break": "pandas idxmax order (first layer index on a tie)",
        "exp_control_configured_readout_layer": configured,
        "matches_exp_control": match,
    }, ec


def select_classifier_c(bcfg, registry, readout_layer):
    cv_cfg = load_yaml(registry["shared"]["cv_config"])
    models_cfg = load_yaml(registry["shared"]["models_config"])
    entry = models_cfg["models"]["classification"]
    if entry["class"] != "LogisticRegression":
        die(STAGE, f"{registry['shared']['models_config']} defines class "
                    f"'{entry['class']}', expected LogisticRegression")
    param_grid = {f"model__{k}": v for k, v in entry["params"].items()}

    folds = pd.read_csv(resolve(registry["shared"]["folds_csv"]))
    dev = folds[folds["partition"] == "DEV"].copy()
    tgt = registry["shared"]["target"]

    manifest = pd.read_csv(resolve(bcfg["feature_manifest_csv"]))
    manifest = manifest[manifest["partition"] == "DEV"]

    exp3b_cfg = load_yaml(bcfg["exp3b_config"])

    result = {}
    for stream in registry["shared"]["streams"]:
        rows = manifest[(manifest["stream"] == stream) & (manifest["condition"] == "ORIGINAL")]
        by_pid = {r["participant_id"]: r["feature_path"] for _, r in rows.iterrows()}
        participants = sorted(set(dev["participant_id"]) & set(by_pid))
        missing = sorted(set(dev["participant_id"]) - set(by_pid))
        if missing:
            die(STAGE, f"{bcfg['feature_manifest_csv']}: stream={stream} missing ORIGINAL "
                        f"feature rows for {len(missing)} DEV participant(s), e.g. {missing[:5]}")

        diagnosis_of = dict(zip(dev["participant_id"], dev[tgt["column"]]))
        X = np.stack([load_layer_embedding(by_pid[p], readout_layer, exp3b_cfg, STAGE)
                      for p in participants])
        y = np.array([tgt["positive_label_value"] if diagnosis_of[p] == tgt["positive_class"]
                      else tgt["negative_label_value"] for p in participants])

        subject_dicts = [{"subject_id": p, "diagnosis": diagnosis_of[p]} for p in participants]
        inner_assign = stratified_folds(subject_dicts, cv_cfg["n_inner"], cv_cfg["seed"],
                                        fold_key="inner_fold")
        inner_fold_of = {a["subject_id"]: a["inner_fold"] for a in inner_assign}
        fold_of_row = [inner_fold_of[p] for p in participants]

        scoring, _, primary = load_metric_spec(cv_cfg, "classification")
        pipeline = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression())])
        grid = GridSearchCV(pipeline, param_grid, cv=build_inner_splits(fold_of_row, cv_cfg["n_inner"]),
                            scoring=scoring, refit=primary, n_jobs=-1)
        grid.fit(X, y)

        result[stream] = {
            "n_train": len(participants),
            "selected_params": {k.replace("model__", ""): v for k, v in grid.best_params_.items()},
            "cv_primary_metric": primary,
            "cv_best_score": float(grid.best_score_),
            "n_inner": int(cv_cfg["n_inner"]),
            "cv_seed": int(cv_cfg["seed"]),
        }
    return result


def freeze_backbone(key, bcfg, registry, available):
    layer_info, ec = select_readout_layer(bcfg)
    readout_layer = layer_info["readout_layer"]
    classifier = select_classifier_c(bcfg, registry, readout_layer)

    exp3b_cfg = load_yaml(bcfg["exp3b_config"])
    steering_layer_k = int(ec["layers"]["steering_layer_k"][0]
                           if isinstance(ec["layers"]["steering_layer_k"], list)
                           else ec["layers"]["steering_layer_k"])
    alphas = [float(a) for a in exp3b_cfg["steering"]["alphas"]]
    reference_condition = ec["reference_condition"]
    active_conditions = exp_control.active_intervention_ids(ec)

    feat_cfg = load_yaml(bcfg["features_config"])
    model_block = feat_cfg.get("model", {})

    return {
        "backbone": key,
        "display_name": bcfg.get("display_name", key),
        "hf_checkpoint_id": model_block.get("hf_id"),
        "model_class": model_block.get("model_class"),
        "family": model_block.get("family", "wav2vec2_style"),
        "readout_layer": readout_layer,
        "readout_layer_selection": layer_info,
        "steering_layer_k": steering_layer_k,
        "n_hidden_states": int(exp3b_cfg["steering"]["n_hidden_states"]),
        "hidden_dim": int(exp3b_cfg["steering"]["hidden_dim"]),
        "alphas": alphas,
        "reference_condition": reference_condition,
        "active_conditions": active_conditions,
        "direction_estimator": exp3b_cfg["direction"]["estimator"],
        "scale_estimator": exp3b_cfg["steering"]["scale"]["estimator"],
        "classifier": classifier,
        "available": available,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)

    env_path = resolve(registry["output_root"]) / "00_environment.json"
    if not env_path.exists():
        die(STAGE, f"{env_path} not found -- run Stage 0 first")
    env = json.loads(env_path.read_text())
    available_by_backbone = {r["backbone"]: r["available"] for r in env["backbones"]}

    frozen_backbones = {}
    for key, bcfg in backbones_of(registry):
        print(f"[test_run{STAGE}] freezing decisions for {key}...")
        frozen_backbones[key] = freeze_backbone(key, bcfg, registry, available_by_backbone[key])

    frozen = {
        "frozen": True,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "seed": registry["shared"]["seed"],
        "streams": registry["shared"]["streams"],
        "target": registry["shared"]["target"],
        "backbones": frozen_backbones,
    }
    payload = json.dumps(frozen, indent=2, sort_keys=False, default=str)
    checksum = sha256_of_text(payload)
    write_json(resolve(registry["output_root"]) / "frozen_config.json",
               {"frozen": frozen, "checksum_sha256": checksum})

    lines = ["STAGE 1 -- FROZEN DEV DECISIONS", f"checksum_sha256: {checksum}", ""]
    for key, rec in frozen_backbones.items():
        lines.append(f"BACKBONE: {rec['display_name']}")
        lines.append(f"  selected_readout_layer: {rec['readout_layer']} "
                     f"(mean outer-fold BA={rec['readout_layer_selection']['mean_outer_fold_ba']:.4f}, "
                     f"exp_control match: {rec['readout_layer_selection']['matches_exp_control']})")
        lines.append(f"  steering_layer_k: {rec['steering_layer_k']}, "
                     f"alphas: {rec['alphas']}")
        lines.append(f"  active_conditions ({len(rec['active_conditions'])}): "
                     + ", ".join(rec["active_conditions"]))
        for stream, c in rec["classifier"].items():
            lines.append(f"  classifier[{stream}]: C={c['selected_params'].get('C')}, "
                         f"cv_{c['cv_primary_metric']}={c['cv_best_score']:.4f}, "
                         f"n_train={c['n_train']}")
        lines.append(f"  available: {rec['available']}")
        lines.append("")
    write_text(resolve(registry["output_root"]) / "01_dev_selection.txt", "\n".join(lines))

    print(f"[test_run{STAGE}] OK -- wrote frozen_config.json (checksum {checksum[:12]}...) "
          f"and 01_dev_selection.txt")


if __name__ == "__main__":
    main()
