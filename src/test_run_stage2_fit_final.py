#!/usr/bin/env python3
import argparse
import json

import joblib
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

from step9_steering import estimate_direction, estimate_scale, load_layer_embedding  # noqa: E402

from test_run_common import (backbones_of, die, load_frozen_config,
                              load_registry, load_yaml, output_dir,
                              repo_relative_or_str, resolve, sha256_of_file,
                              warn, write_json, write_text)

STAGE = "2"


def dev_manifest(bcfg):
    man = pd.read_csv(resolve(bcfg["feature_manifest_csv"]))
    return man[man["partition"] == "DEV"]


def fit_readout(man, stream, participants, diagnosis_of, tgt, layer, exp3b_cfg, params):
    rows = man[(man["stream"] == stream) & (man["condition"] == "ORIGINAL")]
    by_pid = {r["participant_id"]: r["feature_path"] for _, r in rows.iterrows()}
    missing = [p for p in participants if p not in by_pid]
    if missing:
        die(STAGE, f"stream={stream}: {len(missing)} DEV participant(s) missing an "
                    f"ORIGINAL feature row, e.g. {missing[:5]}")
    X = np.stack([load_layer_embedding(by_pid[p], layer, exp3b_cfg, STAGE) for p in participants])
    y = np.array([tgt["positive_label_value"] if diagnosis_of[p] == tgt["positive_class"]
                  else tgt["negative_label_value"] for p in participants])
    pipeline = Pipeline([("scaler", StandardScaler()), ("model", LogisticRegression(**params))])
    pipeline.fit(X, y)
    return pipeline, len(participants)


def displacement_matrix(man, stream, condition, reference_condition, participants, layer, exp3b_cfg):
    ref_rows = man[(man["stream"] == stream) & (man["condition"] == reference_condition)]
    cond_rows = man[(man["stream"] == stream) & (man["condition"] == condition)]
    ref_by_pid = {r["participant_id"]: r["feature_path"] for _, r in ref_rows.iterrows()}
    cond_by_pid = {r["participant_id"]: r["feature_path"] for _, r in cond_rows.iterrows()}
    missing = [p for p in participants if p not in ref_by_pid or p not in cond_by_pid]
    if missing:
        return None, f"{len(missing)} DEV participant(s) missing {reference_condition}/{condition} " \
                     f"feature row for stream={stream}, e.g. {missing[:5]}"
    H_ref = np.stack([load_layer_embedding(ref_by_pid[p], layer, exp3b_cfg, STAGE) for p in participants])
    H_cond = np.stack([load_layer_embedding(cond_by_pid[p], layer, exp3b_cfg, STAGE) for p in participants])
    return H_cond - H_ref, None


def fit_backbone(key, bcfg, frozen_rec, registry):
    out_dir = output_dir(bcfg)
    (out_dir / "models").mkdir(parents=True, exist_ok=True)
    (out_dir / "directions").mkdir(parents=True, exist_ok=True)

    exp3b_cfg = load_yaml(bcfg["exp3b_config"])
    folds = pd.read_csv(resolve(registry["shared"]["folds_csv"]))
    dev = folds[folds["partition"] == "DEV"]
    tgt = registry["shared"]["target"]
    diagnosis_of = dict(zip(dev["participant_id"], dev[tgt["column"]]))
    participants = sorted(dev["participant_id"])

    man = dev_manifest(bcfg)
    readout_layer = frozen_rec["readout_layer"]
    steering_layer_k = frozen_rec["steering_layer_k"]

    model_rows = []
    for stream, cls in frozen_rec["classifier"].items():
        params = dict(cls["selected_params"])
        pipeline, n_train = fit_readout(man, stream, participants, diagnosis_of, tgt,
                                        readout_layer, exp3b_cfg, params)
        path = out_dir / "models" / f"ad_readout_{stream}.joblib"
        joblib.dump(pipeline, path, compress=3)
        model_rows.append({"backbone": key, "stream": stream, "layer": readout_layer,
                           "n_train": n_train, "model_path": repo_relative_or_str(path),
                           "sha256": sha256_of_file(path), "params": params})

    direction_rows = []
    for stream in registry["shared"]["streams"]:
        for condition in frozen_rec["active_conditions"]:
            D, reason = displacement_matrix(man, stream, condition, frozen_rec["reference_condition"],
                                            participants, steering_layer_k, exp3b_cfg)
            if D is None:
                warn(STAGE, f"{key}/{stream}/{condition}: {reason} -- E4 NOT_YET_AVAILABLE for this cell")
                direction_rows.append({"backbone": key, "stream": stream, "condition": condition,
                                       "status": "NOT_YET_AVAILABLE", "reason": reason})
                continue
            u, ddiag = estimate_direction(D, exp3b_cfg, STAGE)
            s, sdiag = estimate_scale(D, u, exp3b_cfg, STAGE)
            npz_path = out_dir / "directions" / f"{stream}_{condition}.npz"
            np.savez(npz_path, u=u, s_k=np.array(s), layer=np.array(steering_layer_k),
                     n_dev=np.array(ddiag["n_train"]))
            direction_rows.append({"backbone": key, "stream": stream, "condition": condition,
                                   "status": "ok", "layer": steering_layer_k, "s_k": s,
                                   "n_dev": ddiag["n_train"],
                                   "train_direction_consistency": ddiag["train_direction_consistency"],
                                   "direction_path": repo_relative_or_str(npz_path)})
    return model_rows, direction_rows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)
    frozen = load_frozen_config(registry, STAGE)

    all_model_rows, all_direction_rows = [], []
    lines = ["STAGE 2 -- FINAL MODELS FIT ON ALL n=166 DEV SUBJECTS", ""]
    for key, bcfg in backbones_of(registry):
        print(f"[test_run{STAGE}] fitting final models for {key}...")
        frozen_rec = frozen["backbones"][key]
        model_rows, direction_rows = fit_backbone(key, bcfg, frozen_rec, registry)
        all_model_rows.extend(model_rows)
        all_direction_rows.extend(direction_rows)

        n_ok = sum(1 for r in direction_rows if r["status"] == "ok")
        lines.append(f"BACKBONE: {bcfg.get('display_name', key)}")
        lines.append(f"  selected_layer: {frozen_rec['readout_layer']}")
        for r in model_rows:
            lines.append(f"  classifier[{r['stream']}]: C={r['params'].get('C')}, n_train={r['n_train']}")
        lines.append(f"  E4 directions estimated: {n_ok}/{len(direction_rows)}")
        lines.append("  status: PASS")
        lines.append("")

    write_json(resolve(registry["output_root"]) / "step2_model_index.json", {"models": all_model_rows})
    write_json(resolve(registry["output_root"]) / "step2_direction_index.json", {"directions": all_direction_rows})
    write_text(resolve(registry["output_root"]) / "02_final_fit.txt", "\n".join(lines))
    print(f"[test_run{STAGE}] OK -- wrote 02_final_fit.txt, step2_model_index.json, "
          f"step2_direction_index.json")


if __name__ == "__main__":
    main()
