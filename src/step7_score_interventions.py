#!/usr/bin/env python3
import argparse
import json
import logging
import platform
import subprocess
import sys
import time
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 7b FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                       text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def load_condition_features(index, stream, condition, expect_shape):
    sub = (index[(index["stream"] == stream) & (index["condition"] == condition)]
           .sort_values("participant_id").reset_index(drop=True))
    X = np.empty((len(sub), expect_shape[0], expect_shape[1]), dtype=np.float64)
    for i, path in enumerate(sub["feature_path"]):
        with np.load(resolve(path), allow_pickle=False) as z:
            X[i] = z["embeddings"]
    if not np.isfinite(X).all():
        fail(f"non-finite value in the {condition}/{stream} feature matrix")
    return X, sub


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step7_exp2.yaml")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out, mdl = cfg["input"], cfg["outputs"], cfg["models"]
    part, tgt, ev = cfg["partition"], cfg["target"], cfg["evaluation"]
    layers_cfg, roles = cfg["layers"], cfg["layers"]["analysis_role"]
    streams = cfg["streams"]
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    layers = exp_control.exp2_layers(exp_ctrl)
    id_pattern = layers_cfg["id_pattern"]
    primary_layer = exp_ctrl["layers"]["readout_layer"]
    reference = exp_ctrl["reference_condition"]
    conditions = exp_control.active_intervention_ids(exp_ctrl)
    expect_shape = ev["assert_feature_shape"]
    score_cfg = tgt["score"]
    threshold = score_cfg["decision_threshold"]

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout)
    logger = logging.getLogger("step7")

    shard_dir = resolve(out["shard_dir"])
    shard_dir.mkdir(parents=True, exist_ok=True)

    index_path = resolve(out["intervention_index_csv"])
    if not index_path.exists():
        fail(f"{out['intervention_index_csv']} not found -- run "
             f"01_build_intervention_index.sh first")
    index = pd.read_csv(index_path)
    if (index["status"] != "ok").any():
        fail("the intervention index contains non-ok rows -- 7a should have stopped "
             "the pipeline")
    if (index["partition"] != part["use"]).any():
        fail(f"non-{part['use']} row in the intervention index")

    step5_preds = None
    if ev["crosscheck_z_clean_against_step5"]:
        p = resolve(inp["step5_predictions_csv"])
        if not p.exists():
            fail(f"{inp['step5_predictions_csv']} not found -- it is what proves the "
                 f"frozen pipeline reproduces Experiment 1's own clean scores")
        step5_preds = pd.read_csv(p)
        step5_preds = step5_preds[step5_preds["condition"] == mdl["condition"]]

    units = [(s, c) for s in streams for c in conditions]
    if cfg["sharding"]["stride"]:
        mine = units[args.shard::args.num_shards]
    else:
        lo = args.shard * len(units) // args.num_shards
        hi = (args.shard + 1) * len(units) // args.num_shards
        mine = units[lo:hi]
    logger.info("shard %d/%d owns %d of %d units: %s", args.shard, args.num_shards,
                len(mine), len(units), ", ".join(f"{s}/{c}" for s, c in mine))
    if not mine:
        logger.info("nothing to do")

    started = time.time()
    clean_cache = {}
    model_cache = {}
    rows = []
    n_crosschecked = 0
    max_crosscheck_diff = 0.0

    for stream, condition in mine:
        if stream not in clean_cache:
            clean_cache[stream] = load_condition_features(index, stream, reference,
                                                          expect_shape)
        X0, meta0 = clean_cache[stream]
        XC, metaC = load_condition_features(index, stream, condition, expect_shape)

        if list(meta0["participant_id"]) != list(metaC["participant_id"]):
            fail(f"{stream}/{condition}: the clean and degraded arms do not cover the "
                 f"same participants in the same order")
        if ev["assert_same_outer_fold_both_arms"] and \
                not (meta0["outer_fold"].to_numpy() == metaC["outer_fold"].to_numpy()).all():
            fail(f"{stream}/{condition}: a participant has different outer folds in "
                 f"the two arms -- clean and degraded must share one fold")
        if ev["assert_arms_differ"]:
            identical = np.where(np.all(np.isclose(X0, XC), axis=(1, 2)))[0]
            if len(identical):
                pids = meta0.loc[identical, "participant_id"].tolist()[:5]
                fail(f"{stream}/{condition}: {len(identical)} participant(s) have "
                     f"IDENTICAL clean and degraded features ({pids}) -- the "
                     f"intervention did not happen, or both arms point at the same file")

        pids = meta0["participant_id"].to_numpy()
        folds = meta0["outer_fold"].to_numpy()
        diagnosis = meta0["diagnosis"].to_numpy()
        diagnosis_display = meta0["diagnosis_display"].to_numpy()
        y_true = meta0["y"].to_numpy()
        spec = exp_ctrl["active_conditions"][condition]

        for layer in layers:
            layer_id = id_pattern.format(index=layer)
            role = roles["primary"] if layer == primary_layer else roles["exploratory"]
            z0 = np.full(len(pids), np.nan)
            zC = np.full(len(pids), np.nan)
            p0 = np.full(len(pids), -1, dtype=int)
            pC = np.full(len(pids), -1, dtype=int)

            for fold in sorted({int(f) for f in folds}):
                key = (stream, layer_id, fold)
                if key not in model_cache:
                    rel = mdl["path_pattern"].format(
                        models_dir=mdl["dir"], condition=mdl["condition"],
                        stream=stream, layer_id=layer_id, outer_fold=fold)
                    path = resolve(rel)
                    if not path.exists():
                        fail(f"frozen model {rel} not found -- 7a should have caught this")
                    pipe = joblib.load(path)
                    if ev["assert_logit_orientation"]:
                        classes = [int(c) for c in pipe.classes_]
                        if classes != list(score_cfg["expect_classes"]) or \
                                classes[score_cfg["expect_positive_class_index"]] != 1:
                            fail(f"{rel}: classes_ {classes} -- the AD logit is not "
                                 f"oriented {tgt['positive_class']}-positive")
                        est = pipe.named_steps[score_cfg["estimator_step_name"]]
                        if type(est).__name__ != score_cfg["expect_estimator_class"]:
                            fail(f"{rel}: {type(est).__name__} is not "
                                 f"{score_cfg['expect_estimator_class']}; its decision "
                                 f"function is not an AD log-odds")
                    model_cache[key] = pipe
                pipe = model_cache[key]

                held_out = np.where(folds == fold)[0]
                if len(held_out) == 0:
                    fail(f"outer fold {fold} has no held-out subject in {stream}")
                z0[held_out] = pipe.decision_function(X0[held_out, layer, :])
                zC[held_out] = pipe.decision_function(XC[held_out, layer, :])
                p0[held_out] = pipe.predict(X0[held_out, layer, :])
                pC[held_out] = pipe.predict(XC[held_out, layer, :])

            if not np.isfinite(z0).all() or not np.isfinite(zC).all():
                fail(f"{stream}/{condition}/{layer_id}: a subject was never scored")
            if ev["assert_predict_matches_decision_sign"]:
                for z, p, arm in ((z0, p0, "clean"), (zC, pC, "degraded")):
                    if not ((z > threshold).astype(int) == p).all():
                        n_bad = int(((z > threshold).astype(int) != p).sum())
                        fail(f"{stream}/{condition}/{layer_id}: {n_bad} {arm} "
                             f"prediction(s) disagree with the sign of the decision "
                             f"function at threshold {threshold}")

            if step5_preds is not None:
                ref = step5_preds[(step5_preds["stream"] == stream)
                                  & (step5_preds["layer"] == layer)]
                ref = dict(zip(ref["participant_id"], ref["decision_score"]))
                have = np.array([ref.get(p, np.nan) for p in pids])
                if np.isnan(have).any():
                    missing = [p for p in pids if p not in ref]
                    fail(f"{stream}/{layer_id}: {len(missing)} participant(s) have no "
                         f"Step 5 clean decision score ({missing[:5]})")
                diff = float(np.max(np.abs(have - z0)))
                max_crosscheck_diff = max(max_crosscheck_diff, diff)
                n_crosschecked += len(pids)
                if diff > ev["crosscheck_tolerance"]:
                    fail(f"{stream}/{layer_id}: recomputed z_clean differs from Step 5's "
                         f"recorded decision_score by up to {diff:.3e} (tolerance "
                         f"{ev['crosscheck_tolerance']:.1e}). The frozen model on disk "
                         f"is not the one that produced Experiment 1, or Step 7 is "
                         f"applying it differently.")

            for i in range(len(pids)):
                rows.append({
                    "subject_id": pids[i],
                    "fold": int(folds[i]),
                    "diagnosis": diagnosis[i],
                    "stream": stream,
                    "layer": layer,
                    "concept": spec["concept"],
                    "severity": spec["strength"],
                    "z_clean": float(z0[i]),
                    "z_degraded": float(zC[i]),
                    "delta_z": float(zC[i] - z0[i]),
                    "pred_clean": int(p0[i]),
                    "pred_degraded": int(pC[i]),
                    "prediction_flip": int(p0[i] != pC[i]),
                    "condition": condition,
                    "layer_id": layer_id,
                    "analysis_role": role,
                    "partition": part["use"],
                    "diagnosis_display": diagnosis_display[i],
                    "y_true": int(y_true[i]),
                })

        logger.info("%s/%s done: %d layers x %d subjects", stream, condition,
                    len(layers), len(pids))

    df = pd.DataFrame(rows, columns=out["subject_effect_columns"])
    shard_path = resolve(out["shard_effects_pattern"].format(shard=args.shard))
    df.to_csv(shard_path, index=False)

    meta = {
        "shard": args.shard, "num_shards": args.num_shards,
        "units": [f"{s}/{c}" for s, c in mine], "n_units": len(mine),
        "n_rows": len(df),
        "streams": sorted({s for s, _ in mine}),
        "conditions": sorted({c for _, c in mine}),
        "reference_condition": reference,
        "layers": layers, "primary_layer": primary_layer,
        "partition": part["use"], "final_test_used": part["final_test_used"],
        "models_refitted": mdl["refit"],
        "models_from": mdl["dir"],
        "n_models_loaded": len(model_cache),
        "z_clean_crosschecked_rows": n_crosschecked,
        "z_clean_max_abs_diff_vs_step5": max_crosscheck_diff,
        "delta_definition": ev["delta_definition"],
        "elapsed_sec": round(time.time() - started, 1),
        "device": "cpu",
        "host": platform.node(), "python": platform.python_version(),
        "sklearn": sklearn.__version__, "numpy": np.__version__,
        "pandas": pd.__version__, "git_commit": git_commit(),
    }
    meta_path = resolve(out["shard_metadata_pattern"].format(shard=args.shard))
    meta_path.write_text(json.dumps(meta, indent=2))

    print()
    print(f"shard {args.shard}: {len(mine)} unit(s) in {meta['elapsed_sec']}s")
    print(f"  effects  = {shard_path} ({len(df)} rows)")
    print(f"  models   = {len(model_cache)} frozen Step 5 pipelines loaded, "
          f"0 fitted")
    if n_crosschecked:
        print(f"  z_clean  = {n_crosschecked} score(s) reproduce Step 5 to "
              f"{max_crosscheck_diff:.3e}")
    print(f"  metadata = {meta_path}")


if __name__ == "__main__":
    main()
