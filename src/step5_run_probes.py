#!/usr/bin/env python3
import argparse
import hashlib
import json
import logging
import platform
import subprocess
import sys
import time
import warnings
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src" / "cross_validation"))
from cv_plan import build_cv_plan_fixed_outer          # noqa: E402
from ncv_classification import run_nested_cv_classification  # noqa: E402
from ncv_regression import run_nested_cv_regression    # noqa: E402
from shuffled_control import shuffled_target           # noqa: E402

RUN_NESTED_CV = {"classification": run_nested_cv_classification,
                  "regression": run_nested_cv_regression}

warnings.filterwarnings("ignore")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 5b FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def resolve_model(models_cfg_path, model_cfg):
    import importlib
    entry = load_config(models_cfg_path)["models"][model_cfg["from_models_config"]]
    if entry["class"] != model_cfg["expect_class"]:
        fail(f"{models_cfg_path} defines class '{entry['class']}' for "
             f"{model_cfg['from_models_config']}, but mcp/step5.md section 3 specifies "
             f"{model_cfg['expect_class']}")
    cls = getattr(importlib.import_module("sklearn.linear_model"), entry["class"])
    return cls, entry["params"]


def load_stream_features(sub, expect_shape, label):
    X = np.empty((len(sub), expect_shape[0], expect_shape[1]), dtype=np.float64)
    for i, path in enumerate(sub["feature_path"]):
        with np.load(resolve(path), allow_pickle=False) as z:
            X[i] = z["embeddings"]
    if not np.isfinite(X).all():
        fail(f"non-finite value in the {label} feature matrix")
    return X


def assert_plan_is_clean(plan, fold_ids, ad_indicator, logger):
    n = len(ad_indicator)
    for pos, (tr, te, inner) in enumerate(plan):
        if set(tr) & set(te):
            fail(f"outer fold {fold_ids[pos]}: train and test overlap")
        if len(tr) + len(te) != n:
            fail(f"outer fold {fold_ids[pos]}: {len(tr)} + {len(te)} != {n}")
        for j, (itr, ival) in enumerate(inner):
            if set(itr) & set(ival):
                fail(f"outer fold {fold_ids[pos]} inner {j}: train and val overlap")
            if max(list(itr) + list(ival)) >= len(tr):
                fail(f"outer fold {fold_ids[pos]} inner {j}: index outside OUTER_TRAIN")
        logger.info("outer_fold=%d train=%d test=%d (AD in test: %d) inner_folds=%d",
                    fold_ids[pos], len(tr), len(te), int(ad_indicator[te].sum()), len(inner))


def git_commit():
    try:
        return subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                                        text=True, stderr=subprocess.DEVNULL).strip()
    except Exception:
        return "unknown"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step5_probing.yaml")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out, mdl = cfg["input"], cfg["outputs"], cfg["models"]
    tgt, layers_cfg = cfg["target"], cfg["layers"]
    streams = cfg["streams"]
    n_layers = layers_cfg["n_layers"]
    expect_shape = cfg["validation"]["assert_feature_shape"]

    cv_cfg = load_config(resolve(inp["cv_config"]))
    model_cls, param_grid = resolve_model(resolve(inp["models_config"]), cfg["model"])

    shard_dir = resolve(out["shard_dir"])
    shard_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout)
    logger = logging.getLogger("step5")

    index_path = resolve(out["probe_index_csv"])
    if not index_path.exists():
        fail(f"{out['probe_index_csv']} not found -- run 01_build_probe_index.sh first")
    index = pd.read_csv(index_path).sort_values(["stream", "participant_id"])
    if (index["status"] != "ok").any():
        fail("the probe index contains non-ok rows -- 01 should have stopped the pipeline")
    if (index["partition"] != cfg["partition"]["use"]).any():
        fail(f"non-{cfg['partition']['use']} row in the probe index")

    multi_condition = "audio_condition" in index.columns
    audio_conditions = sorted(index["audio_condition"].unique()) if multi_condition else [None]

    units = [(s, l, ac) for s in streams for l in range(n_layers) for ac in audio_conditions]
    mine = units[args.shard::args.num_shards] if cfg["sharding"]["stride"] else \
        units[args.shard * len(units) // args.num_shards:(args.shard + 1) * len(units) // args.num_shards]
    logger.info("shard %d/%d owns %d of %d units: %s",
                args.shard, args.num_shards, len(mine), len(units),
                ", ".join(f"{s}/L{l:02d}" + (f"/{ac}" if ac is not None else "")
                          for s, l, ac in mine))
    if not mine:
        logger.info("nothing to do")

    conditions = ["real"] + (["shuffled"] if cfg["shuffled_control"]["enabled"] else [])
    shuffle_seed = cv_cfg[cfg["shuffled_control"]["seed_from_cv_config"]]

    fold_rows, pred_rows, model_rows = [], [], []
    started = time.time()
    cache = {}

    for stream, ac in sorted({(s, ac) for s, _, ac in mine}):
        sub = index[index["stream"] == stream]
        if multi_condition:
            sub = sub[sub["audio_condition"] == ac]
        X_all = load_stream_features(sub, expect_shape,
                                      f"{stream}/{ac}" if multi_condition else stream)
        pids = sub["participant_id"].tolist()
        y = sub["y"].to_numpy()
        outer_fold = sub["outer_fold"].to_numpy()
        subjects = [{"subject_id": p, "diagnosis": d}
                    for p, d in zip(pids, sub["diagnosis"])]
        fold_ids = sorted(int(f) for f in set(outer_fold))
        plan = build_cv_plan_fixed_outer(subjects, outer_fold,
                                          cv_cfg["n_inner"], cv_cfg["seed"])
        ad_indicator = (sub["diagnosis"] == tgt.get("positive_class", "AD")).to_numpy().astype(int)
        assert_plan_is_clean(plan, fold_ids, ad_indicator, logger)
        cache[(stream, ac)] = (X_all, pids, y, outer_fold, plan, fold_ids)

    if multi_condition:
        for stream in {s for s, ac in cache}:
            by_ac = {ac: v for (s, ac), v in cache.items() if s == stream}
            if len(by_ac) > 1:
                ref_ac, (_, ref_pids, _, ref_of, _, _) = next(iter(by_ac.items()))
                for ac, (_, pids2, _, of2, _, _) in by_ac.items():
                    if pids2 != ref_pids:
                        fail(f"{stream}: participant order differs between audio_condition "
                             f"{ref_ac} and {ac}")
                    if not np.array_equal(of2, ref_of):
                        fail(f"{stream}: outer_fold assignment differs between audio_condition "
                             f"{ref_ac} and {ac} -- the same participant must stay in the same "
                             f"fold across conditions")

    for stream, layer, ac in mine:
        X_all, pids, y, outer_fold, plan, fold_ids = cache[(stream, ac)]
        layer_id = layers_cfg["id_pattern"].format(index=layer)
        X = X_all[:, layer, :]
        n_train = {fold_ids[p]: len(plan[p][0]) for p in range(len(plan))}
        n_test = {fold_ids[p]: len(plan[p][1]) for p in range(len(plan))}

        for condition in conditions:
            y_use = y if condition == "real" else \
                shuffled_target(y, f"{tgt['name']}_{stream}", tgt["task"], shuffle_seed)
            preds, models = [], []
            t0 = time.time()
            run_nested_cv = RUN_NESTED_CV[tgt["task"]]
            rows = run_nested_cv(
                X, y_use, model_cls, param_grid, cv_cfg, plan, layer, tgt["name"], logger,
                condition=condition, sample_ids=pids, outer_fold_ids=fold_ids,
                predictions_out=preds, models_out=models)
            logger.info("%s %s condition=%s done in %.1fs", stream, layer_id, condition,
                        time.time() - t0)

            best_by_fold = {}
            for r in rows:
                if r["split"] != "outer_test":
                    continue
                params = json.loads(r["params"])
                hp = params.get(f"model__{cfg['model']['report_hyperparameter']}")
                best_by_fold[r["outer_fold"]] = (hp, r["params"])
                fold_rows.append({
                    "stream": stream, "layer": layer, "layer_id": layer_id,
                    **({"audio_condition": ac} if multi_condition else {}),
                    "outer_fold": r["outer_fold"], "condition": condition,
                    "selected_hyperparameter": hp, "selected_params": r["params"],
                    "n_train": n_train[r["outer_fold"]], "n_test": n_test[r["outer_fold"]],
                    "metric": r["metric"], "value": r["value"],
                })

            if tgt["task"] == "classification":
                inv = {v: k for k, v in {tgt["positive_class"]: 1, tgt["negative_class"]: 0}.items()}
                for p in preds:
                    pred_rows.append({
                        "participant_id": p["sample_id"], "partition": cfg["partition"]["use"],
                        "stream": stream, "layer": layer, "layer_id": layer_id,
                        **({"audio_condition": ac} if multi_condition else {}),
                        "outer_fold": p["outer_fold"], "condition": condition,
                        "y_true": p["y_true"], "y_true_label": tgt["class_display_names"][inv[p["y_true"]]],
                        "y_pred": p["y_pred"], "y_pred_label": tgt["class_display_names"][inv[p["y_pred"]]],
                        "decision_score": p["decision_score"], "probability": p["probability"],
                    })
            else:
                for p in preds:
                    pred_rows.append({
                        "participant_id": p["sample_id"], "partition": cfg["partition"]["use"],
                        "stream": stream, "layer": layer, "layer_id": layer_id,
                        **({"audio_condition": ac} if multi_condition else {}),
                        "outer_fold": p["outer_fold"], "condition": condition,
                        "y_true": p["y_true"], "y_pred": p["y_pred"],
                    })

            if not (mdl["save"] and condition in mdl["save_conditions"]):
                continue
            for m in models:
                path = Path(mdl["path_pattern"].format(
                    models_dir=mdl["dir"], condition=condition, stream=stream,
                    layer_id=layer_id, outer_fold=m["outer_fold"],
                    audio_condition=ac if ac is not None else ""))
                abs_path = resolve(path)
                abs_path.parent.mkdir(parents=True, exist_ok=True)
                joblib.dump(m["estimator"], abs_path, compress=mdl["compress"])
                digest = hashlib.sha256(abs_path.read_bytes()).hexdigest()
                sidecar = {
                    "stream": stream, "layer": layer, "layer_id": layer_id,
                    **({"audio_condition": ac} if multi_condition else {}),
                    "outer_fold": m["outer_fold"], "condition": condition,
                    "target": tgt["name"], "partition": cfg["partition"]["use"],
                    **({"positive_class": tgt["positive_class"]} if tgt["task"] == "classification" else {}),
                    "pipeline": f"StandardScaler -> {model_cls.__name__}",
                    "selected_params": m["best_params"],
                    "fitted_on": f"OUTER_TRAIN_{m['outer_fold']} "
                                 f"({m['n_train']} DEV participants)",
                    "evaluated_on": f"OUTER_TEST_{m['outer_fold']} ({m['n_test']})",
                    "primary_metric": m["primary_metric"],
                    "primary_value": m["primary_value"],
                    "sklearn_version": sklearn.__version__,
                    "git_commit": git_commit(),
                }
                if mdl["sidecar_json"]:
                    abs_path.with_suffix(".json").write_text(json.dumps(sidecar, indent=2))
                model_rows.append({
                    "stream": stream, "layer": layer, "layer_id": layer_id,
                    **({"audio_condition": ac} if multi_condition else {}),
                    "outer_fold": m["outer_fold"], "condition": condition,
                    "selected_hyperparameter":
                        m["best_params"].get(f"model__{cfg['model']['report_hyperparameter']}"),
                    "n_train": m["n_train"], "n_test": m["n_test"],
                    "primary_metric": m["primary_metric"], "primary_value": m["primary_value"],
                    "model_path": str(path), "sha256": digest,
                    "size_bytes": abs_path.stat().st_size,
                })

    def write(rows, pattern, columns=None):
        df = pd.DataFrame(rows)
        if columns and len(df):
            df = df[columns]
        path = resolve(pattern.format(shard=args.shard))
        df.to_csv(path, index=False)
        return path, len(df)

    fp, nf = write(fold_rows, out["shard_folds_pattern"], out["fold_columns"])
    pp, npr = write(pred_rows, out["shard_predictions_pattern"], out["prediction_columns"])
    mp, nm = write(model_rows, out["shard_models_pattern"])

    meta = {
        "shard": args.shard, "num_shards": args.num_shards,
        "units": [f"{s}/{layers_cfg['id_pattern'].format(index=l)}"
                  + (f"/{ac}" if ac is not None else "") for s, l, ac in mine],
        "n_units": len(mine), "conditions": conditions,
        **({"audio_conditions": audio_conditions} if multi_condition else {}),
        "target": tgt["name"], "partition": cfg["partition"]["use"],
        "final_test_used": False,
        "model_class": model_cls.__name__, "param_grid": param_grid,
        "models_config": inp["models_config"], "cv_config": inp["cv_config"],
        "folds_csv": inp["folds_csv"],
        "n_outer": len(cache[(mine[0][0], mine[0][2])][5]) if mine else 0,
        "n_inner": cv_cfg["n_inner"], "seed": cv_cfg["seed"],
        "metrics": list(cv_cfg[tgt["task"]]["metrics"]),
        "primary_metric": cv_cfg[tgt["task"]]["primary_metric"],
        "elapsed_sec": round(time.time() - started, 1),
        "device": "cpu",
        "host": platform.node(), "python": platform.python_version(),
        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "git_commit": git_commit(),
    }
    meta_path = resolve(out["shard_metadata_pattern"].format(shard=args.shard))
    meta_path.write_text(json.dumps(meta, indent=2))

    print()
    print(f"shard {args.shard}: {len(mine)} probe(s) in {meta['elapsed_sec']}s")
    print(f"  folds       = {fp} ({nf} rows)")
    print(f"  predictions = {pp} ({npr} rows)")
    print(f"  models      = {mp} ({nm} saved under {mdl['dir']}/)")
    print(f"  metadata    = {meta_path}")


if __name__ == "__main__":
    main()
