#!/usr/bin/env python3
import argparse
import json
import logging
import platform
import sys
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src" / "cross_validation"))
from cv_plan import build_cv_plan_fixed_outer                  # noqa: E402
from ncv_classification import run_nested_cv_classification    # noqa: E402
from step5_run_probes import (load_stream_features, assert_plan_is_clean,      # noqa: E402
                              resolve_model, git_commit)

warnings.filterwarnings("ignore")

HP_TOLERANCE = 1e-12


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 5h FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step5_probing.yaml")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    if not cfg.get("layer_selection", {}).get("enabled", False):
        fail("layer_selection.enabled is false in "
             f"{args.config} -- section 14 is switched off")
    lsel = cfg["layer_selection"]
    inp, out, lout = cfg["input"], cfg["outputs"], lsel["outputs"]
    tgt, layers_cfg = cfg["target"], cfg["layers"]
    streams, n_layers = cfg["streams"], layers_cfg["n_layers"]
    expect_shape = cfg["validation"]["assert_feature_shape"]
    ddof = cfg["metrics"]["summary_std_ddof"]

    cv_cfg = load_config(resolve(inp["cv_config"]))
    primary = cv_cfg[tgt["task"]][lsel["selection"]["metric_from_cv_config"]]
    model_cls, param_grid = resolve_model(resolve(inp["models_config"]), cfg["model"])

    logging.basicConfig(level=logging.INFO, format="[%(asctime)s] %(message)s",
                        datefmt="%Y-%m-%d %H:%M:%S", stream=sys.stdout)
    logger = logging.getLogger("step5h")

    shard_dir = resolve(lout["shard_dir"])
    shard_dir.mkdir(parents=True, exist_ok=True)

    folds_fixed = pd.read_csv(resolve(inp["folds_csv"]))
    forbidden = cfg["partition"]["forbidden"]
    if (folds_fixed["partition"] == forbidden).any():
        fail(f"{inp['folds_csv']} contains {forbidden} rows -- Step 5 is DEV only")
    if len(folds_fixed) != cfg["partition"]["expected_n"]:
        fail(f"{inp['folds_csv']} has {len(folds_fixed)} rows, expected "
             f"{cfg['partition']['expected_n']} {cfg['partition']['use']} participants")

    index_path = resolve(out["probe_index_csv"])
    if not index_path.exists():
        fail(f"{out['probe_index_csv']} not found -- run 01_build_probe_index.sh first")
    index = pd.read_csv(index_path).sort_values(["stream", "participant_id"])
    if (index["status"] != "ok").any():
        fail("the probe index contains non-ok rows -- 01 should have stopped the pipeline")
    if (index["partition"] != cfg["partition"]["use"]).any():
        fail(f"non-{cfg['partition']['use']} row in the probe index")

    folds_path = resolve(lsel["outer_test_from"])
    if not folds_path.exists():
        fail(f"{lsel['outer_test_from']} not found -- run 03_aggregate_probe_results.sh first")
    observed = pd.read_csv(folds_path)
    observed = observed[observed["condition"] == lsel["outer_test_condition"]]
    if not len(observed):
        fail(f"{lsel['outer_test_from']} has no condition == "
             f"{lsel['outer_test_condition']} rows")
    obs_key = observed.set_index(["stream", "layer", "outer_fold", "metric"])

    units = [(s, l) for s in streams for l in range(n_layers)]
    mine = units[args.shard::args.num_shards] if lsel["sharding"]["stride"] else \
        units[args.shard * len(units) // args.num_shards:
              (args.shard + 1) * len(units) // args.num_shards]
    logger.info("shard %d/%d owns %d of %d units: %s",
                args.shard, args.num_shards, len(mine), len(units),
                ", ".join(f"{s}/L{l:02d}" for s, l in mine))
    if not mine:
        logger.info("nothing to do")

    conditions = list(lsel["conditions"])
    if conditions != ["real"]:
        fail(f"layer_selection.conditions is {conditions}; section 14 selects a "
             f"layer only in the real condition -- selecting one out of shuffled "
             f"labels has no interpretation")
    condition = conditions[0]

    rows = []
    hp_mismatch, param_mismatch = [], []
    outer_diffs = []
    started = time.time()
    cache = {}

    for stream in sorted({s for s, _ in mine}):
        sub = index[index["stream"] == stream]
        X_all = load_stream_features(sub, expect_shape, stream)
        pids = sub["participant_id"].tolist()
        y = sub["y"].to_numpy()
        outer_fold = sub["outer_fold"].to_numpy()
        subjects = [{"subject_id": p, "diagnosis": d}
                    for p, d in zip(pids, sub["diagnosis"])]
        fold_ids = sorted(int(f) for f in set(outer_fold))
        plan = build_cv_plan_fixed_outer(subjects, outer_fold,
                                          cv_cfg["n_inner"], cv_cfg["seed"])
        assert_plan_is_clean(plan, fold_ids, y, logger)
        cache[stream] = (X_all, pids, y, plan, fold_ids)

    for stream, layer in mine:
        X_all, pids, y, plan, fold_ids = cache[stream]
        layer_id = layers_cfg["id_pattern"].format(index=layer)
        X = X_all[:, layer, :]

        t0 = time.time()
        engine_rows = run_nested_cv_classification(
            X, y, model_cls, param_grid, cv_cfg, plan, layer, tgt["name"], logger,
            condition=condition, sample_ids=pids, outer_fold_ids=fold_ids)
        logger.info("%s %s inner-validation scores recovered in %.1fs",
                    stream, layer_id, time.time() - t0)

        er = pd.DataFrame(engine_rows)

        for fold in fold_ids:
            in_fold = er[er["outer_fold"] == fold]
            outer_rows = in_fold[in_fold["split"] == "outer_test"]
            if not len(outer_rows):
                fail(f"{stream} {layer_id} fold {fold}: the engine returned no "
                     f"outer_test row")
            selected_params = outer_rows["params"].iloc[0]
            if outer_rows["params"].nunique() != 1:
                fail(f"{stream} {layer_id} fold {fold}: the engine reported more "
                     f"than one refit candidate")
            hp = json.loads(selected_params).get(
                f"model__{cfg['model']['report_hyperparameter']}")

            try:
                ref = obs_key.loc[(stream, layer, fold, primary)]
            except KeyError:
                fail(f"{lsel['outer_test_from']} has no row for {stream} "
                     f"{layer_id} fold {fold} metric {primary}")
            ref_hp = float(ref["selected_hyperparameter"])
            if not np.isclose(float(hp), ref_hp, rtol=HP_TOLERANCE, atol=0.0):
                hp_mismatch.append(f"{stream}/{layer_id}/fold{fold}: "
                                   f"rerun C={hp} vs recorded C={ref_hp}")
            if str(ref["selected_params"]) != str(selected_params):
                param_mismatch.append(f"{stream}/{layer_id}/fold{fold}: "
                                      f"rerun {selected_params} vs recorded "
                                      f"{ref['selected_params']}")

            inner = in_fold[(in_fold["split"] == "inner_val")
                            & (in_fold["params"] == selected_params)]
            if not len(inner):
                fail(f"{stream} {layer_id} fold {fold}: no inner_val rows for the "
                     f"refit candidate")

            for metric in sorted(cv_cfg[tgt["task"]]["metrics"]):
                m = inner[inner["metric"] == metric].copy()
                m["inner_fold"] = m["inner_fold"].astype(int)
                m = m.sort_values("inner_fold")
                if len(m) != cv_cfg["n_inner"]:
                    fail(f"{stream} {layer_id} fold {fold} metric {metric}: "
                         f"{len(m)} inner folds, config/5foldncv.yaml declares "
                         f"n_inner = {cv_cfg['n_inner']}")
                if list(m["inner_fold"]) != list(range(cv_cfg["n_inner"])):
                    fail(f"{stream} {layer_id} fold {fold} metric {metric}: inner "
                         f"folds {list(m['inner_fold'])} are not 0..{cv_cfg['n_inner'] - 1}")
                vals = m["value"].to_numpy(dtype=float)

                try:
                    obs_row = obs_key.loc[(stream, layer, fold, metric)]
                except KeyError:
                    fail(f"{lsel['outer_test_from']} has no row for {stream} "
                         f"{layer_id} fold {fold} metric {metric}")
                rerun_outer = float(outer_rows[outer_rows["metric"] == metric]["value"].iloc[0])
                outer_diffs.append(abs(rerun_outer - float(obs_row["value"])))

                rows.append({
                    "stream": stream, "layer": layer, "layer_id": layer_id,
                    "outer_fold": fold, "condition": condition,
                    "selected_hyperparameter": hp,
                    "selected_params": selected_params,
                    "metric": metric,
                    "inner_val_mean": float(np.mean(vals)),
                    "inner_val_std": float(np.std(vals, ddof=ddof)),
                    "n_inner": int(len(vals)),
                    "inner_val_values": ";".join(f"{v:.6f}" for v in vals),
                    "outer_test_value": float(obs_row["value"]),
                })

    if hp_mismatch or param_mismatch:
        detail = "\n  ".join((hp_mismatch + param_mismatch)[:20])
        fail(f"this rerun did not reproduce the selection recorded in "
             f"{lsel['outer_test_from']}:\n  {detail}\n"
             f"({len(hp_mismatch)} C mismatch(es), {len(param_mismatch)} params "
             f"mismatch(es) in this shard). The inner-validation scores below "
             f"would then belong to a different run than the outer-test values "
             f"they are compared with, so nothing is written. Do not adjust the "
             f"grid, the seed or the folds to make this agree -- report it.")

    df = pd.DataFrame(rows)
    if len(df):
        df = df[lout["inner_score_columns"]].sort_values(
            ["stream", "layer", "outer_fold", "metric"]).reset_index(drop=True)
    shard_path = resolve(lout["shard_pattern"].format(shard=args.shard))
    df.to_csv(shard_path, index=False)

    meta = {
        "shard": args.shard, "num_shards": args.num_shards,
        "units": [f"{s}/{layers_cfg['id_pattern'].format(index=l)}" for s, l in mine],
        "n_units": len(mine),
        "condition": condition,
        "target": tgt["name"], "partition": cfg["partition"]["use"],
        "final_test_used": False,
        "selection_statistic": lsel["selection"]["statistic"],
        "selection_aggregate": lsel["selection"]["aggregate"],
        "selection_metric": primary,
        "selection_tie_break": lsel["selection"]["tie_break"],
        "model_class": model_cls.__name__, "param_grid": param_grid,
        "models_config": inp["models_config"], "cv_config": inp["cv_config"],
        "folds_csv": inp["folds_csv"],
        "outer_test_from": lsel["outer_test_from"],
        "n_outer": len(cache[mine[0][0]][4]) if mine else 0,
        "n_inner": cv_cfg["n_inner"], "seed": cv_cfg["seed"],
        "metrics": list(cv_cfg[tgt["task"]]["metrics"]),
        "primary_metric": primary,
        "n_cells_checked": int(len(df) // max(1, len(cv_cfg[tgt["task"]]["metrics"]))),
        "selected_c_matches_probe_results": True,
        "selected_params_match_probe_results": True,
        "outer_test_rerun_max_abs_diff": float(max(outer_diffs)) if outer_diffs else 0.0,
        "elapsed_sec": round(time.time() - started, 1),
        "device": "cpu",
        "host": platform.node(), "python": platform.python_version(),
        "sklearn": sklearn.__version__, "numpy": np.__version__, "pandas": pd.__version__,
        "git_commit": git_commit(),
    }
    meta_path = resolve(lout["shard_metadata_pattern"].format(shard=args.shard))
    meta_path.write_text(json.dumps(meta, indent=2))

    print()
    print(f"shard {args.shard}: {len(mine)} unit(s) in {meta['elapsed_sec']}s")
    print(f"  inner scores = {shard_path} ({len(df)} rows)")
    print(f"  metadata     = {meta_path}")
    print(f"  selected C reproduced probe_results_folds.csv in all "
          f"{meta['n_cells_checked']} cell(s) of this shard")
    print(f"  OUTER_TEST rerun vs disk, max |diff| = "
          f"{meta['outer_test_rerun_max_abs_diff']:.3e} (diagnostic)")


if __name__ == "__main__":
    main()
