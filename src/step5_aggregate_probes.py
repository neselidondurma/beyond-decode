#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 5c FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def read_shards(pattern, shards):
    frames = []
    for s in shards:
        path = resolve(pattern.format(shard=s))
        if not path.exists():
            fail(f"missing shard output {path} -- shard {s} did not finish")
        frames.append(pd.read_csv(path))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step5_probing.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out, layers_cfg, tgt = cfg["outputs"], cfg["layers"], cfg["target"]
    streams, n_layers = cfg["streams"], layers_cfg["n_layers"]
    cv_cfg = load_config(resolve(cfg["input"]["cv_config"]))
    primary = cv_cfg[tgt["task"]]["primary_metric"]
    ddof = cfg["metrics"]["summary_std_ddof"]

    shard_dir = resolve(out["shard_dir"])
    metas = sorted(shard_dir.glob("run_metadata_shard*.json"))
    if not metas:
        fail(f"no shard metadata in {out['shard_dir']} -- run 02_run_probes.sh first")
    meta_list = [json.loads(p.read_text()) for p in metas]

    sizes = {m["num_shards"] for m in meta_list}
    if len(sizes) != 1:
        fail(f"{out['shard_dir']} holds shards from runs with different array sizes "
             f"{sorted(sizes)}. Delete results/hubert/step5/shards/ and re-run 02.")
    num_shards = sizes.pop()
    shards = sorted(m["shard"] for m in meta_list)
    if shards != list(range(num_shards)):
        fail(f"shards {shards} present but the array declared {num_shards} tasks -- "
             f"task(s) {sorted(set(range(num_shards)) - set(shards))} did not finish")

    multi_condition = "audio_condition" in out["fold_columns"]
    audio_conditions = sorted({ac for m in meta_list for ac in m.get("audio_conditions", [])}) \
        if multi_condition else []

    covered = [u for m in meta_list for u in m["units"]]
    if multi_condition:
        expected = [f"{s}/{layers_cfg['id_pattern'].format(index=l)}/{c}"
                    for s in streams for l in range(n_layers) for c in audio_conditions]
    else:
        expected = [f"{s}/{layers_cfg['id_pattern'].format(index=l)}"
                    for s in streams for l in range(n_layers)]
    if sorted(covered) != sorted(expected):
        dupes = sorted({u for u in covered if covered.count(u) > 1})
        missing = sorted(set(expected) - set(covered))
        fail(f"the shards do not cover the grid exactly once "
             f"(missing={missing[:10]}, duplicated={dupes[:10]})")
    if any(m["final_test_used"] for m in meta_list):
        fail("a shard recorded final_test_used=True")

    folds = read_shards(out["shard_folds_pattern"], shards)
    preds = read_shards(out["shard_predictions_pattern"], shards)
    models = read_shards(out["shard_models_pattern"], shards)

    ac_key = ["audio_condition"] if multi_condition else []
    sort_folds = ["condition", *ac_key, "stream", "layer", "outer_fold", "metric"]
    folds = folds.sort_values(sort_folds).reset_index(drop=True)
    preds = preds.sort_values(["condition", *ac_key, "stream", "layer", "outer_fold",
                               "participant_id"]).reset_index(drop=True)
    if len(models):
        models = models.sort_values(["condition", *ac_key, "stream", "layer",
                                     "outer_fold"]).reset_index(drop=True)

    folds[out["fold_columns"]].to_csv(resolve(out["folds_csv"]), index=False)
    preds[out["prediction_columns"]].to_csv(resolve(out["predictions_csv"]), index=False)
    models.to_csv(resolve(out["model_index_csv"]), index=False)

    def summarise(g):
        g = g.sort_values("outer_fold")
        return pd.Series({
            "mean": g["value"].mean(),
            "std": g["value"].std(ddof=ddof),
            "n_folds": len(g),
            "fold_values": ";".join(f"{v:.6f}" for v in g["value"]),
        })

    summary = (folds.groupby(["stream", "layer", "layer_id", *ac_key, "condition", "metric"],
                             as_index=False)
               .apply(summarise, include_groups=False)
               .reset_index(drop=True))
    summary = summary.sort_values(["condition", *ac_key, "stream", "metric", "layer"])
    summary[out["summary_columns"]].to_csv(resolve(out["summary_csv"]), index=False)

    keys = ["stream", "layer", "layer_id", *ac_key, "outer_fold", "condition",
            "selected_hyperparameter", "selected_params", "n_train", "n_test"]
    folds_wide = (folds.pivot_table(index=keys, columns="metric", values="value",
                                     aggfunc="first")
                  .reset_index().rename_axis(None, axis=1))
    folds_wide = folds_wide[keys + [m for m in cv_cfg[tgt["task"]]["metrics"]
                                    if m in folds_wide.columns]]
    folds_wide.sort_values(["condition", *ac_key, "stream", "layer", "outer_fold"]).to_csv(
        resolve(out["folds_wide_csv"]), index=False)

    skeys = ["stream", "layer", "layer_id", *ac_key, "condition"]
    wide = summary.pivot_table(index=skeys, columns="metric",
                                values=["mean", "std"], aggfunc="first")
    wide.columns = [f"{metric}_{stat}" for stat, metric in wide.columns]
    wide = wide.reset_index()
    wide.insert(len(skeys), "n_folds", summary.groupby(skeys)["n_folds"].max().values)
    ordered = [f"{m}_{s}" for m in cv_cfg[tgt["task"]]["metrics"] for s in ("mean", "std")]
    wide = wide[skeys + ["n_folds"] + [c for c in ordered if c in wide.columns]]
    wide.sort_values(["condition", *ac_key, "stream", "layer"]).to_csv(
        resolve(out["summary_wide_csv"]), index=False)

    best_group_keys = ["stream", *ac_key]
    real = summary[(summary["condition"] == "real") & (summary["metric"] == primary)]
    best = (real.sort_values([*best_group_keys, "mean", "layer"],
                             ascending=[True] * len(best_group_keys) + [False, True])
            .groupby(best_group_keys, as_index=False).head(1)
            .sort_values(best_group_keys).reset_index(drop=True))
    n_conditions = len(audio_conditions) if multi_condition else 1
    best.insert(0, "selected_on", f"DEV outer-test {primary} mean, {len(streams)} streams "
                                  f"x {n_layers} layers"
                                  + (f" x {n_conditions} audio condition(s)" if multi_condition else "")
                                  + ", all probed")
    best.to_csv(resolve(out["best_layer_csv"]), index=False)

    run_meta = {
        "step": "step5",
        "experiment": f"EXPERIMENT 1 -- {tgt['name'].upper()} LINEAR PROBING",
        "partition": cfg["partition"]["use"],
        "final_test_used": False,
        "target": tgt["name"],
        **({"positive_class": tgt["positive_class"]} if tgt["task"] == "classification" else {}),
        "streams": streams,
        "n_layers": n_layers,
        "n_probes": len(streams) * n_layers * n_conditions,
        "n_outer_folds": meta_list[0]["n_outer"],
        "n_inner_folds": meta_list[0]["n_inner"],
        "seed": meta_list[0]["seed"],
        "model_class": meta_list[0]["model_class"],
        "param_grid": meta_list[0]["param_grid"],
        "metrics": meta_list[0]["metrics"],
        "primary_metric": primary,
        "conditions": sorted({c for m in meta_list for c in m["conditions"]}),
        **({"audio_conditions": audio_conditions} if multi_condition else {}),
        "folds_csv": cfg["input"]["folds_csv"],
        "models_config": cfg["input"]["models_config"],
        "cv_config": cfg["input"]["cv_config"],
        "feature_manifest_csv": cfg["input"]["feature_manifest_csv"],
        "n_shards": num_shards,
        "shard_elapsed_sec": {str(m["shard"]): m["elapsed_sec"] for m in meta_list},
        "total_shard_sec": round(sum(m["elapsed_sec"] for m in meta_list), 1),
        "devices_used": sorted({m["device"] for m in meta_list}),
        "hosts": sorted({m["host"] for m in meta_list}),
        "git_commit": meta_list[0]["git_commit"],
        "sklearn": meta_list[0]["sklearn"],
        "n_models_saved": len(models),
        "best_layer": best.to_dict("records"),
    }
    resolve(out["run_metadata_json"]).write_text(json.dumps(run_meta, indent=2))

    print(f"  folds       = {out['folds_csv']} ({len(folds)} rows)")
    print(f"                {out['folds_wide_csv']} ({len(folds_wide)} rows, one per fold)")
    print(f"  summary     = {out['summary_csv']} ({len(summary)} rows)")
    print(f"                {out['summary_wide_csv']} ({len(wide)} rows, one per probe)")
    print(f"  predictions = {out['predictions_csv']} ({len(preds)} rows)")
    print(f"  model index = {out['model_index_csv']} ({len(models)} models)")
    print(f"  best layer  = {out['best_layer_csv']}")
    print(f"  provenance  = {out['run_metadata_json']}")
    print()
    for row in best.to_dict("records"):
        cond_label = f" {row['audio_condition']:<20}" if multi_condition else ""
        print(f"  best {row['stream']:<5}{cond_label} {row['layer_id']}  "
              f"{primary} = {row['mean']:.4f} +- {row['std']:.4f}")


if __name__ == "__main__":
    main()
