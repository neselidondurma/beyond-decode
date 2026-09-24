#!/usr/bin/env python3
import argparse
import hashlib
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


class Report:

    def __init__(self):
        self.lines = []
        self.checks = []

    def say(self, text=""):
        self.lines.append(text)
        print(text)

    def check(self, name, ok, detail=""):
        self.checks.append((name, bool(ok), detail))
        return bool(ok)

    @property
    def passed(self):
        return all(ok for _, ok, _ in self.checks)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step5_probing.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out, val = cfg["input"], cfg["outputs"], cfg["validation"]
    part, tgt, mdl = cfg["partition"], cfg["target"], cfg["models"]
    streams, n_layers = cfg["streams"], cfg["layers"]["n_layers"]
    cv_cfg = load_config(resolve(inp["cv_config"]))
    primary = cv_cfg[tgt["task"]]["primary_metric"]
    grid = load_config(resolve(inp["models_config"]))["models"][cfg["model"]["from_models_config"]]
    R = Report()

    for key in ("folds_csv", "summary_csv", "predictions_csv", "model_index_csv",
                "probe_index_csv", "run_metadata_json"):
        if not resolve(out[key]).exists():
            print(f"\nSTEP 5d FAILED: {out[key]} does not exist -- "
                  f"run 03_aggregate_probe_results.sh first", file=sys.stderr)
            sys.exit(1)

    folds_fixed = pd.read_csv(resolve(inp["folds_csv"]))
    index = pd.read_csv(resolve(out["probe_index_csv"]))
    folds = pd.read_csv(resolve(out["folds_csv"]))
    summary = pd.read_csv(resolve(out["summary_csv"]))
    preds = pd.read_csv(resolve(out["predictions_csv"]))
    models = pd.read_csv(resolve(out["model_index_csv"]))
    run_meta = json.loads(resolve(out["run_metadata_json"]).read_text())

    multi_condition = "audio_condition" in out["fold_columns"]
    audio_conditions = sorted(folds["audio_condition"].unique()) if multi_condition else []
    n_conditions = len(audio_conditions) if multi_condition else 1

    real_folds = folds[folds["condition"] == "real"]
    real_preds = preds[preds["condition"] == "real"]
    dev = folds_fixed[folds_fixed["partition"] == part["use"]].copy()
    fold_by_pid = dict(zip(dev["participant_id"], dev["outer_fold"]))

    qc_labels = None
    if multi_condition:
        qc = pd.read_csv(resolve(tgt["qc_csv"]))
        p_key, c_key = tgt.get("qc_join_keys", ["participant_id", "condition"])
        qc_labels = (qc[[p_key, c_key, tgt["column"]]]
                     .rename(columns={p_key: "participant_id", c_key: "audio_condition"}))
    else:
        label_source = tgt.get("label_source", "folds_csv")
        if label_source != "folds_csv":
            labels_df = pd.read_csv(resolve(label_source))[["participant_id", tgt["column"]]]
            dev = dev.merge(labels_df, on="participant_id", how="left")

    R.check("N_DEV == 166", len(dev) == val["assert_n_dev"], f"{len(dev)}")
    R.check("every DEV participant has an outer fold",
            dev["outer_fold"].notna().all() and not dev["participant_id"].duplicated().any(),
            f"{dev['outer_fold'].nunique()} distinct folds")
    n_outer = dev["outer_fold"].nunique()
    R.check("outer folds unchanged from Step 2",
            sorted(dev["outer_fold"].unique()) == sorted(real_folds["outer_fold"].unique()),
            f"folds_fixed {sorted(dev['outer_fold'].unique())}")

    R.check("index is DEV only", (index["partition"] == part["use"]).all(),
            f"{index['partition'].nunique()} partition(s)")
    R.check("no participant silently dropped", (index["status"] == "ok").all(),
            f"{int((index['status'] != 'ok').sum())} non-ok row(s)")
    expected_index_len = len(dev) * n_conditions
    for stream in streams:
        sub = index[index["stream"] == stream]
        label = f"{stream} features for every participant" + \
            (f" x {n_conditions} condition(s)" if multi_condition else "")
        R.check(label,
                len(sub) == expected_index_len
                and set(sub["participant_id"]) == set(dev["participant_id"]),
                f"{len(sub)}/{expected_index_len}")
    shape_ok = ((index["n_layers"] == val["assert_feature_shape"][0]).all()
                and (index["hidden_dim"] == val["assert_feature_shape"][1]).all())
    R.check(f"feature shape == {val['assert_feature_shape'][0]} x "
            f"{val['assert_feature_shape'][1]}", shape_ok)
    pred_col = "probability" if tgt["task"] == "classification" else "y_pred"
    R.check("no NaN / Inf in any result",
            np.isfinite(real_folds["value"]).all() and np.isfinite(real_preds[pred_col]).all(),
            f"{int((~np.isfinite(real_folds['value'])).sum())} non-finite metric value(s)")

    probe_key = ["stream", "layer"] + (["audio_condition"] if multi_condition else [])
    probes = real_folds.groupby(probe_key).ngroups
    expected_n_probes = val.get("assert_n_probes", len(streams) * n_layers * n_conditions)
    R.check(f"{expected_n_probes} layer-wise probes",
            probes == expected_n_probes,
            f"{probes} = {real_folds['stream'].nunique()} streams x "
            f"{real_folds['layer'].nunique()} layers"
            + (f" x {real_folds['audio_condition'].nunique()} condition(s)" if multi_condition else ""))
    per_probe = real_folds.groupby(probe_key + ["metric"])["outer_fold"].nunique()
    R.check(f"{val['assert_outer_folds_per_probe']} outer folds in every probe",
            (per_probe == val["assert_outer_folds_per_probe"]).all(),
            f"min {int(per_probe.min())}, max {int(per_probe.max())}")
    R.check("layers 0..%d all probed" % (n_layers - 1),
            sorted(real_folds["layer"].unique()) == list(range(n_layers)),
            f"{real_folds['layer'].nunique()} layers")

    want_metrics = set(cv_cfg[tgt["task"]]["metrics"])
    R.check("metrics from config/5foldncv.yaml",
            set(real_folds["metric"]) == want_metrics,
            f"{sorted(set(real_folds['metric']))}")
    R.check(f"primary metric is {primary}", primary in set(real_folds["metric"]))

    hp_name = cfg["model"]["report_hyperparameter"]
    allowed = set(grid["params"][hp_name])
    got = set(real_folds["selected_hyperparameter"].dropna())
    R.check(f"selected {hp_name} always from the config grid", got <= allowed,
            f"selected {sorted(got)} from grid {sorted(allowed)}")
    in_grid = True
    for p in real_folds["selected_params"].dropna().unique():
        for k, v in json.loads(p).items():
            if str(v) not in {str(x) for x in grid["params"][k.replace("model__", "")]}:
                in_grid = False
    R.check("every selected parameter is in the config grid", in_grid,
            f"class {grid['class']}")

    counts = real_preds.groupby(probe_key)["participant_id"].agg(["count", "nunique"])
    R.check("every participant predicted exactly once per probe",
            (counts["count"] == len(dev)).all() and (counts["nunique"] == len(dev)).all(),
            f"{int(counts['count'].min())}..{int(counts['count'].max())} rows per probe")
    wrong_fold = real_preds[real_preds["outer_fold"] !=
                            real_preds["participant_id"].map(fold_by_pid)]
    R.check("every prediction comes from that participant's OUTER_TEST fold",
            len(wrong_fold) == 0, f"{len(wrong_fold)} mismatched row(s)")
    if multi_condition:
        y_true_ok = real_preds.merge(qc_labels, on=["participant_id", "audio_condition"], how="left")
        R.check(f"y_true matches the measured {tgt['column']} for its own audio_condition",
                np.allclose(y_true_ok["y_true"], y_true_ok[tgt["column"]]))
    else:
        y_true_ok = real_preds.merge(dev[["participant_id", tgt["column"]]], on="participant_id")
        if tgt["task"] == "classification":
            R.check("y_true matches the frozen diagnosis label",
                    ((y_true_ok["y_true"] == 1) ==
                     (y_true_ok[tgt["column"]] == tgt["positive_class"])).all())
        else:
            R.check(f"y_true matches the frozen {tgt['column']} label",
                    np.allclose(y_true_ok["y_true"], y_true_ok[tgt["column"]]))

    expected_n_models = mdl.get("expect_n_models", len(streams) * n_layers * n_conditions * n_outer)
    R.check(f"{expected_n_models} probes saved", len(models) == expected_n_models,
            f"{len(models)} in {out['model_index_csv']}")
    missing_files, bad_hash = [], []
    for row in models.to_dict("records"):
        p = resolve(row["model_path"])
        if not p.exists():
            missing_files.append(row["model_path"])
        elif hashlib.sha256(p.read_bytes()).hexdigest() != row["sha256"]:
            bad_hash.append(row["model_path"])
    R.check("every saved model is on disk", not missing_files,
            f"{len(missing_files)} missing")
    R.check("every saved model matches its sha256", not bad_hash,
            f"{len(bad_hash)} changed since the run")
    model_fold_key = ["stream", "layer", "outer_fold"] + (["audio_condition"] if multi_condition else [])
    joined = models.merge(
        real_folds[real_folds["metric"] == primary][
            model_fold_key + ["selected_hyperparameter", "value"]],
        on=model_fold_key, suffixes=("_model", "_fold"))
    R.check("saved model matches the fold that produced it",
            len(joined) == len(models)
            and (joined["selected_hyperparameter_model"] ==
                 joined["selected_hyperparameter_fold"]).all()
            and np.allclose(joined["primary_value"], joined["value"]),
            f"{len(joined)} joined")

    final_test_pids = set()
    man = resolve(inp["feature_manifest_csv"])
    if man.exists():
        m = pd.read_csv(man)
        final_test_pids = set(m[m["partition"] == part["forbidden"]]["participant_id"])
    leaked = []
    for key in ("folds_csv", "summary_csv", "folds_wide_csv", "summary_wide_csv",
                "predictions_csv", "model_index_csv", "probe_index_csv",
                "run_metadata_json", "best_layer_csv"):
        path = resolve(out[key])
        if not path.exists():
            continue
        text = path.read_text()
        if part["forbidden"] in text:
            if key == "run_metadata_json":
                continue
            leaked.append(f"{out[key]} (partition name)")
        hits = [p for p in final_test_pids if p in text]
        if hits:
            leaked.append(f"{out[key]} ({len(hits)} FINAL_TEST participant id(s))")
    R.check(f"no {part['forbidden']} participant in any Step 5 artefact", not leaked,
            "; ".join(leaked) if leaked else f"{len(final_test_pids)} held out")
    R.check("run metadata records final_test_used = false",
            run_meta.get("final_test_used") is False)

    real_summary = summary[(summary["condition"] == "real") & (summary["metric"] == primary)]
    report_keys = [(s, ac) for s in streams for ac in audio_conditions] if multi_condition \
        else [(s, None) for s in streams]
    best = {}
    for stream, ac in report_keys:
        sub = real_summary[real_summary["stream"] == stream]
        if multi_condition:
            sub = sub[sub["audio_condition"] == ac]
        if len(sub):
            best[(stream, ac)] = sub.sort_values(["mean", "layer"],
                                                  ascending=[False, True]).iloc[0]

    R.say()
    R.say("=" * 78)
    R.say(f"EXPERIMENT 1 -- {tgt['name'].upper()} LINEAR PROBING")
    R.say("=" * 78)
    R.say()
    R.say(f"model        = {grid['class']}  ({hp_name} in "
          f"{grid['params'][hp_name]}, from {inp['models_config']})")
    if multi_condition:
        R.say(f"partition    = {part['use']}  ({len(dev)} participants, "
              f"{tgt['column']} regressed per audio_condition against "
              f"{tgt['qc_csv']}, {n_conditions} condition(s))")
    elif tgt["task"] == "classification":
        R.say(f"partition    = {part['use']}  ({len(dev)} participants, "
              f"{int((dev[tgt['column']] == tgt['positive_class']).sum())} "
              f"{tgt['class_display_names'][tgt['positive_class']]} / "
              f"{int((dev[tgt['column']] == tgt['negative_class']).sum())} "
              f"{tgt['class_display_names'][tgt['negative_class']]})")
    else:
        R.say(f"partition    = {part['use']}  ({len(dev)} participants, "
              f"{tgt['column']} mean={dev[tgt['column']].mean():.3f} "
              f"std={dev[tgt['column']].std():.3f})")
    R.say(f"streams      = {', '.join(streams)}")
    R.say(f"layers       = {n_layers}")
    R.say(f"outer folds  = {n_outer}  (frozen, {inp['folds_csv']})")
    R.say(f"inner folds  = {cv_cfg['n_inner']}  (built inside each OUTER_TRAIN, "
          f"seed {cv_cfg['seed']})")
    R.say(f"probes       = {probes}  ({len(streams)} streams x {n_layers} layers"
          + (f" x {n_conditions} audio condition(s)" if multi_condition else "") + ")")
    R.say()
    for stream, ac in report_keys:
        label = f"{stream}/{ac}" if multi_condition else stream
        if (stream, ac) not in best:
            R.say(f"best {label} layer = -- (no results)")
            continue
        b = best[(stream, ac)]
        R.say(f"best {label} layer = {b['layer_id']}")
        R.say(f"  {primary.replace('_', ' ')} = {b['mean']:.4f} +- {b['std']:.4f}")
        R.say(f"  folds            = {b['fold_values'].replace(';', ', ')}")
        other = real_summary[real_summary["stream"] == stream]
        if multi_condition:
            other = other[other["audio_condition"] == ac]
        for metric in sorted(want_metrics - {primary}):
            row = summary[(summary["condition"] == "real") & (summary["stream"] == stream)
                          & (summary["metric"] == metric) & (summary["layer"] == b["layer"])]
            if multi_condition:
                row = row[row["audio_condition"] == ac]
            if len(row):
                R.say(f"  {metric:<16} = {row.iloc[0]['mean']:.4f} +- "
                      f"{row.iloc[0]['std']:.4f}")
        R.say(f"  layer range      = {other['mean'].min():.4f} .. "
              f"{other['mean'].max():.4f} over all {n_layers} layers")
        R.say()

    R.say("OUTPUT")
    R.say(f"  results      = {out['folds_csv']} ({len(folds)} rows)")
    R.say(f"                 {out['summary_csv']} ({len(summary)} rows)")
    R.say(f"                 {out['folds_wide_csv']} (one row per fold)")
    R.say(f"                 {out['summary_wide_csv']} (one row per probe, "
          f"{primary}_mean / _std)")
    R.say(f"  predictions  = {out['predictions_csv']} ({len(preds)} rows)")
    model_path_shape = mdl["path_pattern"].format(
        models_dir=mdl["dir"], condition="<condition>", stream="<stream>",
        layer_id="<layer_id>", outer_fold="<k>", audio_condition="<audio_condition>")
    R.say(f"  models       = {model_path_shape}")
    R.say(f"                 {len(models)} fitted "
          f"{cfg['cv']['pipeline']} pipelines, indexed in {out['model_index_csv']}")
    R.say(f"  best layer   = {out['best_layer_csv']}")
    R.say(f"  provenance   = {out['run_metadata_json']}")
    R.say(f"  device       = {', '.join(run_meta.get('devices_used', []))} "
          f"(sklearn lbfgs -- no GPU stage in Step 5)")
    R.say()
    R.say(f"FINAL_TEST used = NO   ({len(final_test_pids)} "
          f"{part['forbidden']} participants held out of every fit, scaler, "
          f"grid search and artefact)")
    R.say()
    R.say("VALIDATION")
    for name, ok, detail in R.checks:
        R.say(f"  {'PASS' if ok else 'FAIL'}  {name:<52} {detail}")
    R.say()
    R.say(f"STATUS = {'PASS' if R.passed else 'FAIL'}")
    R.say()

    report_path = resolve(out["validation_report_txt"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(R.lines) + "\n")
    print(f"Report written to {report_path}")

    if not R.passed:
        print("\nSTEP 5 VALIDATION FAILED -- these probing results must not be reported.",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
