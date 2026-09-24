#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step8_geometry import (analysis_role_of, fail, git_commit,               # noqa: E402
                            layer_id_of, layer_sweep_all_layers, load_config,
                            load_readout, resolve, resolve_layers, sha256_of,
                            write_json)

STAGE = "a"


def die(msg):
    fail(STAGE, msg)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step8_exp3a.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out = cfg["input"], cfg["outputs"]
    part, tgt = cfg["partition"], cfg["target"]
    streams = cfg["streams"]
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    primary_layer = exp_ctrl["layers"]["readout_layer"]
    layers = resolve_layers(cfg)
    if layer_sweep_all_layers():
        print(f"[layer sweep] config/layer_sweep_mode.yaml: sweep_all_layers = true -- "
              f"analysing all {len(layers)} layers (layer {primary_layer} "
              f"remains primary, every other layer is written analysis_role = exploratory)")
    elif layers != exp_control.exp3a_layers(exp_ctrl):
        print(f"[layer sweep] config/layer_sweep_mode.yaml: target_layers set -- "
              f"analysing {layers} instead of config/exp2_3_control.yaml's layers.exp3a_layers "
              f"(layer {primary_layer} remains primary)")
    interventions = cfg["interventions"]
    ref_condition = exp_ctrl["reference_condition"]
    conditions = exp_control.active_intervention_ids(exp_ctrl)

    Path(resolve(out["step8_dir"])).mkdir(parents=True, exist_ok=True)

    folds_path = resolve(inp["folds_csv"])
    if not folds_path.exists():
        die(f"{inp['folds_csv']} not found -- Step 2 must have run first")
    folds = pd.read_csv(folds_path)
    intruders = folds[folds["partition"] == part["forbidden"]]
    if len(intruders):
        die(f"{len(intruders)} {part['forbidden']} row(s) in {inp['folds_csv']}, which is "
            f"DEV-only by construction. The frozen split has changed; Step 8 will not "
            f"proceed.")
    if set(folds["partition"]) != {part["use"]}:
        die(f"{inp['folds_csv']} contains partition(s) {sorted(set(folds['partition']))}, "
            f"expected only {part['use']}")
    dev = folds[folds["partition"] == part["use"]].copy()
    if len(dev) != part["expected_n"]:
        die(f"{len(dev)} {part['use']} participants in {inp['folds_csv']}, "
            f"expected {part['expected_n']}")
    if dev["outer_fold"].isna().any():
        die("a DEV participant has no outer_fold")
    if dev["participant_id"].duplicated().any():
        die("duplicate participant_id in the DEV partition")
    dev["outer_fold"] = dev["outer_fold"].astype(int)
    fold_of = dict(zip(dev["participant_id"], dev["outer_fold"]))
    diagnosis_of = dict(zip(dev["participant_id"], dev[tgt["column"]]))
    bad_labels = set(dev[tgt["column"]]) - {tgt["positive_class"], tgt["negative_class"]}
    if bad_labels:
        die(f"unexpected diagnosis label(s) {sorted(bad_labels)} -- Step 8 expects "
            f"{tgt['positive_class']}/{tgt['negative_class']}")
    print(f"[cohort] {len(dev)} {part['use']} participants, "
          f"{int((dev[tgt['column']] == tgt['positive_class']).sum())} "
          f"{tgt['positive_class']} / "
          f"{int((dev[tgt['column']] == tgt['negative_class']).sum())} "
          f"{tgt['negative_class']} ({tgt['class_display_names'][tgt['negative_class']]}), "
          f"folds {sorted(dev['outer_fold'].unique())}")

    man_path = resolve(inp["feature_manifest_csv"])
    if not man_path.exists():
        die(f"{inp['feature_manifest_csv']} not found -- Step 4 must have run first")
    man = pd.read_csv(man_path)
    dev_man = man[man["partition"] == part["use"]]
    have = set(zip(dev_man["condition"], dev_man["stream"]))
    want = {(c, s) for c in [ref_condition] + conditions for s in streams}
    missing_datasets = sorted(want - have)
    if missing_datasets:
        die("the Step 4 feature manifest has no rows for "
            f"{missing_datasets}. Experiment 3A needs the counterfactual features: set the "
            "active synthetic conditions to enabled: true in config/step4_features.yaml and "
            "re-run Step 4 (which needs Step 6's audio on disk first).")

    ok_status = set(interventions["acceptable_feature_status"])
    count_cols = [c for c in interventions["segment_count_columns"] if c in dev_man.columns]
    lookup = {}
    for row in dev_man.itertuples(index=False):
        lookup[(row.participant_id, row.condition, row.stream)] = {
            "path": row.feature_path, "status": row.status,
            "counts": tuple(getattr(row, c) for c in count_cols),
        }

    unpaired, mismatched = [], []
    for pid in dev["participant_id"]:
        for stream in streams:
            base = lookup.get((pid, ref_condition, stream))
            if base is None or base["status"] not in ok_status:
                unpaired.append(f"{pid}/{stream}/{ref_condition}"
                                f"{'' if base is None else ' [' + str(base['status']) + ']'}")
                continue
            for cond in conditions:
                got = lookup.get((pid, cond, stream))
                if got is None or got["status"] not in ok_status:
                    unpaired.append(f"{pid}/{stream}/{cond}"
                                    f"{'' if got is None else ' [' + str(got['status']) + ']'}")
                    continue
                if interventions["assert_matching_feature_status"] \
                        and got["status"] != base["status"]:
                    mismatched.append(f"{pid}/{stream}/{cond}: status "
                                      f"{base['status']} vs {got['status']}")
                if interventions["assert_matching_pooled_segment_counts"] \
                        and got["counts"] != base["counts"]:
                    mismatched.append(f"{pid}/{stream}/{cond}: {count_cols} "
                                      f"{base['counts']} vs {got['counts']}")
    if unpaired and interventions["assert_pair_exists_for_every_subject"]:
        die(f"{len(unpaired)} missing or unusable feature(s); a displacement cannot be paired "
            f"for: {', '.join(unpaired[:20])}"
            f"{' ...' if len(unpaired) > 20 else ''}. Nothing is dropped silently -- fix "
            f"Step 4/Step 6 or decide explicitly how the cohort handles them. Acceptable "
            f"statuses are {sorted(ok_status)}.")
    if mismatched:
        die(f"{len(mismatched)} pair(s) were pooled over DIFFERENT segment sets, so their "
            f"displacement would confound the nuisance with a change of which audio was "
            f"averaged: {'; '.join(mismatched[:10])}"
            f"{' ...' if len(mismatched) > 10 else ''}")
    n_noted = sum(1 for v in lookup.values() if v["status"] != "ok")
    if n_noted:
        print(f"[pairing] {n_noted} manifest row(s) carry a non-'ok' but acceptable status "
              f"{sorted(ok_status - {'ok'})}; every pair's status and segment counts match")

    seg_path = resolve(inp["synthetic_segment_manifest_csv"])
    if not interventions["assert_step6_timestamp_identity"]:
        print("[timestamps] SKIPPED by config")
    elif not seg_path.exists():
        print(f"[timestamps] SKIPPED: {inp['synthetic_segment_manifest_csv']} does not exist. "
              f"Step 6's own gate asserts the identity; it cannot be re-checked here.")
    else:
        seg = pd.read_csv(seg_path)
        seg = seg[seg["participant_id"].isin(set(dev["participant_id"]))]
        offenders = []
        for stream in interventions["timestamp_identity_streams"]:
            sub = seg[seg["stream"] == stream]
            if not len(sub):
                continue
            piv = sub.pivot_table(index=["participant_id", "segment_id"],
                                  columns="condition", values=["start_sec", "end_sec"],
                                  aggfunc="first")
            for col in ("start_sec", "end_sec"):
                present = [c for c in [ref_condition] + conditions if (col, c) in piv.columns]
                if len(present) < 2:
                    continue
                block = piv[[(col, c) for c in present]]
                differs = block.nunique(axis=1, dropna=False) > 1
                if bool(differs.any()):
                    offenders.append(f"{stream}/{col}: {int(differs.sum())} segment(s)")
                if block.isna().any().any():
                    offenders.append(f"{stream}/{col}: missing segment in some condition")
        if offenders:
            die("Step 6 timestamps are NOT identical across conditions: "
                + "; ".join(sorted(set(offenders)))
                + ". The displacement would then confound the nuisance with a different "
                  "slice of audio.")
        print(f"[timestamps] identical across {1 + len(conditions)} conditions for "
              f"{interventions['timestamp_identity_streams']}")

    mi_path = resolve(inp["model_index_csv"])
    if not mi_path.exists():
        die(f"{inp['model_index_csv']} not found -- Step 5 must have run first")
    mi = pd.read_csv(mi_path)
    mi = mi[(mi["condition"] == cfg["readout"]["model_condition"])
            & (mi["stream"].isin(streams)) & (mi["layer"].isin(layers))]
    n_folds = dev["outer_fold"].nunique()
    expect_models = len(streams) * len(layers) * n_folds
    if len(mi) != expect_models:
        die(f"{len(mi)} frozen model(s) in {inp['model_index_csv']} for "
            f"streams={streams} layers={layers} condition="
            f"{cfg['readout']['model_condition']}, expected {expect_models}")

    if cfg["layers"]["assert_primary_layer_is_step5_selection"]:
        best_path = resolve(inp["best_layer_csv"])
        if best_path.exists():
            best = pd.read_csv(best_path)
            chosen = sorted(set(int(x) for x in best["layer"])) if "layer" in best else []
            if chosen and set(chosen) != {primary_layer}:
                print(f"[layers] NOTE: config primary_layer={primary_layer} but "
                      f"{inp['best_layer_csv']} selected {chosen} -- proceeding on "
                      f"{primary_layer} regardless, per the prespecification policy above")
            else:
                print(f"[layers] primary layer {primary_layer} == Step 5's "
                      f"selection {chosen}")
        else:
            print(f"[layers] {inp['best_layer_csv']} absent -- primary-layer agreement not "
                  f"re-checked here")

    readout_rows = []
    for row in mi.itertuples(index=False):
        if cfg["readout"]["verify_sha256"]:
            digest = sha256_of(resolve(row.model_path))
            if digest != row.sha256:
                die(f"{row.model_path} does not match its sha256 in "
                    f"{inp['model_index_csv']} -- the frozen model has changed since Step 5")
        rd = load_readout(row.model_path, cfg, STAGE)
        readout_rows.append({
            "stream": row.stream, "layer": int(row.layer),
            "layer_id": layer_id_of(cfg, row.layer),
            "analysis_role": analysis_role_of(cfg, row.layer, primary_layer),
            "outer_fold": int(row.outer_fold),
            "model_condition": row.condition,
            "model_path": row.model_path, "sha256": row.sha256,
            "pipeline": rd["pipeline_description"],
            "classes_": ";".join(str(c) for c in rd["classes_"]),
            "ad_class_index": rd["ad_class_index"],
            "ad_orientation_sign": rd["ad_orientation_sign"],
            "coordinate_system": rd["coordinate_system"],
            "w_eff_norm": rd["w_eff_norm"],
            "coef_norm": rd["coef_norm"],
            "scale_min": float(rd["scale_"].min()),
            "scale_max": float(rd["scale_"].max()),
            "selected_hyperparameter": row.selected_hyperparameter,
            "n_train": int(row.n_train), "n_test": int(row.n_test),
            "primary_metric": row.primary_metric, "primary_value": row.primary_value,
            "refit_here": False,
        })
    readouts = pd.DataFrame(readout_rows)
    signs = sorted(set(readouts["ad_orientation_sign"]))
    print(f"[readout] {len(readouts)} frozen pipelines verified; AD orientation sign(s) "
          f"{signs} (+1 = decision_function already scores AD positive)")
    if len(signs) > 1:
        print("[readout] NOTE: the orientation is not the same in every fold. That is "
              "handled per model, but it is unusual and worth reading the report for.")

    rows = []
    n_checked = 0
    for stream in streams:
        for layer in layers:
            for cond in conditions:
                for pid in dev["participant_id"]:
                    base = lookup[(pid, ref_condition, stream)]
                    got = lookup[(pid, cond, stream)]
                    rows.append({
                        "participant_id": pid,
                        "partition": part["use"],
                        "outer_fold": fold_of[pid],
                        "diagnosis": diagnosis_of[pid],
                        "diagnosis_display": tgt["class_display_names"][diagnosis_of[pid]],
                        "stream": stream,
                        "layer": layer,
                        "layer_id": layer_id_of(cfg, layer),
                        "analysis_role": analysis_role_of(cfg, layer, primary_layer),
                        "condition": cond,
                        "reference_condition": ref_condition,
                        "intervention_orientation": interventions["orientation"],
                        "original_feature_path": base["path"],
                        "intervened_feature_path": got["path"],
                        "original_feature_status": base["status"],
                        "intervened_feature_status": got["status"],
                        "model_path": str(readouts[(readouts["stream"] == stream)
                                                   & (readouts["layer"] == layer)
                                                   & (readouts["outer_fold"] == fold_of[pid])]
                                          ["model_path"].iloc[0]),
                        "status": "ok",
                    })
    index = pd.DataFrame(rows)

    want_shape = (cfg["layers"]["n_layers_in_npz"], cfg["layers"]["hidden_dim"])
    bad = []
    for path in sorted(set(index["original_feature_path"]) | set(index["intervened_feature_path"])):
        with np.load(resolve(path), allow_pickle=False) as z:
            emb = z["embeddings"]
            if tuple(emb.shape) != want_shape:
                bad.append(f"{path}: shape {tuple(emb.shape)}")
                continue
            if not np.isfinite(emb).all():
                bad.append(f"{path}: non-finite")
                continue
            if "layer_ids" in z:
                ids = [str(x) for x in z["layer_ids"]]
                for layer in layers:
                    if ids[int(layer)] != layer_id_of(cfg, layer):
                        bad.append(f"{path}: row {layer} labelled {ids[int(layer)]}")
        n_checked += 1
    if bad:
        die(f"{len(bad)} bad feature file(s): {'; '.join(bad[:10])}"
            f"{' ...' if len(bad) > 10 else ''}")
    print(f"[features] {n_checked} .npz verified at {want_shape[0]} x {want_shape[1]}, finite")

    if (index["partition"] != part["use"]).any():
        die(f"a non-{part['use']} row reached the geometry index")
    forbidden_pids = set(man[man["partition"] == part["forbidden"]]["participant_id"])
    leaked = forbidden_pids & set(index["participant_id"])
    if leaked:
        die(f"{len(leaked)} {part['forbidden']} participant(s) in the index: {sorted(leaked)[:5]}")
    if index["original_feature_path"].str.contains(part["forbidden"]).any() or \
            index["intervened_feature_path"].str.contains(part["forbidden"]).any():
        die(f"a {part['forbidden']} feature path reached the geometry index")

    index_path = resolve(out["geometry_index_csv"])
    index.to_csv(index_path, index=False)
    readout_path = resolve(out["readout_index_csv"])
    readouts.to_csv(readout_path, index=False)

    n_units = len(streams) * len(layers) * len(conditions)
    write_json(out["run_metadata_json"].replace(".json", "_index.json"), {
        "stage": "step8a_build_geometry_index",
        "n_dev": len(dev), "n_units": n_units, "n_index_rows": len(index),
        "streams": streams, "layers": layers, "primary_layer": primary_layer,
        "conditions": conditions, "reference_condition": ref_condition,
        "intervention_orientation": interventions["orientation"],
        "coordinate_system": cfg["readout"]["coordinate_system"],
        "w_eff_formula": cfg["readout"]["w_eff_formula"],
        "n_frozen_readouts": len(readouts), "models_refitted": 0,
        "final_test_used": False,
        "device": "cpu",
        "host": platform.node(), "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "git_commit": git_commit(),
    })

    print()
    print(f"work units  = {n_units}  ({len(streams)} streams x {len(layers)} layer(s) x "
          f"{len(conditions)} condition(s))")
    print(f"index       = {out['geometry_index_csv']} ({len(index)} rows)")
    print(f"readouts    = {out['readout_index_csv']} ({len(readouts)} frozen pipelines, "
          f"0 refitted)")
    print(f"FINAL_TEST  = NOT USED ({len(forbidden_pids)} {part['forbidden']} participants "
          f"held out of every path, feature and model)")


if __name__ == "__main__":
    main()
