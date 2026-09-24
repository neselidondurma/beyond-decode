#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import (apply_exp_control, fail, git_commit,             # noqa: E402
                            layer_candidates, layer_id_of, load_config,
                            load_layer_embedding, load_readout, resolve,
                            sha256_of, write_json)

STAGE = "a"


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    args = ap.parse_args()

    cfg = apply_exp_control(load_config(resolve(args.config)))
    inp, out = cfg["input"], cfg["outputs"]
    part, tgt = cfg["partition"], cfg["target"]
    st, dcfg = cfg["steering"], cfg["direction"]
    streams = list(cfg["streams"])
    k, readout_layer = int(st["layer_k"]), int(st["readout_layer"])
    layers = layer_candidates(cfg)
    if layers != [k]:
        print(f"[layer sweep] analysing steering layers {layers} (primary = {k}); "
              f"every layer other than {k} is written analysis_role = exploratory "
              f"(config/layer_sweep_mode.yaml or exploratory_layer_sweep.enabled)")
    ref_condition = dcfg["reference_condition"]
    conditions = list(dcfg["conditions"])

    Path(resolve(out["step9_dir"])).mkdir(parents=True, exist_ok=True)

    folds = read_csv(inp["folds_csv"], "Step 2")
    intruders = folds[folds["partition"] == part["forbidden"]]
    if len(intruders):
        die(f"{len(intruders)} {part['forbidden']} row(s) in {inp['folds_csv']}, which is "
            f"DEV-only by construction. The frozen split has changed; Step 9 will not "
            f"proceed.")
    if set(folds["partition"]) != {part["use"]}:
        die(f"{inp['folds_csv']} contains partition(s) {sorted(set(folds['partition']))}, "
            f"expected only {part['use']}")
    dev = folds[folds["partition"] == part["use"]].copy()
    if len(dev) != int(part["expected_n"]):
        die(f"{len(dev)} {part['use']} participants, expected {part['expected_n']}")
    if dev["outer_fold"].isna().any():
        die("a DEV participant has no outer_fold")
    if dev["participant_id"].duplicated().any():
        die("duplicate participant_id in the DEV partition")
    dev["outer_fold"] = dev["outer_fold"].astype(int)
    bad = set(dev[tgt["column"]]) - {tgt["positive_class"], tgt["negative_class"]}
    if bad:
        die(f"unexpected diagnosis label(s) {sorted(bad)}")

    fold_of = dict(zip(dev["participant_id"], dev["outer_fold"]))
    diagnosis_of = dict(zip(dev["participant_id"], dev[tgt["column"]]))
    participants = sorted(dev["participant_id"])
    outer_folds = sorted(dev["outer_fold"].unique())
    n_ad = int((dev[tgt["column"]] == tgt["positive_class"]).sum())
    print(f"[cohort]  {len(dev)} {part['use']} participants -- {n_ad} "
          f"{tgt['positive_class']} / {len(dev) - n_ad} {tgt['negative_class']}, "
          f"{len(outer_folds)} outer folds")

    from transformers import AutoConfig
    feat_cfg = load_config(resolve(inp["features_config"]))
    mcfg = feat_cfg["model"]
    token_path = resolve(mcfg["token_path"])
    token = token_path.read_text().strip() if token_path.exists() else None
    n_blocks = AutoConfig.from_pretrained(mcfg["hf_id"], token=token).num_hidden_layers
    if not 0 <= k:
        die(f"steering layer k = {k} is negative")
    if k >= readout_layer:
        die(f"steering layer k = {k} is not upstream of the readout layer "
            f"{readout_layer}. Section 3 of mcp/step9.md: steering AT the readout "
            f"layer is algebraically determined and is not Experiment 3B.")
    traversed = readout_layer - k
    if traversed < 1:
        die("the intervention must pass through at least one transformer block")
    if traversed != int(st["n_blocks_traversed"]):
        die(f"readout_layer - layer_k = {traversed} but n_blocks_traversed says "
            f"{st['n_blocks_traversed']}")
    if st.get("assert_readout_layer_lt_n_transformer_layers", True) \
            and not readout_layer <= n_blocks:
        die(f"readout_layer {readout_layer} is above {n_blocks} (the model's own block "
            f"count) -- no such hidden state exists.")

    traversed_by_layer = {k: traversed}
    for other_k in layers:
        if other_k == k:
            continue
        if not 0 <= other_k:
            die(f"exploratory steering layer {other_k} is negative")
        if other_k >= readout_layer:
            die(f"exploratory steering layer {other_k} is not upstream of the readout "
                f"layer {readout_layer}")
        other_traversed = readout_layer - other_k
        if other_traversed < 1:
            die(f"exploratory steering layer {other_k}: the intervention must pass "
                f"through at least one transformer block")
        traversed_by_layer[other_k] = other_traversed

    best_layer_note, best_layer_agrees = "not available", None
    best_path = resolve(inp["best_layer_csv"])
    if best_path.exists():
        best = pd.read_csv(best_path)
        per_stream = {r.stream: int(r.layer) for r in best.itertuples()}
        best_layer_agrees = all(v == readout_layer for v in per_stream.values())
        best_layer_note = ", ".join(f"{s}={l}" for s, l in sorted(per_stream.items()))
        if not best_layer_agrees:
            print(f"[layers]  NOTE: Step 5's empirical argmax is {best_layer_note}, "
                  f"which differs from the PRESPECIFIED readout layer {readout_layer}. "
                  f"That is recorded, not resolved: the endpoint was prespecified and "
                  f"does not move with the argmax "
                  f"(steering.compare_against_step5_best_layer = "
                  f"{st['compare_against_step5_best_layer']}).")
    print(f"[layers]  steer at hidden_states[{k}] -> replay encoder.layers"
          f"[{k}:{readout_layer}] -> read out at hidden_states[{readout_layer}]; "
          f"{traversed} transformer block(s) traversed; Step 5 argmax: {best_layer_note}")

    man = read_csv(inp["feature_manifest_csv"], "Step 4")
    if (man["partition"] == part["forbidden"]).any():
        n = int((man["partition"] == part["forbidden"]).sum())
        print(f"[features] {n} {part['forbidden']} row(s) in the manifest -- excluded "
              f"here and never read again")
    man = man[man["partition"] == part["use"]]

    acceptable = set(dcfg["acceptable_feature_status"])
    count_cols = [c for c in dcfg["segment_count_columns"] if c in man.columns]
    wanted = [ref_condition] + conditions
    lookup, missing, bad_status = {}, [], []
    for stream in streams:
        for condition in wanted:
            sub = man[(man["stream"] == stream) & (man["condition"] == condition)]
            dup = sub[sub["participant_id"].duplicated()]["participant_id"].tolist()
            if dup:
                die(f"{stream}/{condition}: duplicate manifest row(s) for {dup[:5]}")
            by_pid = sub.set_index("participant_id")
            for pid in participants:
                if pid not in by_pid.index:
                    missing.append(f"{pid}/{stream}/{condition}")
                    continue
                row = by_pid.loc[pid]
                if row["status"] not in acceptable:
                    bad_status.append(f"{pid}/{stream}/{condition}={row['status']}")
                lookup[(pid, stream, condition)] = row
    if missing:
        die(f"{len(missing)} missing feature row(s), e.g. {missing[:8]}. A participant "
            f"without a counterfactual would turn a within-subject displacement into a "
            f"between-subject one, which section 4 of mcp/step9.md forbids by name.")
    if bad_status:
        die(f"{len(bad_status)} feature row(s) with a status outside "
            f"{sorted(acceptable)}, e.g. {bad_status[:8]}")

    print(f"[features] opening {len(lookup)} feature files "
          f"({len(participants)} x {len(streams)} x {len(wanted)}) ...")
    disp_rows, mismatched = [], []
    for stream in streams:
        for pid in participants:
            ref_row = lookup[(pid, stream, ref_condition)]
            ref_path = ref_row["feature_path"]
            load_layer_embedding(ref_path, readout_layer, cfg, STAGE)
            for k_i in layers:
                load_layer_embedding(ref_path, k_i, cfg, STAGE)
                for condition in conditions:
                    row = lookup[(pid, stream, condition)]
                    load_layer_embedding(row["feature_path"], k_i, cfg, STAGE)
                    if k_i == k:
                        if dcfg.get("assert_matching_feature_status", True) \
                                and row["status"] != ref_row["status"]:
                            mismatched.append(f"{pid}/{stream}/{condition}: "
                                              f"{ref_row['status']} vs {row['status']}")
                        if dcfg.get("assert_matching_pooled_segment_counts", True):
                            for c in count_cols:
                                if int(row[c]) != int(ref_row[c]):
                                    mismatched.append(f"{pid}/{stream}/{condition}: {c} "
                                                      f"{ref_row[c]} vs {row[c]}")
                    disp_rows.append({
                        "participant_id": pid, "partition": part["use"],
                        "outer_fold": fold_of[pid], "diagnosis": diagnosis_of[pid],
                        "stream": stream, "condition": condition,
                        "reference_condition": ref_condition,
                        "steering_layer": k_i, "layer_id": layer_id_of(cfg, k_i),
                        "analysis_role": "primary" if k_i == k else "exploratory",
                        "orientation": dcfg["orientation"],
                        "reference_feature_path": ref_path,
                        "intervened_feature_path": row["feature_path"],
                        "feature_status": row["status"],
                        "n_pooled_segments": int(row["n_pooled_segments"])
                        if "n_pooled_segments" in row else -1,
                    })
    if mismatched:
        die(f"{len(mismatched)} ORIGINAL/do(C) pair(s) did not pool the same segments, "
            f"e.g. {mismatched[:6]}. The difference between the two vectors would then "
            f"be partly a difference in what was averaged.")
    print(f"[features] all {len(lookup)} files are "
          f"({st['n_hidden_states']}, {st['hidden_dim']}), finite, correctly ordered; "
          f"{len(disp_rows)} ORIGINAL/do(C) pairs complete")

    feat_cfg = load_config(resolve(inp["features_config"]))
    target_sr = int(feat_cfg["audio"]["target_sample_rate_hz"])
    receptive_field = int(feat_cfg["degenerate"]["hubert_receptive_field_samples"])
    subframe_label = feat_cfg["degenerate"]["subframe_status_label"]

    seg = read_csv(inp["segment_index_csv"], "Step 4")
    seg = seg[(seg["partition"] == part["use"]) & (seg["condition"] == ref_condition)
              & (seg["stream"].isin(streams))].copy()
    if seg.empty:
        die(f"no {ref_condition} segments for {streams} in {inp['segment_index_csv']}")
    synthetic = seg[seg["wav_path"].astype(str).str.contains("/synthetic/")]
    if len(synthetic):
        die(f"{len(synthetic)} synthetic path(s) reached the ORIGINAL segment table, "
            f"e.g. {synthetic['wav_path'].iloc[0]}. Step 9 induces the nuisance movement "
            f"inside the network and never forwards degraded audio.")
    if (seg["sample_rate_hz"] != target_sr).any():
        n = int((seg["sample_rate_hz"] != target_sr).sum())
        die(f"{n} segment(s) are not at {target_sr} Hz")

    usable = seg[seg["status"] == "ok"].copy()
    unusable = seg[seg["status"] != "ok"]
    unexpected = set(unusable["status"]) - {subframe_label}
    if unexpected:
        die(f"unexpected segment status(es) {sorted(unexpected)} -- a missing or "
            f"mis-rated waveform is a failure, not a segment to skip")
    if (usable["n_samples"] < receptive_field).any():
        die("an 'ok' segment is shorter than HuBERT's receptive field")
    absent = [p for p in usable["wav_path"].tolist()[:] if not resolve(p).exists()]
    if absent:
        die(f"{len(absent)} waveform(s) in the segment index do not exist, "
            f"e.g. {absent[:3]}")

    per_pid = usable.groupby(["stream", "participant_id"]).size()
    empty = [(s, p) for s in streams for p in participants
             if (s, p) not in per_pid.index]
    if empty:
        die(f"{len(empty)} (stream, participant) pair(s) have no usable ORIGINAL "
            f"segment, e.g. {empty[:5]}")
    print(f"[audio]   {len(usable)} usable ORIGINAL segments "
          f"({len(unusable)} below the receptive field, excluded from pooling as in "
          f"Step 4), all present at {target_sr} Hz")

    rd = cfg["readout"]
    models = read_csv(inp["model_index_csv"], "Step 5")
    models = models[(models["condition"] == rd["model_condition"])
                    & (models["layer"] == readout_layer)]
    readout_rows, paths_by_stream = [], {}
    for stream in streams:
        paths_by_stream[stream] = set()
        for fold in outer_folds:
            sub = models[(models["stream"] == stream) & (models["outer_fold"] == fold)]
            if len(sub) != 1:
                die(f"{len(sub)} Step 5 model(s) for {stream}/fold {fold}/layer "
                    f"{readout_layer}/condition {rd['model_condition']}, expected 1")
            row = sub.iloc[0]
            if rd.get("verify_sha256", True):
                digest = sha256_of(row["model_path"])
                if digest != row["sha256"]:
                    die(f"{row['model_path']} does not match the sha256 Step 5 recorded "
                        f"({digest[:12]} vs {str(row['sha256'])[:12]}). The frozen AD "
                        f"endpoint has changed since Experiment 1.")
            ro = load_readout(row["model_path"], cfg, STAGE)
            paths_by_stream[stream].add(str(row["model_path"]))
            readout_rows.append({
                "stream": stream, "outer_fold": int(fold), "layer": readout_layer,
                "layer_id": layer_id_of(cfg, readout_layer),
                "condition": rd["model_condition"],
                "model_path": row["model_path"], "sha256": row["sha256"],
                "pipeline": ro["pipeline_description"],
                "classes": str(ro["classes_"]),
                "ad_class_index": ro["ad_class_index"],
                "ad_orientation_sign": ro["ad_orientation_sign"],
                "w_eff_norm": ro["w_eff_norm"],
                "coordinate_system": ro["coordinate_system"],
                "n_train": int(row["n_train"]), "n_test": int(row["n_test"]),
                "selected_hyperparameter": row.get("selected_hyperparameter"),
                "step5_best_layer_matches_readout": best_layer_agrees,
            })
    if len(streams) > 1:
        shared = set.intersection(*paths_by_stream.values())
        if shared:
            die(f"FULL and PAT share {len(shared)} readout model(s), e.g. "
                f"{sorted(shared)[:2]}. The streams are separate analyses (section 9).")
    signs = {r["ad_orientation_sign"] for r in readout_rows}
    print(f"[readout] {len(readout_rows)} frozen pipelines at layer {readout_layer}, "
          f"sha256 verified, AD orientation resolved to {sorted(signs)}, "
          f"streams use disjoint models")

    if cfg["sharding"]["unit"] != "stream_outer_fold":
        die(f"sharding.unit is {cfg['sharding']['unit']!r}; 9a only knows how to shard "
            f"by (stream, outer_fold)")
    units = [(s, int(f)) for s in streams for f in outer_folds]
    shard_of = {u: i for i, u in enumerate(sorted(units))}
    if len(units) != int(cfg["sharding"]["expected_units"]):
        die(f"{len(units)} shard units, config expects "
            f"{cfg['sharding']['expected_units']}")

    readout_index = pd.DataFrame(readout_rows)
    readout_index["shard"] = [shard_of[(r.stream, r.outer_fold)]
                              for r in readout_index.itertuples()]

    model_of = {(r["stream"], r["outer_fold"]): r for r in readout_rows}
    steer_rows = []
    for stream in streams:
        for pid in participants:
            fold = fold_of[pid]
            segs = usable[(usable["stream"] == stream)
                          & (usable["participant_id"] == pid)]
            allsegs = seg[(seg["stream"] == stream) & (seg["participant_id"] == pid)]
            m = model_of[(stream, fold)]
            steer_rows.append({
                "participant_id": pid, "partition": part["use"], "outer_fold": fold,
                "diagnosis": diagnosis_of[pid],
                "diagnosis_display": tgt["class_display_names"][diagnosis_of[pid]],
                "stream": stream, "shard": shard_of[(stream, fold)],
                "steering_layer": k, "readout_layer": readout_layer,
                "n_blocks_traversed": traversed,
                "steering_layers_analysed": ",".join(str(l) for l in layers),
                "n_source_segments": int(len(allsegs)),
                "n_usable_segments": int(len(segs)),
                "n_subframe_segments": int(len(allsegs) - len(segs)),
                "total_samples": int(segs["n_samples"].sum()),
                "reference_feature_path":
                    lookup[(pid, stream, ref_condition)]["feature_path"],
                "feature_status": lookup[(pid, stream, ref_condition)]["status"],
                "model_path": m["model_path"], "model_sha256": m["sha256"],
                "ad_orientation_sign": m["ad_orientation_sign"],
            })
    steering_index = pd.DataFrame(steer_rows)
    displacement_index = pd.DataFrame(disp_rows)
    displacement_index["shard"] = [shard_of[(r.stream, int(r.outer_fold))]
                                   for r in displacement_index.itertuples()]
    segment_index = usable[["participant_id", "stream", "segment_id", "wav_path",
                            "duration_sec", "n_samples", "sample_rate_hz",
                            "n_expected_frames", "status"]].copy()
    segment_index["outer_fold"] = segment_index["participant_id"].map(fold_of)
    segment_index["condition"] = ref_condition
    segment_index["shard"] = [shard_of[(r.stream, int(r.outer_fold))]
                              for r in segment_index.itertuples()]
    segment_index = segment_index.sort_values(["shard", "participant_id", "segment_id"])

    final_ids = set()
    for table in (steering_index, displacement_index, segment_index):
        final_ids |= set(table[table["partition"] == part["forbidden"]]["participant_id"]) \
            if "partition" in table.columns else set()
    if final_ids:
        die(f"{len(final_ids)} {part['forbidden']} participant(s) reached a Step 9 table")

    for key, table in (("steering_index_csv", steering_index),
                       ("displacement_index_csv", displacement_index),
                       ("segment_index_csv", segment_index),
                       ("readout_index_csv", readout_index)):
        path = resolve(out[key])
        path.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(path, index=False)
        print(f"  {out[key]}  ({len(table)} rows)")

    write_json(out["run_metadata_json"], {
        "step": "step9a",
        "experiment": "EXPERIMENT 3B -- ACTIVATION STEERING THROUGH FROZEN HuBERT",
        "partition": part["use"],
        "n_participants": len(participants),
        "final_test_used": False,
        "streams": streams,
        "steering_layer": k,
        "steering_layers_analysed": layers,
        "layer_sweep_active": layers != [k],
        "readout_layer": readout_layer,
        "n_blocks_traversed": traversed,
        "n_blocks_traversed_by_layer": {str(l): t for l, t in traversed_by_layer.items()},
        "steering_site": st["site"]["description"],
        "relative_to_layer_norm": st["site"]["relative_to_layer_norm"],
        "alphas": [float(a) for a in st["alphas"]],
        "reference_condition": ref_condition,
        "conditions": conditions,
        "direction_estimator": dcfg["estimator"],
        "scale_estimator": st["scale"]["estimator"],
        "step5_best_layer": best_layer_note,
        "step5_best_layer_matches_readout": best_layer_agrees,
        "readout_layer_is_prespecified": bool(st["readout_layer_is_prespecified"]),
        "n_shard_units": len(units),
        "n_feature_files_checked": len(lookup),
        "n_usable_segments": int(len(usable)),
        "hf_id": feat_cfg["model"]["hf_id"],
        "config": str(args.config),
        "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(),
        "host": platform.node(),
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
    })
    print(f"\n[step9a] OK -- {len(steering_index)} (stream, participant) units over "
          f"{len(units)} shards; {len(displacement_index)} displacement pairs; "
          f"no {part['forbidden']} data was read.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
