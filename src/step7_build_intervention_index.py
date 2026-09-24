#!/usr/bin/env python3
import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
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
    print(f"\nSTEP 7a FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def require(path, what):
    p = resolve(path)
    if not p.exists():
        fail(f"{path} does not exist -- {what}")
    return p


def inspect_npz(path, expect_shape):
    if not path.exists():
        return "MISSING", f"no such file: {path}"
    try:
        with np.load(path, allow_pickle=False) as z:
            emb = z["embeddings"]
    except Exception as exc:
        return "UNREADABLE", f"{type(exc).__name__}: {exc}"
    if list(emb.shape) != list(expect_shape):
        return "BAD_SHAPE", f"shape {tuple(emb.shape)} != {tuple(expect_shape)}"
    if not np.isfinite(emb).all():
        return "NON_FINITE", f"{int((~np.isfinite(emb)).sum())} non-finite value(s)"
    return "ok", ""


def audit_models(cfg, mdl, tgt, streams, layers, id_pattern):
    import joblib

    index = pd.read_csv(require(cfg["input"]["model_index_csv"],
                                "run Step 5 first (03_aggregate_probe_results.sh)"))
    index = index[index["condition"] == mdl["condition"]]
    by_key = {(r.stream, int(r.layer), int(r.outer_fold)): r for r in index.itertuples()}

    score = tgt["score"]
    rows = []
    for stream in streams:
        for layer in layers:
            layer_id = id_pattern.format(index=layer)
            for fold in sorted({int(f) for f in index["outer_fold"].unique()}):
                key = (stream, layer, fold)
                rel = mdl["path_pattern"].format(models_dir=mdl["dir"],
                                                 condition=mdl["condition"],
                                                 stream=stream, layer_id=layer_id,
                                                 outer_fold=fold)
                row = {"stream": stream, "layer": layer, "layer_id": layer_id,
                       "outer_fold": fold, "model_path": rel, "sha256": "",
                       "estimator_class": "", "classes": "", "sidecar_positive_class": "",
                       "selected_hyperparameter": "", "status": "ok", "detail": ""}
                entry = by_key.get(key)
                if entry is None:
                    row.update(status="NOT_IN_INDEX",
                               detail=f"no row for {key} in {cfg['input']['model_index_csv']}")
                    rows.append(row)
                    continue
                row["selected_hyperparameter"] = entry.selected_hyperparameter
                if str(entry.model_path) != rel:
                    row.update(status="PATH_MISMATCH",
                               detail=f"index says {entry.model_path}, config pattern says {rel}")
                    rows.append(row)
                    continue
                path = resolve(rel)
                if not path.exists():
                    row.update(status="MISSING", detail=f"no such file: {rel}")
                    rows.append(row)
                    continue
                digest = hashlib.sha256(path.read_bytes()).hexdigest()
                row["sha256"] = digest
                if mdl["verify_sha256"] and digest != entry.sha256:
                    row.update(status="SHA256_MISMATCH",
                               detail="model changed on disk since Experiment 1")
                    rows.append(row)
                    continue
                try:
                    pipe = joblib.load(path)
                except Exception as exc:
                    row.update(status="UNREADABLE", detail=f"{type(exc).__name__}: {exc}")
                    rows.append(row)
                    continue
                est = pipe.named_steps.get(score["estimator_step_name"])
                if est is None:
                    row.update(status="NO_ESTIMATOR_STEP",
                               detail=f"pipeline has no step '{score['estimator_step_name']}'")
                    rows.append(row)
                    continue
                row["estimator_class"] = type(est).__name__
                if type(est).__name__ != score["expect_estimator_class"]:
                    row.update(status="WRONG_ESTIMATOR",
                               detail=f"{type(est).__name__} is not "
                                      f"{score['expect_estimator_class']}; its decision "
                                      f"function is not an AD log-odds")
                    rows.append(row)
                    continue
                classes = [int(c) for c in pipe.classes_]
                row["classes"] = ";".join(str(c) for c in classes)
                if classes != list(score["expect_classes"]):
                    row.update(status="BAD_CLASSES",
                               detail=f"classes_ {classes} != {score['expect_classes']}")
                    rows.append(row)
                    continue
                if classes[score["expect_positive_class_index"]] != 1:
                    row.update(status="BAD_ORIENTATION",
                               detail="AD (y = 1) is not the positive class of "
                                      "decision_function")
                    rows.append(row)
                    continue
                if mdl["read_sidecar"]:
                    side = path.with_suffix(mdl["sidecar_suffix"])
                    if not side.exists():
                        row.update(status="NO_SIDECAR", detail=f"missing {side.name}")
                        rows.append(row)
                        continue
                    meta = json.loads(side.read_text())
                    row["sidecar_positive_class"] = meta.get("positive_class", "")
                    if score["crosscheck_sidecar_positive_class"] and \
                            meta.get("positive_class") != tgt["positive_class"]:
                        row.update(status="SIDECAR_ORIENTATION",
                                   detail=f"sidecar positive_class="
                                          f"{meta.get('positive_class')!r} != "
                                          f"{tgt['positive_class']!r}")
                        rows.append(row)
                        continue
                rows.append(row)
    return pd.DataFrame(rows)


def audit_timestamps(cfg, conditions, reference, streams, seg_streams, full_streams,
                     partition):
    rows = []
    tol = cfg["validation"]["numeric_tolerance"]

    audit = pd.read_csv(require(cfg["input"]["chunk_audit_csv"],
                                "run Step 4 first (03_aggregate_feature_manifest.sh)"))
    audit = audit[audit["partition"] == partition]
    want = [reference] + list(conditions)
    audit = audit[audit["dataset_id"].isin(
        [f"{c}_{s}" for c in want for s in streams])]
    audit = audit.assign(
        condition=audit["dataset_id"].str.rsplit("_", n=1).str[0])

    for (pid, stream), grp in audit.groupby(["participant_id", "stream"]):
        present = sorted(grp["condition"].unique())
        if present != sorted(want):
            rows.append({"source": "step4_chunk_audit", "participant_id": pid,
                         "stream": stream, "segment_id": "", "status": "CONDITION_MISSING",
                         "detail": f"conditions {present} != {sorted(want)}"})
            continue
        seg_sets = {c: sorted(g["segment_id"].astype(str)) for c, g in grp.groupby("condition")}
        ref_segs = seg_sets[reference]
        for cond in conditions:
            if seg_sets[cond] != ref_segs:
                rows.append({"source": "step4_chunk_audit", "participant_id": pid,
                             "stream": stream, "segment_id": "", "status": "SEGMENT_SET_DIFFERS",
                             "detail": f"{cond}: {len(seg_sets[cond])} segment(s) vs "
                                       f"{len(ref_segs)} in {reference}"})
        for col in ("n_samples", "duration_sec"):
            spread = grp.groupby("segment_id")[col].nunique()
            bad = spread[spread > 1]
            for seg in bad.index:
                rows.append({"source": "step4_chunk_audit", "participant_id": pid,
                             "stream": stream, "segment_id": str(seg),
                             "status": f"{col.upper()}_DIFFERS",
                             "detail": f"{int(bad[seg])} distinct {col} across conditions"})

    seg_path = resolve(cfg["input"]["synthetic_segment_manifest_csv"])
    if not seg_path.exists():
        fail(f"{cfg['input']['synthetic_segment_manifest_csv']} does not exist -- "
             f"run Step 6 (shell_scripts/step6/03_aggregate_synthetic.sh) before Step 7. "
             f"Step 7 will not evaluate a counterfactual whose timestamps it cannot "
             f"prove identical to the original's.")
    seg = pd.read_csv(seg_path)
    seg = seg[(seg["partition"] == partition) & (seg["stream"].isin(seg_streams))]
    if len(seg) == 0 and seg_streams:
        rows.append({"source": "step6_segment_manifest", "participant_id": "", "stream": "",
                     "segment_id": "", "status": "EMPTY",
                     "detail": f"no {partition} rows for streams {seg_streams}"})
    for key in ("start_sec", "end_sec", "start_sample", "end_sample", "n_samples"):
        if key not in seg.columns:
            rows.append({"source": "step6_segment_manifest", "participant_id": "",
                         "stream": "", "segment_id": "", "status": "COLUMN_MISSING",
                         "detail": f"no '{key}' column in "
                                   f"{cfg['input']['synthetic_segment_manifest_csv']}"})
            continue
        spread = seg.groupby(["participant_id", "stream", "segment_id"])[key].nunique()
        for pid, stream, segid in spread[spread > 1].index:
            rows.append({"source": "step6_segment_manifest", "participant_id": pid,
                         "stream": stream, "segment_id": str(segid),
                         "status": f"{key.upper()}_DIFFERS",
                         "detail": "timestamps are not identical across conditions"})

    aud_path = resolve(cfg["input"]["synthetic_audio_manifest_csv"])
    if not aud_path.exists():
        fail(f"{cfg['input']['synthetic_audio_manifest_csv']} does not exist -- "
             f"run Step 6 before Step 7.")
    aud = pd.read_csv(aud_path)
    aud = aud[(aud["partition"] == partition) & (aud["condition"].isin(conditions))]
    for col in ("original_num_samples", "synthetic_num_samples"):
        if col not in aud.columns:
            rows.append({"source": "step6_audio_manifest", "participant_id": "",
                         "stream": ",".join(full_streams), "segment_id": "",
                         "status": "COLUMN_MISSING",
                         "detail": f"no '{col}' column in "
                                   f"{cfg['input']['synthetic_audio_manifest_csv']}"})
            aud = aud.iloc[0:0]
            break
    for r in aud.itertuples():
        if abs(float(r.synthetic_num_samples) - float(r.original_num_samples)) > tol:
            rows.append({"source": "step6_audio_manifest", "participant_id": r.participant_id,
                         "stream": ",".join(full_streams), "segment_id": r.condition,
                         "status": "LENGTH_DIFFERS",
                         "detail": f"{r.synthetic_num_samples} samples vs "
                                   f"{r.original_num_samples} in {reference}"})

    return pd.DataFrame(rows, columns=["source", "participant_id", "stream",
                                       "segment_id", "status", "detail"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step7_exp2.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out, val = cfg["input"], cfg["outputs"], cfg["validation"]
    part, tgt, mdl = cfg["partition"], cfg["target"], cfg["models"]
    streams, layers_cfg = cfg["streams"], cfg["layers"]
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    layers = exp_control.exp2_layers(exp_ctrl)
    id_pattern = layers_cfg["id_pattern"]
    reference = exp_ctrl["reference_condition"]
    conditions = exp_control.active_intervention_ids(exp_ctrl)
    expect_shape = cfg["evaluation"]["assert_feature_shape"]

    resolve(out["step7_dir"]).mkdir(parents=True, exist_ok=True)

    if cfg["assert_matches_step6_config"]:
        step6 = load_config(require(inp["synthetic_config"], "config/step6_synthetic.yaml"))
        for cond in [reference] + conditions:
            if cond not in step6["conditions"]:
                fail(f"condition {cond} is not defined in {inp['synthetic_config']}")
            if cond == reference:
                continue
            want = step6["conditions"][cond]
            got = exp_ctrl["active_conditions"][cond]
            if str(want["distortion"]) != str(got["distortion"]) or \
                    str(want["strength"]) != str(got["strength"]):
                fail(f"condition {cond}: {inp['exp_control_config']} says "
                     f"({got['distortion']}, {got['strength']}) but "
                     f"{inp['synthetic_config']} says "
                     f"({want['distortion']}, {want['strength']}) -- Step 7 would be "
                     f"labelling a different intervention than Step 6 generated")
    print(f"conditions: reference {reference} + {len(conditions)} intervention(s) "
          f"{conditions}  (cross-checked against {inp['synthetic_config']})")

    folds = pd.read_csv(require(inp["folds_csv"], "run Step 2 first"))
    forbidden = folds[folds["partition"] == part["forbidden"]]
    if len(forbidden):
        fail(f"{len(forbidden)} {part['forbidden']} row(s) in {inp['folds_csv']} -- "
             f"Step 7 is {part['use']} only; only Step 11 opens {part['forbidden']}")
    dev = folds[folds["partition"] == part["use"]].copy()
    if len(dev) != val["assert_n_dev"]:
        fail(f"N_DEV == {len(dev)}, expected {val['assert_n_dev']}")
    if dev["participant_id"].duplicated().any():
        fail("duplicate participant_id in the fold table")
    if dev["outer_fold"].isna().any():
        missing = dev.loc[dev["outer_fold"].isna(), "participant_id"].tolist()
        fail(f"{len(missing)} DEV participant(s) have no outer_fold: {missing}")
    labels = sorted(dev[tgt["column"]].unique())
    if set(labels) != {tgt["positive_class"], tgt["negative_class"]}:
        fail(f"{tgt['column']} values {labels} != "
             f"{{{tgt['positive_class']}, {tgt['negative_class']}}}")
    print(f"DEV: {len(dev)} participants, "
          f"{sorted(int(f) for f in dev['outer_fold'].unique())} frozen outer folds, "
          f"{int((dev[tgt['column']] == tgt['positive_class']).sum())} "
          f"{tgt['positive_class']} / "
          f"{int((dev[tgt['column']] == tgt['negative_class']).sum())} "
          f"{tgt['negative_class']}")

    manifest = pd.read_csv(require(inp["feature_manifest_csv"], "run Step 4 first"))
    man = manifest[manifest["partition"] == part["use"]]
    paths = {(r.participant_id, r.condition, r.stream): r.feature_path
             for r in man.itertuples()}
    n_pooled = {(r.participant_id, r.condition, r.stream): r.n_pooled_segments
                for r in man.itertuples()}

    rows = []
    for r in dev.sort_values("participant_id").itertuples():
        for stream in streams:
            for cond in [reference] + conditions:
                spec = exp_ctrl["active_conditions"].get(cond, {})
                rel = paths.get((r.participant_id, cond, stream))
                base = {
                    "participant_id": r.participant_id, "partition": part["use"],
                    "stream": stream, "condition": cond,
                    "is_reference": cond == reference,
                    "concept": spec.get("concept", "none"),
                    "severity": spec.get("strength", "none"),
                    "distortion": spec.get("distortion", "none"),
                    "strength": spec.get("strength", "none"),
                    "outer_fold": int(r.outer_fold),
                    "diagnosis": getattr(r, tgt["column"]),
                    "diagnosis_display":
                        tgt["class_display_names"][getattr(r, tgt["column"])],
                    "y": int(getattr(r, tgt["column"]) == tgt["positive_class"]),
                    "feature_path": rel or "",
                    "n_pooled_segments": n_pooled.get((r.participant_id, cond, stream), ""),
                }
                if rel is None:
                    base.update(status="NO_MANIFEST_ROW",
                                detail=f"no ({cond}, {stream}) row in "
                                       f"{Path(inp['feature_manifest_csv']).name} -- "
                                       f"has Step 4 re-extracted since Step 6 ran?")
                else:
                    status, detail = inspect_npz(resolve(rel), expect_shape)
                    base.update(status=status, detail=detail)
                rows.append(base)

    index = pd.DataFrame(rows)
    index.to_csv(resolve(out["intervention_index_csv"]), index=False)

    seg_mismatch = []
    ok = index[index["status"] == "ok"]
    for (pid, stream), grp in ok.groupby(["participant_id", "stream"]):
        counts = {r.condition: r.n_pooled_segments for r in grp.itertuples()}
        if reference in counts and len({str(v) for v in counts.values()}) > 1:
            seg_mismatch.append(f"{pid}/{stream}: {counts}")

    print()
    for cond in [reference] + conditions:
        for stream in streams:
            sub = index[(index["condition"] == cond) & (index["stream"] == stream)]
            n_ok = int((sub["status"] == "ok").sum())
            print(f"  {cond:<16} {stream:<5} {n_ok}/{len(sub)} features ok")

    bad = index[index["status"] != "ok"]
    if len(bad):
        print(f"\n{len(bad)} unusable feature(s):", file=sys.stderr)
        for row in bad.head(25).to_dict("records"):
            print(f"  {row['condition']:<16} {row['stream']:<5} "
                  f"{row['participant_id']}: {row['status']} {row['detail']}",
                  file=sys.stderr)

    model_audit = audit_models(cfg, mdl, tgt, streams, layers, id_pattern)
    model_audit.to_csv(resolve(out["model_audit_csv"]), index=False)
    bad_models = model_audit[model_audit["status"] != "ok"]
    print()
    print(f"  frozen probes    {int((model_audit['status'] == 'ok').sum())}/"
          f"{len(model_audit)} verified "
          f"(sha256, {tgt['score']['expect_estimator_class']}, "
          f"classes_ {tgt['score']['expect_classes']}, "
          f"{tgt['positive_class']} positive)")
    if len(bad_models):
        for row in bad_models.head(25).to_dict("records"):
            print(f"  {row['stream']:<5} {row['layer_id']} fold {row['outer_fold']}: "
                  f"{row['status']} {row['detail']}", file=sys.stderr)

    ts = audit_timestamps(cfg, conditions, reference, streams,
                          cfg["streams_with_segments"], cfg["streams_whole_recording"],
                          part["use"])
    ts.to_csv(resolve(out["timestamp_audit_csv"]), index=False)
    print(f"  timestamps       {len(ts)} discrepanc(ies) between clean and degraded")
    if len(ts):
        for row in ts.head(25).to_dict("records"):
            print(f"  {row['source']} {row['participant_id']}/{row['stream']}"
                  f"{'/' + row['segment_id'] if row['segment_id'] else ''}: "
                  f"{row['status']} {row['detail']}", file=sys.stderr)

    leaked = (index["partition"] != part["use"]).any()

    n_units = len(streams) * len(conditions)

    expected_rows = len(dev) * len(streams) * len(layers) * len(conditions)
    print()
    print(f"  index      = {out['intervention_index_csv']} ({len(index)} rows)")
    print(f"  models     = {out['model_audit_csv']} ({len(model_audit)} rows)")
    print(f"  timestamps = {out['timestamp_audit_csv']} ({len(ts)} rows)")
    print(f"  work       = {len(streams)} streams x {len(conditions)} interventions "
          f"= {n_units} units, {len(layers)} layers each")
    print(f"  expected   = {expected_rows} subject-effect rows "
          f"({len(dev)} x {len(streams)} x {len(layers)} x {len(conditions)})")
    print(f"  {part['forbidden']} used = NO")

    problems = []
    if len(bad):
        problems.append(f"{len(bad)} participant-condition-stream(s) have no usable "
                        f"feature -- listed in {out['intervention_index_csv']} with a "
                        f"status, NOT dropped: an unpaired subject would silently "
                        f"change the cohort every mean is taken over")
    if seg_mismatch:
        problems.append(f"{len(seg_mismatch)} (participant, stream) pair(s) have "
                        f"different pooled-segment counts across conditions: "
                        f"{seg_mismatch[:5]}")
    if len(bad_models):
        problems.append(f"{len(bad_models)} of the {len(model_audit)} frozen Step 5 "
                        f"probes failed verification -- see {out['model_audit_csv']}")
    if len(ts):
        problems.append(f"{len(ts)} timestamp discrepanc(ies) between clean and "
                        f"degraded -- see {out['timestamp_audit_csv']}. "
                        f"mcp/step7.md requires the same masks/timestamps in both arms")
    if leaked:
        problems.append(f"a non-{part['use']} row reached the index")
    if problems:
        fail("; ".join(problems))

    print("\nSTATUS: PASS")


if __name__ == "__main__":
    main()
