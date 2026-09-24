#!/usr/bin/env python3
import argparse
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
    print(f"\nSTEP 5a FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def inspect_npz(path, expect_shape):
    if not path.exists():
        return "MISSING", f"no such file: {path}", None
    try:
        with np.load(path, allow_pickle=False) as z:
            emb = z["embeddings"]
            layer_ids = [str(x) for x in z["layer_ids"]]
            meta = json.loads(str(z["meta_json"]))
    except Exception as exc:
        return "UNREADABLE", f"{type(exc).__name__}: {exc}", None
    if list(emb.shape) != list(expect_shape):
        return "BAD_SHAPE", f"shape {tuple(emb.shape)} != {tuple(expect_shape)}", None
    if not np.isfinite(emb).all():
        return "NON_FINITE", f"{int((~np.isfinite(emb)).sum())} non-finite value(s)", None
    if len(layer_ids) != expect_shape[0]:
        return "BAD_LAYER_IDS", f"{len(layer_ids)} layer ids for {expect_shape[0]} layers", None
    return "ok", "", int(meta.get("total_valid_hubert_frames", 0))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step5_probing.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out, val = cfg["input"], cfg["outputs"], cfg["validation"]
    part, tgt = cfg["partition"], cfg["target"]
    streams = cfg["streams"]
    expect_shape = val["assert_feature_shape"]

    cv_cfg = load_config(resolve(inp["cv_config"]))
    n_outer = cv_cfg["n_outer"]

    resolve(out["step5_dir"]).mkdir(parents=True, exist_ok=True)

    folds = pd.read_csv(resolve(inp["folds_csv"]))
    print(f"folds_fixed.csv: {len(folds)} rows, "
          f"partitions {sorted(folds['partition'].unique())}")

    forbidden = folds[folds["partition"] == part["forbidden"]]
    if len(forbidden):
        fail(f"{len(forbidden)} {part['forbidden']} row(s) in {inp['folds_csv']} -- "
             f"Step 5 is DEV only")

    dev = folds[folds["partition"] == part["use"]].copy()
    if len(dev) != val["assert_n_dev"]:
        fail(f"N_DEV == {len(dev)}, expected {val['assert_n_dev']}")
    if dev["participant_id"].duplicated().any():
        dup = dev.loc[dev["participant_id"].duplicated(), "participant_id"].tolist()
        fail(f"duplicate participant_id(s) in the fold table: {dup}")

    if dev["outer_fold"].isna().any():
        missing = dev.loc[dev["outer_fold"].isna(), "participant_id"].tolist()
        fail(f"{len(missing)} DEV participant(s) have no outer_fold: {missing}")
    fold_ids = sorted(int(f) for f in dev["outer_fold"].unique())
    if fold_ids != list(range(n_outer)):
        fail(f"outer_fold values {fold_ids} != the {n_outer} folds config/5foldncv.yaml declares")

    fcfg = cfg["features"]
    multi_condition = "conditions_source" in fcfg
    exp_ctrl = None
    condition_meta = None
    if multi_condition:
        if fcfg["conditions_source"] != "exp_control":
            fail(f"features.conditions_source={fcfg['conditions_source']!r} not supported "
                 f"(only 'exp_control' is implemented)")
        exp_ctrl = load_config(resolve(inp["exp_control_config"]))
        conditions = ([exp_ctrl["reference_condition"]]
                      + exp_control.active_intervention_ids(exp_ctrl))
        condition_meta = exp_ctrl["active_conditions"]
        condition_col = "audio_condition"
    else:
        conditions = [fcfg["condition"]]
        condition_col = "condition"

    label_lookup = None
    if multi_condition:
        if tgt.get("label_source") != "synthetic_qc_csv":
            fail("features.conditions_source requires target.label_source: synthetic_qc_csv")
        qc = pd.read_csv(resolve(tgt["qc_csv"]))
        p_key, c_key = tgt.get("qc_join_keys", ["participant_id", "condition"])
        qc = qc[qc[c_key].isin(conditions)][[p_key, c_key, tgt["column"]]].drop_duplicates(
            subset=[p_key, c_key])
        dup = qc[qc.duplicated(subset=[p_key, c_key], keep=False)]
        if len(dup):
            fail(f"{tgt['qc_csv']} has more than one {tgt['column']} row for the same "
                 f"({p_key}, {c_key}) pair, e.g. {dup[[p_key, c_key]].iloc[0].to_dict()}")
        label_lookup = {(r[p_key], r[c_key]): r[tgt["column"]] for r in qc.to_dict("records")}

        missing_labels = [(pid, c) for pid in dev["participant_id"] for c in conditions
                           if (pid, c) not in label_lookup]
        if missing_labels:
            fail(f"{len(missing_labels)} (participant, condition) pair(s) have no "
                 f"{tgt['column']} in {tgt['qc_csv']}, e.g. {missing_labels[:5]}")

        vals = np.array(list(label_lookup.values()), dtype=float)
        if not np.isfinite(vals).all():
            fail(f"{tgt['column']} in {tgt['qc_csv']} has "
                 f"{int((~np.isfinite(vals)).sum())} non-finite value(s)")
        print(f"DEV: {len(dev)} participants, {n_outer} frozen outer folds, "
              f"{len(conditions)} audio condition(s), {tgt['column']} per condition:")
        for c in conditions:
            cvals = np.array([label_lookup[(pid, c)] for pid in dev["participant_id"]])
            print(f"    {c:<20} mean={cvals.mean():.3f} std={cvals.std():.3f} "
                  f"min={cvals.min():.3f} max={cvals.max():.3f}")
    else:
        label_source = tgt.get("label_source", "folds_csv")
        if label_source != "folds_csv":
            labels_df = pd.read_csv(resolve(label_source))[["participant_id", tgt["column"]]]
            before = len(dev)
            dev = dev.merge(labels_df, on="participant_id", how="left")
            if len(dev) != before:
                fail(f"joining {label_source} onto folds_fixed.csv changed row count "
                     f"{before} -> {len(dev)} -- duplicate participant_id in {label_source}?")
            if dev[tgt["column"]].isna().any():
                missing = dev.loc[dev[tgt["column"]].isna(), "participant_id"].tolist()
                fail(f"{len(missing)} DEV participant(s) have no {tgt['column']} in "
                     f"{label_source}: {missing}")

        if tgt["task"] == "classification":
            labels = sorted(dev[tgt["column"]].unique())
            if set(labels) != {tgt["positive_class"], tgt["negative_class"]}:
                fail(f"{tgt['column']} values {labels} != "
                     f"{{{tgt['positive_class']}, {tgt['negative_class']}}}")
            print(f"DEV: {len(dev)} participants, {n_outer} frozen outer folds, "
                  f"{tgt['positive_class']}={int((dev[tgt['column']] == tgt['positive_class']).sum())} "
                  f"{tgt['negative_class']}={int((dev[tgt['column']] == tgt['negative_class']).sum())}")
        else:
            vals = dev[tgt["column"]].astype(float)
            if not np.isfinite(vals).all():
                fail(f"{tgt['column']} has non-finite value(s) for "
                     f"{int((~np.isfinite(vals)).sum())} DEV participant(s)")
            print(f"DEV: {len(dev)} participants, {n_outer} frozen outer folds, "
                  f"{tgt['column']}: mean={vals.mean():.3f} std={vals.std():.3f} "
                  f"min={vals.min():.3f} max={vals.max():.3f}")

    manifest = pd.read_csv(resolve(inp["feature_manifest_csv"]))
    if fcfg.get("assert_condition_column_present", True) \
            and "condition" not in manifest.columns:
        fail(f"{inp['feature_manifest_csv']} has no `condition` column, so Experiment 1 "
             f"cannot prove which condition(s) it is probing. Re-run Step 4.")
    man_dev = manifest[manifest["partition"] == part["use"]]

    available = sorted(man_dev["condition"].unique())
    missing_conditions = [c for c in conditions if c not in available]
    if missing_conditions:
        fail(f"the manifest holds conditions {available} but not {missing_conditions}, "
             f"which this target's features: block says it probes")
    man_dev = man_dev[man_dev["condition"].isin(conditions)]
    dropped = [c for c in available if c not in conditions]
    if dropped:
        print(f"features: probing {len(conditions)} condition(s) "
              f"({', '.join(conditions)}); {len(dropped)} manifest condition(s) excluded "
              f"({', '.join(dropped)})")

    uniq_key = ["participant_id", "stream", "condition"] if multi_condition \
        else ["participant_id", "stream"]
    uniq_flag = "assert_one_row_per_participant_stream_condition" if multi_condition \
        else "assert_one_row_per_participant_stream"
    if fcfg.get(uniq_flag, True):
        counts = man_dev.groupby(uniq_key).size()
        many = counts[counts > 1]
        if len(many):
            fail(f"{len(many)} {tuple(uniq_key)} combination(s) have more than one "
                 f"manifest row, e.g. {list(many.index[:5])}. A lookup would silently keep "
                 f"one of them; Step 5 will not guess which.")

    if multi_condition:
        if fcfg.get("assert_feature_path_matches_condition", True):
            def expected_substring(cid):
                if cid == exp_ctrl["reference_condition"]:
                    return "/original/"
                meta = condition_meta[cid]
                return f"/{meta['distortion']}/{meta['strength']}/"

            bad_examples = []
            for cid in conditions:
                sub = man_dev[man_dev["condition"] == cid]
                marker = expected_substring(cid)
                wrong = sub[~sub["feature_path"].astype(str).str.contains(marker, regex=False)]
                if len(wrong):
                    bad_examples.append((cid, marker, wrong["feature_path"].iloc[0]))
            if bad_examples:
                cid, marker, example = bad_examples[0]
                fail(f"{len(bad_examples)} condition(s) have feature path(s) that don't "
                     f"contain their expected substring, e.g. condition {cid} expected "
                     f"{marker!r} in {example}")
    else:
        marker = fcfg.get("assert_feature_path_contains")
        if marker:
            wrong = man_dev[~man_dev["feature_path"].astype(str).str.contains(marker)]
            if len(wrong):
                fail(f"{len(wrong)} {conditions[0]} feature path(s) do not contain {marker!r}, "
                     f"e.g. {wrong['feature_path'].iloc[0]}. The manifest's condition label "
                     f"and its path disagree.")

    if multi_condition:
        paths = {(r.participant_id, r.stream, r.condition): r.feature_path
                 for r in man_dev.itertuples() if r.stream in streams}
    else:
        paths = {(r.participant_id, r.stream): r.feature_path
                 for r in man_dev.itertuples() if r.stream in streams}

    def target_y_single(r):
        if tgt["task"] == "classification":
            return int(getattr(r, tgt["column"]) == tgt["positive_class"])
        return float(getattr(r, tgt["column"]))

    rows = []
    for r in dev.sort_values("participant_id").itertuples():
        for stream in streams:
            for condition in conditions:
                key = (r.participant_id, stream, condition) if multi_condition \
                    else (r.participant_id, stream)
                y = float(label_lookup[(r.participant_id, condition)]) if multi_condition \
                    else target_y_single(r)
                base = {"participant_id": r.participant_id, "partition": part["use"],
                        "stream": stream, "outer_fold": int(r.outer_fold),
                        "diagnosis": r.diagnosis, "y": y,
                        condition_col: condition}
                rel = paths.get(key)
                if rel is None:
                    rows.append({**base, "feature_path": "", "n_layers": "", "hidden_dim": "",
                                 "total_valid_hubert_frames": "",
                                 "status": "NO_MANIFEST_ROW",
                                 "detail": f"no {stream}/{condition} row in "
                                           f"{Path(inp['feature_manifest_csv']).name}"})
                    continue
                status, detail, frames = inspect_npz(resolve(rel), expect_shape)
                rows.append({**base, "feature_path": rel,
                             "n_layers": expect_shape[0] if status == "ok" else "",
                             "hidden_dim": expect_shape[1] if status == "ok" else "",
                             "total_valid_hubert_frames": "" if frames is None else frames,
                             "status": status, "detail": detail})

    index = pd.DataFrame(rows)
    index_path = resolve(out["probe_index_csv"])
    index.to_csv(index_path, index=False)

    audit_key = ["stream", condition_col, "status"] if multi_condition else ["stream", "status"]
    audit = (index.groupby(audit_key).size().reset_index(name="n")
             .sort_values(audit_key))
    audit.to_csv(resolve(out["feature_audit_csv"]), index=False)

    print()
    for stream in streams:
        sub = index[index["stream"] == stream]
        ok = int((sub["status"] == "ok").sum())
        print(f"  {stream:<5} {ok}/{len(sub)} features ok")

    bad = index[index["status"] != "ok"]
    if len(bad):
        print(f"\n{len(bad)} unusable feature(s):", file=sys.stderr)
        for row in bad.head(25).to_dict("records"):
            cond_label = row.get(condition_col, "")
            print(f"  {row['stream']:<5} {cond_label:<20} {row['participant_id']}: "
                  f"{row['status']} {row['detail']}", file=sys.stderr)
        fail(f"{len(bad)} participant-stream-condition(s) have no usable feature. "
             f"They are listed in {out['probe_index_csv']} with a status, NOT dropped -- "
             f"section 9 of mcp/step5.md forbids silently probing a smaller cohort. "
             f"Fix Step 4 or decide explicitly how the cohort handles them.")

    n_conditions = len(conditions)
    n_units = len(streams) * cfg["layers"]["n_layers"] * n_conditions
    n_units_expected = cfg["sharding"].get("n_units_expected")
    if n_units_expected is not None:
        if n_units != n_units_expected:
            fail(f"{len(streams)} streams x {cfg['layers']['n_layers']} layers x "
                 f"{n_conditions} condition(s) = {n_units} probes, but "
                 f"sharding.n_units_expected is {n_units_expected}")
    else:
        print(f"  sharding.n_units_expected not set (multi-condition target) -- "
              f"{len(streams)} streams x {cfg['layers']['n_layers']} layers x "
              f"{n_conditions} condition(s) = {n_units} units computed at runtime")

    print()
    print(f"  index    = {out['probe_index_csv']} ({len(index)} rows)")
    print(f"  audit    = {out['feature_audit_csv']}")
    print(f"  work     = {len(streams)} streams x {cfg['layers']['n_layers']} layers x "
          f"{n_conditions} condition(s) = {n_units} layer-wise probes x {n_outer} outer folds")
    print(f"  {part['forbidden']} used = NO")
    print("\nSTATUS: PASS")


if __name__ == "__main__":
    main()
