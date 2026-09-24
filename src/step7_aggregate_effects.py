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
    print(f"\nSTEP 7c FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def read_shards(pattern):
    stem = Path(pattern.format(shard="*"))
    paths = sorted(resolve(stem.parent).glob(stem.name))
    if not paths:
        fail(f"no shard files matching {pattern} -- run 02_score_interventions.sh first")
    frames = [pd.read_csv(p) for p in paths]
    return pd.concat(frames, ignore_index=True), paths


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step7_exp2.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out, val = cfg["input"], cfg["outputs"], cfg["validation"]
    part, ev = cfg["partition"], cfg["evaluation"]
    streams = cfg["streams"]
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    layers = exp_control.exp2_layers(exp_ctrl)
    conditions = exp_control.active_intervention_ids(exp_ctrl)
    tol = val["numeric_tolerance"]

    resolve(out["step7_dir"]).mkdir(parents=True, exist_ok=True)

    effects, shard_paths = read_shards(out["shard_effects_pattern"])

    metas = []
    for p in sorted(resolve(Path(out["shard_metadata_pattern"].format(shard="*")).parent)
                    .glob(Path(out["shard_metadata_pattern"].format(shard="*")).name)):
        metas.append(json.loads(p.read_text()))
    if not metas:
        fail("no shard metadata -- 02_score_interventions.sh did not finish")
    sizes = {m["num_shards"] for m in metas}
    if len(sizes) != 1:
        fail(f"the shards claim different array sizes {sorted(sizes)} -- a stale shard "
             f"from an earlier --array is on disk; delete {out['shard_dir']} and re-run 7b")
    n_shards = sizes.pop()
    if len(metas) != n_shards:
        fail(f"{len(metas)} shard metadata file(s) for an array of {n_shards} -- "
             f"shard(s) {sorted(set(range(n_shards)) - {m['shard'] for m in metas})} "
             f"never finished")
    if any(m["final_test_used"] for m in metas):
        fail(f"a shard recorded final_test_used = true -- Step 7 is {part['use']} only")
    if any(m["models_refitted"] for m in metas):
        fail("a shard recorded models_refitted = true -- Step 7 must reuse the frozen "
             "Step 5 probes and never refit")

    units = sorted(u for m in metas for u in m["units"])
    want_units = sorted(f"{s}/{c}" for s in streams for c in conditions)
    if units != want_units:
        fail(f"the shards cover {units}, expected each of {want_units} exactly once")

    key = ["subject_id", "stream", "layer", "condition"]
    dup = effects[effects.duplicated(key, keep=False)]
    if len(dup):
        fail(f"{len(dup)} duplicate (subject, stream, layer, condition) row(s), e.g. "
             f"{dup[key].head(3).to_dict('records')}")

    folds_fixed = pd.read_csv(resolve(inp["folds_csv"]))
    dev = folds_fixed[folds_fixed["partition"] == part["use"]]
    fold_by_pid = dict(zip(dev["participant_id"], dev["outer_fold"]))
    n_subjects = len(dev)

    expected = n_subjects * len(streams) * len(layers) * len(conditions)
    if len(effects) != expected:
        counts = effects.groupby(["stream", "condition"])["subject_id"].nunique()
        fail(f"{len(effects)} subject-effect rows, expected {expected} "
             f"({n_subjects} subjects x {len(streams)} streams x {len(layers)} layers "
             f"x {len(conditions)} conditions). Subjects per configuration:\n{counts}")

    missing = []
    got = effects.groupby(["stream", "layer", "condition"])["subject_id"].apply(set)
    want_subjects = set(dev["participant_id"])
    for k, have in got.items():
        if have != want_subjects:
            missing.append((k, sorted(want_subjects - have)[:5], sorted(have - want_subjects)[:5]))
    if missing:
        fail(f"{len(missing)} configuration(s) do not cover every subject exactly once, "
             f"e.g. {missing[0]}")
    if sorted(effects["layer"].unique()) != sorted(layers):
        fail(f"layers {sorted(effects['layer'].unique())} != the configured {layers}")

    wrong_fold = effects[effects["fold"] != effects["subject_id"].map(fold_by_pid)]
    if len(wrong_fold):
        fail(f"{len(wrong_fold)} row(s) were scored by a fold that is not the "
             f"subject's OUTER_TEST fold -- every DEV score must be out of fold")

    recomputed = effects["z_degraded"] - effects["z_clean"]
    if not np.allclose(recomputed, effects["delta_z"], atol=tol, rtol=0):
        n_bad = int((np.abs(recomputed - effects["delta_z"]) > tol).sum())
        fail(f"{n_bad} row(s) where delta_z != z_degraded - z_clean")
    flips = (effects["pred_clean"] != effects["pred_degraded"]).astype(int)
    if not (flips == effects["prediction_flip"]).all():
        fail("prediction_flip disagrees with pred_clean != pred_degraded")
    if (effects["partition"] != part["use"]).any():
        fail(f"a non-{part['use']} row reached the corpus table")

    roles = cfg["layers"]["analysis_role"]
    primary = exp_ctrl["layers"]["readout_layer"]
    want_role = np.where(effects["layer"] == primary, roles["primary"], roles["exploratory"])
    if not (effects["analysis_role"].to_numpy() == want_role).all():
        fail(f"analysis_role does not mark layer {primary} as "
             f"'{roles['primary']}' and every other layer as '{roles['exploratory']}'")

    effects = effects[out["subject_effect_columns"]].sort_values(
        ["stream", "condition", "layer", "subject_id"]).reset_index(drop=True)
    target = resolve(out["subject_effects_csv"])
    effects.to_csv(target, index=False)

    run_meta = {
        "step": "step7c_aggregate_effects",
        "n_rows": len(effects),
        "n_subjects": n_subjects,
        "streams": streams, "layers": layers, "conditions": conditions,
        "reference_condition": exp_ctrl["reference_condition"],
        "primary_layer": primary,
        "partition": part["use"], "final_test_used": part["final_test_used"],
        "models_refitted": cfg["models"]["refit"],
        "delta_definition": ev["delta_definition"],
        "n_shards": n_shards,
        "shard_files": [str(p.relative_to(REPO_ROOT)) for p in shard_paths],
        "devices_used": sorted({m["device"] for m in metas}),
        "git_commit": metas[0].get("git_commit", "unknown"),
    }
    resolve(out["run_metadata_json"]).write_text(json.dumps(run_meta, indent=2))

    print(f"  shards      = {n_shards}, covering {len(want_units)} (stream, condition) "
          f"unit(s) exactly once")
    print(f"  effects     = {out['subject_effects_csv']} ({len(effects)} rows)")
    print(f"                {n_subjects} subjects x {len(streams)} streams x "
          f"{len(layers)} layers x {len(conditions)} conditions")
    print(f"  paired      = every subject appears once per configuration, "
          f"always in its own OUTER_TEST fold")
    print(f"  provenance  = {out['run_metadata_json']}")
    print(f"  {part['forbidden']} used = NO")
    print("\nSTATUS: PASS")


if __name__ == "__main__":
    main()
