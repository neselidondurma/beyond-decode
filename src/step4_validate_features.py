#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step4_pooling import n_valid_frames, pooling_self_test  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

OK_STATUSES = ("ok", "ok_subframe_excluded")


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


def validate_npz(path, cfg, rep_shape):
    try:
        with np.load(path, allow_pickle=False) as z:
            emb = z["embeddings"]
            layer_ids = z["layer_ids"]
            meta = json.loads(str(z["meta_json"]))
    except Exception as exc:
        return False, f"unreadable: {exc}", {}
    if list(emb.shape) != list(rep_shape):
        return False, f"shape {emb.shape} != {tuple(rep_shape)}", meta
    if not np.isfinite(emb).all():
        n = int((~np.isfinite(emb)).sum())
        return False, f"{n} non-finite value(s)", meta
    if len(layer_ids) != rep_shape[0]:
        return False, f"{len(layer_ids)} layer ids for {rep_shape[0]} layers", meta
    if int(meta.get("total_valid_hubert_frames", 0)) <= 0:
        return False, "total_valid_hubert_frames <= 0", meta
    return True, "", meta


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step4_features.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]
    val = cfg["validation"]
    rep_shape = val["assert_feature_shape"]
    R = Report()

    index = pd.read_csv(resolve(out["extraction_index_csv"]))
    manifest = pd.read_csv(resolve(out["feature_manifest_csv"]))
    audit = pd.read_csv(resolve(out["chunk_audit_csv"]))
    segments = pd.read_csv(resolve(out["segment_index_csv"]))
    short_audit = pd.read_csv(resolve(out["short_audio_audit_csv"]))
    failures = pd.read_csv(resolve(out["failures_csv"]))
    with open(resolve(out["run_metadata_json"])) as f:
        run_meta = json.load(f)
    model_meta = run_meta.get("model_meta", {})
    preflight = run_meta.get("preflight", {})

    pooling_ok, pooling_checks = pooling_self_test(
        tolerance=float(cfg["pooling"]["unit_test_tolerance"]))
    R.check("pooling_unit_test", pooling_ok,
            f"{sum(1 for _, ok, _ in pooling_checks if ok)}/{len(pooling_checks)} "
            f"sub-checks passed")

    written = manifest[manifest["status"].isin(OK_STATUSES)]
    bad_files, layer_conventions, frames_by_key = [], set(), {}
    for row in written.to_dict("records"):
        ok, detail, meta = validate_npz(resolve(row["feature_path"]), cfg, rep_shape)
        if not ok:
            bad_files.append((row["feature_path"], detail))
            continue
        layer_conventions.add(meta.get("layer_convention", ""))
        frames_by_key[(row["dataset_id"], row["participant_id"])] = \
            int(meta["total_valid_hubert_frames"])
    R.check("feature_shape", not bad_files and len(written) > 0,
            f"{len(written) - len(bad_files)}/{len(written)} files are "
            f"{tuple(rep_shape)}, finite, with a positive frame count"
            + (f"; first failure: {bad_files[0]}" if bad_files else "")
            + ("; NO FEATURES FOUND" if not len(written) else ""))
    R.check("layer_count", preflight.get("n_hidden_states_observed") == val["assert_layer_count"],
            f"model returned {preflight.get('n_hidden_states_observed')} hidden states "
            f"(preflight, observed not assumed)")
    R.check("finite_embeddings", not bad_files and len(written) > 0,
            f"no NaN or Inf in any of the {len(written)} written feature(s)"
            + ("; NO FEATURES FOUND" if not len(written) else ""))
    R.check("single_layer_convention", len(layer_conventions) == 1,
            f"{len(layer_conventions)} distinct layer convention(s) across the tree"
            + ("; expected exactly 1" if len(layer_conventions) != 1 else ""))

    audit_keys = (set(zip(audit["dataset_id"], audit["participant_id"]))
                  if len(audit) else set())
    uncovered = sorted(k for k in frames_by_key if k not in audit_keys)
    R.check("audit_covers_every_feature", not uncovered,
            f"{len(frames_by_key) - len(uncovered)}/{len(frames_by_key)} written "
            f"features have chunk-audit rows"
            + (f"; first uncovered: {uncovered[0]}" if uncovered else ""))

    pooled = audit[audit["status"] == "ok"] if len(audit) else audit
    summed = (pooled.groupby(["dataset_id", "participant_id"])[
        "n_valid_hubert_frames"].sum().to_dict() if len(pooled) else {})
    mismatches = [(key, total, summed.get(key, 0))
                  for key, total in frames_by_key.items()
                  if summed.get(key, 0) != total]
    R.check("frames_match_audit", not mismatches and bool(frames_by_key),
            f"{len(frames_by_key) - len(mismatches)}/{len(frames_by_key)} participants' "
            f"total_valid_hubert_frames equal the sum of their audit rows"
            + (f"; first: {mismatches[0]}" if mismatches else "")
            + ("; NO FEATURES TO CHECK" if not frames_by_key else ""))

    family = cfg["model"].get("family", "wav2vec2_style")
    chunk_len = int(float(cfg["windowing"]["chunk_seconds"])
                    * int(cfg["audio"]["target_sample_rate_hz"]))
    padding_hits = []
    for row in pooled.to_dict("records"):
        n = int(row["n_samples"])
        expected = sum(n_valid_frames(min(chunk_len, n - s), family)
                       for s in range(0, n, chunk_len))
        if expected != int(row["n_valid_hubert_frames"]):
            padding_hits.append((row["segment_id"], row["n_valid_hubert_frames"],
                                 expected))
    R.check("no_padding", not padding_hits and len(pooled) > 0,
            f"every pooled segment's frame count equals its natural-duration "
            f"prediction ({len(pooled)} segments checked)"
            + (f"; first surplus: {padding_hits[0]}" if padding_hits else "")
            + ("; NO SEGMENTS TO CHECK" if not len(pooled) else ""))

    leaks = [r["feature_path"] for r in written.to_dict("records")
             if f"/{r['partition']}/" not in str(r["feature_path"])]
    R.check("partition_isolation", not leaks,
            f"every feature path carries its own partition directory"
            + (f"; first leak: {leaks[0]}" if leaks else ""))

    root = resolve(out["feature_root"]) / cfg["model"]["key"]
    on_disk = {str(p.resolve()) for p in root.rglob("*.npz")} if root.exists() else set()
    in_manifest = {str(resolve(p).resolve()) for p in written["feature_path"]}
    orphans = sorted(on_disk - in_manifest)
    absent = sorted(in_manifest - on_disk)
    R.check("manifest_matches_disk", not orphans and not absent,
            f"{len(on_disk)} npz on disk, {len(in_manifest)} in the manifest; "
            f"{len(orphans)} orphan(s), {len(absent)} missing"
            + (f"; first orphan: {Path(orphans[0]).name}" if orphans else ""))

    idx_keys = set(zip(index["dataset_id"], index["participant_id"]))
    man_keys = set(zip(manifest["dataset_id"], manifest["participant_id"]))
    missing_rows = manifest[manifest["status"] == "MISSING"]
    incomplete = manifest[manifest["status"] == cfg["degenerate"]["incomplete_status_label"]]
    R.check("dataset_completeness",
            idx_keys == man_keys and missing_rows.empty and incomplete.empty,
            f"{len(man_keys)}/{len(idx_keys)} participant-datasets accounted for; "
            f"{len(missing_rows)} MISSING, {len(incomplete)} INCOMPLETE")

    conditions = sorted(segments["condition"].unique())
    align_ok, align_detail = True, ""
    for stream in sorted(segments["stream"].unique()):
        s = segments[segments["stream"] == stream]
        ref = None
        for condition in sorted(s["condition"].unique()):
            ids = (s[s["condition"] == condition]
                   .groupby("participant_id")["segment_id"].apply(list).to_dict())
            if ref is None:
                ref = ids
            elif ids != ref:
                align_ok = False
                align_detail = f"{stream}/{condition} segment ids differ from ORIGINAL"
    if not align_detail:
        align_detail = (f"{len(conditions)} enabled condition(s) share identical segment "
                        f"ids per stream"
                        + (" (trivially true with a single condition)"
                           if len(conditions) == 1 else ""))
    R.check("cross_condition_segment_alignment", align_ok, align_detail)

    R.check("overlap_is_zero", float(cfg["windowing"]["overlap_seconds"]) == 0.0,
            f"overlap_seconds = {cfg['windowing']['overlap_seconds']}")
    R.check("no_zero_chunk_fallback", cfg["degenerate"]["zero_chunk_fallback"] == "none",
            "no zeros, no FULL substitute, no population average for a "
            "participant with no usable audio (section 37)")
    R.check("model_frozen",
            bool(preflight.get("eval_mode")) and not preflight.get("any_param_requires_grad", True),
            f"eval_mode={preflight.get('eval_mode')}, "
            f"any_param_requires_grad={preflight.get('any_param_requires_grad')}")

    chunk_seconds = float(cfg["windowing"]["chunk_seconds"])
    R.say()
    R.say("=" * 78)
    R.say("SHORT-AUDIO AUDIT")
    R.say("=" * 78)
    R.say()
    R.say("  Natural segmentation durations. chunk_seconds is a COMPUTATIONAL")
    R.say("  MAXIMUM and is not what makes a segment short: a 2 s PAT chunk is")
    R.say("  valid and simply produces fewer HuBERT frames.")
    R.say()
    for row in short_audit.to_dict("records"):
        R.say(f"  {row['dataset_id']}  ({row['condition']} / {row['stream']})")
        R.say(f"      N segments   = {row['n_segments']} "
              f"over {row['n_participants']} participants")
        R.say(f"      min          = {row['min_sec']:.3f} s")
        R.say(f"      median       = {row['median_sec']:.3f} s")
        R.say(f"      mean         = {row['mean_sec']:.3f} s")
        R.say(f"      max          = {row['max_sec']:.3f} s")
        for t in cfg["short_audio_audit"]["thresholds_sec"]:
            R.say(f"      {f'< {t:g} s':<13}= {row[f'n_under_{t:g}s']}")
        R.say(f"      {f'> {chunk_seconds:g} s':<13}= "
              f"{row[f'n_over_chunk_seconds_{chunk_seconds:g}s']}   "
              f"(these need internal computational splitting)")
        R.say(f"      < receptive field (400 samples) = "
              f"{row['n_below_receptive_field']}   (0 frames possible; excluded "
              f"under the predefined rule, audited)")
        R.say()
    R.say(f"  PROCESSING")
    R.say(f"  chunk_seconds   = {chunk_seconds:g}")
    R.say(f"  overlap_seconds = {float(cfg['windowing']['overlap_seconds']):g}")
    R.say()
    R.say(f"  short inputs padded to {chunk_seconds:g} s = NO")
    R.say()

    n_conditions = sum(1 for c in cfg["conditions"].values() if c.get("enabled"))
    n_streams = sum(1 for s in cfg["streams"].values() if s.get("enabled"))
    n_matrix = len(cfg["conditions"]) * len(cfg["streams"])

    R.say("=" * 78)
    R.say("STEP 4 -- FROZEN HuBERT FEATURE EXTRACTION")
    R.say("=" * 78)
    R.say()
    R.say("ENTRY POINTS")
    R.say("  shell    shell_scripts/step4/02_extract_hubert_features.sh  (GPU array)")
    R.say("  python   src/step4_extract_hubert.py")
    R.say("  pooling  src/step4_pooling.py  (window_spans, FrameAccumulator)")
    R.say(f"  config   {args.config}")
    R.say()
    R.say("MODEL")
    R.say(f"  hf_id        = {model_meta.get('model_id')}")
    R.say(f"  model_class  = {model_meta.get('model_class')}")
    R.say(f"  processor    = {model_meta.get('processor_class')}")
    R.say(f"  frozen       = {'YES' if model_meta.get('frozen') else 'NO'}")
    R.say(f"  eval mode    = {'YES' if preflight.get('eval_mode') else 'NO'}")
    R.say(f"  transformers = {model_meta.get('transformers_version')}, "
          f"torch {model_meta.get('torch_version')}")
    R.say(f"  git commit   = {model_meta.get('git_commit')}")
    R.say()
    R.say("MODEL DIMENSIONS")
    R.say(f"  transformer blocks                = {cfg['model']['n_transformer_layers']}")
    R.say(f"  hidden-state representations saved = "
          f"{preflight.get('n_hidden_states_observed')}  (observed in a preflight "
          f"forward pass)")
    R.say(f"  hidden dimension                  = {preflight.get('hidden_dim_observed')}")
    R.say(f"  layer convention                  = "
          f"{preflight.get('layer_convention', 'unavailable')}")
    R.say(f"  layer ids                         = "
          f"{cfg['npz']['layer_id_pattern'].format(index=0)} .. "
          f"{cfg['npz']['layer_id_pattern'].format(index=preflight.get('n_hidden_states_observed', 25) - 1)}")
    R.say()
    R.say("AUDIO")
    R.say(f"  target sample rate  = {model_meta.get('sample_rate')} Hz")
    R.say(f"  normalize_input     = {model_meta.get('normalize_input')} "
          f"(Wav2Vec2FeatureExtractor do_normalize: zero-mean, unit-variance)")
    R.say(f"  normalization scope = {model_meta.get('normalization_scope')}")
    R.say(f"  batch padding       = {model_meta.get('batch_padding')} "
          f"(one window per forward pass)")
    R.say(f"  resampling          = none; every input is already 16 kHz mono float32")
    R.say()
    R.say("COMPUTATIONAL WINDOWING")
    R.say(f"  chunk_seconds   = {chunk_seconds:g}   (maximum window, not a target length)")
    R.say(f"  overlap_seconds = {float(cfg['windowing']['overlap_seconds']):g}")
    R.say(f"  a 45 s recording -> 20 + 20 + 5 s; the tail window stays short, so no "
          f"frame is counted twice")
    R.say(f"  short inputs padded to chunk_seconds = NO")
    R.say()
    R.say("POOLING")
    R.say("  FULL = mean over all valid HuBERT frames of the recording, frame-weighted")
    R.say("         across its computational windows")
    R.say("  PAT  = global frame-weighted mean over all valid frames from all PAT chunks")
    R.say("  SIL  = same rule, once the SIL stream exists")
    R.say(f"  implementation = src/step4_pooling.FrameAccumulator "
          f"(pooling_version {model_meta.get('pooling_version')})")
    R.say("  chunk means are never averaged with equal weight; no layer averaging")
    R.say()
    R.say("DATASETS")
    R.say(f"  matrix       = {n_matrix} ids ({len(cfg['conditions'])} conditions x "
          f"{len(cfg['streams'])} streams)")
    R.say(f"  extracted    = {n_conditions * n_streams}: "
          f"{', '.join(sorted(manifest['dataset_id'].unique()))}")
    awaiting = sorted(
        cfg["dataset_id_pattern"].format(condition=c, stream=s)
        for c in cfg["conditions"] for s in cfg["streams"]
        if not (cfg["conditions"][c].get("enabled") and cfg["streams"][s].get("enabled")))
    R.say(f"  awaiting audio = {len(awaiting)}: {', '.join(awaiting)}")
    R.say()
    for dataset_id, g in manifest.groupby("dataset_id", sort=True):
        counts = g["status"].value_counts().to_dict()
        frames = int(pd.to_numeric(g["total_valid_hubert_frames"],
                                   errors="coerce").fillna(0).sum())
        R.say(f"  {dataset_id:<20} {len(g):>4} participants, {frames:>9,} pooled "
              f"frames  {counts}")
    R.say()
    R.say("OUTPUT")
    R.say(f"  format       = NPZ, one file per participant per dataset")
    R.say(f"  shape        = {rep_shape[0]} x {rep_shape[1]} (layer x dimension)")
    R.say(f"  feature root = {out['feature_root']}/{cfg['model']['key']}/"
          f"<PARTITION>/<condition>/<STREAM>/<participant_id>.npz")
    R.say(f"  manifest     = {out['feature_manifest_csv']}")
    R.say(f"  chunk audit  = {out['chunk_audit_csv']} ({len(audit)} rows)")
    R.say(f"  provenance   = {out['run_metadata_json']}")
    R.say(f"  devices used = {', '.join(run_meta.get('devices_used', []))}")
    R.say()
    R.say("FAILURES")
    if len(failures) == 0 and incomplete.empty and missing_rows.empty:
        R.say("  none")
    else:
        R.say(f"  failed segments      = {len(failures)}  ({out['failures_csv']})")
        R.say(f"  INCOMPLETE features  = {len(incomplete)}")
        R.say(f"  MISSING features     = {len(missing_rows)}")
        for row in failures.head(10).to_dict("records"):
            R.say(f"    {row['dataset_id']} {row['participant_id']} "
                  f"{row['segment_id']}: {row['failure_reason']}")
    zero = manifest[manifest["status"] == cfg["degenerate"]["zero_chunk_status_label"]]
    subframe = manifest[manifest["status"] ==
                        cfg["degenerate"]["participant_status_with_subframe"]]
    R.say()
    R.say("REPORTED, NOT DROPPED")
    R.say(f"  participants with no usable audio = {len(zero)} "
          f"(status {cfg['degenerate']['zero_chunk_status_label']}, no npz, no "
          f"invented embedding)")
    for row in zero.to_dict("records"):
        R.say(f"    {row['dataset_id']} {row['participant_id']} "
              f"({row['n_source_segments']} source segments)")
    n_sub = int(pd.to_numeric(manifest["n_subframe_segments"],
                              errors="coerce").fillna(0).sum())
    R.say(f"  participants with excluded sub-receptive-field segments = "
          f"{len(subframe)} ({n_sub} segments)")
    R.say(f"    rule: a segment below 400 samples yields 0 HuBERT frames and cannot")
    R.say(f"    contribute to a mean; excluded from pooling, audited in "
          f"{Path(out['chunk_audit_csv']).name},")
    R.say(f"    participant marked {cfg['degenerate']['participant_status_with_subframe']}")
    R.say()
    R.say("VALIDATION")
    for name, ok, detail in R.checks:
        R.say(f"  {'PASS' if ok else 'FAIL'}  {name:<36} {detail}")
    R.say()
    R.say(f"STATUS: {'PASS' if R.passed else 'FAIL'}")
    R.say()

    report_path = resolve(out["validation_report_txt"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(R.lines) + "\n")
    print(f"Report written to {report_path}")

    if not R.passed:
        print("\nSTEP 4 VALIDATION FAILED -- features must not be used for probing.",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
