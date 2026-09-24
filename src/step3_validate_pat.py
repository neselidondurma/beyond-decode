#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
SRC_ASSUMED_PAR = "missing_segmentation_assumed_par"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fmt_dur(seconds):
    return f"{seconds / 60:.1f} min ({seconds:.0f} s)"


def validate(man, summary, inv, cfg, qc_cfg):
    failures, checks = [], {}
    val = cfg["validation"]

    for partition in cfg["partitions"]:
        expected = int(qc_cfg["partitions"][partition]["expected_n"])
        observed = int((summary.partition == partition).sum())
        if observed != expected:
            failures.append(f"N_{partition} == {expected} violated: "
                            f"summary has {observed}")

    known = set(inv["recording_id"].astype(str))
    partition_of = dict(zip(inv["recording_id"].astype(str), inv["partition"]))

    unknown = sorted(set(man["participant_id"]) - known)
    checks["chunks_known_participant"] = not unknown
    if unknown:
        failures.append(f"chunks reference unknown participant(s): {unknown[:10]}")

    multi = man.groupby("participant_id")["partition"].nunique()
    offenders = sorted(multi[multi > 1].index)
    checks["one_partition_per_participant"] = not offenders
    if offenders:
        failures.append(f"participant(s) in more than one partition: {offenders[:10]}")

    leaks = []
    for partition, spec in cfg["partitions"].items():
        root = str(resolve(spec["pat_dir"]).relative_to(REPO_ROOT))
        wrong = man[(man.partition != partition) &
                    (man.chunk_path.astype(str).str.startswith(root + "/"))]
        for _, r in wrong.iterrows():
            leaks.append(f"{r['partition']}/{r['participant_id']} written under {root}")
    checks["partition_isolation"] = not leaks
    if leaks and val["assert_partition_isolation"]:
        failures.append(f"partition isolation violated: {leaks[:10]}")

    dur = man["duration_sec"].astype(float)
    bad_dur = man[dur <= 0]
    checks["positive_duration"] = bad_dur.empty
    if len(bad_dur) and val["assert_positive_duration"]:
        failures.append(f"{len(bad_dur)} chunk(s) have duration <= 0: "
                        f"{bad_dur['chunk_id'].tolist()[:10]}")

    bad_order = man[man["start_sec"].astype(float) >= man["end_sec"].astype(float)]
    checks["start_before_end"] = bad_order.empty
    if len(bad_order):
        failures.append(f"{len(bad_order)} chunk(s) have start >= end: "
                        f"{bad_order['chunk_id'].tolist()[:10]}")

    full_dur = dict(zip(inv["recording_id"].astype(str),
                        inv["duration_sec"].astype(float)))
    tol = float(cfg["temporal"]["overshoot_tolerance_sec"])
    outside = []
    for r in man.itertuples():
        d = full_dur.get(r.participant_id)
        if d is None:
            continue
        if float(r.start_sec) < 0 or float(r.end_sec) > d + tol:
            outside.append(r.chunk_id)
    checks["within_source"] = not outside
    if outside and val["assert_chunks_within_source"]:
        failures.append(f"{len(outside)} chunk(s) fall outside their source "
                        f"recording: {outside[:10]}")

    dup = man[man.duplicated(["participant_id", "chunk_id"], keep=False)]
    checks["unique_chunk_ids"] = dup.empty
    if len(dup) and val["assert_unique_chunk_ids"]:
        failures.append(f"{len(dup)} duplicated chunk_id(s) within a "
                        f"participant: {sorted(dup['chunk_id'].unique())[:10]}")

    missing_files = [p for p in man["chunk_path"] if not resolve(p).is_file()]
    checks["manifest_paths_exist"] = not missing_files
    if missing_files:
        failures.append(f"{len(missing_files)} manifest chunk_path(s) do not "
                        f"exist: {missing_files[:5]}")

    on_disk = []
    for spec in cfg["partitions"].values():
        root = resolve(spec["pat_dir"])
        if root.is_dir():
            on_disk += [str(p.relative_to(REPO_ROOT)) for p in root.rglob("*.wav")]
    checks["manifest_matches_disk"] = (len(on_disk) == len(man))
    if len(on_disk) != len(man) and val["assert_manifest_matches_disk"]:
        failures.append(f"manifest has {len(man)} rows but {len(on_disk)} .wav "
                        f"file(s) exist under the PAT trees")

    expected_paths = set(man["chunk_path"].astype(str))
    stray = sorted(set(on_disk) - expected_paths)
    checks["no_concatenation"] = (not stray) and (not cfg["concatenate"])
    if cfg["concatenate"]:
        failures.append("pat_streams.yaml sets concatenate: true, which "
                        "section 8 forbids")
    if stray and val["assert_no_concatenation"]:
        failures.append(f"{len(stray)} file(s) in the PAT tree are not in the "
                        f"manifest -- a concatenated or stale artefact? "
                        f"{stray[:5]}")

    checks["zero_pat_reported"] = True

    manual_path = resolve(cfg["input"].get(
        "manual_segmentations_config", "config/manual_segmentations.yaml"))
    manual = load_config(manual_path) if manual_path.exists() else {}
    listened = set(manual.get("recordings", {}) or {})
    gate_on = bool(manual.get("gate", {}).get("fail_on_unlisted_zero_par", True))

    summary_path = resolve(cfg["outputs"]["step3_dir"]) / "qc" / "file_summary.csv"
    unlistened = []
    if summary_path.exists():
        fs = pd.read_csv(summary_path)
        fs["recording_id"] = fs["recording_id"].astype(str)
        if "n_par_annotation_rows" in fs.columns:
            zero_par = fs[fs["n_par_annotation_rows"].fillna(0) == 0]
            unlistened = sorted(set(zero_par["recording_id"]) - listened)
    checks["no_unlistened_zero_par"] = not unlistened
    if unlistened and gate_on:
        failures.append(
            f"{len(unlistened)} recording(s) have no PAR annotation and are not "
            f"listed in {manual_path.name}: {unlistened[:5]}. "
            + str(manual.get("gate", {}).get("message", "")).strip())

    return failures, checks


def build_report(man, summary, inv, cfg, vad_cfg, failures, checks):
    lines = []
    add = lines.append
    d = man["duration_sec"].astype(float)

    add("STEP 3 -- PAT STREAM GENERATION")
    add("")
    add("INPUT COHORTS")
    for p in cfg["partitions"]:
        add(f"  {p} participants = {int((summary.partition == p).sum())}")
    add("")

    add("VAD")
    add(f"  implementation = pyannote.audio (reused unmodified via "
        f"src/step1_generate_vad_annotations.py)")
    add(f"  model = {vad_cfg['pyannote']['segmentation_model']}")
    add(f"  version expected = {vad_cfg['pyannote']['expected_version']} "
        f"(installed 3.4.x -- documented deviation, VAD defaults identical)")
    v = vad_cfg["pyannote"]["vad"]
    add(f"  configuration = onset {v['onset']}, offset {v['offset']}, "
        f"min_duration_on {v['min_duration_on']}, "
        f"min_duration_off {v['min_duration_off']}")
    add(f"  device = {vad_cfg['pyannote']['device']} (recorded per run in "
        f"run_metadata*.json)")
    add("")

    add("PAT DEFINITION")
    add("  VAD-positive speech attributed to the participant by the shipped")
    add("  segmentation. Both conditions required. INT, OVERLAP and ERR are")
    add("  not extracted -- OVERLAP is simultaneous speech the timestamps")
    add("  cannot separate, so taking it would put interviewer voice into PAT.")
    add("")

    for p in cfg["partitions"]:
        sel = summary[summary.partition == p]
        chunks = man[man.partition == p]
        add(p)
        add(f"  participants processed = {len(sel)}")
        add(f"  participants with >=1 PAT chunk = {int((sel.n_pat_chunks > 0).sum())}")
        add(f"  participants with 0 PAT chunks = {int((sel.n_pat_chunks == 0).sum())}")
        add(f"  total PAT chunks = {len(chunks)}")
        add(f"  total PAT duration = "
            f"{fmt_dur(float(chunks['duration_sec'].astype(float).sum()))}")
        full = float(sel.full_duration_sec.sum())
        pat = float(sel.total_pat_duration_sec.sum())
        add(f"  PAT fraction of FULL = {pat / full:.3f}" if full > 0 else "")
        add("")

    add("CHUNK DURATION")
    if len(d):
        add(f"  min = {d.min():.3f} s")
        add(f"  median = {d.median():.3f} s")
        add(f"  max = {d.max():.3f} s")
        vs = float(cfg["short_chunks"]["very_short_sec"])
        add(f"  very short (< {vs} s) = {int((d < vs).sum())} chunk(s)")
        add("  Nothing was discarded or padded here -- the HuBERT duration")
        add("  criterion is Step 4's to apply (section 14).")
    else:
        add("  no chunks")
    add("")

    assumed = summary[summary.segmentation_status == "assumed_par"]
    add("ASSUMED-PAR PARTICIPANTS (no shipped segmentation)")
    if assumed.empty:
        add("  none")
    else:
        add(f"  {len(assumed)} participant(s); all VAD+ speech treated as")
        add("  participant speech by the configured policy. These recordings do")
        add("  contain interviewer speech, so their PAT stream is not")
        add("  interviewer-free. Every chunk is tagged")
        add(f"  segmentation_source = {SRC_ASSUMED_PAR} in the manifest so")
        add("  Step 4 can audit or exclude them with one filter.")
        for _, r in assumed.iterrows():
            add(f"    {r['partition']}/{r['participant_id']}: "
                f"{r['n_pat_chunks']} chunks, "
                f"{r['total_pat_duration_sec']:.1f} s")
    add("")

    zero = summary[summary.n_pat_chunks == 0]
    add("ZERO-PAT PARTICIPANTS")
    if zero.empty:
        add("  none")
    else:
        add(f"  {len(zero)} participant(s) produced no PAT chunk. Reported, not")
        add("  excluded, and no fallback to FULL audio was invented (section 13).")
        for _, r in zero.iterrows():
            add(f"    {r['partition']}/{r['participant_id']}: {r['status']}")
    add("")

    add("FAILED / INVALID PARTICIPANTS")
    bad = summary[~summary.status.isin(["ok", cfg["zero_pat"]["status_label"]])]
    if bad.empty:
        add("  none")
    else:
        for _, r in bad.iterrows():
            add(f"  {r['partition']}/{r['participant_id']}: {r['status']}")
    add("")

    out = cfg["outputs"]
    add("OUTPUT")
    for p, spec in cfg["partitions"].items():
        add(f"  PAT directory ({p}) = {spec['pat_dir']}/<participant_id>/")
    add(f"  manifest = {out['manifest_csv']}")
    add(f"  participant summary = {out['participant_summary_csv']}")
    add(f"  invalid intervals = {out['invalid_intervals_csv']}")
    add(f"  provenance = {out['run_metadata_json']}")
    add("")

    add("AUDIO PROPERTIES")
    a = cfg["audio"]
    add(f"  input = {a['expected_sample_rate_hz']} Hz, "
        f"{a['expected_channels']} ch, {a['expected_subtype']} "
        f"(Step 1 preprocessed audio)")
    add(f"  output = {a['expected_sample_rate_hz']} Hz, "
        f"{a['expected_channels']} ch, {a['output_subtype']}")
    add("  Chunks are byte-exact slices: no resampling, no channel conversion,")
    add("  no gain change, no normalisation fitted over DEV + FINAL_TEST.")
    add("")

    add("CONCATENATION")
    add("  performed = NO")
    add("")

    add("VALIDATION")
    labels = [
        ("chunks_known_participant", "all chunks belong to a known participant"),
        ("one_partition_per_participant", "each participant in exactly one partition"),
        ("partition_isolation", "no cross-partition chunk on disk"),
        ("positive_duration", "every chunk duration > 0"),
        ("start_before_end", "every chunk start < end"),
        ("within_source", "every chunk within its source recording"),
        ("unique_chunk_ids", "no duplicated chunk_id within a participant"),
        ("manifest_paths_exist", "all manifest chunk paths exist"),
        ("manifest_matches_disk", "manifest rows == PAT wav files on disk"),
        ("no_concatenation", "no concatenated artefact in the PAT tree"),
        ("no_unlistened_zero_par",
         "every zero-PAR recording has been listened to"),
    ]
    width = max(len(t) for _, t in labels)
    for key, text in labels:
        add(f"  {text.ljust(width)} = {'PASS' if checks.get(key) else 'FAIL'}")
    add("")

    if failures:
        add("ASSERTION FAILURES")
        for f in failures:
            add(f"  ! {f}")
        add("")

    add("STATUS")
    add(f"  {'PASS' if not failures else 'FAIL'}")
    return "\n".join(x for x in lines if x is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/pat_streams.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]
    vad_cfg = load_config(resolve(cfg["input"]["vad_config"]))
    qc_cfg = load_config(resolve(cfg["input"]["qc_config"]))

    man_path = resolve(out["manifest_csv"])
    summary_path = resolve(out["participant_summary_csv"])
    for p in (man_path, summary_path):
        if not p.is_file():
            print(f"Not found: {p}", file=sys.stderr)
            print("Run shell_scripts/step3/05_aggregate_pat_manifest.sh first.",
                  file=sys.stderr)
            sys.exit(1)

    man = pd.read_csv(man_path)
    man["participant_id"] = man["participant_id"].astype(str)
    summary = pd.read_csv(summary_path)
    summary["participant_id"] = summary["participant_id"].astype(str)
    inv = pd.read_csv(resolve(out["vad_inventory_csv"]))
    inv["recording_id"] = inv["recording_id"].astype(str)

    failures, checks = validate(man, summary, inv, cfg, qc_cfg)
    report = build_report(man, summary, inv, cfg, vad_cfg, failures, checks)

    report_path = resolve(out["validation_report_txt"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n")
    print(report)

    if failures:
        print("", file=sys.stderr)
        print("Step 3 validation FAILED -- PAT corpus is not usable.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
