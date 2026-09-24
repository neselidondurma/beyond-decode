#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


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
        root = str(resolve(spec["sil_dir"]).relative_to(REPO_ROOT))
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
        root = resolve(spec["sil_dir"])
        if root.is_dir():
            on_disk += [str(p.relative_to(REPO_ROOT)) for p in root.rglob("*.wav")]
    checks["manifest_matches_disk"] = (len(on_disk) == len(man))
    if len(on_disk) != len(man) and val["assert_manifest_matches_disk"]:
        failures.append(f"manifest has {len(man)} rows but {len(on_disk)} .wav "
                        f"file(s) exist under the SIL trees")

    expected_paths = set(man["chunk_path"].astype(str))
    stray = sorted(set(on_disk) - expected_paths)
    checks["no_concatenation"] = (not stray) and (not cfg["concatenate"])
    if cfg["concatenate"]:
        failures.append("sil_streams.yaml sets concatenate: true, which no "
                        "code path here implements")
    if stray and val["assert_no_concatenation"]:
        failures.append(f"{len(stray)} file(s) in the SIL tree are not in the "
                        f"manifest -- a concatenated or stale artefact? "
                        f"{stray[:5]}")

    checks["zero_sil_reported"] = True

    return failures, checks


def build_report(man, summary, inv, cfg, vad_cfg, failures, checks):
    lines = []
    add = lines.append
    d = man["duration_sec"].astype(float)

    add("STEP 3 -- SIL STREAM GENERATION")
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

    add("SIL DEFINITION")
    add("  VAD-negative intervals of the recording, decided by the VAD alone.")
    add("  No segmentation annotation is consulted -- unlike PAT, SIL never")
    add("  asks whose speech an interval belongs to, because there is no")
    add("  speech in it. PAR, INT, OVERLAP and ERR are all VAD-positive (or")
    add("  ambiguous-speaker) speech and are never extracted into SIL.")
    add("")

    for p in cfg["partitions"]:
        sel = summary[summary.partition == p]
        chunks = man[man.partition == p]
        add(p)
        add(f"  participants processed = {len(sel)}")
        add(f"  participants with >=1 SIL chunk = {int((sel.n_sil_chunks > 0).sum())}")
        add(f"  participants with 0 SIL chunks = {int((sel.n_sil_chunks == 0).sum())}")
        add(f"  total SIL chunks = {len(chunks)}")
        add(f"  total SIL duration = "
            f"{fmt_dur(float(chunks['duration_sec'].astype(float).sum()))}")
        full = float(sel.full_duration_sec.sum())
        sil = float(sel.total_sil_duration_sec.sum())
        add(f"  SIL fraction of FULL = {sil / full:.3f}" if full > 0 else "")
        add("")

    add("CHUNK DURATION")
    if len(d):
        add(f"  min = {d.min():.3f} s")
        add(f"  median = {d.median():.3f} s")
        add(f"  max = {d.max():.3f} s")
        vs = float(cfg["short_chunks"]["very_short_sec"])
        add(f"  very short (< {vs} s) = {int((d < vs).sum())} chunk(s)")
        add("  Nothing was discarded or padded here -- the HuBERT duration")
        add("  criterion is Step 4's to apply.")
    else:
        add("  no chunks")
    add("")

    zero = summary[summary.n_sil_chunks == 0]
    add("ZERO-SIL PARTICIPANTS")
    if zero.empty:
        add("  none")
    else:
        add(f"  {len(zero)} participant(s) produced no SIL chunk. Reported, not")
        add("  excluded, and no fallback to FULL audio was invented.")
        for _, r in zero.iterrows():
            add(f"    {r['partition']}/{r['participant_id']}: {r['status']}")
    add("")

    add("FAILED / INVALID PARTICIPANTS")
    bad = summary[~summary.status.isin(["ok", cfg["zero_sil"]["status_label"]])]
    if bad.empty:
        add("  none")
    else:
        for _, r in bad.iterrows():
            add(f"  {r['partition']}/{r['participant_id']}: {r['status']}")
    add("")

    out = cfg["outputs"]
    add("OUTPUT")
    for p, spec in cfg["partitions"].items():
        add(f"  SIL directory ({p}) = {spec['sil_dir']}/<participant_id>/")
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
        ("manifest_matches_disk", "manifest rows == SIL wav files on disk"),
        ("no_concatenation", "no concatenated artefact in the SIL tree"),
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
    parser.add_argument("--config", default="config/sil_streams.yaml")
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
            print("Run shell_scripts/step3/09_aggregate_sil_manifest.sh first.",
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
        print("Step 3 validation FAILED -- SIL corpus is not usable.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
