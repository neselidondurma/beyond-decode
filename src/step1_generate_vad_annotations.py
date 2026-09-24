#!/usr/bin/env python3
import argparse
import json
import logging
import os
import random
import subprocess
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
import step1_intervals as si

REPO_ROOT = Path(__file__).resolve().parent.parent

LOG = logging.getLogger("step1_generate_vad_annotations")

TIMELINE_COLUMNS = ["start_time", "end_time", "label", "vad_state", "source",
                    "reason"]

QC_LABEL_STEMS = {"silence": "sil", "participant": "par",
                  "interviewer": "int", "overlap": "overlap", "error": "err"}


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve_device(requested):
    if requested == "auto":
        return "cuda" if torch.cuda.is_available() else "cpu"
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("config pyannote.device is 'cuda' but no CUDA device "
                           "is visible; use 'auto' or 'cpu'")
    return requested


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except (subprocess.CalledProcessError, FileNotFoundError):
        return None


def build_run_metadata(cfg, device, pyannote_version):
    import pyannote.audio
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": sys.version.split()[0],
        "pyannote_audio_version": pyannote_version,
        "pyannote_audio_expected_version": cfg["pyannote"]["expected_version"],
        "pyannote_audio_path": str(Path(pyannote.audio.__file__).parent),
        "torch_version": torch.__version__,
        "cuda_version": torch.version.cuda,
        "cuda_available": bool(torch.cuda.is_available()),
        "device": device,
        "segmentation_model": cfg["pyannote"]["segmentation_model"],
        "vad_parameters": dict(cfg["pyannote"]["vad"]),
        "input_root": cfg["data"]["root"],
        "output_root": cfg["data"]["output_root"],
        "seed": cfg["runtime"]["seed"],
    }


def build_pipeline(cfg, device):
    from pyannote.audio.pipelines import VoiceActivityDetection

    token = os.environ.get("HF_TOKEN")
    if not token:
        raise RuntimeError(
            "HF_TOKEN is not set. pyannote/segmentation is gated; export the "
            "token in the shell before running (the shell scripts do this). "
            "It must never be put in the config or committed.")

    pipeline = VoiceActivityDetection(
        segmentation=cfg["pyannote"]["segmentation_model"], use_auth_token=token)
    pipeline.instantiate(dict(cfg["pyannote"]["vad"]))
    return pipeline.to(torch.device(device))


def run_vad(pipeline, wav_path):
    annotation = pipeline(str(wav_path))
    return [(float(s.start), float(s.end))
            for s in annotation.get_timeline().support()]


def load_speaker_intervals(path, cfg, use_interviewer):
    seg = cfg["segmentation"]
    ann = cfg["annotation"]
    scale = {"ms": 1000.0, "s": 1.0}[seg["time_unit"]]
    par_labels = {str(x).strip().upper() for x in ann["participant_labels"]}
    inv_labels = {str(x).strip().upper() for x in ann["interviewer_labels"]}

    df = pd.read_csv(path)
    par, inv = [], []
    notes = {"n_rows": int(len(df)), "n_par_rows": 0, "n_inv_rows": 0,
             "n_malformed_rows": 0, "unknown_speaker_labels": [],
             "annotation_end_max_sec": 0.0}
    unknown = set()

    for row in df.itertuples():
        speaker = str(getattr(row, seg["speaker_column"])).strip().upper()
        begin = getattr(row, seg["begin_column"])
        end = getattr(row, seg["end_column"])
        if pd.isna(begin) or pd.isna(end) or float(end) <= float(begin) \
                or float(begin) < 0:
            notes["n_malformed_rows"] += 1
            continue
        s, e = float(begin) / scale, float(end) / scale
        notes["annotation_end_max_sec"] = max(notes["annotation_end_max_sec"], e)
        if speaker in par_labels:
            par.append((s, e))
            notes["n_par_rows"] += 1
        elif speaker in inv_labels:
            if use_interviewer:
                inv.append((s, e))
            notes["n_inv_rows"] += 1
        else:
            unknown.add(speaker)

    notes["unknown_speaker_labels"] = sorted(unknown)
    return par, inv, notes


def summarize(rec, rows, labels, notes, split_cfg, tolerance):
    df = pd.DataFrame(rows)
    df["dur"] = df.end_time - df.start_time
    duration = float(rec.duration_sec)

    out = {
        "recording_id": rec.recording_id,
        "split": rec.split,
        "audio_path": rec.audio_path,
        "annotation_path": rec.annotation_path,
        "duration_sec": duration,
        "n_final_chunks": int(len(df)),
    }
    for key, short in QC_LABEL_STEMS.items():
        sel = df.label == labels[key]
        d = float(df.loc[sel, "dur"].sum())
        out[f"{short}_duration_sec"] = d
        out[f"{short}_fraction"] = d / duration if duration > 0 else np.nan
        out[f"n_{short}_chunks"] = int(sel.sum())

    pos = df.vad_state == si.VAD_POS
    out["vad_positive_duration_sec"] = float(df.loc[pos, "dur"].sum())
    out["vad_negative_duration_sec"] = float(df.loc[~pos, "dur"].sum())
    out["timeline_coverage_sec"] = float(df["dur"].sum())
    out["timeline_coverage_fraction"] = (out["timeline_coverage_sec"] / duration
                                         if duration > 0 else np.nan)
    out["has_err"] = bool(out["n_err_chunks"] > 0)
    out["has_overlap"] = bool(out["n_overlap_chunks"] > 0)

    out["int_inferred_from_non_par"] = not split_cfg["has_interviewer_annotation"]
    out["segmentation_missing"] = bool(notes.get("segmentation_missing", False))
    out["assumed_par_whole_file"] = bool(notes.get("segmentation_missing", False))
    out["manual_segmentation"] = bool(notes.get("manual_segmentation", False))
    out["n_annotation_rows"] = int(notes.get("n_rows", 0))
    out["n_par_annotation_rows"] = int(notes.get("n_par_rows", 0))
    out["n_inv_annotation_rows"] = int(notes.get("n_inv_rows", 0))
    out["n_malformed_annotation_rows"] = int(notes.get("n_malformed_rows", 0))
    out["annotation_past_audio_end_sec"] = max(
        0.0, float(notes.get("annotation_end_max_sec", 0.0)) - duration)
    out["sample_rate"] = int(rec.sample_rate)
    out["channels"] = int(rec.channels)
    return out


def build_manual_listening(summary, cfg):
    rows = []

    def add(group, question, sel, detail_col=None):
        for r in summary.loc[sel].itertuples():
            rows.append({
                "group": group, "question": question, "split": r.split,
                "recording_id": r.recording_id, "audio_path": r.audio_path,
                "duration_sec": round(r.duration_sec, 2),
                "detail": (round(float(getattr(r, detail_col)), 4)
                           if detail_col else ""),
                "verdict": "", "notes": "",
            })

    add("A_no_segmentation_file",
        "no timestamps shipped -- whole file was assumed PAR; is any "
        "interviewer audible?",
        summary.segmentation_missing)
    add("B_no_par_annotation",
        "no PAR rows annotated -- is the participant really absent?",
        (~summary.segmentation_missing) & (summary.n_par_annotation_rows == 0),
        "par_fraction")
    add("C_no_inv_annotation",
        "no INV rows annotated -- confirm no interviewer is audible",
        (~summary.segmentation_missing) & (summary.n_inv_annotation_rows == 0)
        & (~summary.int_inferred_from_non_par),
        "int_fraction")
    add("D_annotation_past_audio_end",
        "shipped timestamps run past the end of the waveform -- alignment "
        "suspect (they were clipped to the audio)",
        summary.annotation_past_audio_end_sec
        > cfg["validation"]["time_tolerance_sec"],
        "annotation_past_audio_end_sec")
    add("E_err_present",
        "VAD found speech no annotation covers -- whose voice is it?",
        summary.has_err, "err_duration_sec")
    add("F_overlap_present",
        "PAR and INV annotated simultaneously -- is it real crosstalk?",
        summary.has_overlap, "overlap_duration_sec")
    ml = cfg["manual_listening"]
    add("G_extreme_sil_fraction",
        "unusual amount of non-speech for this corpus -- is the VAD or the "
        "recording at fault?",
        (summary.sil_fraction <= ml["sil_fraction_low"])
        | (summary.sil_fraction >= ml["sil_fraction_high"]),
        "sil_fraction")
    add("H_malformed_annotation_rows",
        "segmentation rows were unusable and dropped",
        summary.n_malformed_annotation_rows > 0,
        "n_malformed_annotation_rows")

    if not rows:
        return pd.DataFrame(columns=["group", "question", "split",
                                     "recording_id", "audio_path",
                                     "duration_sec", "detail", "verdict",
                                     "notes"])
    return pd.DataFrame(rows).sort_values(["group", "split", "recording_id"])


def report(summary, labels, n_reused, validation_failures):
    out = {"splits": {}, "totals": {}, "n_reused_existing": int(n_reused),
           "n_files_with_err": int(summary.has_err.sum()),
           "n_files_with_overlap": int(summary.has_overlap.sum()),
           "n_files_failing_validation": int(len(validation_failures)),
           "files_failing_validation": sorted(validation_failures)}

    lines = ["", "Step 1 complete", ""]
    for split, g in summary.groupby("split"):
        s = {"recordings_processed": int(len(g))}
        for key, short in QC_LABEL_STEMS.items():
            s[f"n_{short}_chunks"] = int(g[f"n_{short}_chunks"].sum())
            s[f"{short}_duration_sec"] = float(g[f"{short}_duration_sec"].sum())
        s["audio_duration_sec"] = float(g.duration_sec.sum())
        s["int_inferred_from_non_par"] = bool(g.int_inferred_from_non_par.any())
        out["splits"][split] = s

        int_note = " (inferred)" if s["int_inferred_from_non_par"] else ""
        lines += [f"{split.capitalize()}:",
                  f"  recordings processed: {s['recordings_processed']}",
                  f"  PAR chunks:     {s['n_par_chunks']}",
                  f"  INT chunks:     {s['n_int_chunks']}{int_note}",
                  f"  SIL chunks:     {s['n_sil_chunks']}",
                  f"  OVERLAP chunks: {s['n_overlap_chunks']}",
                  f"  ERR chunks:     {s['n_err_chunks']}", ""]

    for key, short in QC_LABEL_STEMS.items():
        out["totals"][f"{short}_duration_sec"] = float(
            summary[f"{short}_duration_sec"].sum())
    out["totals"]["audio_duration_sec"] = float(summary.duration_sec.sum())
    out["totals"]["n_recordings"] = int(len(summary))

    t = out["totals"]
    lines += [f"Total audio duration:   {t['audio_duration_sec']:10.1f} s",
              f"Total SIL duration:     {t['sil_duration_sec']:10.1f} s",
              f"Total PAR duration:     {t['par_duration_sec']:10.1f} s",
              f"Total INT duration:     {t['int_duration_sec']:10.1f} s",
              f"Total OVERLAP duration: {t['overlap_duration_sec']:10.1f} s",
              f"Total ERR duration:     {t['err_duration_sec']:10.1f} s", "",
              f"Files with ERR:           {out['n_files_with_err']}",
              f"Files with OVERLAP:       {out['n_files_with_overlap']}",
              f"Files failing validation: {out['n_files_failing_validation']}",
              ""]
    print("\n".join(lines))
    return out


def main():
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", required=True, help="config/step1_vad.yaml")
    ap.add_argument("--overwrite", action="store_true",
                    help="force recomputation, overriding runtime.overwrite")
    ap.add_argument("--split", help="restrict to one split (debugging)")
    ap.add_argument("--limit", type=int,
                    help="process only the first N recordings (debugging)")
    ap.add_argument("--num-shards", type=int, default=1,
                    help="split the corpus across this many array tasks")
    ap.add_argument("--shard", type=int, default=0,
                    help="which shard this task handles, 0-based")
    ap.add_argument("--qc-only", action="store_true",
                    help="rebuild the QC tables from the timelines already on "
                         "disk; never loads the model or runs VAD")
    args = ap.parse_args()

    cfg = load_config(args.config)
    labels = cfg["annotation"]["output_labels"]
    tol = float(cfg["validation"]["time_tolerance_sec"])
    overwrite = bool(cfg["runtime"]["overwrite"]) or args.overwrite

    seed = int(cfg["runtime"]["seed"])
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

    out_dir = REPO_ROOT / cfg["data"]["output_root"]
    qc_dir = out_dir / "qc"
    qc_dir.mkdir(parents=True, exist_ok=True)

    inv_path = out_dir / "inventory.csv"
    if not inv_path.exists():
        raise FileNotFoundError(
            f"{inv_path} not found")
    inv = pd.read_csv(inv_path, keep_default_na=False, na_values=[""])
    inv["annotation_path"] = inv["annotation_path"].fillna("")
    if args.split:
        inv = inv[inv.split == args.split]
    inv = inv.sort_values(["split", "recording_id"])
    if args.limit:
        inv = inv.groupby("split").head(args.limit)

    full_inv = inv
    write_aggregates = True
    if args.num_shards > 1:
        if not 0 <= args.shard < args.num_shards:
            raise ValueError(f"--shard {args.shard} outside "
                             f"[0, {args.num_shards})")
        inv = inv.iloc[args.shard::args.num_shards]
        write_aggregates = False
        LOG.info("shard %d/%d: %d of %d recordings", args.shard,
                 args.num_shards, len(inv), len(full_inv))

    import pyannote.audio
    pyannote_version = pyannote.audio.__version__
    if (cfg["pyannote"]["require_expected_version"]
            and pyannote_version != cfg["pyannote"]["expected_version"]):
        raise RuntimeError(
            f"pyannote.audio {pyannote_version} installed, config requires "
            f"{cfg['pyannote']['expected_version']}")
    if pyannote_version != cfg["pyannote"]["expected_version"]:
        LOG.warning("pyannote.audio %s installed, config expected %s -- "
                    "documented deviation, VAD defaults are identical",
                    pyannote_version, cfg["pyannote"]["expected_version"])

    device = resolve_device(cfg["pyannote"]["device"])
    if not args.qc_only and cfg["pyannote"]["device"] == "auto" \
            and device == "cpu":
        LOG.warning("no CUDA device visible -- running VAD on CPU. Submit "
                    "shell_scripts/step3/02_generate_vad_annotations.sh with "
                    "sbatch to get a GPU; a login node or a CPU-only VS Code "
                    "allocation has none.")
    meta = build_run_metadata(cfg, device, pyannote_version)
    meta["shard"] = args.shard
    meta["num_shards"] = args.num_shards
    meta["slurm_job_id"] = os.environ.get("SLURM_JOB_ID")
    meta["slurm_array_task_id"] = os.environ.get("SLURM_ARRAY_TASK_ID")
    meta["hostname"] = os.uname().nodename
    for k in ("python_version", "pyannote_audio_version", "torch_version",
              "cuda_version", "device", "segmentation_model", "vad_parameters",
              "input_root", "output_root", "git_commit"):
        LOG.info("%-26s %s", k, meta[k])
    if not args.qc_only:
        meta_name = ("run_metadata.json" if args.num_shards == 1
                     else f"run_metadata_shard{args.shard}.json")
        with open(out_dir / meta_name, "w") as f:
            json.dump(meta, f, indent=2)
    with open(out_dir / "step1_vad.resolved.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)

    manual_cfg_path = REPO_ROOT / cfg["annotation"].get(
        "manual_segmentations_config", "config/manual_segmentations.yaml")
    manual_ids = set()
    if manual_cfg_path.exists():
        with open(manual_cfg_path) as f:
            manual_ids = set(yaml.safe_load(f).get("recordings", {}) or {})
        LOG.info("%d manually verified segmentation(s): %s",
                 len(manual_ids), ", ".join(sorted(manual_ids)))

    pipeline, summary_rows, err_rows, ovl_rows = None, [], [], []
    n_reused = 0

    for i, rec in enumerate(inv.itertuples(), start=1):
        split_cfg = cfg["splits"][rec.split]
        ann_dir = out_dir / "annotations" / rec.split
        ann_dir.mkdir(parents=True, exist_ok=True)
        ann_path = ann_dir / f"{rec.recording_id}.csv"

        wav = REPO_ROOT / rec.audio_path
        if not wav.exists():
            msg = f"audio missing: {rec.audio_path}"
            if cfg["runtime"]["fail_on_missing_audio"]:
                raise FileNotFoundError(msg)
            LOG.warning("%s -- skipped", msg)
            continue

        seg_missing = not rec.has_annotation
        if seg_missing:
            par, invs, notes = [], [], {"segmentation_missing": True}
            if cfg["missing_segmentation"]["policy"] != "assume_participant":
                raise NotImplementedError(
                    "only missing_segmentation.policy: assume_participant is "
                    f"implemented, got {cfg['missing_segmentation']['policy']!r}")
        else:
            use_inv = bool(split_cfg["has_interviewer_annotation"]) or not \
                cfg["annotation"]["ignore_interviewer_rows_when_unannotated"]
            par, invs, notes = load_speaker_intervals(
                REPO_ROOT / rec.annotation_path, cfg, use_inv)
            notes["segmentation_missing"] = False
            if notes["unknown_speaker_labels"]:
                LOG.warning("%s: unrecognised speaker labels %s -- ignored",
                            rec.recording_id, notes["unknown_speaker_labels"])

        notes["manual_segmentation"] = rec.recording_id in manual_ids

        if ann_path.exists() and not (overwrite and not args.qc_only):
            rows = pd.read_csv(ann_path, keep_default_na=False,
                               na_values=[]).to_dict("records")
            n_reused += 1
        elif args.qc_only:
            raise FileNotFoundError(
                f"--qc-only but {ann_path.relative_to(REPO_ROOT)} is missing. "
                "The VAD array has not finished for every recording; rerun "
                "step 02 for the missing shard rather than falling back to CPU "
                "VAD here.")
        else:
            if pipeline is None:
                LOG.info("loading %s on %s",
                         cfg["pyannote"]["segmentation_model"], device)
                pipeline = build_pipeline(cfg, device)
            rows = si.build_timeline(
                duration=float(rec.duration_sec),
                vad_positive=run_vad(pipeline, wav),
                par=par, inv=invs,
                has_interviewer_annotation=split_cfg["has_interviewer_annotation"],
                labels=labels, tolerance=tol,
                segmentation_missing=seg_missing,
                manual_segmentation=rec.recording_id in manual_ids)
            pd.DataFrame(rows, columns=TIMELINE_COLUMNS).to_csv(
                ann_path, index=False, float_format="%.3f")

        summary_rows.append(summarize(rec, rows, labels, notes, split_cfg, tol))
        for r in rows:
            if r["label"] == labels["error"]:
                err_rows.append({"recording_id": rec.recording_id,
                                 "split": rec.split, **r,
                                 "duration_sec": r["end_time"] - r["start_time"]})
            elif r["label"] == labels["overlap"]:
                ovl_rows.append({"recording_id": rec.recording_id,
                                 "split": rec.split, **r,
                                 "duration_sec": r["end_time"] - r["start_time"]})

        if i % 25 == 0 or i == len(inv):
            LOG.info("%d/%d recordings", i, len(inv))

    if not write_aggregates:
        LOG.info("shard %d/%d wrote %d timelines; corpus QC tables not written "
                 "-- rebuild them with --qc-only once every shard has finished",
                 args.shard, args.num_shards, len(inv))
        LOG.info("annotations -> %s",
                 (out_dir / "annotations").relative_to(REPO_ROOT))
        return

    summary = pd.DataFrame(summary_rows).sort_values(["split", "recording_id"])
    summary.to_csv(qc_dir / "file_summary.csv", index=False)

    err_cols = ["recording_id", "split", "start_time", "end_time",
                "duration_sec", "label", "vad_state", "source", "reason"]
    pd.DataFrame(err_rows, columns=err_cols).to_csv(qc_dir / "errors.csv",
                                                    index=False)
    pd.DataFrame(ovl_rows, columns=err_cols).to_csv(qc_dir / "overlaps.csv",
                                                    index=False)

    listen = build_manual_listening(summary, cfg)
    listen.to_csv(qc_dir / "manual_listening_needed.csv", index=False)

    failures = []
    for rec in inv.itertuples():
        ann_path = out_dir / "annotations" / rec.split / f"{rec.recording_id}.csv"
        if not ann_path.exists():
            continue
        rows = pd.read_csv(ann_path, keep_default_na=False,
                           na_values=[]).to_dict("records")
        if si.validate_timeline(rows, float(rec.duration_sec), labels, tol,
                                cfg["validation"]["minimum_chunk_duration_sec"]):
            failures.append(rec.recording_id)

    run_summary = report(summary, labels, n_reused, failures)
    with open(qc_dir / "run_summary.json", "w") as f:
        json.dump(run_summary, f, indent=2)

    if n_reused:
        LOG.info("reused %d existing timelines (runtime.overwrite is false); "
                 "pass --overwrite to recompute", n_reused)
    LOG.info("annotations -> %s", (out_dir / "annotations").relative_to(REPO_ROOT))
    LOG.info("qc          -> %s", qc_dir.relative_to(REPO_ROOT))
    if len(listen):
        LOG.info("manual listening list: %d rows over %d recordings",
                 len(listen), listen.recording_id.nunique())
        for g, n in listen.groupby("group").size().items():
            LOG.info("   %-30s %d", g, n)


if __name__ == "__main__":
    main()
