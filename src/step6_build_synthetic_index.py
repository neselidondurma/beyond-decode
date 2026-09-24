#!/usr/bin/env python3
import argparse
import json
import sys
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step6_synthesis import (  # noqa: E402
    active_speech_intervals,
    build_rir,
    direct_path_index,
    file_sha256,
    measure_t60,
    musan_screening_stats,
    participant_seed,
    region_duration_sec,
    sec_to_sample,
    select_nearest_t60_rir,
)

REPO_ROOT = Path(__file__).resolve().parents[1]

INDEX_COLUMNS = [
    "participant_id", "partition", "split", "condition", "distortion", "strength",
    "original_full_path", "synthetic_full_path", "synthetic_pat_dir", "synthetic_sil_dir",
    "original_num_samples", "sample_rate_hz",
    "target_snr_db", "noise_id", "noise_source", "noise_seed",
    "noise_source_path", "noise_source_sha256", "noise_human_approved",
    "snr_region_n_intervals", "snr_region_sec",
    "target_t60_sec", "rir_id", "rir_path",
    "n_pat_chunks", "n_sil_chunks", "status",
]

SIL_MANIFEST_COLUMNS = [
    "participant_id", "partition", "source_audio", "chunk_id", "chunk_path",
    "start_sec", "end_sec", "duration_sec", "vad_positive", "segment_label",
    "sample_rate_hz", "channels", "n_samples",
]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def rel(path):
    p = Path(path)
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def die(msg):
    print(f"\nSTEP 6a FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def synthetic_root(cfg, split, distortion, strength):
    return cfg["output"]["synthetic_root_pattern"].format(
        split=split, distortion=distortion, strength=strength)


def rewrite_path(cfg, path, split, distortion, strength):
    frm = cfg["output"]["path_rewrite_from"].format(split=split)
    to = cfg["output"]["path_rewrite_to"].format(
        split=split, distortion=distortion, strength=strength)
    if frm not in path:
        die(f"path_rewrite pattern {frm!r} does not match {path!r}")
    return path.replace(frm, to, 1)


def check_step4_agreement(cfg, conditions):
    if not cfg["output"].get("assert_matches_step4_path_rewrite", True):
        return "skipped by config"
    step4 = load_config(resolve(cfg["input"]["features_config"]))
    probe = "data/Adresso/train_split/preprocessed/adrso002.wav"
    for condition, spec in conditions.items():
        s4 = step4["conditions"].get(condition)
        if s4 is None:
            die(f"config/step4_features.yaml declares no condition {condition!r}")
        if s4["distortion"] != spec["distortion"] or s4["strength"] != spec["strength"]:
            die(f"{condition}: distortion/strength differ between Step 4 and Step 6 "
                f"({s4['distortion']}/{s4['strength']} vs "
                f"{spec['distortion']}/{spec['strength']})")
        rewrite = s4.get("path_rewrite")
        if not rewrite:
            die(f"config/step4_features.yaml has no path_rewrite for {condition}")
        theirs = probe.replace(rewrite["from"].format(split="train"),
                               rewrite["to"].format(split="train"), 1)
        ours = rewrite_path(cfg, probe, "train", spec["distortion"], spec["strength"])
        if theirs != ours:
            die(f"{condition}: Step 4 expects {theirs!r} but Step 6 would write {ours!r}")
    return "verified against config/step4_features.yaml"


def check_manifest_time_base(manifest, full_samples, sample_rate, stream_label="chunk"):
    pat = manifest
    problems = []
    starts = pat["start_sec"].to_numpy(dtype=float)
    ends = pat["end_sec"].to_numpy(dtype=float)
    start_s = np.array([sec_to_sample(v, sample_rate) for v in starts])
    end_s = np.array([sec_to_sample(v, sample_rate) for v in ends])

    bad_len = np.where((end_s - start_s) != pat["n_samples"].to_numpy(dtype=int))[0]
    if bad_len.size:
        problems.append(f"{bad_len.size} {stream_label}(s) where round(end*sr)-round(start*sr) "
                        f"!= n_samples, e.g. {pat['chunk_id'].iloc[bad_len[0]]}")

    dur = pat["duration_sec"].to_numpy(dtype=float)
    bad_dur = np.where(np.abs(dur - (ends - starts)) > 1e-9)[0]
    if bad_dur.size:
        problems.append(f"{bad_dur.size} {stream_label}(s) where duration_sec != end_sec-start_sec, "
                        f"e.g. {pat['chunk_id'].iloc[bad_dur[0]]}")

    limits = pat["participant_id"].map(full_samples)
    if limits.isna().any():
        missing = pat.loc[limits.isna(), "participant_id"].unique()[:5]
        problems.append(f"{stream_label} rows for participants with no FULL recording: {list(missing)}")
    else:
        over = np.where(end_s > limits.to_numpy(dtype=int))[0]
        if over.size:
            problems.append(f"{over.size} {stream_label}(s) ending past the FULL recording, "
                            f"e.g. {pat['chunk_id'].iloc[over[0]]}")

    bad_order = np.where(end_s <= start_s)[0]
    if bad_order.size:
        problems.append(f"{bad_order.size} {stream_label}(s) with end <= start, "
                        f"e.g. {pat['chunk_id'].iloc[bad_order[0]]}")
    return problems


def _load_rir_wav(path, sample_rate):
    raw, sr = sf.read(str(path), dtype="float64", always_2d=False)
    rir = np.asarray(raw, dtype=np.float64)
    if rir.ndim > 1:
        rir = rir[:, 0]
    if int(sr) != int(sample_rate):
        rir = librosa.resample(rir, orig_sr=int(sr), target_sr=int(sample_rate))
    return rir


def render_rirs(cfg, conditions):
    reverb = cfg["reverb"]
    sample_rate = cfg["sample_rate_hz"]
    rir_dir = resolve(cfg["outputs"]["rir_dir"])
    rir_dir.mkdir(parents=True, exist_ok=True)

    metadata = {}

    sim_specs = {c: s for c, s in conditions.items() if s["distortion"] == "reverb"}
    if sim_specs:
        sim_cfg = reverb["families"]["simulated"]
        room = sim_cfg["room"]
        calibration = sim_cfg.get("calibration", {})
        for condition, spec in sim_specs.items():
            target = float(spec["target_t60_sec"])
            t60_tag = f"{target:g}".replace(".", "p")
            rir_id = sim_cfg["rir_id_pattern"].format(t60_tag=t60_tag, target_t60_sec=target)
            print(f"  {condition}: rendering RIR for target T60 = {target} s ...", flush=True)
            info = build_rir(
                target_t60_sec=target,
                dimensions=room["dimensions"],
                source_position=room["source_position"],
                microphone_position=room["microphone_position"],
                sample_rate=sample_rate,
                calibrate=bool(sim_cfg.get("calibrate_to_measured_t60", True)),
                bounds_sec=calibration.get("search_bounds_sec", [0.05, 1.5]),
                tolerance_sec=calibration.get("tolerance_sec", 0.005),
                max_iterations=calibration.get("max_iterations", 40),
                decay_db=sim_cfg.get("measure_decay_db", 60),
                secondary_decay_db=sim_cfg.get("secondary_decay_db", []),
            )
            rir_path = Path(cfg["outputs"]["rir_path_pattern"].format(rir_id=rir_id))
            np.save(resolve(rir_path), info["rir"].astype(np.float64))

            record = {k: v for k, v in info.items() if k != "rir"}
            record["condition"] = condition
            record["rir_id"] = rir_id
            record["rir_path"] = rel(resolve(rir_path))
            record["rir_family"] = "simulated"
            record["sample_rate_hz"] = sample_rate
            record["room_dimensions_m"] = room["dimensions"]
            record["source_position_m"] = room["source_position"]
            record["microphone_position_m"] = room["microphone_position"]
            record["source_mic_distance_m"] = float(np.linalg.norm(
                np.array(room["microphone_position"], dtype=float)
                - np.array(room["source_position"], dtype=float)))
            metadata[condition] = record

            deviation = abs(record["measured_t60_sec"] - target)
            flag = ""
            if deviation > float(sim_cfg.get("report_t60_deviation_over_sec", 0.02)):
                flag = "   <-- REPORTED: measured deviates from target"
            print(f"    requested={record['requested_t60_sec']:.5f} s  "
                  f"absorption={record['absorption']:.5f}  max_order={record['max_order']}  "
                  f"measured={record['measured_t60_sec']:.4f} s  "
                  f"({record['calibration_iterations']} iterations)  "
                  f"direct_path={record['direct_path_samples']} samples{flag}", flush=True)

    real_specs = {c: s for c, s in conditions.items() if s["distortion"] == "reverb_real_rir"}
    if real_specs:
        real_cfg = reverb["families"]["real_measured"]
        corpus_dir = resolve(real_cfg["corpus_dir"])
        if not corpus_dir.is_dir():
            die(f"real-RIR corpus not found: {rel(corpus_dir)} -- run "
                "shell_scripts/step6/00_fetch_rirs_noises.sh first")
        decay_db = real_cfg.get("measure_decay_db", 60)
        secondary_decay_db = real_cfg.get("secondary_decay_db", [])

        print(f"  measuring real-RIR candidates in {rel(corpus_dir)} ...", flush=True)
        candidates, rir_arrays = [], {}
        for path in sorted(corpus_dir.rglob("*.wav")):
            rir = _load_rir_wav(path, sample_rate)
            measured = measure_t60(rir, sample_rate, decay_db)
            if not np.isfinite(measured):
                continue
            key = rel(path)
            candidates.append({"path": key, "measured_t60_sec": float(measured),
                               "n_taps": int(rir.size)})
            rir_arrays[key] = rir
        if not candidates:
            die(f"no candidate RIR in {rel(corpus_dir)} produced a finite measured T60")

        idx_out = resolve(cfg["outputs"]["real_rir_index_csv"])
        idx_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(candidates).to_csv(idx_out, index=False)
        print(f"  real-RIR index  : {len(candidates)} candidate file(s) -> {rel(idx_out)}")

        selection_rows = []
        for condition, spec in real_specs.items():
            target = float(spec["target_t60_sec"])
            best = select_nearest_t60_rir(candidates, target)
            rir = rir_arrays[best["path"]]
            direct_idx = direct_path_index(rir)
            secondary = {f"measured_t60_sec_decay{int(db)}": measure_t60(rir, sample_rate, db)
                        for db in secondary_decay_db}

            source_stem = Path(best["path"]).stem
            rir_id = real_cfg["rir_id_pattern"].format(source_file_stem=source_stem)
            rir_path = Path(cfg["outputs"]["rir_path_pattern"].format(rir_id=rir_id))
            np.save(resolve(rir_path), rir.astype(np.float64))

            record = {
                "condition": condition,
                "rir_id": rir_id,
                "rir_path": rel(resolve(rir_path)),
                "rir_family": "real_measured",
                "source_path": best["path"],
                "target_t60_sec": target,
                "requested_t60_sec": None,
                "absorption": None,
                "max_order": None,
                "measured_t60_sec": best["measured_t60_sec"],
                "direct_path_samples": direct_idx,
                "n_taps": int(rir.size),
                "decay_db": int(decay_db),
                "calibrated": False,
                "calibration_iterations": None,
                "calibration_history": None,
                "secondary_t60": secondary,
                "sample_rate_hz": sample_rate,
            }
            metadata[condition] = record

            deviation = abs(record["measured_t60_sec"] - target)
            flag = ""
            if deviation > float(real_cfg.get("report_t60_deviation_over_sec", 0.05)):
                flag = "   <-- REPORTED: measured deviates from target"
            print(f"  {condition}: selected {best['path']} for target T60 = {target} s  "
                  f"measured={record['measured_t60_sec']:.4f} s  "
                  f"direct_path={direct_idx} samples{flag}", flush=True)

            selection_rows.append({
                "target_t60_sec": target,
                "selected_rir_id": rir_id,
                "selected_rir_path": best["path"],
                "selected_rir_sha256": file_sha256(resolve(best["path"])),
                "measured_t60_sec": best["measured_t60_sec"],
                "t60_error_sec": deviation,
                "corpus_source": real_cfg["corpus_name"],
                "selection_rank_or_cost": deviation,
                "status": "REPORTED_DEVIATION" if flag else "ok",
            })

        selected_ids = [r["selected_rir_id"] for r in selection_rows]
        if len(set(selected_ids)) != len(selected_ids):
            die(f"REVERB_REAL selected the same RIR for more than one T60 target: "
                f"{selected_ids}")

        sel_out = resolve(cfg["outputs"]["real_rir_selection_manifest_csv"])
        sel_out.parent.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(selection_rows).to_csv(sel_out, index=False)
        print(f"  real-RIR selection: {len(selection_rows)} distinct target(s) "
              f"-> {rel(sel_out)}")

    out_json = resolve(cfg["outputs"]["rir_metadata_json"])
    with open(out_json, "w") as f:
        json.dump(metadata, f, indent=2)
    print(f"  RIR metadata -> {rel(out_json)}")
    return metadata


def build_external_datasets_manifest(cfg, conditions):
    needs = {"musan": any(s["distortion"] == "snr_real_noise" for s in conditions.values()),
             "rirs_noises": any(s["distortion"] == "reverb_real_rir" for s in conditions.values())}
    rows = []
    for key in ("musan", "rirs_noises"):
        ext = cfg["external_data"][key]
        root = resolve(ext["root"])
        provenance_path = root.parent / "download_provenance.json"
        prov = {}
        if provenance_path.is_file():
            with open(provenance_path) as f:
                prov = json.load(f)
        rows.append({
            "dataset_name": ext["dataset_name"],
            "openslr_id": ext["openslr_id"],
            "resource_url": ext["resource_url"],
            "archive_filename": ext["archive_filename"],
            "archive_local_path": prov.get("local_archive_path", "NA"),
            "archive_sha256": prov.get("local_sha256", "NA"),
            "extraction_root": rel(root),
            "license": ext["license"],
            "status": "ok" if root.is_dir() else "MISSING",
        })
    out = resolve(cfg["outputs"]["external_acoustic_datasets_manifest_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_csv(out, index=False)
    print(f"  external datasets -> {rel(out)}")
    for key, row in zip(("musan", "rirs_noises"), rows):
        if needs[key] and row["status"] != "ok":
            die(f"{row['dataset_name']}: corpus root missing "
                f"({row['extraction_root']}) -- run its fetch script first")
    return rows


def _load_mono(path):
    raw, sr = sf.read(str(path), dtype="float64", always_2d=False)
    x = np.asarray(raw, dtype=np.float64)
    return (x if x.ndim == 1 else x.mean(axis=1)), int(sr), (1 if x.ndim == 1 else x.shape[1])


def _screen_musan_candidates(cfg, real_cfg, ext, sample_rate, longest_full_sec):
    corpus_root = resolve(ext["root"])
    window_sec = float(real_cfg["screening"].get("percentile_window_sec", 1.0))
    screening = real_cfg["screening"]

    candidate_paths = sorted(corpus_root.glob(ext["allowed_noise_glob"]))
    if not candidate_paths:
        die(f"no file under {rel(corpus_root)}/{ext['allowed_noise_glob']}")

    rows = []
    for path in candidate_paths:
        row = {"source_path": rel(path), "noise_source_id": path.stem}
        try:
            info = sf.info(str(path))
            mono, native_sr, channels = _load_mono(path)
        except Exception as exc:
            rows.append({**row, "eligible": False,
                        "automatic_rejection_reason": f"unreadable: {exc}",
                        "duration_sec": np.nan, "native_sample_rate_hz": np.nan,
                        "channels": np.nan, "rms_dbfs": np.nan, "peak_abs": np.nan,
                        "clip_fraction": np.nan, "rms_db_spread": np.nan, "sha256": "NA"})
            continue

        finite = bool(np.all(np.isfinite(mono)))
        try:
            if int(native_sr) != int(sample_rate):
                librosa.resample(mono[:native_sr], orig_sr=int(native_sr),
                                 target_sr=int(sample_rate))
            resample_ok = True
        except Exception:
            resample_ok = False

        stats = musan_screening_stats(mono, native_sr, window_sec)
        duration_sec = float(info.frames) / float(info.samplerate)

        reasons = []
        if not finite:
            reasons.append("non-finite samples")
        if duration_sec < longest_full_sec:
            reasons.append(f"duration {duration_sec:.1f}s < longest FULL {longest_full_sec:.1f}s")
        if stats["rms_dbfs"] <= float(screening["min_rms_dbfs"]):
            reasons.append(f"rms_dbfs {stats['rms_dbfs']:.1f} <= {screening['min_rms_dbfs']}")
        if stats["clip_fraction"] > float(screening["max_clip_fraction"]):
            reasons.append(f"clip_fraction {stats['clip_fraction']:.4f} > "
                           f"{screening['max_clip_fraction']}")
        if (not np.isfinite(stats["rms_db_spread"])
                or stats["rms_db_spread"] > float(screening["max_rms_db_spread"])):
            reasons.append(f"rms_db_spread {stats['rms_db_spread']:.1f} > "
                           f"{screening['max_rms_db_spread']}")
        if not resample_ok:
            reasons.append("cannot resample to project sample rate")

        rows.append({
            **row,
            "native_sample_rate_hz": int(info.samplerate),
            "channels": int(channels),
            "duration_sec": duration_sec,
            "rms_dbfs": stats["rms_dbfs"],
            "peak_abs": stats["peak_abs"],
            "clip_fraction": stats["clip_fraction"],
            "p05_1s_rms_db": stats["p05_1s_rms_db"],
            "p50_1s_rms_db": stats["p50_1s_rms_db"],
            "p95_1s_rms_db": stats["p95_1s_rms_db"],
            "rms_db_spread": stats["rms_db_spread"],
            "sha256": file_sha256(path),
            "eligible": len(reasons) == 0,
            "automatic_rejection_reason": "; ".join(reasons),
        })
    return rows


def build_real_noise_selection(cfg, conditions, full_samples):
    if not any(s["distortion"] == "snr_real_noise" for s in conditions.values()):
        return None

    real_cfg = cfg["noise"]["families"]["real_musan"]
    ext = cfg["external_data"]["musan"]
    sample_rate = cfg["sample_rate_hz"]
    corpus_root = resolve(ext["root"])
    if not corpus_root.is_dir():
        die(f"MUSAN corpus not found: {rel(corpus_root)} -- run "
            "shell_scripts/step6/00b_fetch_musan.sh first")

    longest_full_sec = max(n / sample_rate for n in full_samples.values())
    print(f"  screening MUSAN {ext['allowed_noise_glob']} against the longest "
          f"FULL recording ({longest_full_sec:.1f} s) ...")
    rows = _screen_musan_candidates(cfg, real_cfg, ext, sample_rate, longest_full_sec)

    out = resolve(cfg["outputs"]["real_noise_selection_manifest_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)

    eligible = [r for r in rows if r["eligible"]]
    if not eligible:
        pd.DataFrame(rows).to_csv(out, index=False)
        die(f"no MUSAN candidate passed screening -- see {rel(out)}. "
            "Section 10.2 forbids silently relaxing these thresholds.")

    eligible.sort(key=lambda r: (r["rms_db_spread"], -r["duration_sec"], r["source_path"]))
    rank_by_path = {r["source_path"]: i + 1 for i, r in enumerate(eligible)}
    for r in rows:
        r["candidate_rank"] = rank_by_path.get(r["source_path"])

    rejected_by_sha256 = {r["sha256"]: r.get("reason", "")
                          for r in (real_cfg.get("rejected_candidates") or [])}

    human_approved = bool(real_cfg.get("human_approved", False))
    if human_approved:
        approved_path_cfg = real_cfg.get("approved_noise_path")
        approved_sha256_cfg = real_cfg.get("approved_noise_sha256")
        if not approved_path_cfg or not approved_sha256_cfg:
            die("noise.families.real_musan.human_approved is true but "
                "approved_noise_path/approved_noise_sha256 are not both set")
        approved_rel = rel(resolve(approved_path_cfg))
        match = next((r for r in eligible if r["source_path"] == approved_rel), None)
        if match is None:
            die(f"approved_noise_path {approved_path_cfg!r} is not an eligible "
                f"MUSAN candidate -- see {rel(out)}")
        if match["sha256"] != approved_sha256_cfg:
            die(f"approved_noise_sha256 mismatch for {approved_path_cfg!r}: "
                f"config says {approved_sha256_cfg}, computed hash is {match['sha256']}")

        for r in rows:
            is_match = r is match
            r["human_reviewed"] = is_match or r["sha256"] in rejected_by_sha256
            r["human_approved"] = is_match
            r["human_rejection_reason"] = rejected_by_sha256.get(r["sha256"], "")
            r["preview_path"] = (rel(resolve(cfg["outputs"]["real_noise_preview_wav"]))
                                 if is_match else "")
        pd.DataFrame(rows).to_csv(out, index=False)
        print(f"  real-noise selection: {len(eligible)}/{len(rows)} eligible, "
              f"APPROVED rank {match['candidate_rank']} {match['source_path']} "
              f"-> {rel(out)}")
        return match

    current = next((r for r in eligible if r["sha256"] not in rejected_by_sha256), None)
    if current is None:
        die("every eligible MUSAN candidate has been human-rejected -- see "
            "noise.families.real_musan.rejected_candidates; there is no "
            "remaining candidate to review")

    preview_path = resolve(cfg["outputs"]["real_noise_preview_wav"])
    preview_path.parent.mkdir(parents=True, exist_ok=True)
    mono, native_sr, _ = _load_mono(resolve(current["source_path"]))
    n_preview = min(mono.size,
                    int(round(float(real_cfg.get("preview_seconds", 25.0)) * native_sr)))
    sf.write(str(preview_path), mono[:n_preview].astype(np.float32), native_sr)

    for r in rows:
        is_current = r is current
        r["human_reviewed"] = is_current or r["sha256"] in rejected_by_sha256
        r["human_approved"] = False
        r["human_rejection_reason"] = rejected_by_sha256.get(r["sha256"], "")
        r["preview_path"] = rel(preview_path) if is_current else ""
    pd.DataFrame(rows).to_csv(out, index=False)

    die(
        "MUSAN candidate NOT yet approved.\n"
        f"    candidate_rank {current['candidate_rank']}\n"
        f"    path            {current['source_path']}\n"
        f"    sha256          {current['sha256']}\n"
        f"    preview         {rel(preview_path)}  "
        f"(listen to this, ~{float(real_cfg.get('preview_seconds', 25.0)):.0f}s)\n"
        f"    table           {rel(out)}\n"
        "  To APPROVE, set in config/step6_synthetic.yaml under "
        "noise.families.real_musan:\n"
        "      human_approved: true\n"
        f"      approved_noise_path: {current['source_path']}\n"
        f"      approved_noise_sha256: {current['sha256']}\n"
        "  To REJECT and move to the next ranked candidate, add under "
        "noise.families.real_musan.rejected_candidates:\n"
        f"      - sha256: {current['sha256']}\n"
        "        reason: <one of section 11's predefined reasons>\n"
        "  then re-run this step.")


def build(cfg):
    sample_rate = int(cfg["sample_rate_hz"])
    conditions = {name: spec for name, spec in cfg["conditions"].items()
                  if spec.get("generate")}
    if not conditions:
        die("no condition has generate: true")

    print("STEP 6a -- SYNTHETIC GENERATION INDEX")
    print(f"  config          : {cfg['_config_path']}")
    print(f"  conditions      : {', '.join(conditions)}")
    print(f"  path agreement  : {check_step4_agreement(cfg, conditions)}")

    qc = pd.read_csv(resolve(cfg["input"]["qc_table_csv"]))
    pat = pd.read_csv(resolve(cfg["input"]["pat_manifest_csv"]))
    sil_enabled = bool(cfg["streams"].get("SIL", {}).get("enabled", False))
    if sil_enabled:
        sil = pd.read_csv(resolve(cfg["input"]["sil_manifest_csv"]))
    else:
        sil = pd.DataFrame(columns=SIL_MANIFEST_COLUMNS)
    print(f"  QC table        : {len(qc)} recordings")
    print(f"  PAT manifest    : {len(pat)} chunks, "
          f"{pat['participant_id'].nunique()} participants")
    print(f"  SIL manifest    : {len(sil)} chunks, "
          f"{sil['participant_id'].nunique()} participants")

    split_of = {p: s["split"] for p, s in cfg["partitions"].items()}
    for partition, spec in cfg["partitions"].items():
        n = int((qc["partition"] == partition).sum())
        if n != int(spec["expected_n"]):
            die(f"{partition}: expected {spec['expected_n']} recordings, QC table has {n}")
    if len(qc) != int(cfg["expected_n_participants"]):
        die(f"expected {cfg['expected_n_participants']} participants, QC table has {len(qc)}")

    full_samples, full_path = {}, {}
    for row in qc.itertuples(index=False):
        path = resolve(row.preprocessed_path)
        if not path.exists():
            die(f"{row.participant_id}: preprocessed FULL recording missing: {rel(path)}")
        info = sf.info(str(path))
        if int(info.samplerate) != sample_rate:
            die(f"{row.participant_id}: preprocessed sample rate is {info.samplerate}, "
                f"expected {sample_rate}")
        if int(info.channels) != 1:
            die(f"{row.participant_id}: preprocessed audio has {info.channels} channels, "
                "expected mono")
        full_samples[row.participant_id] = int(info.frames)
        full_path[row.participant_id] = str(row.preprocessed_path)

    problems = check_manifest_time_base(pat, full_samples, sample_rate, "PAT chunk")
    problems += check_manifest_time_base(sil, full_samples, sample_rate, "SIL chunk")
    if problems:
        die("the frozen Step 3 time base does not hold:\n    - " + "\n    - ".join(problems))
    print(f"  time base       : verified, round(sec*{sample_rate}) exact on all "
          f"{len(pat)} PAT + {len(sil)} SIL chunks")

    build_external_datasets_manifest(cfg, conditions)
    rir_meta = render_rirs(cfg, conditions)
    approved_noise = build_real_noise_selection(cfg, conditions, full_samples)

    region_cfg = cfg["snr_power_region"]
    min_region = float(region_cfg.get("min_region_sec", 0.0))
    regions = {}
    for pid, group in pat.groupby("participant_id", sort=False):
        intervals = active_speech_intervals(
            zip(group["start_sec"], group["end_sec"]), full_samples[pid], sample_rate)
        seconds = region_duration_sec(intervals, sample_rate)
        if seconds < min_region:
            if region_cfg.get("on_empty_region", "fail") == "fail":
                die(f"{pid}: active-speech region is {seconds:.3f} s, below the "
                    f"{min_region} s minimum. Section 7 fixes this region before "
                    "generation; there is deliberately no fallback to the whole file.")
        regions[pid] = (len(intervals), seconds)
    lengths = np.array([v[1] for v in regions.values()])
    print(f"  SNR region      : frozen PAT union, {lengths.min():.1f}-{lengths.max():.1f} s "
          f"(median {np.median(lengths):.1f} s) over {len(regions)} participants")

    noise_families = cfg["noise"]["families"]
    distortion_to_noise_family = {"snr_additive": "white", "snr_real_noise": "real_musan"}
    seed_cache = {}

    def noise_seed_for(pid, family_key, family_cfg):
        cache_key = (pid, family_key)
        if cache_key not in seed_cache:
            base = int(family_cfg.get("seed", cfg["seed"]))
            salt = family_cfg.get("seed_salt")
            _, seed_int = participant_seed(pid, base, salt=salt)
            seed_cache[cache_key] = seed_int
        return seed_cache[cache_key]

    n_chunks = pat.groupby("participant_id").size().to_dict()
    n_sil_chunks = sil.groupby("participant_id").size().to_dict()

    rows = []
    for row in qc.sort_values(["partition", "participant_id"]).itertuples(index=False):
        pid, partition = row.participant_id, row.partition
        split = split_of[partition]
        original = full_path[pid]
        n_intervals, region_sec = regions.get(pid, (0, 0.0))

        for condition, spec in conditions.items():
            distortion, strength = spec["distortion"], spec["strength"]
            is_snr = distortion in distortion_to_noise_family
            is_reverb = distortion in ("reverb", "reverb_real_rir")
            synthetic = rewrite_path(cfg, original, split, distortion, strength)
            root = synthetic_root(cfg, split, distortion, strength)
            meta = rir_meta.get(condition, {})

            noise_source_path = noise_source_sha256 = noise_human_approved = "NA"
            if distortion == "snr_additive":
                family_cfg = noise_families["white"]
                seed_int = noise_seed_for(pid, "white", family_cfg)
                noise_source = f"{family_cfg['source_type']}:{family_cfg['noise_type']}"
                noise_id = family_cfg["noise_id_pattern"].format(
                    participant_id=pid, seed=seed_int)
            elif distortion == "snr_real_noise":
                family_cfg = noise_families["real_musan"]
                seed_int = "NA"
                noise_source = f"{family_cfg['source_type']}:{family_cfg['noise_type']}"
                noise_id = family_cfg["noise_id_pattern"].format(
                    noise_source_id=approved_noise["noise_source_id"])
                noise_source_path = approved_noise["source_path"]
                noise_source_sha256 = approved_noise["sha256"]
                noise_human_approved = True
            else:
                seed_int, noise_id, noise_source = "NA", "NA", "NA"

            rows.append({
                "participant_id": pid,
                "partition": partition,
                "split": split,
                "condition": condition,
                "distortion": distortion,
                "strength": strength,
                "original_full_path": original,
                "synthetic_full_path": synthetic,
                "synthetic_pat_dir": f"{root}/PAT/{pid}",
                "synthetic_sil_dir": f"{root}/SIL/{pid}",
                "original_num_samples": full_samples[pid],
                "sample_rate_hz": sample_rate,
                "target_snr_db": spec["target_snr_db"] if is_snr else "NA",
                "noise_id": noise_id,
                "noise_source": noise_source,
                "noise_seed": seed_int,
                "noise_source_path": noise_source_path,
                "noise_source_sha256": noise_source_sha256,
                "noise_human_approved": noise_human_approved,
                "snr_region_n_intervals": n_intervals if is_snr else "NA",
                "snr_region_sec": round(region_sec, 6) if is_snr else "NA",
                "target_t60_sec": spec["target_t60_sec"] if is_reverb else "NA",
                "rir_id": meta.get("rir_id", "NA"),
                "rir_path": meta.get("rir_path", "NA"),
                "n_pat_chunks": int(n_chunks.get(pid, 0)),
                "n_sil_chunks": int(n_sil_chunks.get(pid, 0)),
                "status": "pending",
            })

    index = pd.DataFrame(rows, columns=INDEX_COLUMNS)
    out = resolve(cfg["outputs"]["generation_index_csv"])
    out.parent.mkdir(parents=True, exist_ok=True)
    index.to_csv(out, index=False)

    print(f"\n  generation work : {len(index)} (participant, condition) pairs")
    print(index.groupby(["condition", "partition"]).size().to_string())
    print(f"\n  wrote {rel(out)}")

    metadata = {
        "step": "6a",
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "config": cfg["_config_path"],
        "n_participants": int(len(qc)),
        "n_conditions_generated": len(conditions),
        "n_index_rows": int(len(index)),
        "n_pat_chunks": int(len(pat)),
        "n_sil_chunks": int(len(sil)),
        "sample_rate_hz": sample_rate,
        "noise_families": {
            name: (
                {"source_type": fam["source_type"], "noise_type": fam["noise_type"],
                 "seed": int(fam.get("seed", cfg["seed"])), "seed_salt": fam.get("seed_salt")}
                if name != "real_musan" else
                {"source_type": fam["source_type"], "noise_type": fam["noise_type"],
                 "corpus": fam["corpus"], "human_approved": True,
                 "approved_noise_source_id": approved_noise["noise_source_id"],
                 "approved_noise_path": approved_noise["source_path"],
                 "approved_noise_sha256": approved_noise["sha256"],
                 "approved_candidate_rank": approved_noise["candidate_rank"]}
            )
            for name, fam in noise_families.items()
            if any(distortion_to_noise_family.get(s["distortion"]) == name
                  for s in conditions.values())
        },
        "snr_power_region": {"definition": region_cfg["definition"],
                             "min_sec": float(lengths.min()),
                             "median_sec": float(np.median(lengths)),
                             "max_sec": float(lengths.max())},
        "rir": rir_meta,
        "vad_rerun": False,
        "segmentation_recomputed": False,
    }
    meta_out = resolve(cfg["outputs"]["index_metadata_json"])
    meta_out.parent.mkdir(parents=True, exist_ok=True)
    with open(meta_out, "w") as f:
        json.dump(metadata, f, indent=2, default=str)
    print(f"  wrote {rel(meta_out)}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step6_synthetic.yaml")
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    cfg["_config_path"] = args.config
    build(cfg)


if __name__ == "__main__":
    main()
