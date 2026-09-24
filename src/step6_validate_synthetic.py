#!/usr/bin/env python3
import argparse
import json
import re
import sys
from datetime import datetime
from pathlib import Path

import librosa
import numpy as np
import pandas as pd
import soundfile as sf
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from step6_synthesis import (  # noqa: E402
    active_speech_intervals,
    file_sha256,
    gather_region,
    make_noise,
    participant_seed,
    snr_alpha,
)

FORBIDDEN_IMPORTS = ["pyannote", "webrtcvad", "silero", "speechbrain"]
STEP6_SOURCES = ["step6_synthesis.py", "step6_build_synthetic_index.py",
                 "step6_generate_synthetic.py", "step6_aggregate_synthetic.py",
                 "step6_synthetic_qc.py", "step6_aggregate_qc.py",
                 "step6_validate_synthetic.py"]

NOISE_FAMILY_BY_DISTORTION = {"snr_additive": "white", "snr_real_noise": "real_musan"}
INTENDED_METRIC_BY_DISTORTION = {
    "snr_additive": "dWADA", "snr_real_noise": "dWADA",
    "reverb": "dSRMR", "reverb_real_rir": "dSRMR",
}


def load_mono_resampled(path, sample_rate):
    raw, sr = sf.read(str(path), dtype="float64", always_2d=False)
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim > 1:
        raw = raw.mean(axis=1)
    if int(sr) != int(sample_rate):
        raw = librosa.resample(raw, orig_sr=int(sr), target_sr=int(sample_rate))
    return raw


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


class Gate:

    def __init__(self):
        self.lines, self.failures = [], []

    def check(self, ok, name, detail=""):
        tag = "PASS" if ok else "FAIL"
        self.lines.append(f"  [{tag}] {name}" + (f" -- {detail}" if detail else ""))
        if not ok:
            self.failures.append(f"{name}: {detail}")
        return ok

    def note(self, text):
        self.lines.append(f"         {text}")


def check_full_recordings(cfg, gate, audio, qc):
    sample_rate = int(cfg["sample_rate_hz"])
    synth = audio[audio["condition"] != "ORIGINAL"]

    missing, wrong_sr, wrong_len = [], [], []
    for row in synth.to_dict("records"):
        path = resolve(row["synthetic_full_path"])
        if not path.exists():
            missing.append(row["synthetic_full_path"])
            continue
        info = sf.info(str(path))
        if int(info.samplerate) != sample_rate or int(info.channels) != 1:
            wrong_sr.append(row["synthetic_full_path"])
        if int(info.frames) != int(row["original_num_samples"]):
            wrong_len.append(row["synthetic_full_path"])

    gate.check(not missing, "every synthetic FULL exists",
               f"{len(missing)} missing, e.g. {missing[:2]}" if missing
               else f"{len(synth)} files")
    gate.check(not wrong_sr, "sample rate and channels correct",
               f"{len(wrong_sr)} wrong, e.g. {wrong_sr[:2]}" if wrong_sr else
               f"{sample_rate} Hz mono")
    gate.check(not wrong_len, "sample count equals the original (section 8)",
               f"{len(wrong_len)} differ, e.g. {wrong_len[:2]}" if wrong_len
               else f"{len(synth)} files")

    bad_status = qc[~qc["status"].astype(str).str.startswith("ok")]
    gate.check(len(bad_status) == 0, "all waveforms finite and readable",
               f"{len(bad_status)} QC failures" if len(bad_status)
               else f"verified over all {len(qc)} recordings by Step 6d")

    limit = float(cfg["amplitude"]["peak_limit"])
    synth_qc = qc[qc["condition"] != "ORIGINAL"]
    peaks = pd.to_numeric(synth_qc["peak"], errors="coerce")
    over = synth_qc[peaks > limit + 1e-6]
    gate.check(len(over) == 0, "no unintended clipping (section 9)",
               f"{len(over)} recording(s) exceed the {limit} peak limit" if len(over)
               else f"max peak {peaks.max():.4f} <= {limit}")

    scales = pd.to_numeric(synth["clip_guard_scale"], errors="coerce")
    n_scaled = int((scales < 1.0).sum())
    gate.note(f"clip guard applied to {n_scaled} of {len(synth)} recordings "
              f"(global rescale, SNR relationship preserved; "
              f"min scale {scales.min():.4f})")


def check_pat(cfg, gate, segments):
    sample_rate = int(cfg["sample_rate_hz"])
    synth = segments[segments["condition"] != "ORIGINAL"]

    missing = [p for p in synth["output_chunk_path"] if not resolve(p).exists()]
    gate.check(not missing, "every synthetic chunk exists (PAT and SIL)",
               f"{len(missing)} missing, e.g. {missing[:2]}" if missing
               else f"{len(synth)} chunks")

    durations = pd.to_numeric(segments["duration_sec"], errors="coerce")
    gate.check(bool((durations > 0).all()), "every chunk duration > 0",
               f"{int((durations <= 0).sum())} non-positive" if not (durations > 0).all()
               else f"min {durations.min():.4f} s")

    keys = ["participant_id", "stream", "segment_id"]
    spread = segments.groupby(keys)[["start_sec", "end_sec", "duration_sec"]].nunique()
    drifted = spread[(spread > 1).any(axis=1)]
    gate.check(len(drifted) == 0, "timestamps identical across all conditions (section 22)",
               f"{len(drifted)} segment(s) drifted, e.g. {drifted.index[0]}"
               if len(drifted) else
               f"{segments.groupby(keys).ngroups} segments x "
               f"{segments['condition'].nunique()} conditions")

    per_condition = segments.groupby("condition")["segment_id"].nunique()
    gate.check(per_condition.nunique() == 1,
               "segment ids match ORIGINAL in every condition",
               f"counts differ: {per_condition.to_dict()}" if per_condition.nunique() != 1
               else f"{int(per_condition.iloc[0])} segments per condition")

    sample_bad = []
    for row in synth.sample(min(len(synth), 400), random_state=0).to_dict("records"):
        path = resolve(row["output_chunk_path"])
        if not path.exists():
            continue
        if int(sf.info(str(path)).frames) != int(row["n_samples"]):
            sample_bad.append(row["output_chunk_path"])
    gate.check(not sample_bad, "chunk sample counts match the frozen boundaries",
               f"{len(sample_bad)} differ, e.g. {sample_bad[:2]}" if sample_bad
               else f"spot-checked {min(len(synth), 400)} chunks")


def check_no_vad(gate):
    offenders = []
    for name in STEP6_SOURCES:
        path = REPO_ROOT / "src" / name
        if not path.exists():
            continue
        text = path.read_text()
        for module in FORBIDDEN_IMPORTS:
            if re.search(rf"^\s*(import|from)\s+{module}\b", text, re.MULTILINE):
                offenders.append(f"{name} imports {module}")
    gate.check(not offenders, "no VAD or segmentation is rerun (section 16)",
               "; ".join(offenders) if offenders else
               f"none of {', '.join(FORBIDDEN_IMPORTS)} imported by any Step 6 source")


def check_datasets(cfg, gate, audio, segments):
    n_conditions = len(cfg["conditions"])
    n_streams = len(cfg["streams"])
    gate.check(n_conditions == cfg["validation"]["assert_n_conditions"],
               "conditions enumerated", f"{n_conditions}")
    gate.check(n_streams == cfg["validation"]["assert_n_streams"],
               "streams enumerated", f"{n_streams}")
    gate.check(n_conditions * n_streams == cfg["validation"]["assert_n_datasets"],
               "dataset matrix", f"{n_conditions} x {n_streams} = "
                                 f"{n_conditions * n_streams}")

    enabled = [s for s, spec in cfg["streams"].items() if spec.get("enabled")]
    disabled = [s for s, spec in cfg["streams"].items() if not spec.get("enabled")]
    materialised = len(set(audio["condition"])) * len(enabled)
    expected = int(cfg["validation"]["expected_materialised_datasets"])
    detail = f"{', '.join(enabled)} enabled"
    if disabled:
        detail += f"; {', '.join(disabled)} pending upstream"
    gate.check(materialised == expected, "materialised datasets",
               f"{materialised} of {n_conditions * n_streams} ({detail})")

    counts = audio.groupby("condition")["participant_id"].nunique()
    gate.check(counts.nunique() == 1, "every condition covers every participant",
               f"counts differ: {counts.to_dict()}" if counts.nunique() != 1
               else f"{int(counts.iloc[0])} participants x {len(counts)} conditions")


def check_noise_reproducible(cfg, gate, audio):
    if not cfg["validation"].get("assert_noise_reproducible", True):
        gate.note("noise reproducibility check disabled by config")
        return
    sample_rate = int(cfg["sample_rate_hz"])
    tol = float(cfg["validation"]["noise_reproducibility_tolerance"])
    n_sample = int(cfg["validation"]["noise_reproducibility_sample_n"])
    pat = pd.read_csv(resolve(cfg["input"]["pat_manifest_csv"]))

    present = [d for d in NOISE_FAMILY_BY_DISTORTION if d in set(audio["distortion"])]
    if not present:
        gate.note("no SNR conditions to check")
        return

    real_noise_cache = {}
    per_family_n = max(1, n_sample // len(present))
    worst, failures, checked = 0.0, [], 0

    for distortion in present:
        family_name = NOISE_FAMILY_BY_DISTORTION[distortion]
        family_cfg = cfg["noise"]["families"][family_name]
        rows = audio[audio["distortion"] == distortion]
        picked = rows.sample(min(per_family_n, len(rows)), random_state=0)
        checked += len(picked)

        for row in picked.to_dict("records"):
            pid = row["participant_id"]
            x, _ = sf.read(str(resolve(row["original_full_path"])), dtype="float64")
            y, _ = sf.read(str(resolve(row["synthetic_full_path"])), dtype="float64")

            if family_name == "white":
                base_seed = int(family_cfg.get("seed", cfg["seed"]))
                salt = family_cfg.get("seed_salt")
                seq, seed_int = participant_seed(pid, base_seed, salt=salt)
                if seed_int != int(row["noise_seed"]):
                    failures.append(f"{pid} ({family_name}): seed {seed_int} != "
                                    f"recorded {row['noise_seed']}")
                    continue
                noise = make_noise(x.size, seq, family_cfg["noise_type"])
            else:
                source_path = row["noise_source_path"]
                actual_sha256 = file_sha256(resolve(source_path))
                if actual_sha256 != str(row["noise_source_sha256"]):
                    failures.append(f"{pid} ({family_name}): {source_path} now hashes to "
                                    f"{actual_sha256}, recorded {row['noise_source_sha256']}")
                    continue
                if source_path not in real_noise_cache:
                    real_noise_cache[source_path] = load_mono_resampled(
                        resolve(source_path), sample_rate)
                full_noise = real_noise_cache[source_path]
                if full_noise.size < x.size:
                    failures.append(f"{pid} ({family_name}): approved source is shorter "
                                    "than this recording")
                    continue
                noise = full_noise[:x.size]

            group = pat[pat["participant_id"] == pid]
            region = active_speech_intervals(
                zip(group["start_sec"], group["end_sec"]), x.size, sample_rate)
            alpha = snr_alpha(gather_region(x, region), gather_region(noise, region),
                              float(row["target_snr_db"]))

            scale = float(row["clip_guard_scale"])
            residual = (y / scale) - x
            error = float(np.max(np.abs(residual - alpha * noise)))
            worst = max(worst, error)
            if error > tol:
                failures.append(f"{pid} {row['condition']} ({family_name}): "
                                f"max error {error:.3e}")

    n_families = len(present)
    gate.check(not failures, "noise regenerates from its recorded identity (section 5)",
               "; ".join(failures[:3]) if failures else
               f"{checked} recordings re-derived across {n_families} noise "
               f"famil{'y' if n_families == 1 else 'ies'}, max error {worst:.2e} "
               f"(tolerance {tol:.0e})")

    bad_families = []
    for distortion in present:
        family_name = NOISE_FAMILY_BY_DISTORTION[distortion]
        key_col = "noise_seed" if family_name == "white" else "noise_source_sha256"
        ids = audio[audio["distortion"] == distortion].groupby(
            "participant_id")[key_col].nunique()
        if not bool((ids == 1).all()):
            bad_families.append(f"{family_name}: {int((ids > 1).sum())} "
                                "participant(s) differ")
    gate.check(not bad_families,
               "same noise realization at every SNR strength, per family (section 5)",
               "; ".join(bad_families) if bad_families else
               f"{n_families} noise famil{'y' if n_families == 1 else 'ies'} checked")


def check_real_noise_global_identity(cfg, gate, audio):
    rows = audio[audio["distortion"] == "snr_real_noise"]
    if rows.empty:
        gate.note("no snr_real_noise rows to check")
        return

    sha_values = sorted(rows["noise_source_sha256"].astype(str).unique())
    gate.check(len(sha_values) == 1,
               "SNR_REAL uses exactly one noise_source_sha256 globally (section 39)",
               f"{len(sha_values)} distinct value(s)" if len(sha_values) != 1
               else f"{sha_values[0][:16]}... across {len(rows)} rows, "
                    f"{rows['participant_id'].nunique()} participants")

    offsets = pd.to_numeric(rows["noise_offset"], errors="coerce")
    gate.check(bool((offsets == 0).all()),
               "SNR_REAL source offset is 0 for every row (section 12)",
               f"{int((offsets != 0).sum())} row(s) have a non-zero offset"
               if not bool((offsets == 0).all()) else f"{len(rows)} rows, all offset 0")

    approved = sorted(rows["noise_human_approved"].astype(str).unique())
    gate.check(approved in ([], ["True"], ["true"]),
               "SNR_REAL rows are all human_approved (section 11/39)",
               f"values seen: {approved}" if approved not in ([], ["True"], ["true"])
               else "human_approved == True for all rows")


def check_real_rir_global_uniqueness(cfg, gate, rir_meta):
    real_records = [r for r in rir_meta.values() if r.get("rir_family") == "real_measured"]
    if not real_records:
        gate.note("no reverb_real_rir conditions to check")
        return
    ids = [r["rir_id"] for r in real_records]
    targets = [r["target_t60_sec"] for r in real_records]
    gate.check(len(set(ids)) == len(ids) == 4,
               "REVERB_REAL uses exactly 4 distinct RIR ids (section 23/39)",
               f"{len(set(ids))} distinct of {len(ids)} row(s): {ids}")
    gate.check(len(set(targets)) == len(targets),
               "one frozen RIR id per T60 target bucket (section 23/39)",
               f"targets: {targets}")


def check_t60(cfg, gate):
    path = resolve(cfg["outputs"]["rir_metadata_json"])
    if not path.exists():
        gate.check(False, "RIR metadata exists", f"{path} missing")
        return {}
    meta = json.load(open(path))
    reverb_families = cfg["reverb"]["families"]
    thresholds = {
        "simulated": float(reverb_families.get("simulated", {}).get(
            "report_t60_deviation_over_sec", 0.02)),
        "real_measured": float(reverb_families.get("real_measured", {}).get(
            "report_t60_deviation_over_sec", 0.05)),
    }
    for condition, record in meta.items():
        family = record.get("rir_family", "simulated")
        limit = thresholds.get(family, 0.02)
        deviation = abs(record["measured_t60_sec"] - record["target_t60_sec"])
        if family == "simulated":
            detail = (f"target {record['target_t60_sec']:.3f} s, "
                      f"measured {record['measured_t60_sec']:.4f} s, "
                      f"absorption {record['absorption']:.5f}, "
                      f"{record['calibration_iterations']} calibration iterations")
        else:
            detail = (f"target {record['target_t60_sec']:.3f} s, "
                      f"measured {record['measured_t60_sec']:.4f} s, "
                      f"selected {record.get('source_path', record['rir_id'])}")
        gate.check(True, f"{condition} T60 recorded", detail)
        if deviation > limit:
            gate.note(f"REPORTED: {condition} measured T60 deviates from target by "
                      f"{deviation:.4f} s (> {limit} s). Recorded as-is; section 13 "
                      f"forbids regenerating RIRs to make this number smaller.")
    return meta


def final_report(cfg, gate, audio, segments, summary, cross, rir_meta):
    outputs = cfg["outputs"]
    lines = ["=" * 78, "STEP 6 -- SYNTHETIC ACOUSTIC DATA", "=" * 78, "", "METHODS", ""]

    lines += ["SNR"]
    for distortion, family_name in NOISE_FAMILY_BY_DISTORTION.items():
        family_cfg = cfg["noise"]["families"].get(family_name)
        grid = sorted({float(spec["target_snr_db"]) for spec in cfg["conditions"].values()
                      if spec["distortion"] == distortion}, reverse=True)
        if not family_cfg or not grid:
            continue
        lines.append(f"  {family_name}: {', '.join(f'{g:g} dB' for g in grid)}")
        if family_name == "white":
            lines.append(
                f"    noise = {family_cfg['source_type']}:{family_cfg['noise_type']}, "
                f"seed {family_cfg.get('seed')}, per-participant via blake2b")
        else:
            real_row = audio[audio["distortion"] == distortion]
            source = (real_row["noise_source_path"].iloc[0] if len(real_row) else "NA")
            lines.append(
                f"    noise = {family_cfg['source_type']}:{family_cfg['noise_type']}, "
                f"ONE human-approved file for the whole cohort ({source}), offset 0")
    lines += [
        "  implementation = torchaudio.functional.add_noise, calibrated over the",
        f"                   {cfg['snr_power_region']['definition']} active-speech region",
        "  same noise realization across every strength, per family = YES",
        "",
        "REVERB",
    ]
    for condition, record in rir_meta.items():
        lines.append(f"  {condition:<20} target T60 = {record['target_t60_sec']} s, "
                     f"measured = {record['measured_t60_sec']:.4f} s "
                     f"[{record.get('rir_family', 'simulated')}]")
    reverb_families = cfg["reverb"]["families"]
    sim_family = reverb_families.get("simulated")
    real_family = reverb_families.get("real_measured")
    if sim_family:
        room = sim_family["room"]
        lines += [
            "  simulated implementation = pyroomacoustics ShoeBox (image source),",
            "                   absorption from inverse_sabine, calibrated so",
            "                   MEASURED T60 hits the target",
            f"  room = {room['dimensions']} m, source {room['source_position']}, "
            f"mic {room['microphone_position']} ({room['source_mic_distance_m']} m apart)",
            "  room geometry fixed across strength = YES",
        ]
    if real_family:
        lines += [
            "  real_measured implementation = OpenSLR-28 RIRS_NOISES real RIRs,",
            "                   nearest-measured-T60 selection (no tunable parameter)",
            f"  corpus = {real_family['corpus_dir']}",
        ]
    alignment = (sim_family or real_family or {}).get("alignment", "direct_path_peak")
    lines += [
        f"  alignment = {alignment}, cropped to the original length",
        "",
        "GENERATION",
        "  synthetic manipulation applied to FULL only = YES",
        "  VAD rerun = NO",
        f"  chunk streams generated from frozen timings = "
        f"YES ({', '.join(s for s, spec in cfg['streams'].items() if spec.get('enabled'))})",
        "",
        "DATASETS",
        f"  conditions = {len(cfg['conditions'])}",
        f"  streams = {len(cfg['streams'])}",
        f"  total datasets = {len(cfg['conditions']) * len(cfg['streams'])}",
        f"  materialised = {cfg['validation']['expected_materialised_datasets']}",
        f"  synthetic FULL recordings = {int((audio['condition'] != 'ORIGINAL').sum())}",
        f"  synthetic PAT chunks = "
        f"{int(((segments['condition'] != 'ORIGINAL') & (segments['stream'] == 'PAT')).sum())}",
        f"  synthetic SIL chunks = "
        f"{int(((segments['condition'] != 'ORIGINAL') & (segments['stream'] == 'SIL')).sum())}",
        "",
        "QC / MANIPULATION CHECK",
    ]
    for row in summary.to_dict("records"):
        lines.append(f"  {row['condition']:<20} WADA-SNR {row['wada_snr_db_mean']:7.2f} "
                     f"+/- {row['wada_snr_db_std']:5.2f}    "
                     f"SRMR {row['srmr_mean']:6.2f} +/- {row['srmr_std']:5.2f}")
    lines += ["", "CROSS-EFFECTS  (paired, synthetic - original)"]
    for row in cross.to_dict("records"):
        intended = INTENDED_METRIC_BY_DISTORTION.get(row["distortion"], "?")
        lines.append(f"  {row['intervention']:<20} "
                     f"dWADA-SNR {row['delta_wada_snr_db_mean']:+7.2f}    "
                     f"dSRMR {row['delta_srmr_mean']:+6.2f}    "
                     f"(intended: {intended})")
    lines += ["", "WADA-SNR / SRMR correlations"]
    for row in summary.to_dict("records"):
        lines.append(f"  {row['condition']:<20} Pearson {row['pearson_wada_srmr']:+.3f}   "
                     f"Spearman {row['spearman_wada_srmr']:+.3f}   (n = {row['n']})")

    lines += ["", "OUTPUT",
              f"  {outputs['audio_manifest_csv']}",
              f"  {outputs['segment_manifest_csv']}",
              f"  {outputs['qc_csv']}",
              f"  {outputs['qc_summary_csv']}",
              f"  {outputs['cross_effect_csv']}",
              f"  {outputs['manipulation_check_txt']}",
              "", "VALIDATION", ""] + gate.lines

    status = "FAIL" if gate.failures else "PASS"
    lines += ["", "STATUS", f"  {status}"]
    if gate.failures:
        lines += ["", "FAILURES"] + [f"  - {f}" for f in gate.failures]
    lines.append("=" * 78)
    return "\n".join(lines), status


def validate(cfg):
    outputs = cfg["outputs"]
    audio = pd.read_csv(resolve(outputs["audio_manifest_csv"]))
    segments = pd.read_csv(resolve(outputs["segment_manifest_csv"]))
    qc = pd.read_csv(resolve(outputs["qc_csv"]))
    summary = pd.read_csv(resolve(outputs["qc_summary_csv"]))
    cross = pd.read_csv(resolve(outputs["cross_effect_csv"]))

    gate = Gate()
    check_full_recordings(cfg, gate, audio, qc)
    check_pat(cfg, gate, segments)
    check_no_vad(gate)
    check_datasets(cfg, gate, audio, segments)
    check_noise_reproducible(cfg, gate, audio)
    check_real_noise_global_identity(cfg, gate, audio)
    rir_meta = check_t60(cfg, gate)
    check_real_rir_global_uniqueness(cfg, gate, rir_meta)

    report, status = final_report(cfg, gate, audio, segments, summary, cross, rir_meta)
    out = resolve(outputs["validation_report_txt"])
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report + "\n")
    print(report)

    with open(resolve(outputs["run_metadata_json"]), "w") as f:
        json.dump({
            "step": "6",
            "validated_at": datetime.now().isoformat(timespec="seconds"),
            "status": status,
            "n_failures": len(gate.failures),
            "failures": gate.failures,
            "n_audio_rows": int(len(audio)),
            "n_segment_rows": int(len(segments)),
            "n_participants": int(audio["participant_id"].nunique()),
            "conditions": list(cfg["conditions"]),
            "vad_rerun": False,
            "rir": rir_meta,
        }, f, indent=2, default=str)

    if status == "FAIL":
        sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step6_synthetic.yaml")
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    cfg["_config_path"] = args.config
    validate(cfg)


if __name__ == "__main__":
    main()
