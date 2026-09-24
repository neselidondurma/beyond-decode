#!/usr/bin/env python3
import argparse
import sys
import warnings
from datetime import date
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import librosa
import pyloudnorm as pyln
from srmrpy import srmr as srmr_metric

warnings.filterwarnings("ignore")

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))
from src.data.qc.metrics import (  # noqa: E402
    BIT_DEPTH_MAP,
    basic_check_config,
    clipdetect_metrics,
    count_segments,
    energy_silence_mask,
    frame_rms_db_at_vad_rate,
    load_qc_config,
    reverb_proxy_config,
    reverb_tail_ratio,
    set_basic_check_flags,
    speech_spectrum_metrics,
    srmr_config,
    vad_speech_mask,
    wada_snr,
)


def process_file(manifest_row, cfg, audio_source="preprocessed"):
    row = dict(manifest_row)
    path = Path(row["path"])
    row["audio_source"] = audio_source
    row["qc_run_date"] = date.today().isoformat()
    row.update({
        "is_corrupt": False,
        "is_empty": np.nan,
        "unusually_short": np.nan,
        "unexpected_sample_rate": np.nan,
        "unexpected_channels": np.nan,
        "non_finite_samples": np.nan,
        "amplitude_out_of_range": np.nan,
        "basic_qc_pass": False,
        "qc_issues": "",
    })
    decoded_audio = False

    try:
        info = sf.info(path)
        row["duration_sec"] = info.duration
        row["sample_rate_hz"] = info.samplerate
        row["channels"] = info.channels
        row["subtype"] = info.subtype
        row["bit_depth"] = BIT_DEPTH_MAP.get(info.subtype, np.nan)
        row["format"] = info.format
        issues = set_basic_check_flags(row, info, cfg)

        if row["is_empty"]:
            row["qc_issues"] = ";".join(issues)
            row["basic_qc_pass"] = False
            row["error"] = ""
            return row

        x_raw, sr_raw = sf.read(path, dtype="float64", always_2d=True)
        issues = set_basic_check_flags(row, info, cfg, audio=x_raw)
        decoded_audio = True
        if row["non_finite_samples"]:
            raise ValueError("Audio contains non-finite samples")

        if audio_source == "preprocessed":
            x_src, sr = sf.read(Path(row["preprocessed_path"]), dtype="float64", always_2d=True)
        else:
            x_src, sr = x_raw, sr_raw
        x = x_src.mean(axis=1)

        rms = np.sqrt(np.mean(x ** 2))
        peak = np.max(np.abs(x))
        row["rms_db"] = 20 * np.log10(rms) if rms > 0 else np.nan
        row["peak_db"] = 20 * np.log10(peak) if peak > 0 else np.nan
        row["crest_factor_db"] = row["peak_db"] - row["rms_db"]
        row["dc_offset"] = float(np.mean(x))

        try:
            meter = pyln.Meter(sr)
            row["lufs"] = meter.integrated_loudness(x)
        except Exception:
            row["lufs"] = np.nan

        clip_cfg = cfg["clipping"]
        row.update(
            clipdetect_metrics(
                x_src,
                max_threshold=clip_cfg["clipdetect_max_threshold"],
                min_threshold=clip_cfg["clipdetect_min_threshold"],
            )
        )

        vad_cfg = cfg["vad"]
        mask, flags = vad_speech_mask(
            x, sr, vad_cfg["sample_rate_hz"], vad_cfg["frame_ms"], vad_cfg["aggressiveness"],
        )
        speech_ratio = float(mask.mean())
        row["speech_ratio"] = speech_ratio
        row["pause_ratio"] = 1.0 - speech_ratio
        row["pause_sec"] = row["pause_ratio"] * info.duration
        n_seg = count_segments(flags)
        row["n_speech_segments"] = n_seg
        row["segments_per_min"] = n_seg / (info.duration / 60.0) if info.duration > 0 else np.nan

        reverb_cfg = reverb_proxy_config(cfg)
        frame_db = frame_rms_db_at_vad_rate(
            x, sr, vad_cfg["sample_rate_hz"], vad_cfg["frame_ms"],
        )
        row["reverb_proxy"] = reverb_tail_ratio(flags, frame_db, **reverb_cfg)

        silence_cfg = cfg["silence"]
        silence_mask = energy_silence_mask(x, sr, silence_cfg["frame_ms"], silence_cfg["rms_threshold_db"])
        row["low_energy_frac"] = float(silence_mask.mean())
        row["low_energy_sec"] = float(silence_mask.sum()) / sr

        speech = x[mask]
        noise = x[~mask]
        speech_level_db = 20 * np.log10(np.sqrt(np.mean(speech ** 2))) if speech.size and np.any(speech) else np.nan
        noise_floor_db = 20 * np.log10(np.sqrt(np.mean(noise ** 2))) if noise.size and np.any(noise) else np.nan
        row["speech_level_db"] = speech_level_db
        row["noise_floor_db"] = noise_floor_db
        row["snr_db_vad"] = speech_level_db - noise_floor_db if np.isfinite(speech_level_db) and np.isfinite(noise_floor_db) else np.nan
        row["vad_speech_vs_nonspeech_level_db"] = row["snr_db_vad"]

        try:
            row["wada_snr_db"] = wada_snr(x)
        except Exception:
            row["wada_snr_db"] = np.nan

        srmr_cfg = srmr_config(cfg)
        try:
            target_sr = srmr_cfg["resample_rate_hz"]
            x_srmr = librosa.resample(x, orig_sr=sr, target_sr=target_sr) if sr != target_sr else x
            srmr_val, _ = srmr_metric(x_srmr, target_sr, fast=srmr_cfg["fast"], norm=srmr_cfg["norm"])
            row["srmr"] = float(srmr_val)
        except Exception:
            row["srmr"] = np.nan

        spectrum_cfg = cfg["spectrum"]
        centroid, rolloff, hf_ratio = speech_spectrum_metrics(
            x, sr, flags, vad_cfg["frame_ms"], spectrum_cfg,
        )
        row["spectral_centroid_hz"] = centroid
        row["spectral_rolloff_hz"] = rolloff
        row["spectral_rolloff_percent"] = 100 * spectrum_cfg["rolloff_frac"]
        row["hf_energy_ratio"] = hf_ratio
        row["hf_cutoff_hz"] = spectrum_cfg["hf_cutoff_hz"]
        row["spectral_rolloff85_hz"] = rolloff
        row["hf_energy_ratio_4khz"] = hf_ratio

        pitch_cfg = cfg.get("pitch")
        if pitch_cfg and x.size >= 2048:
            try:
                f0, voiced_flag, _ = librosa.pyin(
                    x, fmin=pitch_cfg["f0_min_hz"], fmax=pitch_cfg["f0_max_hz"], sr=sr,
                    frame_length=2048, hop_length=512,
                )
                f0_times = librosa.frames_to_time(np.arange(len(f0)), sr=sr, hop_length=512)
                vad_active = vad_active_at_times(f0_times, flags, vad_cfg["frame_ms"])
                voiced_flag = voiced_flag & vad_active
                voiced_f0 = f0[voiced_flag]
                row["f0_mean_hz"] = float(np.nanmean(voiced_f0)) if voiced_f0.size else np.nan
                row["f0_median_hz"] = float(np.nanmedian(voiced_f0)) if voiced_f0.size else np.nan
                row["f0_std_hz"] = float(np.nanstd(voiced_f0)) if voiced_f0.size else np.nan
                row["voiced_frac"] = float(np.mean(voiced_flag))
            except Exception:
                row["f0_mean_hz"] = row["f0_median_hz"] = row["f0_std_hz"] = row["voiced_frac"] = np.nan
        else:
            row["f0_mean_hz"] = row["f0_median_hz"] = row["f0_std_hz"] = row["voiced_frac"] = np.nan

        row["qc_issues"] = ";".join(issues)
        row["basic_qc_pass"] = not issues
        row["error"] = ""

    except Exception as e:
        row["is_corrupt"] = not decoded_audio
        issues = row.get("qc_issues", "").split(";") if row.get("qc_issues") else []
        issue = "processing_error" if decoded_audio else "corrupt_or_unreadable"
        if issue not in issues:
            issues.append(issue)
        row["qc_issues"] = ";".join(issues)
        row["basic_qc_pass"] = False
        row["error"] = f"{type(e).__name__}: {e}"

    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", required=True,
                         help="Manifest csv: the raw cohort manifest for "
                              "--audio-source raw, or src/data/preprocessing/preprocessing.py's output "
                              "(path,dataset,group,filename,...,preprocessed_path,preprocess_error) for "
                              "--audio-source preprocessed")
    parser.add_argument("--out-csv", required=True, help="Output CSV path")
    parser.add_argument("--config", default=None, help="Path to audio_qc.yaml (default: <repo>/config/audio_qc.yaml)")
    parser.add_argument("--audio-source", choices=["raw", "preprocessed"], default="preprocessed",
                         help="Which audio every non-integrity metric (SRMR, WADA-SNR, clipping, "
                              "loudness, spectrum, pitch, VAD) is measured on (default: preprocessed)")
    args = parser.parse_args()

    repo_root = Path(__file__).resolve().parent.parent
    out_csv = Path(args.out_csv)
    config_path = Path(args.config) if args.config else repo_root / "config" / "audio_qc.yaml"
    out_csv.parent.mkdir(parents=True, exist_ok=True)

    cfg = load_qc_config(config_path)

    manifest = pd.read_csv(args.manifest)
    if manifest.empty:
        print(f"Manifest {args.manifest} has no rows", file=sys.stderr)
        sys.exit(1)

    if "preprocess_error" in manifest.columns:
        manifest["preprocess_error"] = manifest["preprocess_error"].fillna("")
        n_total = len(manifest)
        manifest = manifest[manifest["preprocess_error"] == ""].reset_index(drop=True)
        n_dropped = n_total - len(manifest)
        if n_dropped:
            print(f"Skipping {n_dropped}/{n_total} file(s) with preprocessing errors", file=sys.stderr)
    elif args.audio_source == "preprocessed":
        raise SystemExit(f"--audio-source preprocessed requires a preprocessed manifest "
                          f"(with a preprocessed_path/preprocess_error column) -- got {args.manifest}. "
                          f"Run src/data/preprocessing/preprocessing.py first.")
    if manifest.empty:
        print(f"No usable rows in manifest {args.manifest} after filtering preprocessing errors", file=sys.stderr)
        sys.exit(1)

    records = manifest.to_dict("records")
    rows = []
    for i, rec in enumerate(records, 1):
        print(f"[{i}/{len(records)}] {rec['group']}/{rec['filename']}", file=sys.stderr)
        rows.append(process_file(rec, cfg, args.audio_source))

    df = pd.DataFrame(rows)
    df.to_csv(out_csv, index=False)

    n_err = (df["error"] != "").sum()
    print(f"\nWrote {len(df)} rows to {out_csv} ({n_err} with errors)", file=sys.stderr)


if __name__ == "__main__":
    main()
