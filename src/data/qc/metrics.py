#!/usr/bin/env python3
import warnings

import numpy as np
import librosa
import webrtcvad
import yaml
from clipdetect import detect_clipping

warnings.filterwarnings("ignore")

BIT_DEPTH_MAP = {
    "PCM_S8": 8, "PCM_U8": 8,
    "PCM_16": 16, "PCM_24": 24, "PCM_32": 32,
    "FLOAT": 32, "DOUBLE": 64,
}

DEFAULT_BASIC_CHECKS = {
    "allowed_sample_rates_hz": None,
    "allowed_channels": [1, 2],
    "min_duration_sec": 0.5,
    "amplitude_min": -1.0,
    "amplitude_max": 1.0,
    "amplitude_tolerance": 1e-6,
}

DEFAULT_REVERB_PROXY = {
    "pre_frames": 2,
    "tail_frames": 2,
    "gap_frames": 1,
    "floor_frames": 3,
}

DEFAULT_SRMR = {
    "resample_rate_hz": 16000,
    "fast": True,
    "norm": False,
}

_WADA_DB_VALS = np.arange(-20, 101)
_WADA_G_VALS = np.array([
    0.40974774, 0.40986926, 0.40998566, 0.40969089, 0.40986186, 0.40999006,
    0.41027138, 0.41052627, 0.41101024, 0.41143264, 0.41231718, 0.41337272,
    0.41526426, 0.4178192, 0.42077252, 0.42452799, 0.42918886, 0.43510373,
    0.44234195, 0.45161485, 0.46221153, 0.47491647, 0.48883809, 0.50509236,
    0.52353709, 0.54372088, 0.56532427, 0.58847532, 0.61346212, 0.63954496,
    0.66750818, 0.69583724, 0.72454762, 0.75414799, 0.78323148, 0.81240985,
    0.84219775, 0.87166406, 0.90030504, 0.92880418, 0.95655449, 0.9835349,
    1.01047155, 1.0362095, 1.06136425, 1.08579312, 1.1094819, 1.13277995,
    1.15472826, 1.17627308, 1.19703503, 1.21671694, 1.23535898, 1.25364313,
    1.27103891, 1.28718029, 1.30302865, 1.31839527, 1.33294817, 1.34700935,
    1.3605727, 1.37345513, 1.38577122, 1.39733504, 1.40856397, 1.41959619,
    1.42983624, 1.43958467, 1.44902176, 1.45804831, 1.46669568, 1.47486938,
    1.48269965, 1.49034339, 1.49748214, 1.50435106, 1.51076426, 1.51698915,
    1.5229097, 1.528578, 1.53389835, 1.5391211, 1.5439065, 1.54858517,
    1.55310776, 1.55744391, 1.56164927, 1.56566348, 1.56938671, 1.57307767,
    1.57654764, 1.57980083, 1.58304129, 1.58602496, 1.58880681, 1.59162477,
    1.5941969, 1.59693155, 1.599446, 1.60185011, 1.60408668, 1.60627134,
    1.60826199, 1.61004547, 1.61192472, 1.61369656, 1.61534074, 1.61688905,
    1.61838916, 1.61985374, 1.62135878, 1.62268119, 1.62390423, 1.62513143,
    1.62632463, 1.6274027, 1.62842767, 1.62945532, 1.6303307, 1.63128026,
    1.63204102,
])


def load_qc_config(config_path):
    with open(config_path) as f:
        cfg = yaml.safe_load(f)
    validate_qc_config(cfg)
    return cfg


def validate_qc_config(cfg):
    vad = cfg["vad"]
    if vad["sample_rate_hz"] not in (8000, 16000, 32000, 48000):
        raise ValueError("vad.sample_rate_hz must be one of 8000, 16000, 32000, 48000")
    if vad["frame_ms"] not in (10, 20, 30):
        raise ValueError("vad.frame_ms must be one of 10, 20, 30")
    if vad["aggressiveness"] not in (0, 1, 2, 3):
        raise ValueError("vad.aggressiveness must be an integer from 0 to 3")

    clipping = cfg["clipping"]
    if not 0 < clipping["clipdetect_min_threshold"] <= clipping["clipdetect_max_threshold"] <= 1:
        raise ValueError("clipdetect thresholds must satisfy 0 < min <= max <= 1")

    spectrum = cfg["spectrum"]
    if not 0 < spectrum["rolloff_frac"] <= 1:
        raise ValueError("spectrum.rolloff_frac must be in (0, 1]")
    if spectrum["hf_cutoff_hz"] < 0:
        raise ValueError("spectrum.hf_cutoff_hz must be non-negative")


def basic_check_config(cfg):
    return {**DEFAULT_BASIC_CHECKS, **cfg.get("basic_checks", {})}


def reverb_proxy_config(cfg):
    return {**DEFAULT_REVERB_PROXY, **cfg.get("reverb_proxy", {})}


def srmr_config(cfg):
    return {**DEFAULT_SRMR, **cfg.get("srmr", {})}


def wada_snr(x):
    eps = 1e-10
    x = np.asarray(x, dtype=np.float64)
    peak = np.abs(x).max()
    if peak == 0:
        return np.nan
    x = x / peak
    abs_x = np.abs(x)
    abs_x[abs_x < eps] = eps

    v1 = max(eps, abs_x.mean())
    v2 = np.log(abs_x).mean()
    v3 = np.log(v1) - v2

    below = np.where(_WADA_G_VALS < v3)[0]
    if below.size == 0:
        wav_snr = _WADA_DB_VALS[0]
    else:
        idx = below.max()
        if idx == len(_WADA_DB_VALS) - 1:
            wav_snr = _WADA_DB_VALS[-1]
        else:
            wav_snr = _WADA_DB_VALS[idx] + (v3 - _WADA_G_VALS[idx]) / (
                _WADA_G_VALS[idx + 1] - _WADA_G_VALS[idx]
            ) * (_WADA_DB_VALS[idx + 1] - _WADA_DB_VALS[idx])

    return float(wav_snr)


def set_basic_check_flags(row, info, cfg, audio=None):
    checks = basic_check_config(cfg)
    allowed_rates = checks["allowed_sample_rates_hz"]
    row["n_frames"] = info.frames
    row["is_empty"] = bool(info.frames == 0)
    row["unexpected_sample_rate"] = bool(
        allowed_rates is not None and info.samplerate not in allowed_rates
    )
    row["unexpected_channels"] = bool(info.channels not in checks["allowed_channels"])
    row["unusually_short"] = bool(
        info.frames > 0 and info.duration < checks["min_duration_sec"]
    )

    issues = []
    if row["is_empty"]:
        issues.append("empty")
    if row["unusually_short"]:
        issues.append("unusually_short")
    if row["unexpected_sample_rate"]:
        issues.append("unexpected_sample_rate")
    if row["unexpected_channels"]:
        issues.append("unexpected_channels")

    if audio is None:
        row["amplitude_min"] = row["amplitude_max"] = row["amplitude_peak_abs"] = np.nan
        row["non_finite_samples"] = False
        row["amplitude_out_of_range"] = False
        return issues

    row["non_finite_samples"] = bool(not np.isfinite(audio).all())
    if row["non_finite_samples"]:
        row["amplitude_min"] = row["amplitude_max"] = row["amplitude_peak_abs"] = np.nan
        row["amplitude_out_of_range"] = True
        issues.extend(["non_finite_samples", "amplitude_out_of_range"])
        return issues

    row["amplitude_min"] = float(audio.min())
    row["amplitude_max"] = float(audio.max())
    row["amplitude_peak_abs"] = float(np.abs(audio).max())
    tolerance = checks["amplitude_tolerance"]
    row["amplitude_out_of_range"] = bool(
        row["amplitude_min"] < checks["amplitude_min"] - tolerance
        or row["amplitude_max"] > checks["amplitude_max"] + tolerance
    )
    if row["amplitude_out_of_range"]:
        issues.append("amplitude_out_of_range")
    return issues


def vad_speech_mask(x, sr, vad_sr, frame_ms, aggressiveness):
    x16 = librosa.resample(x, orig_sr=sr, target_sr=vad_sr) if sr != vad_sr else x
    x16 = np.clip(x16, -1.0, 1.0)
    pcm16 = (x16 * 32767).astype(np.int16)

    vad = webrtcvad.Vad(aggressiveness)
    frame_len = int(vad_sr * frame_ms / 1000)
    n_frames = len(pcm16) // frame_len

    flags = np.zeros(n_frames, dtype=bool)
    for i in range(n_frames):
        frame = pcm16[i * frame_len:(i + 1) * frame_len].tobytes()
        flags[i] = vad.is_speech(frame, vad_sr)

    mask = np.zeros(len(x), dtype=bool)
    if n_frames:
        source_frame = (np.arange(len(x)) * vad_sr) // (sr * frame_len)
        valid = source_frame < n_frames
        mask[valid] = flags[source_frame[valid]]
    return mask, flags


def frame_rms_db_at_vad_rate(x, sr, vad_sr, frame_ms):
    x_vad = librosa.resample(x, orig_sr=sr, target_sr=vad_sr) if sr != vad_sr else x
    x_vad = np.clip(x_vad, -1.0, 1.0)
    frame_len = int(vad_sr * frame_ms / 1000)
    n_frames = len(x_vad) // frame_len
    if not n_frames:
        return np.empty(0)
    frames = x_vad[:n_frames * frame_len].reshape(n_frames, frame_len)
    rms = np.sqrt(np.mean(frames ** 2, axis=1))
    return np.where(rms > 0, 20 * np.log10(np.maximum(rms, 1e-120)), -120.0)


def reverb_tail_ratio(flags, frame_db, pre_frames=2, tail_frames=2,
                      gap_frames=1, floor_frames=3):
    n = min(len(flags), len(frame_db))
    ratios = []
    for i in range(n - 1):
        if flags[i] and not flags[i + 1]:
            offset = i + 1
            pre = frame_db[max(0, offset - pre_frames):offset]
            tail = frame_db[offset:offset + tail_frames]
            floor_start = offset + tail_frames + gap_frames
            floor_end = floor_start + floor_frames
            still_quiet = floor_end <= n and not flags[offset:floor_end].any()
            if still_quiet and len(pre) and len(tail) == tail_frames:
                pre_db = np.mean(pre)
                tail_db = np.mean(tail)
                floor_db = np.mean(frame_db[floor_start:floor_end])
                denominator = pre_db - floor_db
                if denominator > 1e-6:
                    ratios.append(np.clip((tail_db - floor_db) / denominator, 0.0, 1.0))
    return float(np.median(ratios)) if ratios else np.nan


def count_segments(flags):
    if len(flags) == 0:
        return 0
    padded = np.concatenate([[False], flags, [False]])
    starts = np.where(~padded[:-1] & padded[1:])[0]
    return len(starts)


def energy_silence_mask(x, sr, frame_ms, threshold_db):
    frame_len = max(1, int(round(sr * frame_ms / 1000)))
    n_frames = int(np.ceil(len(x) / frame_len))
    if not n_frames:
        return np.zeros(0, dtype=bool)
    starts = np.arange(n_frames) * frame_len
    lengths = np.minimum(frame_len, len(x) - starts)
    energy = np.add.reduceat(x ** 2, starts)
    rms = np.sqrt(energy / lengths)
    quiet = np.where(rms > 0, 20 * np.log10(np.maximum(rms, 1e-120)), -np.inf) < threshold_db
    mask = np.repeat(quiet, lengths)
    return mask


def vad_active_at_times(times_sec, flags, frame_ms):
    frame_index = np.floor(times_sec / (frame_ms / 1000.0)).astype(int)
    active = np.zeros(len(frame_index), dtype=bool)
    valid = frame_index < len(flags)
    active[valid] = flags[frame_index[valid]]
    return active


def speech_spectrum_metrics(x, sr, flags, vad_frame_ms, spectrum_cfg):
    n_fft = min(2048, len(x))
    if n_fft < 256:
        return (np.nan,) * 3
    hop_length = min(512, max(1, n_fft // 4))
    magnitude = np.abs(librosa.stft(x, n_fft=n_fft, hop_length=hop_length, center=False))
    if magnitude.shape[1] == 0:
        return (np.nan,) * 3
    times = librosa.frames_to_time(np.arange(magnitude.shape[1]), sr=sr,
                                   hop_length=hop_length, n_fft=n_fft)
    active = vad_active_at_times(times, flags, vad_frame_ms)
    if not active.any():
        return (np.nan,) * 3
    selected = magnitude[:, active]
    centroid = np.nanmean(librosa.feature.spectral_centroid(S=selected, sr=sr))
    rolloff = np.nanmean(librosa.feature.spectral_rolloff(
        S=selected, sr=sr, roll_percent=spectrum_cfg["rolloff_frac"],
    ))
    power = selected ** 2
    total_power = power.sum()
    freqs = librosa.fft_frequencies(sr=sr, n_fft=n_fft)
    hf_ratio = power[freqs >= spectrum_cfg["hf_cutoff_hz"]].sum() / total_power if total_power > 0 else np.nan
    return float(centroid), float(rolloff), float(hf_ratio)


def clipdetect_metrics(audio, max_threshold, min_threshold):
    if audio.ndim != 2:
        raise ValueError("Expected audio shaped (samples, channels).")

    n_samples, n_channels = audio.shape
    channel_signals = [audio[:, channel] for channel in range(n_channels)]

    channel_counts = []
    channel_sections = []
    for channel in channel_signals:
        sections, count = detect_clipping(
            channel,
            max_threshold=max_threshold,
            min_threshold=min_threshold,
        )
        channel_counts.append(count)
        channel_sections.append(sections)

    max_count = max(channel_counts, default=0)
    return {
        "clipdetect_channels": n_channels,
        "clipdetect_channels_flagged": int(sum(count > 0 for count in channel_counts)),
        "clipdetect_clipped_samples_max_channel": max_count,
        "clipdetect_clipped_frac_max_channel": max_count / n_samples if n_samples else 0.0,
        "clipdetect_sections_max_channel": max(
            (len(sections) for sections in channel_sections), default=0
        ),
    }
