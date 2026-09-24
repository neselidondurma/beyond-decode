#!/usr/bin/env python3
import hashlib
import json

import numpy as np
import torch
import torchaudio.functional as AF
from scipy.signal import fftconvolve

import pyroomacoustics as pra


FLOAT = np.float64


def sec_to_sample(sec, sample_rate):
    return int(round(float(sec) * float(sample_rate)))


def participant_seed(participant_id, base_seed, salt=None):
    key = str(participant_id) if salt is None else f"{participant_id}|{salt}"
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    entropy = int.from_bytes(digest, "big")
    seq = np.random.SeedSequence([int(base_seed), entropy])
    seed_int = int(seq.generate_state(1, dtype=np.uint64)[0])
    return seq, seed_int


def make_noise(n_samples, seed_sequence, noise_type):
    rng = np.random.default_rng(seed_sequence)
    if noise_type == "gaussian_white":
        return rng.standard_normal(int(n_samples)).astype(FLOAT)
    raise ValueError(
        f"unsupported noise_type {noise_type!r}; "
        "an external noise corpus is a separate distortion family, not a value here"
    )


def merge_intervals(intervals):
    ordered = sorted((int(s), int(e)) for s, e in intervals if int(e) > int(s))
    merged = []
    for start, end in ordered:
        if merged and start <= merged[-1][1]:
            merged[-1] = (merged[-1][0], max(merged[-1][1], end))
        else:
            merged.append((start, end))
    return merged


def active_speech_intervals(intervals_sec, n_samples, sample_rate):
    raw = []
    for start_sec, end_sec in intervals_sec:
        start = max(0, sec_to_sample(start_sec, sample_rate))
        end = min(int(n_samples), sec_to_sample(end_sec, sample_rate))
        if end > start:
            raw.append((start, end))
    return merge_intervals(raw)


def gather_region(x, intervals):
    if not intervals:
        return np.zeros(0, dtype=FLOAT)
    return np.concatenate([np.asarray(x, dtype=FLOAT)[s:e] for s, e in intervals])


def region_duration_sec(intervals, sample_rate):
    return float(sum(e - s for s, e in intervals)) / float(sample_rate)


def snr_alpha(x_active, noise_active, target_snr_db):
    x_t = torch.from_numpy(np.ascontiguousarray(x_active, dtype=FLOAT))
    n_t = torch.from_numpy(np.ascontiguousarray(noise_active, dtype=FLOAT))
    noise_norm = torch.linalg.norm(n_t)
    if float(noise_norm) == 0.0:
        raise ValueError("noise is all-zero over the active-speech region")
    snr_t = torch.tensor(float(target_snr_db), dtype=torch.float64)
    scaled = AF.add_noise(x_t, n_t, snr_t) - x_t
    return float(torch.linalg.norm(scaled) / noise_norm)


def apply_additive_noise(x, noise, alpha):
    x = np.asarray(x, dtype=FLOAT)
    noise = np.asarray(noise, dtype=FLOAT)
    if noise.shape != x.shape:
        raise ValueError(f"noise length {noise.shape} != signal length {x.shape}")
    return x + float(alpha) * noise


def musan_screening_stats(x, sample_rate, window_sec):
    x = np.asarray(x, dtype=FLOAT)
    n = x.size
    peak_abs = float(np.max(np.abs(x))) if n else 0.0
    clip_fraction = float(np.mean(np.abs(x) >= 0.999)) if n else 1.0
    overall_rms = float(np.sqrt(np.mean(x ** 2))) if n else 0.0
    rms_dbfs = 20.0 * np.log10(overall_rms) if overall_rms > 0.0 else float("-inf")

    window_n = max(1, int(round(float(window_sec) * float(sample_rate))))
    n_windows = n // window_n
    if n_windows == 0:
        return {"rms_dbfs": rms_dbfs, "peak_abs": peak_abs,
                "clip_fraction": clip_fraction,
                "p05_1s_rms_db": float("nan"), "p50_1s_rms_db": float("nan"),
                "p95_1s_rms_db": float("nan"), "rms_db_spread": float("nan")}

    windows = x[:n_windows * window_n].reshape(n_windows, window_n)
    window_rms = np.sqrt(np.mean(windows ** 2, axis=1))
    window_rms_db = 20.0 * np.log10(np.maximum(window_rms, 1e-12))
    p05, p50, p95 = np.percentile(window_rms_db, [5, 50, 95])
    return {
        "rms_dbfs": rms_dbfs,
        "peak_abs": peak_abs,
        "clip_fraction": clip_fraction,
        "p05_1s_rms_db": float(p05),
        "p50_1s_rms_db": float(p50),
        "p95_1s_rms_db": float(p95),
        "rms_db_spread": float(p95 - p05),
    }


def _render_rir(requested_t60_sec, dimensions, source_position, microphone_position,
                sample_rate):
    absorption, max_order = pra.inverse_sabine(float(requested_t60_sec), list(dimensions))
    room = pra.ShoeBox(
        list(dimensions),
        fs=int(sample_rate),
        materials=pra.Material(absorption),
        max_order=int(max_order),
    )
    room.add_source(list(source_position))
    room.add_microphone(np.array(microphone_position, dtype=FLOAT).reshape(3, 1))
    room.compute_rir()
    return np.asarray(room.rir[0][0], dtype=FLOAT), float(absorption), int(max_order)


def measure_t60(rir, sample_rate, decay_db):
    try:
        return float(pra.experimental.measure_rt60(
            np.asarray(rir, dtype=FLOAT), fs=int(sample_rate), decay_db=int(decay_db)))
    except Exception:
        return float("nan")


def direct_path_index(rir):
    return int(np.argmax(np.abs(np.asarray(rir, dtype=FLOAT))))


def build_rir(target_t60_sec, dimensions, source_position, microphone_position,
              sample_rate, calibrate, bounds_sec, tolerance_sec, max_iterations,
              decay_db, secondary_decay_db):
    target = float(target_t60_sec)
    history = []

    def render_and_measure(requested):
        rir, absorption, max_order = _render_rir(
            requested, dimensions, source_position, microphone_position, sample_rate)
        return rir, absorption, max_order, measure_t60(rir, sample_rate, decay_db)

    if not calibrate:
        requested = target
        rir, absorption, max_order, measured = render_and_measure(requested)
        n_iterations = 1
        history.append((requested, measured))
    else:
        lo, hi = float(bounds_sec[0]), float(bounds_sec[1])
        requested = None
        for n_iterations in range(1, int(max_iterations) + 1):
            requested = (lo + hi) / 2.0
            rir, absorption, max_order, measured = render_and_measure(requested)
            history.append((requested, measured))
            if not np.isfinite(measured):
                raise RuntimeError(
                    f"T60 measurement failed at requested={requested:.6f}; "
                    "cannot calibrate against a non-finite decay")
            if abs(measured - target) <= float(tolerance_sec):
                break
            if measured < target:
                lo = requested
            else:
                hi = requested

    direct_index = direct_path_index(rir)

    secondary = {}
    for db in (secondary_decay_db or []):
        secondary[f"measured_t60_sec_decay{int(db)}"] = measure_t60(rir, sample_rate, db)

    return {
        "rir": rir,
        "target_t60_sec": target,
        "requested_t60_sec": float(requested),
        "measured_t60_sec": float(measured),
        "absorption": float(absorption),
        "max_order": int(max_order),
        "direct_path_samples": direct_index,
        "n_taps": int(rir.size),
        "decay_db": int(decay_db),
        "calibrated": bool(calibrate),
        "calibration_iterations": int(n_iterations),
        "calibration_history": [(float(a), float(b)) for a, b in history],
        "secondary_t60": secondary,
    }


def apply_reverb(x, rir, direct_path_samples):
    x = np.asarray(x, dtype=FLOAT)
    rir = np.asarray(rir, dtype=FLOAT)
    n = x.size
    start = int(direct_path_samples)
    wet = fftconvolve(x, rir)
    if wet.size < start + n:
        raise ValueError(
            f"convolution output {wet.size} shorter than the aligned crop "
            f"[{start}, {start + n}); RIR has {rir.size} taps")
    return wet[start:start + n]


def select_nearest_t60_rir(candidates, target_t60_sec):
    valid = [c for c in candidates if np.isfinite(c.get("measured_t60_sec", float("nan")))]
    if not valid:
        raise ValueError("no candidate RIR has a finite measured T60")
    return min(valid, key=lambda c: abs(float(c["measured_t60_sec"]) - float(target_t60_sec)))


def clip_guard(y, peak_limit, enabled=True):
    y = np.asarray(y, dtype=FLOAT)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    if not enabled or peak <= float(peak_limit) or peak == 0.0:
        return y, peak, 1.0
    scale = float(peak_limit) / peak
    return y * scale, peak, scale


def assert_finite(y, what):
    if not np.all(np.isfinite(y)):
        raise ValueError(f"{what}: waveform contains non-finite samples")


def stable_digest(payload):
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"),
                           default=_json_default)
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def _json_default(value):
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return float(value)
    if isinstance(value, np.ndarray):
        return value.tolist()
    return str(value)


def file_sha256(path, block_size=1 << 20):
    digest = hashlib.sha256()
    with open(path, "rb") as handle:
        for block in iter(lambda: handle.read(block_size), b""):
            digest.update(block)
    return digest.hexdigest()


def interval_signature(intervals):
    return stable_digest([[int(s), int(e)] for s, e in intervals])


def boundary_signature(chunk_specs):
    return stable_digest([[str(c["segment_id"]), int(c["start_sample"]),
                           int(c["end_sample"])] for c in chunk_specs])


def generation_fingerprint(components, order):
    missing = [name for name in order if name not in components]
    if missing:
        raise KeyError(f"fingerprint components missing: {missing}")
    return stable_digest([[name, components[name]] for name in order])
