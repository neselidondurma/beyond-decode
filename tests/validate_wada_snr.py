#!/usr/bin/env python3
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from data.qc.audio_qc import wada_snr, vad_speech_mask  # noqa: E402

RNG = np.random.default_rng(0)

VAD_SR = 16000
VAD_FRAME_MS = 30
VAD_AGGRESSIVENESS = 2

TARGET_SNRS_DB = [-5, 0, 5, 10, 15, 20, 30, 40]

MANIFEST_PATH = REPO_ROOT / "results" / "adresso" / "manifest.csv"


def pick_source_file():
    manifest = pd.read_csv(MANIFEST_PATH)
    for _, row in manifest.iterrows():
        path = Path(row["path"])
        if not path.exists():
            continue
        info = sf.info(path)
        if info.duration >= 5.0:
            return path
    raise RuntimeError(f"No usable source file found in {MANIFEST_PATH}")


def make_mixture(speech, mask, target_snr_db):
    speech_rms = np.sqrt(np.mean(speech[mask] ** 2)) if mask.any() else np.sqrt(np.mean(speech ** 2))
    noise = RNG.standard_normal(len(speech))
    noise_rms = np.sqrt(np.mean(noise ** 2))
    desired_noise_rms = speech_rms / (10 ** (target_snr_db / 20))
    noise *= desired_noise_rms / noise_rms
    mixture = speech + noise
    peak = np.abs(mixture).max()
    if peak > 1.0:
        mixture = mixture / peak
    return mixture


def vad_snr(x, sr):
    mask, _ = vad_speech_mask(x, sr, VAD_SR, VAD_FRAME_MS, VAD_AGGRESSIVENESS)
    speech = x[mask]
    noise = x[~mask]
    if not speech.size or not noise.size or not np.any(speech) or not np.any(noise):
        return np.nan
    speech_db = 20 * np.log10(np.sqrt(np.mean(speech ** 2)))
    noise_db = 20 * np.log10(np.sqrt(np.mean(noise ** 2)))
    return speech_db - noise_db


def main():
    src_path = pick_source_file()
    x, sr = sf.read(src_path, dtype="float64", always_2d=True)
    x = x.mean(axis=1)
    if sr != VAD_SR:
        import librosa
        x = librosa.resample(x, orig_sr=sr, target_sr=VAD_SR)
        sr = VAD_SR
    x = x / np.abs(x).max()

    mask, _ = vad_speech_mask(x, sr, VAD_SR, VAD_FRAME_MS, VAD_AGGRESSIVENESS)
    print(f"source: {src_path.name}  dur={len(x)/sr:.1f}s  speech_ratio={mask.mean():.2f}\n")

    print(f"{'target_db':>10} {'wada_est':>10} {'wada_err':>10} {'vad_est':>10} {'vad_err':>10}")
    wada_estimates, wada_errs, vad_errs = [], [], []
    for target in TARGET_SNRS_DB:
        mixture = make_mixture(x, mask, target)
        wada_est = wada_snr(mixture)
        vad_est = vad_snr(mixture, sr)
        wada_err = wada_est - target if np.isfinite(wada_est) else np.nan
        vad_err = vad_est - target if np.isfinite(vad_est) else np.nan
        wada_estimates.append(wada_est)
        wada_errs.append(wada_err)
        vad_errs.append(vad_err)
        print(f"{target:>10} {wada_est:>10.2f} {wada_err:>10.2f} {vad_est:>10.2f} {vad_err:>10.2f}")

    wada_errs = np.array(wada_errs, dtype=float)
    vad_errs = np.array(vad_errs, dtype=float)
    monotonic = all(a <= b for a, b in zip(wada_estimates, wada_estimates[1:]))

    print(f"\nwada_snr: mean_abs_err={np.nanmean(np.abs(wada_errs)):.2f} dB, "
          f"monotonic_in_target={monotonic}")
    print(f"vad_snr:  mean_abs_err={np.nanmean(np.abs(vad_errs)):.2f} dB")


if __name__ == "__main__":
    main()
