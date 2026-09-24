#!/usr/bin/env python3
import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import (apply_exp_control, fail, git_commit, load_config,  # noqa: E402
                            resolve, write_json)
from step9_run_steering import (load_frozen_model, select_device,  # noqa: E402
                                state_dict_fingerprint)
from step4_pooling import (WHISPER_MAX_ENCODER_FRAMES, WHISPER_MAX_MEL_FRAMES,  # noqa: E402
                           n_valid_frames, window_spans)

STAGE = "a0"


def die(msg):
    fail(STAGE, msg)


def read_pairs(cfg, part):
    rcfg = cfg["realistic_noise_calibration"]
    seg = pd.read_csv(resolve(cfg["input"]["segment_index_csv"]))
    n_forbidden = int((seg["partition"] == part["forbidden"]).sum())
    if n_forbidden:
        print(f"[9a0] {n_forbidden} {part['forbidden']} row(s) in "
              f"{cfg['input']['segment_index_csv']} -- excluded")
    seg = seg[seg["partition"] == part["use"]].copy()

    ref = rcfg["reference_condition"]
    conditions = list(rcfg["conditions"])
    streams = list(rcfg["streams"])
    orig = seg[seg["condition"] == ref]

    pairs = []
    for stream in streams:
        o_s = orig[orig["stream"] == stream]
        for condition in conditions:
            c_s = seg[(seg["condition"] == condition) & (seg["stream"] == stream)]
            merged = o_s.merge(c_s, on=["participant_id", "segment_id"], suffixes=("_clean", "_noisy"))
            missing = set(o_s["segment_id"]) - set(merged["segment_id"])
            if missing:
                die(f"{stream}/{condition}: {len(missing)} ORIGINAL segment(s) with no "
                    f"matching do(C) row, e.g. {sorted(missing)[:3]}")
            bad = merged[merged["n_samples_clean"] != merged["n_samples_noisy"]]
            if len(bad):
                die(f"{stream}/{condition}: {len(bad)} pair(s) with mismatched n_samples "
                    f"(the crop-to-original-sample-count guarantee is violated), e.g. "
                    f"{bad['segment_id'].iloc[0]}")
            for _, row in merged.iterrows():
                pairs.append({
                    "participant_id": row["participant_id"], "stream": stream,
                    "condition": condition, "segment_id": row["segment_id"],
                    "wav_path_clean": row["wav_path_clean"], "wav_path_noisy": row["wav_path_noisy"],
                    "n_samples": int(row["n_samples_clean"]),
                })
    return pd.DataFrame(pairs)


def load_audio(path, expected_n_samples):
    audio, sr = sf.read(resolve(path), dtype="float32", always_2d=False)
    if audio.ndim != 1:
        raise RuntimeError(f"{path}: expected mono, got shape {audio.shape}")
    if len(audio) != expected_n_samples:
        raise RuntimeError(f"{path}: {len(audio)} samples on disk, expected {expected_n_samples}")
    if not np.isfinite(audio).all():
        raise RuntimeError(f"{path}: non-finite samples")
    return audio, sr


def forward_hidden(model, processor, device, window, sr, family):
    if family == "whisper":
        inputs = processor(window, sampling_rate=sr, return_tensors="pt")
        input_features = inputs["input_features"]
        if input_features.shape[-1] != WHISPER_MAX_MEL_FRAMES:
            raise RuntimeError(
                f"processor returned {input_features.shape[-1]} mel frames, "
                f"WhisperEncoder requires exactly {WHISPER_MAX_MEL_FRAMES}")
        hidden = model(input_features.to(device), output_hidden_states=True).hidden_states
        if any(h.shape[1] != WHISPER_MAX_ENCODER_FRAMES for h in hidden):
            raise RuntimeError("hidden states disagree on the time axis")
        n_frames = n_valid_frames(len(window), family)
        hidden = tuple(h[:, :n_frames] for h in hidden)
    else:
        inputs = processor(window, sampling_rate=sr, return_tensors="pt")
        input_values = inputs["input_values"]
        if input_values.shape[-1] != len(window):
            raise RuntimeError(
                f"processor returned {input_values.shape[-1]} samples for a "
                f"{len(window)}-sample window -- padding must never reach the model")
        hidden = model(input_values.to(device), output_hidden_states=True).hidden_states
        n_frames = hidden[0].shape[1]
        if any(h.shape[1] != n_frames for h in hidden):
            raise RuntimeError("hidden states disagree on the time axis")
    return hidden, n_frames


def process_pair_group(model, processor, device, sr, feat_cfg, group_rows, n_layers, family):
    chunk_len = max(1, int(float(feat_cfg["windowing"]["chunk_seconds"]) * sr))
    overlap = int(float(feat_cfg["windowing"]["overlap_seconds"]) * sr)

    sum_sq_clean = np.zeros(n_layers, dtype=np.float64)
    sum_sq_diff = np.zeros(n_layers, dtype=np.float64)
    total_frames, n_windows = 0, 0

    with torch.inference_mode():
        for _, row in group_rows.iterrows():
            audio_clean, sr_c = load_audio(row["wav_path_clean"], row["n_samples"])
            audio_noisy, sr_n = load_audio(row["wav_path_noisy"], row["n_samples"])
            if sr_c != sr or sr_n != sr:
                raise RuntimeError(f"{row['segment_id']}: sample rate mismatch")

            for start, end in window_spans(row["n_samples"], chunk_len, overlap):
                w_clean, w_noisy = audio_clean[start:end], audio_noisy[start:end]
                if n_valid_frames(len(w_clean), family) == 0:
                    continue
                h_clean, t_clean = forward_hidden(model, processor, device, w_clean, sr, family)
                h_noisy, t_noisy = forward_hidden(model, processor, device, w_noisy, sr, family)
                if t_clean != t_noisy:
                    raise RuntimeError(
                        f"{row['segment_id']}: clean/noisy hidden states disagree on the "
                        f"time axis ({t_clean} vs {t_noisy}) despite matched sample counts")
                for L in range(n_layers):
                    Hc = h_clean[L][0].to(torch.float64)
                    Hn = h_noisy[L][0].to(torch.float64)
                    sum_sq_clean[L] += (Hc ** 2).sum().item()
                    sum_sq_diff[L] += ((Hn - Hc) ** 2).sum().item()
                total_frames += t_clean
                n_windows += 1

    if n_windows == 0:
        raise RuntimeError("participant/stream/condition produced no usable windows")
    return sum_sq_clean, sum_sq_diff, total_frames, n_windows


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    ap.add_argument("--shard", type=int, default=0)
    ap.add_argument("--num-shards", type=int, default=1)
    args = ap.parse_args()

    t0 = time.time()
    cfg = apply_exp_control(load_config(resolve(args.config)))
    rcfg, part = cfg["realistic_noise_calibration"], cfg["partition"]
    out = rcfg["outputs"]

    feat_cfg = load_config(resolve(cfg["input"]["features_config"]))
    family = feat_cfg["model"].get("family", "wav2vec2_style")
    device = select_device(cfg["compute"]["device"])
    model, processor, model_meta = load_frozen_model(feat_cfg, device)
    n_layers = int(model_meta["n_blocks"]) + 1
    fp_before = state_dict_fingerprint(model)
    print(f"[9a0] {model_meta['hf_id']} on {device} -- {model_meta['n_blocks']} blocks, "
          f"{n_layers} hidden-state layers")

    pairs = read_pairs(cfg, part)
    participants = sorted(pairs["participant_id"].unique())
    shard_participants = participants[args.shard::args.num_shards]
    print(f"[9a0] shard {args.shard}/{args.num_shards}: {len(shard_participants)} of "
          f"{len(participants)} DEV participants")

    sr = int(feat_cfg["audio"]["target_sample_rate_hz"])
    rows = []
    for pi, pid in enumerate(shard_participants):
        for stream in rcfg["streams"]:
            for condition in rcfg["conditions"]:
                group = pairs[(pairs["participant_id"] == pid) & (pairs["stream"] == stream)
                             & (pairs["condition"] == condition)]
                if group.empty:
                    die(f"{pid}/{stream}/{condition}: no ORIGINAL/do(C) pair found")
                sum_sq_clean, sum_sq_diff, total_frames, n_windows = process_pair_group(
                    model, processor, device, sr, feat_cfg, group, n_layers, family)
                frob_clean = np.sqrt(sum_sq_clean)
                frob_diff = np.sqrt(sum_sq_diff)
                r_actual = np.divide(frob_diff, frob_clean,
                                     out=np.full(n_layers, np.nan), where=frob_clean > 0)
                for L in range(n_layers):
                    rows.append({
                        "participant_id": pid, "partition": part["use"], "stream": stream,
                        "condition": condition, "reference_condition": rcfg["reference_condition"],
                        "layer": L, "frob_clean": float(frob_clean[L]),
                        "frob_diff": float(frob_diff[L]), "r_actual": float(r_actual[L]),
                        "total_frames": int(total_frames), "n_windows": int(n_windows),
                    })
        if (pi + 1) % 10 == 0:
            print(f"[9a0] {pi + 1}/{len(shard_participants)} participants done "
                  f"({time.time() - t0:.0f}s)")

    fp_after = state_dict_fingerprint(model)
    if fp_before != fp_after:
        die("HuBERT weight fingerprint changed during the run -- refusing to trust any result")

    df = pd.DataFrame(rows)
    shard_dir = resolve(out["shard_dir"])
    shard_dir.mkdir(parents=True, exist_ok=True)
    shard_path = shard_dir / f"shard_{args.shard}.csv"
    df.to_csv(shard_path, index=False)

    write_json(resolve(out["run_metadata_json"]).with_name(
        resolve(out["run_metadata_json"]).stem + f"_shard{args.shard}.json"), {
        "stage": "9a0", "shard": args.shard, "num_shards": args.num_shards,
        "n_participants": len(shard_participants), "n_rows": len(df),
        "device": str(device), "weight_fingerprint_before": fp_before,
        "weight_fingerprint_after": fp_after, "git_commit": git_commit(),
        "hubert_checkpoint": model_meta["hf_id"], "hubert_revision": model_meta["hubert_revision"],
        "torch_version": model_meta["torch_version"],
        "transformers_version": model_meta["transformers_version"],
        "elapsed_sec": time.time() - t0,
    })
    print(f"[9a0] wrote {len(df)} row(s) to {shard_path} ({time.time() - t0:.0f}s)")


if __name__ == "__main__":
    main()
