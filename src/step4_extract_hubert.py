#!/usr/bin/env python3
import argparse
import json
import os
import subprocess
import sys
import time
import warnings
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import soundfile as sf
import torch
import transformers
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step4_pooling import (  # noqa: E402
    CONV_KERNELS, CONV_STRIDES, POOLING_VERSION, WHISPER_MAX_ENCODER_FRAMES,
    WHISPER_MAX_MEL_FRAMES, FrameAccumulator, n_valid_frames, window_spans,
)

warnings.filterwarnings("ignore")

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def die(msg):
    print(f"\nSTEP 4b FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def git_commit():
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
            stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        return "unavailable"


def resolve_class(name):
    try:
        return getattr(transformers, name)
    except AttributeError:
        die(f"transformers has no class '{name}'")


def select_device(requested):
    if requested == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(requested)


def apply_determinism(cfg):
    det = cfg["model"].get("determinism", {})
    seed = int(det.get("seed", 42))
    cudnn_deterministic = bool(det.get("cudnn_deterministic", True))
    cudnn_benchmark = bool(det.get("cudnn_benchmark", False))
    use_det_algos = bool(det.get("use_deterministic_algorithms", True))
    expected_workspace = det.get("cublas_workspace_config", ":4096:8")

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cudnn.deterministic = cudnn_deterministic
    torch.backends.cudnn.benchmark = cudnn_benchmark
    if use_det_algos:
        torch.use_deterministic_algorithms(True, warn_only=True)

    actual_workspace = os.environ.get("CUBLAS_WORKSPACE_CONFIG")
    if actual_workspace != expected_workspace:
        print(f"WARNING: CUBLAS_WORKSPACE_CONFIG={actual_workspace!r} does not match "
              f"config/step4_features.yaml's model.determinism.cublas_workspace_config "
              f"={expected_workspace!r} -- deterministic CUDA matmul/conv is not "
              f"guaranteed. This must be set before the process starts (see the top "
              f"of this file / the sbatch script), not after torch has already loaded.",
              file=sys.stderr)

    return {
        "seed": seed,
        "cudnn_deterministic": cudnn_deterministic,
        "cudnn_benchmark": cudnn_benchmark,
        "use_deterministic_algorithms": use_det_algos,
        "cublas_workspace_config": actual_workspace,
    }


def load_model(cfg, device):
    mcfg = cfg["model"]
    family = mcfg.get("family", "wav2vec2_style")
    token_path = resolve(mcfg["token_path"])
    token = token_path.read_text().strip() if token_path.exists() else None

    if family == "whisper":
        processor = resolve_class(mcfg["processor_class"]).from_pretrained(
            mcfg["hf_id"], token=token)
        full_model = resolve_class(mcfg["model_class"]).from_pretrained(
            mcfg["hf_id"], token=token).to(device)
        model = full_model.encoder
    else:
        processor = resolve_class(mcfg["processor_class"]).from_pretrained(
            mcfg["hf_id"], token=token,
            do_normalize=bool(cfg["audio"]["normalize_input"]))
        model = resolve_class(mcfg["model_class"]).from_pretrained(
            mcfg["hf_id"], token=token).to(device)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if model.training:
        die("model is in training mode after .eval()")
    if any(p.requires_grad for p in model.parameters()):
        die("model has parameters with requires_grad=True")

    sr = int(cfg["audio"]["target_sample_rate_hz"])
    probe_samples = sr

    if family == "whisper":
        conv1_k, conv1_s = model.conv1.kernel_size[0], model.conv1.stride[0]
        conv2_k, conv2_s = model.conv2.kernel_size[0], model.conv2.stride[0]
        if (conv1_k, conv1_s, conv2_k, conv2_s) != (3, 1, 3, 2):
            die(f"WhisperEncoder conv stack (conv1 k={conv1_k}/s={conv1_s}, "
                f"conv2 k={conv2_k}/s={conv2_s}) differs from the one "
                f"src/step4_pooling.py assumes (3/1, 3/2)")
        if int(full_model.config.max_source_positions) != WHISPER_MAX_ENCODER_FRAMES:
            die(f"checkpoint max_source_positions="
                f"{full_model.config.max_source_positions}, "
                f"src/step4_pooling.py assumes {WHISPER_MAX_ENCODER_FRAMES}")

        probe = np.random.default_rng(0).normal(size=probe_samples).astype(np.float32) * 0.01
        inputs = processor(probe, sampling_rate=sr, return_tensors="pt",
                           return_attention_mask=True)
        if inputs["input_features"].shape[-1] != WHISPER_MAX_MEL_FRAMES:
            die(f"WhisperFeatureExtractor returned "
                f"{inputs['input_features'].shape[-1]} mel frames for a 1 s probe, "
                f"expected the fixed {WHISPER_MAX_MEL_FRAMES}")
        mel_valid_observed = int(inputs["attention_mask"].sum())
        with torch.inference_mode():
            hidden = model(inputs["input_features"].to(device),
                           output_hidden_states=True).hidden_states
        frames = hidden[0].shape[1]
        if frames != WHISPER_MAX_ENCODER_FRAMES:
            die(f"WhisperEncoder returned {frames} positions for a 1 s probe, "
                f"expected the fixed {WHISPER_MAX_ENCODER_FRAMES}")
        predicted = n_valid_frames(probe_samples, family)
        mel_valid_predicted = int(round(probe_samples / 160))
        if mel_valid_observed != mel_valid_predicted:
            die(f"WhisperFeatureExtractor's attention_mask reports "
                f"{mel_valid_observed} valid mel frames for a 1 s probe, "
                f"src/step4_pooling.py predicts {mel_valid_predicted}")
    else:
        conv_k = tuple(model.config.conv_kernel)
        conv_s = tuple(model.config.conv_stride)
        if conv_k != CONV_KERNELS or conv_s != CONV_STRIDES:
            die(f"checkpoint conv stack {conv_k}/{conv_s} differs from the one "
                f"src/step4_pooling.py assumes {CONV_KERNELS}/{CONV_STRIDES}")

        probe = np.random.default_rng(0).normal(size=probe_samples).astype(np.float32) * 0.01
        inputs = processor(probe, sampling_rate=sr, return_tensors="pt")
        with torch.inference_mode():
            hidden = model(inputs["input_values"].to(device),
                           output_hidden_states=True).hidden_states
        frames = hidden[0].shape[1]
        predicted = n_valid_frames(probe_samples, family)
        if frames != predicted:
            die(f"model produced {frames} frames for {probe_samples} samples, "
                f"src/step4_pooling.n_valid_frames predicts {predicted}")

    n_hidden = len(hidden)
    expected = int(mcfg["expect_n_hidden_states"])
    if n_hidden != expected:
        die(f"model returned {n_hidden} hidden states, config expects {expected}")
    if n_hidden != int(mcfg["n_transformer_layers"]) + 1:
        die(f"{n_hidden} hidden states != n_transformer_layers + 1")
    hidden_dim = hidden[0].shape[-1]
    if hidden_dim != int(mcfg["hidden_dim"]):
        die(f"hidden dim {hidden_dim} != config {mcfg['hidden_dim']}")
    if any(h.shape[1] != frames for h in hidden):
        die("hidden states do not share a common time axis")

    preflight = {
        "family": family,
        "n_hidden_states_observed": int(n_hidden),
        "hidden_dim_observed": int(hidden_dim),
        "frames_observed_for_1s": int(frames),
        "frames_predicted_for_1s": int(predicted),
        "eval_mode": not model.training,
        "any_param_requires_grad": any(p.requires_grad for p in model.parameters()),
        "layer_convention": (
            "hidden_states[0] = pre-transformer representation (feature "
            "projection output); hidden_states[k] = output of transformer "
            f"block k, k = 1..{int(mcfg['n_transformer_layers'])}"
        ),
    }
    if family != "whisper":
        preflight["conv_kernel"] = list(conv_k)
        preflight["conv_stride"] = list(conv_s)
    return model, processor, preflight


@torch.inference_mode()
def extract_segment(model, processor, device, audio, acc, cfg, sr):
    family = cfg["model"].get("family", "wav2vec2_style")
    chunk_len = max(1, int(float(cfg["windowing"]["chunk_seconds"]) * sr))
    overlap = int(float(cfg["windowing"]["overlap_seconds"]) * sr)
    n_windows = n_frames_total = 0

    for start, end in window_spans(len(audio), chunk_len, overlap):
        window = audio[start:end]
        n_valid = n_valid_frames(len(window), family)
        if n_valid == 0:
            continue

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
            n_frames = n_valid
            sums = torch.cat([h.squeeze(0)[:n_valid].sum(dim=0, dtype=torch.float64).unsqueeze(0)
                              for h in hidden], dim=0)
        else:
            inputs = processor(window, sampling_rate=sr, return_tensors="pt")
            input_values = inputs["input_values"]
            if cfg["windowing"]["assert_no_padding"] and input_values.shape[-1] != len(window):
                raise RuntimeError(
                    f"processor returned {input_values.shape[-1]} samples for a "
                    f"{len(window)}-sample window -- padding must never reach the model "
                    f"(sections 24, 25)")
            hidden = model(input_values.to(device), output_hidden_states=True).hidden_states

            n_frames = hidden[0].shape[1]
            if any(h.shape[1] != n_frames for h in hidden):
                raise RuntimeError("hidden states disagree on the time axis")
            if n_frames != n_valid:
                raise RuntimeError(
                    f"{n_frames} frames for {len(window)} samples, predicted {n_valid}")

            sums = torch.cat([h.squeeze(0).sum(dim=0, dtype=torch.float64).unsqueeze(0)
                              for h in hidden], dim=0)

        acc.add_window(sums.cpu().numpy(), n_frames)
        n_windows += 1
        n_frames_total += n_frames

    return n_windows, n_frames_total


def npz_is_current(path, cfg, model_meta):
    try:
        with np.load(path, allow_pickle=False) as z:
            meta = json.loads(str(z["meta_json"]))
            if z["embeddings"].shape != tuple(cfg["validation"]["assert_feature_shape"]):
                return False
    except Exception:
        return False
    for key in cfg["resume"]["must_match"]:
        if meta.get(key) != model_meta.get(key):
            return False
    return True


def process_participant(row, segments, model, processor, device, cfg, model_meta, sr):
    subframe_label = cfg["degenerate"]["subframe_status_label"]
    zero_label = cfg["degenerate"]["zero_chunk_status_label"]
    incomplete_label = cfg["degenerate"]["incomplete_status_label"]
    stream = row["stream"]

    manifest = {
        "participant_id": row["participant_id"], "partition": row["partition"],
        "dataset_id": row["dataset_id"], "condition": row["condition"],
        "distortion": row["distortion"], "strength": row["strength"],
        "stream": stream, "feature_path": row["feature_path"],
        "n_source_segments": int(row["n_source_segments"]),
        "n_pooled_segments": 0, "n_subframe_segments": 0,
        "audio_duration_sec": float(row["audio_duration_sec"]),
        "pooled_duration_sec": 0.0, "total_valid_hubert_frames": 0,
        "n_processing_windows": 0,
        "n_layers": model_meta["n_layers"], "hidden_dim": model_meta["hidden_dim"],
        "pooling_method": cfg["pooling"]["method_names"][stream],
        "chunk_seconds": model_meta["chunk_seconds"],
        "overlap_seconds": model_meta["overlap_seconds"],
        "sample_rate_hz": sr, "model_id": model_meta["model_id"],
        "device": str(device), "status": "",
    }
    audit_rows = []

    acc = FrameAccumulator(model_meta["n_layers"], model_meta["hidden_dim"])
    pooled_duration = 0.0
    failures = []

    for seg in segments:
        seg_status = seg["status"]
        n_windows = n_frames = 0

        if seg_status == subframe_label:
            manifest["n_subframe_segments"] += 1
        elif seg_status != "ok":
            failures.append((seg["segment_id"], seg_status))
        else:
            try:
                audio, seg_sr = sf.read(resolve(seg["wav_path"]), dtype="float32",
                                        always_2d=False)
                if seg_sr != sr:
                    raise RuntimeError(f"sample rate {seg_sr} != {sr}")
                if audio.ndim != 1:
                    raise RuntimeError(f"expected mono, got shape {audio.shape}")
                if not np.isfinite(audio).all():
                    raise RuntimeError("non-finite samples in waveform")
                n_windows, n_frames = extract_segment(
                    model, processor, device, audio, acc, cfg, sr)
                if n_frames == 0:
                    raise RuntimeError("segment produced no HuBERT frames")
                manifest["n_pooled_segments"] += 1
                pooled_duration += float(seg["duration_sec"])
            except Exception as exc:
                seg_status = f"failed: {type(exc).__name__}: {exc}"
                failures.append((seg["segment_id"], seg_status))

        audit_rows.append({
            "participant_id": row["participant_id"], "partition": row["partition"],
            "dataset_id": row["dataset_id"], "stream": stream,
            "segment_id": seg["segment_id"], "wav_path": seg["wav_path"],
            "duration_sec": float(seg["duration_sec"]),
            "n_samples": int(seg["n_samples"]),
            "n_processing_windows": n_windows,
            "n_valid_hubert_frames": n_frames,
            "status": seg_status,
        })

    manifest["pooled_duration_sec"] = round(pooled_duration, 4)
    manifest["total_valid_hubert_frames"] = acc.frame_count
    manifest["n_processing_windows"] = acc.n_windows

    if failures:
        manifest["status"] = incomplete_label
        return manifest, audit_rows, failures
    if acc.is_empty:
        manifest["status"] = zero_label
        return manifest, audit_rows, failures

    embeddings = acc.embeddings(dtype=np.float32)
    if not np.isfinite(embeddings).all():
        manifest["status"] = incomplete_label
        failures.append((row["participant_id"], "non-finite embedding"))
        return manifest, audit_rows, failures

    meta = dict(model_meta)
    meta.update({
        "participant_id": row["participant_id"], "partition": row["partition"],
        "dataset_id": row["dataset_id"], "condition": row["condition"],
        "stream": stream,
        "pooling_method": manifest["pooling_method"],
        "audio_duration_sec": manifest["audio_duration_sec"],
        "pooled_duration_sec": manifest["pooled_duration_sec"],
        "n_source_segments": manifest["n_source_segments"],
        "n_pooled_segments": manifest["n_pooled_segments"],
        "n_subframe_segments": manifest["n_subframe_segments"],
        "total_valid_hubert_frames": manifest["total_valid_hubert_frames"],
        "n_processing_windows": manifest["n_processing_windows"],
        "device": str(device),
    })
    layer_ids = np.array([cfg["npz"]["layer_id_pattern"].format(index=i)
                          for i in range(model_meta["n_layers"])])
    out_path = resolve(row["feature_path"])
    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(f".tmp{np.random.randint(1 << 30)}.npz")
    saver = np.savez_compressed if cfg["npz"]["compress"] else np.savez
    saver(tmp, embeddings=embeddings, layer_ids=layer_ids,
          meta_json=np.array(json.dumps(meta, sort_keys=True)))
    tmp.replace(out_path)

    manifest["status"] = (cfg["degenerate"]["participant_status_with_subframe"]
                          if manifest["n_subframe_segments"] else "ok")
    return manifest, audit_rows, failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step4_features.yaml")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--overwrite", action="store_true",
                        help="recompute even when an existing npz matches the config")
    parser.add_argument("--limit", type=int, default=None,
                        help="process at most N participant-datasets (smoke test)")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    sr = int(cfg["audio"]["target_sample_rate_hz"])

    overlap_seconds = float(cfg["windowing"]["overlap_seconds"])
    if overlap_seconds != 0.0 and cfg["windowing"]["stop_if_overlap_nonzero"]:
        die("STOP -- overlap_seconds != 0. Overlapping windows would double-count "
            "frames in the pooling sums.")

    index_path = resolve(cfg["outputs"]["extraction_index_csv"])
    segments_path = resolve(cfg["outputs"]["segment_index_csv"])
    if not index_path.exists() or not segments_path.exists():
        die(f"run src/step4_build_feature_index.py first ({index_path} missing)")
    index = pd.read_csv(index_path)
    segments = pd.read_csv(segments_path)

    zero_label = cfg["degenerate"]["zero_chunk_status_label"]
    todo = index[index["status"] != zero_label].reset_index(drop=True)
    skipped_zero = index[index["status"] == zero_label]

    todo = todo.iloc[args.shard::args.num_shards].reset_index(drop=True)
    if args.limit:
        todo = todo.head(args.limit)

    determinism = apply_determinism(cfg)
    print(f"[shard {args.shard}/{args.num_shards}] determinism: {determinism}", flush=True)

    device = select_device(cfg["model"]["device"])
    if device.type == "cpu":
        print("WARNING: no GPU visible -- extraction will run on CPU and be far "
              "slower. Submit this step with sbatch.", file=sys.stderr)

    t0 = time.time()
    model, processor, preflight = load_model(cfg, device)
    print(f"[shard {args.shard}/{args.num_shards}] loaded {cfg['model']['hf_id']} "
          f"on {device}: {preflight['n_hidden_states_observed']} hidden states, "
          f"dim {preflight['hidden_dim_observed']}", flush=True)

    model_meta = {
        "model_id": cfg["model"]["hf_id"],
        "family": cfg["model"].get("family", "wav2vec2_style"),
        "model_class": cfg["model"]["model_class"],
        "processor_class": cfg["model"]["processor_class"],
        "n_layers": preflight["n_hidden_states_observed"],
        "hidden_dim": preflight["hidden_dim_observed"],
        "sample_rate": sr,
        "chunk_seconds": float(cfg["windowing"]["chunk_seconds"]),
        "overlap_seconds": overlap_seconds,
        "normalize_input": bool(cfg["audio"]["normalize_input"]),
        "normalization_scope": cfg["audio"]["normalization_scope"],
        "pooling_method": cfg["pooling"]["method"],
        "pooling_version": POOLING_VERSION,
        "layer_convention": preflight["layer_convention"],
        "frozen": True,
        "batch_padding": cfg["audio"]["batch_padding"],
        "transformers_version": transformers.__version__,
        "torch_version": torch.__version__,
        "git_commit": git_commit(),
        "determinism": determinism,
    }

    by_key = {k: g.to_dict("records") for k, g in
              segments.groupby(["dataset_id", "participant_id"], sort=False)}

    policy = cfg["resume"]["policy"]
    if policy not in ("recompute_all", "validate_then_skip"):
        die(f"unknown resume.policy {policy!r}")
    may_skip = policy == "validate_then_skip" and not args.overwrite
    print(f"[shard {args.shard}/{args.num_shards}] resume policy: {policy}"
          f"{' (--overwrite forces recomputation)' if args.overwrite else ''}", flush=True)

    manifest_rows, audit_rows, failure_rows = [], [], []
    n_skipped = 0
    for i, row in enumerate(todo.to_dict("records"), 1):
        out_path = resolve(row["feature_path"])
        if may_skip and out_path.exists():
            meta_probe = dict(model_meta)
            meta_probe["pooling_method"] = cfg["pooling"]["method_names"][row["stream"]]
            if npz_is_current(out_path, cfg, meta_probe):
                n_skipped += 1
                continue
            print(f"  [{i}] {out_path.name}: existing npz does not match the current "
                  f"configuration -- recomputing", flush=True)

        segs = by_key.get((row["dataset_id"], row["participant_id"]), [])
        m, a, f = process_participant(row, segs, model, processor, device, cfg,
                                      model_meta, sr)
        manifest_rows.append(m)
        audit_rows.extend(a)
        for segment_id, reason in f:
            failure_rows.append({
                "participant_id": row["participant_id"],
                "partition": row["partition"], "dataset_id": row["dataset_id"],
                "stream": row["stream"], "segment_id": segment_id,
                "failure_reason": reason,
            })
        if i % 20 == 0 or i == len(todo):
            print(f"  [{i}/{len(todo)}] {row['dataset_id']} {row['participant_id']} "
                  f"status={m['status']} frames={m['total_valid_hubert_frames']} "
                  f"({time.time() - t0:.0f}s)", flush=True)

    if args.shard == 0:
        for row in skipped_zero.to_dict("records"):
            manifest_rows.append({
                "participant_id": row["participant_id"], "partition": row["partition"],
                "dataset_id": row["dataset_id"], "condition": row["condition"],
                "distortion": row["distortion"], "strength": row["strength"],
                "stream": row["stream"], "feature_path": "",
                "n_source_segments": int(row["n_source_segments"]),
                "n_pooled_segments": 0, "n_subframe_segments": int(row["n_subframe_segments"]),
                "audio_duration_sec": float(row["audio_duration_sec"]),
                "pooled_duration_sec": 0.0, "total_valid_hubert_frames": 0,
                "n_processing_windows": 0, "n_layers": model_meta["n_layers"],
                "hidden_dim": model_meta["hidden_dim"],
                "pooling_method": cfg["pooling"]["method_names"][row["stream"]],
                "chunk_seconds": model_meta["chunk_seconds"],
                "overlap_seconds": model_meta["overlap_seconds"],
                "sample_rate_hz": sr, "model_id": model_meta["model_id"],
                "device": str(device), "status": zero_label,
            })

    out = cfg["outputs"]
    shard_dir = resolve(out["shard_dir"])
    shard_dir.mkdir(parents=True, exist_ok=True)
    manifest_path = resolve(out["shard_manifest_pattern"].format(shard=args.shard))
    audit_path = resolve(out["shard_audit_pattern"].format(shard=args.shard))
    meta_path = resolve(out["shard_metadata_pattern"].format(shard=args.shard))

    pd.DataFrame(manifest_rows, columns=out["manifest_columns"]).to_csv(
        manifest_path, index=False)
    pd.DataFrame(audit_rows, columns=out["chunk_audit_columns"]).to_csv(
        audit_path, index=False)
    with open(meta_path, "w") as f:
        json.dump({
            "shard": args.shard, "num_shards": args.num_shards,
            "device": str(device),
            "cuda_device_name": (torch.cuda.get_device_name(0)
                                 if device.type == "cuda" else None),
            "n_assigned": len(todo), "n_written": len(manifest_rows),
            "n_skipped_up_to_date": n_skipped,
            "n_failed_segments": len(failure_rows),
            "elapsed_sec": round(time.time() - t0, 1),
            "preflight": preflight,
            "model_meta": model_meta,
            "config": str(args.config),
        }, f, indent=2)

    if failure_rows:
        failures_path = resolve(out["failures_csv"])
        stem = failures_path.with_suffix("")
        pd.DataFrame(failure_rows).to_csv(
            Path(f"{stem}_shard{args.shard}.csv"), index=False)

    print(f"\n[shard {args.shard}] {len(manifest_rows)} written, {n_skipped} already "
          f"current, {len(failure_rows)} failed segment(s), "
          f"{time.time() - t0:.0f}s")
    print(f"  {manifest_path}\n  {audit_path}\n  {meta_path}")

    if failure_rows:
        die(f"shard {args.shard}: {len(failure_rows)} segment(s) failed to "
            f"extract. See {resolve(out['failures_csv']).with_suffix('')}"
            f"_shard{args.shard}.csv")


if __name__ == "__main__":
    main()
