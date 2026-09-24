#!/usr/bin/env python3
import argparse
import json
import os
import shutil
import sys
import time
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
    apply_additive_noise,
    apply_reverb,
    assert_finite,
    boundary_signature,
    clip_guard,
    file_sha256,
    gather_region,
    generation_fingerprint,
    interval_signature,
    make_noise,
    participant_seed,
    region_duration_sec,
    sec_to_sample,
    snr_alpha,
    stable_digest,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def die(msg):
    print(f"\nSTEP 6b FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def rewrite_path(cfg, path, split, distortion, strength):
    frm = cfg["output"]["path_rewrite_from"].format(split=split)
    to = cfg["output"]["path_rewrite_to"].format(
        split=split, distortion=distortion, strength=strength)
    if frm not in path:
        die(f"path_rewrite pattern {frm!r} does not match {path!r}")
    return path.replace(frm, to, 1)


def write_wav(cfg, path, y, sample_rate, expected_samples=None):
    subtype = cfg["output"].get("wav_subtype", "FLOAT")
    path.parent.mkdir(parents=True, exist_ok=True)
    samples = np.asarray(y, dtype=np.float32)

    if not cfg["output"].get("atomic_writes", True):
        sf.write(str(path), samples, int(sample_rate), subtype=subtype)
        return

    tmp = path.with_name(path.name + cfg["output"].get("tmp_suffix", ".tmp"))
    with sf.SoundFile(str(tmp), mode="w", samplerate=int(sample_rate),
                      channels=1, subtype=subtype,
                      format=path.suffix.lstrip(".").upper()) as handle:
        handle.write(samples)
        handle.flush()
    fd = os.open(str(tmp), os.O_RDONLY)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)
    written = int(sf.info(str(tmp)).frames)
    expected = int(expected_samples if expected_samples is not None else samples.size)
    if written != expected:
        tmp.unlink(missing_ok=True)
        raise IOError(f"{path}: wrote {written} frames, expected {expected}")
    os.replace(tmp, path)


def load_mono_resampled(path, sample_rate):
    raw, sr = sf.read(str(path), dtype="float64", always_2d=False)
    raw = np.asarray(raw, dtype=np.float64)
    if raw.ndim > 1:
        raw = raw.mean(axis=1)
    if int(sr) != int(sample_rate):
        raw = librosa.resample(raw, orig_sr=int(sr), target_sr=int(sample_rate))
    return raw


def sidecar_path(cfg, condition, participant_id):
    return resolve(cfg["fingerprint"]["sidecar_path_pattern"].format(
        condition=condition, participant_id=participant_id))


def read_sidecar(path):
    try:
        with open(path) as f:
            return json.load(f)
    except (OSError, json.JSONDecodeError):
        return None


def write_sidecar(path, payload):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "w") as f:
        json.dump(payload, f, indent=2, default=str)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def wav_is_valid(path, sample_rate, expected_samples, check_finite=True):
    if not path.exists():
        return False, "missing"
    try:
        info = sf.info(str(path))
    except RuntimeError as exc:
        return False, f"unreadable ({exc})"
    if int(info.samplerate) != int(sample_rate):
        return False, f"sample rate {info.samplerate} != {sample_rate}"
    if int(info.channels) != 1:
        return False, f"{info.channels} channels, expected mono"
    if int(info.frames) != int(expected_samples):
        return False, f"{info.frames} frames != {expected_samples}"
    if check_finite:
        data, _ = sf.read(str(path), dtype="float64", always_2d=False)
        if not np.all(np.isfinite(data)):
            return False, "non-finite samples"
    return True, "ok"


def outputs_are_current(cfg, row, chunk_specs, sil_chunk_specs, expected_fingerprint):
    sample_rate = int(cfg["sample_rate_hz"])
    sidecar = read_sidecar(sidecar_path(cfg, row["condition"], row["participant_id"]))
    if sidecar is None:
        return False, "no sidecar"
    if sidecar.get("generation_fingerprint") != expected_fingerprint:
        return False, "fingerprint differs"
    if (sidecar.get("participant_id") != row["participant_id"]
            or sidecar.get("condition") != row["condition"]):
        return False, "sidecar identity mismatch"

    ok, why = wav_is_valid(resolve(row["synthetic_full_path"]), sample_rate,
                           row["original_num_samples"])
    if not ok:
        return False, f"FULL {why}"
    if int(sidecar.get("n_chunks", -1)) != len(chunk_specs):
        return False, "chunk count differs"
    if int(sidecar.get("n_sil_chunks", -1)) != len(sil_chunk_specs):
        return False, "SIL chunk count differs"
    for spec in chunk_specs:
        ok, why = wav_is_valid(resolve(spec["output_chunk_path"]), sample_rate,
                               spec["n_samples"], check_finite=False)
        if not ok:
            return False, f"PAT {spec['segment_id']} {why}"
    for spec in sil_chunk_specs:
        ok, why = wav_is_valid(resolve(spec["output_chunk_path"]), sample_rate,
                               spec["n_samples"], check_finite=False)
        if not ok:
            return False, f"SIL {spec['segment_id']} {why}"
    return True, "current"


def synthetic_config_hash(cfg):
    blocks = cfg["fingerprint"].get("config_blocks", [])
    return stable_digest({name: cfg[name] for name in blocks})


NOISE_FAMILY_BY_DISTORTION = {"snr_additive": "white", "snr_real_noise": "real_musan"}
REVERB_FAMILY_BY_DISTORTION = {"reverb": "simulated", "reverb_real_rir": "real_measured"}


def build_fingerprint(cfg, row, config_hash, source_sha, region, rirs, chunk_specs,
                      sil_chunk_specs):
    sample_rate = int(cfg["sample_rate_hz"])
    distortion = row["distortion"]
    is_snr = distortion in NOISE_FAMILY_BY_DISTORTION
    is_real_reverb = distortion == "reverb_real_rir"
    meta = rirs.get(row["condition"], {})

    noise_family_cfg = (cfg["noise"]["families"][NOISE_FAMILY_BY_DISTORTION[distortion]]
                        if is_snr else None)
    reverb_family_cfg = (cfg["reverb"]["families"][REVERB_FAMILY_BY_DISTORTION[distortion]]
                         if not is_snr else None)

    components = {
        "generator_version": int(cfg["fingerprint"]["generator_version"]),
        "synthetic_config_hash": config_hash,
        "participant_id": row["participant_id"],
        "condition": row["condition"],
        "distortion": distortion,
        "strength": row["strength"],
        "source_sha256": source_sha,
        "source_num_samples": int(row["original_num_samples"]),
        "sample_rate_hz": sample_rate,
        "noise_type": noise_family_cfg["noise_type"] if is_snr else None,
        "noise_seed": int(row["noise_seed"]) if distortion == "snr_additive" else None,
        "noise_source_sha256": (str(row["noise_source_sha256"])
                                if distortion == "snr_real_noise" else None),
        "target_snr_db": float(row["target_snr_db"]) if is_snr else None,
        "snr_region_signature": interval_signature(region) if is_snr else None,
        "target_t60_sec": None if is_snr else float(meta["target_t60_sec"]),
        "requested_t60_sec": (None if is_snr or is_real_reverb
                              else float(meta["requested_t60_sec"])),
        "calibrated_absorption": (None if is_snr or is_real_reverb
                                  else float(meta["absorption"])),
        "measured_t60_sec": None if is_snr else float(meta["measured_t60_sec"]),
        "rir_id": None if is_snr else meta["rir_id"],
        "rir_direct_path_samples": None if is_snr else int(meta["direct_path_samples"]),
        "alignment": None if is_snr else reverb_family_cfg["alignment"],
        "pat_boundary_signature": boundary_signature(chunk_specs),
        "sil_boundary_signature": boundary_signature(sil_chunk_specs),
    }
    components["room_geometry"] = None
    if not is_snr and not is_real_reverb:
        room = reverb_family_cfg["room"]
        components["room_geometry"] = [
            room["dimensions"], room["source_position"], room["microphone_position"]]

    order = list(cfg["fingerprint"]["components"])
    return generation_fingerprint(components, order), components


def generate_condition(cfg, row, x, noise_state, region, rirs, chunk_specs,
                       sil_chunk_specs, fingerprint, components):
    sample_rate = int(cfg["sample_rate_hz"])
    amplitude = cfg["amplitude"]
    distortion = row["distortion"]
    n_samples = int(row["original_num_samples"])

    full_out = resolve(row["synthetic_full_path"])
    record = {
        "participant_id": row["participant_id"],
        "partition": row["partition"],
        "condition": row["condition"],
        "distortion": distortion,
        "strength": row["strength"],
        "original_full_path": row["original_full_path"],
        "synthetic_full_path": row["synthetic_full_path"],
        "target_snr_db": "NA", "snr_alpha": "NA", "snr_region_sec": "NA",
        "noise_id": "NA", "noise_source": "NA", "noise_offset": "NA", "noise_seed": "NA",
        "noise_source_path": "NA", "noise_source_sha256": "NA", "noise_human_approved": "NA",
        "target_t60_sec": "NA", "measured_t60_sec": "NA", "rir_id": "NA",
        "rir_direct_path_samples": "NA",
        "original_num_samples": n_samples,
        "synthetic_num_samples": "NA",
        "sample_rate_hz": sample_rate,
        "peak_before_guard": "NA", "clip_guard_scale": "NA",
        "generation_fingerprint": fingerprint,
        "status": "pending",
    }

    if distortion in NOISE_FAMILY_BY_DISTORTION:
        state = noise_state[distortion]
        alpha = snr_alpha(gather_region(x, region), gather_region(state["array"], region),
                          float(row["target_snr_db"]))
        y = apply_additive_noise(x, state["array"], alpha)
        record.update({
            "target_snr_db": float(row["target_snr_db"]),
            "snr_alpha": alpha,
            "snr_region_sec": region_duration_sec(region, sample_rate),
            "noise_id": state["id"],
            "noise_source": state["source"],
            "noise_offset": state["offset"],
            "noise_seed": (int(state["seed_int"]) if state["seed_int"] != "NA" else "NA"),
            "noise_source_path": state.get("source_path", "NA"),
            "noise_source_sha256": state.get("source_sha256", "NA"),
            "noise_human_approved": state.get("human_approved", "NA"),
        })
    elif distortion in REVERB_FAMILY_BY_DISTORTION:
        meta = rirs[row["condition"]]
        y = apply_reverb(x, meta["rir"], meta["direct_path_samples"])
        record.update({
            "target_t60_sec": float(meta["target_t60_sec"]),
            "measured_t60_sec": float(meta["measured_t60_sec"]),
            "rir_id": meta["rir_id"],
            "rir_direct_path_samples": int(meta["direct_path_samples"]),
        })
    else:
        die(f"unknown distortion {distortion!r}")

    assert_finite(y, f"{row['participant_id']} {row['condition']}")
    if y.size != n_samples:
        die(f"{row['participant_id']} {row['condition']}: produced {y.size} samples, "
            f"original has {n_samples}. Section 8 forbids any duration change.")
    y, peak, scale = clip_guard(y, float(amplitude["peak_limit"]),
                                bool(amplitude.get("prevent_clipping", True)))
    record["peak_before_guard"] = peak
    record["clip_guard_scale"] = scale
    record["synthetic_num_samples"] = int(y.size)

    write_wav(cfg, full_out, y, sample_rate, expected_samples=n_samples)

    pat_dir = resolve(row["synthetic_pat_dir"])
    if cfg["output"].get("rebuild_policy", "clean_rebuild") == "clean_rebuild" \
            and pat_dir.exists():
        shutil.rmtree(pat_dir)
    pat_dir.mkdir(parents=True, exist_ok=True)

    segments = []
    for spec in chunk_specs:
        start, end = spec["start_sample"], spec["end_sample"]
        chunk = y[start:end]
        if chunk.size != spec["n_samples"]:
            die(f"{spec['segment_id']}: cut {chunk.size} samples, manifest says "
                f"{spec['n_samples']}")
        write_wav(cfg, resolve(spec["output_chunk_path"]), chunk, sample_rate,
                  expected_samples=spec["n_samples"])
        segments.append({**spec,
                         "participant_id": row["participant_id"],
                         "partition": row["partition"],
                         "condition": row["condition"],
                         "distortion": distortion,
                         "strength": row["strength"],
                         "stream": "PAT",
                         "source_full_path": row["synthetic_full_path"],
                         "status": "ok"})

    sil_dir = resolve(row["synthetic_sil_dir"])
    if cfg["output"].get("rebuild_policy", "clean_rebuild") == "clean_rebuild" \
            and sil_dir.exists():
        shutil.rmtree(sil_dir)
    sil_dir.mkdir(parents=True, exist_ok=True)

    for spec in sil_chunk_specs:
        start, end = spec["start_sample"], spec["end_sample"]
        chunk = y[start:end]
        if chunk.size != spec["n_samples"]:
            die(f"{spec['segment_id']}: cut {chunk.size} samples, manifest says "
                f"{spec['n_samples']}")
        write_wav(cfg, resolve(spec["output_chunk_path"]), chunk, sample_rate,
                  expected_samples=spec["n_samples"])
        segments.append({**spec,
                         "participant_id": row["participant_id"],
                         "partition": row["partition"],
                         "condition": row["condition"],
                         "distortion": distortion,
                         "strength": row["strength"],
                         "stream": "SIL",
                         "source_full_path": row["synthetic_full_path"],
                         "status": "ok"})

    write_sidecar(sidecar_path(cfg, row["condition"], row["participant_id"]), {
        "participant_id": row["participant_id"],
        "condition": row["condition"],
        "generation_fingerprint": fingerprint,
        "components": components,
        "n_chunks": len(chunk_specs),
        "n_sil_chunks": len(sil_chunk_specs),
        "n_samples": int(y.size),
        "sample_rate_hz": sample_rate,
        "peak_before_guard": peak,
        "clip_guard_scale": scale,
        "written_at": datetime.now().isoformat(timespec="seconds"),
    })

    record["status"] = "ok"
    return record, segments


SIL_MANIFEST_COLUMNS = [
    "participant_id", "partition", "source_audio", "chunk_id", "chunk_path",
    "start_sec", "end_sec", "duration_sec", "vad_positive", "segment_label",
    "sample_rate_hz", "channels", "n_samples",
]


def run(cfg, num_shards, shard):
    sample_rate = int(cfg["sample_rate_hz"])
    index = pd.read_csv(resolve(cfg["outputs"]["generation_index_csv"]))
    pat = pd.read_csv(resolve(cfg["input"]["pat_manifest_csv"]))
    sil_enabled = bool(cfg["streams"].get("SIL", {}).get("enabled", False))
    if sil_enabled:
        sil = pd.read_csv(resolve(cfg["input"]["sil_manifest_csv"]))
    else:
        sil = pd.DataFrame(columns=SIL_MANIFEST_COLUMNS)

    participants = sorted(index["participant_id"].unique())
    mine = participants[shard::num_shards]
    print(f"STEP 6b -- shard {shard}/{num_shards}: {len(mine)} of {len(participants)} "
          f"participants", flush=True)

    rirs = {}
    for condition, meta in json.load(
            open(resolve(cfg["outputs"]["rir_metadata_json"]))).items():
        meta = dict(meta)
        meta["rir"] = np.load(resolve(meta["rir_path"]))
        rirs[condition] = meta
    if rirs:
        print("  RIRs loaded: " + ", ".join(
            f"{c} (measured T60 {m['measured_t60_sec']:.4f} s, "
            f"direct path {m['direct_path_samples']} samples)"
            for c, m in rirs.items()), flush=True)

    pat_by_pid = {pid: g for pid, g in pat.groupby("participant_id", sort=False)}
    sil_by_pid = {pid: g for pid, g in sil.groupby("participant_id", sort=False)}
    resume = cfg["output"].get("resume", "validate_then_skip")

    noise_families = cfg["noise"]["families"]
    white_cfg = noise_families["white"]
    white_base_seed = int(white_cfg.get("seed", cfg["seed"]))

    real_noise_needed = "snr_real_noise" in set(index["distortion"])
    real_noise_cfg = real_noise_full = None
    real_noise_source_path = real_noise_sha256 = None
    if real_noise_needed:
        real_noise_cfg = noise_families["real_musan"]
        real_rows = index[index["distortion"] == "snr_real_noise"]
        real_noise_source_path = real_rows.iloc[0]["noise_source_path"]
        real_noise_sha256 = real_rows.iloc[0]["noise_source_sha256"]
        approved_flags = real_rows["noise_human_approved"].astype(str).unique()
        if list(approved_flags) not in ([], ["True"], ["true"]):
            die("snr_real_noise rows in the generation index are not all "
                "human_approved=True; re-run 01_build_synthetic_index.sh after "
                "approving the MUSAN candidate")
        real_source_paths = real_rows["noise_source_path"].unique()
        if len(real_source_paths) != 1:
            die(f"snr_real_noise rows name {len(real_source_paths)} distinct source "
                f"files ({list(real_source_paths)}); section 12 requires exactly one")

        resolved_source = resolve(real_noise_source_path)
        actual_sha256 = file_sha256(resolved_source)
        if actual_sha256 != real_noise_sha256:
            die(f"noise identity drift: {resolved_source} now hashes to "
                f"{actual_sha256}, but the generation index says {real_noise_sha256}. "
                "The corpus file changed since 01_build_synthetic_index.sh ran; "
                "re-run it before generating.")
        real_noise_full = load_mono_resampled(resolved_source, sample_rate)
        print(f"  real-noise source: {real_noise_source_path} "
              f"({real_noise_full.size} samples @ {sample_rate} Hz), "
              "shared by every participant at offset 0", flush=True)

    audio_rows, segment_rows, failures = [], [], []
    n_regenerated = {}
    config_hash = synthetic_config_hash(cfg)
    print(f"  config hash     : {config_hash[:16]}...  "
          f"generator v{cfg['fingerprint']['generator_version']}", flush=True)
    t0 = time.time()

    for n_done, pid in enumerate(mine, start=1):
        rows = index[index["participant_id"] == pid]
        original = resolve(rows.iloc[0]["original_full_path"])
        source_sha = file_sha256(original)
        x, sr = sf.read(str(original), dtype="float64", always_2d=False)
        if sr != sample_rate:
            die(f"{pid}: {original} is {sr} Hz, expected {sample_rate}")
        if x.ndim != 1:
            die(f"{pid}: {original} is not mono")
        n_samples = int(rows.iloc[0]["original_num_samples"])
        if x.size != n_samples:
            die(f"{pid}: index says {n_samples} samples, file has {x.size}")

        seq_white, seed_white = participant_seed(pid, white_base_seed)
        noise_state = {
            "snr_additive": {
                "array": make_noise(n_samples, seq_white, white_cfg["noise_type"]),
                "seed_int": seed_white,
                "id": white_cfg["noise_id_pattern"].format(
                    participant_id=pid, seed=seed_white),
                "source": f"{white_cfg['source_type']}:{white_cfg['noise_type']}",
                "offset": "NA",
            },
        }
        if real_noise_needed:
            if real_noise_full.size < n_samples:
                die(f"{pid}: FULL recording ({n_samples} samples) exceeds the "
                    f"approved MUSAN source length ({real_noise_full.size} samples). "
                    "Section 12 forbids looping/tiling in the primary experiment -- "
                    "the eligibility screen in 01_build_synthetic_index.sh should "
                    "have rejected a source this short.")
            noise_state["snr_real_noise"] = {
                "array": real_noise_full[:n_samples],
                "seed_int": "NA",
                "id": real_noise_cfg["noise_id_pattern"].format(
                    noise_source_id=Path(real_noise_source_path).stem),
                "source": (f"{real_noise_cfg['source_type']}:"
                          f"{real_noise_cfg['noise_type']}:{real_noise_source_path}"),
                "offset": 0,
                "source_path": real_noise_source_path,
                "source_sha256": real_noise_sha256,
                "human_approved": True,
            }

        group = pat_by_pid.get(pid)
        if group is None:
            die(f"{pid}: no rows in the frozen PAT manifest")
        region = active_speech_intervals(
            zip(group["start_sec"], group["end_sec"]), n_samples, sample_rate)

        sil_group = sil_by_pid.get(pid)

        for row in rows.to_dict("records"):
            state = noise_state.get(row["distortion"])
            if state is not None and state["seed_int"] != "NA" \
                    and int(row["noise_seed"]) != state["seed_int"]:
                die(f"{pid}: index noise_seed {row['noise_seed']} != derived "
                    f"{state['seed_int']} for {row['distortion']}; "
                    "the index and the generator disagree on the seed derivation")
            if state is not None and row["distortion"] == "snr_real_noise" \
                    and str(row["noise_source_sha256"]) != state["source_sha256"]:
                die(f"{pid}: index noise_source_sha256 {row['noise_source_sha256']} != "
                    f"loaded source {state['source_sha256']}; the index and the "
                    "generator disagree on which MUSAN file is approved")

            chunk_specs = []
            for chunk in group.itertuples(index=False):
                start = sec_to_sample(chunk.start_sec, sample_rate)
                end = sec_to_sample(chunk.end_sec, sample_rate)
                chunk_specs.append({
                    "segment_id": chunk.chunk_id,
                    "start_sec": float(chunk.start_sec),
                    "end_sec": float(chunk.end_sec),
                    "duration_sec": float(chunk.duration_sec),
                    "start_sample": start,
                    "end_sample": end,
                    "n_samples": int(chunk.n_samples),
                    "output_chunk_path": rewrite_path(
                        cfg, chunk.chunk_path, row["split"],
                        row["distortion"], row["strength"]),
                })

            sil_chunk_specs = []
            if sil_group is not None:
                for chunk in sil_group.itertuples(index=False):
                    start = sec_to_sample(chunk.start_sec, sample_rate)
                    end = sec_to_sample(chunk.end_sec, sample_rate)
                    sil_chunk_specs.append({
                        "segment_id": chunk.chunk_id,
                        "start_sec": float(chunk.start_sec),
                        "end_sec": float(chunk.end_sec),
                        "duration_sec": float(chunk.duration_sec),
                        "start_sample": start,
                        "end_sample": end,
                        "n_samples": int(chunk.n_samples),
                        "output_chunk_path": rewrite_path(
                            cfg, chunk.chunk_path, row["split"],
                            row["distortion"], row["strength"]),
                    })

            fingerprint, components = build_fingerprint(
                cfg, row, config_hash, source_sha, region, rirs, chunk_specs,
                sil_chunk_specs)

            if resume == "validate_then_skip":
                current, why = outputs_are_current(
                    cfg, row, chunk_specs, sil_chunk_specs, fingerprint)
                if current:
                    record, segments = describe_existing(
                        cfg, row, x, noise_state, region, rirs, chunk_specs,
                        sil_chunk_specs, fingerprint)
                    audio_rows.append(record)
                    segment_rows.extend(segments)
                    continue
                n_regenerated[why] = n_regenerated.get(why, 0) + 1

            try:
                record, segments = generate_condition(
                    cfg, row, x, noise_state, region, rirs, chunk_specs,
                    sil_chunk_specs, fingerprint, components)
            except Exception as exc:  # noqa: BLE001 -- recorded, not swallowed
                failures.append({"participant_id": pid, "condition": row["condition"],
                                 "error": f"{type(exc).__name__}: {exc}"})
                print(f"  FAILED {pid} {row['condition']}: {exc}", flush=True)
                continue
            audio_rows.append(record)
            segment_rows.extend(segments)

        if n_done % 20 == 0 or n_done == len(mine):
            rate = (time.time() - t0) / n_done
            print(f"  {n_done}/{len(mine)} participants  ({rate:.2f} s each, "
                  f"~{rate * (len(mine) - n_done) / 60:.1f} min left)", flush=True)

    if n_regenerated:
        print("\n  regenerated because: " + ", ".join(
            f"{why} x{n}" for why, n in sorted(n_regenerated.items())), flush=True)
    write_shard(cfg, shard, audio_rows, segment_rows, failures, mine, t0, n_regenerated)

    if failures:
        die(f"shard {shard}: {len(failures)} of {len(failures) + len(audio_rows)} "
            f"(participant, condition) pairs failed to generate. "
            f"See results/step6/manifests/failures_shard{shard}.csv")


def describe_existing(cfg, row, x, noise_state, region, rirs, chunk_specs,
                      sil_chunk_specs, fingerprint):
    sample_rate = int(cfg["sample_rate_hz"])
    record, segments = None, []
    full_out = resolve(row["synthetic_full_path"])
    y, _ = sf.read(str(full_out), dtype="float64", always_2d=False)
    peak = float(np.max(np.abs(y))) if y.size else 0.0
    sidecar = read_sidecar(sidecar_path(cfg, row["condition"], row["participant_id"])) or {}

    base = {
        "participant_id": row["participant_id"], "partition": row["partition"],
        "condition": row["condition"], "distortion": row["distortion"],
        "strength": row["strength"],
        "original_full_path": row["original_full_path"],
        "synthetic_full_path": row["synthetic_full_path"],
        "target_snr_db": "NA", "snr_alpha": "NA", "snr_region_sec": "NA",
        "noise_id": "NA", "noise_source": "NA", "noise_offset": "NA", "noise_seed": "NA",
        "noise_source_path": "NA", "noise_source_sha256": "NA", "noise_human_approved": "NA",
        "target_t60_sec": "NA", "measured_t60_sec": "NA", "rir_id": "NA",
        "rir_direct_path_samples": "NA",
        "original_num_samples": int(row["original_num_samples"]),
        "synthetic_num_samples": int(y.size),
        "sample_rate_hz": sample_rate,
        "peak_before_guard": sidecar.get("peak_before_guard", peak),
        "clip_guard_scale": sidecar.get("clip_guard_scale", "NA"),
        "generation_fingerprint": fingerprint,
        "status": "ok_skipped_current",
    }
    if row["distortion"] in NOISE_FAMILY_BY_DISTORTION:
        state = noise_state[row["distortion"]]
        base.update({
            "target_snr_db": float(row["target_snr_db"]),
            "snr_alpha": snr_alpha(gather_region(x, region),
                                   gather_region(state["array"], region),
                                   float(row["target_snr_db"])),
            "snr_region_sec": region_duration_sec(region, sample_rate),
            "noise_id": state["id"], "noise_source": state["source"],
            "noise_offset": state["offset"],
            "noise_seed": (int(state["seed_int"]) if state["seed_int"] != "NA" else "NA"),
            "noise_source_path": state.get("source_path", "NA"),
            "noise_source_sha256": state.get("source_sha256", "NA"),
            "noise_human_approved": state.get("human_approved", "NA"),
        })
    else:
        meta = rirs[row["condition"]]
        base.update({
            "target_t60_sec": float(meta["target_t60_sec"]),
            "measured_t60_sec": float(meta["measured_t60_sec"]),
            "rir_id": meta["rir_id"],
            "rir_direct_path_samples": int(meta["direct_path_samples"]),
        })
    record = base
    for spec in chunk_specs:
        segments.append({**spec,
                         "participant_id": row["participant_id"],
                         "partition": row["partition"],
                         "condition": row["condition"],
                         "distortion": row["distortion"],
                         "strength": row["strength"],
                         "stream": "PAT",
                         "source_full_path": row["synthetic_full_path"],
                         "status": "ok_skipped_current"})
    for spec in sil_chunk_specs:
        segments.append({**spec,
                         "participant_id": row["participant_id"],
                         "partition": row["partition"],
                         "condition": row["condition"],
                         "distortion": row["distortion"],
                         "strength": row["strength"],
                         "stream": "SIL",
                         "source_full_path": row["synthetic_full_path"],
                         "status": "ok_skipped_current"})
    return record, segments


def write_shard(cfg, shard, audio_rows, segment_rows, failures, participants, t0,
                n_regenerated=None):
    shard_dir = resolve(cfg["outputs"]["shard_dir"])
    shard_dir.mkdir(parents=True, exist_ok=True)

    audio_out = resolve(cfg["outputs"]["shard_audio_manifest_pattern"].format(shard=shard))
    seg_out = resolve(cfg["outputs"]["shard_segment_manifest_pattern"].format(shard=shard))
    pd.DataFrame(audio_rows).to_csv(audio_out, index=False)
    pd.DataFrame(segment_rows).to_csv(seg_out, index=False)

    meta = {
        "step": "6b", "shard": shard,
        "generated_at": datetime.now().isoformat(timespec="seconds"),
        "n_participants": len(participants),
        "n_audio_rows": len(audio_rows),
        "n_segment_rows": len(segment_rows),
        "n_failures": len(failures),
        "n_skipped_current": sum(1 for r in audio_rows
                                 if r.get("status") == "ok_skipped_current"),
        "regenerated_reasons": n_regenerated or {},
        "generator_version": int(cfg["fingerprint"]["generator_version"]),
        "synthetic_config_hash": synthetic_config_hash(cfg),
        "atomic_writes": bool(cfg["output"].get("atomic_writes", True)),
        "elapsed_sec": round(time.time() - t0, 1),
        "device": "cpu",
        "vad_rerun": False,
        "segmentation_recomputed": False,
    }
    with open(resolve(cfg["outputs"]["shard_metadata_pattern"].format(shard=shard)), "w") as f:
        json.dump(meta, f, indent=2)

    print(f"\n  wrote {len(audio_rows)} audio rows, {len(segment_rows)} segment rows")
    if failures:
        fail_out = shard_dir / f"failures_shard{shard}.csv"
        pd.DataFrame(failures).to_csv(fail_out, index=False)
        print(f"  {len(failures)} FAILURES -> {fail_out}")
    print(f"  elapsed {meta['elapsed_sec']} s")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step6_synthetic.yaml")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    if not 0 <= args.shard < args.num_shards:
        die(f"shard {args.shard} out of range for {args.num_shards} shards")
    cfg = load_config(resolve(args.config))
    cfg["_config_path"] = args.config
    run(cfg, args.num_shards, args.shard)


if __name__ == "__main__":
    main()
