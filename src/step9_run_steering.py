#!/usr/bin/env python3
import argparse
import hashlib
import os
import platform
import resource
import sys
import time
from pathlib import Path

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")

import numpy as np
import pandas as pd
import soundfile as sf
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import (alpha_band_of, analysis_role_of,                     # noqa: E402
                            apply_controls_on, apply_exp_control,
                            estimate_direction, estimate_scale, fail,
                            git_commit, layer_candidates, load_config,
                            load_layer_embedding, resolve, sha256_of,
                            write_json)
from step4_pooling import (WHISPER_MAX_ENCODER_FRAMES,                          # noqa: E402
                           WHISPER_MAX_MEL_FRAMES, n_valid_frames,
                           window_spans)

STAGE = "c"


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def select_device(requested):
    if requested == "auto":
        dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if dev.type == "cpu":
            print("WARNING: no GPU visible -- falling back to CPU. This step is "
                  "neural-network inference over ~1600 variants per participant and "
                  "will be far slower (CLAUDE.md: always take the GPU).",
                  file=sys.stderr)
        return dev
    return torch.device(requested)


def state_dict_fingerprint(model):
    h = hashlib.sha256()
    sd = model.state_dict()
    for name in sorted(sd.keys()):
        h.update(name.encode())
        h.update(sd[name].detach().cpu().numpy().tobytes())
    return h.hexdigest()


def load_frozen_model(feat_cfg, device):
    mcfg = feat_cfg["model"]
    family = mcfg.get("family", "wav2vec2_style")
    token_path = resolve(mcfg["token_path"])
    token = token_path.read_text().strip() if token_path.exists() else None

    from transformers import AutoConfig
    import transformers as tfm

    conf = AutoConfig.from_pretrained(mcfg["hf_id"], token=token)

    if family == "whisper":
        processor = getattr(tfm, mcfg["processor_class"]).from_pretrained(
            mcfg["hf_id"], token=token)
        full_model = getattr(tfm, mcfg["model_class"]).from_pretrained(
            mcfg["hf_id"], token=token).to(device)
        model = full_model.encoder
        do_stable_layer_norm = None
    else:
        processor = getattr(tfm, mcfg["processor_class"]).from_pretrained(
            mcfg["hf_id"], token=token,
            do_normalize=bool(feat_cfg["audio"]["normalize_input"]))
        model = getattr(tfm, mcfg["model_class"]).from_pretrained(
            mcfg["hf_id"], token=token).to(device)
        do_stable_layer_norm = bool(conf.do_stable_layer_norm)

    model.eval()
    for p in model.parameters():
        p.requires_grad_(False)
    if model.training:
        die("model is in training mode after .eval()")
    if any(p.requires_grad for p in model.parameters()):
        die("model has parameters with requires_grad=True")

    encoder_class = type(model).__name__ if family == "whisper" else type(model.encoder).__name__
    n_blocks = len(model.layers) if family == "whisper" else len(model.encoder.layers)
    revision = getattr(model, "_commit_hash", None) or getattr(conf, "_commit_hash", None) \
        or "unpinned"

    return model, processor, {
        "hf_id": mcfg["hf_id"],
        "family": family,
        "hubert_revision": str(revision),
        "encoder_class": encoder_class,
        "n_blocks": n_blocks,
        "do_stable_layer_norm": do_stable_layer_norm,
        "transformers_version": tfm.__version__,
        "torch_version": torch.__version__,
    }


def encoder_layers_of(model, family):
    return model.layers if family == "whisper" else model.encoder.layers


def wavlm_position_bias(layers, hidden):
    bsz, tgt_len, _ = hidden.shape
    attn0 = layers[0].attention
    pb = attn0.compute_bias(tgt_len, tgt_len)
    return pb.unsqueeze(0).repeat(bsz, 1, 1, 1).view(bsz * attn0.num_heads, tgt_len, tgt_len)


def run_block(block, hidden, family, position_bias=None):
    if family == "whisper":
        out = block(hidden, attention_mask=None, layer_head_mask=None)
    elif family == "wavlm":
        out = block(hidden, attention_mask=None, position_bias=position_bias)
    else:
        out = block(hidden, attention_mask=None)
    return out[0] if isinstance(out, (tuple, list)) else out


def replay_blocks(model, layer_k, readout_layer, hidden, family, do_stable_layer_norm=None):
    layers = encoder_layers_of(model, family)
    position_bias = wavlm_position_bias(layers, hidden) if family == "wavlm" else None
    steered = hidden
    for block_idx in range(layer_k, readout_layer):
        steered = run_block(layers[block_idx], steered, family, position_bias=position_bias)
    if readout_layer == len(layers):
        if family == "whisper":
            steered = model.layer_norm(steered)
        elif do_stable_layer_norm:
            steered = model.encoder.layer_norm(steered)
    return steered


class VariantAccumulator:

    def __init__(self, n_variants, hidden_dim, dtype=np.float64):
        self.frame_sum = np.zeros((n_variants, hidden_dim), dtype=dtype)
        self.sum_sq_norm = np.zeros((n_variants,), dtype=dtype)
        self.frame_count = 0

    def add(self, batch_readout, n_frames):
        arr = batch_readout.to(torch.float64).cpu().numpy()
        self.frame_sum += arr.sum(axis=1)
        self.sum_sq_norm += (arr ** 2).sum(axis=(1, 2))
        self.frame_count += int(n_frames)

    def pooled(self, dtype=np.float32):
        if self.frame_count == 0:
            raise ValueError("no frames accumulated")
        return (self.frame_sum / self.frame_count).astype(dtype)

    def frobenius_norm(self):
        return np.sqrt(self.sum_sq_norm)


def load_windows(wav_paths_and_meta, feat_cfg):
    family = feat_cfg["model"].get("family", "wav2vec2_style")
    sr = int(feat_cfg["audio"]["target_sample_rate_hz"])
    chunk_len = max(1, int(float(feat_cfg["windowing"]["chunk_seconds"]) * sr))
    overlap = int(float(feat_cfg["windowing"]["overlap_seconds"]) * sr)

    for row in wav_paths_and_meta:
        audio, seg_sr = sf.read(resolve(row["wav_path"]), dtype="float32", always_2d=False)
        if seg_sr != sr:
            raise RuntimeError(f"{row['wav_path']}: sample rate {seg_sr} != {sr}")
        if audio.ndim != 1:
            raise RuntimeError(f"{row['wav_path']}: expected mono, got shape {audio.shape}")
        if not np.isfinite(audio).all():
            raise RuntimeError(f"{row['wav_path']}: non-finite samples")
        for start, end in window_spans(len(audio), chunk_len, overlap):
            window = audio[start:end]
            if n_valid_frames(len(window), family) == 0:
                continue
            yield window


def process_participant(model, processor, device, windows, layer_ks, readout_layer,
                        variant_vectors_by_k, variant_batch_size, feat_cfg,
                        do_stable_layer_norm=None):
    family = feat_cfg["model"].get("family", "wav2vec2_style")
    sr = int(feat_cfg["audio"]["target_sample_rate_hz"])
    D = next(iter(variant_vectors_by_k.values())).shape[1]
    steer_t_by_k = {lk: torch.tensor(v, dtype=torch.float32, device=device)
                    for lk, v in variant_vectors_by_k.items()}
    n_variants_by_k = {lk: v.shape[0] for lk, v in variant_vectors_by_k.items()}

    base_acc_readout = VariantAccumulator(1, D)
    base_acc_k = {lk: VariantAccumulator(1, D) for lk in layer_ks}
    var_acc = {lk: VariantAccumulator(n_variants_by_k[lk], D) for lk in layer_ks}

    n_windows = 0
    with torch.inference_mode():
        for window in windows:
            if family == "whisper":
                inputs = processor(window, sampling_rate=sr, return_tensors="pt")
                input_features = inputs["input_features"]
                if input_features.shape[-1] != WHISPER_MAX_MEL_FRAMES:
                    raise RuntimeError(
                        f"processor returned {input_features.shape[-1]} mel frames, "
                        f"WhisperEncoder requires exactly {WHISPER_MAX_MEL_FRAMES}")
                hidden = model(input_features.to(device),
                              output_hidden_states=True).hidden_states
                if any(h.shape[1] != WHISPER_MAX_ENCODER_FRAMES for h in hidden):
                    raise RuntimeError("hidden states disagree on the time axis")
                n_frames = n_valid_frames(len(window), family)
            else:
                inputs = processor(window, sampling_rate=sr, return_tensors="pt")
                input_values = inputs["input_values"]
                if input_values.shape[-1] != len(window):
                    raise RuntimeError(
                        f"processor returned {input_values.shape[-1]} samples for a "
                        f"{len(window)}-sample window -- padding must never reach the model")
                hidden = model(input_values.to(device),
                              output_hidden_states=True).hidden_states
                n_frames = hidden[0].shape[1]
                if any(h.shape[1] != n_frames for h in hidden):
                    raise RuntimeError("hidden states disagree on the time axis")

            H_readout_base_full = hidden[readout_layer]
            H_readout_base = (H_readout_base_full[:, :n_frames]
                              if family == "whisper" else H_readout_base_full)
            base_acc_readout.add(H_readout_base, n_frames)

            for lk in layer_ks:
                H_k_full = hidden[lk]
                H_k_valid = H_k_full[:, :n_frames] if family == "whisper" else H_k_full
                base_acc_k[lk].add(H_k_valid, n_frames)

                n_variants = n_variants_by_k[lk]
                steer_t = steer_t_by_k[lk]
                for lo in range(0, n_variants, variant_batch_size):
                    hi = min(lo + variant_batch_size, n_variants)
                    b = hi - lo
                    if family == "whisper":
                        perturbed_full = H_k_full.expand(b, -1, -1).clone()
                        perturbed_full[:, :n_frames] += steer_t[lo:hi].unsqueeze(1)
                        steered_full = replay_blocks(model, lk, readout_layer,
                                                     perturbed_full, family,
                                                     do_stable_layer_norm=do_stable_layer_norm)
                        steered = steered_full[:, :n_frames]
                    else:
                        perturbed = H_k_full.expand(b, -1, -1) + steer_t[lo:hi].unsqueeze(1)
                        steered = replay_blocks(model, lk, readout_layer, perturbed, family,
                                                 do_stable_layer_norm=do_stable_layer_norm)
                    var_acc[lk].frame_sum[lo:hi] += (
                        steered.to(torch.float64).sum(dim=1).cpu().numpy())
                    var_acc[lk].sum_sq_norm[lo:hi] += (
                        (steered.to(torch.float64) ** 2).sum(dim=(1, 2)).cpu().numpy())
                var_acc[lk].frame_count += int(n_frames)
            n_windows += 1

    if n_windows == 0:
        raise RuntimeError("participant produced no usable windows")

    pooled_br = base_acc_readout.pooled()[0]
    frob_br = base_acc_readout.frobenius_norm()[0]
    return {
        lk: {
            "pooled_baseline_k": base_acc_k[lk].pooled()[0],
            "pooled_baseline_readout": pooled_br,
            "frob_baseline_k": base_acc_k[lk].frobenius_norm()[0],
            "frob_baseline_readout": frob_br,
            "pooled_variants": var_acc[lk].pooled(),
            "frob_variants": var_acc[lk].frobenius_norm(),
            "n_windows": n_windows,
            "n_frames": var_acc[lk].frame_count,
        } for lk in layer_ks
    }


def build_variant_plan(cfg, directions_by_condition):
    st, ctrl = cfg["steering"], cfg["controls"]
    alphas = [float(a) for a in st["alphas"]]
    rand_enabled = bool(ctrl["random_direction"].get("enabled", True))
    shuf_enabled = bool(ctrl["shuffled_nuisance"].get("enabled", True))
    orth_cfg = ctrl.get("random_orthogonal", {})
    orth_enabled = bool(orth_cfg.get("enabled", False))
    rand_alphas = [float(a) for a in ctrl["random_direction"]["alphas"]] if rand_enabled else []
    shuf_alphas = [float(a) for a in ctrl["shuffled_nuisance"]["alphas"]] if shuf_enabled else []
    orth_alphas = [float(a) for a in orth_cfg["alphas"]] if orth_enabled else []
    rand_seed = int(ctrl["random_direction"]["seed"]) if rand_enabled else np.nan
    shuf_seed = int(ctrl["shuffled_nuisance"]["seed"]) if shuf_enabled else np.nan
    orth_seed = int(orth_cfg["seed"]) if orth_enabled else np.nan

    rows, vectors = [], []
    for condition, d in directions_by_condition.items():
        u, s = d["u"], float(d["s_k"])
        for alpha in alphas:
            rows.append({"condition": condition, "direction_source": "nuisance",
                        "direction_draw": np.nan, "direction_seed": np.nan,
                        "alpha": alpha, "s_k": s})
            vectors.append(alpha * s * u)
        if rand_enabled:
            R = d["random_directions"]
            for draw in range(R.shape[0]):
                for alpha in rand_alphas:
                    rows.append({"condition": condition, "direction_source": "random",
                                "direction_draw": draw, "direction_seed": rand_seed,
                                "alpha": alpha, "s_k": s})
                    vectors.append(alpha * s * R[draw])
        if shuf_enabled:
            S = d["shuffled_directions"]
            for draw in range(S.shape[0]):
                for alpha in shuf_alphas:
                    rows.append({"condition": condition, "direction_source": "shuffled",
                                "direction_draw": draw, "direction_seed": shuf_seed,
                                "alpha": alpha, "s_k": s})
                    vectors.append(alpha * s * S[draw])
        if orth_enabled:
            RO = d["random_orthogonal_directions"]
            for draw in range(RO.shape[0]):
                for alpha in orth_alphas:
                    rows.append({"condition": condition, "direction_source": "random_orthogonal",
                                "direction_draw": draw, "direction_seed": orth_seed,
                                "alpha": alpha, "s_k": s})
                    vectors.append(alpha * s * RO[draw])

    plan = pd.DataFrame(rows)
    V = np.stack(vectors).astype(np.float32) if vectors else np.zeros((0, 0), np.float32)
    return plan, V


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    ap.add_argument("--shard", type=int, required=True,
                    help="shard id 0..sharding.expected_units-1, matching the "
                        "'shard' column 9a wrote into every index table")
    args = ap.parse_args()

    t0 = time.time()
    cfg = apply_controls_on(apply_exp_control(load_config(resolve(args.config))))
    out, st, dcfg, ctrl, qc = (cfg["outputs"], cfg["steering"], cfg["direction"],
                              cfg["controls"], cfg["qc"])
    part, comp, det = cfg["partition"], cfg["compute"], cfg["determinism"]
    k, readout_layer = int(st["layer_k"]), int(st["readout_layer"])
    layers = layer_candidates(cfg)
    if layers != [k]:
        print(f"[layer sweep] steering from layers {layers} (primary = {k}); readout "
              f"stays at layer {readout_layer} for every one of them")
    conditions = list(dcfg["conditions"])
    ref_condition = dcfg["reference_condition"]

    torch.manual_seed(int(det["seed"]))
    np.random.seed(int(det["seed"]))
    torch.use_deterministic_algorithms(bool(det.get("torch_deterministic", True)),
                                      warn_only=True)

    steering_index = read_csv(out["steering_index_csv"], "9a")
    segment_index = read_csv(out["segment_index_csv"], "9a")
    displacement_index = read_csv(out["displacement_index_csv"], "9a")
    readout_index = read_csv(out["readout_index_csv"], "9a")

    for table, name in ((steering_index, "steering index"),
                       (segment_index, "segment index"),
                       (displacement_index, "displacement index"),
                       (readout_index, "readout index")):
        if "partition" in table.columns and (table["partition"] == part["forbidden"]).any():
            die(f"{name} contains {part['forbidden']} rows -- refusing to touch them")

    unit = steering_index[steering_index["shard"] == args.shard].copy()
    if unit.empty:
        die(f"shard {args.shard} has no rows in {out['steering_index_csv']}")
    streams_here = sorted(unit["stream"].unique())
    folds_here = sorted(unit["outer_fold"].unique())
    if len(streams_here) != 1 or len(folds_here) != 1:
        die(f"shard {args.shard} spans stream(s) {streams_here} and fold(s) {folds_here}; "
            f"a shard must be exactly one (stream, outer_fold) unit")
    stream, fold = streams_here[0], int(folds_here[0])
    participants = sorted(unit["participant_id"])
    print(f"[shard {args.shard}] {stream} / outer_fold {fold} -- {len(participants)} "
          f"outer-test participants")

    rmodel = readout_index[(readout_index["stream"] == stream)
                           & (readout_index["outer_fold"] == fold)]
    if len(rmodel) != 1:
        die(f"{len(rmodel)} readout row(s) for {stream}/fold {fold}, expected 1")
    rmodel = rmodel.iloc[0]

    disp = displacement_index[(displacement_index["stream"] == stream)].copy()
    seg = segment_index[(segment_index["stream"] == stream)
                        & (segment_index["shard"] == args.shard)].copy()
    if seg.empty:
        die(f"no ORIGINAL segments for {stream}/fold {fold} in the segment index")

    directions_by_condition_by_k, same_layer_by_condition = {}, {}
    for lk in layers:
        directions_by_condition_by_k[lk] = {}
        for condition in conditions:
            npz_path = Path(str(resolve(out["directions_pattern"])).format(
                stream=stream, outer_fold=fold, condition=condition, k=lk))
            if not npz_path.exists():
                die(f"{npz_path} not found -- run 9b first")
            with np.load(npz_path, allow_pickle=False) as z:
                u = z["u"].astype(np.float64)
                s_k = float(z["s_k"])
                R = z["random_directions"].astype(np.float64)
                S = z["shuffled_directions"].astype(np.float64)
                train_ids = [str(p) for p in z["train_participant_ids"]]
                if bool(ctrl.get("random_orthogonal", {}).get("enabled", False)):
                    if "random_orthogonal_directions" not in z.files:
                        die(f"{npz_path}: controls.random_orthogonal.enabled is true but "
                            f"this file has no random_orthogonal_directions -- re-run 9b")
                    RO = z["random_orthogonal_directions"].astype(np.float64)
                else:
                    RO = np.zeros((0, u.shape[0]))
            if abs(float(np.linalg.norm(u)) - 1.0) > float(dcfg["unit_norm_atol"]):
                die(f"{npz_path}: ||u|| is not 1")
            directions_by_condition_by_k[lk][condition] = {
                "u": u, "s_k": s_k, "random_directions": R, "shuffled_directions": S,
                "random_orthogonal_directions": RO,
                "train_ids": train_ids,
            }

            if lk == k and condition not in same_layer_by_condition:
                rows = disp[(disp["condition"] == condition) & (disp["steering_layer"] == k)
                           & (disp["participant_id"].isin(train_ids))]
                if len(rows) != len(train_ids):
                    die(f"{condition}: {len(rows)} displacement rows for {len(train_ids)} "
                        f"outer-train ids -- 9a/9b disagree on who is outer-train")
                H_ref = np.stack([load_layer_embedding(p, readout_layer, cfg, STAGE)
                                  for p in rows["reference_feature_path"]]).astype(np.float64)
                H_int = np.stack([load_layer_embedding(p, readout_layer, cfg, STAGE)
                                  for p in rows["intervened_feature_path"]]).astype(np.float64)
                D_readout = H_int - H_ref
                u12, _ = estimate_direction(D_readout, cfg, STAGE)
                s12, _ = estimate_scale(D_readout, u12, cfg, STAGE)
                same_layer_by_condition[condition] = {"u": u12, "s_k": s12}

    rand_desc = (f"{ctrl['random_direction']['n_draws']}x"
                f"{len(ctrl['random_direction']['alphas'])} random"
                if ctrl["random_direction"].get("enabled", True) else "random DISABLED")
    shuf_desc = (f"{ctrl['shuffled_nuisance']['n_permutations']}x"
                f"{len(ctrl['shuffled_nuisance']['alphas'])} shuffled"
                if ctrl["shuffled_nuisance"].get("enabled", True) else "shuffled DISABLED")
    orth_ctrl_cfg = ctrl.get("random_orthogonal", {})
    orth_desc = (f"{orth_ctrl_cfg['n_draws']}x{len(orth_ctrl_cfg['alphas'])} random_orthogonal"
                if orth_ctrl_cfg.get("enabled", False) else "random_orthogonal DISABLED")
    plan_by_k, V_by_k = {}, {}
    for lk in layers:
        plan_by_k[lk], V_by_k[lk] = build_variant_plan(cfg, directions_by_condition_by_k[lk])
        n_variants_lk = V_by_k[lk].shape[0]
        print(f"[plan]  layer {lk}: {n_variants_lk} real steering variants per participant "
              f"({len(conditions)} conditions x [{len(st['alphas'])} nuisance alphas + "
              f"{rand_desc} + {shuf_desc} + {orth_desc}])")

    feat_cfg = load_config(resolve(cfg["input"]["features_config"]))
    device = select_device(comp["device"])
    model, processor, model_meta = load_frozen_model(feat_cfg, device)
    fp_before = state_dict_fingerprint(model)
    print(f"[model] {model_meta['hf_id']} on {device} -- {model_meta['encoder_class']}, "
          f"{model_meta['n_blocks']} blocks, do_stable_layer_norm="
          f"{model_meta['do_stable_layer_norm']}")

    for lk in layers:
        if not (lk < readout_layer <= model_meta["n_blocks"]):
            die(f"layer policy violated at runtime: layer_k={lk}, readout={readout_layer}, "
                f"n_blocks={model_meta['n_blocks']}")

    variant_batch_size = int(comp["variant_batch_size"])
    zero_atol, zero_rtol = float(ctrl["zero_steering"]["atol"]), float(ctrl["zero_steering"]["rtol"])
    flag_thresh = float(qc["hidden_state_magnitude"]["flag_relative_perturbation_above"])

    qc_rows, pooled_rows, row_id_ctr = [], [], 0
    for pi, pid in enumerate(participants):
        prow = unit[unit["participant_id"] == pid].iloc[0]
        pseg = seg[seg["participant_id"] == pid].sort_values("segment_id")
        if pseg.empty:
            die(f"{pid}: no ORIGINAL windows found for this shard")

        windows = list(load_windows(pseg.to_dict("records"), feat_cfg))
        results_by_k = process_participant(model, processor, device, iter(windows),
                                           layers, readout_layer, V_by_k,
                                           variant_batch_size, feat_cfg,
                                           do_stable_layer_norm=model_meta["do_stable_layer_norm"])

        last_zero_steering_ok, last_total_frames, last_n_windows = None, None, None
        for lk in layers:
            result = results_by_k[lk]
            plan = plan_by_k[lk]
            directions_by_condition = directions_by_condition_by_k[lk]

            cached_readout = load_layer_embedding(prow["reference_feature_path"],
                                                 readout_layer, cfg, STAGE)
            cached_k = load_layer_embedding(prow["reference_feature_path"], lk, cfg, STAGE)
            zero_ok_readout = np.allclose(result["pooled_baseline_readout"], cached_readout,
                                          atol=zero_atol, rtol=zero_rtol)
            zero_ok_k = np.allclose(result["pooled_baseline_k"], cached_k,
                                    atol=zero_atol, rtol=zero_rtol)
            zero_steering_ok = bool(zero_ok_readout and zero_ok_k)
            if not zero_steering_ok:
                print(f"  [WARN] {pid}/layer {lk}: zero-steering replay does NOT reproduce "
                      f"the cached Step 4 features (readout ok={zero_ok_readout}, "
                      f"k ok={zero_ok_k}). Section 12 of mcp/step9.md: this participant's "
                      f"steering results at this layer are not trustworthy until this is "
                      f"debugged.", file=sys.stderr)

            pooled_bk, pooled_br = result["pooled_baseline_k"], result["pooled_baseline_readout"]
            frob_bk, frob_br = result["frob_baseline_k"], result["frob_baseline_readout"]
            total_frames = result["n_frames"]
            last_zero_steering_ok, last_total_frames = zero_steering_ok, total_frames
            last_n_windows = result["n_windows"]

            def emit(condition, direction_source, direction_draw, alpha, s_k, u,
                     pooled_after, frob_after, analysis_role, coordinate_note,
                     direction_seed=np.nan,
                     lk=lk, pooled_bk=pooled_bk, pooled_br=pooled_br, frob_bk=frob_bk,
                     frob_br=frob_br, total_frames=total_frames,
                     zero_steering_ok=zero_steering_ok, result=result):
                nonlocal row_id_ctr
                proj_k_before = float(pooled_bk @ u)
                proj_k_after_expected = proj_k_before + alpha * s_k
                proj_readout_before = float(pooled_br @ u)
                proj_readout_after = float(pooled_after @ u)
                perturbation_norm = abs(alpha) * s_k
                rel_pert_k = ((perturbation_norm * np.sqrt(total_frames)) / frob_bk
                             if frob_bk > 0 else float("nan"))
                rel_change_readout = (np.linalg.norm(pooled_after - pooled_br)
                                      / np.linalg.norm(pooled_br)
                                      if np.linalg.norm(pooled_br) > 0 else float("nan"))
                flags = []
                if rel_pert_k is not None and not np.isnan(rel_pert_k) and rel_pert_k > flag_thresh:
                    flags.append("large_perturbation")
                if direction_source == "nuisance" and alpha == 0.0 and not zero_steering_ok:
                    flags.append("zero_steering_mismatch")
                row_id_ctr += 1
                qc_rows.append({
                    "row_id": row_id_ctr, "participant_id": pid, "partition": part["use"],
                    "diagnosis": prow["diagnosis"], "diagnosis_display": prow["diagnosis_display"],
                    "stream": stream, "outer_fold": fold, "condition": condition,
                    "reference_condition": ref_condition,
                    "steering_layer": lk if analysis_role != "sanity_check_not_evidence"
                        else readout_layer,
                    "readout_layer": readout_layer,
                    "analysis_role": analysis_role,
                    "direction_source": direction_source, "direction_draw": direction_draw,
                    "direction_seed": direction_seed,
                    "alpha": alpha, "alpha_band": alpha_band_of(cfg, alpha),
                    "steering_scale_s_k": s_k,
                    "direction_definition": (
                        f"mean_outer_train [h_do({condition}) - h_{ref_condition}] at "
                        f"{coordinate_note}, L2-normalised" if direction_source == "nuisance"
                        else f"{direction_source} direction, norm-matched to the nuisance "
                            f"direction's s_k"),
                    "direction_estimated_on": dcfg["estimated_on"],
                    "ad_orientation_sign": prow["ad_orientation_sign"],
                    "model_path": prow["model_path"], "model_sha256": prow["model_sha256"],
                    "coordinate_system": cfg["readout"]["coordinate_system"],
                    "perturbation_norm": perturbation_norm,
                    "relative_perturbation_layer_k": rel_pert_k,
                    "hidden_norm_layer_k": frob_bk,
                    "hidden_norm_layer_readout_baseline": frob_br,
                    "hidden_norm_layer_readout_steered": frob_after,
                    "relative_change_layer_readout": rel_change_readout,
                    "projection_on_u_layer_k_before": proj_k_before,
                    "projection_on_u_layer_k_after_expected": proj_k_after_expected,
                    "projection_on_u_layer_readout_before": proj_readout_before,
                    "projection_on_u_layer_readout_after": proj_readout_after,
                    "n_pooled_segments": int(prow["n_usable_segments"]),
                    "n_processing_windows": result["n_windows"],
                    "total_valid_hubert_frames": total_frames,
                    "zero_steering_ok": zero_steering_ok,
                    "qc_flags": ";".join(flags) if flags else "",
                    "status": "ok",
                    "pooled_row_index": len(pooled_rows),
                })
                pooled_rows.append(pooled_after.astype(np.float32))

            emit(condition="ALL", direction_source="none_baseline", direction_draw=np.nan,
                alpha=0.0, s_k=float("nan"), u=np.zeros_like(pooled_bk),
                pooled_after=pooled_br, frob_after=frob_br, analysis_role="baseline",
                coordinate_note=f"layer {lk}")

            for row, pooled_after, frob_after in zip(plan.itertuples(), result["pooled_variants"],
                                                     result["frob_variants"]):
                d = directions_by_condition[row.condition]
                if row.direction_source == "nuisance":
                    u = d["u"]
                elif row.direction_source == "random":
                    u = d["random_directions"][int(row.direction_draw)]
                elif row.direction_source == "shuffled":
                    u = d["shuffled_directions"][int(row.direction_draw)]
                else:
                    u = d["random_orthogonal_directions"][int(row.direction_draw)]
                role = analysis_role_of(cfg, lk) if row.direction_source == "nuisance" \
                    else ("primary_control" if row.direction_source == "random"
                         else "direction_specificity_control"
                         if row.direction_source == "random_orthogonal"
                         else "secondary_control")
                emit(condition=row.condition, direction_source=row.direction_source,
                    direction_draw=row.direction_draw, alpha=row.alpha, s_k=row.s_k, u=u,
                    pooled_after=pooled_after, frob_after=frob_after, analysis_role=role,
                    coordinate_note=f"layer {lk}", direction_seed=row.direction_seed)

            if lk == k:
                same_alphas = [float(a) for a in ctrl["same_layer_linear_identity"]["alphas"]]
                for condition, d12 in same_layer_by_condition.items():
                    u12, s12 = d12["u"], d12["s_k"]
                    for alpha in same_alphas:
                        pooled_after = pooled_br + alpha * s12 * u12
                        emit(condition=condition, direction_source="nuisance_same_layer",
                            direction_draw=np.nan, alpha=alpha, s_k=s12, u=u12,
                            pooled_after=pooled_after.astype(np.float32),
                            frob_after=float("nan"), analysis_role="sanity_check_not_evidence",
                            coordinate_note=f"layer {readout_layer}")

        if (pi + 1) % 5 == 0 or pi == len(participants) - 1:
            elapsed = time.time() - t0
            rss_mb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            mem_str = f"host_rss={rss_mb:8.1f}MB"
            if device.type == "cuda":
                mem_str += (f"  cuda_alloc={torch.cuda.memory_allocated(device) / 2**20:7.1f}MB"
                           f"  cuda_reserved={torch.cuda.memory_reserved(device) / 2**20:7.1f}MB"
                           f"  cuda_max_alloc={torch.cuda.max_memory_allocated(device) / 2**20:7.1f}MB")
            print(f"  [{pi + 1:3d}/{len(participants)}] {pid}  windows={last_n_windows} "
                f"frames={last_total_frames}  zero_steering_ok(last layer)={last_zero_steering_ok}  "
                f"({elapsed:6.1f}s elapsed)  {mem_str}")

    fp_after = state_dict_fingerprint(model)
    if fp_before != fp_after:
        die(f"HuBERT's state dict changed during this shard's run "
            f"({fp_before[:12]} -> {fp_after[:12]}). Section B of the report requires "
            f"proof, not trust, that no weight was updated -- this stage stops rather "
            f"than write results computed against a model that moved.")

    qc_df = pd.DataFrame(qc_rows)
    pooled = np.stack(pooled_rows).astype(np.dtype(out["pooled_vector_dtype"]))

    shard_dir = resolve(out["shard_dir"])
    shard_dir.mkdir(parents=True, exist_ok=True)
    pooled_path = Path(str(resolve(out["shard_pooled_pattern"])).format(
        stream=stream, outer_fold=fold))
    qc_path = Path(str(resolve(out["shard_qc_pattern"])).format(
        stream=stream, outer_fold=fold))
    meta_path = Path(str(resolve(out["shard_metadata_pattern"])).format(
        stream=stream, outer_fold=fold))

    np.savez_compressed(pooled_path, pooled_vectors=pooled,
                        row_id=qc_df["row_id"].to_numpy())
    qc_df.to_csv(qc_path, index=False)

    write_json(str(meta_path), {
        "step": "step9c", "shard": args.shard, "stream": stream, "outer_fold": fold,
        "partition": part["use"], "final_test_used": False,
        "n_participants": len(participants), "n_rows": len(qc_df),
        "n_real_variants_per_participant_by_layer": {
            str(lk): int(V_by_k[lk].shape[0]) for lk in layers},
        "steering_layer": k, "steering_layers_analysed": layers,
        "layer_sweep_active": layers != [k], "readout_layer": readout_layer,
        "hook_position_by_layer": {
            str(lk): cfg["steering"]["site"]["hook_target"].format(k=lk) for lk in layers},
        "steering_relative_to_layer_norm": cfg["steering"]["site"]["relative_to_layer_norm"],
        "replay_slice_by_layer": {
            str(lk): cfg["steering"]["site"]["replay_slice"].format(
                k=lk, readout_layer=readout_layer) for lk in layers},
        "hubert_checkpoint": model_meta["hf_id"],
        "hubert_revision": model_meta["hubert_revision"],
        "encoder_class": model_meta["encoder_class"],
        "do_stable_layer_norm": model_meta["do_stable_layer_norm"],
        "device": str(device),
        "weight_fingerprint_before": fp_before, "weight_fingerprint_after": fp_after,
        "weight_fingerprint_matched": fp_before == fp_after,
        "seed": int(det["seed"]), "eval_mode": True, "inference_mode": True,
        "variant_batch_size": variant_batch_size,
        "n_zero_steering_mismatches": int((~qc_df["zero_steering_ok"]).sum())
        if "zero_steering_ok" in qc_df.columns else 0,
        "torch_version": model_meta["torch_version"],
        "transformers_version": model_meta["transformers_version"],
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(),
        "elapsed_sec": round(time.time() - t0, 1),
    })

    n_mismatch = int((~qc_df["zero_steering_ok"]).sum())
    print(f"\n  {out['shard_pooled_pattern'].format(stream=stream, outer_fold=fold)}  "
          f"({pooled.shape[0]} vectors)")
    print(f"  {out['shard_qc_pattern'].format(stream=stream, outer_fold=fold)}  "
          f"({len(qc_df)} rows)")
    if n_mismatch:
        print(f"\n[step9c] shard {args.shard} completed with {n_mismatch} zero-steering "
              f"MISMATCH row(s) -- see stderr warnings above. Do not trust this shard's "
              f"steering results until debugged.", file=sys.stderr)
        return 1
    print(f"\n[step9c] OK -- shard {args.shard} ({stream}/fold {fold}): {len(participants)} "
          f"participants, {len(qc_df)} rows, weight fingerprint unchanged, "
          f"zero-steering verified in {(time.time() - t0):.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
