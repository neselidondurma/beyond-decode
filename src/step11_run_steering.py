#!/usr/bin/env python3
import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_run_steering import (build_variant_plan, load_frozen_model,  # noqa: E402
                                load_windows, process_participant,
                                select_device, state_dict_fingerprint)
from step9_steering import (alpha_band_of, estimate_direction, estimate_scale,  # noqa: E402
                            load_layer_embedding, load_readout,
                            random_directions, shuffled_nuisance_directions)
from step11_common import fail, git_commit, load_config, resolve, sha256_of, write_json  # noqa: E402

STAGE = "g"


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    ap.add_argument("--shard", type=int, required=True,
                    help="0 or 1 -- index into sorted(streams), i.e. 0=FULL, 1=PAT")
    args = ap.parse_args()

    t0 = time.time()
    cfg = load_config(resolve(args.config))
    inp, part, out, tgt = cfg["input"], cfg["partition"], cfg["outputs"], cfg["target"]
    fm = cfg["final_models"]
    st, ctrl, comp, det = cfg["steering"], cfg["controls"], cfg["compute"], cfg["determinism"]
    layer_k, readout_layer = int(st["layer_k"]), int(st["readout_layer"])
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]
    streams = sorted(cfg["streams"])
    if not (0 <= args.shard < len(streams)):
        die(f"--shard must be in [0, {len(streams) - 1}]; got {args.shard}")
    stream = streams[args.shard]

    torch.manual_seed(int(det["seed"]))
    np.random.seed(int(det["seed"]))
    torch.use_deterministic_algorithms(bool(det.get("torch_deterministic", True)), warn_only=True)

    print(f"[shard {args.shard}] stream={stream}")

    test_index = read_csv(out["test_index_csv"], "11c")
    test_index = test_index[test_index["participant_included"]].copy()
    ref_rows = test_index[(test_index["stream"] == stream)
                          & (test_index["condition"] == cfg["reference_condition"])]
    participants = sorted(ref_rows["participant_id"])
    if not participants:
        die(f"no included FINAL_TEST participants for stream {stream}")
    ref_feature_of = dict(zip(ref_rows["participant_id"], ref_rows["feature_path"]))
    n_pooled_of = dict(zip(ref_rows["participant_id"], ref_rows["n_pooled_segments"]))
    diagnosis_of = dict(zip(ref_rows["participant_id"], ref_rows["diagnosis"]))
    print(f"  {len(participants)} FINAL_TEST participants")

    models_out = fm["outputs"]
    ad_model_path = resolve(Path(str(models_out["ad_path_pattern"]).format(
        models_dir=models_out["models_dir"], stream=stream)))
    if not ad_model_path.exists():
        die(f"{ad_model_path} not found -- run 11b first")
    readout = load_readout(ad_model_path, cfg, STAGE)

    folds = read_csv(inp["folds_csv"], "Step 2")
    dev = folds[folds["partition"] == part["fit_on"]]
    if len(dev) != int(part["fit_on_expected_n"]):
        die(f"{len(dev)} {part['fit_on']} participants in {inp['folds_csv']}, "
            f"expected {part['fit_on_expected_n']}")
    dev_participants = sorted(dev["participant_id"])

    man = read_csv(inp["feature_manifest_csv"], "Step 4")
    man_dev = man[(man["partition"] == part["fit_on"]) & (man["stream"] == stream)]

    def dev_feature(pid, condition):
        sub = man_dev[(man_dev["participant_id"] == pid) & (man_dev["condition"] == condition)]
        if len(sub) != 1:
            die(f"{len(sub)} manifest row(s) for DEV {pid}/{stream}/{condition}, expected 1")
        return sub.iloc[0]["feature_path"]

    def dev_displacement(condition, layer):
        H_ref = np.stack([load_layer_embedding(dev_feature(p, cfg["reference_condition"]),
                                               layer, cfg, STAGE) for p in dev_participants])
        H_int = np.stack([load_layer_embedding(dev_feature(p, condition), layer, cfg, STAGE)
                          for p in dev_participants])
        return H_int - H_ref

    directions_by_condition, same_layer_by_condition = {}, {}
    for condition in conditions:
        D_k = dev_displacement(condition, layer_k)
        u_check, _ = estimate_direction(D_k, cfg, STAGE)
        s_check, _ = estimate_scale(D_k, u_check, cfg, STAGE)

        dir_npz = resolve(Path(str(models_out["directions_pattern"]).format(
            directions_dir=models_out["directions_dir"], stream=stream, condition=condition)))
        if not dir_npz.exists():
            die(f"{dir_npz} not found -- run 11b first")
        with np.load(dir_npz, allow_pickle=False) as z:
            u_frozen, s_frozen = z["u"].astype(np.float64), float(z["s_k"])

        u_diff = float(np.max(np.abs(u_check - u_frozen)))
        if u_diff > 1e-6:
            die(f"{stream}/{condition}: the direction recomputed from "
                f"{inp['feature_manifest_csv']} (max |u diff|={u_diff:.3e}) does not match "
                f"11b's frozen {dir_npz} -- DEV features changed since 11b ran")
        if abs(s_check - s_frozen) > 1e-6 * max(1.0, abs(s_frozen)):
            die(f"{stream}/{condition}: recomputed scale {s_check:.6f} != frozen "
                f"{s_frozen:.6f}")

        R = random_directions(int(ctrl["random_direction"]["n_draws"]), D_k.shape[1],
                              int(ctrl["random_direction"]["seed"]), stream, condition)
        S = shuffled_nuisance_directions(D_k, int(ctrl["shuffled_nuisance"]["n_permutations"]),
                                        int(ctrl["shuffled_nuisance"]["seed"]), stream, condition)
        directions_by_condition[condition] = {"u": u_frozen, "s_k": s_frozen,
                                              "random_directions": R, "shuffled_directions": S}
        print(f"  direction {condition:16s} s_k={s_frozen:8.3f}  "
              f"(cross-checked vs 11b, max |u diff|={u_diff:.2e})")

        D_12 = dev_displacement(condition, readout_layer)
        u12, _ = estimate_direction(D_12, cfg, STAGE)
        s12, _ = estimate_scale(D_12, u12, cfg, STAGE)
        same_layer_by_condition[condition] = {"u": u12, "s_k": s12}

    plan, V = build_variant_plan(cfg, directions_by_condition)
    print(f"[plan] {V.shape[0]} real steering variants per participant "
          f"({len(conditions)} conditions x [{len(st['alphas'])} nuisance alphas + "
          f"{ctrl['random_direction']['n_draws']}x{len(ctrl['random_direction']['alphas'])} "
          f"random + {ctrl['shuffled_nuisance']['n_permutations']}x"
          f"{len(ctrl['shuffled_nuisance']['alphas'])} shuffled])")

    feat_cfg = load_config(resolve(inp["features_config"]))
    device = select_device(comp["device"])
    model, processor, model_meta = load_frozen_model(feat_cfg, device)
    fp_before = state_dict_fingerprint(model)
    print(f"[model] {model_meta['hf_id']} on {device} -- {model_meta['encoder_class']}, "
          f"{model_meta['n_blocks']} blocks")
    if not (layer_k < readout_layer < model_meta["n_blocks"]):
        die(f"layer policy violated at runtime: layer_k={layer_k}, readout={readout_layer}, "
            f"n_blocks={model_meta['n_blocks']}")

    seg = read_csv(inp["segment_index_csv"], "Step 4")
    seg = seg[(seg["partition"] == part["evaluate_on"]) & (seg["stream"] == stream)
             & (seg["condition"] == cfg["reference_condition"])].copy()
    if seg.empty:
        die(f"no ORIGINAL segments for {stream}/{part['evaluate_on']} in "
            f"{inp['segment_index_csv']}")

    variant_batch_size = int(comp["variant_batch_size"])
    zero_atol, zero_rtol = float(ctrl["zero_steering"]["atol"]), float(ctrl["zero_steering"]["rtol"])
    flag_thresh = float(cfg["qc"]["hidden_state_magnitude"]["flag_relative_perturbation_above"])
    same_alphas = [float(a) for a in ctrl["same_layer_linear_identity"]["alphas"]]

    qc_rows, pooled_rows, row_id_ctr = [], [], 0
    for pi, pid in enumerate(participants):
        pseg = seg[seg["participant_id"] == pid].sort_values("segment_id")
        if pseg.empty:
            die(f"{pid}: no ORIGINAL windows found for stream {stream}")

        windows = list(load_windows(pseg.to_dict("records"), feat_cfg))
        results_by_k = process_participant(model, processor, device, iter(windows),
                                           [layer_k], readout_layer, {layer_k: V},
                                           variant_batch_size, feat_cfg)
        result = results_by_k[layer_k]

        cached_readout = load_layer_embedding(ref_feature_of[pid], readout_layer, cfg, STAGE)
        cached_k = load_layer_embedding(ref_feature_of[pid], layer_k, cfg, STAGE)
        zero_ok_readout = np.allclose(result["pooled_baseline_readout"], cached_readout,
                                      atol=zero_atol, rtol=zero_rtol)
        zero_ok_k = np.allclose(result["pooled_baseline_k"], cached_k, atol=zero_atol, rtol=zero_rtol)
        zero_steering_ok = bool(zero_ok_readout and zero_ok_k)
        if not zero_steering_ok:
            print(f"  [WARN] {pid}: zero-steering replay does not reproduce the cached "
                  f"Step 4 features (readout ok={zero_ok_readout}, k ok={zero_ok_k})",
                  file=sys.stderr)

        pooled_bk, pooled_br = result["pooled_baseline_k"], result["pooled_baseline_readout"]
        frob_bk, frob_br = result["frob_baseline_k"], result["frob_baseline_readout"]
        total_frames = result["n_frames"]
        diagnosis = diagnosis_of[pid]
        diagnosis_display = tgt["class_display_names"][diagnosis]

        def emit(condition, direction_source, direction_draw, alpha, s_k, u, pooled_after,
                 frob_after, analysis_role, layer_for_row):
            nonlocal row_id_ctr
            proj_k_before = float(pooled_bk @ u)
            proj_readout_before = float(pooled_br @ u)
            proj_readout_after = float(pooled_after @ u)
            perturbation_norm = abs(alpha) * s_k
            rel_pert_k = ((perturbation_norm * np.sqrt(total_frames)) / frob_bk
                         if frob_bk > 0 else float("nan"))
            pooled_br_norm = np.linalg.norm(pooled_br)
            rel_change_readout = (np.linalg.norm(pooled_after - pooled_br) / pooled_br_norm
                                  if pooled_br_norm > 0 else float("nan"))
            flags = []
            if not np.isnan(rel_pert_k) and rel_pert_k > flag_thresh:
                flags.append("large_perturbation")
            if direction_source == "nuisance" and alpha == 0.0 and not zero_steering_ok:
                flags.append("zero_steering_mismatch")
            row_id_ctr += 1
            qc_rows.append({
                "row_id": row_id_ctr, "participant_id": pid, "partition": part["evaluate_on"],
                "diagnosis": diagnosis, "diagnosis_display": diagnosis_display,
                "stream": stream, "condition": condition,
                "reference_condition": cfg["reference_condition"],
                "steering_layer": layer_for_row, "readout_layer": readout_layer,
                "analysis_role": analysis_role,
                "direction_source": direction_source, "direction_draw": direction_draw,
                "alpha": alpha, "alpha_band": alpha_band_of(cfg, alpha),
                "steering_scale_s_k": s_k,
                "ad_orientation_sign": readout["ad_orientation_sign"],
                "model_path": str(ad_model_path.relative_to(REPO_ROOT)),
                "model_sha256": sha256_of(ad_model_path),
                "coordinate_system": cfg["readout"]["coordinate_system"],
                "perturbation_norm": perturbation_norm,
                "relative_perturbation_layer_k": rel_pert_k,
                "hidden_norm_layer_k": frob_bk,
                "hidden_norm_layer_readout_baseline": frob_br,
                "hidden_norm_layer_readout_steered": frob_after,
                "relative_change_layer_readout": rel_change_readout,
                "projection_on_u_layer_k_before": proj_k_before,
                "projection_on_u_layer_readout_before": proj_readout_before,
                "projection_on_u_layer_readout_after": proj_readout_after,
                "n_pooled_segments": int(n_pooled_of[pid]),
                "n_processing_windows": result["n_windows"],
                "total_valid_hubert_frames": total_frames,
                "zero_steering_ok": zero_steering_ok,
                "qc_flags": ";".join(flags) if flags else "", "status": "ok",
                "pooled_row_index": len(pooled_rows),
            })
            pooled_rows.append(np.asarray(pooled_after, dtype=np.float32))

        emit(condition="ALL", direction_source="none_baseline", direction_draw=np.nan,
            alpha=0.0, s_k=float("nan"), u=np.zeros_like(pooled_bk), pooled_after=pooled_br,
            frob_after=frob_br, analysis_role="baseline", layer_for_row=layer_k)

        for row, pooled_after, frob_after in zip(plan.itertuples(), result["pooled_variants"],
                                                 result["frob_variants"]):
            d = directions_by_condition[row.condition]
            u = (d["u"] if row.direction_source == "nuisance"
                else d["random_directions"][int(row.direction_draw)]
                if row.direction_source == "random"
                else d["shuffled_directions"][int(row.direction_draw)])
            role = ("primary" if row.direction_source == "nuisance"
                   else "primary_control" if row.direction_source == "random"
                   else "secondary_control")
            emit(condition=row.condition, direction_source=row.direction_source,
                direction_draw=row.direction_draw, alpha=row.alpha, s_k=row.s_k, u=u,
                pooled_after=pooled_after, frob_after=frob_after, analysis_role=role,
                layer_for_row=layer_k)

        for condition, d12 in same_layer_by_condition.items():
            u12, s12 = d12["u"], d12["s_k"]
            for alpha in same_alphas:
                pooled_after = (pooled_br + alpha * s12 * u12).astype(np.float32)
                emit(condition=condition, direction_source="nuisance_same_layer",
                    direction_draw=np.nan, alpha=alpha, s_k=s12, u=u12,
                    pooled_after=pooled_after, frob_after=float("nan"),
                    analysis_role="sanity_check_not_evidence", layer_for_row=readout_layer)

        if (pi + 1) % 10 == 0 or pi == len(participants) - 1:
            print(f"  [{pi + 1:3d}/{len(participants)}] {pid}  windows={result['n_windows']}  "
                  f"frames={total_frames}  zero_steering_ok={zero_steering_ok}  "
                  f"({time.time() - t0:6.1f}s elapsed)")

    fp_after = state_dict_fingerprint(model)
    if fp_before != fp_after:
        die(f"HuBERT's state dict changed during this shard's run "
            f"({fp_before[:12]} -> {fp_after[:12]})")

    qc_df = pd.DataFrame(qc_rows)
    pooled = np.stack(pooled_rows).astype(np.float32)

    resolve(out["shard_dir"]).mkdir(parents=True, exist_ok=True)
    pooled_path = resolve(Path(str(out["shard_pooled_pattern"]).format(stream=stream)))
    qc_path = resolve(Path(str(out["shard_qc_pattern"]).format(stream=stream)))
    meta_path = resolve(Path(str(out["shard_metadata_pattern"]).format(stream=stream)))

    np.savez_compressed(pooled_path, pooled_vectors=pooled, row_id=qc_df["row_id"].to_numpy())
    qc_df.to_csv(qc_path, index=False)

    n_mismatch = int((~qc_df["zero_steering_ok"]).sum())
    write_json(meta_path, {
        "step": "step11g", "shard": args.shard, "stream": stream,
        "partition": part["evaluate_on"], "final_test_used": True,
        "n_participants": len(participants), "n_rows": len(qc_df),
        "n_real_variants_per_participant": int(V.shape[0]),
        "steering_layer": layer_k, "readout_layer": readout_layer,
        "hook_position": f"model.encoder.layers[{layer_k}] output",
        "replay_slice": f"model.encoder.layers[{layer_k}:{readout_layer}]",
        "hubert_checkpoint": model_meta["hf_id"], "hubert_revision": model_meta["hubert_revision"],
        "encoder_class": model_meta["encoder_class"],
        "do_stable_layer_norm": model_meta["do_stable_layer_norm"], "device": str(device),
        "weight_fingerprint_before": fp_before, "weight_fingerprint_after": fp_after,
        "weight_fingerprint_matched": fp_before == fp_after,
        "seed": int(det["seed"]), "eval_mode": True, "inference_mode": True,
        "variant_batch_size": variant_batch_size, "n_zero_steering_mismatches": n_mismatch,
        "torch_version": model_meta["torch_version"],
        "transformers_version": model_meta["transformers_version"],
        "numpy_version": np.__version__, "pandas_version": pd.__version__,
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(), "python": platform.python_version(),
        "elapsed_sec": round(time.time() - t0, 1),
    })

    print(f"\n  {pooled_path}  ({pooled.shape[0]} vectors)")
    print(f"  {qc_path}  ({len(qc_df)} rows)")
    if n_mismatch:
        print(f"\n[step11g] shard {args.shard} ({stream}) completed with {n_mismatch} "
              f"zero-steering MISMATCH row(s) -- see stderr warnings above. Do not trust "
              f"this shard's steering results until debugged.", file=sys.stderr)
        return 1
    print(f"\n[step11g] OK -- shard {args.shard} ({stream}): {len(participants)} participants, "
          f"{len(qc_df)} rows, weight fingerprint unchanged, zero-steering verified "
          f"in {time.time() - t0:.1f}s.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
