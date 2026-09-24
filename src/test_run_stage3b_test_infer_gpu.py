#!/usr/bin/env python3
import argparse
import json

import numpy as np
import pandas as pd
import torch

from step9_steering import ad_logit, load_layer_embedding, load_readout  # noqa: E402
from step9_run_steering import (load_frozen_model, load_windows,          # noqa: E402
                                process_participant, select_device,
                                state_dict_fingerprint)

from test_run_common import (backbones_of, die, load_frozen_config,
                              load_registry, load_yaml, output_dir, resolve,
                              warn, write_json)

STAGE = "3b"
ALPHA0_ATOL = 1e-4
ALPHA0_RTOL = 1e-4


def final_test_original_windows(bcfg, stream, participant_id, feat_cfg):
    seg = pd.read_csv(resolve(bcfg["segment_index_csv"]))
    rows = seg[(seg["partition"] == "FINAL_TEST") & (seg["stream"] == stream)
              & (seg["condition"] == "ORIGINAL") & (seg["participant_id"] == participant_id)]
    if rows.empty:
        return None
    return list(load_windows(rows.to_dict("records"), feat_cfg))


def cached_readout_embedding(bcfg, stream, participant_id, readout_layer, exp3b_cfg):
    man = pd.read_csv(resolve(bcfg["feature_manifest_csv"]))
    rows = man[(man["partition"] == "FINAL_TEST") & (man["stream"] == stream)
              & (man["condition"] == "ORIGINAL") & (man["participant_id"] == participant_id)]
    if len(rows) != 1:
        return None
    return load_layer_embedding(rows.iloc[0]["feature_path"], readout_layer, exp3b_cfg, STAGE)


def process_backbone(key, bcfg, frozen_rec, registry, direction_index):
    out_dir = output_dir(bcfg)
    exp3b_cfg = load_yaml(bcfg["exp3b_config"])
    feat_cfg = load_yaml(bcfg["features_config"])
    readout_layer = frozen_rec["readout_layer"]
    layer_k = frozen_rec["steering_layer_k"]
    alphas = np.array(frozen_rec["alphas"], dtype=np.float64)
    alpha0_idx = int(np.argmin(np.abs(alphas)))
    if abs(alphas[alpha0_idx]) > 1e-12:
        die(STAGE, f"{key}: frozen alpha grid {alphas.tolist()} has no alpha == 0")

    cells = [r for r in direction_index if r["backbone"] == key and r["status"] == "ok"]
    if not cells:
        return {"status": "NOT_YET_AVAILABLE", "reason": "no frozen direction available for any "
                                                          "(stream, condition) -- see step2_direction_index.json",
                "rows": 0}

    device = select_device(exp3b_cfg["compute"]["device"])
    model, processor, model_meta = load_frozen_model(feat_cfg, device)
    fp_before = state_dict_fingerprint(model)
    torch.manual_seed(int(exp3b_cfg["determinism"]["seed"]))

    readouts = {}
    for stream in {c["stream"] for c in cells}:
        readouts[stream] = load_readout(str(out_dir / "models" / f"ad_readout_{stream}.joblib"),
                                        exp3b_cfg, STAGE)

    all_rows, alpha0_checks = [], []
    for cell in cells:
        stream, condition = cell["stream"], cell["condition"]
        with np.load(resolve(cell["direction_path"])) as z:
            u = z["u"]
            s_k = float(z["s_k"])
        variant_vectors_by_k = {layer_k: (alphas[:, None] * s_k * u[None, :]).astype(np.float32)}

        ref_man = pd.read_csv(resolve(bcfg["feature_manifest_csv"]))
        ref_rows = ref_man[(ref_man["partition"] == "FINAL_TEST") & (ref_man["stream"] == stream)
                          & (ref_man["condition"] == "ORIGINAL")]
        participants = sorted(ref_rows["participant_id"])

        readout = readouts[stream]
        for pid in participants:
            windows = final_test_original_windows(bcfg, stream, pid, feat_cfg)
            if not windows:
                warn(STAGE, f"{key}/{stream}/{pid}: no ORIGINAL windows in segment index -- skipped")
                continue
            out = process_participant(model, processor, device, windows, [layer_k], readout_layer,
                                      variant_vectors_by_k, int(exp3b_cfg["compute"]["variant_batch_size"]),
                                      feat_cfg, do_stable_layer_norm=model_meta["do_stable_layer_norm"])[layer_k]

            pooled_alpha0 = out["pooled_variants"][alpha0_idx]
            direct = out["pooled_baseline_readout"]
            cached = cached_readout_embedding(bcfg, stream, pid, readout_layer, exp3b_cfg)
            err_direct = float(np.abs(pooled_alpha0 - direct).max())
            err_cached = float(np.abs(pooled_alpha0 - cached).max()) if cached is not None else float("nan")
            alpha0_checks.append({"stream": stream, "condition": condition, "participant_id": pid,
                                  "err_vs_direct_forward": err_direct, "err_vs_cached_npz": err_cached})

            coef_ad = readout["coef_ad"]
            scale_ = readout["scale_"]
            w_norm = float(np.linalg.norm(coef_ad))
            baseline_logit = float(ad_logit(readout, direct)[0])
            for i, alpha in enumerate(alphas):
                pooled = out["pooled_variants"][i]
                logit = float(ad_logit(readout, pooled)[0])
                d_std = (pooled - direct) / scale_
                shift_norm_std = float(np.linalg.norm(d_std))
                cosine_ad_std = (float(np.dot(coef_ad, d_std)) / (w_norm * shift_norm_std)
                                 if shift_norm_std > 0 else float("nan"))
                all_rows.append({"backbone": key, "stream": stream, "condition": condition,
                                 "participant_id": pid, "alpha": float(alpha), "layer_k": layer_k,
                                 "readout_layer": readout_layer, "ad_logit": logit,
                                 "delta_steer": logit - baseline_logit,
                                 "shift_norm_std": shift_norm_std, "cosine_ad_std": cosine_ad_std})

    fp_after = state_dict_fingerprint(model)
    if fp_before != fp_after:
        die(STAGE, f"{key}: model weight fingerprint changed during Stage 3b "
                    f"(before={fp_before[:12]}..., after={fp_after[:12]}...)")

    max_err = max((max(c["err_vs_direct_forward"],
                      0.0 if np.isnan(c["err_vs_cached_npz"]) else c["err_vs_cached_npz"])
                  for c in alpha0_checks), default=float("nan"))
    valid = bool(alpha0_checks) and max_err < ALPHA0_ATOL
    if not valid:
        warn(STAGE, f"{key}: alpha=0 replay validation FAILED (max abs err {max_err:.3e} >= "
                    f"{ALPHA0_ATOL:.1e}) -- marking E4 INVALID for this backbone")
        pd.DataFrame(alpha0_checks).to_csv(out_dir / "test_exp4_alpha0_check.csv", index=False)
        return {"status": "INVALID", "reason": f"alpha=0 replay-vs-direct-forward/cached max abs err "
                                                f"{max_err:.3e} >= tolerance {ALPHA0_ATOL:.1e}",
                "alpha0_max_abs_err": max_err, "rows": 0}

    pd.DataFrame(all_rows).to_csv(out_dir / "test_exp4_steering.csv", index=False)
    pd.DataFrame(alpha0_checks).to_csv(out_dir / "test_exp4_alpha0_check.csv", index=False)
    return {"status": "ok", "alpha0_max_abs_err": max_err, "rows": len(all_rows),
           "n_participants_checked": len(alpha0_checks)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)
    frozen = load_frozen_config(registry, STAGE)

    direction_index = json.loads((resolve(registry["output_root"]) / "step2_direction_index.json")
                                 .read_text())["directions"]

    summary = {}
    for key, bcfg in backbones_of(registry):
        print(f"[test_run{STAGE}] E4 test propagation (GPU) for {key}...")
        summary[key] = process_backbone(key, bcfg, frozen["backbones"][key], registry, direction_index)

    write_json(resolve(registry["output_root"]) / "step3b_summary.json", summary)
    print(f"[test_run{STAGE}] OK -- wrote per-backbone E4 CSVs and step3b_summary.json")


if __name__ == "__main__":
    main()
