#!/usr/bin/env python3
import argparse
import json

import numpy as np
import pandas as pd
import torch

from step9_steering import (ad_logit, load_layer_embedding, load_readout,
                            random_directions)  # noqa: E402
from step9_run_steering import (load_frozen_model, load_windows,          # noqa: E402
                                process_participant, select_device,
                                state_dict_fingerprint)
from random_null_stats import write_parquet  # noqa: E402

from test_run_common import (backbones_of, die, load_frozen_config,
                              load_registry, load_yaml, output_dir, resolve,
                              warn, write_json)

STAGE = "3c"
BASE_SEED = 20260923
SEED_TAG = "E3_TEST_REPLAY_REPR"
N_DRAWS = 100
PRIMARY_ALPHA = 1.0
PRIMARY_STREAM = "FULL"
ALPHA0_ATOL = 1e-4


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

    cells = [r for r in direction_index if r["backbone"] == key and r["status"] == "ok"
             and r["stream"] == PRIMARY_STREAM]
    if not cells:
        return {"status": "NOT_YET_AVAILABLE",
                "reason": f"no frozen direction available for stream {PRIMARY_STREAM}",
                "rows": 0}

    device = select_device(exp3b_cfg["compute"]["device"])
    model, processor, model_meta = load_frozen_model(feat_cfg, device)
    fp_before = state_dict_fingerprint(model)
    torch.manual_seed(int(exp3b_cfg["determinism"]["seed"]))

    readout = load_readout(str(out_dir / "models" / f"ad_readout_{PRIMARY_STREAM}.joblib"),
                           exp3b_cfg, STAGE)
    coef_ad, scale_ = readout["coef_ad"], readout["scale_"]
    w_norm = float(np.linalg.norm(coef_ad))
    D = coef_ad.shape[0]

    all_rows, alpha0_checks = [], []
    ref_man = pd.read_csv(resolve(bcfg["feature_manifest_csv"]))
    ref_rows = ref_man[(ref_man["partition"] == "FINAL_TEST") & (ref_man["stream"] == PRIMARY_STREAM)
                      & (ref_man["condition"] == "ORIGINAL")]
    participants = sorted(ref_rows["participant_id"])

    for cell in cells:
        condition = cell["condition"]
        s_k = float(cell["s_k"])

        for pid in participants:
            windows = final_test_original_windows(bcfg, PRIMARY_STREAM, pid, feat_cfg)
            if not windows:
                warn(STAGE, f"{key}/{PRIMARY_STREAM}/{pid}: no ORIGINAL windows -- skipped")
                continue

            U = random_directions(N_DRAWS, D, BASE_SEED, SEED_TAG, key, PRIMARY_STREAM,
                                  condition, int(layer_k), "TEST", pid)
            variant_vectors_by_k = {layer_k: (PRIMARY_ALPHA * s_k * U).astype(np.float32)}

            out = process_participant(model, processor, device, windows, [layer_k], readout_layer,
                                      variant_vectors_by_k, int(exp3b_cfg["compute"]["variant_batch_size"]),
                                      feat_cfg, do_stable_layer_norm=model_meta["do_stable_layer_norm"])[layer_k]

            direct = out["pooled_baseline_readout"]
            cached = cached_readout_embedding(bcfg, PRIMARY_STREAM, pid, readout_layer, exp3b_cfg)
            err_cached = float(np.abs(direct - cached).max()) if cached is not None else float("nan")
            alpha0_checks.append({"stream": PRIMARY_STREAM, "condition": condition,
                                  "participant_id": pid, "err_vs_cached_npz": err_cached})

            baseline_logit = float(ad_logit(readout, direct)[0])
            pooled_variants = out["pooled_variants"]
            for b in range(N_DRAWS):
                pooled = pooled_variants[b]
                logit = float(ad_logit(readout, pooled)[0])
                d_std = (pooled - direct) / scale_
                shift_norm_std = float(np.linalg.norm(d_std))
                cosine_ad_std = (float(np.dot(coef_ad, d_std)) / (w_norm * shift_norm_std)
                                 if shift_norm_std > 0 else float("nan"))
                all_rows.append({"backbone": key, "stream": PRIMARY_STREAM, "condition": condition,
                                 "participant_id": pid, "steering_layer": int(layer_k),
                                 "readout_layer": int(readout_layer), "alpha": PRIMARY_ALPHA,
                                 "direction_source": "random", "direction_draw": b,
                                 "baseline_ad_logit": baseline_logit,
                                 "delta_logit_random": logit - baseline_logit,
                                 "shift_norm_std_random": shift_norm_std,
                                 "cosine_AD_random": cosine_ad_std})

    fp_after = state_dict_fingerprint(model)
    if fp_before != fp_after:
        die(STAGE, f"{key}: model weight fingerprint changed during Stage 3c "
                    f"(before={fp_before[:12]}..., after={fp_after[:12]}...)")

    max_err = max((0.0 if np.isnan(c["err_vs_cached_npz"]) else c["err_vs_cached_npz"]
                  for c in alpha0_checks), default=float("nan"))
    valid = bool(alpha0_checks) and max_err < ALPHA0_ATOL
    if not valid:
        warn(STAGE, f"{key}: alpha=0 replay validation FAILED (max abs err {max_err:.3e} >= "
                    f"{ALPHA0_ATOL:.1e}) -- marking E3 random null INVALID for this backbone")
        pd.DataFrame(alpha0_checks).to_csv(out_dir / "test_e3_random_null_alpha0_check.csv", index=False)
        return {"status": "INVALID", "reason": f"alpha=0 replay-vs-cached-npz max abs err "
                                                f"{max_err:.3e} >= tolerance {ALPHA0_ATOL:.1e}",
                "alpha0_max_abs_err": max_err, "rows": 0}

    df = pd.DataFrame(all_rows)
    write_parquet(df, out_dir / "test_e3_random_null_per_draw.parquet")
    pd.DataFrame(alpha0_checks).to_csv(out_dir / "test_e3_random_null_alpha0_check.csv", index=False)
    return {"status": "ok", "alpha0_max_abs_err": max_err, "rows": len(df),
           "n_participants_checked": len(alpha0_checks), "n_draws": N_DRAWS,
           "base_seed": BASE_SEED, "seed_tag": SEED_TAG}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/test_run.yaml")
    ap.add_argument("--backbones", default=None,
                    help="comma-separated subset (e.g. 'hubert' for one array-shard task); "
                         "default: every backbone in the registry")
    args = ap.parse_args()
    registry = load_registry(args.config)
    frozen = load_frozen_config(registry, STAGE)
    only = [b.strip() for b in args.backbones.split(",")] if args.backbones else None

    direction_index = json.loads((resolve(registry["output_root"]) / "step2_direction_index.json")
                                 .read_text())["directions"]

    summary = {}
    for key, bcfg in backbones_of(registry, only=only):
        print(f"[test_run{STAGE}] E3 test random-null TRUE replay (GPU) for {key}...")
        summary[key] = process_backbone(key, bcfg, frozen["backbones"][key], registry, direction_index)
        print(f"  {summary[key]}")

    summary_path = resolve(registry["output_root"]) / "step3c_e3_random_null_summary.json"
    existing = json.loads(summary_path.read_text()) if summary_path.exists() else {}
    existing.update(summary)
    write_json(summary_path, existing)
    print(f"[test_run{STAGE}] OK -- wrote per-backbone test_e3_random_null_per_draw.parquet")


if __name__ == "__main__":
    main()
