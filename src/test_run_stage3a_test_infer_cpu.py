#!/usr/bin/env python3
import argparse

import numpy as np
import pandas as pd

from step9_steering import ad_logit, ad_probability, load_layer_embedding, load_readout  # noqa: E402

from test_run_common import (backbones_of, load_frozen_config, load_registry,
                              load_yaml, output_dir, resolve, warn, write_json)

STAGE = "3a"


def final_test_manifest(bcfg):
    man = pd.read_csv(resolve(bcfg["feature_manifest_csv"]))
    return man[man["partition"] == "FINAL_TEST"]


def by_pid(man, stream, condition):
    rows = man[(man["stream"] == stream) & (man["condition"] == condition)]
    return {r["participant_id"]: r["feature_path"] for _, r in rows.iterrows()}


def process_backbone(key, bcfg, frozen_rec, registry):
    out_dir = output_dir(bcfg)
    exp3b_cfg = load_yaml(bcfg["exp3b_config"])
    identity_atol = float(exp3b_cfg["controls"]["same_layer_linear_identity"]["atol"])
    man = final_test_manifest(bcfg)
    readout_layer = frozen_rec["readout_layer"]

    baseline_rows, exp2_rows, exp3_rows = [], [], []
    status = {}
    for stream in registry["shared"]["streams"]:
        ref = by_pid(man, stream, frozen_rec["reference_condition"])
        participants = sorted(ref)
        model_path = resolve(out_dir) / "models" / f"ad_readout_{stream}.joblib"
        readout = load_readout(str(model_path), exp3b_cfg, STAGE)

        H_ref = {p: load_layer_embedding(ref[p], readout_layer, exp3b_cfg, STAGE) for p in participants}
        for p in participants:
            logit = float(ad_logit(readout, H_ref[p])[0])
            prob = float(ad_probability(readout, H_ref[p])[0])
            baseline_rows.append({"backbone": key, "stream": stream, "participant_id": p,
                                  "layer": readout_layer, "ad_logit": logit, "ad_probability": prob})

        coef_ad = readout["coef_ad"]
        scale_ = readout["scale_"]
        w_norm = float(np.linalg.norm(coef_ad))
        for condition in frozen_rec["active_conditions"]:
            cond_by_pid = by_pid(man, stream, condition)
            missing = [p for p in participants if p not in cond_by_pid]
            if missing:
                warn(STAGE, f"{key}/{stream}/{condition}: {len(missing)} FINAL_TEST participant(s) "
                            f"missing this condition's feature row, e.g. {missing[:5]} -- skipped")
            usable = [p for p in participants if p in cond_by_pid]
            for p in usable:
                H_cond = load_layer_embedding(cond_by_pid[p], readout_layer, exp3b_cfg, STAGE)
                logit_cond = float(ad_logit(readout, H_cond)[0])
                delta_z_ad = logit_cond - float(ad_logit(readout, H_ref[p])[0])
                exp2_rows.append({"backbone": key, "stream": stream, "participant_id": p,
                                  "condition": condition, "layer": readout_layer,
                                  "delta_ad_logit": delta_z_ad})

                d_std = (H_cond - H_ref[p]) / scale_
                shift_norm_std = float(np.linalg.norm(d_std))
                coef_dot_d_std = float(np.dot(coef_ad, d_std))
                cosine_ad_std = coef_dot_d_std / (w_norm * shift_norm_std) if shift_norm_std > 0 else float("nan")
                delta_m_ad = delta_z_ad / w_norm
                delta_z_identity_error = abs(coef_dot_d_std - delta_z_ad)
                delta_m_identity_error = abs(delta_m_ad - shift_norm_std * cosine_ad_std) if shift_norm_std > 0 else 0.0
                if delta_z_identity_error > identity_atol:
                    warn(STAGE, f"{key}/{stream}/{condition}/{p}: delta_z_identity_error "
                                f"{delta_z_identity_error:.3e} exceeds atol {identity_atol:.1e} -- "
                                f"COORDINATE-SYSTEM error, not a result")
                exp3_rows.append({"backbone": key, "stream": stream, "participant_id": p,
                                  "condition": condition, "layer": readout_layer,
                                  "intervention_type": "input",
                                  "shift_norm_std": shift_norm_std, "cosine_ad_std": cosine_ad_std,
                                  "w_norm": w_norm, "delta_z_ad": delta_z_ad, "delta_m_ad": delta_m_ad,
                                  "delta_z_identity_error": delta_z_identity_error,
                                  "delta_m_identity_error": delta_m_identity_error})
        status[stream] = {"n_baseline": len(participants),
                          "n_conditions_attempted": len(frozen_rec["active_conditions"])}

    for name, rows in [("test_baseline.csv", baseline_rows), ("test_exp2_delta.csv", exp2_rows),
                       ("test_exp3_alignment.csv", exp3_rows)]:
        pd.DataFrame(rows).to_csv(out_dir / name, index=False)
    return status


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)
    frozen = load_frozen_config(registry, STAGE)

    summary = {}
    for key, bcfg in backbones_of(registry):
        print(f"[test_run{STAGE}] test inference (CPU: E1/E2/E3) for {key}...")
        summary[key] = process_backbone(key, bcfg, frozen["backbones"][key], registry)

    write_json(resolve(registry["output_root"]) / "step3a_summary.json", summary)
    print(f"[test_run{STAGE}] OK -- wrote per-backbone CSVs and step3a_summary.json")


if __name__ == "__main__":
    main()
