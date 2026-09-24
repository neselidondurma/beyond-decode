#!/usr/bin/env python3
import argparse

import numpy as np
import pandas as pd

from step9_steering import load_readout, random_directions  # noqa: E402
from random_null_stats import cosine_null_stats_matrix  # noqa: E402

from test_run_common import (backbones_of, load_frozen_config, load_registry,
                              load_yaml, output_dir, resolve, warn, write_json)

STAGE = "4b"
TEST_E4_BASE_SEED = 20260920
N_DRAWS = 100
PRIMARY_ALPHA = 1.0


def load_readouts(bcfg, streams, exp3b_cfg):
    out_dir = output_dir(bcfg)
    readouts = {}
    for stream in streams:
        model_path = out_dir / "models" / f"ad_readout_{stream}.joblib"
        if model_path.exists():
            readouts[stream] = load_readout(str(model_path), exp3b_cfg, STAGE)
    return readouts


def null_cosines_for_group(coef_ad, w_norm, n_rows_seed_parts, dim, n_draws=N_DRAWS):
    out = np.empty((len(n_rows_seed_parts), n_draws), dtype=np.float64)
    for i, parts in enumerate(n_rows_seed_parts):
        R = random_directions(n_draws, dim, TEST_E4_BASE_SEED, *parts)
        proj = R @ coef_ad
        out[i, :] = proj / w_norm if w_norm > 0 else np.nan
    return out


def score_e4_input(key, bcfg, exp3b_cfg, readouts):
    out_dir = output_dir(bcfg)
    path = out_dir / "test_exp3_alignment.csv"
    if not path.exists():
        return None, {"status": "NOT_YET_AVAILABLE", "reason": f"{path} missing -- run Stage 3a first"}
    df = pd.read_csv(path)
    df = df[df["stream"].isin(readouts)].reset_index(drop=True)
    seed_parts = [("E4_TEST_INPUT", key, r.stream, r.condition, int(r.layer), "TEST", r.participant_id)
                  for r in df.itertuples(index=False)]
    dims = {stream: readouts[stream]["coef_ad"].shape[0] for stream in readouts}
    if len(set(dims.values())) != 1:
        warn(STAGE, f"{key}: E4-input readouts have different dims across streams: {dims}")
    null_blocks = []
    for stream, g in df.groupby("stream"):
        coef_ad, w_norm = readouts[stream]["coef_ad"], float(np.linalg.norm(readouts[stream]["coef_ad"]))
        parts = [("E4_TEST_INPUT", key, stream, r.condition, int(r.layer), "TEST", r.participant_id)
                 for r in g.itertuples(index=False)]
        null_blocks.append((g.index, null_cosines_for_group(coef_ad, w_norm, parts, coef_ad.shape[0])))
    null = np.empty((len(df), N_DRAWS), dtype=np.float64)
    for idx, block in null_blocks:
        null[idx, :] = block
    stats = cosine_null_stats_matrix(df["cosine_ad_std"].to_numpy(), null)
    out_df = pd.concat([df[["backbone", "stream", "condition", "participant_id", "layer",
                            "cosine_ad_std"]].reset_index(drop=True), stats], axis=1)
    out_df.to_csv(out_dir / "test_e4_input_random_null.csv", index=False)
    return out_df, {"status": "ok", "n_rows": len(out_df), "n_draws": N_DRAWS, "base_seed": TEST_E4_BASE_SEED}


def score_e4_repr(key, bcfg, exp3b_cfg, readouts):
    out_dir = output_dir(bcfg)
    path = out_dir / "test_exp4_steering.csv"
    if not path.exists():
        return None, {"status": "NOT_YET_AVAILABLE", "reason": f"{path} missing -- run Stage 3b first"}
    df = pd.read_csv(path)
    if "cosine_ad_std" not in df.columns:
        return None, {"status": "STALE", "reason": f"{path} has no cosine_ad_std column -- "
                                                     f"Stage 3b must be rerun with current code"}
    df = df[(np.isclose(df["alpha"], PRIMARY_ALPHA)) & (df["stream"].isin(readouts))].reset_index(drop=True)
    if df.empty:
        return None, {"status": "NOT_YET_AVAILABLE", "reason": f"no alpha=={PRIMARY_ALPHA} rows in {path}"}
    null_blocks = []
    for stream, g in df.groupby("stream"):
        coef_ad, w_norm = readouts[stream]["coef_ad"], float(np.linalg.norm(readouts[stream]["coef_ad"]))
        parts = [("E4_TEST_REPR", key, stream, r.condition, int(r.layer_k), "TEST", r.participant_id)
                 for r in g.itertuples(index=False)]
        null_blocks.append((g.index, null_cosines_for_group(coef_ad, w_norm, parts, coef_ad.shape[0])))
    null = np.empty((len(df), N_DRAWS), dtype=np.float64)
    for idx, block in null_blocks:
        null[idx, :] = block
    stats = cosine_null_stats_matrix(df["cosine_ad_std"].to_numpy(), null)
    out_df = pd.concat([df[["backbone", "stream", "condition", "participant_id", "layer_k", "alpha",
                            "cosine_ad_std"]].reset_index(drop=True), stats], axis=1)
    out_df.to_csv(out_dir / "test_e4_repr_random_null.csv", index=False)
    return out_df, {"status": "ok", "n_rows": len(out_df), "n_draws": N_DRAWS, "base_seed": TEST_E4_BASE_SEED}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)
    frozen = load_frozen_config(registry, STAGE)

    summary = {}
    for key, bcfg in backbones_of(registry):
        try:
            exp3b_cfg = load_yaml(bcfg["exp3b_config"])
        except FileNotFoundError as e:
            warn(STAGE, f"{key}: exp3b_config missing ({e}) -- skipping")
            summary[key] = {"e4_input": {"status": "NOT_AVAILABLE", "reason": str(e)},
                            "e4_repr": {"status": "NOT_AVAILABLE", "reason": str(e)}}
            continue
        readouts = load_readouts(bcfg, registry["shared"]["streams"], exp3b_cfg)
        print(f"[test_run{STAGE}] E4 random null (CPU) for {key}...")
        _, input_status = score_e4_input(key, bcfg, exp3b_cfg, readouts)
        _, repr_status = score_e4_repr(key, bcfg, exp3b_cfg, readouts)
        summary[key] = {"e4_input": input_status, "e4_repr": repr_status}
        print(f"  e4_input: {input_status}")
        print(f"  e4_repr:  {repr_status}")

    write_json(resolve(registry["output_root"]) / "step4b_e4_random_null_summary.json", summary)
    print(f"[test_run{STAGE}] OK -- wrote per-backbone test_e4_{{input,repr}}_random_null.csv")


if __name__ == "__main__":
    main()
