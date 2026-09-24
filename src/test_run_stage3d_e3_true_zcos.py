#!/usr/bin/env python3
import argparse

import numpy as np
import pandas as pd

from random_null_stats import cosine_null_stats_matrix  # noqa: E402

from test_run_common import (backbones_of, load_registry, output_dir,
                              resolve, warn, write_json)

STAGE = "3d"
PRIMARY_ALPHA = 1.0
PRIMARY_STREAM = "FULL"


def process_backbone(key, bcfg):
    out_dir = output_dir(bcfg)
    draw_path = out_dir / "test_e3_random_null_per_draw.parquet"
    obs_path = out_dir / "test_exp4_steering.csv"
    if not draw_path.exists():
        return {"status": "NOT_YET_AVAILABLE", "reason": f"{draw_path} missing -- run Stage 3c first"}
    if not obs_path.exists():
        return {"status": "NOT_YET_AVAILABLE", "reason": f"{obs_path} missing -- run Stage 3b first"}

    draws = pd.read_parquet(draw_path)
    draws = draws[(draws["stream"] == PRIMARY_STREAM) & (np.isclose(draws["alpha"], PRIMARY_ALPHA))]
    if draws.empty:
        return {"status": "NOT_YET_AVAILABLE", "reason": f"no alpha=={PRIMARY_ALPHA} rows in {draw_path}"}

    obs = pd.read_csv(obs_path)
    obs = obs[(obs["stream"] == PRIMARY_STREAM) & (np.isclose(obs["alpha"], PRIMARY_ALPHA))].reset_index(drop=True)
    if obs.empty:
        return {"status": "NOT_YET_AVAILABLE", "reason": f"no alpha=={PRIMARY_ALPHA} rows in {obs_path}"}

    null_by_key = {
        k: g.sort_values("direction_draw")["cosine_AD_random"].to_numpy()
        for k, g in draws.groupby(["condition", "participant_id"], sort=False)
    }
    missing = [tuple(r) for r in obs[["condition", "participant_id"]].itertuples(index=False)
               if tuple(r) not in null_by_key]
    if missing:
        return {"status": "FAILED", "reason": f"{len(missing)} observed row(s) have no Stage 3c draws, "
                                               f"e.g. {missing[:3]}"}

    draw_counts = {k: len(v) for k, v in null_by_key.items()}
    n_draws_mode = max(set(draw_counts.values()), key=list(draw_counts.values()).count)
    if any(n != n_draws_mode for n in draw_counts.values()):
        warn(STAGE, f"{key}: not every (condition, participant_id) group has {n_draws_mode} draws")

    null = np.stack([null_by_key[(r.condition, r.participant_id)] for r in obs.itertuples(index=False)])
    stats = cosine_null_stats_matrix(obs["cosine_ad_std"].to_numpy(), null)

    out_df = pd.concat([obs[["backbone", "stream", "condition", "participant_id",
                             "layer_k", "cosine_ad_std"]].reset_index(drop=True), stats], axis=1)
    out_df.to_csv(out_dir / "test_e4_repr_true_random_null.csv", index=False)
    return {"status": "ok", "n_rows": len(out_df), "n_draws": int(n_draws_mode)}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)

    summary = {}
    for key, bcfg in backbones_of(registry):
        print(f"[test_run{STAGE}] E4-repr TRUE-REPLAY z_A (CPU) for {key}...")
        summary[key] = process_backbone(key, bcfg)
        print(f"  {summary[key]}")

    write_json(resolve(registry["output_root"]) / "step3d_e4_repr_true_zcos_summary.json", summary)
    print(f"[test_run{STAGE}] OK -- wrote per-backbone test_e4_repr_true_random_null.csv where available")


if __name__ == "__main__":
    main()
