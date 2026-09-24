#!/usr/bin/env python3
import argparse
import platform
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step8_geometry import (ad_logit, ad_prediction, ad_probability, fail,      # noqa: E402
                            git_commit, load_config,
                            load_layer_embedding, load_readout, near_zero_mask,
                            resolve, resolve_layers, rowwise_cosine,
                            write_json)

STAGE = "b"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step8_exp3a.yaml")
    parser.add_argument("--num-shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out, inp = cfg["outputs"], cfg["input"]
    streams = cfg["streams"]
    layers = resolve_layers(cfg)
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    conditions = exp_control.active_intervention_ids(exp_ctrl)
    ident = cfg["geometry"]["identity_check"]

    index_path = resolve(out["geometry_index_csv"])
    if not index_path.exists():
        fail(STAGE, f"{out['geometry_index_csv']} not found -- run "
                    f"01_build_geometry_index.sh first")
    index = pd.read_csv(index_path)
    if (index["status"] != "ok").any():
        fail(STAGE, "the geometry index contains non-ok rows -- 8a should have stopped the "
                    "pipeline")
    if (index["partition"] != cfg["partition"]["use"]).any():
        fail(STAGE, f"non-{cfg['partition']['use']} row in the geometry index")

    Path(resolve(out["shard_dir"])).mkdir(parents=True, exist_ok=True)
    Path(resolve(out["displacement_dir"])).mkdir(parents=True, exist_ok=True)

    units = [(s, l, c) for s in streams for l in layers for c in conditions]
    if cfg["sharding"]["stride"]:
        mine = units[args.shard::args.num_shards]
    else:
        lo = args.shard * len(units) // args.num_shards
        hi = (args.shard + 1) * len(units) // args.num_shards
        mine = units[lo:hi]
    print(f"[shard {args.shard}/{args.num_shards}] owns {len(mine)} of {len(units)} unit(s): "
          f"{', '.join(f'{s}/L{l:02d}/{c}' for s, l, c in mine)}")

    rows = []
    started = time.time()
    readout_cache = {}
    n_identity_violations = 0

    for stream, layer, condition in mine:
        t0 = time.time()
        sub = index[(index["stream"] == stream) & (index["layer"] == layer)
                    & (index["condition"] == condition)].sort_values("participant_id")
        if not len(sub):
            fail(STAGE, f"no index rows for {stream}/{layer}/{condition}")
        n = len(sub)
        dim = cfg["layers"]["hidden_dim"]

        H0 = np.empty((n, dim), dtype=np.float64)
        H1 = np.empty((n, dim), dtype=np.float64)
        for i, r in enumerate(sub.itertuples(index=False)):
            H0[i] = load_layer_embedding(r.original_feature_path, layer, cfg, STAGE)
            H1[i] = load_layer_embedding(r.intervened_feature_path, layer, cfg, STAGE)

        D = H1 - H0
        d_norm = np.linalg.norm(D, axis=1)

        defined, floor, median_norm = near_zero_mask(d_norm, cfg)

        cos_primary = np.full(n, np.nan)
        proj_primary = np.full(n, np.nan)
        cos_std = np.full(n, np.nan)
        proj_std = np.full(n, np.nan)
        d_norm_std = np.full(n, np.nan)
        w_dot_d = np.full(n, np.nan)
        z0 = np.full(n, np.nan)
        z1 = np.full(n, np.nan)
        p0 = np.full(n, np.nan)
        p1 = np.full(n, np.nan)
        yhat0 = np.full(n, -1, dtype=int)
        yhat1 = np.full(n, -1, dtype=int)
        w_eff_norm = np.full(n, np.nan)
        coef_norm_arr = np.full(n, np.nan)
        coef_dot_d_std = np.full(n, np.nan)
        orient = np.full(n, np.nan)

        folds = sorted(set(int(f) for f in sub["outer_fold"]))
        w_eff_by_fold, coef_ad_by_fold, scale_by_fold, meta_by_fold = {}, {}, {}, {}
        for k in folds:
            sel = (sub["outer_fold"].to_numpy() == k)
            model_path = sub.loc[sel, "model_path"].iloc[0]
            paths = set(sub.loc[sel, "model_path"])
            if len(paths) != 1:
                fail(STAGE, f"{stream}/{layer}/{condition} fold {k}: {len(paths)} distinct "
                            f"model paths; every subject of a fold must be scored by ONE "
                            f"frozen model")
            if model_path not in readout_cache:
                readout_cache[model_path] = load_readout(model_path, cfg, STAGE)
            rd = readout_cache[model_path]
            w_eff = rd["w_eff"]
            w_eff_by_fold[k] = w_eff
            coef_ad_by_fold[k] = rd["coef_ad"]
            scale_by_fold[k] = rd["scale_"]
            meta_by_fold[k] = {
                "model_path": model_path,
                "ad_orientation_sign": rd["ad_orientation_sign"],
                "w_eff_norm": rd["w_eff_norm"],
                "coef_norm": rd["coef_norm"],
            }

            Dk = D[sel]
            w_dot_d[sel] = Dk @ w_eff
            proj_primary[sel] = (Dk @ w_eff) / rd["w_eff_norm"]
            cos_primary[sel] = rowwise_cosine(Dk, w_eff, valid=defined[sel])

            Dk_std = Dk / rd["scale_"]
            d_norm_std[sel] = np.linalg.norm(Dk_std, axis=1)
            coef_dot_d_std[sel] = Dk_std @ rd["coef_ad"]
            coef_norm_arr[sel] = rd["coef_norm"]
            proj_std[sel] = coef_dot_d_std[sel] / rd["coef_norm"]
            cos_std[sel] = rowwise_cosine(Dk_std, rd["coef_ad"], valid=defined[sel])

            z0[sel] = ad_logit(rd, H0[sel])
            z1[sel] = ad_logit(rd, H1[sel])
            p0[sel] = ad_probability(rd, H0[sel])
            p1[sel] = ad_probability(rd, H1[sel])
            yhat0[sel] = ad_prediction(rd, H0[sel])
            yhat1[sel] = ad_prediction(rd, H1[sel])
            w_eff_norm[sel] = rd["w_eff_norm"]
            orient[sel] = rd["ad_orientation_sign"]

        dz_direct = z1 - z0
        identity_err = np.abs(w_dot_d - dz_direct)
        tol = float(ident["atol"]) + float(ident["rtol"]) * np.abs(dz_direct)
        identity_ok = identity_err <= tol
        n_bad = int((~identity_ok).sum())
        n_identity_violations += n_bad
        if n_bad and ident.get("fail_on_violation", True):
            worst = int(np.argmax(identity_err))
            fail(STAGE,
                 f"{stream}/{layer}/{condition}: w_eff . d does not match the frozen "
                 f"pipeline's own logit change on {n_bad}/{n} subject(s); worst "
                 f"|error| = {identity_err[worst]:.3e} for "
                 f"{sub['participant_id'].iloc[worst]}. This is a COORDINATE-SYSTEM or "
                 f"ORIENTATION error, not a result -- investigate before reporting anything "
                 f".")

        delta_z_ad = dz_direct
        delta_m_ad = dz_direct / coef_norm_arr
        delta_z_identity_error = np.abs(coef_dot_d_std - dz_direct)
        delta_m_identity_error = np.abs(delta_m_ad - proj_std)
        std_tol = float(ident["atol"]) + float(ident["rtol"]) * np.abs(dz_direct)
        n_bad_std = int((delta_z_identity_error > std_tol).sum())
        if n_bad_std and ident.get("fail_on_violation", True):
            worst = int(np.argmax(delta_z_identity_error))
            fail(STAGE,
                 f"{stream}/{layer}/{condition}: coef_ad . d_hat (standardised space) does "
                 f"not match the frozen pipeline's own logit change on {n_bad_std}/{n} "
                 f"subject(s); worst |error| = {delta_z_identity_error[worst]:.3e} for "
                 f"{sub['participant_id'].iloc[worst]}. This is a COORDINATE-SYSTEM or "
                 f"ORIENTATION error, not a result -- investigate before reporting anything "
                 f".")

        for i, r in enumerate(sub.itertuples(index=False)):
            rows.append({
                "participant_id": r.participant_id,
                "partition": r.partition,
                "outer_fold": int(r.outer_fold),
                "diagnosis": r.diagnosis,
                "diagnosis_display": r.diagnosis_display,
                "stream": stream, "layer": int(layer), "layer_id": r.layer_id,
                "analysis_role": r.analysis_role,
                "condition": condition,
                "reference_condition": r.reference_condition,
                "intervention_orientation": r.intervention_orientation,
                "coordinate_system": cfg["readout"]["coordinate_system"],
                "ad_orientation_sign": float(orient[i]),
                "model_path": r.model_path,
                "d_norm": float(d_norm[i]),
                "w_eff_norm": float(w_eff_norm[i]),
                "signed_cosine": float(cos_primary[i]),
                "signed_projection": float(proj_primary[i]),
                "signed_cosine_standardized": float(cos_std[i]),
                "signed_projection_standardized": float(proj_std[i]),
                "d_norm_standardized": float(d_norm_std[i]),
                "w_dot_d": float(w_dot_d[i]),
                "z_original": float(z0[i]),
                "z_intervened": float(z1[i]),
                "delta_z_direct": float(dz_direct[i]),
                "identity_abs_error": float(identity_err[i]),
                "identity_ok": bool(identity_ok[i]),
                "p_ad_original": float(p0[i]),
                "p_ad_intervened": float(p1[i]),
                "delta_p_ad": float(p1[i] - p0[i]),
                "pred_original": int(yhat0[i]),
                "pred_intervened": int(yhat1[i]),
                "prediction_flip": int(yhat0[i] != yhat1[i]),
                "near_zero_displacement": bool(not defined[i]),
                "cosine_defined": bool(defined[i] and np.isfinite(cos_primary[i])),
                "status": "ok",
                "intervention_type": "input",
                "shift_norm_std": float(d_norm_std[i]),
                "cosine_ad_std": float(cos_std[i]),
                "w_norm": float(coef_norm_arr[i]),
                "delta_z_ad": float(delta_z_ad[i]),
                "delta_m_ad": float(delta_m_ad[i]),
                "delta_z_identity_error": float(delta_z_identity_error[i]),
                "delta_m_identity_error": float(delta_m_identity_error[i]),
            })

        npz_path = resolve(out["displacement_pattern"].format(
            stream=stream, layer_id=sub["layer_id"].iloc[0], condition=condition))
        np.savez_compressed(
            npz_path,
            d=D.astype(np.float64),
            h_original=H0.astype(np.float64),
            participant_id=np.array(sub["participant_id"].tolist(), dtype="U32"),
            outer_fold=sub["outer_fold"].to_numpy().astype(np.int64),
            diagnosis=np.array(sub["diagnosis"].tolist(), dtype="U8"),
            fold_ids=np.array(folds, dtype=np.int64),
            w_eff=np.stack([w_eff_by_fold[k] for k in folds]).astype(np.float64),
            coef_ad=np.stack([coef_ad_by_fold[k] for k in folds]).astype(np.float64),
            scale_=np.stack([scale_by_fold[k] for k in folds]).astype(np.float64),
            coef_norm=np.array([meta_by_fold[k]["coef_norm"] for k in folds],
                               dtype=np.float64),
            ad_orientation_sign=np.array([meta_by_fold[k]["ad_orientation_sign"]
                                          for k in folds], dtype=np.float64),
            z_original=z0, z_intervened=z1, delta_z_direct=dz_direct,
            near_zero_floor=np.array([floor]), median_d_norm=np.array([median_norm]),
            cosine_defined=defined,
        )
        print(f"[unit] {stream}/{sub['layer_id'].iloc[0]}/{condition}: n={n}, "
              f"median ||d||={median_norm:.4f}, near-zero floor={floor:.3e}, "
              f"{int((~defined).sum())} undefined cosine(s), "
              f"max identity |error|={identity_err.max():.3e}, "
              f"{time.time() - t0:.1f}s")

    df = pd.DataFrame(rows)
    if len(df):
        df = df[out["subject_columns"]]
    shard_path = resolve(out["shard_geometry_pattern"].format(shard=args.shard))
    df.to_csv(shard_path, index=False)

    meta_path = write_json(out["shard_metadata_pattern"].format(shard=args.shard), {
        "stage": "step8b_compute_geometry",
        "shard": args.shard, "num_shards": args.num_shards,
        "units": [f"{s}/L{l:02d}/{c}" for s, l, c in mine], "n_units": len(mine),
        "n_units_total": len(units), "n_rows": len(df),
        "coordinate_system": cfg["readout"]["coordinate_system"],
        "w_eff_formula": cfg["readout"]["w_eff_formula"],
        "intervention_orientation": cfg["interventions"]["orientation"],
        "identity_violations": n_identity_violations,
        "identity_atol": ident["atol"], "identity_rtol": ident["rtol"],
        "models_refitted": 0, "final_test_used": False,
        "elapsed_sec": round(time.time() - started, 1), "device": "cpu",
        "host": platform.node(), "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__,
        "git_commit": git_commit(),
    })

    print()
    print(f"shard {args.shard}: {len(mine)} unit(s), {len(df)} subject rows in "
          f"{round(time.time() - started, 1)}s")
    print(f"  geometry      = {shard_path}")
    print(f"  displacements = {out['displacement_dir']}/")
    print(f"  metadata      = {meta_path}")
    print(f"  identity      = {len(df) - n_identity_violations}/{len(df)} within tolerance "
          f"(a LINEAR IDENTITY, not evidence -- see the report)")


if __name__ == "__main__":
    main()
