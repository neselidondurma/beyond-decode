#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step8_geometry import (apply_controls_on, empirical_p, fail, git_commit,    # noqa: E402
                            layer_id_of, load_config, resolve, resolve_layers,
                            rowwise_cosine, safe_cosine, sign_flip_matrix,
                            write_json)

STAGE = "d"


def standardized_mean(v):
    v = np.asarray(v, dtype=np.float64)
    v = v[np.isfinite(v)]
    if v.size < 2:
        return np.nan
    sd = v.std(ddof=1)
    if sd == 0:
        return np.nan
    return float(v.mean() / (sd / np.sqrt(v.size)))


def load_unit(cfg, stream, layer, condition):
    out = cfg["outputs"]
    path = resolve(out["displacement_pattern"].format(
        stream=stream, layer_id=layer_id_of(cfg, layer), condition=condition))
    if not path.exists():
        fail(STAGE, f"{path} not found -- run 02_compute_geometry.sh first")
    z = np.load(path, allow_pickle=False)
    return {k: z[k] for k in z.files}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step8_exp3a.yaml")
    args = parser.parse_args()

    cfg = apply_controls_on(load_config(resolve(args.config)))
    inp, out, nulls = cfg["input"], cfg["outputs"], cfg["nulls"]
    streams = cfg["streams"]
    layers = resolve_layers(cfg)
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    primary_layer = exp_ctrl["layers"]["readout_layer"]
    conditions = exp_control.active_intervention_ids(exp_ctrl)
    chunk = int(nulls["chunk_size"])
    store = nulls["store_draws"]

    subj_path = resolve(out["subject_csv"])
    if not subj_path.exists():
        fail(STAGE, f"{out['subject_csv']} not found -- run 03_aggregate_geometry.sh first")
    subj = pd.read_csv(subj_path)

    test_rows, draw_rows, dirgen_rows, pair_rows = [], [], [], []
    pairing_invariance_max_drift = 0.0
    family_std_null = {s: {} for s in streams}
    family_std_obs = {s: {} for s in streams}
    family_std_null_stdspace = {s: {} for s in streams}
    family_std_obs_stdspace = {s: {} for s in streams}
    d_train_by_key = {}

    for stream in streams:
        for layer in layers:
            for condition in conditions:
                key = (stream, layer, condition)
                u = load_unit(cfg, stream, layer, condition)
                D = u["d"]
                H0 = u["h_original"]
                folds = u["outer_fold"].astype(int)
                fold_ids = u["fold_ids"].astype(int)
                W = u["w_eff"]
                w_by_fold = {int(k): W[i] for i, k in enumerate(fold_ids)}
                if "coef_ad" not in u or "scale_" not in u:
                    fail(STAGE, f"{key}: displacement npz has no coef_ad/scale_ -- re-run "
                                f"02_compute_geometry.sh to regenerate it with the "
                                f"standardized-space fields")
                CA = u["coef_ad"]
                SC = u["scale_"]
                CN = u["coef_norm"]
                coef_ad_by_fold = {int(k): CA[i] for i, k in enumerate(fold_ids)}
                scale_by_fold = {int(k): SC[i] for i, k in enumerate(fold_ids)}
                coef_norm_by_fold = {int(k): float(CN[i]) for i, k in enumerate(fold_ids)}
                pids = [str(x) for x in u["participant_id"]]
                defined = u["cosine_defined"].astype(bool)
                n = D.shape[0]

                g = subj[(subj["stream"] == stream) & (subj["layer"] == layer)
                         & (subj["condition"] == condition)].sort_values("participant_id")
                if list(g["participant_id"]) != sorted(pids):
                    fail(STAGE, f"{key}: the displacement npz and the subject table disagree "
                                f"on which participants they describe")
                obs_proj = g["signed_projection"].to_numpy(dtype=np.float64)
                obs_cos = g["signed_cosine"].to_numpy(dtype=np.float64)
                obs_dz = g["delta_z_direct"].to_numpy(dtype=np.float64)
                obs_proj_std = g["signed_projection_standardized"].to_numpy(dtype=np.float64)
                obs_cos_std = g["signed_cosine_standardized"].to_numpy(dtype=np.float64)

                obs = {
                    "mean_signed_projection": float(np.nanmean(obs_proj)),
                    "mean_ad_logit_change": float(np.nanmean(obs_dz)),
                    "mean_signed_cosine": float(np.nanmean(obs_cos)),
                    "fraction_projection_positive":
                        float(np.mean(obs_proj[np.isfinite(obs_proj)] > 0)),
                    "standardized_mean_projection": standardized_mean(obs_proj),
                    "mean_signed_projection_stdspace": float(np.nanmean(obs_proj_std)),
                    "mean_signed_cosine_stdspace": float(np.nanmean(obs_cos_std)),
                    "fraction_projection_positive_stdspace":
                        float(np.mean(obs_proj_std[np.isfinite(obs_proj_std)] > 0)),
                    "standardized_mean_projection_stdspace": standardized_mean(obs_proj_std),
                }

                if nulls["sign_flip"]["enabled"]:
                    S = sign_flip_matrix(n, cfg, stream)
                    B = S.shape[0]
                    proj = np.where(np.isfinite(obs_proj), obs_proj, 0.0)
                    dz = np.where(np.isfinite(obs_dz), obs_dz, 0.0)
                    proj_std = np.where(np.isfinite(obs_proj_std), obs_proj_std, 0.0)
                    null_proj = (S * proj).mean(axis=1)
                    null_dz = (S * dz).mean(axis=1)
                    null_proj_std = (S * proj_std).mean(axis=1)
                    flipped = S * proj
                    sd = flipped.std(axis=1, ddof=1)
                    null_std = np.where(sd > 0, flipped.mean(axis=1) / (sd / np.sqrt(n)), np.nan)
                    family_std_null[stream][key] = null_std
                    family_std_obs[stream][key] = obs["standardized_mean_projection"]
                    flipped_std = S * proj_std
                    sd_std = flipped_std.std(axis=1, ddof=1)
                    null_std_stdspace = np.where(sd_std > 0,
                                                 flipped_std.mean(axis=1) / (sd_std / np.sqrt(n)),
                                                 np.nan)
                    family_std_null_stdspace[stream][key] = null_std_stdspace
                    family_std_obs_stdspace[stream][key] = obs["standardized_mean_projection_stdspace"]

                    for stat, observed, null in (
                            ("mean_signed_projection", obs["mean_signed_projection"], null_proj),
                            ("mean_ad_logit_change", obs["mean_ad_logit_change"], null_dz),
                            ("mean_signed_projection_stdspace",
                             obs["mean_signed_projection_stdspace"], null_proj_std)):
                        p, cnt, floor = empirical_p(observed, null,
                                                    two_sided=nulls["sign_flip"]["two_sided"])
                        test_rows.append(dict(
                            null_type="sign_flip", stream=stream, layer=layer,
                            layer_id=layer_id_of(cfg, layer),
                            analysis_role=g["analysis_role"].iloc[0],
                            condition=condition, statistic=stat, observed=observed,
                            n_draws=B, p_empirical=p, p_floor=floor, n_at_least=cnt,
                            p_max_statistic=np.nan, two_sided=True,
                            null_mean=float(np.nanmean(null)), null_sd=float(np.nanstd(null)),
                            null_q025=float(np.nanpercentile(null, 2.5)),
                            null_q975=float(np.nanpercentile(null, 97.5)),
                            note=("mean(dz) = ||w_eff|| * mean(projection) exactly, so these "
                                  "two rows are the SAME test on two scales"
                                  if stat != "mean_signed_projection_stdspace" else
                                  "PRIMARY: coef_ad-space projection, the coordinate system the "
                                  "frozen classifier actually decides in"),
                        ))
                    if store["enabled"] and store["sign_flip"] == "mean_signed_projection":
                        for b, v in enumerate(null_proj):
                            draw_rows.append(dict(null_type="sign_flip", stream=stream,
                                                  layer=layer, condition=condition,
                                                  statistic="mean_signed_projection",
                                                  draw=b, value=float(v)))
                        for b, v in enumerate(null_proj_std):
                            draw_rows.append(dict(null_type="sign_flip", stream=stream,
                                                  layer=layer, condition=condition,
                                                  statistic="mean_signed_projection_stdspace",
                                                  draw=b, value=float(v)))

                if nulls["pairing_permutation"]["enabled"]:
                    pp = nulls["pairing_permutation"]
                    B = int(pp["n_permutations"])
                    rng = np.random.default_rng(int(pp["seed"]))
                    H1 = H0 + D
                    idx_by_fold = {int(k): np.where(folds == int(k))[0] for k in fold_ids}
                    w_rows = np.stack([w_by_fold[int(k)] for k in folds])
                    w_norms = np.linalg.norm(w_rows, axis=1)
                    coef_rows = np.stack([coef_ad_by_fold[int(k)] for k in folds])
                    scale_rows = np.stack([scale_by_fold[int(k)] for k in folds])
                    coef_norms = np.linalg.norm(coef_rows, axis=1)

                    n_cos = np.empty(B); n_frac = np.empty(B)
                    n_std = np.empty(B); n_meanproj = np.empty(B)
                    n_cos_std = np.empty(B); n_frac_std = np.empty(B)
                    n_std_stdspace = np.empty(B); n_meanproj_std = np.empty(B)
                    for b in range(B):
                        perm = np.arange(n)
                        for k, ii in idx_by_fold.items():
                            if ii.size < 2:
                                continue
                            q = rng.permutation(ii)
                            if pp["derangement"]:
                                for _ in range(10):
                                    if not np.any(q == ii):
                                        break
                                    q = rng.permutation(ii)
                            perm[ii] = q
                        Dp = H1[perm] - H0
                        dot = np.einsum("ij,ij->i", Dp, w_rows)
                        proj_p = dot / w_norms
                        norms = np.linalg.norm(Dp, axis=1)
                        cos_p = np.full(n, np.nan)
                        ok = norms > 0
                        cos_p[ok] = dot[ok] / (norms[ok] * w_norms[ok])
                        n_cos[b] = np.nanmean(cos_p)
                        n_frac[b] = np.mean(proj_p > 0)
                        n_std[b] = standardized_mean(proj_p)
                        n_meanproj[b] = float(np.mean(proj_p))

                        Dp_std = Dp / scale_rows
                        dot_std = np.einsum("ij,ij->i", Dp_std, coef_rows)
                        proj_p_std = dot_std / coef_norms
                        norms_std = np.linalg.norm(Dp_std, axis=1)
                        cos_p_std = np.full(n, np.nan)
                        ok_std = norms_std > 0
                        cos_p_std[ok_std] = dot_std[ok_std] / (norms_std[ok_std] * coef_norms[ok_std])
                        n_cos_std[b] = np.nanmean(cos_p_std)
                        n_frac_std[b] = np.mean(proj_p_std > 0)
                        n_std_stdspace[b] = standardized_mean(proj_p_std)
                        n_meanproj_std[b] = float(np.mean(proj_p_std))

                    if pp["assert_mean_projection_invariant"]:
                        drift = float(np.max(np.abs(n_meanproj - obs["mean_signed_projection"])))
                        pairing_invariance_max_drift = max(pairing_invariance_max_drift, drift)
                        drift_std = float(np.max(np.abs(
                            n_meanproj_std - obs["mean_signed_projection_stdspace"])))
                        pairing_invariance_max_drift = max(pairing_invariance_max_drift, drift_std)
                        if drift > float(pp["invariance_atol"]) or drift_std > float(pp["invariance_atol"]):
                            fail(STAGE,
                                 f"{key}: the pairing permutation changed the mean projection by "
                                 f"{drift:.3e} (raw) / {drift_std:.3e} (standardized), but "
                                 f"permuting the pairing leaves it EXACTLY invariant in both "
                                 f"spaces. Either the permutation crossed a fold boundary or it "
                                 f"is not a permutation.")
                        print(f"[pairing] {stream}/{condition}: mean projection invariant to "
                              f"{drift:.2e} (raw) / {drift_std:.2e} (standardized) over {B} "
                              f"permutations (as it must be)")

                    for stat, observed, null in (
                            ("mean_signed_cosine", obs["mean_signed_cosine"], n_cos),
                            ("fraction_projection_positive",
                             obs["fraction_projection_positive"], n_frac),
                            ("standardized_mean_projection",
                             obs["standardized_mean_projection"], n_std),
                            ("mean_signed_cosine_stdspace",
                             obs["mean_signed_cosine_stdspace"], n_cos_std),
                            ("fraction_projection_positive_stdspace",
                             obs["fraction_projection_positive_stdspace"], n_frac_std),
                            ("standardized_mean_projection_stdspace",
                             obs["standardized_mean_projection_stdspace"], n_std_stdspace)):
                        centre = float(np.nanmean(null))
                        p, cnt, floor = empirical_p(observed - centre, null - centre,
                                                    two_sided=pp["two_sided"])
                        test_rows.append(dict(
                            null_type="pairing_permutation", stream=stream, layer=layer,
                            layer_id=layer_id_of(cfg, layer),
                            analysis_role=g["analysis_role"].iloc[0],
                            condition=condition, statistic=stat, observed=observed,
                            n_draws=B, p_empirical=p, p_floor=floor, n_at_least=cnt,
                            p_max_statistic=np.nan, two_sided=True,
                            null_mean=centre, null_sd=float(np.nanstd(null)),
                            null_q025=float(np.nanpercentile(null, 2.5)),
                            null_q975=float(np.nanpercentile(null, 97.5)),
                            note=("the mean projection is EXACTLY invariant under this null and "
                                  "is therefore not tested by it -- see the report"),
                        ))
                    if store["enabled"] and store["pairing_permutation"] == "mean_signed_cosine":
                        for b, v in enumerate(n_cos):
                            draw_rows.append(dict(null_type="pairing_permutation", stream=stream,
                                                  layer=layer, condition=condition,
                                                  statistic="mean_signed_cosine",
                                                  draw=b, value=float(v)))

                if nulls["random_direction"]["enabled"]:
                    rd = nulls["random_direction"]
                    R = int(rd["n_draws"])
                    rng = np.random.default_rng(int(rd["seed"]))
                    dim = D.shape[1]
                    d_norms = np.linalg.norm(D, axis=1)
                    r_cos = np.empty(R)
                    r_proj = np.empty(R)
                    done = 0
                    while done < R:
                        m = min(chunk, R - done)
                        n_dirs = len(fold_ids) if rd["per_fold_directions"] else 1
                        U = rng.standard_normal((m, n_dirs, dim))
                        if rd.get("orthogonalize_to_w", False):
                            for j, k in enumerate(fold_ids):
                                w = w_by_fold[int(k)] if rd["per_fold_directions"] else W[0]
                                wn = w / np.linalg.norm(w)
                                U[:, j, :] -= np.outer(U[:, j, :] @ wn, wn)
                        U /= np.linalg.norm(U, axis=2, keepdims=True)
                        dots = np.zeros((m, D.shape[0]))
                        for j, k in enumerate(fold_ids):
                            sel = folds == int(k)
                            uj = U[:, j if rd["per_fold_directions"] else 0, :]
                            dots[:, sel] = uj @ D[sel].T
                        with np.errstate(invalid="ignore", divide="ignore"):
                            cosr = np.where(d_norms > 0, dots / d_norms, np.nan)
                        cosr[:, ~defined] = np.nan
                        r_cos[done:done + m] = np.nanmean(cosr, axis=1)
                        r_proj[done:done + m] = dots.mean(axis=1)
                        done += m

                    D_std = np.empty_like(D)
                    for k in fold_ids:
                        sel = folds == int(k)
                        D_std[sel] = D[sel] / scale_by_fold[int(k)]
                    d_norms_std = np.linalg.norm(D_std, axis=1)
                    rng_std = np.random.default_rng(int(rd["seed"]) + 1)
                    r_cos_std = np.empty(R)
                    r_proj_std = np.empty(R)
                    done = 0
                    while done < R:
                        m = min(chunk, R - done)
                        n_dirs = len(fold_ids) if rd["per_fold_directions"] else 1
                        U = rng_std.standard_normal((m, n_dirs, dim))
                        if rd.get("orthogonalize_to_w", False):
                            for j, k in enumerate(fold_ids):
                                c = (coef_ad_by_fold[int(k)] if rd["per_fold_directions"]
                                     else CA[0])
                                cn = c / np.linalg.norm(c)
                                U[:, j, :] -= np.outer(U[:, j, :] @ cn, cn)
                        U /= np.linalg.norm(U, axis=2, keepdims=True)
                        dots = np.zeros((m, D_std.shape[0]))
                        for j, k in enumerate(fold_ids):
                            sel = folds == int(k)
                            uj = U[:, j if rd["per_fold_directions"] else 0, :]
                            dots[:, sel] = uj @ D_std[sel].T
                        with np.errstate(invalid="ignore", divide="ignore"):
                            cosr = np.where(d_norms_std > 0, dots / d_norms_std, np.nan)
                        cosr[:, ~defined] = np.nan
                        r_cos_std[done:done + m] = np.nanmean(cosr, axis=1)
                        r_proj_std[done:done + m] = dots.mean(axis=1)
                        done += m

                    for stat, observed, null in (
                            ("mean_signed_cosine", obs["mean_signed_cosine"], r_cos),
                            ("mean_signed_projection", obs["mean_signed_projection"], r_proj),
                            ("mean_signed_cosine_stdspace",
                             obs["mean_signed_cosine_stdspace"], r_cos_std),
                            ("mean_signed_projection_stdspace",
                             obs["mean_signed_projection_stdspace"], r_proj_std)):
                        p, cnt, floor = empirical_p(observed, null, two_sided=rd["two_sided"])
                        test_rows.append(dict(
                            null_type="random_direction", stream=stream, layer=layer,
                            layer_id=layer_id_of(cfg, layer),
                            analysis_role=g["analysis_role"].iloc[0],
                            condition=condition, statistic=stat, observed=observed,
                            n_draws=R, p_empirical=p, p_floor=floor, n_at_least=cnt,
                            p_max_statistic=np.nan, two_sided=True,
                            null_mean=float(np.nanmean(null)), null_sd=float(np.nanstd(null)),
                            null_q025=float(np.nanpercentile(null, 2.5)),
                            null_q975=float(np.nanpercentile(null, 97.5)),
                            note=("specificity of w_AD among directions of the same space"
                                  if not stat.endswith("_stdspace") else
                                  "PRIMARY: specificity of coef_ad among directions of the "
                                  "same standardized space"),
                        ))
                    if store["enabled"] and store["random_direction"] == "mean_signed_cosine":
                        for b, v in enumerate(r_cos):
                            draw_rows.append(dict(null_type="random_direction", stream=stream,
                                                  layer=layer, condition=condition,
                                                  statistic="mean_signed_cosine",
                                                  draw=b, value=float(v)))
                        for b, v in enumerate(r_cos_std):
                            draw_rows.append(dict(null_type="random_direction", stream=stream,
                                                  layer=layer, condition=condition,
                                                  statistic="mean_signed_cosine_stdspace",
                                                  draw=b, value=float(v)))

                if nulls["direction_generalization"]["enabled"]:
                    for k in fold_ids:
                        k = int(k)
                        tr = folds != k
                        te = folds == k
                        if tr.sum() == 0 or te.sum() == 0:
                            continue
                        d_train = D[tr].mean(axis=0)
                        d_test = D[te].mean(axis=0)
                        w = w_by_fold[k]
                        d_train_by_key[(stream, layer, condition, k)] = d_train
                        obs_test_dz = float(np.nanmean(obs_dz[te]))
                        scale_k = scale_by_fold[k]
                        coef_k = coef_ad_by_fold[k]
                        d_train_std = (D[tr] / scale_k).mean(axis=0)
                        d_test_std = (D[te] / scale_k).mean(axis=0)
                        dirgen_rows.append(dict(
                            stream=stream, layer=layer, layer_id=layer_id_of(cfg, layer),
                            analysis_role=g["analysis_role"].iloc[0], condition=condition,
                            outer_fold=k,
                            n_train_subjects=int(tr.sum()), n_test_subjects=int(te.sum()),
                            direction_estimated_on="outer_train",
                            direction_generalization_cosine=safe_cosine(d_train, d_test),
                            train_direction_ad_cosine=safe_cosine(d_train, w),
                            test_direction_ad_cosine=safe_cosine(d_test, w),
                            d_train_norm=float(np.linalg.norm(d_train)),
                            d_test_norm=float(np.linalg.norm(d_test)),
                            predicted_delta_z=float(w @ d_train),
                            observed_test_delta_z=obs_test_dz,
                            mean_test_projection=float(np.nanmean(obs_proj[te])),
                            direction_generalization_cosine_stdspace=
                                safe_cosine(d_train_std, d_test_std),
                            train_direction_ad_cosine_stdspace=safe_cosine(d_train_std, coef_k),
                            test_direction_ad_cosine_stdspace=safe_cosine(d_test_std, coef_k),
                            d_train_norm_stdspace=float(np.linalg.norm(d_train_std)),
                            d_test_norm_stdspace=float(np.linalg.norm(d_test_std)),
                            mean_test_projection_stdspace=float(np.nanmean(obs_proj_std[te])),
                        ))

    if nulls["sign_flip"]["enabled"] and nulls["sign_flip"]["max_statistic_correction"]:
        for stream in streams:
            members = family_std_null[stream]
            if not members:
                continue
            stack = np.vstack([np.abs(v) for v in members.values()])
            max_null = np.nanmax(stack, axis=0)
            n_members = stack.shape[0]
            for key, observed in family_std_obs[stream].items():
                p, cnt, floor = empirical_p(observed, max_null, two_sided=True)
                s, layer, condition = key
                unc = [r for r in test_rows
                       if r["null_type"] == "sign_flip" and r["stream"] == s
                       and r["layer"] == layer and r["condition"] == condition
                       and r["statistic"] == "mean_signed_projection"]
                bonf = min(1.0, unc[0]["p_empirical"] * n_members) if unc else np.nan
                test_rows.append(dict(
                    null_type="sign_flip_max_statistic", stream=s, layer=layer,
                    layer_id=layer_id_of(cfg, layer),
                    analysis_role=(cfg["layers"]["role_primary"]
                                   if layer == primary_layer
                                   else cfg["layers"]["role_other"]),
                    condition=condition, statistic="standardized_mean_projection",
                    observed=observed, n_draws=int(max_null.size),
                    p_empirical=np.nan, p_floor=floor, n_at_least=cnt,
                    p_max_statistic=p, two_sided=True,
                    null_mean=float(np.nanmean(max_null)), null_sd=float(np.nanstd(max_null)),
                    null_q025=float(np.nanpercentile(max_null, 2.5)),
                    null_q975=float(np.nanpercentile(max_null, 97.5)),
                    note=(f"family-wise over {n_members} member(s) "
                          f"(condition x layer) of stream {s}; "
                          f"Bonferroni reference p = {bonf:.4g}, which decides nothing"),
                ))
            if store["enabled"] and store.get("store_max_statistic", True):
                for b, v in enumerate(max_null):
                    draw_rows.append(dict(null_type="sign_flip_max_statistic", stream=stream,
                                          layer=-1, condition="__family__",
                                          statistic="standardized_mean_projection",
                                          draw=b, value=float(v)))

        for stream in streams:
            members = family_std_null_stdspace[stream]
            if not members:
                continue
            stack = np.vstack([np.abs(v) for v in members.values()])
            max_null = np.nanmax(stack, axis=0)
            n_members = stack.shape[0]
            for key, observed in family_std_obs_stdspace[stream].items():
                p, cnt, floor = empirical_p(observed, max_null, two_sided=True)
                s, layer, condition = key
                unc = [r for r in test_rows
                       if r["null_type"] == "sign_flip" and r["stream"] == s
                       and r["layer"] == layer and r["condition"] == condition
                       and r["statistic"] == "mean_signed_projection_stdspace"]
                bonf = min(1.0, unc[0]["p_empirical"] * n_members) if unc else np.nan
                test_rows.append(dict(
                    null_type="sign_flip_max_statistic", stream=s, layer=layer,
                    layer_id=layer_id_of(cfg, layer),
                    analysis_role=(cfg["layers"]["role_primary"]
                                   if layer == primary_layer
                                   else cfg["layers"]["role_other"]),
                    condition=condition, statistic="standardized_mean_projection_stdspace",
                    observed=observed, n_draws=int(max_null.size),
                    p_empirical=np.nan, p_floor=floor, n_at_least=cnt,
                    p_max_statistic=p, two_sided=True,
                    null_mean=float(np.nanmean(max_null)), null_sd=float(np.nanstd(max_null)),
                    null_q025=float(np.nanpercentile(max_null, 2.5)),
                    null_q975=float(np.nanpercentile(max_null, 97.5)),
                    note=(f"PRIMARY: family-wise over {n_members} member(s) "
                          f"(condition x layer) of stream {s}, coef_ad-space; "
                          f"Bonferroni reference p = {bonf:.4g}, which decides nothing"),
                ))
            if store["enabled"] and store.get("store_max_statistic", True):
                for b, v in enumerate(max_null):
                    draw_rows.append(dict(null_type="sign_flip_max_statistic", stream=stream,
                                          layer=-1, condition="__family__",
                                          statistic="standardized_mean_projection_stdspace",
                                          draw=b, value=float(v)))

    if nulls["direction_generalization"]["enabled"]:
        for c1, c2 in nulls["direction_generalization"].get("compare_condition_pairs", []):
            for stream in streams:
                for layer in layers:
                    for k in sorted({kk for (s, l, c, kk) in d_train_by_key
                                     if s == stream and l == layer}):
                        a = d_train_by_key.get((stream, layer, c1, k))
                        b = d_train_by_key.get((stream, layer, c2, k))
                        if a is None or b is None:
                            continue
                        pair_rows.append(dict(
                            stream=stream, layer=layer, layer_id=layer_id_of(cfg, layer),
                            outer_fold=k, condition_a=c1, condition_b=c2,
                            direction_estimated_on="outer_train",
                            cosine=safe_cosine(a, b),
                            norm_a=float(np.linalg.norm(a)), norm_b=float(np.linalg.norm(b)),
                        ))

    tests = pd.DataFrame(test_rows)
    tests.to_csv(resolve(out["statistical_tests_csv"]), index=False)
    pd.DataFrame(draw_rows).to_csv(resolve(out["null_distributions_csv"]), index=False)
    pd.DataFrame(dirgen_rows).to_csv(resolve(out["direction_generalization_csv"]), index=False)
    pd.DataFrame(pair_rows).to_csv(resolve(out["direction_pairs_csv"]), index=False)

    cc = cfg["crosscheck"]["exp2"]
    cc_rows, cc_note = [], ""
    exp2_path = resolve(inp["exp2_subject_effects_csv"])
    if not cc["enabled"]:
        cc_note = "disabled in config"
    elif not exp2_path.exists():
        cc_note = (f"SKIPPED: {inp['exp2_subject_effects_csv']} does not exist. Experiment 2 "
                   f"(Step 7) has not been run, so Experiment 3A's delta_z could not be "
                   f"checked against an independently computed one.")
        if cc["required"]:
            fail(STAGE, cc_note)
        print(f"[crosscheck] {cc_note}")
    else:
        e2 = pd.read_csv(exp2_path)
        subj_col = next((c for c in cc["subject_column_candidates"] if c in e2.columns), None)
        cond_col = next((c for c in cc["condition_column_candidates"] if c in e2.columns), None)
        if subj_col is None:
            cc_note = (f"SKIPPED: none of {cc['subject_column_candidates']} is a column of "
                       f"{inp['exp2_subject_effects_csv']}; its columns are "
                       f"{list(e2.columns)}")
            print(f"[crosscheck] {cc_note}")
        else:
            if cond_col is None:
                m = cc["condition_to_concept_severity"]
                if cc["concept_column"] in e2.columns and cc["severity_column"] in e2.columns:
                    inv = {(v["concept"], v["severity"]): k for k, v in m.items()}
                    e2 = e2.copy()
                    e2["__condition"] = [inv.get((c, s)) for c, s in
                                         zip(e2[cc["concept_column"]], e2[cc["severity_column"]])]
                    cond_col = "__condition"
                else:
                    cc_note = (f"SKIPPED: {inp['exp2_subject_effects_csv']} has neither a "
                               f"condition column nor ({cc['concept_column']}, "
                               f"{cc['severity_column']}); its columns are {list(e2.columns)}")
                    print(f"[crosscheck] {cc_note}")
            if cond_col is not None and cc["delta_column"] in e2.columns:
                merged = subj.merge(
                    e2[[subj_col, "stream", "layer", cond_col, cc["delta_column"]]].rename(
                        columns={subj_col: "participant_id", cond_col: "condition",
                                 cc["delta_column"]: "exp2_delta_z"}),
                    on=["participant_id", "stream", "layer", "condition"], how="inner")
                for (stream, layer, cond), gg in merged.groupby(
                        ["stream", "layer", "condition"], sort=True):
                    a = gg["delta_z_direct"].to_numpy(dtype=np.float64)
                    b = gg["exp2_delta_z"].to_numpy(dtype=np.float64)
                    err = np.abs(a - b)
                    tol = float(cc["atol"]) + float(cc["rtol"]) * np.abs(b)
                    flipped = np.abs(a + b)
                    cc_rows.append(dict(
                        stream=stream, layer=layer, condition=cond, n_matched=int(len(gg)),
                        max_abs_error=float(err.max()), mean_abs_error=float(err.mean()),
                        n_within_tolerance=int((err <= tol).sum()),
                        agrees=bool((err <= tol).all()),
                        sign_convention_mismatch=bool(
                            cc["detect_sign_convention_mismatch"]
                            and (err > tol).all() and (flipped <= tol).all()),
                        atol=float(cc["atol"]), rtol=float(cc["rtol"]),
                    ))
                if not cc_rows:
                    cc_note = ("SKIPPED: the Step 7 table shares no "
                               "(participant, stream, layer, condition) row with Step 8")
                print(f"[crosscheck] {len(cc_rows)} unit(s) compared against Experiment 2")
            elif not cc_note:
                cc_note = (f"SKIPPED: {inp['exp2_subject_effects_csv']} has no "
                           f"{cc['delta_column']} column")
                print(f"[crosscheck] {cc_note}")
    cc_df = pd.DataFrame(cc_rows)
    if cc_note and not len(cc_df):
        cc_df = pd.DataFrame([{"status": "skipped", "reason": cc_note}])
    cc_df.to_csv(resolve(out["crosscheck_csv"]), index=False)

    write_json(str(out["run_metadata_json"]).replace(".json", "_nulls.json"), {
        "stage": "step8d_null_controls",
        "nulls": {k: v for k, v in nulls.items() if isinstance(v, dict)},
        "n_test_rows": len(tests), "n_draw_rows": len(draw_rows),
        "n_direction_rows": len(dirgen_rows), "n_pair_rows": len(pair_rows),
        "pairing_invariance_max_drift": pairing_invariance_max_drift,
        "pairing_invariance_atol": float(nulls["pairing_permutation"]["invariance_atol"]),
        "bootstrap_cluster_unit": cfg["uncertainty"]["bootstrap"]["cluster_unit"],
        "crosscheck_status": "skipped" if cc_note else "run",
        "crosscheck_note": cc_note,
        "models_refitted": 0, "final_test_used": False, "device": "cpu",
        "host": platform.node(), "python": platform.python_version(),
        "numpy": np.__version__, "pandas": pd.__version__, "git_commit": git_commit(),
    })

    print()
    print(f"tests       = {out['statistical_tests_csv']} ({len(tests)} rows)")
    print(f"null draws  = {out['null_distributions_csv']} ({len(draw_rows)} rows)")
    print(f"directions  = {out['direction_generalization_csv']} ({len(dirgen_rows)} rows)")
    print(f"pairs       = {out['direction_pairs_csv']} ({len(pair_rows)} rows)")
    print(f"crosscheck  = {out['crosscheck_csv']} "
          f"({'SKIPPED -- ' + cc_note if cc_note else str(len(cc_rows)) + ' unit(s)'})")


if __name__ == "__main__":
    main()
