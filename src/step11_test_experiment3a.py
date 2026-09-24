#!/usr/bin/env python3
import argparse
import hashlib
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step7_permutation_test import build_sign_flips                # noqa: E402
from step9_steering import (ad_logit, cluster_bootstrap_ci, empirical_p,  # noqa: E402
                            load_layer_embedding, load_readout, random_directions)
from step11_common import (bootstrap_shim, fail, git_commit, load_config,  # noqa: E402
                           resolve, sha256_of, write_json)

STAGE = "f"


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def stable_seed_offset(*parts):
    digest = hashlib.sha256("|".join(str(p) for p in parts).encode()).digest()
    return int.from_bytes(digest[:4], "big") % 10_000


def signed_cosine_and_projection(D, w_eff, near_zero_cfg):
    d_norm = np.linalg.norm(D, axis=1)
    w_norm = float(np.linalg.norm(w_eff))
    projection = (D @ w_eff) / w_norm
    median_norm = float(np.median(d_norm))
    floor = max(float(near_zero_cfg["abs_tol"]),
               float(near_zero_cfg["relative_tol_of_median_norm"]) * median_norm)
    defined = d_norm > floor
    with np.errstate(invalid="ignore", divide="ignore"):
        cosine = np.where(defined, (D @ w_eff) / (d_norm * w_norm),
                          float(near_zero_cfg.get("cosine_when_undefined", "nan")))
    return cosine, projection, defined, d_norm, floor


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    inp, part, out, tgt = cfg["input"], cfg["partition"], cfg["outputs"], cfg["target"]
    e3a = cfg["experiment3a_test"]
    fm = cfg["final_models"]
    readout_layer = int(cfg["layers"]["readout_layer"])
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]
    streams = list(cfg["streams"])
    ident = e3a["identity_check"]
    nz = e3a["near_zero_displacement"]
    nulls = e3a["nulls"]

    test_index = read_csv(out["test_index_csv"], "11c")
    test_index = test_index[test_index["participant_included"]].copy()

    models_out = fm["outputs"]
    subject_rows, summary_rows, null_dist_rows, test_rows = [], [], [], []

    for stream in streams:
        model_path = resolve(Path(str(models_out["ad_path_pattern"]).format(
            models_dir=models_out["models_dir"], stream=stream)))
        if not model_path.exists():
            die(f"{model_path} not found -- run 11b first")
        readout = load_readout(model_path, cfg, STAGE)
        w_eff = readout["w_eff"]

        ref_rows = test_index[(test_index["stream"] == stream)
                              & (test_index["condition"] == cfg["reference_condition"])]
        participants = sorted(ref_rows["participant_id"])
        ref_by_pid = dict(zip(ref_rows["participant_id"], ref_rows["feature_path"]))
        diagnosis_of = dict(zip(ref_rows["participant_id"], ref_rows["diagnosis"]))
        H_ref = np.stack([load_layer_embedding(ref_by_pid[p], readout_layer, cfg, STAGE)
                          for p in participants])
        z0 = ad_logit(readout, H_ref)

        per_condition_projection, per_condition_abs_dz = {}, {}
        for condition in conditions:
            cond_rows = test_index[(test_index["stream"] == stream)
                                   & (test_index["condition"] == condition)]
            cond_by_pid = dict(zip(cond_rows["participant_id"], cond_rows["feature_path"]))
            missing = set(participants) - set(cond_by_pid)
            if missing:
                die(f"{stream}/{condition}: missing {condition} feature for {sorted(missing)}")

            H_int = np.stack([load_layer_embedding(cond_by_pid[p], readout_layer, cfg, STAGE)
                              for p in participants])
            D = H_int - H_ref
            cosine, projection, defined, d_norm, floor = signed_cosine_and_projection(D, w_eff, nz)

            z1 = ad_logit(readout, H_int)
            delta_z_direct = z1 - z0
            w_dot_d = D @ w_eff
            identity_err = np.abs(w_dot_d - delta_z_direct)
            tol = float(ident["atol"]) + float(ident["rtol"]) * np.abs(delta_z_direct)
            identity_ok = identity_err <= tol
            n_bad = int((~identity_ok).sum())
            if n_bad and ident.get("fail_on_violation", True):
                die(f"{stream}/{condition}: w_eff.d does not match the frozen pipeline's own "
                    f"logit change for {n_bad}/{len(participants)} subject(s) "
                    f"(max error {float(identity_err.max()):.3e})")

            for i, pid in enumerate(participants):
                subject_rows.append({
                    "participant_id": pid, "partition": part["evaluate_on"], "stream": stream,
                    "condition": condition, "diagnosis": diagnosis_of[pid],
                    "d_norm": float(d_norm[i]), "near_zero_floor": floor,
                    "cosine_defined": bool(defined[i]),
                    "signed_cosine": float(cosine[i]), "signed_projection": float(projection[i]),
                    "delta_z_direct": float(delta_z_direct[i]), "w_dot_d": float(w_dot_d[i]),
                    "identity_abs_error": float(identity_err[i]),
                })

            obs_cos = float(np.nanmean(cosine))
            obs_proj = float(projection.mean())
            obs_dz = float(delta_z_direct.mean())

            geom_frame = pd.DataFrame({
                "participant_id": participants, "partition": part["evaluate_on"],
                "stream": stream, "signed_cosine": cosine, "signed_projection": projection,
            })
            boot = e3a["uncertainty"]["bootstrap"]
            shim = bootstrap_shim(cfg, "DEV")
            shim["uncertainty"] = {"bootstrap": boot}
            cos_ci = cluster_bootstrap_ci(geom_frame, "signed_cosine", shim,
                                          seed_offset=stable_seed_offset(stream, condition, "cos"),
                                          stage=STAGE)
            proj_ci = cluster_bootstrap_ci(geom_frame, "signed_projection", shim,
                                           seed_offset=stable_seed_offset(stream, condition, "proj"),
                                           stage=STAGE)

            summary_rows.append({
                "stream": stream, "condition": condition, "n": len(participants),
                "readout_layer": readout_layer,
                "mean_signed_cosine": obs_cos,
                "ci95_low_signed_cosine": cos_ci["ci_low"], "ci95_high_signed_cosine": cos_ci["ci_high"],
                "mean_signed_projection": obs_proj,
                "ci95_low_signed_projection": proj_ci["ci_low"],
                "ci95_high_signed_projection": proj_ci["ci_high"],
                "mean_ad_logit_change": obs_dz,
                "n_cosine_undefined": int((~defined).sum()),
                "max_identity_abs_error": float(identity_err.max()),
                "coordinate_system": readout["coordinate_system"],
            })
            per_condition_projection[condition] = projection
            per_condition_abs_dz[condition] = delta_z_direct

            if nulls["random_direction"]["enabled"]:
                rd = nulls["random_direction"]
                U = random_directions(int(rd["n_draws"]), w_eff.shape[0], int(rd["seed"]),
                                      stream, condition)
                dots = U @ D.T
                with np.errstate(invalid="ignore", divide="ignore"):
                    cos_r = np.where(defined[None, :], dots / d_norm[None, :], np.nan)
                r_cos = np.nanmean(cos_r, axis=1)
                r_proj = dots.mean(axis=1)
                for stat, observed, null in (("mean_signed_cosine", obs_cos, r_cos),
                                             ("mean_signed_projection", obs_proj, r_proj)):
                    p = empirical_p(observed, null, two_sided=bool(rd["two_sided"]))
                    test_rows.append({
                        "null_type": "random_direction", "stream": stream, "condition": condition,
                        "statistic": stat, "observed": observed, "n_draws": int(rd["n_draws"]),
                        "p_empirical": p, "p_floor": 1.0 / (int(rd["n_draws"]) + 1),
                        "two_sided": bool(rd["two_sided"]),
                        "note": "specificity of w_AD among directions of the same space",
                    })
                    for b, v in enumerate(null):
                        null_dist_rows.append({"null_type": "random_direction", "stream": stream,
                                              "condition": condition, "statistic": stat,
                                              "draw": b, "value": float(v)})

        if nulls["sign_flip"]["enabled"]:
            sf = nulls["sign_flip"]
            S, sign_flip_sha256, subject_sha256 = build_sign_flips(
                participants, int(sf["n_permutations"]), int(sf["seed"]))
            n = len(participants)
            family_null = {"mean_signed_projection": {}, "mean_ad_logit_change": {}}
            family_obs = {"mean_signed_projection": {}, "mean_ad_logit_change": {}}
            for condition in conditions:
                for stat, values in (("mean_signed_projection", per_condition_projection[condition]),
                                     ("mean_ad_logit_change", per_condition_abs_dz[condition])):
                    null_vals = (S * values[None, :]).mean(axis=1)
                    family_null[stat][condition] = null_vals
                    family_obs[stat][condition] = float(values.mean())
                    for b, v in enumerate(null_vals):
                        null_dist_rows.append({"null_type": "sign_flip", "stream": stream,
                                              "condition": condition, "statistic": stat,
                                              "draw": b, "value": float(v)})

            for stat in ("mean_signed_projection", "mean_ad_logit_change"):
                max_null = np.nanmax(np.vstack([np.abs(v) for v in family_null[stat].values()]),
                                     axis=0) if sf.get("max_statistic_correction", True) else None
                for condition in conditions:
                    observed = family_obs[stat][condition]
                    null_vals = family_null[stat][condition]
                    p = empirical_p(observed, null_vals, two_sided=bool(sf["two_sided"]))
                    row = {
                        "null_type": "sign_flip", "stream": stream, "condition": condition,
                        "statistic": stat, "observed": observed,
                        "n_draws": int(sf["n_permutations"]), "p_empirical": p,
                        "p_floor": 1.0 / (int(sf["n_permutations"]) + 1),
                        "two_sided": bool(sf["two_sided"]),
                        "sign_flip_sha256": sign_flip_sha256, "subject_order_sha256": subject_sha256,
                        "note": "",
                    }
                    if max_null is not None:
                        row["p_max_statistic"] = empirical_p(abs(observed), max_null, two_sided=True)
                    test_rows.append(row)

        for condition in conditions:
            s = next(r for r in summary_rows if r["stream"] == stream and r["condition"] == condition)
            print(f"[{stream:4s} {condition:16s}] n={s['n']:2d}  "
                  f"signed_cosine={s['mean_signed_cosine']:+.3f}  "
                  f"signed_projection={s['mean_signed_projection']:+.3f}")

    resolve(e3a["outputs"]["subject_csv"]).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(subject_rows).to_csv(resolve(e3a["outputs"]["subject_csv"]), index=False)
    pd.DataFrame(summary_rows).to_csv(resolve(e3a["outputs"]["summary_csv"]), index=False)
    pd.DataFrame(test_rows).to_csv(
        resolve(e3a["outputs"]["subject_csv"]).parent / "step11_exp3a_statistical_tests.csv",
        index=False)
    pd.DataFrame(null_dist_rows).to_csv(resolve(e3a["outputs"]["null_distributions_csv"]),
                                        index=False)

    write_json(Path(out["step11_dir"]) / "step11f_run_metadata.json", {
        "step": "step11f", "partition": part["evaluate_on"],
        "streams": streams, "conditions": conditions, "readout_layer": readout_layer,
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__,
    })

    print(f"\n[step11f] OK -- {e3a['outputs']['summary_csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
