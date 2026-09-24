#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import balanced_accuracy_score, roc_auc_score

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step7_permutation_test import build_sign_flips, null_abs_t, paired_stats  # noqa: E402
from step9_steering import ad_logit, ad_prediction, ad_probability, empirical_p, load_layer_embedding, load_readout  # noqa: E402
from step11_common import fail, git_commit, load_config, resolve, sha256_of, write_json  # noqa: E402

STAGE = "e"


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def safe_auc(y_true, score):
    if len(set(y_true)) < 2:
        return float("nan")
    return float(roc_auc_score(y_true, score))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    inp, part, out, tgt = cfg["input"], cfg["partition"], cfg["outputs"], cfg["target"]
    e2 = cfg["experiment2_test"]
    fm = cfg["final_models"]
    readout_layer = int(cfg["layers"]["readout_layer"])
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]
    streams = list(cfg["streams"])
    stats_cfg = e2["statistics"]
    ddof = int(stats_cfg["effect"]["std_ddof"])
    ci_level = float(stats_cfg["effect"]["ci"]["level"])

    test_index = read_csv(out["test_index_csv"], "11c")
    test_index = test_index[test_index["participant_included"]].copy()

    models_out = fm["outputs"]
    subject_rows, summary_rows = [], []

    for stream in streams:
        model_path = resolve(Path(str(models_out["ad_path_pattern"]).format(
            models_dir=models_out["models_dir"], stream=stream)))
        if not model_path.exists():
            die(f"{model_path} not found -- run 11b first")
        readout = load_readout(model_path, cfg, STAGE)

        ref_rows = test_index[(test_index["stream"] == stream)
                              & (test_index["condition"] == cfg["reference_condition"])]
        participants = sorted(ref_rows["participant_id"])
        ref_by_pid = dict(zip(ref_rows["participant_id"], ref_rows["feature_path"]))
        diagnosis_of = dict(zip(ref_rows["participant_id"], ref_rows["diagnosis"]))

        H_ref = np.stack([load_layer_embedding(ref_by_pid[p], readout_layer, cfg, STAGE)
                          for p in participants])
        z_clean = ad_logit(readout, H_ref)
        if e2.get("crosscheck_z_clean_against_final_model", True):
            z_clean_again = ad_logit(readout, H_ref)
            max_diff = float(np.max(np.abs(z_clean - z_clean_again)))
            if max_diff > float(e2["crosscheck_tolerance"]):
                die(f"{stream}: z_clean is not deterministic across two calls of the same "
                    f"frozen pipeline (max diff {max_diff:.3e})")
        p_clean = ad_probability(readout, H_ref)
        pred_clean = ad_prediction(readout, H_ref)
        y_true = np.array([1 if diagnosis_of[p] == tgt["positive_class"] else 0
                           for p in participants])
        ba_clean = float(balanced_accuracy_score(y_true, pred_clean))
        auc_clean = safe_auc(y_true, z_clean)

        D = np.empty((len(participants), len(conditions)), dtype=np.float64)
        for j, condition in enumerate(conditions):
            cond_rows = test_index[(test_index["stream"] == stream)
                                   & (test_index["condition"] == condition)]
            cond_by_pid = dict(zip(cond_rows["participant_id"], cond_rows["feature_path"]))
            missing = set(participants) - set(cond_by_pid)
            if missing:
                die(f"{stream}/{condition}: missing {condition} feature for {sorted(missing)}")

            H_deg = np.stack([load_layer_embedding(cond_by_pid[p], readout_layer, cfg, STAGE)
                              for p in participants])
            z_deg = ad_logit(readout, H_deg)
            p_deg = ad_probability(readout, H_deg)
            pred_deg = ad_prediction(readout, H_deg)
            delta_z = z_deg - z_clean
            delta_p = p_deg - p_clean
            flip = (pred_deg != pred_clean).astype(int)
            D[:, j] = delta_z

            for i, pid in enumerate(participants):
                subject_rows.append({
                    "participant_id": pid, "partition": part["evaluate_on"], "stream": stream,
                    "condition": condition, "diagnosis": diagnosis_of[pid],
                    "y_true": int(y_true[i]),
                    "z_clean": float(z_clean[i]), "z_degraded": float(z_deg[i]),
                    "delta_z_ad": float(delta_z[i]),
                    "p_clean": float(p_clean[i]), "p_degraded": float(p_deg[i]),
                    "delta_p_ad": float(delta_p[i]),
                    "pred_clean": int(pred_clean[i]), "pred_degraded": int(pred_deg[i]),
                    "prediction_flip": int(flip[i]),
                })

            ba_deg = float(balanced_accuracy_score(y_true, pred_deg))
            auc_deg = safe_auc(y_true, z_deg)

            n, mean, sd, se, t = paired_stats(delta_z, ddof)
            tcrit = float(stats.t.ppf(1.0 - (1.0 - ci_level) / 2.0, df=n - 1)) if n > 1 else float("nan")
            ci_low, ci_high = mean - tcrit * se, mean + tcrit * se

            summary_rows.append({
                "stream": stream, "condition": condition, "n": n,
                "mean_delta_z_ad": mean, "sd_delta_z_ad": sd, "se_delta_z_ad": se,
                "ci_low": ci_low, "ci_high": ci_high, "t_statistic": t,
                "n_toward_ad": int((delta_z > 0).sum()), "n_away_from_ad": int((delta_z < 0).sum()),
                "balanced_accuracy_clean": ba_clean, "balanced_accuracy_degraded": ba_deg,
                "delta_balanced_accuracy": ba_deg - ba_clean,
                "auc_clean": auc_clean, "auc_degraded": auc_deg, "delta_auc": auc_deg - auc_clean,
                "flip_rate": float(flip.mean()), "n_flips": int(flip.sum()),
                "readout_layer": readout_layer, "correction": "none_single_locked_layer",
            })

        n_perm = int(stats_cfg["permutation"]["n_permutations"])
        seed = int(stats_cfg["permutation"]["sign_flip_seed"])
        S, sign_flip_sha256, subject_sha256 = build_sign_flips(participants, n_perm, seed)
        null_abs = null_abs_t(S, D, ddof)
        for j, condition in enumerate(conditions):
            row = next(r for r in summary_rows if r["stream"] == stream and r["condition"] == condition)
            abs_t_obs = abs(row["t_statistic"])
            p_perm = empirical_p(abs_t_obs, null_abs[:, j],
                                 two_sided=stats_cfg["permutation"]["tail"] == "two_sided")
            row.update({"abs_t_observed": abs_t_obs, "p_perm": p_perm,
                       "n_permutations": n_perm, "sign_flip_sha256": sign_flip_sha256,
                       "subject_order_sha256": subject_sha256})
            print(f"[{stream:4s} {condition:16s}] n={row['n']:2d}  "
                  f"mean_delta_z_ad={row['mean_delta_z_ad']:+.3f} "
                  f"({row['ci_low']:+.3f},{row['ci_high']:+.3f})  p_perm={p_perm:.4g}  "
                  f"{row['n_toward_ad']}/{row['n']} toward AD")

    resolve(e2["outputs"]["subject_effects_csv"]).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(subject_rows).to_csv(resolve(e2["outputs"]["subject_effects_csv"]), index=False)
    pd.DataFrame(summary_rows).to_csv(resolve(e2["outputs"]["summary_csv"]), index=False)

    write_json(Path(out["step11_dir"]) / "step11e_run_metadata.json", {
        "step": "step11e", "partition": part["evaluate_on"],
        "streams": streams, "conditions": conditions, "readout_layer": readout_layer,
        "n_permutations": n_perm, "sign_flip_seed": seed,
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__,
    })

    print(f"\n[step11e] OK -- {e2['outputs']['summary_csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
