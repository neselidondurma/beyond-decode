#!/usr/bin/env python3
import argparse
import json

import numpy as np
import pandas as pd
from scipy.stats import binomtest
from sklearn.metrics import (accuracy_score, balanced_accuracy_score,
                             f1_score, recall_score)

from test_run_common import (backbones_of, load_frozen_config, load_registry,
                              output_dir, resolve, warn, write_json, write_text)

STAGE = "4"


def load_labels(registry):
    df = pd.read_csv(resolve(registry["shared"]["cohort_final_test_csv"]))
    tgt = registry["shared"]["target"]
    y = {row["participant_id"]: (tgt["positive_label_value"] if row[tgt["column"]] == tgt["positive_class"]
                                 else tgt["negative_label_value"])
        for _, row in df.iterrows()}
    return y


def classification_metrics(y_true, y_pred):
    return {
        "n": len(y_true),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "sensitivity_recall_ad": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "specificity": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
    }


def score_baseline(bcfg, registry, y_of):
    out_dir = output_dir(bcfg)
    path = out_dir / "test_baseline.csv"
    if not path.exists():
        return {"status": "NOT_YET_AVAILABLE", "reason": f"{path} missing -- run Stage 3a first"}
    df = pd.read_csv(path)
    result = {}
    for stream, g in df.groupby("stream"):
        missing = sorted(set(g["participant_id"]) - set(y_of))
        if missing:
            warn(STAGE, f"{stream}: {len(missing)} test_baseline.csv participant(s) have no "
                        f"FINAL_TEST label, e.g. {missing[:5]} -- excluded from scoring")
        g = g[g["participant_id"].isin(y_of)]
        y_true = [y_of[p] for p in g["participant_id"]]
        y_pred = (g["ad_logit"] > 0).astype(int).tolist()
        result[stream] = classification_metrics(y_true, y_pred)
    return {"status": "ok", "by_stream": result}


def score_exp2(bcfg, y_of):
    out_dir = output_dir(bcfg)
    path = out_dir / "test_exp2_delta.csv"
    baseline_path = out_dir / "test_baseline.csv"
    if not path.exists():
        return {"status": "NOT_YET_AVAILABLE", "reason": f"{path} missing -- run Stage 3a first"}
    if not baseline_path.exists():
        return {"status": "NOT_YET_AVAILABLE", "reason": f"{baseline_path} missing -- run Stage 3a first"}
    df = pd.read_csv(path)
    baseline = pd.read_csv(baseline_path)
    baseline_logit = {(r["stream"], r["participant_id"]): r["ad_logit"] for _, r in baseline.iterrows()}
    df["baseline_ad_logit"] = [baseline_logit[(s, p)] for s, p in zip(df["stream"], df["participant_id"])]
    df["prediction_flip"] = (df["baseline_ad_logit"] > 0) != ((df["baseline_ad_logit"] + df["delta_ad_logit"]) > 0)
    result = {}
    for (stream, condition), g in df.groupby(["stream", "condition"]):
        deltas = g["delta_ad_logit"].to_numpy()
        n_pos = int((deltas > 0).sum())
        p = binomtest(n_pos, len(deltas), 0.5).pvalue if len(deltas) > 0 else float("nan")
        result.setdefault(stream, {})[condition] = {
            "n": len(deltas), "mean_delta_ad_logit": float(deltas.mean()),
            "median_delta_ad_logit": float(np.median(deltas)),
            "fraction_positive": float(n_pos / len(deltas)) if len(deltas) else float("nan"),
            "sign_test_p": float(p),
            "prediction_flip_rate": float(g["prediction_flip"].mean()),
        }
    return {"status": "ok", "by_stream_condition": result}


def score_exp3(bcfg):
    out_dir = output_dir(bcfg)
    path = out_dir / "test_exp3_alignment.csv"
    if not path.exists():
        return {"status": "NOT_YET_AVAILABLE", "reason": f"{path} missing -- run Stage 3a first"}
    df = pd.read_csv(path)
    result = {}
    for (stream, condition), g in df.groupby(["stream", "condition"]):
        cos = g["cosine_ad_std"].dropna().to_numpy()
        result.setdefault(stream, {})[condition] = {
            "n": len(cos), "mean_cosine": float(cos.mean()) if len(cos) else float("nan"),
            "fraction_positive_cosine": float((cos > 0).mean()) if len(cos) else float("nan"),
            "mean_delta_m_ad": float(g["delta_m_ad"].mean()),
            "max_delta_z_identity_error": float(g["delta_z_identity_error"].max()),
            "max_delta_m_identity_error": float(g["delta_m_identity_error"].max()),
        }
    return {"status": "ok", "by_stream_condition": result}


def score_exp4(bcfg, registry):
    out_dir = output_dir(bcfg)
    summ_path = resolve(registry["output_root"]) / "step3b_summary.json"
    b_summary = json.loads(summ_path.read_text()).get(bcfg["_key"], {}) if summ_path.exists() else {}
    if b_summary.get("status") != "ok":
        return {"status": b_summary.get("status", "NOT_YET_AVAILABLE"),
               "reason": b_summary.get("reason", "Stage 3b did not run")}
    path = out_dir / "test_exp4_steering.csv"
    if not path.exists():
        return {"status": "NOT_YET_AVAILABLE", "reason": f"{path} missing"}
    df = pd.read_csv(path)
    df["baseline_ad_logit"] = df["ad_logit"] - df["delta_steer"]
    df["prediction_flip"] = (df["baseline_ad_logit"] > 0) != (df["ad_logit"] > 0)
    result = {}
    for (stream, condition, alpha), g in df.groupby(["stream", "condition", "alpha"]):
        d = g["delta_steer"].to_numpy()
        result.setdefault(stream, {}).setdefault(condition, {})[float(alpha)] = {
            "n": len(d), "mean_delta_steer": float(d.mean()), "median_delta_steer": float(np.median(d)),
            "prediction_flip_rate": float(g["prediction_flip"].mean()),
        }
    return {"status": "ok", "alpha0_max_abs_err": b_summary.get("alpha0_max_abs_err"),
           "by_stream_condition_alpha": result}


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)
    load_frozen_config(registry, STAGE)

    print(f"[test_run{STAGE}] loading FINAL_TEST labels -- results/step1/cohort_final_test.csv "
          f"is opened for the first time in this pipeline")
    y_of = load_labels(registry)

    metrics_lines, e3_lines, e4_lines = ["STAGE 4 -- TEST METRICS (E1 baseline)", ""], \
        ["STAGE 4 -- TEST E3 ALIGNMENT (descriptive)", ""], ["STAGE 4 -- TEST E4 STEERING (descriptive)", ""]
    all_metrics = {}
    for key, bcfg in backbones_of(registry):
        bcfg = {**bcfg, "_key": key}
        print(f"[test_run{STAGE}] scoring {key}...")
        baseline = score_baseline(bcfg, registry, y_of)
        exp2 = score_exp2(bcfg, y_of)
        exp3 = score_exp3(bcfg)
        exp4 = score_exp4(bcfg, registry)
        all_metrics[key] = {"baseline": baseline, "exp2": exp2, "exp3": exp3, "exp4": exp4}

        metrics_lines.append(f"BACKBONE: {bcfg.get('display_name', key)}")
        if baseline["status"] == "ok":
            for stream, m in baseline["by_stream"].items():
                metrics_lines.append(f"  [{stream}] BA={m['balanced_accuracy']:.4f} "
                                     f"acc={m['accuracy']:.4f} sens={m['sensitivity_recall_ad']:.4f} "
                                     f"spec={m['specificity']:.4f} f1={m['f1']:.4f} (n={m['n']})")
        else:
            metrics_lines.append(f"  baseline: {baseline['status']} ({baseline.get('reason', '')})")
        if exp2["status"] == "ok":
            for stream, conds in exp2["by_stream_condition"].items():
                for cond, s in conds.items():
                    metrics_lines.append(f"  [{stream}/{cond}] E2 mean_delta={s['mean_delta_ad_logit']:.4f} "
                                         f"frac_pos={s['fraction_positive']:.3f} sign_p={s['sign_test_p']:.4f} "
                                         f"flip_rate={s['prediction_flip_rate']:.3f} (n={s['n']})")
        else:
            metrics_lines.append(f"  E2: {exp2['status']} ({exp2.get('reason', '')})")
        metrics_lines.append("")

        e3_lines.append(f"BACKBONE: {bcfg.get('display_name', key)}")
        if exp3["status"] == "ok":
            for stream, conds in exp3["by_stream_condition"].items():
                for cond, s in conds.items():
                    e3_lines.append(f"  [{stream}/{cond}] mean_cos={s['mean_cosine']:.4f} "
                                   f"frac_pos={s['fraction_positive_cosine']:.3f} (n={s['n']})")
        else:
            e3_lines.append(f"  {exp3['status']} ({exp3.get('reason', '')})")
        e3_lines.append("")

        e4_lines.append(f"BACKBONE: {bcfg.get('display_name', key)}")
        if exp4["status"] == "ok":
            e4_lines.append(f"  alpha0_max_abs_err: {exp4.get('alpha0_max_abs_err')}")
            for stream, conds in exp4["by_stream_condition_alpha"].items():
                for cond, alphas in conds.items():
                    for alpha, s in sorted(alphas.items()):
                        e4_lines.append(f"  [{stream}/{cond}] alpha={alpha} "
                                       f"mean_delta_steer={s['mean_delta_steer']:.4f} "
                                       f"flip_rate={s['prediction_flip_rate']:.3f} (n={s['n']})")
        else:
            e4_lines.append(f"  {exp4['status']} ({exp4.get('reason', '')})")
        e4_lines.append("")

    write_text(resolve(registry["output_root"]) / "04_test_metrics.txt", "\n".join(metrics_lines))
    write_text(resolve(registry["output_root"]) / "05_e3_test.txt", "\n".join(e3_lines))
    write_text(resolve(registry["output_root"]) / "06_e4_test.txt", "\n".join(e4_lines))
    write_json(resolve(registry["output_root"]) / "step4_metrics.json", all_metrics)
    print(f"[test_run{STAGE}] OK -- wrote 04_test_metrics.txt, 05_e3_test.txt, 06_e4_test.txt")


if __name__ == "__main__":
    main()
