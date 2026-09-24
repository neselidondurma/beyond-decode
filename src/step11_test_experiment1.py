#!/usr/bin/env python3
import argparse
import hashlib
import platform
import sys
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import load_layer_embedding                    # noqa: E402
from step11_common import fail, git_commit, load_config, resolve, sha256_of, write_json  # noqa: E402

STAGE = "d"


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


def confusion(y_true, y_pred):
    y_true, y_pred = np.asarray(y_true), np.asarray(y_pred)
    tp = int(((y_pred == 1) & (y_true == 1)).sum())
    fn = int(((y_pred == 0) & (y_true == 1)).sum())
    tn = int(((y_pred == 0) & (y_true == 0)).sum())
    fp = int(((y_pred == 1) & (y_true == 0)).sum())
    return tp, fn, tn, fp


def balanced_accuracy(tp, fn, tn, fp):
    sens = tp / (tp + fn) if (tp + fn) > 0 else float("nan")
    spec = tn / (tn + fp) if (tn + fp) > 0 else float("nan")
    return 0.5 * (sens + spec), sens, spec


def bootstrap_balanced_accuracy(participant_ids, y_true, y_pred, cfg, seed_offset, stage=""):
    boot = cfg["uncertainty"]["bootstrap"]
    participant_ids = np.asarray(participant_ids)
    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)
    uniq = np.unique(participant_ids)
    index_of = {u: np.flatnonzero(participant_ids == u) for u in uniq}

    rng = np.random.default_rng(int(boot["seed"]) + int(seed_offset))
    n_resamples = int(boot["n_resamples"])
    bas = np.empty(n_resamples, dtype=np.float64)
    for b in range(n_resamples):
        picked = rng.choice(uniq, size=uniq.size, replace=True)
        idx = np.concatenate([index_of[u] for u in picked])
        tp, fn, tn, fp = confusion(y_true[idx], y_pred[idx])
        bas[b], _, _ = balanced_accuracy(tp, fn, tn, fp)
    bas = bas[np.isfinite(bas)]
    if bas.size == 0:
        return float("nan"), float("nan")
    tail = (1.0 - float(boot["ci_level"])) / 2.0
    return float(np.quantile(bas, tail)), float(np.quantile(bas, 1.0 - tail))


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    inp, part, out, tgt = cfg["input"], cfg["partition"], cfg["outputs"], cfg["target"]
    e1 = cfg["experiment1_test"]
    fm = cfg["final_models"]
    readout_layer = int(cfg["layers"]["readout_layer"])
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]
    streams = list(cfg["streams"])

    test_index = read_csv(out["test_index_csv"], "11c")
    if (test_index["partition"] != part["evaluate_on"]).any():
        die(f"{out['test_index_csv']} contains a non-{part['evaluate_on']} row")
    test_index = test_index[test_index["participant_included"]].copy()

    models_out = fm["outputs"]
    subject_rows, metric_rows = [], []

    for stream in streams:
        for condition in conditions:
            model_path = resolve(Path(str(models_out["nuisance_path_pattern"]).format(
                models_dir=models_out["models_dir"], stream=stream, condition=condition)))
            if not model_path.exists():
                die(f"{model_path} not found -- run 11b first")
            pipe = joblib.load(model_path)
            classes = sorted(int(c) for c in pipe.named_steps["model"].classes_)
            if classes != [0, 1]:
                die(f"{model_path}: classes_ = {classes}, expected [0, 1] "
                    f"(0=ORIGINAL, 1={condition})")

            ref_rows = test_index[(test_index["stream"] == stream)
                                  & (test_index["condition"] == cfg["reference_condition"])]
            cond_rows = test_index[(test_index["stream"] == stream)
                                   & (test_index["condition"] == condition)]
            ref_by_pid = dict(zip(ref_rows["participant_id"], ref_rows["feature_path"]))
            cond_by_pid = dict(zip(cond_rows["participant_id"], cond_rows["feature_path"]))
            participants = sorted(set(ref_by_pid) & set(cond_by_pid))
            if not participants:
                die(f"no FINAL_TEST participants with both ORIGINAL and {condition} rows "
                    f"for stream {stream}")

            pids_row, y_true, feature_paths = [], [], []
            for pid in participants:
                pids_row += [pid, pid]
                y_true += [0, 1]
                feature_paths += [ref_by_pid[pid], cond_by_pid[pid]]
            X = np.stack([load_layer_embedding(p, readout_layer, cfg, STAGE)
                          for p in feature_paths])
            y_true = np.array(y_true)
            y_pred = pipe.predict(X)
            if set(int(v) for v in np.unique(y_pred)) - {0, 1}:
                die(f"{model_path}: predict() returned a value outside {{0, 1}}")

            for pid, yt, yp in zip(pids_row, y_true, y_pred):
                subject_rows.append({
                    "participant_id": pid, "partition": part["evaluate_on"], "stream": stream,
                    "condition": condition, "true_label": int(yt), "predicted_label": int(yp),
                    "correct": int(yt == yp),
                })

            tp, fn, tn, fp = confusion(y_true, y_pred)
            ba, sens, spec = balanced_accuracy(tp, fn, tn, fp)
            ci_low, ci_high = bootstrap_balanced_accuracy(
                np.array(pids_row), y_true, y_pred, e1,
                seed_offset=stable_seed_offset(stream, condition), stage=STAGE)

            metric_rows.append({
                "stream": stream, "condition": condition,
                "n_participants": len(participants), "n_rows": len(y_true),
                "balanced_accuracy": ba, "ci_low": ci_low, "ci_high": ci_high,
                "sensitivity": sens, "specificity": spec,
                "tp": tp, "fn": fn, "tn": tn, "fp": fp,
                "model_path": str(model_path.relative_to(REPO_ROOT)),
                "model_sha256": sha256_of(model_path),
            })
            print(f"[{stream:4s} {condition:16s}] n={len(participants):2d}  "
                  f"BA={ba:.3f} ({ci_low:.3f}-{ci_high:.3f})  "
                  f"sens={sens:.3f} spec={spec:.3f}")

    resolve(e1["outputs"]["subject_csv"]).parent.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(subject_rows).to_csv(resolve(e1["outputs"]["subject_csv"]), index=False)
    pd.DataFrame(metric_rows).to_csv(resolve(e1["outputs"]["metrics_csv"]), index=False)

    write_json(Path(out["step11_dir"]) / "step11d_run_metadata.json", {
        "step": "step11d", "partition": part["evaluate_on"],
        "streams": streams, "conditions": conditions, "readout_layer": readout_layer,
        "n_bootstrap": e1["uncertainty"]["bootstrap"]["n_resamples"],
        "bootstrap_seed": e1["uncertainty"]["bootstrap"]["seed"],
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__,
    })

    print(f"\n[step11d] OK -- {e1['outputs']['metrics_csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
