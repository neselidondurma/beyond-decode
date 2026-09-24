#!/usr/bin/env python3
import argparse
import datetime as dt
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from sklearn.model_selection import StratifiedKFold

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def git_revision():
    try:
        out = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "rev-parse", "HEAD"],
            capture_output=True, text=True, timeout=10,
        )
        rev = out.stdout.strip()
        dirty = subprocess.run(
            ["git", "-C", str(REPO_ROOT), "status", "--porcelain"],
            capture_output=True, text=True, timeout=10,
        ).stdout.strip()
        return f"{rev}{'-dirty' if dirty else ''}" if rev else "unknown"
    except Exception:
        return "unknown"


def sha256_file(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def die(msg):
    print(f"\nSTEP 2a FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def load_dev(cfg):
    inp = cfg["input"]
    qc_cfg = load_config(resolve(inp["qc_config"]))
    canonical = resolve(qc_cfg["outputs"]["canonical_qc_csv"])
    if not canonical.is_file():
        die(f"Step 1 QC table not found: {canonical}\n"
            f"Run shell_scripts/step1/04_aggregate_qc.sh first.")

    full = pd.read_csv(canonical)
    full["participant_id"] = full["participant_id"].astype(str)

    dev_name = inp["dev_partition"]
    test_name = inp["held_out_partition"]
    dev = full[full["partition"] == dev_name].copy()
    held_out = set(full.loc[full["partition"] == test_name, "participant_id"])

    expected = qc_cfg["partitions"][dev_name]["expected_n"]
    if len(dev) != expected:
        die(f"N_DEV == {expected} violated: found {len(dev)} rows in the QC table")
    if int(cfg["validation"]["expect_n_dev"]) != expected:
        die(f"config/folds.yaml expects N_DEV={cfg['validation']['expect_n_dev']} "
            f"but config/qc_values.yaml says {expected}")
    overlap = sorted(set(dev["participant_id"]) & held_out)
    if overlap:
        die(f"{dev_name} and {test_name} overlap: {overlap}")
    if dev["participant_id"].duplicated().any():
        dup = sorted(dev.loc[dev["participant_id"].duplicated(), "participant_id"])
        die(f"duplicate participant_id in {dev_name}: {dup}")

    status = inp["require_failure_status"]
    bad = dev[dev["failure_status"] != status]
    if len(bad):
        die(f"{len(bad)} DEV recording(s) do not have failure_status == '{status}', "
            f"so their QC values cannot be balanced on: "
            f"{bad['participant_id'].tolist()[:10]}")

    allowed = list(cfg["outer_folds"]["allowed_columns"])
    missing = [c for c in allowed if c not in dev.columns]
    if missing:
        die(f"allowed columns missing from the QC table: {missing}")
    dev = dev[allowed].copy()
    if set(dev.columns) != set(allowed):
        die(f"column restriction failed: {sorted(dev.columns)}")

    for col in allowed[1:]:
        if col == "diagnosis":
            continue
        v = pd.to_numeric(dev[col], errors="coerce")
        if not np.isfinite(v).all():
            n = int((~np.isfinite(v)).sum())
            die(f"{col} is non-finite for {n} DEV participant(s)")
        dev[col] = v

    dev = dev.sort_values("participant_id", kind="mergesort").reset_index(drop=True)
    return dev, held_out, qc_cfg, canonical


def standardise(dev, soft):
    z, params = {}, {}
    for spec in soft:
        col = spec["column"]
        x = dev[col].to_numpy(dtype=float)
        mu = float(x.mean())
        sd = float(x.std(ddof=1))
        if not np.isfinite(sd) or sd == 0.0:
            die(f"{col} has zero or non-finite SD across DEV; cannot standardise")
        z[col] = (x - mu) / sd
        params[col] = {"dev_mean": mu, "dev_sd": sd}
    return z, params


def balance_score(assignment, z, soft, n_splits):
    total = 0.0
    for spec in soft:
        zv = z[spec["column"]]
        acc = 0.0
        for k in range(n_splits):
            fold = zv[assignment == k]
            acc += float(fold.mean()) ** 2 + (float(fold.std(ddof=1)) - 1.0) ** 2
        total += float(spec["weight"]) * acc / n_splits
    return total


def candidate_assignment(dev, n_splits, seed):
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    assignment = np.full(len(dev), -1, dtype=int)
    y = dev["diagnosis"].to_numpy()
    for k, (_, test_idx) in enumerate(skf.split(np.zeros(len(dev)), y)):
        assignment[test_idx] = k
    if (assignment < 0).any():
        die("StratifiedKFold left a participant unassigned")
    return assignment


def search(dev, cfg):
    of = cfg["outer_folds"]
    n_splits = int(of["n_splits"])
    seed = int(of["random_seed"])
    soft = of["soft_balance"]
    n_cand = int(cfg["balance"]["n_candidates"])

    z, z_params = standardise(dev, soft)

    best_i, best_score, best_assignment = None, np.inf, None
    scores = np.empty(n_cand, dtype=float)
    for i in range(n_cand):
        a = candidate_assignment(dev, n_splits, seed + i)
        s = balance_score(a, z, soft, n_splits)
        scores[i] = s
        if s < best_score:
            best_i, best_score, best_assignment = i, s, a

    return {
        "assignment": best_assignment,
        "score": float(best_score),
        "candidate_index": int(best_i),
        "candidate_seed": int(seed + best_i),
        "scores": scores,
        "z_params": z_params,
    }


def build_folds_frame(dev, assignment, cfg):
    soft = cfg["outer_folds"]["soft_balance"]
    out = pd.DataFrame({
        "participant_id": dev["participant_id"].to_numpy(),
        "partition": cfg["input"]["dev_partition"],
        "outer_fold": assignment,
        "diagnosis": dev["diagnosis"].to_numpy(),
    })
    for spec in soft:
        out[spec["as"]] = dev[spec["column"]].to_numpy()
    return out[cfg["outputs"]["folds_columns"]]


def build_balance_frame(folds, cfg):
    of = cfg["outer_folds"]
    n_splits = int(of["n_splits"])
    soft_names = [s["as"] for s in of["soft_balance"]]
    classes = sorted(folds["diagnosis"].unique())

    rows = []
    for k in range(n_splits):
        test = folds[folds["outer_fold"] == k]
        train = folds[folds["outer_fold"] != k]
        row = {
            "fold": k,
            "n_outer_test": len(test),
            "n_outer_train": len(train),
        }
        for c in classes:
            row[f"test_n_{c}"] = int((test["diagnosis"] == c).sum())
            row[f"train_n_{c}"] = int((train["diagnosis"] == c).sum())
        for name in soft_names:
            row[f"test_{name}_mean"] = float(test[name].mean())
            row[f"test_{name}_sd"] = float(test[name].std(ddof=1))
        rows.append(row)

    dev_row = {
        "fold": "DEV",
        "n_outer_test": len(folds),
        "n_outer_train": "",
    }
    for c in classes:
        dev_row[f"test_n_{c}"] = int((folds["diagnosis"] == c).sum())
        dev_row[f"train_n_{c}"] = ""
    for name in soft_names:
        dev_row[f"test_{name}_mean"] = float(folds[name].mean())
        dev_row[f"test_{name}_sd"] = float(folds[name].std(ddof=1))
    rows.append(dev_row)

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/folds.yaml")
    args = parser.parse_args()

    cfg_path = resolve(args.config)
    cfg = load_config(cfg_path)
    out = cfg["outputs"]

    dev, held_out, qc_cfg, canonical = load_dev(cfg)
    result = search(dev, cfg)
    folds = build_folds_frame(dev, result["assignment"], cfg)
    balance = build_balance_frame(folds, cfg)

    leaked = sorted(set(folds["participant_id"]) & held_out)
    if leaked and cfg["validation"]["fail_on_final_test_leak"]:
        die(f"{cfg['input']['held_out_partition']} participants reached the folds: {leaked}")

    step2_dir = resolve(out["step2_dir"])
    step2_dir.mkdir(parents=True, exist_ok=True)
    folds_path = resolve(out["folds_csv"])
    folds.to_csv(folds_path, index=False)
    balance_path = resolve(out["fold_balance_csv"])
    balance.to_csv(balance_path, index=False)

    scores = result["scores"]
    quantiles = {
        f"q{q}": float(np.quantile(scores, q))
        for q in cfg["balance"]["report_candidate_quantiles"]
    }

    metadata = {
        "step": "step2_fixed_dev_outer_folds",
        "timestamp_utc": dt.datetime.now(dt.timezone.utc).isoformat(),
        "git_revision": git_revision(),
        "config_path": str(cfg_path.relative_to(REPO_ROOT)),
        "config": cfg,
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": __import__("sklearn").__version__,
        "input": {
            "canonical_qc_csv": str(canonical.relative_to(REPO_ROOT)),
            "canonical_qc_sha256": sha256_file(canonical),
            "n_dev": int(len(dev)),
            "n_held_out": int(len(held_out)),
            "columns_used": list(dev.columns),
        },
        "algorithm": {
            "hard_stratification": list(cfg["outer_folds"]["hard_stratification"]),
            "splitter": "sklearn.model_selection.StratifiedKFold(shuffle=True)",
            "n_splits": int(cfg["outer_folds"]["n_splits"]),
            "base_seed": int(cfg["outer_folds"]["random_seed"]),
            "n_candidates": int(cfg["balance"]["n_candidates"]),
            "candidate_seeds": "base_seed + i for i in range(n_candidates)",
            "objective": (
                "S = sum_v weight_v * mean_k [ mean(z_v, OUTER_TEST_k)^2 "
                "+ (sd(z_v, OUTER_TEST_k) - 1)^2 ], with z_v standardised "
                "against the DEV-wide mean and SD of v; lower is better"
            ),
            "soft_balance": cfg["outer_folds"]["soft_balance"],
            "standardisation": result["z_params"],
            "selected_candidate_index": result["candidate_index"],
            "selected_candidate_seed": result["candidate_seed"],
            "selected_score": result["score"],
            "candidate_score_quantiles": quantiles,
        },
        "outputs": {
            "folds_csv": out["folds_csv"],
            "fold_balance_csv": out["fold_balance_csv"],
        },
    }
    meta_path = resolve(out["run_metadata_json"])
    meta_path.write_text(json.dumps(metadata, indent=2, default=str) + "\n")

    dx = folds["diagnosis"].value_counts().to_dict()
    print("STEP 2a -- FIXED DEV OUTER FOLDS")
    print("")
    print(f"  DEV         {len(folds)} participants   {dx}")
    print(f"  FOLDS       {cfg['outer_folds']['n_splits']}  "
          f"seed {cfg['outer_folds']['random_seed']}  "
          f"({cfg['balance']['n_candidates']} candidates scored)")
    print(f"  SELECTED    candidate {result['candidate_index']} "
          f"(seed {result['candidate_seed']})  score {result['score']:.6f}")
    qs = "  ".join(f"{k} {v:.6f}" for k, v in quantiles.items())
    print(f"  CANDIDATES  score {qs}")
    print("")
    print(f"  Wrote {folds_path}")
    print(f"  Wrote {balance_path}")
    print(f"  Wrote {meta_path}")


if __name__ == "__main__":
    main()
