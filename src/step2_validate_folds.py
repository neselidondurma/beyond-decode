#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_reference_cohort(cfg):
    qc_cfg = load_config(resolve(cfg["input"]["qc_config"]))
    canonical = resolve(qc_cfg["outputs"]["canonical_qc_csv"])
    if not canonical.is_file():
        print(f"Step 1 QC table not found: {canonical}", file=sys.stderr)
        sys.exit(1)
    qc = pd.read_csv(canonical, usecols=["participant_id", "partition"])
    qc["participant_id"] = qc["participant_id"].astype(str)
    dev = set(qc.loc[qc["partition"] == cfg["input"]["dev_partition"], "participant_id"])
    held = set(qc.loc[qc["partition"] == cfg["input"]["held_out_partition"], "participant_id"])
    return dev, held, qc_cfg


def validate(folds, dev_ids, held_ids, cfg, qc_cfg):
    failures = []
    checks = {}
    val = cfg["validation"]
    dev_name = cfg["input"]["dev_partition"]
    held_name = cfg["input"]["held_out_partition"]

    n_expected = int(qc_cfg["partitions"][dev_name]["expected_n"])
    if int(val["expect_n_dev"]) != n_expected:
        failures.append(
            f"config disagreement: folds.yaml expects N_DEV={val['expect_n_dev']}, "
            f"qc_values.yaml says {n_expected}"
        )
    n_folds = int(cfg["outer_folds"]["n_splits"])
    if int(val["expect_n_folds"]) != n_folds:
        failures.append(
            f"config disagreement: validation.expect_n_folds="
            f"{val['expect_n_folds']} but outer_folds.n_splits={n_folds}"
        )

    expected_cols = list(cfg["outputs"]["folds_columns"])
    if list(folds.columns) != expected_cols:
        failures.append(
            f"folds_fixed.csv schema is {list(folds.columns)}, expected {expected_cols}"
        )

    n_unique = folds["participant_id"].nunique()
    checks["n_unique_participants"] = (n_unique == n_expected)
    if n_unique != n_expected:
        failures.append(
            f"number_of_unique_participants == {n_expected} violated: {n_unique}"
        )
    if len(folds) != n_unique:
        dup = sorted(folds.loc[folds["participant_id"].duplicated(), "participant_id"])
        failures.append(f"duplicated participant_id: {dup}")

    observed_folds = sorted(pd.unique(folds["outer_fold"]))
    expected_folds = list(range(n_folds))
    checks["n_unique_outer_folds"] = (len(observed_folds) == n_folds)
    if observed_folds != expected_folds:
        failures.append(
            f"outer_fold must be exactly {expected_folds}; found {observed_folds}"
        )
    if folds["outer_fold"].isna().any():
        failures.append("some participants have no outer_fold assignment")

    wrong = sorted(set(folds["partition"].astype(str)) - {dev_name})
    checks["all_rows_dev"] = not wrong
    if wrong:
        failures.append(f"partition must be '{dev_name}' for every row; found {wrong}")

    fold_ids = set(folds["participant_id"].astype(str))

    checks["assigned_exactly_once"] = (fold_ids == dev_ids and len(folds) == n_expected)
    missing = sorted(dev_ids - fold_ids)
    extra = sorted(fold_ids - dev_ids)
    if missing:
        failures.append(f"{len(missing)} DEV participant(s) absent from the folds: {missing[:10]}")
    if extra:
        failures.append(f"{len(extra)} participant(s) in the folds are not in DEV: {extra[:10]}")

    test_sets = {}
    disjoint_train_test = True
    union_train_test = True
    for k in expected_folds:
        test = set(folds.loc[folds["outer_fold"] == k, "participant_id"].astype(str))
        train = set(folds.loc[folds["outer_fold"] != k, "participant_id"].astype(str))
        test_sets[k] = test
        if test & train:
            disjoint_train_test = False
            failures.append(
                f"OUTER_TRAIN_{k} n OUTER_TEST_{k} is not empty: "
                f"{sorted(test & train)[:10]}"
            )
        if (test | train) != fold_ids:
            union_train_test = False
            failures.append(
                f"OUTER_TRAIN_{k} u OUTER_TEST_{k} != DEV "
                f"(missing {sorted(fold_ids - (test | train))[:10]})"
            )
        if not test:
            failures.append(f"OUTER_TEST_{k} is empty")
    checks["train_test_disjoint"] = disjoint_train_test
    checks["train_test_union_dev"] = union_train_test

    mutually_disjoint = True
    for i in expected_folds:
        for j in expected_folds:
            if i >= j:
                continue
            both = test_sets[i] & test_sets[j]
            if both:
                mutually_disjoint = False
                failures.append(
                    f"OUTER_TEST_{i} n OUTER_TEST_{j} is not empty: {sorted(both)[:10]}"
                )
    checks["test_folds_mutually_disjoint"] = mutually_disjoint

    union_test = set().union(*test_sets.values()) if test_sets else set()
    checks["union_test_equals_dev"] = (union_test == dev_ids)
    if union_test != dev_ids:
        failures.append(
            f"union(OUTER_TEST) != DEV: {len(dev_ids - union_test)} missing, "
            f"{len(union_test - dev_ids)} unexpected"
        )

    leaked = sorted(fold_ids & held_ids)
    checks["dev_final_test_disjoint"] = not leaked
    if leaked and val["fail_on_final_test_leak"]:
        failures.append(f"{held_name} participant(s) appear in the folds: {leaked}")

    return failures, checks


def fmt(value, decimals=2):
    return "n/a" if pd.isna(value) else f"{value:.{decimals}f}"


def build_report(folds, cfg, failures, checks, metadata):
    of = cfg["outer_folds"]
    n_folds = int(of["n_splits"])
    soft_names = [s["as"] for s in of["soft_balance"]]
    classes = sorted(folds["diagnosis"].unique())
    lines = []
    add = lines.append

    add("STEP 2 -- FIXED DEV OUTER FOLDS")
    add("")
    add("INPUT")
    add(f"  N_DEV = {len(folds)}")
    dx = folds["diagnosis"].value_counts().to_dict()
    add(f"  DIAGNOSIS = {dx}")
    for name in soft_names:
        add(f"  {name} = mean {fmt(folds[name].mean())} "
            f"+/- {fmt(folds[name].std(ddof=1))} (DEV-wide)")
    add("")

    add("FOLDS")
    add(f"  N_FOLDS = {n_folds}")
    add(f"  SEED = {of['random_seed']}")
    add(f"  HARD STRATIFICATION = {list(of['hard_stratification'])}")
    add(f"  SOFT BALANCE = {[(s['as'], s['weight']) for s in of['soft_balance']]}")
    if metadata:
        alg = metadata.get("algorithm", {})
        add(f"  SPLITTER = {alg.get('splitter')}")
        add(f"  CANDIDATES SCORED = {alg.get('n_candidates')}")
        add(f"  SELECTED = candidate {alg.get('selected_candidate_index')} "
            f"(seed {alg.get('selected_candidate_seed')})")
        add(f"  BALANCE SCORE = {alg.get('selected_score'):.6f}"
            if isinstance(alg.get("selected_score"), float) else "")
        q = alg.get("candidate_score_quantiles", {})
        if q:
            add("  SCORE ACROSS CANDIDATES = "
                + "  ".join(f"{k} {v:.6f}" for k, v in q.items()))
    add("")

    for k in range(n_folds):
        test = folds[folds["outer_fold"] == k]
        train = folds[folds["outer_fold"] != k]
        add(f"FOLD {k}")
        add(f"  N_OUTER_TRAIN = {len(train)}")
        add(f"  N_OUTER_TEST = {len(test)}")
        test_dx = "/".join(f"{c} {int((test['diagnosis'] == c).sum())}" for c in classes)
        train_dx = "/".join(f"{c} {int((train['diagnosis'] == c).sum())}" for c in classes)
        add(f"  OUTER_TEST  {test_dx}")
        add(f"  OUTER_TRAIN {train_dx}")
        for name in soft_names:
            add(f"  {name} = {fmt(test[name].mean())} +/- {fmt(test[name].std(ddof=1))}")
        add("")

    add("DEV")
    add(f"  N = {len(folds)}")
    add("  " + "  ".join(f"{c} = {int((folds['diagnosis'] == c).sum())}" for c in classes))
    for name in soft_names:
        add(f"  {name} = {fmt(folds[name].mean())} +/- {fmt(folds[name].std(ddof=1))}")
    add("")

    add("VALIDATION")
    labels = [
        ("assigned_exactly_once", "all DEV subjects assigned exactly once"),
        ("test_folds_mutually_disjoint", "OUTER_TEST folds mutually disjoint"),
        ("union_test_equals_dev", "union OUTER_TEST == DEV"),
        ("train_test_disjoint", "OUTER_TRAIN_k n OUTER_TEST_k == empty"),
        ("train_test_union_dev", "OUTER_TRAIN_k u OUTER_TEST_k == DEV"),
        ("n_unique_participants", "number_of_unique_participants == 166"),
        ("n_unique_outer_folds", "number_of_unique_outer_folds == 5"),
        ("all_rows_dev", "all participants belong to DEV"),
        ("dev_final_test_disjoint", "DEV n FINAL_TEST == empty"),
    ]
    width = max(len(t) for _, t in labels)
    for key, text in labels:
        add(f"  {text.ljust(width)} = {'PASS' if checks.get(key) else 'FAIL'}")
    add("")

    if failures:
        add("ASSERTION FAILURES")
        for f in failures:
            add(f"  ! {f}")
        add("")

    out = cfg["outputs"]
    add("OUTPUT")
    for key in ("folds_csv", "fold_balance_csv", "run_metadata_json",
                "validation_report_txt"):
        add(f"  {out[key]}")
    add("")

    add("FREEZE")
    add("  These folds are now immutable experimental infrastructure. Every")
    add("  development experiment loads folds_fixed.csv; none constructs its")
    add("  own outer split. Inner CV is built later, inside each OUTER_TRAIN_k")
    add("  only, and OUTER_TEST_k never enters it. FINAL_TEST-71 took no part")
    add("  in this step and remains outside the nested-CV structure.")
    add("")

    add("STATUS")
    add(f"  {'PASS' if not failures else 'FAIL'}")
    return "\n".join(l for l in lines if l is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/folds.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]

    folds_path = resolve(out["folds_csv"])
    if not folds_path.is_file():
        print(f"Frozen folds not found: {folds_path}", file=sys.stderr)
        print("Run shell_scripts/step2/01_build_folds.sh first.", file=sys.stderr)
        sys.exit(1)

    folds = pd.read_csv(folds_path)
    folds["participant_id"] = folds["participant_id"].astype(str)

    meta_path = resolve(out["run_metadata_json"])
    metadata = json.loads(meta_path.read_text()) if meta_path.is_file() else {}

    dev_ids, held_ids, qc_cfg = load_reference_cohort(cfg)
    failures, checks = validate(folds, dev_ids, held_ids, cfg, qc_cfg)
    report = build_report(folds, cfg, failures, checks, metadata)

    report_path = resolve(out["validation_report_txt"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report + "\n")
    print(report)

    if failures:
        print("", file=sys.stderr)
        print("Step 2 validation FAILED -- folds are not usable.", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
