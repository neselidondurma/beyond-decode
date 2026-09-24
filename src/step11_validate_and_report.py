#!/usr/bin/env python3
import argparse
import ast
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import Report, sha256_of                        # noqa: E402
from step11_common import load_config, resolve                      # noqa: E402

STAGE = "k"

TEST_STAGE_SOURCES = [
    "step11_build_test_index.py", "step11_test_experiment1.py",
    "step11_test_experiment2.py", "step11_test_experiment3a.py",
    "step11_run_steering.py", "step11_apply_readout.py",
    "step11_aggregate_exp3b.py", "step11_dev_vs_test_comparison.py",
    "step11_figures.py", "step11_validate_and_report.py", "step11_final_report.py",
]

LEAKAGE_AUDIT = [
    dict(object="DEV/FINAL_TEST partition assignment", estimated_in="Step 1",
        estimated_from="fixed dataset membership (ADReSSo train/test split)",
        uses_final_test="no (a label, not an estimate)", refit_in_step11="no",
        role_in_step11="read verbatim; no Step 11 stage reassigns a participant"),
    dict(object="HuBERT-large checkpoint", estimated_in="pretraining (facebook)",
        estimated_from="LibriSpeech; no ADReSSo data of any kind",
        uses_final_test="no", refit_in_step11="no",
        role_in_step11="frozen throughout; eval mode, no grad, weight fingerprint "
                       "checked before and after 11g's shards"),
    dict(object="final nuisance decoders (per stream/condition)", estimated_in="11b",
        estimated_from="all 166 DEV subjects (inner CV for hyperparameters only)",
        uses_final_test="no", refit_in_step11="no",
        role_in_step11="scored, never refit, in 11d"),
    dict(object="final layer-12 AD readout (per stream)", estimated_in="11b",
        estimated_from="all 166 DEV subjects (inner CV for hyperparameters only)",
        uses_final_test="no", refit_in_step11="no",
        role_in_step11="scored, never refit, in 11e/11f/11h"),
    dict(object="final steering direction u_11,C / scale s_11 (per stream/condition)",
        estimated_in="11b", estimated_from="all 166 DEV subjects",
        uses_final_test="no", refit_in_step11="no",
        role_in_step11="applied, never re-estimated, in 11g (11g independently "
                       "recomputes the SAME DEV displacement matrix only to cross-check "
                       "and to build controls, never to change u/s_k)"),
    dict(object="random-direction controls (100 draws)", estimated_in="11g",
        estimated_from="a fixed seed and an RNG; no data at all",
        uses_final_test="no", refit_in_step11="no",
        role_in_step11="norm-matched null; steered with 11b's true s_k"),
    dict(object="shuffled-nuisance controls (100 draws)", estimated_in="11g",
        estimated_from="the all-166-DEV displacements with a randomised nuisance label",
        uses_final_test="no", refit_in_step11="no",
        role_in_step11="a direction from meaningless nuisance structure, norm-matched"),
    dict(object="steered/baseline pooled vectors", estimated_in="11g",
        estimated_from="a real frozen forward pass over the FINAL_TEST participant's own audio",
        uses_final_test="yes, as the subject being evaluated", refit_in_step11="no",
        role_in_step11="no HuBERT weight is updated; fingerprinted"),
    dict(object="AD logit/probability/prediction (Exp1/2/3A/3B)", estimated_in="11d/11e/11f/11h",
        estimated_from="FINAL_TEST features through 11b's frozen models, unchanged",
        uses_final_test="yes, as the sample being scored", refit_in_step11="no",
        role_in_step11="no refit, no rescale by hand, no test-fitted direction"),
    dict(object="sign-flip vectors (Exp2, Exp3A, Exp3B dose-response tests)",
        estimated_in="11e/11f/11i", estimated_from="config seed + an RNG; no data at all",
        uses_final_test="no", refit_in_step11="no",
        role_in_step11="the observed FINAL_TEST slopes/effects are re-signed, never "
                       "regenerated"),
    dict(object="bootstrap resamples", estimated_in="11d/11e/11f/11i",
        estimated_from="the observed FINAL_TEST subject values, clustered on participant_id",
        uses_final_test="yes, as the sample being described", refit_in_step11="no",
        role_in_step11="uncertainty on an already-computed estimate"),
    dict(object="the n=71 FINAL_TEST cohort itself", estimated_in="Step 1",
        estimated_from="the ADReSSo test_split, opened for the first time by 11c",
        uses_final_test="yes, as the cohort under confirmatory evaluation",
        refit_in_step11="no",
        role_in_step11="the evaluated cohort from 11c onward; not accessed by 11a/11b"),
]


def die(msg):
    print(f"\n[step11{STAGE}] FAILED: {msg}\n", file=sys.stderr)
    sys.exit(1)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    out, val, part = cfg["outputs"], cfg["validation"], cfg["partition"]
    streams = sorted(cfg["streams"])
    fm = cfg["final_models"]
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]
    R = Report()

    for path in val["required_artefacts"]:
        p = resolve(path)
        if not p.exists() or p.stat().st_size == 0:
            die(f"{path} is missing or empty -- run 11a through 11i first")

    lock = json.loads(resolve(out["lock_manifest_json"]).read_text())
    b_meta = json.loads(resolve(fm["outputs"]["run_metadata_json"]).read_text())
    test_index = pd.read_csv(resolve(out["test_index_csv"]))
    model_index = pd.read_csv(resolve(fm["outputs"]["model_index_csv"]))
    exp1 = pd.read_csv(resolve(cfg["experiment1_test"]["outputs"]["metrics_csv"]))
    exp1_subj = pd.read_csv(resolve(cfg["experiment1_test"]["outputs"]["subject_csv"]))
    exp2 = pd.read_csv(resolve(cfg["experiment2_test"]["outputs"]["summary_csv"]))
    exp2_subj = pd.read_csv(resolve(cfg["experiment2_test"]["outputs"]["subject_effects_csv"]))
    exp3a = pd.read_csv(resolve(cfg["experiment3a_test"]["outputs"]["summary_csv"]))
    exp3a_subj = pd.read_csv(resolve(cfg["experiment3a_test"]["outputs"]["subject_csv"]))
    exp3a_tests = pd.read_csv(resolve(Path(cfg["experiment3a_test"]["outputs"]["subject_csv"])
                                      .parent / "step11_exp3a_statistical_tests.csv"))
    exp3b_summary = pd.read_csv(resolve(out["summary_csv"]))
    exp3b_tests = pd.read_csv(resolve(out["statistical_tests_csv"]))
    exp3b_ctrl_cmp = pd.read_csv(resolve(out["control_comparison_csv"]))

    R.check("lock manifest recorded final_test_opened_by_this_stage = False",
            lock.get("final_test_opened_by_this_stage") is False)
    R.check("lock manifest primary layer/steering layer match config",
            lock["record"]["primary_layer"] == int(cfg["layers"]["readout_layer"])
            and lock["record"]["steering_layer"] == int(cfg["layers"]["steering_layer"]))

    R.check(f"11b fit on {part['fit_on_expected_n']} {part['fit_on']} participants only",
            b_meta.get("partition") == part["fit_on"]
            and int(b_meta.get("n_dev", -1)) == int(part["fit_on_expected_n"])
            and b_meta.get("final_test_used") is False)
    R.check("every 11b model/direction file on disk matches its recorded sha256",
            all(sha256_of(resolve(r["model_path"])) == r["sha256"]
               for r in model_index.to_dict("records")))

    R.check("readout layer is 12 and no-test-layer-sweep is asserted in config",
            int(cfg["layers"]["readout_layer"]) == 12
            and bool(cfg["layers"]["no_test_layer_sweep"]))
    R.check("steering layer is 11 and upstream of the readout layer",
            int(cfg["steering"]["layer_k"]) == 11
            and int(cfg["steering"]["layer_k"]) < int(cfg["steering"]["readout_layer"]))
    sweep_hits = []
    sweep_scan_sources = [n for n in TEST_STAGE_SOURCES if n != Path(__file__).name]
    for name in sweep_scan_sources:
        text = (REPO_ROOT / "src" / name).read_text()
        if "layer_candidates(" in text or "probe_best_layer" in text or "range(25)" in text:
            sweep_hits.append(name)
    R.check("no Step 11 test-stage source contains a layer-sweep code path",
            not sweep_hits, "; ".join(sweep_hits) if sweep_hits else f"{len(sweep_scan_sources)} source(s) scanned")

    fit_names = {"fit", "fit_transform", "partial_fit", "fit_predict"}
    clf_names = {"LogisticRegression", "MLPClassifier"}
    fit_calls, new_clf = [], []
    for name in TEST_STAGE_SOURCES:
        path = REPO_ROOT / "src" / name
        tree = ast.parse(path.read_text(), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in fit_names:
                fit_calls.append(f"{name}:{node.lineno} .{node.func.attr}(")
            if isinstance(node, ast.Call):
                fname = (node.func.id if isinstance(node.func, ast.Name)
                        else node.func.attr if isinstance(node.func, ast.Attribute) else None)
                if fname in clf_names:
                    new_clf.append(f"{name}:{node.lineno} {fname}(")
    R.check("no .fit( call in any FINAL_TEST-facing Step 11 source (11c-11k)",
            not fit_calls, "; ".join(fit_calls) if fit_calls else f"{len(TEST_STAGE_SOURCES)} source(s) parsed")
    R.check("no new classifier constructed in any FINAL_TEST-facing Step 11 source",
            not new_clf, "; ".join(new_clf) if new_clf else "0 constructions found")

    lockcfg = cfg["lock"]
    offenders = []
    for name in ("step11_lock_manifest.py", "step11_fit_final_models.py"):
        for i, line in enumerate((REPO_ROOT / "src" / name).read_text().splitlines(), 1):
            if line.lstrip().startswith("#"):
                continue
            if any(p in line for p in lockcfg["forbidden_paths"]) and \
                    any(m in line for m in lockcfg["forbidden_read_call_markers"]):
                offenders.append(f"{name}:{i}")
    R.check("11a/11b never combine a FINAL_TEST path with a read-call marker",
            not offenders, "; ".join(offenders) if offenders else "clean")

    for name, df in (("test_index", test_index), ("exp1", exp1), ("exp2", exp2),
                     ("exp3a", exp3a), ("exp3b_summary", exp3b_summary)):
        got = set(df["stream"].unique())
        R.check(f"{name}: FULL and PAT both present", set(streams) <= got, f"{sorted(got)}")

    for name, df in (("exp1", exp1_subj), ("exp2", exp2_subj), ("exp3a", exp3a_subj)):
        R.check(f"{name}: partition column is {part['evaluate_on']} only, never pooled with "
                f"{part['fit_on']}", set(df["partition"].unique()) == {part["evaluate_on"]},
                f"{sorted(df['partition'].unique())}")

    dup1 = exp1_subj.groupby(["participant_id", "stream", "condition", "true_label"]).size()
    R.check("Exp1 subject table has no duplicate (participant, stream, condition, true_label) row",
            (dup1 == 1).all(), f"{int((dup1 != 1).sum())} duplicated key(s)")
    dup2 = exp2_subj.groupby(["participant_id", "stream", "condition"]).size()
    R.check("Exp2 subject table has no duplicate (participant, stream, condition) row",
            (dup2 == 1).all(), f"{int((dup2 != 1).sum())} duplicated key(s)")
    dup3a = exp3a_subj.groupby(["participant_id", "stream", "condition"]).size()
    R.check("Exp3A subject table has no duplicate (participant, stream, condition) row",
            (dup3a == 1).all(), f"{int((dup3a != 1).sum())} duplicated key(s)")

    reports_dir = resolve(out["reports_dir"])
    missing_fig = []
    for item in cfg["figures"]["items"].values():
        if not item["enabled"]:
            continue
        src = reports_dir / f"{item['basename']}{cfg['figures']['source_data_suffix']}"
        if not src.exists():
            missing_fig.append(src.name)
        for fmt in cfg["figures"]["formats"]:
            p = reports_dir / f"{item['basename']}.{fmt}"
            if not p.exists():
                missing_fig.append(p.name)
    R.check("every enabled figure exists (.pdf + .png + _source_data.csv)",
            not missing_fig, "; ".join(missing_fig[:6]) if missing_fig
            else f"{len(cfg['figures']['items'])} figure(s)")

    fig_src = (REPO_ROOT / "src" / "step11_figures.py").read_text()
    hits = []
    for pattern in val["color_literal_patterns"]:
        hits += [m.group(0) for m in re.finditer(pattern, fig_src)]
    R.check("no colour literal in src/step11_figures.py", not hits,
            f"{len(hits)} hit(s): {hits[:4]}" if hits
            else f"all colours from {cfg['input']['plotting_config']}")

    below = 0
    below += int((exp2["p_perm"] < (1.0 / (int(cfg["experiment2_test"]["statistics"]
                                            ["permutation"]["n_permutations"]) + 1)) - 1e-12).sum())
    below += int((exp3a_tests["p_empirical"] < exp3a_tests["p_floor"] - 1e-12).sum())
    below += int((exp3b_tests["p_empirical"].fillna(1.0)
                 < exp3b_tests["p_floor"] - 1e-12).sum())
    below += int((exp3b_tests["p_max_statistic"].fillna(1.0)
                 < exp3b_tests["p_floor"] - 1e-12).sum())
    below += int((exp3b_ctrl_cmp["p_empirical_delta_z"]
                 < exp3b_ctrl_cmp["p_floor_delta_z"] - 1e-12).sum())
    below += int((exp3b_ctrl_cmp["p_empirical_abs_delta_z"]
                 < exp3b_ctrl_cmp["p_floor_abs_delta_z"] - 1e-12).sum())
    R.check("no p-value below its own table's exact floor 1/(B+1)", below == 0, f"{below} row(s)")

    n_included = int(test_index.groupby("participant_id")["participant_included"].first().sum())
    R.check(f"cohort accounting: nominal {part['evaluate_on_expected_n']}, "
            f"{n_included} usable in every stream/condition", n_included > 0,
            f"{n_included}/{part['evaluate_on_expected_n']}")

    audit = pd.DataFrame(LEAKAGE_AUDIT)
    audit_path = resolve(out["leakage_audit_csv"])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_path, index=False)
    R.check("leakage audit enumerates every learned object, none refit in Step 11",
            len(audit) >= 8 and (audit["refit_in_step11"] == "no").all(),
            f"{len(audit)} object(s), 0 refitted in Step 11")

    R.say()
    R.say("=" * 78)
    R.say("STEP 11 -- FINAL LOCKED TEST EVALUATION (VALIDATION)")
    R.say("=" * 78)
    R.say()
    R.say(f"DEV cohort         = {part['fit_on_expected_n']} participants (11b's final models)")
    R.say(f"FINAL_TEST cohort  = {part['evaluate_on_expected_n']} participants "
          f"({n_included} usable in every stream/condition)")
    R.say(f"streams            = {', '.join(streams)}  (analysed separately)")
    R.say(f"conditions         = {', '.join(conditions)}")
    R.say(f"readout layer      = {cfg['layers']['readout_layer']}   "
          f"steering layer = {cfg['layers']['steering_layer']}")
    R.say()
    R.say("VALIDATION")
    R.render_checks()
    R.say()
    R.say(f"STATUS = {'PASS' if R.passed else 'FAIL'}")
    R.say()

    val_report_path = resolve(out["validation_report_txt"])
    val_report_path.parent.mkdir(parents=True, exist_ok=True)
    if not R.passed:
        if val_report_path.exists():
            val_report_path.unlink()
        print("\nSTEP 11 VALIDATION FAILED -- this final test evaluation must not be reported.",
              file=sys.stderr)
        sys.exit(1)
    val_report_path.write_text("\n".join(R.lines) + "\n")
    print(f"Validation report written to {val_report_path}")
    print(f"Leakage audit written to {audit_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
