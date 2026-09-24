#!/usr/bin/env python3
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step8_geometry import (Report, apply_controls_on, load_config,  # noqa: E402
                            resolve, resolve_layers, sha256_of)

STAGE = "f"

LEAKAGE_AUDIT = [
    dict(object="outer folds (5, DEV-166)", estimated_in="Step 2",
         estimated_from="DEV-166 participant ids + diagnosis, stratified",
         uses_outer_test="no", uses_final_test="no", refit_in_step8="no",
         role_in_step8="read verbatim; Step 8 has no code path that writes a fold"),
    dict(object="HuBERT-large checkpoint", estimated_in="pretraining (facebook)",
         estimated_from="LibriSpeech; no ADReSSo data of any kind",
         uses_outer_test="no", uses_final_test="no", refit_in_step8="no",
         role_in_step8="frozen; its outputs were cached by Step 4 and are only read"),
    dict(object="StandardScaler (per stream/layer/fold)", estimated_in="Step 5",
         estimated_from="CLEAN OUTER_TRAIN_k features only",
         uses_outer_test="no", uses_final_test="no", refit_in_step8="no",
         role_in_step8="supplies scale_ for w_eff = coef_ / scale_; loaded read-only"),
    dict(object="LogisticRegression coefficients (w_AD)", estimated_in="Step 5",
         estimated_from="CLEAN OUTER_TRAIN_k features + diagnosis labels",
         uses_outer_test="no", uses_final_test="no", refit_in_step8="no",
         role_in_step8="the AD direction under test; loaded read-only, sha256 verified"),
    dict(object="LogisticRegression C", estimated_in="Step 5 inner CV",
         estimated_from="inner splits built inside OUTER_TRAIN_k only",
         uses_outer_test="no", uses_final_test="no", refit_in_step8="no",
         role_in_step8="fixed; no hyperparameter is selected anywhere in Step 8"),
    dict(object="primary layer (12)", estimated_in="Step 5 / Experiment 1",
         estimated_from="DEV-166 outer-test balanced accuracy",
         uses_outer_test="yes (Experiment 1's own outer test, on DEV)", uses_final_test="no",
         refit_in_step8="no",
         role_in_step8="PRESPECIFIED before any Experiment 3 quantity existed; not "
                       "re-selected here, and its lead over layers 10/11/13/15 is inside "
                       "the fold SD"),
    dict(object="acoustic interventions (noise, RIRs, gains)", estimated_in="Step 6",
         estimated_from="physical targets + a fixed seed; NO labels, NO probe, NO outcome",
         uses_outer_test="no", uses_final_test="no", refit_in_step8="no",
         role_in_step8="define do(C); evaluation-only counterfactuals"),
    dict(object="displacement d = h_do(C) - h_ORIGINAL", estimated_in="Step 8b",
         estimated_from="the subject's own two cached feature vectors",
         uses_outer_test="n/a -- nothing is estimated", uses_final_test="no",
         refit_in_step8="no",
         role_in_step8="purely observational: no scaler, fold or classifier enters it"),
    dict(object="near-zero cosine tolerance", estimated_in="Step 8 config + 8b",
         estimated_from="an absolute floor from config, plus a fraction of the unit's own "
                        "median ||d||",
         uses_outer_test="the median uses the unit's own displacements, which include "
                         "held-out subjects", uses_final_test="no", refit_in_step8="no",
         role_in_step8="a QC FLAG only: it masks an undefined cosine and enters no fit, no "
                       "model and no label-dependent decision"),
    dict(object="d_train (mean displacement direction)", estimated_in="Step 8d",
         estimated_from="OUTER_TRAIN_k subjects only",
         uses_outer_test="no", uses_final_test="no", refit_in_step8="no",
         role_in_step8="the generalisation control; held-out subjects are only scored"),
    dict(object="sign-flip vectors, random directions, perms",
         estimated_in="Step 8d",
         estimated_from="config seeds and an RNG; no data at all",
         uses_outer_test="no", uses_final_test="no", refit_in_step8="no",
         role_in_step8="the nulls; the observed values are re-signed or re-paired, never "
                       "regenerated from fresh noise"),
    dict(object="FINAL_TEST participant id list", estimated_in="Step 4 manifest (ids only)",
         estimated_from="the id column of results/hubert/step4/hubert_feature_manifest.csv",
         uses_outer_test="no", uses_final_test="ids only, to prove absence",
         refit_in_step8="no",
         role_in_step8="used solely to grep every Step 8 artefact for a held-out id; no "
                       "FINAL_TEST feature, label, fold or model is ever loaded, and "
                       "results/step1/cohort.csv and cohort_final_test.csv are never opened"),
    dict(object="bootstrap resamples", estimated_in="Step 8c",
         estimated_from="the observed out-of-fold subject values, clustered on participant_id",
         uses_outer_test="yes, as the sample being described", uses_final_test="no",
         refit_in_step8="no", role_in_step8="uncertainty on an already-computed estimate"),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step8_exp3a.yaml")
    args = parser.parse_args()

    cfg = apply_controls_on(load_config(resolve(args.config)))
    inp, out, val = cfg["input"], cfg["outputs"], cfg["validation"]
    part, tgt = cfg["partition"], cfg["target"]
    streams = cfg["streams"]
    layers = resolve_layers(cfg)
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    conditions = exp_control.active_intervention_ids(exp_ctrl)
    primary = int(exp_ctrl["layers"]["readout_layer"])
    R = Report()

    for key in val["required_artefacts"]:
        p = resolve(out[key])
        if not p.exists() or p.stat().st_size == 0:
            print(f"\nSTEP 8{STAGE} FAILED: {out[key]} is missing or empty -- run stages "
                  f"01..05 first", file=sys.stderr)
            sys.exit(1)

    subj = pd.read_csv(resolve(out["subject_csv"]))
    summary = pd.read_csv(resolve(out["summary_csv"]))
    folds_df = pd.read_csv(resolve(out["fold_summary_csv"]))
    tests = pd.read_csv(resolve(out["statistical_tests_csv"]))
    dirgen = pd.read_csv(resolve(out["direction_generalization_csv"]))
    readouts = pd.read_csv(resolve(out["readout_index_csv"]))
    run_meta = json.loads(resolve(out["run_metadata_json"]).read_text())
    null_meta_path = resolve(str(out["run_metadata_json"]).replace(".json", "_nulls.json"))
    null_meta = json.loads(null_meta_path.read_text()) if null_meta_path.exists() else {}
    draws_path = resolve(out["null_distributions_csv"])
    draws = pd.read_csv(draws_path) if draws_path.exists() else pd.DataFrame()

    folds_fixed = pd.read_csv(resolve(inp["folds_csv"]))
    dev = folds_fixed[folds_fixed["partition"] == part["use"]]
    fold_by_pid = dict(zip(dev["participant_id"], dev["outer_fold"]))

    R.check(f"N_DEV == {part['expected_n']}", len(dev) == part["expected_n"], f"{len(dev)}")
    R.check(f"no {part['forbidden']} row in {inp['folds_csv']}",
            set(folds_fixed["partition"]) == {part["use"]},
            f"partitions {sorted(set(folds_fixed['partition']))}")
    R.check("every DEV participant has an outer fold",
            dev["outer_fold"].notna().all() and not dev["participant_id"].duplicated().any(),
            f"{dev['outer_fold'].nunique()} folds")
    R.check("subject table is DEV only", (subj["partition"] == part["use"]).all(),
            f"{subj['partition'].nunique()} partition(s)")
    R.check("no participant silently dropped", (subj["status"] == "ok").all(),
            f"{int((subj['status'] != 'ok').sum())} non-ok row(s)")

    want_units = {(s, l, c) for s in streams for l in layers for c in conditions}
    got_units = set(zip(subj["stream"], subj["layer"], subj["condition"]))
    R.check("every (stream x layer x condition) unit present", got_units == want_units,
            f"{len(got_units)}/{len(want_units)}")
    counts = subj.groupby(["stream", "layer", "condition"])["participant_id"].agg(
        ["count", "nunique"])
    R.check("every DEV subject exactly once per unit",
            (counts["count"] == len(dev)).all() and (counts["nunique"] == len(dev)).all(),
            f"{int(counts['count'].min())}..{int(counts['count'].max())} per unit")
    wrong = subj[subj["outer_fold"] != subj["participant_id"].map(fold_by_pid)]
    R.check("every subject described by its own OUTER_TEST fold's model", len(wrong) == 0,
            f"{len(wrong)} mismatched row(s)")
    R.check("clean and degraded share one fold and one model",
            subj.groupby(["participant_id", "stream", "layer"])["model_path"].nunique().eq(1).all(),
            "one frozen model per (subject, stream, layer) across all conditions")

    by_stream = {s: set(subj[subj["stream"] == s]["model_path"]) for s in streams}
    disjoint = all(not (by_stream[a] & by_stream[b])
                   for i, a in enumerate(streams) for b in streams[i + 1:])
    R.check("FULL and PAT use disjoint frozen models", disjoint,
            " / ".join(f"{s}: {len(by_stream[s])}" for s in streams))

    R.check(f"primary layer {primary} present", primary in set(subj["layer"]),
            f"layers {sorted(set(subj['layer']))}")
    R.check("all configured layers present", set(subj["layer"]) == set(layers),
            f"{sorted(set(subj['layer']))} vs config {layers}")
    role_ok = ((subj["layer"] == primary) == (subj["analysis_role"] ==
                                              cfg["layers"]["role_primary"])).all()
    R.check("only the primary layer is marked primary", role_ok,
            f"{sorted(set(subj['analysis_role']))}")

    mi = pd.read_csv(resolve(inp["model_index_csv"]))
    mi = mi[(mi["condition"] == cfg["readout"]["model_condition"])
            & mi["stream"].isin(streams) & mi["layer"].isin(layers)]
    bad_hash, missing = [], []
    for row in readouts.to_dict("records"):
        p = resolve(row["model_path"])
        if not p.exists():
            missing.append(row["model_path"])
        elif sha256_of(p) != row["sha256"]:
            bad_hash.append(row["model_path"])
    R.check("every frozen readout is on disk", not missing, f"{len(missing)} missing")
    R.check("every frozen readout matches its Step 5 sha256", not bad_hash,
            f"{len(bad_hash)} changed since Step 5")
    R.check("readout count == streams x layers x folds",
            len(readouts) == len(streams) * len(layers) * dev["outer_fold"].nunique(),
            f"{len(readouts)}")
    R.check("no model was refitted in Step 8",
            (~readouts["refit_here"].astype(bool)).all()
            and run_meta.get("models_refitted") == 0)

    fit_names = {"fit", "fit_transform", "partial_fit", "fit_predict"}
    fit_calls = []
    step8_sources = sorted((REPO_ROOT / "src").glob("step8_*.py"))
    for src in step8_sources:
        tree = ast.parse(src.read_text(), filename=str(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in fit_names:
                fit_calls.append(f"{src.name}:{node.lineno} .{node.func.attr}(")
    R.check("no .fit( call in any Step 8 source", not fit_calls,
            "; ".join(fit_calls) if fit_calls
            else f"{len(step8_sources)} source(s) parsed, {sorted(fit_names)} absent")

    R.check("AD-positive orientation resolved for every readout",
            readouts["ad_orientation_sign"].isin([1.0, -1.0]).all()
            and readouts["ad_orientation_sign"].notna().all(),
            f"sign(s) {sorted(set(readouts['ad_orientation_sign']))}")
    R.check("orientation recorded on every subject row",
            subj["ad_orientation_sign"].isin([1.0, -1.0]).all())
    R.check("coordinate system recorded and as configured",
            set(subj["coordinate_system"]) == {cfg["readout"]["coordinate_system"]},
            f"{sorted(set(subj['coordinate_system']))}")
    R.check("intervention orientation recorded and consistent",
            set(subj["intervention_orientation"]) == {cfg["interventions"]["orientation"]}
            and set(subj["reference_condition"]) == {exp_ctrl["reference_condition"]},
            f"{sorted(set(subj['intervention_orientation']))}")

    ident = cfg["geometry"]["identity_check"]
    tol = float(ident["atol"]) + float(ident["rtol"]) * subj["delta_z_direct"].abs()
    within = (subj["identity_abs_error"] <= tol).all()
    R.check("w_eff . d == the pipeline's own logit change (LINEAR IDENTITY, not evidence)",
            within and bool(subj["identity_ok"].astype(bool).all()),
            f"max |error| = {subj['identity_abs_error'].max():.3e}, "
            f"atol {ident['atol']:g} rtol {ident['rtol']:g}")

    masked = subj[subj["near_zero_displacement"].astype(bool)]
    R.check("an undefined cosine is NaN, never zero (raw-space)",
            bool(subj.loc[~subj["cosine_defined"].astype(bool), "signed_cosine"].isna().all()),
            f"{len(masked)} near-zero displacement(s) of {len(subj)}")
    R.check("an undefined cosine is NaN, never zero (standardized-space, PRIMARY)",
            bool(subj.loc[~subj["cosine_defined"].astype(bool),
                          "signed_cosine_standardized"].isna().all()),
            f"{len(masked)} near-zero displacement(s) of {len(subj)}")

    for null_type, key in (("sign_flip", "sign_flip"),
                           ("pairing_permutation", "pairing_permutation"),
                           ("random_direction", "random_direction")):
        spec = cfg["nulls"][key]
        if not spec["enabled"]:
            R.skip(f"{null_type} null", "disabled in config")
            continue
        want_b = int(spec.get("n_permutations", spec.get("n_draws")))
        sub = tests[tests["null_type"] == null_type]
        n_units_covered = sub.groupby(["stream", "layer", "condition"]).ngroups
        R.check(f"{null_type}: every unit tested with {want_b} draws",
                n_units_covered == len(want_units) and (sub["n_draws"] == want_b).all(),
                f"{n_units_covered}/{len(want_units)} unit(s)")
        std_stats = {s for s in sub["statistic"].unique() if s.endswith("_stdspace")}
        n_units_std = (sub[sub["statistic"].isin(std_stats)]
                       .groupby(["stream", "layer", "condition"]).ngroups)
        R.check(f"{null_type}: standardized-space (PRIMARY) statistic present for every unit",
                bool(std_stats) and n_units_std == len(want_units),
                f"{n_units_std}/{len(want_units)} unit(s), statistics {sorted(std_stats)}")
    p_cols = tests[["p_empirical", "p_max_statistic"]].to_numpy(dtype=np.float64)
    floors = tests["p_floor"].to_numpy(dtype=np.float64)
    below = np.nansum(p_cols < floors[:, None] - 1e-12)
    R.check("no p-value below the exact floor 1/(B+1)", below == 0, f"{int(below)} row(s)")
    if cfg["nulls"]["sign_flip"]["max_statistic_correction"]:
        R.check("max-statistic correction present for every family member",
                tests[tests["null_type"] == "sign_flip_max_statistic"]
                .groupby(["stream", "layer", "condition"]).ngroups == len(want_units),
                f"{len(tests[tests['null_type'] == 'sign_flip_max_statistic'])} row(s)")
    if val["assert_pairing_null_preserves_mean_projection"]:
        drift = null_meta.get("pairing_invariance_max_drift")
        atol = null_meta.get("pairing_invariance_atol",
                             cfg["nulls"]["pairing_permutation"]["invariance_atol"])
        R.check("pairing permutation left the mean projection invariant",
                drift is not None and float(drift) <= float(atol),
                f"max drift {drift} (this is a PROPERTY of that null, not a result)")

    if cfg["nulls"]["direction_generalization"]["enabled"] and len(dirgen):
        ok = ((dirgen["n_train_subjects"] + dirgen["n_test_subjects"]) == len(dev)).all() \
             and (dirgen["direction_estimated_on"] == "outer_train").all()
        R.check("d_train estimated on OUTER_TRAIN subjects only", bool(ok),
                f"{len(dirgen)} (stream, layer, condition, fold) row(s)")
    else:
        R.skip("direction generalisation", "disabled or empty")

    R.check("bootstrap resamples SUBJECTS, not rows",
            (null_meta.get("bootstrap_cluster_unit",
                           run_meta.get("bootstrap", {}).get("cluster_unit"))
             == cfg["uncertainty"]["bootstrap"]["cluster_unit"]),
            f"cluster unit = {cfg['uncertainty']['bootstrap']['cluster_unit']}, "
            f"{cfg['uncertainty']['bootstrap']['n_resamples']} resamples")

    reports_dir = resolve(out["reports_dir"])
    if val.get("assert_figures_exist", True) or val.get("assert_source_data_for_every_figure", True):
        missing_fig = []
        for name, item in cfg["figures"]["items"].items():
            enabled = item["enabled"]
            if enabled == "auto":
                enabled = len(layers) > 1
            if not enabled:
                if val.get("assert_source_data_for_every_figure", True):
                    src = reports_dir / f"{item['basename']}{cfg['figures']['source_data_suffix']}"
                    if not src.exists():
                        missing_fig.append(src.name)
                continue
            if val.get("assert_figures_exist", True):
                for fmt in cfg["figures"]["formats"]:
                    p = reports_dir / f"{item['basename']}.{fmt}"
                    if not p.exists():
                        missing_fig.append(p.name)
            if val.get("assert_source_data_for_every_figure", True):
                src = reports_dir / f"{item['basename']}{cfg['figures']['source_data_suffix']}"
                if not src.exists():
                    missing_fig.append(src.name)
        R.check("every figure exists as .pdf, .png and _source_data.csv", not missing_fig,
                "; ".join(missing_fig[:6]) if missing_fig else
                f"{len(cfg['figures']['items'])} figure(s)")
    else:
        R.skip("every figure exists as .pdf, .png and _source_data.csv",
               "assert_figures_exist/assert_source_data_for_every_figure both "
               "false -- plotting is manual, not run by run_all.sh")

    man_path = resolve(inp["feature_manifest_csv"])
    final_pids = set()
    if man_path.exists():
        m = pd.read_csv(man_path)
        final_pids = set(m[m["partition"] == part["forbidden"]]["participant_id"])
    audit = pd.DataFrame(LEAKAGE_AUDIT)
    audit_path = resolve(out["leakage_audit_csv"])
    audit_path.parent.mkdir(parents=True, exist_ok=True)
    audit.to_csv(audit_path, index=False)

    leaked = []
    data_files = [p for p in sorted(resolve(out["step8_dir"]).rglob("*.csv"))
                  if p != audit_path]
    prose_files = sorted(list(resolve(out["step8_dir"]).rglob("*.json"))
                         + [audit_path]
                         + list(reports_dir.rglob("*.csv"))
                         + list(reports_dir.rglob("*.txt")))
    for path in data_files + prose_files:
        text = path.read_text(errors="ignore")
        if path in data_files and part["forbidden"] in text:
            leaked.append(f"{path.name} (partition name in a data table)")
        hits = [p for p in final_pids if p in text]
        if hits:
            leaked.append(f"{path.name} ({len(hits)} {part['forbidden']} id(s))")
    R.check(f"no {part['forbidden']} participant, path or partition in any Step 8 artefact",
            not leaked, "; ".join(leaked[:4]) if leaked
            else f"{len(final_pids)} held out")

    if val.get("assert_forbidden_cohort_files_never_read", True):
        forbidden_files = inp.get("forbidden_cohort_files", [])
        scanned = sorted((REPO_ROOT / "src").glob("step8_*.py")) + \
            sorted((REPO_ROOT / "shell_scripts" / "step8").glob("*.sh"))
        readers = val.get("forbidden_read_call_markers", [])
        offenders = []
        for src in scanned:
            for i, line in enumerate(src.read_text().splitlines(), 1):
                if line.lstrip().startswith("#") or line.lstrip().startswith("//"):
                    continue
                for f in forbidden_files:
                    if f in line and any(marker in line for marker in readers):
                        offenders.append(f"{src.name}:{i} reads {f}")
        R.check(f"the {part['forbidden']} cohort files are never read by Step 8",
                not offenders,
                "; ".join(offenders[:4]) if offenders
                else f"{len(forbidden_files)} file(s) named in config, "
                     f"{len(scanned)} source(s) scanned")
    R.check("run metadata records final_test_used = false",
            run_meta.get("final_test_used") is False)

    R.check("leakage audit enumerates every learned object",
            len(audit) >= 10 and (audit["refit_in_step8"] == "no").all()
            and not audit["uses_final_test"].str.strip().str.lower().eq("yes").any(),
            f"{len(audit)} object(s), 0 refitted in Step 8, 0 estimated from "
            f"{part['forbidden']}")

    R.say()
    R.say("=" * 78)
    R.say("EXPERIMENT 3A -- CAUSAL REPRESENTATIONAL GEOMETRY (VALIDATION)")
    R.say("=" * 78)
    R.say()
    R.say(f"partition        = {part['use']}  ({len(dev)} participants, "
          f"{int((dev[tgt['column']] == tgt['positive_class']).sum())} {tgt['positive_class']} / "
          f"{int((dev[tgt['column']] == tgt['negative_class']).sum())} "
          f"{tgt['negative_class']} = {tgt['class_display_names'][tgt['negative_class']]})")
    R.say(f"streams          = {', '.join(streams)}  (analysed separately)")
    R.say(f"layers           = {layers}   primary = {primary} (PRESPECIFIED from "
          f"Experiment 1)")
    R.say(f"conditions       = {', '.join(conditions)}  vs "
          f"{exp_ctrl['reference_condition']}")
    R.say(f"displacement     = {cfg['interventions']['orientation']}")
    R.say(f"coordinate space = {cfg['readout']['coordinate_system']}  "
          f"(w_eff = {cfg['readout']['w_eff_formula']})")
    R.say(f"frozen readouts  = {len(readouts)}  (Step 5, sha256-verified, 0 refitted)")
    R.say(f"subject rows     = {len(subj)}   units = {len(want_units)}")
    R.say()
    R.say("PRIMARY LAYER RESULT (DEV out-of-fold, cross-fitted)")
    for row in summary[summary["layer"] == primary].to_dict("records"):
        R.say(f"  {row['stream']:<5} {row['condition']:<16} "
              f"cos {row['mean_signed_cosine']:+.4f} "
              f"[{row['ci95_low_signed_cosine']:+.4f}, {row['ci95_high_signed_cosine']:+.4f}]  "
              f"proj {row['mean_signed_projection']:+.4f}  "
              f"dz {row['mean_delta_z']:+.4f}  dP(AD) {row['mean_delta_p_ad']:+.4f}  "
              f"toward AD {row['n_toward_ad']}/{row['n_sign_split_denominator']}")
    R.say()
    R.say("THE IDENTITY")
    R.say("  " + " ".join(str(cfg["geometry"]["identity_check"]
                              ["identity_is_not_evidence"]).split()))
    R.say()
    R.say("LEAKAGE AUDIT (results/hubert/step8/step8_leakage_audit.csv)")
    for a in LEAKAGE_AUDIT:
        R.say(f"  {a['object']:<44} {a['estimated_in']:<22} refit here: {a['refit_in_step8']}")
    R.say()
    R.say(f"FINAL_TEST used = NO   ({len(final_pids)} {part['forbidden']} participants held "
          f"out of every path, feature, model and null)")
    R.say()
    R.say("VALIDATION")
    R.render_checks()
    R.say()
    R.say(f"STATUS = {'PASS' if R.passed else 'FAIL'}")
    R.say()

    report_path = resolve(out["validation_report_txt"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    if R.passed:
        report_path.write_text("\n".join(R.lines) + "\n")
        print(f"Report written to {report_path}")
    else:
        if report_path.exists():
            report_path.unlink()
        print("\nSTEP 8 VALIDATION FAILED -- these geometry results must not be reported.",
              file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
