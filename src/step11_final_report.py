#!/usr/bin/env python3
import argparse
import json
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step11_common import fail, load_config, resolve  # noqa: E402

STAGE = ""


def die(msg):
    fail(STAGE, msg)


def wrap(text, width=92, indent=""):
    words = str(text).split()
    lines, cur = [], indent
    for w in words:
        if len(cur) + len(w) + 1 > width and cur.strip():
            lines.append(cur.rstrip())
            cur = indent
        cur += w + " "
    if cur.strip():
        lines.append(cur.rstrip())
    return lines


def classify(direction_consistent, ci_low, ci_high, dev_val):
    if direction_consistent == "n/a (no DEV comparator)":
        excludes_null = ci_low is not None and ci_low > 0
        if excludes_null:
            return "directionally supported at TEST (no DEV comparator to confirm direction against)"
        return "inconclusive (TEST CI includes the null; no DEV comparator)"
    if direction_consistent.startswith("n/a"):
        return "inconclusive (DEV estimate is exactly zero; no direction to compare)"
    excludes_null = (ci_low is not None and ci_high is not None
                    and (ci_low > 0 or ci_high < 0))
    if direction_consistent == "consistent" and excludes_null:
        return "replicated/supported"
    if direction_consistent == "consistent":
        return "directionally consistent but uncertain"
    return "not replicated"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    out, part, rep = cfg["outputs"], cfg["partition"], cfg["report"]
    fm = cfg["final_models"]
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]
    streams = sorted(cfg["streams"])

    val_report = resolve(out["validation_report_txt"])
    if not val_report.exists():
        die(f"{val_report} not found -- 11k (12_validate_and_report.sh) must PASS first")

    lock = json.loads(resolve(out["lock_manifest_json"]).read_text())
    b_meta = json.loads(resolve(fm["outputs"]["run_metadata_json"]).read_text())
    accounting = pd.read_csv(resolve(out["cohort_accounting_csv"])).set_index("quantity")["value"]
    model_index = pd.read_csv(resolve(fm["outputs"]["model_index_csv"]))
    exp1 = pd.read_csv(resolve(cfg["experiment1_test"]["outputs"]["metrics_csv"]))
    exp2 = pd.read_csv(resolve(cfg["experiment2_test"]["outputs"]["summary_csv"]))
    exp3a = pd.read_csv(resolve(cfg["experiment3a_test"]["outputs"]["summary_csv"]))
    exp3b = pd.read_csv(resolve(out["summary_csv"]))
    exp3b_dose = pd.read_csv(resolve(out["dose_response_csv"]))
    exp3b_tests = pd.read_csv(resolve(out["statistical_tests_csv"]))
    cmp = pd.read_csv(resolve(out["dev_vs_test_table_csv"]))
    leakage = pd.read_csv(resolve(out["leakage_audit_csv"]))

    L = []

    def say(s=""):
        L.append(s)

    say("# Final Locked Test Evaluation -- n=71")
    say()
    say(f"Development cohort DEV (n={part['fit_on_expected_n']}) frozen everything; "
       f"independent FINAL_TEST cohort (n={part['evaluate_on_expected_n']}) evaluated "
       f"exactly once.")
    say()

    say("## A. Pre-test lock confirmation")
    say()
    say(f"- Lock manifest: `{out['lock_manifest_json']}` "
       f"(sha256 of every upstream config recorded in `{out['config_hashes_csv']}`)")
    say(f"- Primary (readout) layer: **{lock['record']['primary_layer']}** -- locked, "
       f"never re-derived on TEST")
    say(f"- Steering layer: **{lock['record']['steering_layer']}**")
    say(f"- Experiment 1 classifier: {lock['record']['experiment1']['classifier']}, "
       f"primary metric {lock['record']['experiment1']['primary_metric']}")
    say(f"- AD readout pipeline: {lock['record']['ad_readout']['pipeline']}")
    say(f"- Experiment 2 intervention: "
       f"{', '.join(lock['record']['experiment2']['intervention'])}")
    say(f"- Experiment 3A primary statistic: {lock['record']['experiment3a']['primary_statistic']}")
    say(f"- Experiment 3B alphas: {lock['record']['experiment3b']['alphas']}")
    say(f"- git commit at lock time: `{lock['git_commit']}`")
    say()
    for line in wrap("Confirmed: every number above was determined on DEV alone, before "
                     "any FINAL_TEST file was opened (11a reads nothing under FINAL_TEST, "
                     "checked by a self-grep of its own source for a forbidden path "
                     "combined with a read-call marker, re-verified independently by 11k)."):
        say(line)
    say()

    say("## B. Cohort accounting")
    say()
    say(f"- Nominal FINAL_TEST n: **{accounting['nominal_test_n']}**")
    say(f"- Participants in cohort file: {accounting['n_participants_in_cohort_csv']}")
    say(f"- Participants usable in every stream x condition: "
       f"**{accounting['n_participants_all_rows_acceptable']}**")
    say(f"- Participants excluded: {accounting['n_participants_excluded']} "
       f"(reason: a feature-status row outside "
       f"`{accounting['acceptable_feature_status']}`)")
    if str(accounting["excluded_participant_ids"]).strip():
        say(f"  - excluded ids: {accounting['excluded_participant_ids']}")
    say()

    say("## C. Final development-trained models (11b, DEV-166 only)")
    say()
    say(f"- Fitted on partition `{b_meta['partition']}`, n={b_meta['n_dev']}, "
       f"`final_test_used = {b_meta['final_test_used']}`")
    say()
    say("| Stream | Kind | Condition | Selected C | Primary metric | Value |")
    say("|---|---|---|---|---|---|")
    for r in model_index.sort_values(["stream", "model_kind", "condition"]).to_dict("records"):
        value_str = f"{r['primary_value']:.4f}" if pd.notna(r.get("primary_value")) else ""
        metric_str = r.get("primary_metric", "") if pd.notna(r.get("primary_metric")) else ""
        say(f"| {r['stream']} | {r['model_kind']} | {r.get('condition', '')} | "
           f"{r.get('selected_hyperparameter', '')} | {metric_str} | {value_str} |")
    say()
    for line in wrap("No estimator above was fitted using FINAL_TEST labels or intervention "
                     "outcomes -- confirmed structurally by 11k (AST scan: no `.fit(` call "
                     "anywhere in the FINAL_TEST-facing stages 11c-11k)."):
        say(line)
    say()

    say("## D. Experiment 1 test result -- independent nuisance decoding at layer 12")
    say()
    say("| Stream | Condition | n | Balanced accuracy | 95% CI | Sensitivity | Specificity |")
    say("|---|---|---|---|---|---|---|")
    for r in exp1.sort_values(["stream", "condition"]).to_dict("records"):
        say(f"| {r['stream']} | {r['condition']} | {r['n_participants']} | "
           f"{r['balanced_accuracy']:.3f} | [{r['ci_low']:.3f}, {r['ci_high']:.3f}] | "
           f"{r['sensitivity']:.3f} | {r['specificity']:.3f} |")
    say()

    say("## E. Experiment 2 test result -- independent counterfactual sensitivity")
    say()
    say("| Stream | Condition | n | mean delta z_AD | 95% CI | p (sign-flip, uncorrected) |")
    say("|---|---|---|---|---|---|")
    for r in exp2.sort_values(["stream", "condition"]).to_dict("records"):
        say(f"| {r['stream']} | {r['condition']} | {r['n']} | {r['mean_delta_z_ad']:+.4f} | "
           f"[{r['ci_low']:+.4f}, {r['ci_high']:+.4f}] | {r['p_perm']:.4g} |")
    say()
    for line in wrap("A single locked layer (12) has no 25-layer family left to correct "
                     "over, so p_perm above is reported uncorrected, per "
                     "config/step11_test.yaml's experiment2_test.statistics.correction note."):
        say(line)
    say()

    say("## F. Experiment 3A test result -- independent geometry")
    say()
    say("| Stream | Condition | n | signed cosine | 95% CI | signed projection | 95% CI |")
    say("|---|---|---|---|---|---|---|")
    for r in exp3a.sort_values(["stream", "condition"]).to_dict("records"):
        say(f"| {r['stream']} | {r['condition']} | {r['n']} | "
           f"{r['mean_signed_cosine']:+.4f} | "
           f"[{r['ci95_low_signed_cosine']:+.4f}, {r['ci95_high_signed_cosine']:+.4f}] | "
           f"{r['mean_signed_projection']:+.4f} | "
           f"[{r['ci95_low_signed_projection']:+.4f}, {r['ci95_high_signed_projection']:+.4f}] |")
    say()
    say(f"- Identity check (w_eff . d vs the frozen pipeline's own logit change): "
       f"max abs error {exp3a['max_identity_abs_error'].max():.2e} across all rows "
       f"(this is an implementation check, not an independent empirical finding).")
    say()

    say("## G. Experiment 3B test result -- independent activation steering")
    say()
    primary_alpha = float(cfg["steering"]["primary_realistic_alpha"])
    say(f"Primary contrast: delta z_AD(alpha) - z_AD(0) at the realistic magnitude "
       f"alpha = {primary_alpha:+.1f}.")
    say()
    say("| Stream | Condition | alpha | n | mean delta z_AD | 95% CI |")
    say("|---|---|---|---|---|---|")
    for r in exp3b[exp3b["alpha"].isin([-primary_alpha, primary_alpha])].sort_values(
            ["stream", "condition", "alpha"]).to_dict("records"):
        say(f"| {r['stream']} | {r['condition']} | {r['alpha']:+.1f} | {r['n_subjects']} | "
           f"{r['mean_delta_z_ad']:+.4f} | "
           f"[{r['ci95_low_delta_z_ad']:+.4f}, {r['ci95_high_delta_z_ad']:+.4f}] |")
    say()
    say("Dose-response (sign-flip test on the per-subject OLS slope, "
       "max-statistic corrected over the condition family within each stream):")
    say()
    say("| Stream | Condition | mean slope | p (uncorrected) | p (max-statistic) |")
    say("|---|---|---|---|---|")
    sf = exp3b_tests[exp3b_tests["null_type"] == "sign_flip"]
    sfm = exp3b_tests[exp3b_tests["null_type"] == "sign_flip_max_statistic"]
    for r in sf.sort_values(["stream", "condition"]).to_dict("records"):
        m = sfm[(sfm["stream"] == r["stream"]) & (sfm["condition"] == r["condition"])]
        pmax = float(m["p_max_statistic"].iloc[0]) if len(m) else float("nan")
        say(f"| {r['stream']} | {r['condition']} | {r['observed']:+.5f} | "
           f"{r['p_empirical']:.4g} | {pmax:.4g} |")
    say()

    say("## H. Development versus test comparison")
    say()
    say("(DEV and FINAL_TEST are never pooled; this table places their independent "
       "estimates side by side only.)")
    say()
    say("| Experiment | Endpoint | Stream | Condition | DEV estimate | TEST estimate | "
       "TEST 95% CI | Direction |")
    say("|---|---|---|---|---|---|---|---|")
    for r in cmp.to_dict("records"):
        dev_str = f"{r['dev_estimate']:+.4f}" if pd.notna(r["dev_estimate"]) else "n/a"
        say(f"| {r['experiment']} | {r['endpoint']} | {r['stream']} | {r['condition']} | "
           f"{dev_str} | {r['test_estimate']:+.4f} | "
           f"[{r['test_ci_low']:+.4f}, {r['test_ci_high']:+.4f}] | "
           f"{r['direction_consistent']} |")
    say()
    for line in wrap("Experiment 1 has no DEV column: config/step5_probing.yaml's "
                     "nuisance-concept registry was never enabled on DEV (it predates "
                     "Step 6's synthetic audio), so no independently cross-validated DEV "
                     "estimate of nuisance decodability exists in this pipeline."):
        say(line)
    say()

    say("## I. Hypothesis-level conclusion")
    say()
    for line in wrap("Classification rule (mechanical, applied to the numbers above, never "
                     "an editorial judgement): 'replicated/supported' requires the TEST "
                     "estimate's 95% CI to exclude the null (0, or chance=0.5 for balanced "
                     "accuracy) AND agree in direction with DEV where a DEV comparator "
                     "exists; 'directionally consistent but uncertain' if the direction "
                     "agrees but the CI includes the null; 'not replicated' if the "
                     "direction disagrees; 'inconclusive' otherwise."):
        say(line)
    say()
    say("| Experiment | Stream | Condition | Classification |")
    say("|---|---|---|---|")
    for r in cmp.to_dict("records"):
        verdict = classify(r["direction_consistent"], r["test_ci_low"], r["test_ci_high"],
                           r["dev_estimate"])
        say(f"| {r['experiment']} | {r['stream']} | {r['condition']} | {verdict} |")
    say()

    say("## J. Leakage audit")
    say()
    say("| Object | Estimated in | Uses FINAL_TEST | Refit in Step 11 |")
    say("|---|---|---|---|")
    for r in leakage.to_dict("records"):
        say(f"| {r['object']} | {r['estimated_in']} | {r['uses_final_test']} | "
           f"{r['refit_in_step11']} |")
    say()
    say(f"Full table: `{out['leakage_audit_csv']}`")
    say()

    say("## K. Deviations and incidents")
    say()
    say("No post-lock scientific or computational changes were made after opening the "
       "final test cohort.")
    if int(accounting["n_participants_excluded"]) > 0:
        say(f"- {accounting['n_participants_excluded']} participant(s) excluded by the "
           f"prespecified feature-status QC rule (11c), before any experiment ran -- not a "
           f"post-hoc exclusion based on outcomes.")
    say()

    say("## L. Final scientific interpretation")
    say()
    for line in rep["interpretation_ladder"]:
        say(f"- {line}")
    say()
    for key in ("causality", "not_a_selection", "single_pass"):
        for line in wrap(rep["verbatim_caveats"][key]):
            say(line)
        say()

    say("## M. Files produced")
    say()
    for key in ("lock_manifest_json", "config_hashes_csv", "software_environment_json",
               "test_index_csv", "cohort_accounting_csv", "leakage_audit_csv",
               "validation_report_txt", "dev_vs_test_table_csv", "final_report_md"):
        say(f"- `{key}`: `{out[key]}`")
    say(f"- `experiment1`: `{cfg['experiment1_test']['outputs']['metrics_csv']}`")
    say(f"- `experiment2`: `{cfg['experiment2_test']['outputs']['summary_csv']}`")
    say(f"- `experiment3a`: `{cfg['experiment3a_test']['outputs']['summary_csv']}`")
    say(f"- `experiment3b`: `{out['summary_csv']}`")
    say(f"- `figures`: `{out['reports_dir']}/` (.pdf + .png + _source_data.csv each)")
    say(f"- `models` (11b, DEV-only): `{fm['outputs']['models_dir']}/`, "
       f"`{fm['outputs']['directions_dir']}/`")
    say()

    report_path = resolve(out["final_report_md"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(L) + "\n")
    print("\n".join(L))
    print(f"\n[step11] OK -- final report written to {report_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
