#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step8_geometry import fail, load_config, resolve, resolve_layers  # noqa: E402

STAGE = "g"


def wrap(text, width=76, indent="  "):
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step8_exp3a.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out, rep = cfg["input"], cfg["outputs"], cfg["report"]
    part, tgt = cfg["partition"], cfg["target"]
    streams = cfg["streams"]
    layers = resolve_layers(cfg)
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    conditions = exp_control.active_intervention_ids(exp_ctrl)
    primary = int(exp_ctrl["layers"]["readout_layer"])

    gate = resolve(out["validation_report_txt"])
    if not gate.exists():
        fail(STAGE, f"{out['validation_report_txt']} does not exist -- the validation gate "
                    f"must pass before a report is written")

    subj = pd.read_csv(resolve(out["subject_csv"]))
    summary = pd.read_csv(resolve(out["summary_csv"]))
    tests = pd.read_csv(resolve(out["statistical_tests_csv"]))
    dirgen = pd.read_csv(resolve(out["direction_generalization_csv"]))
    pairs = pd.read_csv(resolve(out["direction_pairs_csv"]))
    ident = pd.read_csv(resolve(out["identity_check_csv"]))
    audit = pd.read_csv(resolve(out["leakage_audit_csv"]))
    readouts = pd.read_csv(resolve(out["readout_index_csv"]))
    crosscheck = pd.read_csv(resolve(out["crosscheck_csv"]))
    folds_fixed = pd.read_csv(resolve(inp["folds_csv"]))
    dev = folds_fixed[folds_fixed["partition"] == part["use"]]

    L = []

    def say(s=""):
        L.append(s)

    say("=" * 78)
    say("EXPERIMENT 3A -- CAUSAL REPRESENTATIONAL GEOMETRY")
    say("Is the intervention-induced representational displacement aligned with")
    say("the direction the frozen AD readout uses?")
    say("=" * 78)
    say()

    say("A. DATA USED")
    say()
    say(f"  development cohort        {len(dev)} participants "
        f"({int((dev[tgt['column']] == tgt['positive_class']).sum())} "
        f"{tgt['positive_class']}, "
        f"{int((dev[tgt['column']] == tgt['negative_class']).sum())} "
        f"{tgt['negative_class']} = {tgt['class_display_names'][tgt['negative_class']]})")
    say(f"  analysed after QC         {subj['participant_id'].nunique()} participants; "
        f"{len(subj)} subject rows over "
        f"{subj.groupby(['stream', 'layer', 'condition']).ngroups} units")
    say(f"  near-zero displacements   "
        f"{int(subj['near_zero_displacement'].sum())} row(s) flagged; their cosine is NaN, "
        f"never 0, and their projection and logit change are still valid")
    say(f"  per outer fold            " + ", ".join(
        f"fold {int(k)}: {int(v)}" for k, v in
        dev.groupby('outer_fold')['participant_id'].nunique().items()))
    for s in streams:
        n = subj[subj["stream"] == s]["participant_id"].nunique()
        say(f"  {s:<24}  {n}/{len(dev)} participants have features for every condition")
    say(f"  FINAL TEST ({part['forbidden_expected_n']})            NOT ACCESSED. Step 8 reads "
        f"no {part['forbidden']} feature, label, path or model; the gate greps every "
        f"artefact for one.")
    say()

    say("B. MODELS USED")
    say()
    say(f"  HuBERT checkpoint         {rep['hubert_checkpoint']} "
        f"({'FROZEN' if rep['hubert_frozen'] else 'not frozen'}; no forward pass runs in "
        f"Step 8 at all -- the features were cached by Step 4)")
    for line in wrap(f"pooling: {rep['pooling_description']}", indent="  "):
        say(line)
    say(f"  layer                     {primary:02d}, prespecified from Experiment 1 on DEV")
    for line in wrap(cfg["layers"]["primary_layer_caveat"], indent="    "):
        say(line)
    say(f"  configured layers         {layers} "
        f"({'primary only' if layers == [primary] else 'sweep; only ' + str(primary) + ' is primary'})")
    say(f"  AD classifier             {cfg['readout']['pipeline_description']}, "
        f"one refit per (stream, layer, outer fold)")
    say(f"  frozen models used        {len(readouts)}, from {inp['model_index_csv']}, "
        f"sha256-verified, 0 refitted in Step 8")
    for s in streams:
        r = readouts[readouts["stream"] == s]
        cs = sorted(set(r["selected_hyperparameter"]))
        say(f"    {s:<5} C in {cs}, AD orientation sign "
            f"{sorted(set(r['ad_orientation_sign']))}, ||w_eff|| in "
            f"[{r['w_eff_norm'].min():.4f}, {r['w_eff_norm'].max():.4f}]")
    say(f"  preprocessing             StandardScaler, fitted by Step 5 on CLEAN "
        f"OUTER_TRAIN_k only; Step 8 uses its scale_ and refits nothing")
    say(f"  positive-class orientation VERIFIED against pipeline.classes_ for every model "
        f"(never assumed); classes_ = "
        f"{sorted(set(readouts['classes_']))}, AD is class value "
        f"{cfg['readout']['orientation']['ad_label_value']}")
    say(f"  streams                   {', '.join(streams)}, analysed separately -- separate "
        f"models, scalers, directions, nulls and summaries; nothing pooled")
    say()

    say("C. DISPLACEMENT DEFINITION")
    say()
    say(f"      d_i = h_i^do(C) - h_i^{exp_ctrl['reference_condition']}   "
        f"at layer {primary:02d}")
    say()
    for line in wrap(cfg["interventions"]["orientation_description"]):
        say(line)
    say()
    for line in wrap("c0 is always the clean recording and c1 always the degraded one; there "
                     "is no code path that computes the reverse difference, so there is "
                     "nothing to sign-correct. This is the same orientation Experiment 2 uses "
                     "for delta_z = z(degraded) - z(clean)."):
        say(line)
    say()
    for line in wrap(f"COORDINATE SYSTEM (PRIMARY): "
                     f"{cfg['readout']['coordinate_system_description']}"):
        say(line)
    say()
    for line in wrap(f"DIAGNOSTIC (backward-compatibility only): "
                     f"{cfg['readout']['standardized_space_description']}"):
        say(line)
    say()
    for line in wrap("PAIRING: h^do(C) and h^ORIGINAL are the same subject, the same stream, "
                     "the same frozen Step 3 timestamps and the same frozen Step 5 model. "
                     "Cohort means of unrelated subjects are never differenced."):
        say(line)
    say()

    say("D. PRIMARY RESULTS  (DEV out-of-fold, cross-fitted; subject-clustered "
        f"{int(100 * cfg['uncertainty']['bootstrap']['ci_level'])}% bootstrap CI, "
        f"{cfg['uncertainty']['bootstrap']['n_resamples']} resamples)")
    say()
    prim = summary[summary["layer"] == primary]
    for s in streams:
        say(f"  {s}")
        for row in prim[prim["stream"] == s].to_dict("records"):
            say(f"    {row['condition']:<16} n = {row['n_subjects']}")
            say(f"      signed cosine     mean {row['mean_signed_cosine_standardized']:+.4f} "
                f"[{row['ci95_low_signed_cosine_standardized']:+.4f}, "
                f"{row['ci95_high_signed_cosine_standardized']:+.4f}]"
                f"   median {row['median_signed_cosine_standardized']:+.4f}   "
                f"SD {row['sd_signed_cosine_standardized']:.4f}")
            say(f"      signed projection mean {row['mean_signed_projection_standardized']:+.4f} "
                f"[{row['ci95_low_signed_projection_standardized']:+.4f}, "
                f"{row['ci95_high_signed_projection_standardized']:+.4f}]"
                f"   median {row['median_signed_projection_standardized']:+.4f}")
            say(f"      AD logit change   mean {row['mean_delta_z']:+.4f} "
                f"[{row['ci95_low_delta_z']:+.4f}, {row['ci95_high_delta_z']:+.4f}]")
            say(f"      P(AD) change      mean {row['mean_delta_p_ad']:+.4f} "
                f"[{row['ci95_low_delta_p_ad']:+.4f}, {row['ci95_high_delta_p_ad']:+.4f}]"
                f"   flip rate {row['flip_rate']:.3f}")
            say(f"      towards AD        {row['n_toward_ad']}/"
                f"{row['n_sign_split_denominator']} "
                f"({100 * row['prop_toward_ad']:.1f}%)   away "
                f"{row['n_away_from_ad']}/{row['n_sign_split_denominator']}")
            say(f"      fold-to-fold      mean of fold means "
                f"{row['fold_mean_of_mean_signed_projection_standardized']:+.4f} +- "
                f"{row['fold_sd_of_mean_signed_projection_standardized']:.4f} over "
                f"{row['n_outer_folds']} folds")
            say(f"      raw-space (diagnostic, backward-compatibility only)   "
                f"cosine {row['mean_signed_cosine']:+.4f}, "
                f"projection {row['mean_signed_projection']:+.4f} "
                f"")
        say()
    say("  AGREEMENT ACROSS STREAMS")
    for cond in conditions:
        vals = {s: float(prim[(prim['stream'] == s) & (prim['condition'] == cond)]
                         ['mean_signed_projection_standardized'].iloc[0])
                for s in streams
                if len(prim[(prim['stream'] == s) & (prim['condition'] == cond)])}
        agree = len({v > 0 for v in vals.values()}) == 1 if vals else False
        say(f"    {cond:<16} " + "  ".join(f"{s} {v:+.4f}" for s, v in vals.items())
            + f"   sign agrees: {'YES' if agree else 'NO'}")
    say()
    for line in wrap("Neither stream was selected after seeing the results; both are reported "
                     "for every condition, as section 10 of mcp/step8.md requires."):
        say(line)
    say()

    say("E. NULL / CONTROL RESULTS")
    say()
    for null_type in ["sign_flip", "sign_flip_max_statistic", "pairing_permutation",
                      "random_direction"]:
        t = tests[(tests["null_type"] == null_type) & (tests["layer"] == primary)]
        if not len(t):
            continue
        say(f"  {null_type}")
        for row in t.to_dict("records"):
            p = row["p_max_statistic"] if null_type.endswith("max_statistic") \
                else row["p_empirical"]
            say(f"    {row['stream']:<5} {row['condition']:<16} {row['statistic']:<32} "
                f"obs {row['observed']:+.4f}   null "
                f"[{row['null_q025']:+.4f}, {row['null_q975']:+.4f}]   "
                f"p = {p:.4g}  (B = {int(row['n_draws'])}, floor "
                f"{row['p_floor']:.4g})")
        say()
    for line in wrap("The pairing permutation leaves the MEAN displacement exactly invariant "
                     "-- sum_i (h1[pi(i)] - h0[i]) = sum_i h1[i] - sum_i h0[i] -- so it "
                     "cannot test the mean projection or the mean logit change, and Step 8 "
                     "uses that invariance as an implementation check instead. What it tests "
                     "is whether the alignment is a consistent per-subject property or the "
                     "shadow of a cohort-level shift."):
        say(line)
    say()
    if len(dirgen):
        say("  direction generalisation (d_train estimated on OUTER_TRAIN only)")
        g = dirgen[dirgen["layer"] == primary].groupby(["stream", "condition"])
        for (s, c), gg in g:
            say(f"    {s:<5} {c:<16} cos(d_train, d_test) "
                f"{gg['direction_generalization_cosine_stdspace'].mean():+.4f} "
                f"+- {gg['direction_generalization_cosine_stdspace'].std(ddof=1):.4f}   "
                f"cos(d_train, w_AD) {gg['train_direction_ad_cosine_stdspace'].mean():+.4f}   "
                f"predicted dz {gg['predicted_delta_z'].mean():+.4f}   "
                f"observed test dz {gg['observed_test_delta_z'].mean():+.4f}   "
                f"[raw-space cos {gg['direction_generalization_cosine'].mean():+.4f}]")
        say()
    if len(pairs):
        say("  severity/concept direction agreement (outer-train directions)")
        for (s, a, b), gg in pairs[pairs["layer"] == primary].groupby(
                ["stream", "condition_a", "condition_b"]):
            say(f"    {s:<5} cos({a}, {b}) = {gg['cosine'].mean():+.4f} "
                f"+- {gg['cosine'].std(ddof=1):.4f} over {len(gg)} folds")
        say()

    say("F. CONSISTENCY CHECK")
    say()
    for row in ident.to_dict("records"):
        say(f"  {row['stream']:<5} L{int(row['layer']):02d} {row['condition']:<16} "
            f"max |w_eff.d - (z1 - z0)| = {row['max_abs_error']:.3e}   "
            f"violations {int(row['n_violations'])}/{int(row['n'])}")
    say()
    for line in wrap(rep["verbatim_caveats"]["identity"]):
        say(line)
    say()
    if "status" in crosscheck.columns and (crosscheck["status"] == "skipped").any():
        say("  EXPERIMENT 2 CROSS-CHECK: SKIPPED")
        for line in wrap(str(crosscheck["reason"].iloc[0]), indent="    "):
            say(line)
        for line in wrap("This is the only check that could catch a coordinate-system or "
                         "orientation error the internal identity check cannot, because the "
                         "internal check compares Step 8 against itself. Re-run "
                         "07_final_report.sh after Step 7 to obtain it.", indent="    "):
            say(line)
    elif len(crosscheck):
        say("  EXPERIMENT 2 CROSS-CHECK (delta_z against Step 7's independent computation)")
        for row in crosscheck.to_dict("records"):
            say(f"    {row['stream']:<5} L{int(row['layer']):02d} {row['condition']:<16} "
                f"n = {int(row['n_matched'])}   max |diff| = {row['max_abs_error']:.3e}   "
                f"agrees: {row['agrees']}"
                + ("   SIGN CONVENTION MISMATCH" if row.get("sign_convention_mismatch")
                   else ""))
    say()

    say("G. INTERPRETATION")
    say()
    for line in rep["interpretation_ladder"]:
        for w in wrap(line):
            say(w)
    say()
    for line in wrap(rep["verbatim_caveats"]["not_a_new_intervention"]):
        say(line)
    say()
    for line in wrap("Experiment 3A supports claim 3 and nothing beyond it. It does not show "
                     "that the nuisance CAUSES the AD prediction to be wrong, it does not "
                     "quantify how much of the classifier's accuracy is nuisance-driven, and "
                     "it says nothing about the held-out test cohort."):
        say(line)
    say()

    say("H. LEAKAGE AUDIT")
    say()
    say(f"  {'learned object':<46} {'estimated in':<26} refit in Step 8")
    for row in audit.to_dict("records"):
        say(f"  {row['object']:<46} {row['estimated_in']:<26} {row['refit_in_step8']}")
    say()
    say("  uses FINAL_TEST: " + "; ".join(
        f"{r['object']} -> {r['uses_final_test']}" for r in audit.to_dict("records")
        if str(r['uses_final_test']).strip().lower() != "no") or "  uses FINAL_TEST: none")
    say()
    for line in wrap("The FINAL_TEST cohort files (results/step1/cohort.csv, "
                     "results/step1/cohort_final_test.csv) are never opened by Step 8; the "
                     "validation gate greps every Step 8 source for them. The only "
                     "FINAL_TEST information Step 8 touches is the participant ID LIST from "
                     "the Step 4 manifest, used solely to prove those ids appear in no "
                     "artefact."):
        say(line)
    say()
    for line in wrap("Outer-test subjects were used for EVALUATION ONLY: they are scored by "
                     "the model of the fold in which they were held out, they enter no "
                     "scaler, no classifier, no hyperparameter search and no direction "
                     "estimate. Full table: " + out["leakage_audit_csv"]):
        say(line)
    say()

    say("I. FILES PRODUCED")
    say()
    say(f"  subject-level          {out['subject_csv']}")
    say(f"  fold-level summary     {out['fold_summary_csv']}")
    say(f"  cross-fitted summary   {out['summary_csv']}")
    say(f"  by diagnosis           {out['by_diagnosis_csv']} (DESCRIPTIVE only)")
    say(f"  statistical tests      {out['statistical_tests_csv']}")
    say(f"  null draws             {out['null_distributions_csv']}")
    say(f"  direction control      {out['direction_generalization_csv']}")
    say(f"                         {out['direction_pairs_csv']}")
    say(f"  identity check         {out['identity_check_csv']}")
    say(f"  Exp 2 cross-check      {out['crosscheck_csv']}")
    say(f"  leakage audit          {out['leakage_audit_csv']}")
    say(f"  displacement vectors   {out['displacement_dir']}/")
    say(f"  index / readouts       {out['geometry_index_csv']}")
    say(f"                         {out['readout_index_csv']}")
    say(f"  provenance             {out['run_metadata_json']}")
    say(f"  validation gate        {out['validation_report_txt']}")
    say(f"  configuration          config/step8_exp3a.yaml")
    say(f"  logs                   logs/step8_*.log, logs/step8_*_%j.out/.err")
    say(f"  figures                {out['reports_dir']}/ "
        f"(.pdf + .png + _source_data.csv each)")
    for name, item in cfg["figures"]["items"].items():
        say(f"                           {item['basename']}")
    say(f"  this report            {out['final_report_txt']}")
    say(f"  paper table            {out['final_report_tex']}")
    say()

    say("J. PROBLEMS, DEVIATIONS AND ASSUMPTIONS")
    say()
    n_missing_streams = [s for s in streams
                         if subj[subj["stream"] == s]["participant_id"].nunique() != len(dev)]
    items = []
    items.append(f"Layer policy: {primary:02d} ONLY. mcp/step8.md permits a layerwise "
                 f"analysis as supplementary; it is not run here because Experiment 3 is "
                 f"expensive. This is an edit to config/exp2_3_control.yaml's exp3a_layers "
                 f"(e.g. [0..24]), never a code change, and any such sweep is written with "
                 f"analysis_role = {cfg['layers']['role_other']}.")
    items.append("Primary coordinate system: the displacement is carried into the "
                 "standardised space (d / scaler.scale_) and compared against coef_, the "
                 "space the frozen StandardScaler -> LogisticRegression pipeline actually "
                 "decides in. The raw pooled-feature-space form "
                 "(w_eff = coef_ / scale_ against the untransformed displacement) is "
                 "reported beside it in every table as a backward-compatibility diagnostic "
                 "only. Both are matched comparisons and give the identical logit change; "
                 "they differ in the cosine, because an angle depends on the metric.")
    items.append(f"{int(subj['near_zero_displacement'].sum())} of {len(subj)} rows fell below "
                 f"the near-zero displacement tolerance; their cosine is NaN and is dropped "
                 f"from means (never replaced by 0), while their projection and logit change "
                 f"are still reported.")
    if n_missing_streams:
        items.append(f"Incomplete stream coverage: {n_missing_streams}.")
    if "status" in crosscheck.columns and (crosscheck["status"] == "skipped").any():
        items.append(f"The Experiment 2 cross-check was skipped: "
                     f"{crosscheck['reason'].iloc[0]}")
    items.append("The AD/CN subgroup table is DESCRIPTIVE. Step 8 states no hypothesis about "
                 "a group difference in alignment and performs no test of one.")
    items.append(f"The near-zero tolerance's relative criterion uses each unit's own median "
                 f"||d||, which is computed from held-out subjects' displacements. It is a QC "
                 f"flag, uses no label, enters no fit, and is recorded as such in the leakage "
                 f"audit.")
    items.append(f"The five outer folds are resampling partitions of one cross-fitted "
                 f"estimate, not five independent replicates. Fold-to-fold spread is reported "
                 f"beside the cross-fitted CI, never instead of it.")
    for i, it in enumerate(items, 1):
        for j, line in enumerate(wrap(it, indent="     ")):
            say((f"  {i}." + line[4:]) if j == 0 else line)
        say()

    say("=" * 78)
    say(f"Development-set Experiment 3A complete. The {part['forbidden_expected_n']}-subject "
        f"final test cohort remains locked and was not evaluated.")
    say("=" * 78)

    report_path = resolve(out["final_report_txt"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(L) + "\n")
    print("\n".join(L))

    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{Experiment 3A: alignment between the nuisance-induced "
           r"representational displacement $d_C$ and the frozen AD readout direction "
           r"$w_{\mathrm{AD}}$ at HuBERT-large layer " + f"{primary}" + r", DEV-166 "
           r"out-of-fold, in the STANDARDISED feature space the frozen "
           r"StandardScaler $\to$ LogisticRegression pipeline actually decides in. Signed "
           r"cosine and signed projection with subject-clustered 95\% bootstrap CIs; "
           r"$\Delta z$ is the AD-logit change. FULL and PAT are separate analyses. Positive "
           r"values mean the degradation moves the representation towards AD-positive "
           r"evidence.}",
           r"\label{tab:exp3a_alignment}",
           r"\begin{tabular}{llrrrr}", r"\toprule",
           r"Stream & Condition & $\cos\theta$ & 95\% CI & $p_i$ & $\Delta z$ \\", r"\midrule"]
    for s in streams:
        for row in prim[prim["stream"] == s].to_dict("records"):
            tex.append(
                f"{s} & {row['condition'].replace('_', ' ')} & "
                f"{row['mean_signed_cosine_standardized']:+.3f} & "
                f"[{row['ci95_low_signed_cosine_standardized']:+.3f}, "
                f"{row['ci95_high_signed_cosine_standardized']:+.3f}] & "
                f"{row['mean_signed_projection_standardized']:+.3f} & "
                f"{row['mean_delta_z']:+.3f} \\\\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex += [r"\end{tabular}", r"\end{table}"]
    tex_path = resolve(out["final_report_tex"])
    tex_path.write_text("\n".join(tex) + "\n")

    print()
    print(f"report = {out['final_report_txt']}")
    print(f"table  = {out['final_report_tex']}")


if __name__ == "__main__":
    main()
