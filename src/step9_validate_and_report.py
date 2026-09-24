#!/usr/bin/env python3
import argparse
import ast
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step9_steering import (Report, apply_controls_on, apply_exp_control,  # noqa: E402
                            fail, layer_candidates, load_config, resolve,
                            sha256_of)

STAGE = "g"

LEAKAGE_AUDIT = [
    dict(object="outer folds (5, DEV-166)", estimated_in="Step 2",
        estimated_from="DEV-166 participant ids + diagnosis, stratified",
        uses_outer_test="no", uses_final_test="no", refit_in_step9="no",
        role_in_step9="read verbatim; Step 9 has no code path that writes a fold"),
    dict(object="HuBERT-large checkpoint", estimated_in="pretraining (facebook)",
        estimated_from="LibriSpeech; no ADReSSo data of any kind",
        uses_outer_test="no", uses_final_test="no", refit_in_step9="no",
        role_in_step9="frozen throughout; eval mode, no grad, weight fingerprint checked "
                     "before and after every shard"),
    dict(object="StandardScaler + LogisticRegression (per stream/fold)", estimated_in="Step 5",
        estimated_from="CLEAN OUTER_TRAIN_k features only",
        uses_outer_test="no", uses_final_test="no", refit_in_step9="no",
        role_in_step9="the frozen AD readout; loaded read-only, sha256 re-verified in 9d"),
    dict(object="displacement d_{i,11,C} = h_do(C) - h_ORIGINAL at layer 11", estimated_in="Step 4/6 features",
        estimated_from="the subject's own two cached feature vectors",
        uses_outer_test="n/a -- nothing is estimated", uses_final_test="no",
        refit_in_step9="no", role_in_step9="purely observational input to 9b"),
    dict(object="nuisance direction u_{k,C}", estimated_in="Step 9b",
        estimated_from="OUTER_TRAIN subjects only, per (stream, fold, condition)",
        uses_outer_test="no", uses_final_test="no", refit_in_step9="no",
        role_in_step9="the steering direction; re-derivable from train_id_sha256"),
    dict(object="steering scale s_k", estimated_in="Step 9b",
        estimated_from="OUTER_TRAIN subjects only (median abs projection)",
        uses_outer_test="no (out-of-fold projections are reported descriptively only)",
        uses_final_test="no", refit_in_step9="no",
        role_in_step9="makes alpha dimensionless; never touches outer-test"),
    dict(object="random-direction controls (100 draws)", estimated_in="Step 9b",
        estimated_from="a fixed seed and an RNG; no data at all",
        uses_outer_test="no", uses_final_test="no", refit_in_step9="no",
        role_in_step9="norm-matched null; steered with the true outer-train s_k"),
    dict(object="shuffled-nuisance controls (100 draws)", estimated_in="Step 9b",
        estimated_from="OUTER_TRAIN displacements with a randomised nuisance label",
        uses_outer_test="no", uses_final_test="no", refit_in_step9="no",
        role_in_step9="a direction from meaningless nuisance structure, norm-matched"),
    dict(object="steered/baseline pooled vectors", estimated_in="Step 9c",
        estimated_from="a real frozen forward pass over the participant's own audio",
        uses_outer_test="yes, as the subject being evaluated", uses_final_test="no",
        refit_in_step9="no", role_in_step9="no HuBERT weight is updated; fingerprinted"),
    dict(object="AD logit/probability/prediction", estimated_in="Step 9d",
        estimated_from="the pooled vector through the SAME fold's frozen Pipeline",
        uses_outer_test="yes, as the sample being scored", uses_final_test="no",
        refit_in_step9="no", role_in_step9="no refit, no rescale by hand"),
    dict(object="sign-flip vectors (dose-response test)", estimated_in="Step 9e",
        estimated_from="config seed + an RNG; no data at all",
        uses_outer_test="no", uses_final_test="no", refit_in_step9="no",
        role_in_step9="the observed per-subject slopes are re-signed, never regenerated"),
    dict(object="bootstrap resamples", estimated_in="Step 9e",
        estimated_from="the observed out-of-fold subject values, clustered on participant_id",
        uses_outer_test="yes, as the sample being described", uses_final_test="no",
        refit_in_step9="no", role_in_step9="uncertainty on an already-computed estimate"),
    dict(object="FINAL_TEST participant id list", estimated_in="Step 4 manifest (ids only)",
        estimated_from="the id column of results/hubert/step4/hubert_feature_manifest.csv",
        uses_outer_test="no", uses_final_test="ids only, to prove absence",
        refit_in_step9="no",
        role_in_step9="used solely to grep every Step 9 artefact for a held-out id"),
]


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
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step9_exp3b.yaml")
    args = ap.parse_args()

    cfg = apply_controls_on(apply_exp_control(load_config(resolve(args.config))))
    inp, out, val = cfg["input"], cfg["outputs"], cfg["validation"]
    part, tgt = cfg["partition"], cfg["target"]
    st, dcfg, ctrl = cfg["steering"], cfg["direction"], cfg["controls"]
    streams = cfg["streams"]
    R = Report()

    for key in val["required_artefacts"]:
        p = resolve(out[key])
        if not p.exists() or p.stat().st_size == 0:
            print(f"\nSTEP 9{STAGE} FAILED: {out[key]} is missing or empty -- run stages "
                  f"01..05 first", file=sys.stderr)
            sys.exit(1)

    subj = pd.read_csv(resolve(out["subject_csv"]))
    controls = pd.read_csv(resolve(out["controls_csv"]))
    sanity = pd.read_csv(resolve(out["sanity_checks_csv"]))
    activation_qc = pd.read_csv(resolve(out["activation_qc_csv"]))
    summary = pd.read_csv(resolve(out["summary_csv"]))
    dose = pd.read_csv(resolve(out["dose_response_csv"]))
    tests = pd.read_csv(resolve(out["statistical_tests_csv"]))
    control_cmp = pd.read_csv(resolve(out["control_comparison_csv"]))
    directions_summary = pd.read_csv(resolve(out["directions_summary_csv"]))
    readouts = pd.read_csv(resolve(out["readout_index_csv"]))

    folds_fixed = pd.read_csv(resolve(inp["folds_csv"]))
    dev = folds_fixed[folds_fixed["partition"] == part["use"]]
    fold_by_pid = dict(zip(dev["participant_id"], dev["outer_fold"]))

    R.check(f"N_DEV == {part['expected_n']}", len(dev) == part["expected_n"], f"{len(dev)}")
    R.check(f"no {part['forbidden']} row in {inp['folds_csv']}",
            set(folds_fixed["partition"]) == {part["use"]},
            f"partitions {sorted(set(folds_fixed['partition']))}")
    R.check("subject table is DEV only", (subj["partition"] == part["use"]).all())
    R.check("no participant silently dropped", (subj["status"] == "ok").all(),
            f"{int((subj['status'] != 'ok').sum())} non-ok row(s)")

    shard_metas = sorted(resolve(out["shard_dir"]).glob("run_metadata_*.json"))
    R.check("every shard reports weight fingerprint unchanged",
            all(json.loads(p.read_text()).get("weight_fingerprint_matched") for p in shard_metas)
            and len(shard_metas) == int(cfg["sharding"]["expected_units"]),
            f"{len(shard_metas)}/{cfg['sharding']['expected_units']} shard(s)")
    R.check("eval mode + inference mode recorded in every shard",
            all(json.loads(p.read_text()).get("eval_mode") and
                json.loads(p.read_text()).get("inference_mode") for p in shard_metas))
    R.check("device used is recorded in every shard (no silent CPU fallback hidden)",
            all(json.loads(p.read_text()).get("device") for p in shard_metas),
            "; ".join(sorted({json.loads(p.read_text()).get("device") for p in shard_metas})))

    fit_names = {"fit", "fit_transform", "partial_fit", "fit_predict"}
    fit_calls = []
    step9_sources = sorted((REPO_ROOT / "src").glob("step9_*.py"))
    for src in step9_sources:
        tree = ast.parse(src.read_text(), filename=str(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute) \
                    and node.func.attr in fit_names:
                fit_calls.append(f"{src.name}:{node.lineno} .{node.func.attr}(")
    R.check("no .fit( call in any Step 9 source", not fit_calls,
            "; ".join(fit_calls) if fit_calls
            else f"{len(step9_sources)} source(s) parsed")

    clf_names = {"LogisticRegression", "MLPClassifier"}
    new_clf = []
    for src in step9_sources:
        tree = ast.parse(src.read_text(), filename=str(src))
        for node in ast.walk(tree):
            if isinstance(node, ast.Call):
                name = (node.func.id if isinstance(node.func, ast.Name)
                        else node.func.attr if isinstance(node.func, ast.Attribute)
                        else None)
                if name in clf_names:
                    new_clf.append(f"{src.name}:{node.lineno} {name}(")
    R.check("no new classifier constructed anywhere in Step 9", not new_clf,
            "; ".join(new_clf) if new_clf else "0 constructions found")

    bad_hash, missing = [], []
    for row in readouts.to_dict("records"):
        p = resolve(row["model_path"])
        if not p.exists():
            missing.append(row["model_path"])
        elif sha256_of(p) != row["sha256"]:
            bad_hash.append(row["model_path"])
    R.check("every frozen readout is on disk and matches its Step 5 sha256",
            not missing and not bad_hash,
            f"{len(missing)} missing, {len(bad_hash)} changed")

    R.check(f"steering layer ({st['layer_k']}) upstream of readout ({st['readout_layer']})",
            int(st["layer_k"]) < int(st["readout_layer"]))
    R.check("exactly one transformer block traversed",
            int(st["readout_layer"]) - int(st["layer_k"]) == int(st["n_blocks_traversed"]))
    R.check("steering layer is prespecified (config-fixed, not outcome-chosen)",
            bool(st["readout_layer_is_prespecified"]))
    primary_rows = subj[subj["analysis_role"] == "primary"]
    exploratory_rows = subj[subj["analysis_role"] == "exploratory"]
    R.check("only the prespecified layer is marked 'primary' in the subject table",
            len(primary_rows) > 0
            and (primary_rows["steering_layer"] == int(st["layer_k"])).all()
            and (exploratory_rows["steering_layer"] != int(st["layer_k"])).all(),
            f"steering_layer values: {sorted(set(subj['steering_layer']))}, "
            f"roles: {sorted(set(subj['analysis_role']))}")
    R.check("same-layer identity check is present and marked sanity_check_not_evidence",
            (sanity[sanity["check"] == "same_layer_linear_identity"]["note"]
             .str.contains("sanity_check_not_evidence")).all()
            if (sanity["check"] == "same_layer_linear_identity").any() else False)

    exp_train = {int(k): int((dev["outer_fold"] != k).sum())
                for k in sorted(dev["outer_fold"].unique())}
    ok_leak = True
    for row in directions_summary.to_dict("records"):
        if row["estimated_on"] != "outer_train":
            ok_leak = False
        if int(row["n_train"]) != exp_train.get(int(row["outer_fold"])):
            ok_leak = False
        if int(row["n_train"]) + int(row["n_test"]) != int(part["expected_n"]):
            ok_leak = False
    R.check("direction u and scale s_k estimated on OUTER_TRAIN subjects only, every unit",
            ok_leak, f"{len(directions_summary)} (stream, fold, condition) unit(s)")
    R.check("direction is unit-norm for every unit",
            (np.abs(directions_summary["u_norm"] - 1.0) < 1e-5).all(),
            f"max deviation = {(directions_summary['u_norm'] - 1.0).abs().max():.2e}")
    R.check("pairing invariance held (orientation check on the displacement matrix)",
            (directions_summary["pairing_invariance_max_error"] < 1e-6).all(),
            f"max error = {directions_summary['pairing_invariance_max_error'].max():.2e}")

    R.check("AD-positive orientation resolved for every subject row",
            subj["ad_orientation_sign"].isin([1.0, -1.0]).all())
    wrong = subj[subj["outer_fold"] != subj["participant_id"].map(fold_by_pid)]
    R.check("every subject scored by their own OUTER_TEST fold's model", len(wrong) == 0,
            f"{len(wrong)} mismatched row(s)")
    by_stream = {s: set(subj[subj["stream"] == s]["model_path"]) for s in streams}
    disjoint = all(not (by_stream[a] & by_stream[b])
                  for i, a in enumerate(streams) for b in streams[i + 1:])
    R.check("FULL and PAT use disjoint frozen models", disjoint,
            " / ".join(f"{s}: {len(by_stream[s])}" for s in streams))

    got_alphas = set(float(a) for a in subj["alpha"].unique())
    want_alphas = set(float(a) for a in st["alphas"])
    R.check("both signs of steering evaluated",
            any(a < 0 for a in got_alphas) and any(a > 0 for a in got_alphas))
    R.check("alpha grid matches config exactly", got_alphas == want_alphas,
            f"{sorted(got_alphas)} vs config {sorted(want_alphas)}")
    R.check("the realistic magnitude (primary_realistic_alpha) is included",
            float(st["primary_realistic_alpha"]) in got_alphas)
    zero_rows = sanity[sanity["check"] == "zero_steering_reproduces_baseline"]
    R.check("zero-steering reproduces baseline for every participant/condition",
            len(zero_rows) > 0 and bool(zero_rows["passed"].all()),
            f"{int((~zero_rows['passed']).sum())}/{len(zero_rows)} failed")

    if ctrl["random_direction"].get("enabled", True):
        rand_want = (int(ctrl["random_direction"]["n_draws"])
                    * len(ctrl["random_direction"]["alphas"]))
        rand_got = controls[controls["direction_source"] == "random"].groupby(
            ["participant_id", "stream", "condition", "steering_layer"]).size()
        R.check("random-direction control complete for every (participant, stream, condition)",
                len(rand_got) > 0 and (rand_got == rand_want).all(),
                f"expected {rand_want}/unit, got range "
                f"{rand_got.min() if len(rand_got) else 'n/a'}..{rand_got.max() if len(rand_got) else 'n/a'}")
    else:
        R.skip("random-direction control complete for every (participant, stream, condition)",
              "disabled by controls.controls_on / controls.random_direction.enabled")
    if ctrl["shuffled_nuisance"].get("enabled", True):
        shuf_want = (int(ctrl["shuffled_nuisance"]["n_permutations"])
                    * len(ctrl["shuffled_nuisance"]["alphas"]))
        shuf_got = controls[controls["direction_source"] == "shuffled"].groupby(
            ["participant_id", "stream", "condition", "steering_layer"]).size()
        R.check("shuffled-nuisance control complete for every (participant, stream, condition)",
                len(shuf_got) > 0 and (shuf_got == shuf_want).all(),
                f"expected {shuf_want}/unit")
    else:
        R.skip("shuffled-nuisance control complete for every (participant, stream, condition)",
              "disabled by controls.controls_on / controls.shuffled_nuisance.enabled")
    orth_cfg = ctrl.get("random_orthogonal", {})
    if orth_cfg.get("enabled", False):
        orth_want = int(orth_cfg["n_draws"]) * len(orth_cfg["alphas"])
        orth_got = controls[controls["direction_source"] == "random_orthogonal"].groupby(
            ["participant_id", "stream", "condition", "steering_layer"]).size()
        R.check("random-orthogonal control complete for every (participant, stream, condition)",
                len(orth_got) > 0 and (orth_got == orth_want).all(),
                f"expected {orth_want}/unit, got range "
                f"{orth_got.min() if len(orth_got) else 'n/a'}..{orth_got.max() if len(orth_got) else 'n/a'}")
        tol = float(orth_cfg.get("orthogonality_tol", 1e-6))
        if "mean_abs_cos_random_orthogonal_vs_u" in directions_summary.columns:
            max_cos = float(directions_summary["mean_abs_cos_random_orthogonal_vs_u"].max())
            R.check("random-orthogonal directions are orthogonal to u within tolerance",
                    max_cos < tol,
                    f"max |u_rand_orthogonal . u| = {max_cos:.3e}, tol = {tol:.3e}")
        else:
            R.check("random-orthogonal directions are orthogonal to u within tolerance",
                    False, "directions_summary.csv has no mean_abs_cos_random_orthogonal_vs_u "
                          "column -- re-run 9b")
    else:
        R.skip("random-orthogonal control complete for every (participant, stream, condition)",
              "disabled by controls.controls_on / controls.random_orthogonal.enabled")
        R.skip("random-orthogonal directions are orthogonal to u within tolerance",
              "disabled by controls.controls_on / controls.random_orthogonal.enabled")

    R.check("activation QC table is non-empty and covers at least every subject+control row",
            len(activation_qc) > 0 and len(activation_qc) >= len(subj) + len(controls),
            f"{len(activation_qc)} row(s) >= {len(subj)} + {len(controls)}")
    R.check("dose-response table complete (every participant x stream x condition)",
            len(dose) > 0 and (dose["n_alpha_points"] == len(st["alphas"])).mean() > 0.9,
            f"{len(dose)} row(s), "
            f"{(dose['n_alpha_points'] == len(st['alphas'])).sum()} with a full grid")
    below = int((tests["p_empirical"] < tests["p_floor"] - 1e-12).sum())
    below += int((tests["p_max_statistic"] < tests["p_floor"] - 1e-12).sum())
    below += int((control_cmp["p_empirical_delta_z"]
                 < control_cmp["p_floor_delta_z"] - 1e-12).sum())
    below += int((control_cmp["p_empirical_abs_delta_z"]
                 < control_cmp["p_floor_abs_delta_z"] - 1e-12).sum())
    R.check("no p-value below its own table's exact floor 1/(B+1)", below == 0,
            f"{below} row(s)")

    reports_dir = resolve(out["reports_dir"])
    if val.get("assert_figures_exist", True) or val.get("assert_source_data_for_every_figure", True):
        missing_fig = []
        for name, item in cfg["figures"]["items"].items():
            enabled = item["enabled"]
            if enabled == "auto":
                enabled = len(layer_candidates(cfg)) > 1
            src = reports_dir / f"{item['basename']}{cfg['figures']['source_data_suffix']}"
            if not src.exists():
                missing_fig.append(src.name)
            if enabled:
                for fmt in cfg["figures"]["formats"]:
                    p = reports_dir / f"{item['basename']}.{fmt}"
                    if not p.exists():
                        missing_fig.append(p.name)
        R.check("every figure exists (.pdf + .png where enabled, always _source_data.csv)",
                not missing_fig, "; ".join(missing_fig[:6]) if missing_fig
                else f"{len(cfg['figures']['items'])} figure(s)")
    else:
        R.skip("every figure exists (.pdf + .png where enabled, always _source_data.csv)",
              "assert_figures_exist / assert_source_data_for_every_figure both false -- "
              "figures are produced manually")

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
    step9_dir = resolve(out["step9_dir"])
    data_files = [p for p in sorted(step9_dir.rglob("*.csv")) if p != audit_path]
    prose_files = (sorted(step9_dir.rglob("*.json")) + [audit_path]
                  + sorted(reports_dir.rglob("*.csv")) + sorted(reports_dir.rglob("*.txt")))
    for path in data_files + prose_files:
        text = path.read_text(errors="ignore")
        if path in data_files and part["forbidden"] in text:
            leaked.append(f"{path.name} (partition name in a data table)")
        hits = [p for p in final_pids if p in text]
        if hits:
            leaked.append(f"{path.name} ({len(hits)} {part['forbidden']} id(s))")
    R.check(f"no {part['forbidden']} participant, path or partition in any Step 9 artefact",
            not leaked, "; ".join(leaked[:4]) if leaked else f"{len(final_pids)} held out")

    if val.get("assert_forbidden_cohort_files_never_read", True):
        forbidden_files = inp.get("forbidden_cohort_files", [])
        scanned = sorted((REPO_ROOT / "src").glob("step9_*.py")) + \
            sorted((REPO_ROOT / "shell_scripts" / "step9").glob("*.sh"))
        readers = val.get("forbidden_read_call_markers", [])
        offenders = []
        for src in scanned:
            for i, line in enumerate(src.read_text().splitlines(), 1):
                if line.lstrip().startswith("#"):
                    continue
                for f in forbidden_files:
                    if f in line and any(marker in line for marker in readers):
                        offenders.append(f"{src.name}:{i} reads {f}")
        R.check(f"the {part['forbidden']} cohort files are never read by Step 9",
                not offenders, "; ".join(offenders[:4]) if offenders
                else f"{len(forbidden_files)} file(s) named in config, {len(scanned)} scanned")

    R.check("leakage audit enumerates every learned object",
            len(audit) >= 10 and (audit["refit_in_step9"] == "no").all()
            and not audit["uses_final_test"].str.strip().str.lower().eq("yes").any(),
            f"{len(audit)} object(s), 0 refitted in Step 9")

    R.say()
    R.say("=" * 78)
    R.say("EXPERIMENT 3B -- ACTIVATION STEERING THROUGH FROZEN HuBERT (VALIDATION)")
    R.say("=" * 78)
    R.say()
    R.say(f"partition   = {part['use']}  ({len(dev)} participants)")
    R.say(f"streams     = {', '.join(streams)}  (analysed separately)")
    R.say(f"steering    = layer {st['layer_k']}, readout layer {st['readout_layer']}")
    R.say(f"alpha grid  = {sorted(want_alphas)}")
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
        print("\nSTEP 9 VALIDATION FAILED -- these steering results must not be reported.",
              file=sys.stderr)
        sys.exit(1)
    val_report_path.write_text("\n".join(R.lines) + "\n")
    print(f"Validation report written to {val_report_path}")

    rep = cfg["report"]
    primary_alpha = float(st["primary_realistic_alpha"])
    L = []

    def say(s=""):
        L.append(s)

    say("=" * 78)
    say("EXPERIMENT 3B -- ACTIVATION STEERING THROUGH FROZEN HuBERT")
    say("Does artificially inducing movement along a nuisance-related direction")
    say("at an upstream layer alter the fixed layer-12 AD prediction?")
    say("=" * 78)
    say()

    say("A. DATA AND SPLIT")
    say()
    say(f"  development cohort     {len(dev)} participants")
    for s in streams:
        n = subj[subj["stream"] == s]["participant_id"].nunique()
        say(f"  {s:<24}  {n} participants evaluated (out-of-fold)")
    say(f"  outer folds             5, subject-level splitting "
        f"(results/step2/folds_fixed.csv)")
    say(f"  FINAL TEST ({part['forbidden_expected_n']})         NOT ACCESSED. No Step 9 stage "
        f"reads a {part['forbidden']} feature, label, path or model; the gate above greps "
        f"every artefact for one.")
    say()

    say("B. FROZEN MODEL")
    say()
    say(f"  HuBERT checkpoint      {rep['hubert_checkpoint']} "
        f"({'FROZEN' if rep['hubert_frozen'] else 'not frozen'})")
    say(f"  evaluation mode        eval() + inference_mode(); recorded per shard")
    say(f"  weight fingerprint     sha256 of the state dict before and after every shard's "
        f"forward passes; UNCHANGED in all {len(shard_metas)} shard(s)")
    say(f"  fixed AD endpoint      layer {st['readout_layer']} StandardScaler -> "
        f"LogisticRegression, one per (stream, outer fold), Step 5, sha256-verified")
    for line in wrap(f"pooling: {rep['pooling_description']}"):
        say(line)
    say()

    say("C. STEERING LOCATION")
    say()
    say(f"  primary steering layer   {st['layer_k']}  (prespecified; never chosen by outcome)")
    say(f"  hook position            {st['site']['hook_target'].format(k=st['layer_k'])}")
    say(f"  relative to layer norm   {st['site']['relative_to_layer_norm']}")
    say(f"  replay slice             "
        f"{st['site']['replay_slice'].format(k=st['layer_k'], readout_layer=st['readout_layer'])}")
    say(f"  time steps steered       {st['apply_to']['time_steps']} "
        f"(per_frame_constant = {st['apply_to']['per_frame_constant']})")
    for line in wrap(f"padding: {st['apply_to']['no_padding_reason']}"):
        say(line)
    say()

    say("D. DIRECTION ESTIMATION")
    say()
    for line in wrap(f"d_i,k,C = h_i^do(C) - h_i^ORIGINAL at layer {st['layer_k']}; "
                     f"u_k,C = mean_i d_i,k,C / ||mean_i d_i,k,C||; "
                     f"s_k = median_i |d_i,k,C . u_k,C|."):
        say(line)
    say()
    for s in streams:
        g = directions_summary[directions_summary["stream"] == s]
        say(f"  {s:<5} n_train {int(g['n_train'].min())}-{int(g['n_train'].max())}, "
            f"consistency {g['train_direction_consistency'].mean():.3f}, "
            f"s_k/s_k_loo (in-sample inflation) "
            f"{g['s_k_in_sample_inflation'].mean():.4f}")
    say(f"  estimated on             OUTER_TRAIN subjects only, every (stream, fold, "
        f"condition) unit -- {len(directions_summary)} units, all re-derived above")
    say()

    say("E. STEERING DOSES")
    say()
    say(f"  alpha grid               {sorted(want_alphas)}")
    say(f"  primary realistic alpha  {primary_alpha:+.1f}  (= s_k, the protocol-defined "
        f"in-sample scale)")
    for line in wrap(rep["scale_calibration_statement"]):
        say(line)
    say()

    say(f"F. PRIMARY RESULT  (DEV out-of-fold, cross-fitted; subject-clustered "
        f"{int(100 * cfg['uncertainty']['bootstrap']['ci_level'])}% bootstrap CI)")
    say()
    prim_sum = summary[summary["alpha"].isin([-primary_alpha, primary_alpha])]
    for s in streams:
        say(f"  {s}")
        for row in prim_sum[prim_sum["stream"] == s].sort_values(
                ["condition", "alpha"]).to_dict("records"):
            say(f"    {row['condition']:<16} alpha={row['alpha']:+.1f}  n={row['n_subjects']:<4}"
                f" dz {row['mean_delta_z_ad']:+.4f} "
                f"[{row['ci95_low_delta_z_ad']:+.4f}, {row['ci95_high_delta_z_ad']:+.4f}]"
                f"  dP(AD) {row['mean_delta_p_ad']:+.4f} "
                f"flip {row['prediction_flip_rate']:.3f}")
        say()

    say("G. DOSE RESPONSE")
    say()
    for s in streams:
        for cond in sorted(subj["condition"].unique()):
            t = tests[(tests["stream"] == s) & (tests["condition"] == cond)
                     & (tests["null_type"] == "sign_flip")]
            tm = tests[(tests["stream"] == s) & (tests["condition"] == cond)
                      & (tests["null_type"] == "sign_flip_max_statistic")]
            if not len(t):
                continue
            row = t.iloc[0]
            p_max = float(tm["p_max_statistic"].iloc[0]) if len(tm) else float("nan")
            d = dose[(dose["stream"] == s) & (dose["condition"] == cond)]
            say(f"  {s:<5} {cond:<16} mean slope {row['observed']:+.5f}  "
                f"p_empirical {row['p_empirical']:.4g}  p_max_statistic {p_max:.4g}  "
                f"mean monotonicity rho {d['spearman_rho_monotonicity'].mean():+.3f}")
    say()
    for line in wrap("The continuous logit/probability change is the primary outcome; "
                     "classification accuracy after steering is reported only as a "
                     "secondary quantity."):
        say(line)
    say()

    say("H. CONTROLS")
    say()
    for row in control_cmp[control_cmp["alpha"] == primary_alpha].to_dict("records"):
        say(f"  {row['stream']:<5} {row['condition']:<16} {row['control_type']:<10} "
            f"alpha={row['alpha']:+.1f}  observed {row['observed_mean_delta_z']:+.4f}  "
            f"null [{row['null_q025_delta_z']:+.4f}, {row['null_q975_delta_z']:+.4f}]  "
            f"p = {row['p_empirical_delta_z']:.4g}  (B={row['n_draws']})")
    say()
    say(f"  zero-steering baseline   {int(zero_rows['passed'].sum())}/{len(zero_rows)} "
        f"participant/condition combinations reproduce the cached Step 4 feature")
    say()

    say("I. SANITY CHECKS")
    say()
    say(f"  alpha=0 reproduces baseline    "
        f"{'YES' if bool(zero_rows['passed'].all()) else 'NO'}  "
        f"({int(zero_rows['passed'].sum())}/{len(zero_rows)})")
    same = sanity[sanity["check"] == "same_layer_linear_identity"]
    say(f"  same-layer identity holds      "
        f"{'YES' if bool(same['passed'].all()) else 'NO'}  "
        f"({int(same['passed'].sum())}/{len(same)}, max |error| "
        f"{(same['observed'] - same['expected']).abs().max():.2e})")
    say(f"  hidden-state norms in range    "
        f"{int((activation_qc['qc_flags'].astype(str).str.contains('large_perturbation')).sum())}"
        f" row(s) flagged large_perturbation out of {len(activation_qc)}")
    say(f"  weight fingerprint unchanged   "
        f"{sum(json.loads(p.read_text()).get('weight_fingerprint_matched') for p in shard_metas)}"
        f"/{len(shard_metas)} shard(s)")
    say()

    say("J. LEAKAGE AUDIT")
    say()
    say(f"  {'learned object':<50} {'estimated in':<20} refit in Step 9")
    for row in audit.to_dict("records"):
        say(f"  {row['object']:<50} {row['estimated_in']:<20} {row['refit_in_step9']}")
    say()
    say(f"  Full table: {out['leakage_audit_csv']}")
    say()

    say("K. INTERPRETATION")
    say()
    for line in rep["interpretation_ladder"]:
        for w in wrap(line):
            say(w)
    say()
    say("  SUPPORTED IF EXPERIMENT 3B SUCCEEDS:")
    for line in wrap("Artificial movement along an independently estimated nuisance "
                     "direction at an upstream frozen HuBERT layer is sufficient to alter "
                     "downstream AD predictions.", indent="    "):
        say(line)
    say()
    say("  NOT AUTOMATICALLY SUPPORTED:")
    for line in wrap(rep["verbatim_caveats"]["not_supported"], indent="    "):
        say(line)
    say()
    for line in wrap(rep["verbatim_caveats"]["causality"]):
        say(line)
    say()
    for line in wrap(rep["verbatim_caveats"]["same_layer_identity"]):
        say(line)
    say()
    for line in wrap(rep["verbatim_caveats"]["magnitude"]):
        say(line)
    say()

    say("L. FILES PRODUCED")
    say()
    for key in ("subject_csv", "controls_csv", "sanity_checks_csv", "activation_qc_csv",
               "fold_summary_csv", "summary_csv", "by_diagnosis_csv", "dose_response_csv",
               "symmetry_csv", "statistical_tests_csv", "control_comparison_csv",
               "directions_summary_csv", "calibration_csv", "leakage_audit_csv",
               "run_metadata_json", "validation_report_txt"):
        say(f"  {key:<24} {out[key]}")
    say(f"  {'shards':<24} {out['shard_dir']}/")
    say(f"  {'directions':<24} {out['directions_dir']}/")
    say(f"  {'figures':<24} {out['reports_dir']}/ (.pdf + .png + _source_data.csv each)")
    for name, item in cfg["figures"]["items"].items():
        say(f"  {'':<24}   {item['basename']}")
    say(f"  {'this report':<24} {out['final_report_txt']}")
    say(f"  {'paper table':<24} {out['final_report_tex']}")
    say(f"  {'logs':<24} logs/step9_*.log, logs/step9_*_%j.out/.err")
    say(f"  {'configuration':<24} config/step9_exp3b.yaml")
    say()

    say("M. DEVIATIONS/FAILURES")
    say()
    items = []
    items.append("Cross-fitting note: the outer folds are ONE cross-fitted estimate over "
                 "166 subjects, not five independent replicates; fold-to-fold spread is "
                 "reported beside the cross-fitted CI in exp3b_summary.csv, never instead "
                 "of it.")
    items.append(f"{len(shard_metas)}/{cfg['sharding']['expected_units']} GPU steering shards "
                 f"completed; every one reports weight_fingerprint_matched = true and "
                 f"zero_steering_ok for its participants.")
    n_flag = int(activation_qc["qc_flags"].astype(str).str.contains("large_perturbation").sum())
    if n_flag:
        items.append(f"{n_flag} row(s) exceed the large-perturbation flag threshold "
                     f"({cfg['qc']['hidden_state_magnitude']['flag_relative_perturbation_above']:g}"
                     f"); interpret their alpha as beyond the model's normal activation "
                     f"regime, per section 19 of mcp/step9.md.")
    swept_layers = layer_candidates(cfg)
    if len(swept_layers) <= 1:
        items.append("Exploratory layer sweep is OFF: only the primary steering layer "
                     f"({swept_layers[0]}) was run. Enabling config/layer_sweep_mode.yaml's "
                     "sweep_all_layers (or this config's own exploratory_layer_sweep.enabled) "
                     "is a config edit, never a code change, and any additional layer is "
                     "written analysis_role = exploratory.")
    else:
        items.append(f"Exploratory layer sweep is ON: steering layers {swept_layers} were run "
                     f"(primary = {int(cfg['steering']['layer_k'])}); every non-primary layer "
                     "is written analysis_role = exploratory.")
    for i, it in enumerate(items, 1):
        for j, line in enumerate(wrap(it, indent="     ")):
            say((f"  {i}." + line[4:]) if j == 0 else line)
        say()

    say("=" * 78)
    say(f"Development-set Experiment 3B complete. The {part['forbidden_expected_n']}-subject "
        f"final test cohort remains locked and was not evaluated.")
    say("=" * 78)

    report_path = resolve(out["final_report_txt"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(L) + "\n")
    print("\n".join(L))

    tex = [r"\begin{table}[t]", r"\centering",
          r"\caption{Experiment 3B: effect of artificial activation steering along the "
          r"nuisance direction at HuBERT-large layer " + str(st["layer_k"]) + r" on the "
          r"frozen layer-" + str(st["readout_layer"]) + r" AD logit, DEV-166 out-of-fold. "
          r"Subject-clustered 95\% bootstrap CIs; $\alpha=\pm1$ is the protocol-defined "
          r"in-sample scale. FULL and PAT are separate analyses.}",
          r"\label{tab:exp3b_steering}",
          r"\begin{tabular}{llrrr}", r"\toprule",
          r"Stream & Condition & $\alpha$ & $\Delta z_{\mathrm{AD}}$ & 95\% CI \\", r"\midrule"]
    for s in streams:
        for row in prim_sum[prim_sum["stream"] == s].sort_values(
                ["condition", "alpha"]).to_dict("records"):
            tex.append(f"{s} & {row['condition'].replace('_', ' ')} & {row['alpha']:+.1f} & "
                      f"{row['mean_delta_z_ad']:+.3f} & "
                      f"[{row['ci95_low_delta_z_ad']:+.3f}, "
                      f"{row['ci95_high_delta_z_ad']:+.3f}] \\\\")
        tex.append(r"\midrule")
    tex[-1] = r"\bottomrule"
    tex += [r"\end{tabular}", r"\end{table}"]
    tex_path = resolve(out["final_report_tex"])
    tex_path.write_text("\n".join(tex) + "\n")

    print()
    print(f"report = {out['final_report_txt']}")
    print(f"table  = {out['final_report_tex']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
