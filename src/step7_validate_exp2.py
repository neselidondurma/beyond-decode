#!/usr/bin/env python3
import argparse
import hashlib
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


class Report:

    def __init__(self):
        self.lines = []
        self.checks = []

    def say(self, text=""):
        self.lines.append(text)
        print(text)

    def check(self, name, ok, detail=""):
        self.checks.append((name, bool(ok), detail))
        return bool(ok)

    def skip(self, name, detail=""):
        self.checks.append((name, None, detail))

    @property
    def passed(self):
        return all(ok for _, ok, _ in self.checks if ok is not None)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step7_exp2.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out, val = cfg["input"], cfg["outputs"], cfg["validation"]
    part, tgt, mdl = cfg["partition"], cfg["target"], cfg["models"]
    layers_cfg, stats_cfg = cfg["layers"], cfg["statistics"]
    perm_cfg, corr_cfg = stats_cfg["permutation"], stats_cfg["correction"]
    streams = cfg["streams"]
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    layers = exp_control.exp2_layers(exp_ctrl)
    primary_layer = exp_ctrl["layers"]["readout_layer"]
    conditions = exp_control.active_intervention_ids(exp_ctrl)
    tol = val["numeric_tolerance"]
    R = Report()

    required = ["subject_effects_csv", "summary_csv", "intervention_index_csv",
                "model_audit_csv", "timestamp_audit_csv", "run_metadata_json",
                "permutation_metadata_json", "max_null_csv"]
    for key in required:
        if not resolve(out[key]).exists():
            print(f"\nSTEP 7f FAILED: {out[key]} does not exist -- run "
                  f"shell_scripts/step7/01..05 first", file=sys.stderr)
            sys.exit(1)

    folds_fixed = pd.read_csv(resolve(inp["folds_csv"]))
    dev = folds_fixed[folds_fixed["partition"] == part["use"]]
    fold_by_pid = dict(zip(dev["participant_id"], dev["outer_fold"]))
    index = pd.read_csv(resolve(out["intervention_index_csv"]))
    model_audit = pd.read_csv(resolve(out["model_audit_csv"]))
    ts_audit = pd.read_csv(resolve(out["timestamp_audit_csv"]))
    eff = pd.read_csv(resolve(out["subject_effects_csv"]))
    summary = pd.read_csv(resolve(out["summary_csv"]))
    run_meta = json.loads(resolve(out["run_metadata_json"]).read_text())
    perm_meta = json.loads(resolve(out["permutation_metadata_json"]).read_text())

    R.check(f"N_DEV == {val['assert_n_dev']}", len(dev) == val["assert_n_dev"],
            f"{len(dev)}")
    R.check("every DEV participant has an outer fold",
            dev["outer_fold"].notna().all()
            and not dev["participant_id"].duplicated().any(),
            f"{dev['outer_fold'].nunique()} distinct folds")
    R.check("all outer folds evaluated",
            sorted(eff["fold"].unique()) == sorted(dev["outer_fold"].unique()),
            f"{sorted(eff['fold'].unique())}")
    R.check(f"every artefact is {part['use']} only",
            (eff["partition"] == part["use"]).all()
            and (index["partition"] == part["use"]).all(),
            f"{sorted(eff['partition'].unique())}")

    expected = len(dev) * len(streams) * len(layers) * len(conditions)
    R.check("expected row count", len(eff) == expected,
            f"{len(eff)} == {len(dev)} x {len(streams)} x {len(layers)} x "
            f"{len(conditions)} = {expected}")
    key = ["subject_id", "stream", "layer", "condition"]
    n_dup = int(eff.duplicated(key).sum())
    R.check("no duplicate subject-condition row", n_dup == 0, f"{n_dup} duplicate(s)")
    per_cfg = eff.groupby(["stream", "layer", "condition"])["subject_id"].nunique()
    R.check("no missing subject-condition row",
            len(per_cfg) == len(streams) * len(layers) * len(conditions)
            and (per_cfg == len(dev)).all(),
            f"{len(per_cfg)} configuration(s), "
            f"{int(per_cfg.min())}..{int(per_cfg.max())} subjects each")
    R.check("layers swept as configured",
            sorted(eff["layer"].unique()) == sorted(layers),
            f"{eff['layer'].nunique()} layers, primary {primary_layer}")
    roles = layers_cfg["analysis_role"]
    want_role = np.where(eff["layer"] == primary_layer, roles["primary"],
                         roles["exploratory"])
    R.check(f"layer {primary_layer} marked '{roles['primary']}', the rest "
            f"'{roles['exploratory']}'",
            (eff["analysis_role"].to_numpy() == want_role).all(),
            f"{int((eff['analysis_role'] == roles['primary']).sum())} primary row(s)")

    wrong = eff[eff["fold"] != eff["subject_id"].map(fold_by_pid)]
    R.check("every score is OUT OF FOLD", len(wrong) == 0,
            f"{len(wrong)} row(s) scored by a fold the subject was not held out of")
    fold_spread = eff.groupby("subject_id")["fold"].nunique()
    R.check("clean and degraded share one fold per subject",
            (fold_spread == 1).all(),
            f"{int((fold_spread > 1).sum())} subject(s) with more than one fold")

    sources = sorted((REPO_ROOT / "src").glob("step7_*.py"))
    banned_hits = []
    for path in sources:
        text = path.read_text()
        for token in val["forbidden_imports"] + val["forbidden_method_calls"]:
            if token in text:
                banned_hits.append(f"{path.name}: {token}")
    R.check("no fitting API in any Step 7 source", not banned_hits,
            "; ".join(banned_hits) if banned_hits
            else f"{len(sources)} file(s) checked for "
                 f"{len(val['forbidden_imports']) + len(val['forbidden_method_calls'])} "
                 f"token(s)")
    written_models = list(resolve(out["step7_dir"]).rglob("*.joblib"))
    R.check("Step 7 wrote no model of its own", not written_models,
            f"{len(written_models)} .joblib under {out['step7_dir']}")
    R.check("run metadata records models_refitted = false",
            run_meta.get("models_refitted") is False)
    bad_models = model_audit[model_audit["status"] != "ok"]
    R.check(f"all {mdl['expect_n_models']} frozen Step 5 probes verified",
            len(model_audit) == mdl["expect_n_models"] and len(bad_models) == 0,
            f"{len(model_audit) - len(bad_models)}/{len(model_audit)} ok "
            f"(sha256 + {tgt['score']['expect_estimator_class']} + "
            f"{tgt['positive_class']}-positive)")
    mi = pd.read_csv(resolve(inp["model_index_csv"]))
    mi = mi[mi["condition"] == mdl["condition"]]
    drift = []
    for r in model_audit.itertuples():
        p = resolve(r.model_path)
        if not p.exists():
            drift.append(f"{r.model_path} missing")
        elif hashlib.sha256(p.read_bytes()).hexdigest() != r.sha256:
            drift.append(f"{r.model_path} changed since 7a")
    R.check("frozen models unchanged since the index was built", not drift,
            f"{len(drift)} drifted" if drift else f"{len(model_audit)} re-hashed")

    R.check("identical timestamps clean vs degraded", len(ts_audit) == 0,
            f"{len(ts_audit)} discrepanc(ies) in {out['timestamp_audit_csv']}")
    ok_index = index[index["status"] == "ok"]
    seg_spread = ok_index.groupby(["participant_id", "stream"])["n_pooled_segments"] \
        .nunique()
    R.check("same segment count in both arms", (seg_spread <= 1).all(),
            f"{int((seg_spread > 1).sum())} (participant, stream) pair(s) differ")

    recomputed = eff["z_degraded"] - eff["z_clean"]
    R.check("delta_z == z_degraded - z_clean",
            np.allclose(recomputed, eff["delta_z"], atol=tol, rtol=0),
            f"max |diff| = {float(np.max(np.abs(recomputed - eff['delta_z']))):.3e}")
    flips = (eff["pred_clean"] != eff["pred_degraded"]).astype(int)
    R.check("prediction_flip == (pred_degraded != pred_clean)",
            (flips == eff["prediction_flip"]).all(),
            f"{int(eff['prediction_flip'].sum())} flip(s) over {len(eff)} row(s)")
    shard_metas = [json.loads(p.read_text()) for p in
                   sorted(resolve(out["shard_dir"]).glob(
                       Path(out["shard_metadata_pattern"].format(shard="*")).name))]
    worst = max([m.get("z_clean_max_abs_diff_vs_step5", 0.0) for m in shard_metas],
                default=0.0)
    checked = sum(m.get("z_clean_crosschecked_rows", 0) for m in shard_metas)
    R.check("recomputed z_clean reproduces Experiment 1",
            checked > 0 and worst <= cfg["evaluation"]["crosscheck_tolerance"],
            f"{checked} score(s), max |diff| = {worst:.3e}")
    R.check("every shard recorded final_test_used = false",
            shard_metas and all(m.get("final_test_used") is False for m in shard_metas),
            f"{len(shard_metas)} shard(s)")

    grouped = eff.groupby(["stream", "layer", "condition"])
    recomputed_mean = grouped["delta_z"].mean().rename("mean_recomputed")
    recomputed_flip = grouped["prediction_flip"].mean().rename("flip_recomputed")
    joined = summary.set_index(["stream", "layer", "condition"]) \
        .join(recomputed_mean).join(recomputed_flip)
    R.check("summary covers every configuration exactly once",
            len(summary) == len(streams) * len(layers) * len(conditions)
            and not summary.duplicated(["stream", "layer", "condition"]).any(),
            f"{len(summary)} row(s)")
    R.check("mean_delta_z matches the subject rows",
            joined["mean_recomputed"].notna().all()
            and np.allclose(joined["mean_delta_z"], joined["mean_recomputed"],
                            atol=tol, rtol=0))
    R.check("flip_rate matches the subject rows",
            np.allclose(joined["flip_rate"], joined["flip_recomputed"],
                        atol=tol, rtol=0))
    R.check("n == the DEV cohort in every configuration",
            (summary["n"] == len(dev)).all(),
            f"{sorted(summary['n'].unique())}")

    B = perm_meta["n_permutations"]
    p_floor = 1.0 / (B + 1)
    perm_enabled = bool(perm_meta.get("enabled", True))
    max_null = pd.read_csv(resolve(out["max_null_csv"]))
    R.check("one p-value per configuration, never per fold",
            len(summary) == summary[["stream", "layer", "condition"]]
            .drop_duplicates().shape[0] and "fold" not in summary.columns,
            f"{len(summary)} p-value(s) for "
            f"{len(streams) * len(layers) * len(conditions)} configuration(s)")
    if perm_enabled:
        R.check("no p below the exact floor 1 / (B + 1)",
                float(summary["p_perm"].min()) >= p_floor - 1e-12
                and float(summary["p_perm_maxT"].min()) >= p_floor - 1e-12,
                f"floor {p_floor:.6g}, min p_perm {float(summary['p_perm'].min()):.6g}")
        R.check("p_perm_maxT >= p_perm everywhere",
                (summary["p_perm_maxT"] >= summary["p_perm"] - 1e-12).all(),
                f"{int((summary['p_perm_maxT'] < summary['p_perm'] - 1e-12).sum())} "
                f"violation(s)")
        R.check("ONE sign-flip vector, shared across the layer family",
                bool(perm_meta.get("sign_flip_sha256"))
                and corr_cfg["over"] in perm_meta.get("shared_across", []),
                f"sha256 {str(perm_meta.get('sign_flip_sha256'))[:16]}..., shared across "
                f"{perm_meta.get('shared_across')}")
        R.check("the null is sign flips of the observed deltas, not fresh noise",
                perm_meta.get("null_from_new_noise") is False,
                perm_meta.get("null_from", ""))
        R.check("max-statistic correction over the layer family",
                perm_meta.get("correction") == corr_cfg["method"]
                and perm_meta.get("corrected_over") == corr_cfg["over"],
                f"{perm_meta.get('correction')} over {perm_meta.get('corrected_over')} "
                f"within {perm_meta.get('family')}")
        R.check("the max null has B draws per family",
                (max_null.groupby(["stream", "condition"])["permutation"].nunique() == B).all(),
                f"{B} draw(s) x {max_null.groupby(['stream', 'condition']).ngroups} famil(ies)")
    else:
        R.skip("no p below the exact floor 1 / (B + 1)", "disabled by statistics.permutation.enabled")
        R.skip("p_perm_maxT >= p_perm everywhere", "disabled by statistics.permutation.enabled")
        R.skip("ONE sign-flip vector, shared across the layer family", "disabled by statistics.permutation.enabled")
        R.skip("the null is sign flips of the observed deltas, not fresh noise", "disabled by statistics.permutation.enabled")
        R.skip("max-statistic correction over the layer family", "disabled by statistics.permutation.enabled")
        R.skip("the max null has B draws per family", "disabled by statistics.permutation.enabled")

    if val.get("assert_figures_exist", True) or val.get("assert_source_data_exists", True):
        reports = resolve(out["reports_dir"])
        missing_fig = []
        for stem in (out["figure_stem"], out["figure_group_stem"]):
            if stem == out["figure_group_stem"] and \
                    not cfg["figures"]["secondary_by_group"]["enabled"]:
                continue
            if val.get("assert_figures_exist", True):
                for ext in out["figure_formats"]:
                    if not (reports / f"{stem}.{ext}").exists():
                        missing_fig.append(f"{stem}.{ext}")
            if val.get("assert_source_data_exists", True) and \
                    not (reports / f"{stem}{out['source_data_suffix']}").exists():
                missing_fig.append(f"{stem}{out['source_data_suffix']}")
        R.check("every figure saved as pdf, png and source data", not missing_fig,
                "; ".join(missing_fig) if missing_fig
                else f"under {out['reports_dir']}/")
    else:
        R.skip("every figure saved as pdf, png and source data",
               "assert_figures_exist/assert_source_data_exists both false -- "
               "plotting is manual, not run by run_all.sh")
    color_hits = []
    pattern = re.compile(val["color_literal_pattern"])
    for path in sources:
        text = path.read_text()
        for m in pattern.findall(text):
            color_hits.append(f"{path.name}: {m}")
        for name in val["forbidden_color_names"]:
            if name in text:
                color_hits.append(f"{path.name}: {name}")
    R.check("no colour literal in any Step 7 source", not color_hits,
            "; ".join(color_hits[:5]) if color_hits
            else f"all colours from {inp['plotting_config']}")

    final_test_pids = set()
    man = resolve(inp["feature_manifest_csv"])
    if man.exists():
        m = pd.read_csv(man)
        final_test_pids = set(m[m["partition"] == part["forbidden"]]["participant_id"])
    leaked = []
    artefacts = [resolve(out[k]) for k in required] + \
        [p for p in resolve(out["reports_dir"]).glob("*.csv")]
    for path in artefacts:
        if not path.exists():
            continue
        text = path.read_text()
        if part["forbidden"] in text and path.suffix != ".json":
            leaked.append(f"{path.name} (partition name)")
        hits = [p for p in final_test_pids if p in text]
        if hits:
            leaked.append(f"{path.name} ({len(hits)} {part['forbidden']} id(s))")
    R.check(f"no {part['forbidden']} participant in any Step 7 artefact", not leaked,
            "; ".join(leaked) if leaked else f"{len(final_test_pids)} held out")
    R.check("run metadata records final_test_used = false",
            run_meta.get("final_test_used") is False
            and perm_meta.get("final_test_used") is False)

    prim = summary[summary["layer"] == primary_layer].sort_values(["stream", "condition"])
    R.say()
    R.say("=" * 78)
    R.say("EXPERIMENT 2 -- do(C) -> Delta AD")
    R.say("=" * 78)
    R.say()
    R.say("question     = if only the acoustic nuisance is changed, does the frozen")
    R.say("               clean-trained AD decision change?")
    R.say(f"effect       = {cfg['evaluation']['delta_definition']}  "
          f"(+ = {cfg['evaluation']['positive_means']}, "
          f"- = {cfg['evaluation']['negative_means']})")
    R.say(f"partition    = {part['use']}  ({len(dev)} participants, "
          f"{int((dev[tgt['column']] == tgt['positive_class']).sum())} "
          f"{tgt['class_display_names'][tgt['positive_class']]} / "
          f"{int((dev[tgt['column']] == tgt['negative_class']).sum())} "
          f"{tgt['class_display_names'][tgt['negative_class']]})")
    R.say(f"streams      = {', '.join(streams)}")
    R.say(f"layers       = {len(layers)} swept; layer {primary_layer} is the "
          f"PRESPECIFIED primary, all others are {roles['exploratory']}")
    R.say(f"conditions   = {', '.join(conditions)}  "
          f"(reference {exp_ctrl['reference_condition']})")
    R.say(f"models       = {mdl['expect_n_models']} FROZEN Step 5 pipelines, "
          f"0 refitted, 0 fitted here")
    R.say(f"rows         = {len(eff)} paired, out of fold")
    R.say(f"null         = {B} subject-level sign flips of the observed deltas, "
          f"one vector shared across {perm_meta.get('shared_across')}")
    R.say(f"correction   = {corr_cfg['method']} over {corr_cfg['over']} within "
          f"{corr_cfg['family']}; alpha = {corr_cfg['alpha']}")
    R.say()
    R.say(f"PRIMARY LAYER {primary_layer} -- the confirmatory result "
          f"(p = {corr_cfg['primary_layer_pvalue']}, uncorrected: one prespecified test)")
    R.say(f"  {'stream':<6} {'condition':<17} {'n':>4} {'mean dz':>9} "
          f"{'95% CI':>20} {'p_perm':>9} {'p_maxT':>9} {'dBA':>7} {'dAUC':>7} "
          f"{'flip':>6}")
    for r in prim.itertuples():
        R.say(f"  {r.stream:<6} {r.condition:<17} {r.n:>4} {r.mean_delta_z:>9.4f} "
              f"[{r.ci95_low:>8.4f},{r.ci95_high:>8.4f}] {r.p_perm:>9.5f} "
              f"{r.p_perm_maxT:>9.5f} {r.delta_balanced_accuracy:>7.3f} "
              f"{r.delta_auc:>7.3f} {r.flip_rate:>6.3f}")
    R.say()
    R.say("  The 24 remaining layers are EXPLORATORY. They are in "
          f"{out['summary_csv']} with analysis_role = {roles['exploratory']} and in")
    R.say("  the figure; a sweep maximum among them is not a second confirmatory "
          "result, which is what p_perm_maxT is there to make visible.")
    R.say()
    R.say("OUTPUT")
    R.say(f"  effects      = {out['subject_effects_csv']} ({len(eff)} rows)")
    R.say(f"  summary      = {out['summary_csv']} ({len(summary)} rows)")
    R.say(f"  max null     = {out['max_null_csv']} ({len(max_null)} rows)")
    R.say(f"  index        = {out['intervention_index_csv']}")
    R.say(f"  model audit  = {out['model_audit_csv']}")
    R.say(f"  timestamps   = {out['timestamp_audit_csv']}")
    R.say(f"  provenance   = {out['run_metadata_json']}")
    R.say(f"                 {out['permutation_metadata_json']}")
    R.say(f"  figures      = {out['reports_dir']}/{out['figure_stem']}"
          f".{{{','.join(out['figure_formats'])}}} "
          f"(+ {out['source_data_suffix'].lstrip('_')})")
    R.say(f"  device       = {', '.join(run_meta.get('devices_used', ['cpu']))} "
          f"(no neural-network forward pass in Step 7 -- HuBERT ran in Step 4)")
    R.say()
    R.say(f"{part['forbidden']} used = NO   ({len(final_test_pids)} "
          f"{part['forbidden']} participants held out of every score, model and "
          f"artefact; only Step 11 opens them)")
    R.say()
    R.say("VALIDATION")
    for name, ok, detail in R.checks:
        mark = "SKIP" if ok is None else ("PASS" if ok else "FAIL")
        R.say(f"  {mark}  {name:<52} {detail}")
    R.say()
    R.say(f"STATUS = {'PASS' if R.passed else 'FAIL'}")
    R.say()

    if not R.passed:
        print("\nSTEP 7 VALIDATION FAILED -- these Experiment 2 results must not be "
              "reported, and no report file was written (run_all.sh gates the step on "
              "its existence).", file=sys.stderr)
        sys.exit(1)

    report_path = resolve(out["validation_report_txt"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text("\n".join(R.lines) + "\n")
    print(f"Report written to {report_path}")


if __name__ == "__main__":
    main()
