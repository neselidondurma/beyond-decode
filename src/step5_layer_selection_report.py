#!/usr/bin/env python3
import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

FLOAT_TOLERANCE = 1e-12


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 5i FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def argmax_lowest_index(frame, value_col, layer_col="layer"):
    ordered = frame.sort_values([value_col, layer_col], ascending=[False, True])
    return ordered.iloc[0]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step5_probing.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    if not cfg.get("layer_selection", {}).get("enabled", False):
        fail(f"layer_selection.enabled is false in {args.config}")
    lsel = cfg["layer_selection"]
    inp, out, lout = cfg["input"], cfg["outputs"], lsel["outputs"]
    tgt, layers_cfg, part = cfg["target"], cfg["layers"], cfg["partition"]
    streams, n_layers = cfg["streams"], layers_cfg["n_layers"]
    ddof = cfg["metrics"]["summary_std_ddof"]
    lval = lsel["validation"]

    cv_cfg = load_config(resolve(inp["cv_config"]))
    primary = cv_cfg[tgt["task"]][lsel["selection"]["metric_from_cv_config"]]
    n_outer_expected = cfg["cv"]["n_outer_expected"]
    condition = lsel["outer_test_condition"]

    checks = []

    def check(name, ok, detail=""):
        checks.append((name, bool(ok), detail))
        return bool(ok)

    shard_dir = resolve(lout["shard_dir"])
    metas = sorted(shard_dir.glob("inner_layer_scores_metadata_shard*.json"))
    if not metas:
        fail(f"no inner_layer_scores_metadata_shard*.json in {lout['shard_dir']} -- "
             f"run 08_layer_selection.sh first")
    meta_list = [json.loads(p.read_text()) for p in metas]

    sizes = {m["num_shards"] for m in meta_list}
    if len(sizes) != 1:
        fail(f"{lout['shard_dir']} holds inner-score shards from runs with different "
             f"array sizes {sorted(sizes)}. Delete "
             f"results/hubert/step5/shards/inner_layer_scores_* and re-run 08.")
    num_shards = sizes.pop()
    shards = sorted(m["shard"] for m in meta_list)
    if shards != list(range(num_shards)):
        fail(f"inner-score shards {shards} present but the array declared "
             f"{num_shards} tasks -- task(s) "
             f"{sorted(set(range(num_shards)) - set(shards))} did not finish")

    frames = []
    for s in shards:
        path = resolve(lout["shard_pattern"].format(shard=s))
        if not path.exists():
            fail(f"missing shard output {path} -- shard {s} did not finish")
        frames.append(pd.read_csv(path))
    inner = pd.concat(frames, ignore_index=True)
    inner = inner[inner["condition"] == condition]
    inner = inner.sort_values(["stream", "layer", "outer_fold", "metric"]).reset_index(drop=True)

    folds_path = resolve(lsel["outer_test_from"])
    if not folds_path.exists():
        fail(f"{lsel['outer_test_from']} not found -- run 03_aggregate_probe_results.sh")
    observed = pd.read_csv(folds_path)
    observed = observed[observed["condition"] == condition]
    obs_primary = observed[observed["metric"] == primary]

    summary = pd.read_csv(resolve(out["summary_csv"]))
    summary = summary[(summary["condition"] == condition) & (summary["metric"] == primary)]
    best_layer = pd.read_csv(resolve(out["best_layer_csv"]))
    best_layer = best_layer[best_layer["condition"] == condition]

    folds_fixed = pd.read_csv(resolve(inp["folds_csv"]))

    covered = [u for m in meta_list for u in m["units"]]
    expected_units = [f"{s}/{layers_cfg['id_pattern'].format(index=l)}"
                      for s in streams for l in range(n_layers)]
    if lval["assert_every_unit_present"]:
        dupes = sorted({u for u in covered if covered.count(u) > 1})
        missing = sorted(set(expected_units) - set(covered))
        check(f"{len(expected_units)} units covered exactly once",
              sorted(covered) == sorted(expected_units),
              f"{len(covered)} covered, missing={missing[:5]}, duplicated={dupes[:5]}")
        present = inner.groupby(["stream", "layer"]).ngroups
        check("inner scores present for every (stream, layer)",
              present == len(expected_units),
              f"{present}/{len(expected_units)}")

    if lval["assert_five_outer_folds"]:
        per_unit = inner.groupby(["stream", "layer", "metric"])["outer_fold"].nunique()
        check(f"{n_outer_expected} outer folds in every (stream, layer, metric)",
              len(per_unit) > 0 and (per_unit == n_outer_expected).all(),
              f"min {int(per_unit.min())}, max {int(per_unit.max())}"
              if len(per_unit) else "no rows")
        check("outer fold ids are the frozen ones",
              sorted(inner["outer_fold"].unique()) ==
              sorted(folds_fixed["outer_fold"].unique()),
              f"{sorted(inner['outer_fold'].unique())}")

    if lval["assert_inner_folds_match_config"]:
        n_inner_ok = (inner["n_inner"] == cv_cfg["n_inner"]).all()
        counted = inner["inner_val_values"].astype(str).str.count(";") + 1
        check(f"n_inner == {cv_cfg['n_inner']} from {inp['cv_config']}",
              n_inner_ok and (counted == cv_cfg["n_inner"]).all(),
              f"{sorted(inner['n_inner'].unique())}")
        check("every shard ran the configured inner CV",
              all(m["n_inner"] == cv_cfg["n_inner"] and m["seed"] == cv_cfg["seed"]
                  for m in meta_list),
              f"seed {cv_cfg['seed']}")

    if lval["assert_selected_c_matches_probe_results"]:
        joined = inner[inner["metric"] == primary].merge(
            obs_primary[["stream", "layer", "outer_fold", "selected_hyperparameter",
                         "selected_params", "value"]],
            on=["stream", "layer", "outer_fold"], how="left",
            suffixes=("_rerun", "_recorded"))
        n_cells = len(streams) * n_layers * n_outer_expected
        c_ok = np.isclose(joined["selected_hyperparameter_rerun"].astype(float),
                          joined["selected_hyperparameter_recorded"].astype(float),
                          rtol=FLOAT_TOLERANCE, atol=0.0)
        p_ok = (joined["selected_params_rerun"].astype(str) ==
                joined["selected_params_recorded"].astype(str))
        bad = joined[~(c_ok & p_ok)]
        check(f"selected C reproduces {lsel['outer_test_from']} in all "
              f"{n_cells} cells",
              len(joined) == n_cells and bad.empty,
              f"{len(joined)} cells joined, {len(bad)} mismatch(es)"
              + ("" if bad.empty else
                 "  e.g. " + "; ".join(
                     f"{r['stream']}/{r['layer_id']}/fold{r['outer_fold']}: "
                     f"{r['selected_hyperparameter_rerun']} vs "
                     f"{r['selected_hyperparameter_recorded']}"
                     for r in bad.head(3).to_dict('records'))))
        check("every shard reported the same reproduction",
              all(m.get("selected_c_matches_probe_results") is True
                  and m.get("selected_params_match_probe_results") is True
                  for m in meta_list),
              f"{len(meta_list)} shard(s)")
        rerun_diff = max(m.get("outer_test_rerun_max_abs_diff", 0.0) for m in meta_list)
    else:
        rerun_diff = float("nan")

    if lval["assert_outer_test_values_match_folds_csv"]:
        m = inner.merge(observed[["stream", "layer", "outer_fold", "metric", "value"]],
                        on=["stream", "layer", "outer_fold", "metric"], how="left")
        matched = m["value"].notna() & np.isclose(
            m["outer_test_value"].astype(float), m["value"].astype(float),
            rtol=0.0, atol=FLOAT_TOLERANCE)
        check(f"every outer-test value is the one in {lsel['outer_test_from']}",
              len(m) == len(inner) and bool(matched.all()),
              f"{int(matched.sum())}/{len(m)} rows matched")

    forbidden = part["forbidden"]
    if lval["assert_no_final_test_anywhere"]:
        check(f"{inp['folds_csv']} holds no {forbidden} row",
              not (folds_fixed["partition"] == forbidden).any()
              and len(folds_fixed) == part["expected_n"],
              f"{len(folds_fixed)} {part['use']} rows")
        check(f"no {forbidden} participant reached the inner scores",
              forbidden not in inner.to_csv(index=False),
              f"{part['forbidden_expected_n']} held out")

    sel_input = inner[inner["metric"] == primary][
        ["stream", "outer_fold", "layer", "layer_id", "inner_val_mean"]].copy()

    peak_by_stream = {r["stream"]: r for r in best_layer.to_dict("records")}
    missing_peak = [s for s in streams if s not in peak_by_stream]
    if missing_peak:
        fail(f"{out['best_layer_csv']} has no condition == {condition} row for "
             f"{missing_peak} -- the nested estimate is only meaningful reported "
             f"beside the section-10 peak it is the counterpart of")
    sel_rows = []
    for stream in streams:
        for fold in sorted(inner["outer_fold"].unique()):
            cand = sel_input[(sel_input["stream"] == stream)
                             & (sel_input["outer_fold"] == fold)]
            if len(cand) != n_layers:
                fail(f"{stream} fold {fold}: {len(cand)} layers to select from, "
                     f"expected {n_layers}")
            won = argmax_lowest_index(cand, "inner_val_mean")

            outer_here = obs_primary[obs_primary["outer_fold"] == fold]
            outer_here = outer_here[outer_here["stream"] == stream]
            at_sel = outer_here[outer_here["layer"] == int(won["layer"])]
            if not len(at_sel):
                fail(f"{lsel['outer_test_from']} has no OUTER_TEST value for "
                     f"{stream} layer {int(won['layer'])} fold {fold}")
            best_outer = argmax_lowest_index(outer_here, "value")

            reported = peak_by_stream.get(stream)
            sel_rows.append({
                "stream": stream,
                "outer_fold": int(fold),
                "condition": condition,
                "metric": primary,
                "layer_selected_inner": int(won["layer"]),
                "inner_val_mean_at_selected": float(won["inner_val_mean"]),
                "outer_test_at_inner_selected": float(at_sel["value"].iloc[0]),
                "layer_best_outer": int(best_outer["layer"]),
                "outer_test_at_best_outer": float(best_outer["value"]),
                "selection_optimism": float(best_outer["value"]
                                            - at_sel["value"].iloc[0]),
                "agrees_with_reported_peak":
                    None if reported is None
                    else bool(int(won["layer"]) == int(reported["layer"])),
            })
    sel_df = pd.DataFrame(sel_rows)[lout["selection_columns"]]

    if lval["assert_selection_uses_inner_only"]:
        allowed = {"stream", "outer_fold", "layer", "layer_id", "inner_val_mean"}
        leaked = set(sel_input.columns) - allowed
        recomputed = []
        for stream in streams:
            for fold in sorted(sel_input["outer_fold"].unique()):
                cand = sel_input[(sel_input["stream"] == stream)
                                 & (sel_input["outer_fold"] == fold)]
                recomputed.append(int(argmax_lowest_index(cand, "inner_val_mean")["layer"]))
        check("the selected layer depends on inner validation only",
              recomputed == sel_df["layer_selected_inner"].tolist()
              and not leaked,
              f"{len(recomputed)} (stream, fold) selections recomputed; "
              f"non-inner columns reaching the rule: {sorted(leaked) or 'none'}")

    nested_rows = []
    for stream in streams:
        s = sel_df[sel_df["stream"] == stream].sort_values("outer_fold")
        reported = peak_by_stream.get(stream)
        vals = s["outer_test_at_inner_selected"].to_numpy(dtype=float)
        oracle = s["outer_test_at_best_outer"].to_numpy(dtype=float)
        nested_rows.append({
            "stream": stream,
            "condition": condition,
            "metric": primary,
            "n_outer_folds": int(len(s)),
            "nested_estimate": float(np.mean(vals)),
            "nested_estimate_std": float(np.std(vals, ddof=ddof)),
            "nested_fold_values": ";".join(f"{v:.6f}" for v in vals),
            "layers_selected_inner": ";".join(str(int(v))
                                              for v in s["layer_selected_inner"]),
            "n_distinct_layers_selected": int(s["layer_selected_inner"].nunique()),
            "reported_peak_layer": None if reported is None else int(reported["layer"]),
            "reported_peak_layer_id": None if reported is None else reported["layer_id"],
            "reported_peak_value": None if reported is None else float(reported["mean"]),
            "reported_peak_std": None if reported is None else float(reported["std"]),
            "reported_peak_fold_values": None if reported is None
                                          else reported["fold_values"],
            "selection_optimism": None if reported is None
                                   else float(reported["mean"] - np.mean(vals)),
            "fold_agreement_with_reported_peak":
                None if reported is None
                else int((s["layer_selected_inner"] == int(reported["layer"])).sum()),
            "fold_agreement_out_of": int(len(s)),
            "oracle_per_fold_estimate": float(np.mean(oracle)),
            "oracle_optimism": float(np.mean(oracle) - np.mean(vals)),
        })
    nested_df = pd.DataFrame(nested_rows)

    print()
    print("VALIDATION (section 14.4)")
    for name, ok, detail in checks:
        print(f"  {'PASS' if ok else 'FAIL'}  {name:<62} {detail}")
    if not all(ok for _, ok, _ in checks):
        print()
        fail("structural validation failed -- no report and no run metadata were "
             "written, so nothing downstream can read these numbers as a result. "
             "Fix the cause; do not relax the check.")

    resolve(lout["inner_scores_csv"]).parent.mkdir(parents=True, exist_ok=True)
    inner[lout["inner_score_columns"]].to_csv(resolve(lout["inner_scores_csv"]), index=False)
    sel_df.to_csv(resolve(lout["selection_csv"]), index=False)
    nested_df.to_csv(resolve(lout["nested_summary_csv"]), index=False)

    L = ["# Experiment 1 -- which layer does inner validation choose?", "",
         f"*Step 5h, section 14 of `{args.config}`. "
         f"Generated {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')} "
         f"on {platform.node()}.*", "",
         "## What this is",
         "",
         f"`{out['best_layer_csv']}` picks a layer by taking the argmax of the",
         "OUTER_TEST fold mean over 25 correlated candidates. That is a selection made",
         "on the test scores, so the value attached to the winner is optimistically",
         "biased: the same five folds that produced the estimate also chose which",
         "candidate to report.",
         "",
         "This page asks the question the probing design never asked. The layer is",
         "treated as a hyperparameter and selected the way `C` already is -- inside",
         "OUTER_TRAIN, on inner validation, never seeing OUTER_TEST:",
         "",
         "```",
         "layer*_k  = argmax over the 25 layers of inner_val_mean(stream, layer, k)",
         "            (ties -> lowest layer index)",
         "value_k   = OUTER_TEST value of (stream, layer*_k, k), READ from",
         f"            {lsel['outer_test_from']}, never refitted",
         "estimate  = mean over the five folds of value_k",
         "```",
         "",
         "Same frozen outer folds, same inner splits, same grid, same engine",
         f"(`{cfg['cv']['engine']}`). The inner-validation scores were already computed",
         "during the original probing run but only the `outer_test` rows were kept, so",
         "they are recomputed here rather than approximated -- a reconstruction from the",
         "selected `C` alone would not give the score the selection was made on.",
         "",
         "**Neither number replaces the other, and the gap between them is the result.**",
         "",
         "| | |",
         "|---|---|",
         f"| partition | {part['use']}, {part['expected_n']} participants "
         f"({part['forbidden']}-{part['forbidden_expected_n']} not loaded) |",
         f"| selection statistic | `{lsel['selection']['statistic']}` "
         f"= GridSearchCV `best_score_`, {primary} |",
         f"| aggregate | {lsel['selection']['aggregate']} "
         f"({cv_cfg['n_inner']} inner folds) |",
         f"| tie break | {lsel['selection']['tie_break']} |",
         f"| outer folds | {n_outer_expected}, frozen (`{inp['folds_csv']}`) |",
         f"| candidates | {n_layers} layers x {len(streams)} streams, condition "
         f"`{condition}` |",
         f"| model | {cfg['model']['expect_class']}, grid from "
         f"`{inp['models_config']}` |",
         ""]

    L += ["## The nested estimate against the reported peak", "",
          f"| stream | nested estimate ({primary}) | layers chosen per fold | "
          f"reported peak | peak value | selection optimism | folds agreeing |",
          "|---|---|---|---|---|---|---|"]
    for r in nested_df.to_dict("records"):
        L.append(f"| {r['stream']} | **{r['nested_estimate']:.4f}** "
                 f"+- {r['nested_estimate_std']:.4f} | "
                 f"{r['layers_selected_inner'].replace(';', ', ')} | "
                 f"{r['reported_peak_layer_id']} | "
                 f"{r['reported_peak_value']:.4f} +- {r['reported_peak_std']:.4f} | "
                 f"{r['selection_optimism']:+.4f} | "
                 f"{r['fold_agreement_with_reported_peak']}/"
                 f"{r['fold_agreement_out_of']} |")
    L += ["",
          "`selection optimism` = reported peak - nested estimate. Positive means the",
          "section-10 number is the optimistic one, which is what selecting the layer on",
          "the outer-test scores is expected to produce."]
    worse = [r for r in nested_df.to_dict("records") if r["selection_optimism"] < 0]
    if worse:
        L += ["",
              "> **Not what was expected, and reported rather than suppressed:** the "
              "nested estimate is HIGHER than the section-10 peak for "
              + ", ".join(r["stream"] for r in worse) + ". Per-fold selection is not "
              "guaranteed to lose -- a fold whose own inner validation prefers a layer "
              "that also happens to test well can beat the fold-averaged winner -- so "
              "this is a real possibility of the design, not an error."]
    L += ["",
          "For scale only, the fully test-side upper bound -- each fold keeping its own",
          "best OUTER_TEST layer. It estimates nothing; it is what unrestricted",
          "selection on the test scores can reach:", "",
          "| stream | oracle (per-fold best outer) | nested estimate | difference |",
          "|---|---|---|---|"]
    for r in nested_df.to_dict("records"):
        L.append(f"| {r['stream']} | {r['oracle_per_fold_estimate']:.4f} | "
                 f"{r['nested_estimate']:.4f} | {r['oracle_optimism']:+.4f} |")
    L.append("")

    for stream in streams:
        s = sel_df[sel_df["stream"] == stream].sort_values("outer_fold")
        L += [f"## {stream} -- fold by fold", "",
              f"| outer fold | layer chosen on inner val | inner val {primary} | "
              f"OUTER_TEST there | fold's own best outer layer | OUTER_TEST there | "
              f"within-fold optimism | agrees with reported peak |",
              "|---|---|---|---|---|---|---|---|"]
        for r in s.to_dict("records"):
            L.append(f"| {r['outer_fold']} | layer_{r['layer_selected_inner']:02d} | "
                     f"{r['inner_val_mean_at_selected']:.4f} | "
                     f"{r['outer_test_at_inner_selected']:.4f} | "
                     f"layer_{r['layer_best_outer']:02d} | "
                     f"{r['outer_test_at_best_outer']:.4f} | "
                     f"{r['selection_optimism']:+.4f} | "
                     f"{'yes' if r['agrees_with_reported_peak'] else 'no'} |")
        L.append("")

    for stream in streams:
        L += [f"## {stream} -- inner-validation {primary} by layer and fold", "",
              "The table the selection rule reads. Columns are outer folds; each column",
              "is a separate selection over its own OUTER_TRAIN, and `<-` marks that",
              "column's argmax. Comparing values ACROSS columns is not the rule and is",
              "not done anywhere.", ""]
        piv = (inner[(inner["stream"] == stream) & (inner["metric"] == primary)]
               .pivot_table(index=["layer", "layer_id"], columns="outer_fold",
                            values="inner_val_mean", aggfunc="first")
               .reset_index().sort_values("layer"))
        fold_cols = [c for c in piv.columns if c not in ("layer", "layer_id")]
        chosen = {int(r["outer_fold"]): int(r["layer_selected_inner"])
                  for r in sel_df[sel_df["stream"] == stream].to_dict("records")}
        L += ["| layer | " + " | ".join(f"fold {c}" for c in fold_cols) + " |",
              "|---" * (len(fold_cols) + 1) + "|"]
        for r in piv.to_dict("records"):
            cells = []
            for c in fold_cols:
                mark = " `<-`" if chosen.get(int(c)) == int(r["layer"]) else ""
                cells.append(f"{r[c]:.4f}{mark}")
            L.append(f"| {r['layer_id']} | " + " | ".join(cells) + " |")
        L.append("")

    L += ["## How to read this", "",
          "- The nested estimate is the properly nested counterpart of "
          f"`{out['best_layer_csv']}`'s number, and it is the one that may honestly be",
          "  compared with the permutation null.",
          "- The per-fold selections are five INDEPENDENT selections. Their disagreement",
          "  is a description of how weakly the layer profile is identified by 166",
          "  subjects, not five conflicting results.",
          "- This step does not change the layer policy. Layer 12 remains the",
          "  PRESPECIFIED primary layer for confirmatory claims, and prespecification is",
          "  what makes that honest. What this step forbids is calling it *the best*",
          "  layer.",
          "- Nothing here was fitted on FINAL_TEST, and no artefact of sections 2-13 was",
          "  modified.", "",
          "## Validation (section 14.4)", "",
          "Structural only: that this rerun reproduced the original run, and that the",
          "selection never saw OUTER_TEST. There is deliberately NO assertion that the",
          "selected layer is 12, that the folds agree, or that the nested estimate",
          "clears any threshold -- a gate on the outcome would make this step a",
          "selection rule over its own result.", "",
          "| check | verdict | detail |", "|---|---|---|"]
    for name, ok, detail in checks:
        L.append(f"| {name} | {'PASS' if ok else 'FAIL'} | {detail} |")
    L += ["",
          f"Diagnostic, not a gate: this rerun's own OUTER_TEST values reproduce",
          f"`{lsel['outer_test_from']}` to max |diff| = {rerun_diff:.3e}. The selected",
          "candidate is an argmax and reproduces exactly, which is why section 14.4",
          "names the selected `C` as the reproduction proof; a float score need not",
          "reproduce bit-for-bit across BLAS thread counts.", "",
          f"`FINAL_TEST used = NO` ({part['forbidden_expected_n']} "
          f"{part['forbidden']} participants held out of every fit, scaler, grid search",
          "and artefact).", "",
          "STATUS = PASS", "",
          "## Outputs", "",
          f"- `{lout['inner_scores_csv']}` -- {len(inner)} rows, one per stream x layer "
          f"x outer fold x metric",
          f"- `{lout['selection_csv']}` -- {len(sel_df)} rows, one per stream x outer fold",
          f"- `{lout['nested_summary_csv']}` -- {len(nested_df)} rows, one per stream",
          f"- `{lout['run_metadata_json']}` -- provenance",
          f"- `{lout['shard_pattern'].format(shard='*')}` -- per-shard intermediates",
          ""]

    report = "\n".join(L) + "\n"
    report_path = resolve(lout["report_md"])
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(report)

    meta = {
        "step": "step5_layer_selection",
        "experiment": "EXPERIMENT 1 -- NESTED INNER-VALIDATION LAYER SELECTION",
        "partition": part["use"],
        "final_test_used": False,
        "condition": condition,
        "target": tgt["name"],
        "streams": streams,
        "n_layers": n_layers,
        "n_outer_folds": n_outer_expected,
        "n_inner_folds": cv_cfg["n_inner"],
        "seed": cv_cfg["seed"],
        "selection_rule": dict(lsel["selection"]),
        "primary_metric": primary,
        "metrics": list(cv_cfg[tgt["task"]]["metrics"]),
        "engine": cfg["cv"]["engine"],
        "model_class": cfg["model"]["expect_class"],
        "param_grid": meta_list[0]["param_grid"],
        "folds_csv": inp["folds_csv"],
        "models_config": inp["models_config"],
        "cv_config": inp["cv_config"],
        "outer_test_from": lsel["outer_test_from"],
        "reported_peak_from": out["best_layer_csv"],
        "n_shards": num_shards,
        "shard_elapsed_sec": {str(m["shard"]): m["elapsed_sec"] for m in meta_list},
        "total_shard_sec": round(sum(m["elapsed_sec"] for m in meta_list), 1),
        "devices_used": sorted({m["device"] for m in meta_list}),
        "hosts": sorted({m["host"] for m in meta_list}),
        "git_commit": meta_list[0]["git_commit"],
        "sklearn": meta_list[0]["sklearn"],
        "selected_c_matches_probe_results": True,
        "outer_test_rerun_max_abs_diff": rerun_diff,
        "validation": [{"check": n, "passed": ok, "detail": d} for n, ok, d in checks],
        "selection_per_fold": sel_df.to_dict("records"),
        "nested_summary": nested_df.to_dict("records"),
    }
    resolve(lout["run_metadata_json"]).write_text(json.dumps(meta, indent=2, default=str))

    print()
    print(f"  inner scores = {lout['inner_scores_csv']} ({len(inner)} rows)")
    print(f"  selection    = {lout['selection_csv']} ({len(sel_df)} rows)")
    print(f"  nested       = {lout['nested_summary_csv']} ({len(nested_df)} rows)")
    print(f"  provenance   = {lout['run_metadata_json']}")
    print(f"  report       = {lout['report_md']}")
    print()
    for r in nested_df.to_dict("records"):
        print(f"  {r['stream']:<5} nested {primary} = {r['nested_estimate']:.4f} "
              f"+- {r['nested_estimate_std']:.4f}  "
              f"(layers {r['layers_selected_inner']})   "
              f"reported peak {r['reported_peak_layer_id']} = "
              f"{r['reported_peak_value']:.4f}   "
              f"optimism {r['selection_optimism']:+.4f}")
    print()
    print("STATUS = PASS")


if __name__ == "__main__":
    main()
