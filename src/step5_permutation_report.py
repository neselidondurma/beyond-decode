#!/usr/bin/env python3
import argparse
import json
import platform
import sys
from datetime import datetime, timezone
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt      # noqa: E402
import numpy as np                   # noqa: E402
import pandas as pd                  # noqa: E402
import yaml                          # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 5g FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step5_probing.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    perm = cfg["permutation"]
    if not perm["enabled"]:
        print("permutation.enabled is false in the config -- nothing to do")
        return

    inp, out, layers_cfg, tgt = cfg["input"], cfg["outputs"], cfg["layers"], cfg["target"]
    pout, pval_cols = perm["outputs"], perm["outputs"]["pvalue_columns"]
    corr, rep, pvalid = perm["correction"], perm["reporting"], perm["validation"]
    streams, n_layers = cfg["streams"], layers_cfg["n_layers"]

    cv_cfg = load_config(resolve(inp["cv_config"]))
    primary = cv_cfg[tgt["task"]][perm["statistic"]["metric_from_cv_config"]]
    B = int(perm["n_permutations"])
    alpha = float(corr["alpha"])
    block_size = int(perm["sharding"]["block_size"])
    n_blocks = (B + block_size - 1) // block_size

    concepts = {n: s for n, s in perm["concepts"].items() if s["enabled"]}
    if not concepts:
        fail("no concept in section 13.4 is enabled")

    frames, missing = [], []
    for cname in concepts:
        for stream in streams:
            for layer in range(n_layers):
                lid = layers_cfg["id_pattern"].format(index=layer)
                for blk in range(n_blocks):
                    p = resolve(pout["unit_pattern"].format(
                        concept=cname, stream=stream, layer_id=lid, block=blk))
                    if p.exists():
                        frames.append(pd.read_csv(p))
                    else:
                        missing.append(p.name)
    if missing and pvalid["assert_every_unit_present"]:
        fail(f"{len(missing)} of {len(concepts) * len(streams) * n_layers * n_blocks} "
             f"permutation units are missing -- 06 has not finished. First few: "
             f"{missing[:8]}")
    null = pd.concat(frames, ignore_index=True)

    sizes = set(null["block_size"].unique().tolist())
    if len(sizes) != 1 or sizes.pop() != block_size:
        fail(f"the null on disk was written with block_size(s) "
             f"{sorted(set(null['block_size'].unique().tolist()))} but the config now says "
             f"{block_size}. Delete {pout['unit_dir']}/ and re-run 06, or restore the "
             f"block size it was computed with.")
    if (null["metric"] != primary).any():
        fail(f"the null holds metrics other than {primary}")

    if pvalid["assert_permutations_contiguous"]:
        want = list(range(B))
        for (cname, stream, layer), g in null.groupby(["concept", "stream", "layer"]):
            got = sorted(g["permutation"].tolist())
            if got != want:
                dupes = sorted({b for b in got if got.count(b) > 1})
                gaps = sorted(set(want) - set(got))
                fail(f"{cname}/{stream}/layer {layer}: permutations are not 0..{B - 1} "
                     f"exactly once (missing={gaps[:8]}, duplicated={dupes[:8]}, "
                     f"extra={sorted(set(got) - set(want))[:8]})")
    if (null["n_folds"] != perm["statistic"]["n_folds_expected"]).any():
        fail(f"a permutation was scored on a number of outer folds other than "
             f"{perm['statistic']['n_folds_expected']}")

    null = null.sort_values(["concept", "stream", "layer", "permutation"]).reset_index(drop=True)
    null[pout["unit_columns"]].to_csv(resolve(pout["null_csv"]), index=False)

    max_null = (null.groupby(["concept", "stream", "permutation"], as_index=False)
                .agg(max_statistic=("statistic", "max"),
                     argmax_layer=("statistic", lambda s: int(s.idxmax())),
                     n_layers=("layer", "nunique")))
    if (max_null["n_layers"] != n_layers).any():
        bad = max_null[max_null["n_layers"] != n_layers].head(5)
        fail(f"the max-statistic null must be taken over all {n_layers} layers of a "
             f"(concept, stream); these permutations cover fewer:\n{bad}")
    max_null["argmax_layer"] = null.loc[max_null["argmax_layer"], "layer"].to_numpy()
    max_null = max_null.drop(columns=["n_layers"])
    max_null.to_csv(resolve(pout["max_null_csv"]), index=False)

    obs = pd.read_csv(resolve(perm["statistic"]["observed_from"]))
    obs = obs[(obs["condition"] == perm["statistic"]["observed_condition"])
              & (obs["metric"] == primary)]
    if pvalid["assert_observed_matches_summary_csv"]:
        for _, r in obs.iterrows():
            vals = [float(v) for v in str(r["fold_values"]).split(";")]
            if len(vals) != perm["statistic"]["n_folds_expected"]:
                fail(f"{r['stream']}/{r['layer_id']}: {len(vals)} fold values in "
                     f"{perm['statistic']['observed_from']}")
            if not np.isclose(np.mean(vals), r["mean"], atol=1e-9):
                fail(f"{r['stream']}/{r['layer_id']}: reported mean {r['mean']} is not the "
                     f"mean of its fold values {vals}")

    rows = []
    for cname, spec in concepts.items():
        for stream in streams:
            mx = max_null[(max_null["concept"] == cname)
                          & (max_null["stream"] == stream)]["max_statistic"].to_numpy()
            for layer in range(n_layers):
                lid = layers_cfg["id_pattern"].format(index=layer)
                o = obs[(obs["stream"] == stream) & (obs["layer"] == layer)]
                if len(o) != 1:
                    fail(f"{stream}/{lid}: {len(o)} observed {primary} rows in "
                         f"{perm['statistic']['observed_from']}, expected exactly 1")
                t_obs = float(o.iloc[0]["mean"])
                t_null = null[(null["concept"] == cname) & (null["stream"] == stream)
                              & (null["layer"] == layer)]["statistic"].to_numpy()

                n_ge = int((t_null >= t_obs).sum())
                n_ge_max = int((mx >= t_obs).sum())
                p_unc = (1 + n_ge) / (B + 1)
                p_max = (1 + n_ge_max) / (B + 1)
                rows.append({
                    "concept": cname, "role": spec["role"], "stream": stream,
                    "layer": layer, "layer_id": lid, "metric": primary,
                    "t_observed": t_obs,
                    "null_mean": float(t_null.mean()), "null_std": float(t_null.std(ddof=1)),
                    "null_max": float(t_null.max()),
                    "n_permutations": B, "n_ge_observed": n_ge, "p_uncorrected": p_unc,
                    "n_ge_observed_maxnull": n_ge_max, "p_max_statistic": p_max,
                    "p_bonferroni": min(1.0, p_unc * n_layers) if corr["also_report_bonferroni"]
                                    else np.nan,
                    "significant_uncorrected": bool(p_unc <= alpha),
                    "significant_corrected": bool(p_max <= alpha),
                })
    pv = pd.DataFrame(rows)[pval_cols]

    if pvalid["assert_one_pvalue_per_layer"]:
        n_expected = len(concepts) * len(streams) * n_layers
        if len(pv) != n_expected or pv.duplicated(["concept", "stream", "layer"]).any():
            fail(f"{len(pv)} p-value rows for {n_expected} (concept, stream, layer) "
                 f"combinations -- there must be exactly one p-value per layer, and "
                 f"never one per fold")
    if pvalid["assert_p_floor"]:
        floor = 1.0 / (B + 1)
        if pv["p_uncorrected"].min() < floor - 1e-12 or pv["p_max_statistic"].min() < floor - 1e-12:
            fail(f"a p-value fell below the exact floor 1/(B+1) = {floor:.6f}, which is "
                 f"arithmetically impossible for a permutation p -- the null is malformed")
    pv.to_csv(resolve(pout["pvalues_csv"]), index=False)

    folds = pd.read_csv(resolve(out["folds_csv"]))
    folds = folds[(folds["condition"] == perm["statistic"]["observed_condition"])
                  & (folds["metric"] == primary)]

    sig_rows = []
    for cname in concepts:
        for stream in streams:
            sub = pv[(pv["concept"] == cname) & (pv["stream"] == stream)]
            sig = sub[sub["significant_corrected"]]
            pool = sig if (len(sig) and rep["peak_layer_within"] == "significant_set") else sub
            peak = pool.sort_values(["t_observed", "layer"],
                                    ascending=[False, True]).iloc[0]

            agree, per_fold = np.nan, ""
            if rep["fold_peak_agreement"]:
                f = folds[folds["stream"] == stream]
                best_by_fold = (f.sort_values(["outer_fold", "value", "layer"],
                                              ascending=[True, False, True])
                                .groupby("outer_fold").head(1))
                per_fold = ";".join(f"{int(r['outer_fold'])}:{int(r['layer'])}"
                                    for _, r in best_by_fold.iterrows())
                agree = int((best_by_fold["layer"] == peak["layer"]).sum())

            sig_rows.append({
                "concept": cname, "role": concepts[cname]["role"], "stream": stream,
                "metric": primary, "n_permutations": B, "alpha": alpha,
                "correction": corr["method"],
                "n_layers_tested": n_layers,
                "n_significant_corrected": int(sub["significant_corrected"].sum()),
                "n_significant_uncorrected": int(sub["significant_uncorrected"].sum()),
                "significant_layers": ";".join(sig.sort_values("layer")["layer_id"].tolist()),
                "peak_layer": int(peak["layer"]), "peak_layer_id": peak["layer_id"],
                "peak_t_observed": float(peak["t_observed"]),
                "peak_p_max_statistic": float(peak["p_max_statistic"]),
                "peak_from_significant_set": bool(len(sig) > 0),
                "peak_selected_by": rep["peak_layer_from"],
                "fold_peak_agreement": agree,
                "fold_peak_agreement_out_of": int(folds["outer_fold"].nunique()),
                "fold_best_layers": per_fold,
                "fold_peak_agreement_is_a_test": rep["fold_peak_agreement_is_a_test"],
            })
    sig_df = pd.DataFrame(sig_rows)
    sig_df.to_csv(resolve(pout["significance_csv"]), index=False)

    if pvalid["assert_no_final_test_anywhere"]:
        forbidden = cfg["partition"]["forbidden"]
        for path in (pout["null_csv"], pout["max_null_csv"], pout["pvalues_csv"],
                     pout["significance_csv"]):
            if forbidden in resolve(path).read_text():
                fail(f"{path} mentions {forbidden} -- Step 5 is DEV only")

    W = 78
    L = ["=" * W,
         "EXPERIMENT 1 -- PERMUTATION TESTING FOR DECODABILITY",
         "=" * W, "",
         f"generated        {datetime.now(timezone.utc).strftime('%Y-%m-%d %H:%M:%S UTC')}",
         f"host             {platform.node()}",
         f"partition        {cfg['partition']['use']} "
         f"({cfg['partition']['expected_n']} participants)",
         f"model            {cfg['model']['expect_class']}, grid from {inp['models_config']}",
         f"statistic        {primary}, mean over the "
         f"{perm['statistic']['n_folds_expected']} OUTER_TEST folds",
         f"permutations     B = {B} per concept x stream x layer",
         f"                 labels permuted, never regenerated; same frozen outer folds,",
         f"                 same inner CV, full GridSearchCV rerun per permutation",
         f"correction       {corr['method']} over the {n_layers} layers within each "
         f"{' x '.join(corr['family'])}",
         f"alpha            {alpha}",
         f"p floor          1/(B+1) = {1.0 / (B + 1):.6f}",
         "",
         "H0 : h_(layer, stream) _|_ C     -- the representation carries no reliably",
         "                                    decodable information about C",
         "",
         "One p-value per concept x stream x layer. The five folds are resampling",
         "partitions of one estimate, not five independent tests.",
         "",
         f"FINAL_TEST used  NO ({cfg['partition']['forbidden']}-"
         f"{cfg['partition']['forbidden_expected_n']} is not loaded, scored or named "
         f"in any artefact)",
         ""]

    for cname, spec in concepts.items():
        L += ["-" * W,
              f"CONCEPT  {cname}   [{spec['role']}]",
              f"         {spec['description']}",
              f"         permutation scheme = {spec['scheme']}, grouped by "
              f"{perm['group_column']}",
              "-" * W, ""]
        for stream in streams:
            s = sig_df[(sig_df["concept"] == cname) & (sig_df["stream"] == stream)].iloc[0]
            sub = pv[(pv["concept"] == cname) & (pv["stream"] == stream)].sort_values("layer")
            L += [f"  {stream}",
                  f"    {'layer':<10}{'T_obs':>9}{'null mean':>11}{'null sd':>9}"
                  f"{'p_unc':>9}{'p_corr':>9}   sig"]
            for _, r in sub.iterrows():
                mark = "***" if r["significant_corrected"] else \
                       (" * " if r["significant_uncorrected"] else "   ")
                peak = "  <- peak" if r["layer"] == s["peak_layer"] else ""
                L.append(f"    {r['layer_id']:<10}{r['t_observed']:>9.4f}"
                         f"{r['null_mean']:>11.4f}{r['null_std']:>9.4f}"
                         f"{r['p_uncorrected']:>9.4f}{r['p_max_statistic']:>9.4f}"
                         f"   {mark}{peak}")
            L += ["",
                  f"    significant after {corr['method']} correction: "
                  f"{s['n_significant_corrected']}/{n_layers} layers"
                  + (f"  ({s['significant_layers']})" if s["n_significant_corrected"] else ""),
                  f"    uncorrected:                          "
                  f"{s['n_significant_uncorrected']}/{n_layers} layers",
                  f"    peak layer (by {s['peak_selected_by']}"
                  + (", within the significant set)" if s["peak_from_significant_set"]
                     else ", NO layer survived correction -- reported for information only)"),
                  f"      {s['peak_layer_id']}   {primary} = {s['peak_t_observed']:.4f}, "
                  f"p_corr = {s['peak_p_max_statistic']:.4f}",
                  f"    fold-peak agreement (STABILITY DIAGNOSTIC, not a test): "
                  f"{s['fold_peak_agreement']}/{s['fold_peak_agreement_out_of']} folds",
                  f"      per-fold best layer: {s['fold_best_layers']}",
                  ""]

    L += ["-" * W, "HOW TO READ THIS", "-" * W, "",
          "  *** significant after the max-statistic correction over the 25 layers",
          "  *   significant uncorrected only -- NOT a result on its own, shown so the",
          "      cost of the correction is visible",
          "",
          "  A significant p establishes that C is reliably decodable from that layer.",
          "  It does NOT rank layers: with a max-statistic null many layers share the",
          "  floor p exactly, so the peak is taken from the STATISTIC among the",
          "  significant layers, never from the smallest p.",
          "",
          "  For a concept whose role is `target` (diagnosis), a significant p is the",
          "  RESULT. For a concept whose role is `nuisance`, a significant p is a",
          "  SHORTCUT: the representation encodes a recording property that has nothing",
          "  to do with the clinical label.",
          "",
          "  Fold-peak agreement is computed from the same five folds the statistic",
          "  averages. It describes how stable the peak is; it is not evidence and no",
          "  p-value is derived from it.",
          "",
          "-" * W,
          f"null            {pout['null_csv']}",
          f"                {pout['max_null_csv']}",
          f"p-values        {pout['pvalues_csv']}",
          f"significance    {pout['significance_csv']}",
          f"provenance      {pout['run_metadata_json']}",
          f"paper           {pout['table_tex']} (+ .txt, + {pout['figure_pdf']})",
          "",
          "STATUS = PASS",
          "=" * W, ""]

    report = "\n".join(L) + "\n"
    resolve(pout["report_txt"]).parent.mkdir(parents=True, exist_ok=True)
    resolve(pout["report_txt"]).write_text(report)
    print(report)

    meta = {
        "step": "step5_permutation",
        "experiment": "EXPERIMENT 1 -- PERMUTATION TESTING FOR DECODABILITY",
        "partition": cfg["partition"]["use"],
        "final_test_used": False,
        "concepts": {c: {k: v for k, v in s.items() if k != "description"}
                     for c, s in concepts.items()},
        "streams": streams,
        "n_layers": n_layers,
        "n_permutations": B,
        "block_size": block_size,
        "n_blocks": n_blocks,
        "n_units": len(concepts) * len(streams) * n_layers * n_blocks,
        "n_nested_cv_runs": len(null),
        "statistic": {"metric": primary, "aggregate": perm["statistic"]["aggregate"],
                       "tail": perm["statistic"]["tail"],
                       "observed_from": perm["statistic"]["observed_from"]},
        "group_column": perm["group_column"],
        "correction": corr,
        "seed": int(load_config(resolve(inp["cv_config"]))[perm["seed_from_cv_config"]]),
        "cv_seed": cv_cfg["seed"], "n_inner": cv_cfg["n_inner"],
        "folds_csv": inp["folds_csv"],
        "models_config": inp["models_config"], "cv_config": inp["cv_config"],
        "total_null_cpu_sec": round(float(null["elapsed_sec"].sum()), 1),
        "hosts": sorted(set(null["host"].astype(str).tolist())),
        "git_commits": sorted(set(null["git_commit"].astype(str).tolist())),
        "significance": sig_df.to_dict("records"),
    }
    resolve(pout["run_metadata_json"]).write_text(json.dumps(meta, indent=2, default=str))

    reports_dir = resolve(out["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)

    tlines = [f"EXPERIMENT 1 -- permutation test, {primary}, B = {B}, "
              f"{corr['method']} correction over {n_layers} layers, alpha = {alpha}", ""]
    for cname in concepts:
        tlines.append(f"concept = {cname} [{concepts[cname]['role']}]")
        head = f"{'layer':<10}" + "".join(f"{s + ' T_obs':>14}{s + ' p_corr':>15}"
                                          for s in streams)
        tlines += [head, "-" * len(head)]
        for layer in range(n_layers):
            row = f"{layers_cfg['id_pattern'].format(index=layer):<10}"
            for stream in streams:
                r = pv[(pv["concept"] == cname) & (pv["stream"] == stream)
                       & (pv["layer"] == layer)].iloc[0]
                row += f"{r['t_observed']:>14.4f}{r['p_max_statistic']:>13.4f}"
                row += "**" if r["significant_corrected"] else "  "
            tlines.append(row)
        tlines.append("")
    resolve(pout["table_txt"]).write_text("\n".join(tlines) + "\n")

    tex = []
    for cname in concepts:
        tex += [r"\begin{table}[t]", r"\centering",
                r"\caption{Experiment 1 permutation test, concept \texttt{" +
                cname.replace("_", r"\_") + r"}. $T_{\mathrm{obs}}$ is " +
                primary.replace("_", " ") + r" averaged over the five frozen "
                r"outer-test folds on DEV-166; $p_{\mathrm{corr}}$ is the permutation "
                r"p-value after max-statistic correction across the " + f"{n_layers}" +
                r" layers within each stream (" + f"$B={B}$" + r" permutations of the "
                r"labels, the full nested-CV probe retrained after each). Bold marks "
                r"$p_{\mathrm{corr}} \le " + f"{alpha}" + r"$.}",
                r"\label{tab:exp1_permutation_" + cname + "}",
                r"\begin{tabular}{l" + "cc" * len(streams) + "}", r"\toprule",
                "Layer & " + " & ".join(r"\multicolumn{2}{c}{" + st + "}"
                                       for st in streams) + r" \\",
                " & " + " & ".join([r"$T_{\mathrm{obs}}$ & $p_{\mathrm{corr}}$"]
                                   * len(streams)) + r" \\", r"\midrule"]
        for layer in range(n_layers):
            cells = []
            for stream in streams:
                r = pv[(pv["concept"] == cname) & (pv["stream"] == stream)
                       & (pv["layer"] == layer)].iloc[0]
                t, pcell = f"{r['t_observed']:.3f}", f"{r['p_max_statistic']:.3f}"
                if r["significant_corrected"]:
                    t, pcell = r"\textbf{" + t + "}", r"\textbf{" + pcell + "}"
                cells += [t, pcell]
            tex.append(f"{layer:02d} & " + " & ".join(cells) + r" \\")
        tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}", ""]
    resolve(pout["table_tex"]).write_text("\n".join(tex) + "\n")

    fig, axes = plt.subplots(len(concepts), len(streams),
                             figsize=(5.2 * len(streams), 3.8 * len(concepts)),
                             squeeze=False)
    for i, cname in enumerate(concepts):
        for j, stream in enumerate(streams):
            ax = axes[i][j]
            sub = pv[(pv["concept"] == cname) & (pv["stream"] == stream)].sort_values("layer")
            nl = null[(null["concept"] == cname) & (null["stream"] == stream)]
            q = nl.groupby("layer")["statistic"].quantile([0.025, 0.5, 0.975]).unstack()
            mx = max_null[(max_null["concept"] == cname)
                          & (max_null["stream"] == stream)]["max_statistic"]
            thr = float(np.quantile(mx, 1 - alpha))

            ax.fill_between(q.index, q[0.025], q[0.975], alpha=0.25, color="gray",
                            label="permutation null (95%)")
            ax.plot(q.index, q[0.5], color="gray", linewidth=1, linestyle=":",
                    label="null median")
            ax.axhline(thr, color="crimson", linestyle="--", linewidth=1,
                       label=f"max-stat threshold (alpha={alpha})")
            ax.plot(sub["layer"], sub["t_observed"], marker="o", markersize=4,
                    color="tab:blue", label="observed")
            si = sub[sub["significant_corrected"]]
            if len(si):
                ax.plot(si["layer"], si["t_observed"], linestyle="none", marker="o",
                        markersize=7, markerfacecolor="none", markeredgecolor="tab:blue",
                        markeredgewidth=1.5, label="significant (corrected)")
            ax.set_title(f"{cname} -- {stream}", fontsize=10)
            ax.set_xlabel("HuBERT-large layer (00 = pre-transformer)")
            ax.set_ylabel(primary.replace("_", " "))
            ax.set_xticks(range(0, n_layers, 4))
            if i == 0 and j == 0:
                ax.legend(fontsize=7, loc="best")
    fig.tight_layout()
    fig.savefig(resolve(pout["figure_pdf"]))

    print(f"  null        = {pout['null_csv']} ({len(null)} rows)")
    print(f"                {pout['max_null_csv']} ({len(max_null)} rows)")
    print(f"  p-values    = {pout['pvalues_csv']} ({len(pv)} rows)")
    print(f"  significance= {pout['significance_csv']} ({len(sig_df)} rows)")
    print(f"  report      = {pout['report_txt']}")
    print(f"  table       = {pout['table_txt']}")
    print(f"                {pout['table_tex']}")
    print(f"  figure      = {pout['figure_pdf']}")


if __name__ == "__main__":
    main()
