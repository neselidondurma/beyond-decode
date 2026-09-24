#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import numpy as np                        # noqa: E402
import pandas as pd                       # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step11_common import load_config, resolve  # noqa: E402

STAGE = "j"


def save(fig, cfg, basename, source_df):
    reports = resolve(cfg["outputs"]["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)
    written = []
    for fmt in cfg["figures"]["formats"]:
        path = reports / f"{basename}.{fmt}"
        fig.savefig(path, dpi=cfg["figures"]["dpi"], bbox_inches="tight")
        written.append(path)
    src = reports / f"{basename}{cfg['figures']['source_data_suffix']}"
    source_df.to_csv(src, index=False)
    written.append(src)
    plt.close(fig)
    for p in written:
        print(f"  {p.relative_to(REPO_ROOT)}")
    return written


def errorbar_panel(ax, df, conditions, colors, ref, value_col, lo_col, hi_col, hline, title, ylabel):
    xs = list(range(len(conditions)))
    for x, cond in zip(xs, conditions):
        row = df[df["condition"] == cond]
        if row.empty:
            continue
        v = float(row[value_col].iloc[0])
        lo = float(row[lo_col].iloc[0]) if lo_col in row.columns else v
        hi = float(row[hi_col].iloc[0]) if hi_col in row.columns else v
        ax.errorbar([x], [v], yerr=[[v - lo], [hi - v]], fmt="o", markersize=6,
                   color=colors[cond], capsize=3)
    if hline is not None:
        ax.axhline(hline, linestyle="--", linewidth=1, color=ref["zero_line"])
    ax.set_xticks(xs)
    ax.set_xticklabels(conditions, rotation=20, ha="right", fontsize=8)
    ax.set_ylabel(ylabel)
    ax.set_title(title)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    out, figs = cfg["outputs"], cfg["figures"]
    if not figs["enabled"]:
        print("figures disabled in config")
        return 0

    plotting = load_config(resolve(cfg["input"]["plotting_config"]))
    colors = plotting[figs["colors"]["conditions_key"]]
    ref = plotting[figs["colors"]["reference_key"]]

    streams = sorted(cfg["streams"])
    fm = cfg["final_models"]
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]

    item = figs["items"]["test_exp1"]
    if item["enabled"]:
        exp1 = pd.read_csv(resolve(cfg["experiment1_test"]["outputs"]["metrics_csv"]))
        fig, axes = plt.subplots(1, len(streams), figsize=(4.0 * len(streams), 3.4),
                                 squeeze=False)
        for c, stream in enumerate(streams):
            errorbar_panel(axes[0][c], exp1[exp1["stream"] == stream], conditions, colors, ref,
                          "balanced_accuracy", "ci_low", "ci_high", 0.5,
                          f"{stream}  (FINAL_TEST, n={cfg['partition']['evaluate_on_expected_n']})",
                          "balanced accuracy")
        fig.suptitle(item["title"])
        fig.tight_layout()
        print(f"[figure] {item['basename']}")
        save(fig, cfg, item["basename"],
            exp1[["stream", "condition", "n_participants", "balanced_accuracy",
                 "ci_low", "ci_high", "sensitivity", "specificity"]])

    item = figs["items"]["test_exp2"]
    if item["enabled"]:
        exp2 = pd.read_csv(resolve(cfg["experiment2_test"]["outputs"]["summary_csv"]))
        fig, axes = plt.subplots(1, len(streams), figsize=(4.0 * len(streams), 3.4),
                                 squeeze=False)
        for c, stream in enumerate(streams):
            errorbar_panel(axes[0][c], exp2[exp2["stream"] == stream], conditions, colors, ref,
                          "mean_delta_z_ad", "ci_low", "ci_high", 0.0,
                          f"{stream}  (FINAL_TEST)", "mean delta AD logit")
        fig.suptitle(item["title"])
        fig.tight_layout()
        print(f"[figure] {item['basename']}")
        save(fig, cfg, item["basename"],
            exp2[["stream", "condition", "n", "mean_delta_z_ad", "ci_low", "ci_high", "p_perm"]])

    item = figs["items"]["test_exp3a"]
    if item["enabled"]:
        exp3a = pd.read_csv(resolve(cfg["experiment3a_test"]["outputs"]["summary_csv"]))
        fig, axes = plt.subplots(2, len(streams), figsize=(4.0 * len(streams), 6.4),
                                 squeeze=False)
        for c, stream in enumerate(streams):
            sub = exp3a[exp3a["stream"] == stream]
            errorbar_panel(axes[0][c], sub, conditions, colors, ref,
                          "mean_signed_cosine", "ci95_low_signed_cosine",
                          "ci95_high_signed_cosine", 0.0, f"{stream}  (FINAL_TEST)",
                          "signed cosine(d, w_AD)")
            errorbar_panel(axes[1][c], sub, conditions, colors, ref,
                          "mean_signed_projection", "ci95_low_signed_projection",
                          "ci95_high_signed_projection", 0.0, "", "signed projection")
        fig.suptitle(item["title"])
        fig.tight_layout()
        print(f"[figure] {item['basename']}")
        save(fig, cfg, item["basename"],
            exp3a[["stream", "condition", "n", "mean_signed_cosine",
                  "ci95_low_signed_cosine", "ci95_high_signed_cosine",
                  "mean_signed_projection", "ci95_low_signed_projection",
                  "ci95_high_signed_projection"]])

    item = figs["items"]["test_exp3b"]
    if item["enabled"]:
        exp3b = pd.read_csv(resolve(out["summary_csv"]))
        fig, axes = plt.subplots(len(streams), 1, figsize=(7.2, 2.8 * len(streams)),
                                 squeeze=False, sharex=True)
        for r, stream in enumerate(streams):
            ax = axes[r][0]
            for cond in conditions:
                g = exp3b[(exp3b["stream"] == stream)
                         & (exp3b["condition"] == cond)].sort_values("alpha")
                if g.empty:
                    continue
                ax.plot(g["alpha"], g["mean_delta_z_ad"], marker="o", markersize=3,
                       color=colors[cond], label=cond)
                ax.fill_between(g["alpha"], g["ci95_low_delta_z_ad"], g["ci95_high_delta_z_ad"],
                               color=colors[cond], alpha=ref["ci_band_alpha"], linewidth=0)
            ax.axhline(0.0, linestyle="--", linewidth=1, color=ref["zero_line"])
            ax.axvline(0.0, linestyle=":", linewidth=1, color=ref["zero_line"])
            ax.set_ylabel("mean delta AD logit")
            ax.set_title(f"{stream}   (FINAL_TEST, steering layer "
                         f"{int(cfg['steering']['layer_k'])}, readout layer "
                         f"{int(cfg['steering']['readout_layer'])})")
            if r == 0:
                ax.legend(fontsize=7, frameon=False, ncol=2)
        axes[-1][0].set_xlabel("alpha  (units of s_k, the DEV-estimated in-sample scale)")
        fig.suptitle(item["title"])
        fig.tight_layout()
        print(f"[figure] {item['basename']}")
        save(fig, cfg, item["basename"],
            exp3b[["stream", "condition", "alpha", "n_subjects", "mean_delta_z_ad",
                  "ci95_low_delta_z_ad", "ci95_high_delta_z_ad"]])

    item = figs["items"]["dev_vs_test_synthesis"]
    if item["enabled"]:
        cmp = pd.read_csv(resolve(out["dev_vs_test_table_csv"]))
        experiments = sorted(cmp["experiment"].unique())
        fig, axes = plt.subplots(1, len(experiments), figsize=(4.0 * len(experiments), 4.2),
                                 squeeze=False)
        for c, exp in enumerate(experiments):
            ax = axes[0][c]
            sub = cmp[cmp["experiment"] == exp].reset_index(drop=True)
            ys = list(range(len(sub)))
            for y, row in zip(ys, sub.itertuples()):
                color = colors.get(row.condition, ref["zero_line"])
                if pd.notna(row.dev_estimate):
                    ax.scatter([row.dev_estimate], [y], marker="o", facecolors="none",
                              edgecolors=color, s=40, linewidths=1.5)
                lo = row.test_ci_low if pd.notna(row.test_ci_low) else row.test_estimate
                hi = row.test_ci_high if pd.notna(row.test_ci_high) else row.test_estimate
                ax.errorbar([row.test_estimate], [y],
                           xerr=[[row.test_estimate - lo], [hi - row.test_estimate]],
                           fmt="o", markersize=6, color=color, capsize=3)
            ax.axvline(0.0, linestyle="--", linewidth=1, color=ref["zero_line"])
            ax.set_yticks(ys)
            ax.set_yticklabels([f"{r.stream}/{r.condition}" for r in sub.itertuples()], fontsize=7)
            ax.set_title(f"{exp}\n(open = DEV, filled = TEST +/- 95% CI)", fontsize=9)
        fig.suptitle(item["title"])
        fig.tight_layout()
        print(f"[figure] {item['basename']}")
        save(fig, cfg, item["basename"], cmp)

    print()
    print(f"figures under {out['reports_dir']}/ (.pdf + .png + _source_data.csv each)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
