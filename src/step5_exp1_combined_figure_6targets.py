#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt          # noqa: E402
import pandas as pd                       # noqa: E402
import yaml                               # noqa: E402

import exp_control                        # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIGS = [
    "config/step5_probing.yaml",
    "config/step5_probing_mmse.yaml",
    "config/step5_probing_wada_snr_db.yaml",
    "config/step5_probing_srmr.yaml",
    "config/step5_probing_snr_db_vad.yaml",
    "config/step5_probing_lufs.yaml",
]

STREAMS = ("FULL", "PAT")


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 5j (6-target figure) FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def load_target(cfg_path, cv_cfg):
    cfg = load_config(resolve(cfg_path))
    tgt, out = cfg["target"], cfg["outputs"]
    summary_path = resolve(out["summary_csv"])
    best_path = resolve(out["best_layer_csv"])
    if not summary_path.exists():
        fail(f"{summary_path} does not exist -- run shell_scripts/step5/01-05 "
             f"for {cfg_path} first (target={tgt['name']!r})")
    if not best_path.exists():
        fail(f"{best_path} does not exist -- run shell_scripts/step5/01-05 "
             f"for {cfg_path} first (target={tgt['name']!r})")
    summary = pd.read_csv(summary_path)
    best = pd.read_csv(best_path)
    metric = cv_cfg[tgt["task"]]["primary_metric"]
    summary = summary[(summary["condition"] == "real") & (summary["metric"] == metric)]
    return tgt["name"], summary, best, metric


def plot_line(ax, summary, best, stream, color, label):
    sub = summary[summary["stream"] == stream].sort_values("layer")
    if not len(sub):
        return
    ax.plot(sub["layer"], sub["mean"], color=color, marker="o", markersize=3, label=label)
    ax.fill_between(sub["layer"], sub["mean"] - sub["std"], sub["mean"] + sub["std"],
                     color=color, alpha=0.2, linewidth=0)
    row = best[best["stream"] == stream]
    if len(row):
        row = row.iloc[0]
        ax.scatter([row["layer"]], [row["mean"]], color=color, s=110,
                   edgecolor="black", linewidth=1, zorder=5, marker="*")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument("--cv-config", default="config/5foldncv.yaml")
    parser.add_argument("--plotting-config", default="config/plotting/plotting.yaml")
    parser.add_argument("--primary-layer-config", default="config/exp2_3_control.yaml")
    parser.add_argument("--out-dir", default="reports/hubert/step5")
    parser.add_argument("--dpi", type=int, default=300)
    args = parser.parse_args()

    cv_cfg = load_config(resolve(args.cv_config))
    plotting_cfg = load_config(resolve(args.plotting_config))
    step5_colors = plotting_cfg["step5_targets"]
    exp_ctrl = exp_control.load_exp_control(resolve(args.primary_layer_config))
    primary_layer = exp_ctrl["layers"]["readout_layer"]

    data = {}
    for cfg_path in args.configs:
        name, summary, best, metric = load_target(cfg_path, cv_cfg)
        data[name] = {"summary": summary, "best": best, "metric": metric}

    for required in ("diagnosis", "mmse", "wada_snr_db", "srmr", "snr_db_vad", "lufs"):
        if required not in data:
            fail(f"target {required!r} missing from --configs {args.configs}")

    reports = resolve(args.out_dir)
    reports.mkdir(parents=True, exist_ok=True)

    fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(21, 5.5))

    axA2 = axA.twinx()
    for stream in STREAMS:
        plot_line(axA, data["mmse"]["summary"], data["mmse"]["best"], stream,
                  step5_colors["mmse"][stream], f"mmse ({stream})")
        plot_line(axA2, data["diagnosis"]["summary"], data["diagnosis"]["best"], stream,
                  step5_colors["diagnosis"][stream], f"diagnosis ({stream})")
    axA.axvline(primary_layer, color="k", linestyle="--", alpha=0.5,
                label=f"layer {primary_layer} (primary)")
    axA.set_xlabel("HuBERT layer")
    axA.set_ylabel(f"{data['mmse']['metric']} (mmse, 5-fold outer-test)")
    axA2.set_ylabel(f"{data['diagnosis']['metric']} (diagnosis, 5-fold outer-test)")
    axA.set_title("A: MMSE (regression) vs diagnosis (classification)")
    linesA1, labelsA1 = axA.get_legend_handles_labels()
    linesA2, labelsA2 = axA2.get_legend_handles_labels()
    axA.legend(linesA1 + linesA2, labelsA1 + labelsA2, fontsize=8, loc="lower right")

    for target in ("wada_snr_db", "srmr"):
        for stream in STREAMS:
            plot_line(axB, data[target]["summary"], data[target]["best"], stream,
                      step5_colors[target][stream], f"{target} ({stream})")
    axB.axvline(primary_layer, color="k", linestyle="--", alpha=0.5,
                label=f"layer {primary_layer} (primary)")
    axB.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    axB.set_xlabel("HuBERT layer")
    axB.set_ylabel(f"{data['wada_snr_db']['metric']} (5-fold outer-test)")
    axB.set_title("B: WADA-SNR vs SRMR regression probing")
    axB.legend(fontsize=8)

    for target in ("snr_db_vad", "lufs"):
        for stream in STREAMS:
            plot_line(axC, data[target]["summary"], data[target]["best"], stream,
                      step5_colors[target][stream], f"{target} ({stream})")
    axC.axvline(primary_layer, color="k", linestyle="--", alpha=0.5,
                label=f"layer {primary_layer} (primary)")
    axC.axhline(0.0, color="gray", linestyle="--", linewidth=1)
    axC.set_xlabel("HuBERT layer")
    axC.set_ylabel(f"{data['snr_db_vad']['metric']} (5-fold outer-test)")
    axC.set_title("C: VAD-SNR vs LUFS regression probing")
    axC.legend(fontsize=8)

    fig.suptitle("Experiment 1: layer-wise probing, all 6 targets (* = best layer per line)")
    fig.tight_layout()

    basename = "exp1_combined_layerwise_extended"
    written = []
    for fmt in ("pdf", "png"):
        path = reports / f"{basename}.{fmt}"
        fig.savefig(path, dpi=args.dpi, bbox_inches="tight")
        written.append(path)
    plt.close(fig)

    rows = []
    for target in ("mmse", "diagnosis", "wada_snr_db", "srmr", "snr_db_vad", "lufs"):
        if target in ("mmse", "diagnosis"):
            panel = "A"
        elif target in ("wada_snr_db", "srmr"):
            panel = "B"
        else:
            panel = "C"
        sub = data[target]["summary"][["stream", "layer", "layer_id", "mean", "std"]].copy()
        sub.insert(0, "target", target)
        sub.insert(0, "panel", panel)
        sub["metric"] = data[target]["metric"]
        rows.append(sub)
    source_df = pd.concat(rows, ignore_index=True)
    src_path = reports / f"{basename}_source_data.csv"
    source_df.to_csv(src_path, index=False)
    written.append(src_path)

    for p in written:
        try:
            print(f"  {p.relative_to(REPO_ROOT)}")
        except ValueError:
            print(f"  {p}")


if __name__ == "__main__":
    main()
