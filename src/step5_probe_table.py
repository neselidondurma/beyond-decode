#!/usr/bin/env python3
import argparse
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step5_probing.yaml")
    parser.add_argument("--plotting-config", default="config/plotting/plotting.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out, tgt = cfg["outputs"], cfg["target"]
    streams, n_layers = cfg["streams"], cfg["layers"]["n_layers"]
    cv_cfg = load_config(resolve(cfg["input"]["cv_config"]))
    primary = cv_cfg[tgt["task"]]["primary_metric"]
    is_classification = tgt["task"] == "classification"
    model_name = load_config(resolve(cfg["input"]["models_config"]))["models"][
        cfg["model"]["from_models_config"]]["class"]

    plotting_cfg = load_config(resolve(args.plotting_config))
    colors = plotting_cfg.get("step5_targets", {}).get(tgt["name"], {})

    summary = pd.read_csv(resolve(out["summary_csv"]))
    summary = summary[(summary["condition"] == "real") & (summary["metric"] == primary)]
    reports = resolve(out["reports_dir"])
    reports.mkdir(parents=True, exist_ok=True)

    best = {s: summary[summary["stream"] == s]
            .sort_values(["mean", "layer"], ascending=[False, True]).iloc[0]["layer"]
            for s in streams if len(summary[summary["stream"] == s])}

    metric_label = primary.replace("_", " ")
    lines = [f"EXPERIMENT 1 -- {tgt['name']}: {metric_label} on DEV OUTER_TEST, mean +- std "
             f"over {int(summary['n_folds'].max())} folds",
             f"({model_name} on frozen HuBERT-large; * marks each stream's best layer)",
             ""]
    header = f"{'layer':<10}" + "".join(f"{s:>22}" for s in streams)
    lines += [header, "-" * len(header)]
    for layer in range(n_layers):
        row = f"{cfg['layers']['id_pattern'].format(index=layer):<10}"
        for s in streams:
            sub = summary[(summary["stream"] == s) & (summary["layer"] == layer)]
            if not len(sub):
                row += f"{'--':>22}"
                continue
            mark = "*" if best.get(s) == layer else " "
            row += f"{sub.iloc[0]['mean']:>16.4f} +- {sub.iloc[0]['std']:.3f}{mark}"[-22:]
        lines.append(row)
    lines.append("")
    for s in streams:
        if s in best:
            b = summary[(summary["stream"] == s) & (summary["layer"] == best[s])].iloc[0]
            lines.append(f"best {s:<5} {b['layer_id']}  {primary} = "
                         f"{b['mean']:.4f} +- {b['std']:.4f}")
    txt = "\n".join(lines) + "\n"
    (reports / Path(out["summary_table_txt"]).name).write_text(txt)
    print(txt)

    if "description" in tgt:
        target_desc = tgt["description"]
    elif is_classification:
        cdn = tgt["class_display_names"]
        target_desc = f"{cdn[tgt['positive_class']]} vs {cdn[tgt['negative_class']]}"
    else:
        target_desc = tgt["name"]
    tex = [r"\begin{table}[t]", r"\centering",
           rf"\caption{{Experiment 1: layer-wise linear probing for {target_desc} on "
           rf"DEV-166. {metric_label.capitalize()}, mean $\pm$ std over the five frozen "
           rf"outer-test folds; {model_name} on frozen HuBERT-large "
           r"representations, one probe per layer per stream. Best layer per "
           r"stream in bold.}",
           rf"\label{{tab:exp1_layerwise_{tgt['name']}}}",
           r"\begin{tabular}{l" + "c" * len(streams) + "}", r"\toprule",
           "Layer & " + " & ".join(streams) + r" \\", r"\midrule"]
    for layer in range(n_layers):
        cells = []
        for s in streams:
            sub = summary[(summary["stream"] == s) & (summary["layer"] == layer)]
            if not len(sub):
                cells.append("--")
                continue
            cell = f"{sub.iloc[0]['mean']:.3f} $\\pm$ {sub.iloc[0]['std']:.3f}"
            cells.append(r"\textbf{" + cell + "}" if best.get(s) == layer else cell)
        tex.append(f"{layer:02d} & " + " & ".join(cells) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    (reports / Path(out["summary_table_tex"]).name).write_text("\n".join(tex) + "\n")

    fig, ax = plt.subplots(figsize=(8, 4.5))
    for s in streams:
        sub = summary[summary["stream"] == s].sort_values("layer")
        if not len(sub):
            continue
        ax.errorbar(sub["layer"], sub["mean"], yerr=sub["std"], marker="o",
                    markersize=4, capsize=2, label=s, color=colors.get(s))
    if is_classification:
        ax.axhline(0.5, color="gray", linestyle="--", linewidth=1, label="chance")
    else:
        zero_line = plotting_cfg.get("reference", {}).get("zero_line", "gray")
        ax.axhline(0.0, color=zero_line, linestyle="--", linewidth=1, label=f"{primary} = 0")
    ax.set_xlabel("HuBERT-large layer (00 = pre-transformer)")
    ax.set_ylabel(metric_label + " (DEV outer test)")
    ax.set_title(f"Experiment 1: layer-wise linear probing, {target_desc}")
    ax.set_xticks(range(0, n_layers, 2))
    ax.legend()
    fig.tight_layout()
    fig.savefig(reports / Path(out["figure_pdf"]).name)

    print(f"  table  = {out['summary_table_txt']}")
    print(f"           {out['summary_table_tex']}")
    print(f"  figure = {out['figure_pdf']}")


if __name__ == "__main__":
    main()
