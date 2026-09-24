#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

import exp_control

REPO_ROOT = Path(__file__).resolve().parents[1]


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def fmt_logit(row):
    return f"{row.delta_logit:+.2f} [{row.ci_low:+.2f}, {row.ci_high:+.2f}]"


FACTOR_DISPLAY = {"reverberation": "Reverberation", "snr": "SNR"}
PREFERRED_FACTOR_ORDER = ["Reverberation", "SNR"]


def factor_label(concept):
    return FACTOR_DISPLAY.get(concept, concept.replace("_", " ").title())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step7_exp2.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out, inp = cfg["outputs"], cfg["input"]
    exp_ctrl = exp_control.load_exp_control(resolve(inp["exp_control_config"]))
    layer = exp_ctrl["layers"]["readout_layer"]
    streams = cfg["streams"]

    summary_path = resolve(out["summary_csv"])
    subj_path = resolve(out["subject_effects_csv"])
    for p in (summary_path, subj_path):
        if not p.is_file():
            print(f"Not found: {p}", file=sys.stderr)
            print("Run shell_scripts/step7/03_aggregate_effects.sh first.", file=sys.stderr)
            sys.exit(1)

    condition_label = {
        cid: c["label"] for cid, c in exp_ctrl["active_conditions"].items() if c["active"]
    }

    summary = pd.read_csv(summary_path)
    s = summary[(summary["layer"] == layer) & (summary["analysis_role"] == "primary")].copy()
    if s.empty:
        print(f"No layer={layer} analysis_role=primary rows in {summary_path}", file=sys.stderr)
        sys.exit(1)

    subj = pd.read_csv(subj_path)
    subj = subj[(subj["layer"] == layer) & (subj["analysis_role"] == "primary")].copy()
    subj["delta_p"] = 1 / (1 + np.exp(-subj["z_degraded"])) - 1 / (1 + np.exp(-subj["z_clean"]))
    delta_prob = subj.groupby(["stream", "condition"])["delta_p"].mean()

    rows = []
    for _, r in s.iterrows():
        key = (r["stream"], r["condition"])
        rows.append(dict(
            stream=r["stream"],
            factor=factor_label(r["concept"]),
            contrast=condition_label[r["condition"]],
            delta_logit=r["mean_delta_z"],
            ci_low=r["ci95_low"],
            ci_high=r["ci95_high"],
            delta_prob=delta_prob.loc[key],
            flip_rate=r["flip_rate"],
            delta_ba=r["delta_balanced_accuracy"],
            delta_auc=r["delta_auc"],
        ))
    df = pd.DataFrame(rows)

    n_excludes_zero = int((df["ci_low"] * df["ci_high"] > 0).sum())
    print(f"{n_excludes_zero}/{len(df)} contrasts have a 95% CI excluding zero at layer {layer}")

    lines = []
    lines.append(r"\begin{table}[t]")
    lines.append(r"    \centering")
    lines.append(r"    \caption{Effect of acoustic degradations on Alzheimer's disease classification.")
    lines.append(r"    Values denote the mean change in model logit ($\Delta$ Logit) and")
    lines.append(r"    corresponding 95\% confidence interval, the mean change in predicted")
    lines.append(r"    probability ($\Delta$ Prob.), the prediction flip rate across")
    lines.append(r"    speakers (proportion of speakers whose predicted class changes between")
    lines.append(r"    the two conditions in that contrast), and the resulting change in")
    lines.append(r"    balanced accuracy ($\Delta$ BA) and ROC-AUC ($\Delta$ AUC) of the")
    lines.append(rf"    downstream classifier, at HuBERT layer {layer}.}}")
    lines.append(r"    \label{tab:degradation_effects}")
    lines.append(r"    \small")
    lines.append(r"    \resizebox{\columnwidth}{!}{")
    lines.append(r"    \begin{tabular}{llccccc}")
    lines.append(r"        \toprule")
    lines.append(r"        \textbf{Stream} & \textbf{Acoustic factor}")
    lines.append(r"        & \textbf{Contrast}")
    lines.append(r"        & $\boldsymbol{\Delta}$ \textbf{Logit [95\% CI]}")
    lines.append(r"        & $\boldsymbol{\Delta}$ \textbf{Prob.}")
    lines.append(r"        & \textbf{Flip rate}")
    lines.append(r"        & $\boldsymbol{\Delta}$ \textbf{BA}")
    lines.append(r"        & $\boldsymbol{\Delta}$ \textbf{AUC} \\")
    lines.append(r"        \midrule")

    present_factors = list(dict.fromkeys(df["factor"]))
    factors = [f for f in PREFERRED_FACTOR_ORDER if f in present_factors] + \
              [f for f in present_factors if f not in PREFERRED_FACTOR_ORDER]
    for si, stream in enumerate(streams):
        block = df[df["stream"] == stream]
        lines.append(rf"        \multirow{{{len(block)}}}{{*}}{{{stream}}}")
        for factor in factors:
            fblock = block[block["factor"] == factor].reset_index(drop=True)
            for i, row in fblock.iterrows():
                factor_cell = rf"& \multirow{{{len(fblock)}}}{{*}}{{{factor}}}" if i == 0 else "&"
                lines.append(
                    f"         {factor_cell} & {row.contrast} "
                    f"& {fmt_logit(row)} & {row.delta_prob:+.2f} & {row.flip_rate:.2f} "
                    f"& {row.delta_ba:+.2f} & {row.delta_auc:+.2f} \\\\"
                )
        if si < len(streams) - 1:
            lines.append(r"        \midrule")

    lines.append(r"        \bottomrule")
    lines.append(r"    \end{tabular}}")
    lines.append(r"\end{table}")

    target = resolve(out["degradation_table_tex"])
    target.parent.mkdir(parents=True, exist_ok=True)
    target.write_text("\n".join(lines) + "\n")
    print(f"Wrote {target}")

    full = summary[summary["condition"].isin(condition_label)].copy()
    full["factor"] = full["concept"].map(factor_label)
    full["contrast"] = full["condition"].map(condition_label)
    full = full[["stream", "factor", "contrast", "layer", "analysis_role",
                 "delta_balanced_accuracy", "delta_auc"]].rename(
        columns={"delta_balanced_accuracy": "delta_ba"}
    ).sort_values(["stream", "factor", "contrast", "layer"]).reset_index(drop=True)

    sweep_target = resolve(out["degradation_full_sweep_csv"])
    sweep_target.parent.mkdir(parents=True, exist_ok=True)
    full.to_csv(sweep_target, index=False)
    print(f"Wrote {sweep_target} ({len(full)} rows, {full['layer'].nunique()} layers)")


if __name__ == "__main__":
    main()
