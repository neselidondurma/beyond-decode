#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]

DEFAULT_CONFIGS = [
    "config/step5_probing.yaml",
    "config/step5_probing_mmse.yaml",
    "config/step5_probing_wada_snr_db.yaml",
    "config/step5_probing_srmr.yaml",
    "config/step5_probing_snr_db_vad.yaml",
    "config/step5_probing_lufs.yaml",
]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(msg):
    print(f"\nSTEP 5f FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--configs", nargs="+", default=DEFAULT_CONFIGS)
    parser.add_argument("--out-dir", default="reports/hubert/step5")
    args = parser.parse_args()

    rows = []
    for cfg_path in args.configs:
        cfg = load_config(resolve(cfg_path))
        tgt, out = cfg["target"], cfg["outputs"]
        best_path = resolve(out["best_layer_csv"])
        if not best_path.exists():
            fail(f"{best_path} does not exist -- run shell_scripts/step5/01-05 "
                 f"for {cfg_path} first (target={tgt['name']!r})")
        best = pd.read_csv(best_path)
        for r in best.to_dict("records"):
            rows.append({
                "target": tgt["name"], "stream": r["stream"], "metric": r["metric"],
                "layer_id": r["layer_id"], "mean": r["mean"], "std": r["std"],
                "n_folds": r["n_folds"],
            })

    table = pd.DataFrame(rows)
    reports = resolve(args.out_dir)
    reports.mkdir(parents=True, exist_ok=True)

    lines = ["EXPERIMENT 1 -- BEST (OUTER-TEST 5-FOLD) LAYER PER TARGET", ""]
    header = f"{'target':<14}{'stream':<8}{'metric':<20}{'best layer':<12}{'performance':<20}"
    lines += [header, "-" * len(header)]
    for r in table.to_dict("records"):
        perf = f"{r['mean']:.4f} +- {r['std']:.4f}"
        lines.append(f"{r['target']:<14}{r['stream']:<8}{r['metric']:<20}"
                     f"{r['layer_id']:<12}{perf:<20}")
    txt = "\n".join(lines) + "\n"
    (reports / "exp1_best_layer_table.txt").write_text(txt)
    print(txt)

    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{Best (OUTER TEST 5 FOLD) layer per target}",
           r"\label{tab:best_layers}", r"\small",
           r"\resizebox{\columnwidth}{!}{",
           r"\begin{tabular}{llccc}", r"\toprule",
           r"\textbf{Target} & \textbf{Stream} & \textbf{Metric} & "
           r"\textbf{Best layer} & \textbf{Performance} \\", r"\midrule"]
    for r in table.to_dict("records"):
        perf = rf"{r['mean']:.3f} $\pm$ {r['std']:.3f}"
        target = r["target"].replace("_", r"\_")
        metric = r["metric"].replace("_", r"\_")
        layer_id = r["layer_id"].replace("_", r"\_")
        tex.append(rf"{target} & {r['stream']} & {metric} & "
                   rf"{layer_id} & {perf} \\")
    tex += [r"\bottomrule", r"\end{tabular}", "}", r"\end{table}"]
    (reports / "exp1_best_layer_table.tex").write_text("\n".join(tex) + "\n")

    print(f"  table = {reports / 'exp1_best_layer_table.txt'}")
    print(f"          {reports / 'exp1_best_layer_table.tex'}")


if __name__ == "__main__":
    main()
