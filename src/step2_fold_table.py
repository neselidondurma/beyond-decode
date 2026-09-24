#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def escape_latex(text):
    for a, b in (("\\", r"\textbackslash{}"), ("&", r"\&"), ("%", r"\%"),
                 ("$", r"\$"), ("#", r"\#"), ("_", r"\_"), ("{", r"\{"),
                 ("}", r"\}"), ("~", r"\textasciitilde{}"),
                 ("^", r"\textasciicircum{}")):
        text = text.replace(a, b)
    return text


def cell(value, decimals=2):
    if value == "" or pd.isna(value):
        return "--"
    if isinstance(value, (int,)) or float(value).is_integer() and decimals == 0:
        return f"{int(value)}"
    return f"{float(value):.{decimals}f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/folds.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]

    balance_path = resolve(out["fold_balance_csv"])
    if not balance_path.is_file():
        print(f"Fold balance table not found: {balance_path}", file=sys.stderr)
        print("Run shell_scripts/step2/01_build_folds.sh first.", file=sys.stderr)
        sys.exit(1)
    bal = pd.read_csv(balance_path)

    soft_names = [s["as"] for s in cfg["outer_folds"]["soft_balance"]]
    classes = [c[len("test_n_"):] for c in bal.columns if c.startswith("test_n_")]

    headers = ["Fold", "N"] + classes
    for name in soft_names:
        pretty = name.replace("_", "-")
        headers += [f"{pretty} mean", f"{pretty} SD"]

    rows = []
    for _, r in bal.iterrows():
        row = [str(r["fold"]), cell(r["n_outer_test"], 0)]
        row += [cell(r[f"test_n_{c}"], 0) for c in classes]
        for name in soft_names:
            row += [cell(r[f"test_{name}_mean"]), cell(r[f"test_{name}_sd"])]
        rows.append(row)

    widths = [max(len(h), *(len(row[i]) for row in rows))
              for i, h in enumerate(headers)]

    lines = []
    lines.append("STEP 2 -- OUTER FOLD BALANCE (OUTER_TEST sets; descriptive only)")
    lines.append("")
    lines.append("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    lines.append("-" * (sum(widths) + 2 * (len(widths) - 1)))
    for row in rows[:-1]:
        lines.append("  ".join(c.ljust(w) for c, w in zip(row, widths)))
    lines.append("-" * (sum(widths) + 2 * (len(widths) - 1)))
    lines.append("  ".join(c.ljust(w) for c, w in zip(rows[-1], widths)))
    text = "\n".join(lines)

    print(text)

    reports_dir = resolve(out["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    txt_path = resolve(out["balance_table_txt"])
    txt_path.write_text(text + "\n")

    spec = cfg["balance_table"]
    tex = []
    tex.append(r"\begin{table}[t]")
    tex.append(r"\centering")
    tex.append(r"\caption{" + spec["caption"].strip() + "}")
    tex.append(r"\label{" + spec["label"] + "}")
    tex.append(r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}")
    tex.append(r"\toprule")
    tex.append(" & ".join(escape_latex(h) for h in headers) + r" \\")
    tex.append(r"\midrule")
    for row in rows[:-1]:
        tex.append(" & ".join(escape_latex(c) for c in row) + r" \\")
    tex.append(r"\midrule")
    tex.append(" & ".join(escape_latex(c) for c in rows[-1]) + r" \\")
    tex.append(r"\bottomrule")
    tex.append(r"\end{tabular}")
    tex.append(r"\end{table}")
    tex_path = resolve(out["balance_table_tex"])
    tex_path.write_text("\n".join(tex) + "\n")

    print("")
    print(f"Wrote {tex_path}")
    print(f"Wrote {txt_path}")


if __name__ == "__main__":
    main()
