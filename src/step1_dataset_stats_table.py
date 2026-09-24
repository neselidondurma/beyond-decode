#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]

EM = "--"


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def check_latex(text, where):
    bare_pct = len([i for i, c in enumerate(text)
                    if c == "%" and (i == 0 or text[i - 1] != "\\")])
    if bare_pct:
        raise ValueError(f"{where}: unescaped '%' -- write it as \\%: {text!r}")
    if text.count("$") % 2:
        raise ValueError(f"{where}: unbalanced '$': {text!r}")
    return text


def strip_latex(text):
    for a, b in ((r"$\pm$", "+-"), (r"$<$", "<"), (r"\%", "%"), (r"\,", ""),
                 (r"\quad", "  "), (r"\textbf{", ""), (r"--", "-"),
                 ("$", ""), ("{", ""), ("}", "")):
        text = text.replace(a, b)
    return text


def fmt_p(p, decimals=3):
    if p is None or (isinstance(p, float) and not np.isfinite(p)):
        return EM
    floor = 10.0 ** (-decimals)
    if p < floor:
        return f"$<${floor:.{decimals}f}"
    return f"{p:.{decimals}f}"


def censored_mask(values, spec):
    tol = float(spec.get("censor_tol", 1e-6))
    mask = pd.Series(False, index=values.index)
    if spec.get("ceiling") is not None:
        mask |= (values - float(spec["ceiling"])).abs() <= tol
    if spec.get("floor") is not None:
        mask |= (values - float(spec["floor"])).abs() <= tol
    return mask


def summarise(values, decimals):
    v = pd.to_numeric(values, errors="coerce").dropna()
    if v.empty:
        return EM
    if len(v) == 1:
        return f"{v.mean():.{decimals}f}"
    return f"{v.mean():.{decimals}f} $\\pm$ {v.std(ddof=1):.{decimals}f}"


def mannwhitney(a, b):
    a = pd.to_numeric(a, errors="coerce").dropna()
    b = pd.to_numeric(b, errors="coerce").dropna()
    if len(a) < 2 or len(b) < 2:
        return None
    if a.nunique() == 1 and b.nunique() == 1 and a.iloc[0] == b.iloc[0]:
        return None
    return float(stats.mannwhitneyu(a, b, alternative="two-sided").pvalue)


def fisher(n_a, tot_a, n_b, tot_b):
    table = [[n_a, tot_a - n_a], [n_b, tot_b - n_b]]
    if min(tot_a, tot_b) == 0:
        return None
    return float(stats.fisher_exact(table).pvalue)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/qc_values.yaml")
    args = parser.parse_args()

    cfg_path = Path(args.config)
    if not cfg_path.is_absolute():
        cfg_path = REPO_ROOT / cfg_path
    cfg = load_config(cfg_path)
    out = cfg["outputs"]
    spec = cfg["dataset_statistics_table"]

    canonical = REPO_ROOT / out["canonical_qc_csv"]
    if not canonical.is_file():
        print(f"Canonical QC table not found: {canonical}", file=sys.stderr)
        print("Run shell_scripts/step1/04_aggregate_qc.sh first.", file=sys.stderr)
        sys.exit(1)

    df = pd.read_csv(canonical)
    n_all = len(df)
    df = df[df["failure_status"] == "ok"].copy()
    if len(df) != n_all:
        print(f"Note: {n_all - len(df)} recording(s) excluded (failure_status != ok)")

    for name, join in (spec.get("joins") or {}).items():
        jpath = REPO_ROOT / join["csv"]
        if not jpath.is_file():
            print(f"Note: join '{name}' skipped, not found: {join['csv']}",
                  file=sys.stderr)
            continue
        jdf = pd.read_csv(jpath)
        cols = [c for c in join["columns"] if c in jdf.columns]
        missing = set(join["columns"]) - set(cols)
        if missing:
            print(f"Note: join '{name}' has no column(s) {sorted(missing)}",
                  file=sys.stderr)
        clash = [c for c in cols if c in df.columns]
        if clash:
            print(f"Join '{name}' would overwrite existing column(s) {clash}",
                  file=sys.stderr)
            sys.exit(1)
        df = df.merge(jdf[["participant_id"] + cols], on="participant_id",
                      how="left", validate="one_to_one")

    for col, d in (spec.get("derived") or {}).items():
        try:
            df[col] = df.eval(d["expr"])
        except Exception as exc:                       # noqa: BLE001
            print(f"Note: derived column '{col}' skipped ({exc})", file=sys.stderr)

    partitions = spec["partitions"]
    groups = spec["groups"]

    for p in partitions:
        if not (df["partition"] == p["name"]).any():
            print(f"No rows for partition {p['name']}", file=sys.stderr)
            sys.exit(1)

    def cell_index(part, grp):
        return (df["partition"] == part["name"]) & (df["diagnosis"] == grp["value"])

    metrics = [m for m in spec["metrics"] if m["column"] in df.columns]
    dropped = [m["column"] for m in spec["metrics"] if m["column"] not in df.columns]
    if dropped:
        print(f"Note: not available, omitted from the table: {dropped}",
              file=sys.stderr)

    p_decimals = int(spec.get("p_decimals", 3))
    censor_thresh = float((spec.get("censoring") or {}).get("report_threshold", 0.1))

    rows = []

    counts = {}
    count_cells = []
    for part in partitions:
        for grp in groups:
            n = int(cell_index(part, grp).sum())
            counts[(part["name"], grp["value"])] = n
            count_cells.append(str(n))
        count_cells.append(EM)
    rows.append((spec.get("count_row_label", "Subjects ($N$)"), count_cells, "count"))

    records = []
    censoring_notes = []

    for m in metrics:
        col, dec = m["column"], int(m.get("decimals", 2))
        cells = []
        for part in partitions:
            vals = {}
            for grp in groups:
                v = pd.to_numeric(df.loc[cell_index(part, grp), col],
                                  errors="coerce").dropna()
                vals[grp["value"]] = v
                cells.append(summarise(v, dec))
                records.append({
                    "partition": part["name"], "group": grp["value"],
                    "metric": col, "label": m["label"], "n": len(v),
                    "mean": v.mean() if len(v) else np.nan,
                    "sd": v.std(ddof=1) if len(v) > 1 else np.nan,
                    "median": v.median() if len(v) else np.nan,
                    "min": v.min() if len(v) else np.nan,
                    "max": v.max() if len(v) else np.nan,
                })
            a, b = (vals[g["value"]] for g in groups)
            p = mannwhitney(a, b)
            cells.append(fmt_p(p, p_decimals))
            records.append({
                "partition": part["name"], "group": "p_value", "metric": col,
                "label": m["label"], "test": "mannwhitneyu_two_sided",
                "p_value": p,
            })
        rows.append((m["label"], cells, "continuous"))

        if m.get("ceiling") is not None or m.get("floor") is not None:
            all_v = pd.to_numeric(df[col], errors="coerce")
            pinned = censored_mask(all_v, m) & all_v.notna()
            frac = pinned.sum() / max(1, all_v.notna().sum())
            censoring_notes.append((m, float(frac), int(pinned.sum()),
                                    int(all_v.notna().sum())))
            if frac >= censor_thresh and m.get("show_censored_row", True):
                bound = m.get("ceiling", m.get("floor"))
                ccells = []
                for part in partitions:
                    ns, tots = [], []
                    for grp in groups:
                        sel = cell_index(part, grp) & all_v.notna()
                        n_pin = int((pinned & sel).sum())
                        tot = int(sel.sum())
                        ns.append(n_pin)
                        tots.append(tot)
                        txt = f"{n_pin} ({100 * n_pin / max(1, tot):.0f}\\%)"
                        ccells.append(txt)
                        records.append({
                            "partition": part["name"], "group": grp["value"],
                            "metric": col + "__at_bound", "label": m["label"],
                            "n": tot, "n_at_bound": n_pin, "bound": bound,
                        })
                    p = fisher(ns[0], tots[0], ns[1], tots[1])
                    ccells.append(fmt_p(p, p_decimals))
                    records.append({
                        "partition": part["name"], "group": "p_value",
                        "metric": col + "__at_bound", "label": m["label"],
                        "test": "fisher_exact", "p_value": p,
                    })
                lbl = m.get("censored_row_label",
                            f"\\quad at {bound:g} bound, $n$ (\\%)")
                rows.append((lbl, ccells, "count"))

    n_part, n_grp = len(partitions), len(groups)
    cols_per_part = n_grp + 1
    L = []
    add = L.append
    add("% Generated by src/step1_dataset_stats_table.py -- do not edit by hand.")
    add("% Source: " + out["canonical_qc_csv"])
    for name, join in (spec.get("joins") or {}).items():
        add(f"%         {join['csv']}  (join: {name})")
    add("% HC-vs-AD p: Mann-Whitney U two-sided (continuous), Fisher exact (counts).")
    add("% Uncorrected for multiple comparisons. No Step 2-5 decision reads these.")
    for m, frac, n_pin, n_tot in censoring_notes:
        bound = m.get("ceiling", m.get("floor"))
        add(f"% CENSORED: {m['column']} is pinned at {bound:g} for "
            f"{n_pin}/{n_tot} ({100 * frac:.1f}%) recordings.")
    add(r"\begin{table}[t]")
    add(r"\caption{" + check_latex(" ".join(spec["caption"].split()), "caption") + "}")
    add(r"\label{" + spec["label"] + "}")
    add(r"\centering")
    for cmd in spec.get("preamble", []):
        add(cmd)
    add("")
    add(r"\begin{tabular}{@{}l" + "c" * (cols_per_part * n_part) + r"@{}}")
    add(r"\toprule")
    add("&")
    for i, p in enumerate(partitions):
        add(r"\multicolumn{" + str(cols_per_part) + r"}{c}{\textbf{"
            + p["label"] + "}}" + ("" if i == n_part - 1 else "&"))
    add(r"\\")
    for i in range(n_part):
        lo = 2 + cols_per_part * i
        add(r"\cmidrule(lr){" + f"{lo}-{lo + cols_per_part - 1}" + "}")
    add("")
    add(r"\textbf{" + spec.get("metric_column_label", "Feature") + "}")
    for _ in partitions:
        for g in groups:
            add(r"& \textbf{" + g["label"] + "}")
        add(r"& $\boldsymbol{p}$")
    add(r"\\")
    add(r"\midrule")
    add("")
    for label, cells, _kind in rows:
        add(check_latex(label, "row label"))
        add("& " + " & ".join(cells) + r" \\")
        add("")
    add(r"\bottomrule")
    add(r"\end{tabular}")
    add(r"\end{table}")

    tex_path = REPO_ROOT / spec["latex_tex"]
    tex_path.parent.mkdir(parents=True, exist_ok=True)
    tex_path.write_text("\n".join(L) + "\n")

    T = []
    T.append("STEP 1 -- DATASET STATISTICS (HC vs AD, within partition)")
    T.append("")
    label_w = max([len(r[0]) for r in rows] + [20]) + 2
    T.append(" " * label_w + "".join(
        p["label"].center(3 * 18).rstrip().ljust(3 * 18) for p in partitions))
    T.append("Feature".ljust(label_w) + "".join(
        "".join(x.ljust(18) for x in [g["label"] for g in groups] + ["p"])
        for _ in partitions))
    T.append("-" * (label_w + 18 * cols_per_part * n_part))

    for label, cells, _kind in rows:
        T.append(strip_latex(label).ljust(label_w)
                 + "".join(strip_latex(str(c)).ljust(18) for c in cells))
    T.append("")
    T.append("p: Mann-Whitney U (two-sided) for continuous rows, Fisher exact for")
    T.append("counts. Uncorrected for multiple comparisons.")
    for m, frac, n_pin, n_tot in censoring_notes:
        bound = m.get("ceiling", m.get("floor"))
        T.append(f"CENSORED: {m['column']} pinned at {bound:g} for "
                 f"{n_pin}/{n_tot} ({100 * frac:.1f}%) recordings.")
    txt_path = tex_path.with_suffix(".txt")
    txt_path.write_text("\n".join(T) + "\n")

    csv_path = tex_path.with_suffix(".csv")
    pd.DataFrame(records).to_csv(csv_path, index=False)

    print("\n".join(T))
    print("")
    print(f"Wrote {tex_path}")
    print(f"Wrote {txt_path}")
    print(f"Wrote {csv_path}")


if __name__ == "__main__":
    main()
