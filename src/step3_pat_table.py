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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/pat_streams.yaml")
    args = parser.parse_args()

    cfg = load_config(resolve(args.config))
    out = cfg["outputs"]

    summary_path = resolve(out["participant_summary_csv"])
    man_path = resolve(out["manifest_csv"])
    for p in (summary_path, man_path):
        if not p.is_file():
            print(f"Not found: {p}", file=sys.stderr)
            print("Run shell_scripts/step3/05_aggregate_pat_manifest.sh first.",
                  file=sys.stderr)
            sys.exit(1)
    summary = pd.read_csv(summary_path)
    man = pd.read_csv(man_path)

    vs = float(cfg["short_chunks"]["very_short_sec"])
    headers = ["Partition", "N", "with PAT", "0-PAT", "Chunks",
               "PAT min", "PAT frac", "chunk med", "chunk min",
               "chunk max", f"<{vs}s"]

    rows = []
    for p in list(cfg["partitions"]) + ["ALL"]:
        sel = summary if p == "ALL" else summary[summary.partition == p]
        ch = man if p == "ALL" else man[man.partition == p]
        d = ch["duration_sec"].astype(float)
        full = float(sel.full_duration_sec.sum())
        pat = float(sel.total_pat_duration_sec.sum())
        rows.append([
            p,
            f"{len(sel)}",
            f"{int((sel.n_pat_chunks > 0).sum())}",
            f"{int((sel.n_pat_chunks == 0).sum())}",
            f"{len(ch)}",
            f"{pat / 60:.1f}",
            f"{pat / full:.3f}" if full > 0 else "--",
            f"{d.median():.2f}" if len(d) else "--",
            f"{d.min():.2f}" if len(d) else "--",
            f"{d.max():.2f}" if len(d) else "--",
            f"{int((d < vs).sum())}" if len(d) else "--",
        ])

    widths = [max(len(h), *(len(r[i]) for r in rows))
              for i, h in enumerate(headers)]

    lines = ["STEP 3 -- PAT STREAM SUMMARY (descriptive only)", ""]
    lines.append("  ".join(h.ljust(w) for h, w in zip(headers, widths)))
    lines.append("-" * (sum(widths) + 2 * (len(widths) - 1)))
    for r in rows[:-1]:
        lines.append("  ".join(c.ljust(w) for c, w in zip(r, widths)))
    lines.append("-" * (sum(widths) + 2 * (len(widths) - 1)))
    lines.append("  ".join(c.ljust(w) for c, w in zip(rows[-1], widths)))
    lines.append("")
    lines.append("PAT min = total participant-speech minutes; PAT frac = share of")
    lines.append("FULL recording duration. Chunks are never concatenated.")
    text = "\n".join(lines)
    print(text)

    reports_dir = resolve(out["reports_dir"])
    reports_dir.mkdir(parents=True, exist_ok=True)
    resolve(out["summary_table_txt"]).write_text(text + "\n")

    spec = cfg["summary_table"]
    tex = [r"\begin{table}[t]", r"\centering",
           r"\caption{" + spec["caption"].strip() + "}",
           r"\label{" + spec["label"] + "}",
           r"\begin{tabular}{l" + "r" * (len(headers) - 1) + "}",
           r"\toprule",
           " & ".join(escape_latex(h) for h in headers) + r" \\",
           r"\midrule"]
    for r in rows[:-1]:
        tex.append(" & ".join(escape_latex(c) for c in r) + r" \\")
    tex.append(r"\midrule")
    tex.append(" & ".join(escape_latex(c) for c in rows[-1]) + r" \\")
    tex += [r"\bottomrule", r"\end{tabular}", r"\end{table}"]
    resolve(out["summary_table_tex"]).write_text("\n".join(tex) + "\n")

    print("")
    print(f"Wrote {resolve(out['summary_table_tex'])}")
    print(f"Wrote {resolve(out['summary_table_txt'])}")


if __name__ == "__main__":
    main()
