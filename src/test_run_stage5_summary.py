#!/usr/bin/env python3
import argparse
import json

from test_run_common import backbones_of, load_registry, resolve, write_text

STAGE = "5"

NA = "NA"


def fmt(x, spec=".4f"):
    if x is None:
        return NA
    try:
        return format(float(x), spec)
    except (TypeError, ValueError):
        return NA


def short_e3(exp3):
    if exp3["status"] != "ok":
        return f"{exp3['status']}"
    conds = exp3["by_stream_condition"].get("FULL", {})
    if not conds:
        return NA
    n_pos = sum(1 for s in conds.values() if s.get("mean_cosine", 0) > 0)
    return f"{n_pos}/{len(conds)} FULL conditions cos(w_AD,d) > 0"


def short_e4(exp4):
    if exp4["status"] != "ok":
        return f"{exp4['status']}"
    err = exp4.get("alpha0_max_abs_err")
    return f"alpha=0 replay OK (max abs err {err:.2e})" if err is not None else "ok"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)
    out_root = resolve(registry["output_root"])

    frozen = json.loads((out_root / "frozen_config.json").read_text())["frozen"]
    metrics = json.loads((out_root / "step4_metrics.json").read_text())

    lines = ["STAGE 5 -- FINAL DEV/TEST COMPARISON, ALL BACKBONES", ""]
    tsv_rows = []
    for key, bcfg in backbones_of(registry):
        rec = frozen["backbones"][key]
        m = metrics[key]
        baseline = m["baseline"]
        dev_ba = rec["readout_layer_selection"]["mean_outer_fold_ba"]

        lines.append(f"BACKBONE: {bcfg.get('display_name', key)}")
        lines.append(f"selected_readout_layer: {rec['readout_layer']}")
        lines.append(f"dev_mean_outer_BA: {fmt(dev_ba)}")

        status = "PASS"
        if baseline["status"] == "ok":
            full = baseline["by_stream"].get("FULL")
            test_ba = fmt(full["balanced_accuracy"]) if full else NA
            test_acc = fmt(full["accuracy"]) if full else NA
        else:
            test_ba = test_acc = NA
            status = "INCOMPLETE"
        lines.append(f"test_BA: {test_ba}")
        lines.append(f"test_accuracy: {test_acc}")
        lines.append(f"E3: {short_e3(m['exp3'])}")
        lines.append(f"E4: {short_e4(m['exp4'])}")
        if m["exp4"]["status"] == "INVALID":
            status = "PARTIAL (E4 INVALID: " + m["exp4"].get("reason", "") + ")"
        lines.append(f"status: {status}")
        lines.append("")

        tsv_rows.append({
            "backbone": key,
            "selected_readout_layer": rec["readout_layer"],
            "dev_mean_outer_BA": dev_ba,
            "test_BA": test_ba,
            "test_accuracy": test_acc,
            "test_sensitivity": fmt(full["sensitivity_recall_ad"]) if baseline["status"] == "ok" and full else NA,
            "test_specificity": fmt(full["specificity"]) if baseline["status"] == "ok" and full else NA,
            "test_f1": fmt(full["f1"]) if baseline["status"] == "ok" and full else NA,
            "e2_status": m["exp2"]["status"],
            "e3_status": m["exp3"]["status"],
            "e4_status": m["exp4"]["status"],
            "status": status,
        })

    write_text(out_root / "07_summary.txt", "\n".join(lines))

    tsv_cols = list(tsv_rows[0].keys()) if tsv_rows else []
    tsv_lines = ["\t".join(tsv_cols)]
    for row in tsv_rows:
        tsv_lines.append("\t".join(str(row[c]) for c in tsv_cols))
    write_text(out_root / "final_results.tsv", "\n".join(tsv_lines))

    print(f"[test_run{STAGE}] OK -- wrote 07_summary.txt and final_results.tsv")


if __name__ == "__main__":
    main()
