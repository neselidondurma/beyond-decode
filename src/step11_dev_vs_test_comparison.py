#!/usr/bin/env python3
import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step11_common import fail, load_config, resolve  # noqa: E402

STAGE = ""


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def direction_note(dev_val, test_val):
    if dev_val is None or (isinstance(dev_val, float) and np.isnan(dev_val)):
        return "n/a (no DEV comparator)"
    if dev_val == 0.0:
        return "n/a (DEV estimate is exactly zero)"
    return "consistent" if np.sign(dev_val) == np.sign(test_val) else "inconsistent"


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    inp, out = cfg["input"], cfg["outputs"]
    fm = cfg["final_models"]
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]
    streams = sorted(cfg["streams"])
    readout_layer = int(cfg["layers"]["readout_layer"])
    rows = []

    exp1_test = read_csv(cfg["experiment1_test"]["outputs"]["metrics_csv"], "11d")
    for r in exp1_test.itertuples():
        rows.append({
            "experiment": "Exp1", "endpoint": "nuisance_decoding_balanced_accuracy",
            "stream": r.stream, "condition": r.condition,
            "dev_estimate": float("nan"),
            "dev_note": "no independently cross-validated DEV estimate exists in this "
                        "pipeline -- config/step5_probing.yaml's nuisance-concept registry "
                        "is enabled:false throughout, predating Step 6's synthetic audio",
            "test_estimate": float(r.balanced_accuracy),
            "test_ci_low": float(r.ci_low), "test_ci_high": float(r.ci_high),
            "direction_consistent": "n/a (no DEV comparator)",
        })

    dev_exp2 = read_csv(inp["dev_exp2_summary_csv"], "Step 7")
    dev_exp2 = dev_exp2[dev_exp2["layer"] == readout_layer]
    test_exp2 = read_csv(cfg["experiment2_test"]["outputs"]["summary_csv"], "11e")
    for stream in streams:
        for condition in conditions:
            d = dev_exp2[(dev_exp2["stream"] == stream) & (dev_exp2["condition"] == condition)]
            t = test_exp2[(test_exp2["stream"] == stream) & (test_exp2["condition"] == condition)]
            if len(d) != 1:
                die(f"{len(d)} DEV Exp2 row(s) for {stream}/{condition} at layer "
                    f"{readout_layer} in {inp['dev_exp2_summary_csv']}, expected 1")
            if len(t) != 1:
                die(f"{len(t)} TEST Exp2 row(s) for {stream}/{condition}, expected 1")
            dev_val, test_val = float(d.iloc[0]["mean_delta_z"]), float(t.iloc[0]["mean_delta_z_ad"])
            rows.append({
                "experiment": "Exp2", "endpoint": "mean_delta_z_ad", "stream": stream,
                "condition": condition, "dev_estimate": dev_val, "dev_note": "",
                "test_estimate": test_val, "test_ci_low": float(t.iloc[0]["ci_low"]),
                "test_ci_high": float(t.iloc[0]["ci_high"]),
                "direction_consistent": direction_note(dev_val, test_val),
            })

    dev_exp3a = read_csv(inp["dev_exp3a_summary_csv"], "Step 8")
    dev_exp3a = dev_exp3a[dev_exp3a["layer"] == readout_layer]
    test_exp3a = read_csv(cfg["experiment3a_test"]["outputs"]["summary_csv"], "11f")
    for stream in streams:
        for condition in conditions:
            d = dev_exp3a[(dev_exp3a["stream"] == stream) & (dev_exp3a["condition"] == condition)]
            t = test_exp3a[(test_exp3a["stream"] == stream) & (test_exp3a["condition"] == condition)]
            if len(d) != 1:
                die(f"{len(d)} DEV Exp3A row(s) for {stream}/{condition} at layer "
                    f"{readout_layer} in {inp['dev_exp3a_summary_csv']}, expected 1")
            if len(t) != 1:
                die(f"{len(t)} TEST Exp3A row(s) for {stream}/{condition}, expected 1")
            dev_val = float(d.iloc[0]["mean_signed_cosine"])
            test_val = float(t.iloc[0]["mean_signed_cosine"])
            rows.append({
                "experiment": "Exp3A", "endpoint": "mean_signed_cosine", "stream": stream,
                "condition": condition, "dev_estimate": dev_val, "dev_note": "",
                "test_estimate": test_val, "test_ci_low": float("nan"),
                "test_ci_high": float("nan"),
                "direction_consistent": direction_note(dev_val, test_val),
            })

    dev_exp3b = read_csv(inp["dev_exp3b_summary_csv"], "Step 9")
    dev_exp3b = dev_exp3b[dev_exp3b["alpha"] == 1.0]
    test_exp3b = read_csv(out["summary_csv"], "11i")
    test_exp3b = test_exp3b[test_exp3b["alpha"] == 1.0]
    for stream in streams:
        for condition in conditions:
            d = dev_exp3b[(dev_exp3b["stream"] == stream) & (dev_exp3b["condition"] == condition)]
            t = test_exp3b[(test_exp3b["stream"] == stream)
                          & (test_exp3b["condition"] == condition)]
            if len(d) != 1:
                die(f"{len(d)} DEV Exp3B row(s) for {stream}/{condition} at alpha=1 in "
                    f"{inp['dev_exp3b_dose_response_csv']}, expected 1")
            if len(t) != 1:
                die(f"{len(t)} TEST Exp3B row(s) for {stream}/{condition} at alpha=1, "
                    f"expected 1")
            dev_val = float(d.iloc[0]["mean_delta_z_ad"])
            test_val = float(t.iloc[0]["mean_delta_z_ad"])
            rows.append({
                "experiment": "Exp3B", "endpoint": "mean_delta_z_ad_alpha_plus1", "stream": stream,
                "condition": condition, "dev_estimate": dev_val, "dev_note": "",
                "test_estimate": test_val, "test_ci_low": float(t.iloc[0]["ci95_low_delta_z_ad"]),
                "test_ci_high": float(t.iloc[0]["ci95_high_delta_z_ad"]),
                "direction_consistent": direction_note(dev_val, test_val),
            })

    table = pd.DataFrame(rows)
    resolve(out["dev_vs_test_table_csv"]).parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(resolve(out["dev_vs_test_table_csv"]), index=False)

    print(table.to_string(index=False))
    print(f"\n[step11] OK -- {out['dev_vs_test_table_csv']} ({len(table)} rows)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
