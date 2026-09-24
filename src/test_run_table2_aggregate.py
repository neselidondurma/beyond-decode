#!/usr/bin/env python3
import argparse

import numpy as np
import pandas as pd
import yaml

from test_run_common import (load_registry, read_output_dir, read_output_file,
                              resolve, resolve_or_backup, backbones_of)

BACKBONES = ["hubert", "wav2vec2", "wavlm"]
DISPLAY = {"hubert": "HuBERT-L", "wav2vec2": "W2V2-L", "wavlm": "WavLM-L"}
PRIMARY_STREAM = "FULL"
PRIMARY_ALPHA = 1.0


def exp_control_layers(backbone):
    suffix = "" if backbone == "hubert" else f"_{backbone}"
    cfg = yaml.safe_load(open(resolve(f"config/exp2_3_control{suffix}.yaml")))
    return int(cfg["layers"]["readout_layer"]), int(cfg["layers"]["steering_layer_k"][0])


def dev_e1(backbone):
    df = pd.read_csv(resolve(f"results/{backbone}/step5/probe_best_layer.csv"))
    row = df[(df["stream"] == PRIMARY_STREAM) & (df["condition"] == "real")].iloc[0]
    return float(row["layer"]), float(row["mean"])


def dev_e2_flip(backbone, readout_layer):
    df = pd.read_csv(resolve(f"results/{backbone}/step7/exp2_subject_effects.csv"))
    g = df[(df["stream"] == PRIMARY_STREAM) & (df["layer"] == readout_layer)]
    return float(g["prediction_flip"].mean()), len(g)


def dev_e3_flip(backbone, steering_layer):
    df = pd.read_csv(resolve(f"results/{backbone}/step9/exp3b_subject_steering.csv"))
    g = df[(df["stream"] == PRIMARY_STREAM) & (df["steering_layer"] == steering_layer)
           & (np.isclose(df["alpha"], PRIMARY_ALPHA))]
    if "partition" in g.columns:
        g = g[g["partition"] == "DEV"]
    return float(g["prediction_flip"].mean()), len(g)


def dev_e4_input_zcos(backbone, readout_layer):
    path = resolve_or_backup(f"results/random_direction_null/e2/{backbone}/e2_random_null_stats.csv")
    df = pd.read_csv(path)
    g = df[(df["stream"] == PRIMARY_STREAM) & (df["layer"] == readout_layer)]
    return float(g["z_A"].mean()), len(g)


def dev_e4_repr_zcos(backbone, steering_layer):
    path = resolve_or_backup(f"results/random_direction_null/e3/{backbone}/e3_random_null_stats.csv")
    if not path.exists():
        return None, 0
    df = pd.read_csv(path)
    g = df[(df["stream"] == PRIMARY_STREAM) & (df["steering_layer"] == steering_layer)
           & (np.isclose(df["alpha"], PRIMARY_ALPHA))]
    if len(g) == 0:
        return None, 0
    return float(g["z_A"].mean()), len(g)


def test_e1_from_json(all_metrics, key):
    m = all_metrics[key]["baseline"]
    if m["status"] != "ok":
        return None
    return float(m["by_stream"][PRIMARY_STREAM]["balanced_accuracy"])


def test_e2_flip(bcfg):
    out_dir = read_output_dir(bcfg)
    delta = pd.read_csv(out_dir / "test_exp2_delta.csv")
    baseline = pd.read_csv(out_dir / "test_baseline.csv")
    blogit = {(r["stream"], r["participant_id"]): r["ad_logit"] for _, r in baseline.iterrows()}
    d = delta[delta["stream"] == PRIMARY_STREAM].copy()
    d["baseline_ad_logit"] = [blogit[(s, p)] for s, p in zip(d["stream"], d["participant_id"])]
    flip = (d["baseline_ad_logit"] > 0) != ((d["baseline_ad_logit"] + d["delta_ad_logit"]) > 0)
    return float(flip.mean()), len(d)


def test_e3_flip(bcfg):
    path = read_output_dir(bcfg) / "test_exp4_steering.csv"
    if not path.exists():
        return None, 0
    df = pd.read_csv(path)
    d = df[(df["stream"] == PRIMARY_STREAM) & (np.isclose(df["alpha"], PRIMARY_ALPHA))].copy()
    if len(d) == 0:
        return None, 0
    d["baseline_ad_logit"] = d["ad_logit"] - d["delta_steer"]
    flip = (d["baseline_ad_logit"] > 0) != (d["ad_logit"] > 0)
    return float(flip.mean()), len(d)


def test_e4_input_zcos(bcfg):
    path = read_output_file(bcfg, "test_e4_input_random_null.csv")
    if not path.exists():
        return None, 0
    df = pd.read_csv(path)
    g = df[df["stream"] == PRIMARY_STREAM]
    return float(g["z_A"].mean()), len(g)


def test_e4_repr_zcos(bcfg):
    true_path = read_output_file(bcfg, "test_e4_repr_true_random_null.csv")
    path = true_path if true_path.exists() else read_output_file(bcfg, "test_e4_repr_random_null.csv")
    if not path.exists():
        return None, 0
    df = pd.read_csv(path)
    g = df[df["stream"] == PRIMARY_STREAM]
    if len(g) == 0:
        return None, 0
    return float(g["z_A"].mean()), len(g)


def fmt(x, pct=False, digits=3):
    if x is None or (isinstance(x, float) and np.isnan(x)):
        return "--"
    if pct:
        return f"{100*x:.1f}"
    return f"{x:.{digits}f}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()
    registry = load_registry(args.config)
    import json
    all_metrics = json.loads(resolve_or_backup(
        f"{registry['output_root']}/step4_metrics.json").read_text())

    rows = {"l_star": {}, "e1": {}, "e2": {}, "e3": {}, "e4_input": {}, "e4_repr": {}}
    for key, bcfg in [(k, v) for k, v in registry["backbones"].items() if k in BACKBONES]:
        readout_layer, steering_layer = exp_control_layers(key)

        l_star_layer, dev_e1_ba = dev_e1(key)
        assert int(l_star_layer) == readout_layer, f"{key}: probe_best_layer={l_star_layer} != exp_control readout_layer={readout_layer}"
        test_e1_ba = test_e1_from_json(all_metrics, key)

        dev_e2, n_dev_e2 = dev_e2_flip(key, readout_layer)
        test_e2, n_test_e2 = test_e2_flip(bcfg)

        dev_e3, n_dev_e3 = dev_e3_flip(key, steering_layer)
        test_e3, n_test_e3 = test_e3_flip(bcfg)

        dev_e4i, n_dev_e4i = dev_e4_input_zcos(key, readout_layer)
        test_e4i, n_test_e4i = test_e4_input_zcos(bcfg)

        dev_e4r, n_dev_e4r = dev_e4_repr_zcos(key, steering_layer)
        test_e4r, n_test_e4r = test_e4_repr_zcos(bcfg)

        rows["l_star"][key] = readout_layer
        rows["e1"][key] = (dev_e1_ba, test_e1_ba, n_dev_e2, n_test_e2)
        rows["e2"][key] = (dev_e2, test_e2, n_dev_e2, n_test_e2)
        rows["e3"][key] = (dev_e3, test_e3, n_dev_e3, n_test_e3)
        rows["e4_input"][key] = (dev_e4i, test_e4i, n_dev_e4i, n_test_e4i)
        rows["e4_repr"][key] = (dev_e4r, test_e4r, n_dev_e4r, n_test_e4r)

        print(f"\n=== {DISPLAY[key]} ===")
        print(f"  l*_AD = {readout_layer} (r* = {steering_layer})")
        print(f"  E1 AD BA:      dev={fmt(dev_e1_ba)} (n={n_dev_e2}) -> test={fmt(test_e1_ba)} (n=71)")
        print(f"  E2 Flip %:     dev={fmt(dev_e2, pct=True)} (n={n_dev_e2}) -> test={fmt(test_e2, pct=True)} (n={n_test_e2})")
        print(f"  E3 Flip %:     dev={fmt(dev_e3, pct=True)} (n={n_dev_e3}) -> test={fmt(test_e3, pct=True)} (n={n_test_e3})")
        print(f"  E4 Input zcos: dev={fmt(dev_e4i)} (n={n_dev_e4i}) -> test={fmt(test_e4i)} (n={n_test_e4i})")
        print(f"  E4 Repr zcos:  dev={fmt(dev_e4r)} (n={n_dev_e4r}) -> test={fmt(test_e4r)} (n={n_test_e4r})")

    print("\n\n% ---- LaTeX rows ----")
    print(r"$\ell_{\mathrm{AD}}^*$")
    print("    & " + " & ".join(str(rows["l_star"][k]) for k in BACKBONES) + r" \\")
    print()
    print(r"E1: AD BA $\uparrow$")
    print("    & " + " \n    & ".join(f"{fmt(rows['e1'][k][0])}$\\rightarrow${fmt(rows['e1'][k][1])}" for k in BACKBONES) + r" \\")
    print()
    print(r"E2: Flip (\%) $\uparrow$")
    print("    & " + " \n    & ".join(f"{fmt(rows['e2'][k][0], pct=True)}$\\rightarrow${fmt(rows['e2'][k][1], pct=True)}" for k in BACKBONES) + r" \\")
    print()
    print(r"E3: Flip (\%) $\uparrow$")
    print("    & " + " \n    & ".join(f"{fmt(rows['e3'][k][0], pct=True)}$\\rightarrow${fmt(rows['e3'][k][1], pct=True)}" for k in BACKBONES) + r" \\")
    print()
    print(r"E4: Input $z_{\cos}$")
    print("    & " + " \n    & ".join(f"{fmt(rows['e4_input'][k][0])}$\\rightarrow${fmt(rows['e4_input'][k][1])}" for k in BACKBONES) + r" \\")
    print()
    print(r"E4: Repr. $z_{\cos}$")
    print("    & " + " \n    & ".join(f"{fmt(rows['e4_repr'][k][0])}$\\rightarrow${fmt(rows['e4_repr'][k][1])}" for k in BACKBONES) + r" \\")


if __name__ == "__main__":
    main()
