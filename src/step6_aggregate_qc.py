#!/usr/bin/env python3
import argparse
import glob
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml
from scipy import stats

REPO_ROOT = Path(__file__).resolve().parents[1]

METRICS = ["wada_snr_db", "srmr"]


def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def die(msg):
    print(f"\nSTEP 6e FAILED: {msg}", file=sys.stderr)
    sys.exit(1)


def numeric(series):
    return pd.to_numeric(series, errors="coerce")


def build_qc_table(cfg, qc):
    ceiling = float(cfg["qc"]["wada_ceiling_db"])
    tol = float(cfg["qc"]["wada_ceiling_tolerance_db"])

    original = qc[qc["condition"] == "ORIGINAL"].set_index("participant_id")
    if original.empty:
        die("no ORIGINAL rows in the QC shards; deltas cannot be paired")

    missing = set(qc["participant_id"]) - set(original.index)
    if missing:
        die(f"{len(missing)} participant(s) have synthetic QC but no ORIGINAL row, "
            f"e.g. {sorted(missing)[:5]}. Section 28 requires a paired baseline.")

    table = qc.copy()
    for metric in METRICS:
        base = table["participant_id"].map(numeric(original[metric]))
        table[f"{metric}_original"] = base
        table[f"delta_{metric}"] = numeric(table[metric]) - base

    table["wada_at_ceiling_original"] = (
        table["wada_snr_db_original"] >= (ceiling - tol))
    return table


def crosscheck_original(cfg, table):
    if not cfg["qc"].get("crosscheck_original_against_step1", True):
        return ["skipped by config"]
    step1 = pd.read_csv(resolve(cfg["input"]["qc_table_csv"])).set_index("participant_id")
    mine = table[table["condition"] == "ORIGINAL"].set_index("participant_id")
    notes, tolerances = [], cfg["qc"]["crosscheck_tolerance"]
    for metric in METRICS:
        if metric not in step1.columns:
            notes.append(f"{metric}: not in the Step 1 table, not compared")
            continue
        joined = pd.concat([numeric(mine[metric]).rename("new"),
                            numeric(step1[metric]).rename("old")], axis=1).dropna()
        delta = (joined["new"] - joined["old"]).abs()
        worst = float(delta.max()) if len(delta) else 0.0
        limit = float(tolerances[metric])
        verdict = "AGREES" if worst <= limit else "DISAGREES"
        notes.append(f"{metric}: {verdict} with Step 1 over {len(joined)} recordings "
                     f"(max |difference| = {worst:.3e}, tolerance {limit:.0e})")
    return notes


def build_summary(cfg, table):
    order = list(cfg["conditions"])
    rows = []
    for condition in order:
        block = table[table["condition"] == condition]
        if block.empty:
            continue
        wada, srmr = numeric(block["wada_snr_db"]), numeric(block["srmr"])
        paired = pd.concat([wada, srmr], axis=1).dropna()
        row = {
            "condition": condition,
            "distortion": block["distortion"].iloc[0],
            "strength": block["strength"].iloc[0],
            "n": int(len(block)),
            "n_wada_at_ceiling": int(block["wada_at_ceiling_original"].sum()),
            "target_snr_db": block["target_snr_db"].iloc[0],
            "target_t60_sec": block["target_t60_sec"].iloc[0],
            "measured_t60_sec": block["measured_t60_sec"].iloc[0],
        }
        for metric in METRICS:
            values = numeric(block[metric])
            row[f"{metric}_mean"] = values.mean()
            row[f"{metric}_std"] = values.std(ddof=1)
            row[f"{metric}_median"] = values.median()
            deltas = numeric(block[f"delta_{metric}"])
            row[f"delta_{metric}_mean"] = deltas.mean()
            row[f"delta_{metric}_std"] = deltas.std(ddof=1)
            row[f"delta_{metric}_median"] = deltas.median()
            row[f"delta_{metric}_min"] = deltas.min()
            row[f"delta_{metric}_max"] = deltas.max()
        if len(paired) > 2:
            row["pearson_wada_srmr"] = float(stats.pearsonr(
                paired["wada_snr_db"], paired["srmr"])[0])
            row["pearson_p"] = float(stats.pearsonr(
                paired["wada_snr_db"], paired["srmr"])[1])
            row["spearman_wada_srmr"] = float(stats.spearmanr(
                paired["wada_snr_db"], paired["srmr"])[0])
            row["spearman_p"] = float(stats.spearmanr(
                paired["wada_snr_db"], paired["srmr"])[1])
        else:
            row.update({"pearson_wada_srmr": np.nan, "pearson_p": np.nan,
                        "spearman_wada_srmr": np.nan, "spearman_p": np.nan})
        rows.append(row)
    return pd.DataFrame(rows)


def build_cross_effect(cfg, table):
    intended = {
        "snr_additive": "delta_wada_snr_db", "snr_real_noise": "delta_wada_snr_db",
        "reverb": "delta_srmr", "reverb_real_rir": "delta_srmr",
    }
    rows = []
    for condition in cfg["conditions"]:
        block = table[table["condition"] == condition]
        if block.empty or condition == "ORIGINAL":
            continue
        distortion = block["distortion"].iloc[0]
        row = {"intervention": condition, "distortion": distortion,
               "strength": block["strength"].iloc[0], "n": int(len(block))}
        for metric in METRICS:
            deltas = numeric(block[f"delta_{metric}"])
            key = f"delta_{metric}"
            row[f"{key}_mean"] = deltas.mean()
            row[f"{key}_std"] = deltas.std(ddof=1)
            row[f"{key}_median"] = deltas.median()
            row[f"{key}_min"] = deltas.min()
            row[f"{key}_max"] = deltas.max()
            row[f"{key}_role"] = ("intended" if intended.get(distortion) == key
                                  else "cross_effect")
        rows.append(row)
    return pd.DataFrame(rows)


def severity_check(cfg, table):
    families = cfg["qc"]["severity_check"]["families"]
    exceptions, summary = [], []
    for distortion, spec in families.items():
        metric, order_by, direction = spec["metric"], spec["order_by"], spec["direction"]
        levels = [c for c, s in cfg["conditions"].items() if s["distortion"] == distortion]
        levels.sort(key=lambda c: cfg["conditions"][c][order_by],
                   reverse=(direction == "descending"))
        by_level = {c: table[table["condition"] == c].set_index("participant_id")
                   for c in levels}
        levels = [c for c in levels if not by_level[c].empty]
        if len(levels) < 2:
            continue

        for a, b in zip(levels, levels[1:]):
            shared = by_level[a].index.intersection(by_level[b].index)
            if not len(shared):
                continue
            delta_a = numeric(by_level[a].loc[shared, metric])
            delta_b = numeric(by_level[b].loc[shared, metric])
            ordered = delta_b <= delta_a
            summary.append({
                "distortion": distortion, "metric": metric,
                "level_a": a, "level_b": b,
                "target_a": cfg["conditions"][a][order_by],
                "target_b": cfg["conditions"][b][order_by],
                "n": int(len(shared)),
                "n_ordered": int(ordered.sum()),
                "n_exceptions": int((~ordered).sum()),
                "fraction_ordered": float(ordered.mean()) if len(shared) else np.nan,
                "mean_delta_a": float(delta_a.mean()), "mean_delta_b": float(delta_b.mean()),
            })
            for pid in shared[~ordered]:
                exceptions.append({
                    "participant_id": pid,
                    "partition": by_level[a].loc[pid, "partition"],
                    "distortion": distortion, "metric": metric,
                    "level_a": a, "level_b": b,
                    "delta_a": float(delta_a.loc[pid]), "delta_b": float(delta_b.loc[pid]),
                    "note": f"{b} less degraded than {a}; reported, not removed",
                })
    return pd.DataFrame(summary), pd.DataFrame(exceptions)


def write_report(cfg, path, table, summary, cross, severity, exceptions, notes):
    lines = []
    add = lines.append
    add("=" * 78)
    add("STEP 6 -- MANIPULATION CHECK")
    add(f"generated {datetime.now().isoformat(timespec='seconds')}")
    add("=" * 78)

    add("\nCONSISTENCY WITH STEP 1 (ORIGINAL re-measured, not copied)")
    for note in notes:
        add(f"  {note}")

    add("\nPER-CONDITION ACOUSTIC MEASURES  (section 26)")
    add(f"  {'condition':<22}{'n':>5}{'WADA mean':>12}{'sd':>8}"
        f"{'SRMR mean':>12}{'sd':>8}{'Pearson':>10}{'Spearman':>10}")
    for row in summary.to_dict("records"):
        add(f"  {row['condition']:<22}{row['n']:>5}"
            f"{row['wada_snr_db_mean']:>12.2f}{row['wada_snr_db_std']:>8.2f}"
            f"{row['srmr_mean']:>12.2f}{row['srmr_std']:>8.2f}"
            f"{row['pearson_wada_srmr']:>10.3f}{row['spearman_wada_srmr']:>10.3f}")

    add("\nCROSS-EFFECT MATRIX  (section 27)")
    add("  Paired deltas, synthetic minus original, same participant.")
    add(f"  {'intervention':<22}{'dWADA-SNR mean':>16}{'sd':>8}{'median':>9}"
        f"{'dSRMR mean':>13}{'sd':>8}{'median':>9}")
    for row in cross.to_dict("records"):
        mark_w = "*" if row["delta_wada_snr_db_role"] == "intended" else " "
        mark_s = "*" if row["delta_srmr_role"] == "intended" else " "
        add(f"  {row['intervention']:<22}"
            f"{row['delta_wada_snr_db_mean']:>15.2f}{mark_w}"
            f"{row['delta_wada_snr_db_std']:>8.2f}{row['delta_wada_snr_db_median']:>9.2f}"
            f"{row['delta_srmr_mean']:>12.2f}{mark_s}"
            f"{row['delta_srmr_std']:>8.2f}{row['delta_srmr_median']:>9.2f}")
    add("  * = the intended effect of that intervention; the other column is the")
    add("    cross-effect. Section 27 does not require the cross-effect to be zero;")
    add("    the purpose is to quantify the coupling rather than assume independence.")

    n_ceiling = int(table[table["condition"] == "ORIGINAL"]["wada_at_ceiling_original"].sum())
    n_total = int((table["condition"] == "ORIGINAL").sum())
    add(f"\nWADA-SNR CEILING")
    add(f"  {n_ceiling} of {n_total} ORIGINAL recordings sit at the estimator's "
        f"{cfg['qc']['wada_ceiling_db']:.0f} dB clamp.")
    add("  For those participants the baseline is CENSORED (true value >= the clamp),")
    add("  so their delta_WADA_SNR is a LOWER BOUND on the real change and the cohort")
    add("  mean mixes bounded with unbounded quantities. They are kept, flagged in")
    add("  synthetic_qc.csv (wada_at_ceiling_original), and counted here.")

    add("\nSEVERITY ORDERING  (section 29)")
    add("  Adjacent-level checks within each distortion family, ordered by degradation.")
    for row in severity.to_dict("records"):
        add(f"  {row['distortion']:<16} {row['metric']:<16} "
            f"{row['level_a']} -> {row['level_b']}: "
            f"{row['n_ordered']}/{row['n']} ordered ({100 * row['fraction_ordered']:.1f}%), "
            f"mean delta {row['mean_delta_a']:+.2f} -> {row['mean_delta_b']:+.2f}")
    if len(exceptions):
        add(f"  {len(exceptions)} exception(s) reported in "
            f"{cfg['outputs']['severity_exceptions_csv']}; none removed.")
    else:
        add("  No exceptions: every participant is ordered as designed.")

    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


def aggregate(cfg):
    outputs = cfg["outputs"]
    paths = sorted(glob.glob(str(resolve(outputs["shard_qc_pattern"].format(shard="*")))))
    if not paths:
        die(f"no QC shards match {outputs['shard_qc_pattern'].format(shard='*')}")
    qc = pd.concat([pd.read_csv(p) for p in paths], ignore_index=True)
    print(f"STEP 6e -- MANIPULATION CHECK\n  shards          : {len(paths)}, "
          f"{len(qc)} measurements")

    failed = qc[~qc["status"].astype(str).str.startswith("ok")]
    if len(failed):
        die(f"{len(failed)} QC measurement(s) failed, e.g. "
            f"{failed.iloc[0]['participant_id']} {failed.iloc[0]['condition']}: "
            f"{failed.iloc[0]['status']}. Fix these before reading any delta.")

    table = build_qc_table(cfg, qc)
    notes = crosscheck_original(cfg, table)
    for note in notes:
        print(f"  step1 crosscheck: {note}")

    summary = build_summary(cfg, table)
    cross = build_cross_effect(cfg, table)
    severity, exceptions = severity_check(cfg, table)

    columns = [c for c in outputs["qc_columns"] if c in table.columns]
    extra = [c for c in table.columns if c not in columns]
    table = table[columns + extra].sort_values(["partition", "participant_id", "condition"])

    for frame, key in ((table, "qc_csv"), (summary, "qc_summary_csv"),
                       (cross, "cross_effect_csv"), (exceptions, "severity_exceptions_csv")):
        out = resolve(outputs[key])
        out.parent.mkdir(parents=True, exist_ok=True)
        frame.to_csv(out, index=False)
        print(f"  wrote {len(frame):>5} rows -> {outputs[key]}")

    write_report(cfg, resolve(outputs["manipulation_check_txt"]),
                 table, summary, cross, severity, exceptions, notes)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default="config/step6_synthetic.yaml")
    args = parser.parse_args()
    cfg = load_config(resolve(args.config))
    cfg["_config_path"] = args.config
    aggregate(cfg)


if __name__ == "__main__":
    main()
