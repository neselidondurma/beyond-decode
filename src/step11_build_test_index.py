#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step11_common import fail, git_commit, load_config, resolve, sha256_of, write_json  # noqa: E402

STAGE = "c"


def die(msg):
    fail(STAGE, msg)


def read_csv(path, what):
    p = resolve(path)
    if not p.exists():
        die(f"{path} not found -- {what} must have run first")
    return pd.read_csv(p)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    inp, part, out = cfg["input"], cfg["partition"], cfg["outputs"]
    tgt = cfg["target"]
    dcfg = cfg["direction"]
    fm = cfg["final_models"]

    if not resolve(out["lock_manifest_json"]).exists():
        die(f"{out['lock_manifest_json']} not found -- run 11a "
            f"(shell_scripts/step11/01_lock_manifest.sh) first")
    models_out = fm["outputs"]
    if not resolve(models_out["model_index_csv"]).exists():
        die(f"{models_out['model_index_csv']} not found -- run 11b "
            f"(shell_scripts/step11/02_fit_final_models.sh) first")
    model_index = pd.read_csv(resolve(models_out["model_index_csv"]))
    directions_summary = pd.read_csv(
        resolve(models_out["directions_dir"]) / "step11b_directions_summary.csv")

    cohort = read_csv(inp["cohort_final_test_csv"], "Step 1")
    if len(cohort) != int(part["evaluate_on_expected_n"]):
        die(f"{len(cohort)} {part['evaluate_on']} participants in "
            f"{inp['cohort_final_test_csv']}, expected {part['evaluate_on_expected_n']}")
    if set(cohort["partition"]) != {part["evaluate_on"]}:
        die(f"{inp['cohort_final_test_csv']} contains partition(s) "
            f"{sorted(set(cohort['partition']))}, expected only {part['evaluate_on']}")
    bad_labels = set(cohort[tgt["column"]]) - {tgt["positive_class"], tgt["negative_class"]}
    if bad_labels:
        die(f"{inp['cohort_final_test_csv']} has {tgt['column']} value(s) {bad_labels} "
            f"outside {{{tgt['positive_class']}, {tgt['negative_class']}}}")
    participants = sorted(cohort["participant_id"])
    diagnosis_of = dict(zip(cohort["participant_id"], cohort[tgt["column"]]))
    print(f"[cohort] {len(participants)} {part['evaluate_on']} participants "
          f"({sum(v == tgt['positive_class'] for v in diagnosis_of.values())} "
          f"{tgt['positive_class']}, "
          f"{sum(v == tgt['negative_class'] for v in diagnosis_of.values())} "
          f"{tgt['negative_class']})")

    man = read_csv(inp["feature_manifest_csv"], "Step 4")
    man_test = man[man["partition"] == part["evaluate_on"]].copy()
    if man_test.empty:
        die(f"no {part['evaluate_on']} rows in {inp['feature_manifest_csv']} -- "
            f"Step 4 has not extracted FINAL_TEST features yet")

    streams = list(cfg["streams"])
    conditions = [k for k in fm["nuisance_concepts"] if k not in ("scheme", "label_source")]
    all_conditions = [cfg["reference_condition"]] + conditions
    acceptable_status = set(dcfg["acceptable_feature_status"])

    index_rows, accounting_rows = [], []
    n_excluded = 0
    for stream in streams:
        for pid in participants:
            sub = man_test[(man_test["stream"] == stream) & (man_test["participant_id"] == pid)]
            for condition in all_conditions:
                row = sub[sub["condition"] == condition]
                if len(row) != 1:
                    die(f"{len(row)} manifest row(s) for {pid}/{stream}/{condition} "
                        f"(FINAL_TEST), expected exactly 1")
                r = row.iloc[0]
                ok = r["status"] in acceptable_status
                if not ok:
                    n_excluded += 1
                index_rows.append({
                    "participant_id": pid, "partition": part["evaluate_on"],
                    "diagnosis": diagnosis_of[pid], "stream": stream,
                    "condition": condition,
                    "is_reference": condition == cfg["reference_condition"],
                    "feature_path": r["feature_path"], "status": r["status"],
                    "acceptable": ok,
                    "n_pooled_segments": r["n_pooled_segments"],
                    "n_subframe_segments": r["n_subframe_segments"],
                    "n_source_segments": r["n_source_segments"],
                })

    test_index = pd.DataFrame(index_rows)

    complete = (test_index.groupby(["participant_id"])["acceptable"]
                .all().rename("all_rows_acceptable").reset_index())
    excluded_participants = sorted(complete.loc[~complete["all_rows_acceptable"],
                                                "participant_id"])
    if excluded_participants:
        print(f"[qc] {len(excluded_participants)}/{len(participants)} participant(s) "
              f"excluded (a non-acceptable feature_status row in some "
              f"stream/condition): {excluded_participants}")
    test_index["participant_included"] = ~test_index["participant_id"].isin(excluded_participants)
    included_participants = sorted(set(participants) - set(excluded_participants))

    def model_row(stream, kind, condition=None):
        sel = model_index[(model_index["stream"] == stream)
                          & (model_index["model_kind"] == kind)]
        if condition is not None:
            sel = sel[sel["condition"] == condition]
        if len(sel) != 1:
            die(f"{len(sel)} 11b model row(s) for stream={stream} kind={kind} "
                f"condition={condition}, expected exactly 1")
        return sel.iloc[0]

    def direction_row(stream, condition):
        sel = directions_summary[(directions_summary["stream"] == stream)
                                 & (directions_summary["condition"] == condition)]
        if len(sel) != 1:
            die(f"{len(sel)} 11b direction row(s) for stream={stream} "
                f"condition={condition}, expected exactly 1")
        return sel.iloc[0]

    model_rows_out = []
    for stream in streams:
        ad_row = model_row(stream, "ad_readout")
        ad_path = resolve(ad_row["model_path"])
        if not ad_path.exists():
            die(f"{ad_row['model_path']} (11b AD readout, {stream}) not found on disk")
        if sha256_of(ad_path) != ad_row["sha256"]:
            die(f"{ad_row['model_path']} sha256 mismatch vs {models_out['model_index_csv']} "
                f"-- the 11b artefact changed since it was indexed")
        model_rows_out.append({"stream": stream, "model_kind": "ad_readout",
                               "condition": "ORIGINAL", "model_path": ad_row["model_path"],
                               "sha256": ad_row["sha256"]})
        for condition in conditions:
            nuis_row = model_row(stream, "nuisance_decoder", condition)
            nuis_path = resolve(nuis_row["model_path"])
            if not nuis_path.exists():
                die(f"{nuis_row['model_path']} (11b nuisance decoder, {stream}/{condition}) "
                    f"not found on disk")
            if sha256_of(nuis_path) != nuis_row["sha256"]:
                die(f"{nuis_row['model_path']} sha256 mismatch vs "
                    f"{models_out['model_index_csv']}")
            model_rows_out.append({"stream": stream, "model_kind": "nuisance_decoder",
                                   "condition": condition, "model_path": nuis_row["model_path"],
                                   "sha256": nuis_row["sha256"]})

            dir_row = direction_row(stream, condition)
            dir_path = resolve(dir_row["directions_npz"])
            if not dir_path.exists():
                die(f"{dir_row['directions_npz']} (11b direction, {stream}/{condition}) "
                    f"not found on disk")
            if sha256_of(dir_path) != dir_row["sha256"]:
                die(f"{dir_row['directions_npz']} sha256 mismatch vs "
                    f"{models_out['directions_dir']}/step11b_directions_summary.csv")

    accounting_rows = [
        {"quantity": "nominal_test_n", "value": int(part["evaluate_on_expected_n"])},
        {"quantity": "n_participants_in_cohort_csv", "value": len(participants)},
        {"quantity": "n_participants_all_rows_acceptable", "value": len(included_participants)},
        {"quantity": "n_participants_excluded", "value": len(excluded_participants)},
        {"quantity": "excluded_participant_ids", "value": ";".join(excluded_participants)},
        {"quantity": "n_rows_excluded_by_status", "value": int(n_excluded)},
        {"quantity": "streams", "value": ";".join(streams)},
        {"quantity": "conditions", "value": ";".join(conditions)},
        {"quantity": "acceptable_feature_status", "value": ";".join(sorted(acceptable_status))},
    ]

    resolve(out["test_index_csv"]).parent.mkdir(parents=True, exist_ok=True)
    test_index.sort_values(["stream", "participant_id", "condition"]).to_csv(
        resolve(out["test_index_csv"]), index=False)
    pd.DataFrame(accounting_rows).to_csv(resolve(out["cohort_accounting_csv"]), index=False)
    pd.DataFrame(model_rows_out).drop_duplicates().to_csv(
        resolve(out["step11_dir"]) / "step11c_model_crosscheck.csv", index=False)

    write_json(out["run_metadata_json"], {
        "step": "step11c", "partition": part["evaluate_on"], "final_test_opened": True,
        "n_test_nominal": int(part["evaluate_on_expected_n"]),
        "n_test_included": len(included_participants),
        "n_test_excluded": len(excluded_participants),
        "excluded_participants": excluded_participants,
        "streams": streams, "conditions": conditions,
        "config": str(args.config), "config_sha256": sha256_of(args.config),
        "git_commit": git_commit(), "host": platform.node(),
        "python": platform.python_version(), "numpy": np.__version__,
        "pandas": pd.__version__,
    })

    print(f"\n[step11c] OK -- {out['test_index_csv']} "
          f"({len(test_index)} rows, {len(included_participants)}/{len(participants)} "
          f"participants usable in every stream/condition)")
    print(f"  {out['cohort_accounting_csv']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
