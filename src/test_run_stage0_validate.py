#!/usr/bin/env python3
import argparse
import importlib
import platform
import sys
from datetime import datetime, timezone

from test_run_common import (REPO_ROOT, backbones_of, die, file_exists,
                              git_commit, load_registry, load_yaml,
                              assert_dev_test_disjoint, resolve, warn,
                              write_json, write_text)

STAGE = "0"


def package_version(name):
    try:
        return importlib.import_module(name).__version__
    except Exception:
        return "not imported"


def check_backbone(registry, key, bcfg):
    required = {
        "features_config": bcfg["features_config"],
        "probing_config": bcfg["probing_config"],
        "exp3a_config": bcfg["exp3a_config"],
        "exp3b_config": bcfg["exp3b_config"],
        "exp_control_config": bcfg["exp_control_config"],
        "feature_manifest_csv": bcfg["feature_manifest_csv"],
        "probe_best_layer_csv": bcfg["probe_best_layer_csv"],
    }
    hard_fail = [f"{key}: required file missing -- {name} = {path}"
                 for name, path in required.items() if not file_exists(path)]

    optional = {
        "e2": bcfg["dev_exp2_summary_csv"],
        "e3": bcfg["dev_exp3a_summary_csv"],
        "e4": bcfg["dev_exp3b_summary_csv"],
    }
    available = {"e1": True}
    for exp, path in optional.items():
        available[exp] = file_exists(path)
        if not available[exp]:
            warn(STAGE, f"{key}: {exp.upper()} Dev-side summary not found at {path} "
                        f"-- {key}'s {exp.upper()} will be reported NOT_YET_AVAILABLE")

    hf_id = model_class = family = None
    if not hard_fail:
        feat_cfg = load_yaml(required["features_config"])
        model_block = feat_cfg.get("model", {})
        hf_id = model_block.get("hf_id")
        model_class = model_block.get("model_class")
        family = model_block.get("family", "wav2vec2_style")

    return {
        "backbone": key,
        "display_name": bcfg.get("display_name", key),
        "hf_checkpoint_id": hf_id,
        "model_class": model_class,
        "family": family,
        "available": available,
    }, hard_fail


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/test_run.yaml")
    args = ap.parse_args()

    registry = load_registry(args.config)

    shared_required = {
        "cohort_csv": registry["shared"]["cohort_csv"],
        "cohort_final_test_csv": registry["shared"]["cohort_final_test_csv"],
        "folds_csv": registry["shared"]["folds_csv"],
        "cv_config": registry["shared"]["cv_config"],
        "models_config": registry["shared"]["models_config"],
    }
    hard_fail = [f"shared: required file missing -- {name} = {path}"
                 for name, path in shared_required.items() if not file_exists(path)]

    backbone_records = []
    for key, bcfg in backbones_of(registry):
        record, failures = check_backbone(registry, key, bcfg)
        backbone_records.append(record)
        hard_fail.extend(failures)

    if hard_fail:
        die(STAGE, "missing required input(s):\n  " + "\n  ".join(hard_fail))

    n_dev, n_test = assert_dev_test_disjoint(registry, STAGE)
    if n_dev != 166:
        warn(STAGE, f"DEV cohort has {n_dev} participants, expected 166")
    if n_test != 71:
        warn(STAGE, f"FINAL_TEST cohort has {n_test} participants, expected 71")

    env = {
        "stage": "0_validate",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": git_commit(),
        "python_version": platform.python_version(),
        "platform": platform.platform(),
        "package_versions": {
            "numpy": package_version("numpy"),
            "pandas": package_version("pandas"),
            "sklearn": package_version("sklearn"),
            "torch": package_version("torch"),
            "transformers": package_version("transformers"),
        },
        "seed": registry["shared"]["seed"],
        "n_dev": n_dev,
        "n_final_test": n_test,
        "dev_test_disjoint": True,
        "streams": registry["shared"]["streams"],
        "backbones": backbone_records,
    }
    write_json(resolve(registry["output_root"]) / "00_environment.json", env)

    lines = [
        "STAGE 0 -- ENVIRONMENT / INPUT VALIDATION",
        f"timestamp (UTC): {env['timestamp_utc']}",
        f"git commit: {env['git_commit']}",
        f"python: {env['python_version']}  ({env['platform']})",
        "package versions: " + ", ".join(f"{k}={v}" for k, v in env["package_versions"].items()),
        f"seed: {env['seed']}",
        f"DEV n={n_dev}, FINAL_TEST n={n_test}, disjoint: {env['dev_test_disjoint']}",
        f"streams analysed: {', '.join(env['streams'])}",
        "",
    ]
    for rec in backbone_records:
        avail = ", ".join(f"{k}={'yes' if v else 'NOT_YET_AVAILABLE'}"
                           for k, v in rec["available"].items())
        lines.append(f"BACKBONE: {rec['display_name']}")
        lines.append(f"  checkpoint: {rec['hf_checkpoint_id']} ({rec['model_class']}, family={rec['family']})")
        lines.append(f"  available: {avail}")
        lines.append("")
    lines.append("status: PASS")
    write_text(resolve(registry["output_root"]) / "00_environment.txt", "\n".join(lines))

    print(f"[test_run{STAGE}] OK -- wrote {registry['output_root']}/00_environment.{{txt,json}}")


if __name__ == "__main__":
    main()
