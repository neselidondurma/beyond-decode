#!/usr/bin/env python3
import argparse
import platform
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
from step11_common import fail, git_commit, load_config, resolve, sha256_of, write_json  # noqa: E402

STAGE = "a"


def die(msg):
    fail(STAGE, msg)


def assert_self_never_reads_final_test(lock_cfg):
    src = Path(__file__).read_text().splitlines()
    markers = lock_cfg["forbidden_read_call_markers"]
    paths = lock_cfg["forbidden_paths"]
    hits = []
    for i, line in enumerate(src, 1):
        if any(p in line for p in paths) and any(m in line for m in markers):
            hits.append(f"line {i}: {line.strip()}")
    if hits:
        die(f"this source file combines a forbidden FINAL_TEST path with a read-call "
            f"marker on the same line -- {hits[:5]}. 11a must not open FINAL_TEST.")


def package_versions():
    versions = {
        "python": platform.python_version(),
        "numpy": np.__version__,
        "pandas": pd.__version__,
        "sklearn": sklearn.__version__,
    }
    for name in ("torch", "transformers"):
        try:
            mod = __import__(name)
            versions[name] = mod.__version__
        except Exception:
            versions[name] = "not_importable"
    return versions


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--config", default="config/step11_test.yaml")
    args = ap.parse_args()

    cfg = load_config(resolve(args.config))
    inp, part, out, lock = cfg["input"], cfg["partition"], cfg["outputs"], cfg["lock"]

    assert_self_never_reads_final_test(lock)

    lock_dir = resolve(out["lock_dir"])
    lock_dir.mkdir(parents=True, exist_ok=True)

    config_keys = [
        "qc_config", "folds_config", "features_config", "probing_config",
        "synthetic_config", "exp2_config", "exp3a_config", "exp3b_config",
        "cv_config", "models_config", "plotting_config",
    ]
    hash_rows = [{"key": "step11_test_config", "path": str(args.config),
                  "sha256": sha256_of(args.config)}]
    for key in config_keys:
        path = inp[key]
        p = resolve(path)
        if not p.exists():
            die(f"{path} ({key}) not found -- cannot hash a config that does not exist")
        hash_rows.append({"key": key, "path": path, "sha256": sha256_of(path)})
    pd.DataFrame(hash_rows).to_csv(resolve(out["config_hashes_csv"]), index=False)

    software = {
        **package_versions(),
        "host": platform.node(),
        "git_commit": git_commit(),
    }
    write_json(out["software_environment_json"], software)

    manifest = {
        "purpose": "Final Locked Test Evaluation -- n=71, mcp/step11.md Phase 0",
        "dev_cohort_n": int(part["fit_on_expected_n"]),
        "test_cohort_n": int(part["evaluate_on_expected_n"]),
        "locked_before_final_test_opened": True,
        "record": lock["record"],
        "config_hashes_csv": out["config_hashes_csv"],
        "software_environment_json": out["software_environment_json"],
        "git_commit": software["git_commit"],
        "step11_test_config": str(args.config),
        "step11_test_config_sha256": sha256_of(args.config),
        "host": software["host"],
        "python": software["python"],
        "final_test_opened_by_this_stage": False,
    }
    write_json(out["lock_manifest_json"], manifest)

    print(f"[step11a] OK -- lock manifest written, FINAL_TEST not opened.")
    print(f"  {out['lock_manifest_json']}")
    print(f"  {out['config_hashes_csv']}  ({len(hash_rows)} configs hashed)")
    print(f"  {out['software_environment_json']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
