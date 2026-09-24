#!/usr/bin/env python3
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import pandas as pd
import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))
sys.path.insert(0, str(REPO_ROOT / "src" / "cross_validation"))

BACKBONE_ORDER = ["hubert", "wav2vec2", "wavlm", "whisper"]


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


BACKUP_ROOT = REPO_ROOT / "results_backup" / "step12_13_pre_rerun_20260922"


def resolve_or_backup(path):
    p = resolve(path)
    if p.exists():
        return p
    rel = Path(path)
    if rel.parts[:1] == ("results",):
        alt = BACKUP_ROOT.joinpath(*rel.parts[1:])
        if alt.exists():
            return alt
    return p


def read_output_dir(backbone_cfg):
    live = output_dir(backbone_cfg)
    if any(live.iterdir()):
        return live
    alt = BACKUP_ROOT / "test_run" / live.name
    return alt if alt.exists() else live


def read_output_file(backbone_cfg, filename):
    live = output_dir(backbone_cfg) / filename
    if live.exists():
        return live
    alt = BACKUP_ROOT / "test_run" / live.parent.name / filename
    return alt if alt.exists() else live


def load_yaml(path):
    with open(resolve(path)) as fh:
        return yaml.safe_load(fh)


def die(stage, msg):
    print(f"\n[test_run{stage}] FAILED: {msg}\n", file=sys.stderr)
    sys.exit(1)


def warn(stage, msg):
    print(f"[test_run{stage}] WARNING: {msg}", file=sys.stderr)


def write_json(path, obj):
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=False, default=str))


def write_text(path, text):
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text if text.endswith("\n") else text + "\n")


def sha256_of_text(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def sha256_of_file(path):
    return hashlib.sha256(resolve(path).read_bytes()).hexdigest()


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                               capture_output=True, text=True,
                               check=True).stdout.strip()
    except Exception:
        return "unknown"


def load_registry(config_path):
    reg = load_yaml(config_path)
    reg["_config_path"] = str(config_path)
    return reg


def backbones_of(registry, only=None):
    keys = [k for k in BACKBONE_ORDER if k in registry["backbones"]]
    if only:
        only = set(only)
        keys = [k for k in keys if k in only]
    return [(k, registry["backbones"][k]) for k in keys]


def output_dir(backbone_cfg):
    p = resolve(backbone_cfg["output_dir"])
    p.mkdir(parents=True, exist_ok=True)
    return p


def frozen_config_path(registry):
    return resolve(registry["output_root"]) / "frozen_config.json"


def load_frozen_config(registry, stage=""):
    path = frozen_config_path(registry)
    if not path.exists():
        die(stage, f"{path} does not exist -- run Stage 1 (freeze) first")
    obj = json.loads(path.read_text())
    payload = json.dumps(obj["frozen"], indent=2, sort_keys=False, default=str)
    got = sha256_of_text(payload)
    want = obj.get("checksum_sha256")
    if got != want:
        die(stage, f"{path}: checksum mismatch (got {got}, recorded {want}) -- "
                   f"the frozen config was hand-edited after Stage 1 wrote it. "
                   f"Re-run Stage 1 rather than editing frozen_config.json.")
    if not obj["frozen"].get("frozen", False):
        die(stage, f"{path}: frozen_config.json does not have frozen: true")
    return obj["frozen"]


def repo_relative_or_str(path):
    p = Path(path)
    try:
        return str(p.relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def file_exists(path):
    try:
        return resolve(path).exists()
    except Exception:
        return False


def load_cohort_dev(registry):
    df = pd.read_csv(resolve(registry["shared"]["cohort_csv"]))
    return df[df["partition"] == "DEV"].reset_index(drop=True)


def load_cohort_final_test(registry, stage=""):
    return pd.read_csv(resolve(registry["shared"]["cohort_final_test_csv"]))


def assert_dev_test_disjoint(registry, stage=""):
    dev = load_cohort_dev(registry)
    test = load_cohort_final_test(registry, stage)[["participant_id", "partition"]]
    overlap = set(dev["participant_id"]) & set(test["participant_id"])
    if overlap:
        die(stage, f"DEV and FINAL_TEST participant ids overlap: {sorted(overlap)}")
    return len(dev), len(test)


def feature_row(manifest_df, participant_id, condition, stream):
    rows = manifest_df[(manifest_df["participant_id"] == participant_id) &
                        (manifest_df["condition"] == condition) &
                        (manifest_df["stream"] == stream)]
    if len(rows) != 1:
        return None
    return rows.iloc[0]
