#!/usr/bin/env python3
import hashlib
import json
import subprocess
import sys
from pathlib import Path

import yaml

REPO_ROOT = Path(__file__).resolve().parents[1]


def load_config(path):
    with open(path) as fh:
        return yaml.safe_load(fh)


def resolve(path):
    p = Path(path)
    return p if p.is_absolute() else REPO_ROOT / p


def fail(stage, msg):
    print(f"\n[step11{stage}] FAILED: {msg}\n", file=sys.stderr)
    sys.exit(1)


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], cwd=REPO_ROOT,
                              capture_output=True, text=True,
                              check=True).stdout.strip()
    except Exception:
        return "unknown"


def sha256_of(path):
    return hashlib.sha256(resolve(path).read_bytes()).hexdigest()


def write_json(path, obj):
    p = resolve(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, sort_keys=False, default=str))


def bootstrap_shim(cfg, forbidden_partition):
    return {"partition": {"forbidden": forbidden_partition},
            "uncertainty": cfg["uncertainty"]}
